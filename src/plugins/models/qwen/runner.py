"""Local execution instance. Each tick owns at most one chunk or decode position."""

from itertools import chain
import json
import os
from pathlib import Path
import re
import resource
import sys
import time


sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from runtime.extension import SessionBusy, PlanInputMismatch
from runtime.task_worker import encode_reply


class Instance:
    def __init__(self, plan):
        if plan.get("context", 0) <= 0 or plan.get("chunk", 0) <= 0:
            raise ValueError("this text execution graph requires positive context and chunk limits")
        self.plan = plan
        self.sessions = {}
        self.last_prefill = None
        opts = plan["options"]
        compute = plan["compute"]
        if (
            not compute
            or any(not d.startswith(("cpu:", "cuda:")) for d in compute)
            or sum(d.startswith("cuda:") for d in compute) > 1
        ):
            raise ValueError("the text plugin supports one local CUDA device and CPU")
        placement = opts.get("placement", [])
        available = {d.split(":", 1)[0] for d in compute}
        if not set(placement) <= available:
            raise ValueError("placement uses an undeclared compute device")
        accelerator = next((x for x in plan["compute"] if x.startswith("cuda:")), None)
        self.accelerator = accelerator
        if accelerator:
            os.environ["CUDA_VISIBLE_DEVICES"] = accelerator.split(":", 1)[1]
        import torch
        from transformers import AutoTokenizer
        from model import TextGraph

        from runtime.placement import SessionStorage
        self.session_storage = SessionStorage()
        self.torch = torch
        torch.set_num_threads(opts.get("threads", 4))
        self.device = "cuda" if accelerator else "cpu"
        self.graph = TextGraph(
            opts["weights"],
            opts["library"],
            self.device,
            opts["keep_mib"],
            opts.get("adapter"),
            opts.get("variant"),
            opts.get("placement"),
            opts.get("kv_page_tokens", 0),
            opts.get("kv_pool_mib", 0),
            opts.get("kv_format", "native"),
        )
        from layout import grouped, memory_plan, max_input_positions, page_capacity_error, schema_id
        layers = self.graph.layers
        signature = schema_id(layers)
        domains = [accelerator if name == "cuda" else "cpu:0" for name in self.graph.placement]
        costs = memory_plan(layers, domains, plan["context"], opts.get("kv_page_tokens",0))
        if reason := page_capacity_error(costs, opts.get("kv_pool_mib", 0)):
            raise ValueError(reason)
        self.max_input_positions = max_input_positions(
            costs, plan["context"], opts.get("kv_page_tokens", 0), opts.get("kv_pool_mib", 0))
        if "state_schema_sha256" in opts:
            if opts["state_schema_sha256"] != signature:
                raise ValueError("plan state schema disagrees with the installed artifact")
            for domain, amount in costs.items():
                if amount["session_state_bytes"] > plan["session_mib"].get(domain,0) * 1048576:
                    raise ValueError(f"session budget below structural state requirement in {domain}")
        self.load_report = dict(state_schema_sha256=signature, layers=grouped(layers), memory_by_domain=costs)
        if not opts.get("draft"):
            from checkpoint import identity
            self.load_report["host_checkpoint"] = "directory-v1"
            self.load_report["snapshot_group"] = f"qwen-state-v1:{signature}:{identity(self)}"
        self.prefixes = None
        self.host_prefixes = None
        self.prefix_checkpoint_tokens = opts.get("prefix_checkpoint_tokens", 0)
        if self.prefix_checkpoint_tokens < 0 or (self.prefix_checkpoint_tokens and not opts.get("prefix_cache_mib")):
            raise ValueError("prefix checkpoint interval requires a prefix cache and a nonnegative token count")
        self.elastic_cache = self.graph.pages is not None and set(self.graph.placement) == {"cuda"}
        allowance = plan.get("cache_growth_mib", {}).get(accelerator, 0)
        if allowance:
            pool = self.graph.pages
            if not self.elastic_cache or not 0 < allowance * 1048576 <= pool.maximum:
                raise ValueError("initial CUDA cache quota exceeds the plan ceiling")
            pool.budget = pool.maximum - allowance * 1048576
        host_mib = opts.get("prefix_host_mib", 0)
        if host_mib:
            if not (self.elastic_cache and opts.get("prefix_cache_mib") and 0 < host_mib <= plan["resident_mib"].get("cpu:0", 0)):
                raise ValueError("host prefix cache requires a paged pure CUDA plan and host reservation")
            from host_prefix import PrefixCodec
            from runtime.prefix_cache import HostPrefixCache
            self.host_prefixes = HostPrefixCache(host_mib * 1048576, PrefixCodec(self.graph))
        if opts.get("prefix_cache_mib", 0):
            from runtime.prefix_cache import PrefixCache
            if self.graph.pages is None or not opts.get("prefix_share_scope"):
                raise ValueError("prefix reuse requires paged KV and an explicit plan sharing scope")
            min_hits = opts.get("prefix_host_min_hits", 1)
            if min_hits < 0:
                raise ValueError("prefix_host_min_hits must be nonnegative")
            self.prefixes = PrefixCache(opts["prefix_cache_mib"] * 1048576,
                                       self.host_prefixes.save if self.host_prefixes else None, min_hits)
            self.graph.pages.evict_prefix = self.prefixes.evict_one
        self.load_report.update(self.pool_report())
        if opts.get("mlp_operator"):
            self.graph.register_mlp(opts["mlp_operator"])
        if opts.get("engram"):
            sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "memory"))
            from engram import Engram

            self.graph.memory = Engram(opts["engram"], self.graph.placement)
        if opts.get("cuda_graph_buckets"):
            if self.device != "cuda":
                raise ValueError("CUDA graph plan requires CUDA")
            sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "devices"))
            from cuda_graph import ProjectionGraphs

            reservations = opts.get("cuda_graph_bucket_mib")
            available = None
            if reservations is not None:
                pool = self.pool_report().get("resident_pool_bytes", {}).get(accelerator, {})
                storage = self.graph.weights.storage
                available = (plan["resident_mib"][accelerator] * 1048576 - pool.get("quota", 0)
                             - storage.remaining["cuda"] - storage.bytes_by_device["cuda"])
            self.graph.weights.graphs = ProjectionGraphs(opts["cuda_graph_buckets"], reservations, available)
            self.load_report.update(self.pool_report())
        self.tok = AutoTokenizer.from_pretrained(
            opts.get("tokenizer", opts["weights"]),
            local_files_only=True,
            trust_remote_code=False,
        )
        if opts.get("chat_template"):
            self.tok.chat_template = Path(opts["chat_template"]).read_text(
                encoding="utf-8"
            )
        self.stop_ids = {self.tok.eos_token_id, self.graph.config.get("eos_token_id")}
        gen = Path(opts["weights"]) / "generation_config.json"
        if gen.exists():
            eos = json.loads(gen.read_text()).get("eos_token_id", [])
            self.stop_ids.update(eos if isinstance(eos, list) else [eos])
        self.verifier = None
        if opts.get("draft"):
            from drafting import Verifier

            self.verifier = Verifier(opts["draft"])
        self.head = None
        if "head" in opts:
            self.head = torch.load(
                opts["head"], map_location=self.device, weights_only=True
            )
            if self.head.get("option_isolation", False):
                raise ValueError("this checkpoint requires isolated option branches")
            if opts.get("adapter"):
                actual = (Path(opts["weights"]) / "source-revision").read_text().strip()
                if actual != self.head["base_revision"]:
                    raise ValueError("adapter base revision mismatch")

    def decision(self, data):
        markers = [
            "<|fim_prefix|>",
            "<|fim_middle|>",
            "<|box_start|>",
            "<|box_end|>",
            "<|fim_suffix|>",
        ]
        state, question, begin_option, end_option, decide = (
            self.tok.convert_tokens_to_ids(markers)
        )

        def encode(text):
            escaped = re.sub(r"<\|([A-Za-z0-9_]+)\|>", r"<¦\1¦>", text)
            return self.tok.encode(escaped, add_special_tokens=False)

        ids = [state, *encode(data["state"]), question, *encode(data["question"])]
        ends = []
        if len(data["options"]) < 2:
            raise ValueError("at least two options required")
        for option in data["options"]:
            ids.extend([begin_option, *encode(option), end_option])
            ends.append(len(ids) - 1)
        return ids + [decide], ends + [len(ids)]

    def open(self, req):
        if req["id"] in self.sessions:
            raise ValueError("duplicate live session")
        task = req["task"]
        data = req["input"]
        marks = []
        if task not in self.plan["tasks"]:
            raise ValueError("task not provided by this instance")
        if task == "chat":
            if data.get("temperature", 0) != 0:
                raise ValueError("this plan supports greedy decoding")
            ids = self.tok.apply_chat_template(
                data["messages"],
                tools=data.get("tools"),
                tokenize=True,
                return_dict=False,
                add_generation_prompt=True,
                **data.get("chat_template_kwargs", {}),
            )
        elif task == "classify":
            ids, marks = self.decision(data)
        elif task == "next-token":
            ids = data["input_ids"]
        else:
            raise ValueError("unsupported task")
        limit = data.get("max_tokens", 16) if task == "chat" else 0
        if not ids or limit < 0:
            raise ValueError("request has empty prompt or invalid token limits")
        if len(ids) + limit > self.plan["context"]:
            raise PlanInputMismatch(f"request exceeds context of {self.plan['context']} positions")
        if len(ids) > self.max_input_positions:
            raise PlanInputMismatch(f"prompt has {len(ids)} positions, KV page pool can hold at most {self.max_input_positions}")
        session = dict(
            task=task,
            ids=ids,
            at=0,
            state=None,
            out=[],
            limit=limit,
            marks=marks,
            hidden=[],
            data=data,
            next=None,
        )

        if self.can_share_prefix(task, data):
            # Leave the final token to compute the task's own output head.
            match = self.prefixes.match(ids, len(ids) - 1)
            if self.host_prefixes:
                match, tier = self.host_prefixes.resolve(ids, len(ids) - 1, match, self.last_prefill)
            session["prefix_hit_tokens"] = match.restored_tokens
            session["prefix_lookup"] = {
                "matched_tokens": match.matched_tokens,
                "restored_tokens": match.restored_tokens,
                "matched_tokens_to_replay": match.matched_tokens - match.restored_tokens,
                "remaining_prefill_tokens": len(ids) - match.restored_tokens,
                "resident_bytes": {
                    (self.accelerator if name.startswith("cuda:") else "cpu:0"): amount
                    for name, amount in match.device_bytes.items()
                },
            }
            if self.host_prefixes:
                session["prefix_lookup"].update(tier)
            if match.state is not None:
                session.update(state=self.graph.fork_state(match.state), at=match.restored_tokens)

        self.check_page_admission(session)
        if self.host_prefixes and session.get("prefix_hit_tokens"):
            match.confirm_restore()
        self.sessions[req["id"]] = session
        self.index_session(session)

    def fixed_warmup(self):
        self.verify_fixed_pages()
        context = self.plan["context"]
        slots = self.plan["max_sessions"]
        chunk = self.plan["chunk"]
        states = []
        with self.torch.inference_mode():
            for _ in range(slots):
                state = None
                for offset in range(0, max(1, context - 1), chunk):
                    count = min(chunk, max(1, context - 1) - offset)
                    hidden, state = self.graph.forward([0] * count, state, consume=True)
                states.append(state)
            if self.head is not None:
                self.readout({"hidden": [hidden[-1]] * max(2, context)})
            else:
                width = min(slots, max(1, self.plan.get("decode_batch", 1)))
                if width > 1 and context > 1:
                    self.graph.decode_many([0] * width, states[:width], consume=True)
                else:
                    self.graph.weights.vocabulary(hidden[-1])
            graphs = self.graph.weights.graphs
            if graphs:
                weights = self.graph.weights
                key = "lm_head.weight" if "lm_head.weight" in weights.index else "embed_tokens.weight"
                weight = weights.get(key)
                for width in graphs.buckets:
                    values = self.torch.zeros((width, weight.shape[1]), dtype=weight.dtype, device=self.device)
                    weights.vocabulary(values)
                if {key[-1] for key in graphs.entries} != set(graphs.buckets):
                    raise ValueError("fixed plan could not capture all declared CUDA graph widths")
        return {"context": context, "sessions": slots, "chunk": chunk}

    def verify_fixed_pages(self):
        pool = self.graph.pages
        if pool is None:
            return
        width = pool.width
        slots = self.plan["max_sessions"]
        per_session = (self.plan["context"] + width - 1) // width
        scratch = int(self.prefixes is not None)
        if self.verifier:
            scratch = (self.plan["chunk"] + width - 1) // width + 2
        need = slots * (per_session + scratch) * sum(self.graph.layer_page_bytes.values())
        if need > pool.maximum:
            raise ValueError(f"fixed sessions require {need} KV bytes, page pool has {pool.maximum}")

    def check_page_admission(self, incoming):
        pool = self.graph.pages
        layers = self.graph.layer_page_bytes
        if not pool or not layers or not self.sessions:
            return
        # All current sessions may keep their final pages. Only one scalar step runs at once.
        # A decode batch that cannot fit its simultaneous writes is split before execution.
        group = sum(layers.values())
        width = pool.width
        sessions = [*self.sessions.values(), incoming]
        committed = 0
        scratch = 0
        for session in sessions:
            generated = session["limit"] if self.verifier else max(0, session["limit"] - 1)
            positions = len(session["ids"]) + generated
            committed += (positions + width - 1) // width
            # Copy-on-write may keep one partial tail alongside the replacement.
            extra = int(self.can_share_prefix(session["task"], session["data"]))
            if self.verifier and generated > 1:
                # Verification may retain the proposed suffix during rollback.
                extra = (min(self.plan["chunk"], generated) + width - 1) // width + 2
            scratch = max(scratch, extra)
        needed = (committed + scratch) * group
        if needed <= pool.maximum:
            return
        # Sealed full pages in common prefixes stay shared as either session advances.
        seen = set()
        for session in sessions:
            state = session.get("state")
            if state is None:
                continue
            sealed = state[0] // width
            for layer, page_bytes in layers.items():
                for page in state[1][layer].pages[:sealed]:
                    if page in seen:
                        needed -= page_bytes
                    else:
                        seen.add(page)
        if needed > pool.maximum:
            owner = next(iter(self.sessions))
            raise SessionBusy(f"overlapping sessions require up to {needed} KV bytes, pool ceiling is {pool.maximum}", owner=owner)

    def index_session(self, session):
        if self.prefixes is not None or self.plan.get("lazy_session_domains"):
            state = session["state"]
            recurrent_or_dense = self.graph.state_tensors(state, include_pages=False) if state is not None else ()
            self.session_storage.replace(id(session), chain(recurrent_or_dense, session["hidden"]))

    def release_session(self, ident):
        session = self.sessions.pop(ident, None)
        if session is not None:
            self.session_storage.remove(id(session))

    def session_report(self, session):
        domains = self.plan.get("lazy_session_domains")
        if not domains:
            return {}
        measured = self.session_storage.private_bytes(id(session), self.prefixes.references if self.prefixes else ())
        private = {domain: measured["cuda:0" if domain == self.accelerator else "cpu"] for domain in domains}
        return {"session_allocated_bytes": private}

    def can_share_prefix(self, task, data):
        return (self.prefixes is not None and task in ("chat", "next-token")
                and data.get("prefix_share_scope") == self.plan["options"]["prefix_share_scope"])

    def readout(self, s):
        torch = self.torch
        h = torch.stack(s["hidden"]).float()
        params = self.head["head"]
        linear = torch.nn.functional.linear
        q = linear(h[-1], params["q.weight"].float(), params["q.bias"].float())
        keys = linear(h[:-1], params["k.weight"].float(), params["k.bias"].float())
        prob = (keys @ q / (q.numel() ** 0.5 * self.head["temperature"])).softmax(0)
        return {"option_index": prob.argmax().item(), "probabilities": prob.tolist()}

    def observation(self, hidden, data):
        lp = self.graph.weights.vocabulary(hidden).float().log_softmax(-1)
        if "select_ids" in data:
            ids = self.torch.tensor(
                data["select_ids"], device=self.device, dtype=self.torch.long
            )
        else:
            ids = lp.topk(data.get("k", 128)).indices
        if (
            not 0 < len(ids) < lp.numel()
            or ids.unique().numel() != len(ids)
            or ids.min() < 0
            or ids.max() >= lp.numel()
        ):
            raise ValueError("invalid top-K support")
        output = {
            "ids": ids.tolist(),
            "logp": lp[ids].tolist(),
            "tail_logp": lp.index_fill(0, ids, -self.torch.inf).logsumexp(0).item(),
        }
        if "target_id" in data:
            output["target_logp"] = lp[data["target_id"]].item()
        return output

    def prefill_width(self, budget_ms):
        maximum = self.plan["chunk"]
        if budget_ms is None:
            return maximum
        if self.last_prefill is None:
            return 1
        count, elapsed_ms = self.last_prefill
        estimated = int(count * budget_ms / elapsed_ms)
        # A nearly fixed per-call overhead can make the ratio round down to
        # the same width even when another token fits. Probe one more token.
        if elapsed_ms < 0.8 * budget_ms:
            estimated = max(estimated, count + 1)
        return max(1, min(maximum, 2 * count, estimated))

    def append_bytes(self, s, prefill_width=None):
        at = s["state"][0] if s["state"] else 0
        copies = 1
        if s["at"] < len(s["ids"]):
            count = min(prefill_width or self.plan["chunk"], len(s["ids"]) - s["at"])
        elif s["next"] in self.stop_ids or len(s["out"]) + 1 >= s["limit"]:
            return 0
        elif self.verifier:
            count = min(self.plan["chunk"], s["limit"] - len(s["out"]))
            copies = 2  # Validation can retain its first result while redoing a rejected suffix.
        else:
            count = 1
        width = self.graph.pages.width
        fresh = (at % width + count + width - 1) // width
        required = fresh * sum(self.graph.layer_page_bytes.values()) * copies
        return required - self.graph.reusable_tail_bytes(s["state"]) if copies == 1 else required

    def page_debt_mib(self):
        pool = self.graph.pages
        return (pool.maximum - pool.budget) // 1048576

    def revoke_pool(self, domain, mib):
        if domain == "cpu:0" and self.host_prefixes and mib > 0:
            amount = self.host_prefixes.lend(mib)
            return dict(revoked_mib=amount, host_prefix_mib=amount, **self.pool_report())
        if domain != self.accelerator or not self.elastic_cache or mib <= 0:
            raise ValueError("no revocable pool for this domain")
        prefix = self.prefixes.lend(mib) if self.prefixes else 0
        pages = self.graph.pages.revoke(mib - prefix) if mib > prefix else 0
        return dict(revoked_mib=prefix + pages, prefix_mib=prefix, page_mib=pages, **self.pool_report())

    def grow_cache(self, domain, mib):
        if domain == "cpu:0" and self.host_prefixes and mib > 0:
            self.host_prefixes.index.repay(mib)
            return dict(granted_mib=mib, host_prefix_mib=mib, **self.pool_report())
        if domain != self.accelerator or not self.elastic_cache or mib <= 0:
            raise ValueError("cache grant unavailable for this domain")
        pages = min(mib, self.page_debt_mib())
        prefix = mib - pages
        if prefix > (self.prefixes.lent_mib if self.prefixes else 0):
            raise ValueError("cache grant exceeds the outstanding quota")
        if pages:
            self.graph.pages.grow(pages)
        if prefix:
            self.prefixes.repay(prefix)
        return dict(granted_mib=mib, page_mib=pages, prefix_mib=prefix, **self.pool_report())

    def use_idle_prefix_quota(self, growth):
        if growth and self.elastic_cache and self.prefixes:
            moved = self.prefixes.lend(min(growth, self.page_debt_mib()))
            if moved:
                self.graph.pages.grow(moved)
                growth -= moved
        return growth

    def cache_wait(self, session, prefill_width=None, preferred_width=None):
        pool = self.graph.pages
        if pool is None or (pool.budget == pool.maximum and not self.prefixes):
            return None
        append = self.append_bytes(session, prefill_width)
        growth = self.use_idle_prefix_quota(pool.growth_mib(append))
        while (growth or pool.required_bytes(append) > pool.budget) and self.prefixes and self.prefixes.evict_one():
            # Dropping the last cached view can make the live tail writable without a copy.
            append = self.append_bytes(session, prefill_width)
            growth = self.use_idle_prefix_quota(pool.growth_mib(append))
        if growth:
            # An absolute target relative to the plan ceiling survives another session's grant.
            debt_after = self.page_debt_mib() + (self.prefixes.lent_mib if self.prefixes else 0) - growth
            telemetry = dict(cache_wait_domain=self.accelerator, cache_debt_target_mib=debt_after,
                             requested_cache_mib=growth, **self.pool_report(), **self.session_report(session))
            if preferred_width is not None and preferred_width > prefill_width:
                preferred = pool.growth_mib(self.append_bytes(session, preferred_width))
                if preferred > growth:
                    telemetry["optional_cache_growth"] = dict(
                        domain=self.accelerator, debt_target_mib=debt_after - (preferred - growth))
            return dict(phase="cache_wait", tokens=0, output=None, telemetry=telemetry)

    def tick(self, ident, budget_ms=None):
        self.graph.weights.renewal.step_misses.clear()
        if self.graph.weights.graphs:
            self.graph.weights.graphs.missed_this_step.clear()
        s = self.sessions[ident]
        # BF16 scores depend on prefill shape. A scoring plan yields between its
        # configured blocks and waits for the pages needed by the whole next block.
        scoring = s["task"] == "classify"
        preferred = self.plan["chunk"] if scoring else self.prefill_width(budget_ms)
        if (self.prefix_checkpoint_tokens and s["at"] < len(s["ids"])
                and self.can_share_prefix(s["task"], s["data"])):
            remaining = self.prefix_checkpoint_tokens - s["at"] % self.prefix_checkpoint_tokens
            preferred = min(preferred, remaining)
        width = preferred
        pool = self.graph.pages
        if not scoring and pool and self.graph.layer_page_bytes and s["at"] < len(s["ids"]):
            length = s["state"][0] if s["state"] else 0
            capacity = pool.append_capacity(length, sum(self.graph.layer_page_bytes.values()), self.graph.reusable_tail_bytes(s["state"]))
            # With no writable group, only the next page boundary requires a grant.
            width = min(preferred, capacity or (pool.width - length % pool.width))
        started = time.perf_counter()
        wait = self.cache_wait(s, width, preferred)
        if wait is not None:
            return wait
        with self.torch.inference_mode():
            result = self.advance(s, width)
            if result["phase"] == "prefill":
                count = result["tokens"]
                elapsed_ms = (time.perf_counter() - started) * 1000
                # A short tail includes the output head and represents a different workload.
                if s["at"] < len(s["ids"]) or self.last_prefill is None:
                    self.last_prefill = count, max(elapsed_ms, 0.001)
                if budget_ms is not None:
                    result["telemetry"]["step_budget_ms"] = budget_ms
                    result["telemetry"]["prefill_width"] = width
            return result

    def advance(self, s, prefill_width):
        output = None
        if s["at"] < len(s["ids"]):
            phase = "prefill"
            start = s["at"]
            chunk = s["ids"][start : start + prefill_width]
            h, s["state"] = self.graph.forward(chunk, s["state"], consume=True)
            count = len(chunk)
            s["at"] += count
            boundary = not self.prefix_checkpoint_tokens or s["at"] % self.prefix_checkpoint_tokens == 0
            if boundary and s["at"] < len(s["ids"]) and self.can_share_prefix(s["task"], s["data"]):
                s["prefix_growth_mib"] = self.prefixes.remember(s["ids"][:s["at"]], self.graph.fork_state(s["state"]), self.graph.state_tensors(s["state"], include_pages=False),
                                       pooled=self.graph.state_tensors(s["state"], include_private=False))
            if s["task"] == "classify":
                s["hidden"].extend(
                    h[i - start].clone() for i in s["marks"] if start <= i < s["at"]
                )
            if s["at"] == len(s["ids"]):
                if s["task"] == "classify":
                    output = self.readout(s)
                elif s["task"] == "next-token":
                    output = self.observation(h[-1], s["data"])
                elif s["limit"]:
                    s["next"] = self.graph.weights.vocabulary(h[-1]).argmax().item()
                else:
                    output = {"token_ids": [], "text": ""}
        else:
            phase = "decode"
            word = s["next"]
            count = 0
            if word not in self.stop_ids:
                s["out"].append(word)
                count = 1
            if word in self.stop_ids or len(s["out"]) >= s["limit"]:
                output = {
                    "token_ids": s["out"],
                    "text": self.tok.decode(s["out"], skip_special_tokens=True),
                }
            else:
                extra, verified = (
                    self.verifier.advance(self, s, word)
                    if self.verifier
                    else (0, False)
                )
                count += extra
                if verified:
                    phase = "verify"
                    if len(s["out"]) == s["limit"]:
                        output = {
                            "token_ids": s["out"],
                            "text": self.tok.decode(s["out"], skip_special_tokens=True),
                        }
                else:
                    h, s["state"] = self.graph.forward([word], s["state"], consume=True)
                    s["next"] = self.graph.weights.vocabulary(h[-1]).argmax().item()
        if output is not None and s["task"] == "chat" and s["data"].get("return_usage"):
            output.update(
                usage=dict(input_tokens=len(s["ids"]), output_tokens=len(s["out"])),
                finish_reason="length" if len(s["out"]) == s["limit"] else "stop",
            )
        if self.device == "cuda":
            self.torch.cuda.synchronize()
        self.index_session(s)
        return dict(phase=phase, tokens=count, output=output, telemetry=self.telemetry(s, prefill_width),
                    **(self.decode_tail(s) if output is None else {}))

    def decode_tail(self, s):
        if (s["task"] != "chat" or s["at"] != len(s["ids"]) or self.verifier
                or self.elastic_cache):
            return {}
        remaining = 1 if s["next"] in self.stop_ids else s["limit"] - len(s["out"])
        return dict(next_phase="decode", remaining_steps=remaining)

    def ready(self, s):
        return (
            self.plan.get("decode_batch", 0) > 1
            and s["task"] == "chat"
            and s["at"] == len(s["ids"])
            and s["next"] is not None
            and s["next"] not in self.stop_ids
            and len(s["out"]) + 1 < s["limit"]
            and self.verifier is None
            and self.graph.memory is None
        )

    def tick_batch(self, ids):
        self.graph.weights.renewal.step_misses.clear()
        if self.graph.weights.graphs:
            self.graph.weights.graphs.missed_this_step.clear()
        sessions = [self.sessions[ident] for ident in ids]
        if (
            len(ids) > self.plan.get("decode_batch", 0)
            or len(set(ids)) != len(ids)
            or not all(self.ready(s) for s in sessions)
        ):
            raise ValueError("ineligible decode batch")
        pool = self.graph.pages
        if pool and pool.required_bytes(sum(self.append_bytes(s) for s in sessions)) > pool.budget:
            # Let each request compete for its own growth and deadline independently.
            return [dict(id=ident, ok=self.cache_wait(s) or
                         dict(phase="split_batch", tokens=0, output=None, telemetry=self.session_report(s)))
                    for ident, s in zip(ids, sessions)]
        tokens = [s["next"] for s in sessions]
        next_ids, states = self.graph.decode_many(
            tokens, [s["state"] for s in sessions], consume=True
        )
        replies = []
        for s, word, following, state in zip(sessions, tokens, next_ids, states):
            s["out"].append(word)
            s.update(state=state, next=following)
            self.index_session(s)
        for ident, s in zip(ids, sessions):
            metrics = self.telemetry(s)
            metrics["batch_requests"] = len(ids)
            replies.append(
                dict(
                    id=ident,
                    ok=dict(
                        phase="decode_batch", tokens=1, output=None, telemetry=metrics, **self.decode_tail(s)
                    ),
                )
            )
        return replies

    def pinned_weights(self):
        graphs = self.graph.weights.graphs
        return graphs.pinned_weight_storages() if graphs else frozenset()

    def trim_weights(self, domain, mib):
        if domain != self.accelerator or mib <= 0:
            raise ValueError("weight release unavailable for this domain")
        before_weights = self.graph.weights.renewal.sizes_before_trim()
        report = self.graph.weights.storage.trim_cuda_weights(mib, self.pinned_weights())
        self.graph.weights.renewal.record_release(before_weights, report)
        return report

    def reclaimable_prefix_bytes(self):
        if not self.prefixes:
            return 0
        active = self.session_storage.references
        return sum(size for key, size in self.prefixes.owned.items() if key not in active)

    def trim_memory(self, domain, mib, keep_page_quota=False):
        if domain == "cpu:0" and self.host_prefixes and mib > 0:
            return self.host_prefixes.trim(mib)
        graphs = self.graph.weights.graphs
        if (not self.elastic_cache and not graphs) or domain != self.accelerator or mib <= 0:
            raise ValueError("memory release unavailable for this domain")
        graph_report = None
        if graphs and graphs.owned_bytes:
            weights = self.graph.weights.storage.reclaimable("cuda", self.pinned_weights())
            other = weights
            if self.elastic_cache:
                other += self.graph.pages.releasable_bytes() + self.reclaimable_prefix_bytes()
            target = mib * 1048576
            if graphs.owned_bytes >= target or other < target:
                # If graph buffers alone cannot satisfy pressure, dropping all
                # graph references also makes the vocabulary weight evictable.
                graph_report = graphs.trim(target)
                mib -= graph_report["released_mib"]
                if mib <= 0:
                    return dict(graph_report, removed_weight_bytes=0)
        if self.elastic_cache:
            from runtime.placement import trim_cuda_memory
            before_weights = self.graph.weights.renewal.sizes_before_trim()
            report = trim_cuda_memory(self.graph.pages, self.prefixes, self.graph.weights.storage,
                                      self.pinned_weights(), mib, keep_page_quota)
            self.graph.weights.renewal.record_release(before_weights, report)
        else:
            report = self.trim_weights(domain, mib)
        if graph_report:
            report.setdefault("released_objects_mib", {}).update(graph_report.pop("released_objects_mib", {}))
            for key in ("released_mib", "allocator_returned_bytes"):
                report[key] += graph_report.pop(key)
            report.update(graph_report)
        return report

    def pool_report(self):
        pool = self.graph.pages
        report = {}
        domains = self.plan.get("lazy_session_domains")
        if domains:
            measured = self.session_storage.shared_bytes(self.prefixes.references if self.prefixes else ())
            report["shared_session_bytes"] = {
                d: measured["cuda:0" if d == self.accelerator else "cpu"] for d in domains
            }
        rows = {}
        if pool:
            rows[self.accelerator] = {"quota": pool.budget, "allocated": pool.allocated,
                                      "revocable_mib": pool.revocable_mib() if self.elastic_cache else 0}
        graphs = self.graph.weights.graphs
        if graphs and graphs.reservations is not None:
            row = rows.setdefault(self.accelerator, {"quota": 0, "allocated": 0, "revocable_mib": 0})
            row["quota"] += graphs.pool_quota_bytes()
            row["allocated"] += graphs.owned_bytes
        renewed = self.graph.weights.renewal.pool_bytes()
        if renewed is not None:
            row = rows.setdefault(self.accelerator, {"quota": 0, "allocated": 0, "revocable_mib": 0})
            quota, backed = renewed
            row["quota"] += quota
            row["allocated"] += backed
        if not rows:
            return report
        if self.prefixes:
            for placement in set(self.graph.placement):
                domain = self.accelerator if placement == "cuda" else "cpu:0"
                storage_device = "cuda:0" if placement == "cuda" else "cpu"
                row = rows.setdefault(domain, {"quota": 0, "allocated": 0})
                if self.elastic_cache:
                    row["revocable_mib"] += self.prefixes.revocable_mib()
                row["quota"] += self.prefixes.budget
                row["allocated"] += self.prefixes.owned_by_device[storage_device]
        if self.host_prefixes:
            index = self.host_prefixes.index
            rows["cpu:0"] = self.host_prefixes.pool_resources()
            report["host_prefix_cache"] = dict(entries=len(index.lru), writebacks=self.host_prefixes.writes,
                written_bytes=self.host_prefixes.written_bytes, write_ms=self.host_prefixes.write_ms)
        report["resident_pool_bytes"] = rows
        return report

    def telemetry(self, s, prefill_width=None):
        telemetry = {
            "decode_batch_ready": self.ready(s),
            "process_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / 1024,
            "activation_transfer_bytes": self.graph.transfer_bytes,
            "retained_weight_bytes": dict(self.graph.weights.storage.bytes_by_device),
            "transfers": self.graph.transfers.report(),
        }
        if self.graph.weights.dequantized_bytes:
            telemetry["weight_dequantization"] = self.graph.weights.dequant_report()
        if self.graph.pages is not None:
            telemetry["kv_pages"] = self.graph.pages.metrics()
        if self.can_share_prefix(s["task"], s["data"]):
            if "prefix_lookup" in s:
                telemetry["prefix_lookup"] = s.pop("prefix_lookup")
            telemetry.update(prefix_hit_tokens=s.get("prefix_hit_tokens", 0), prefix_entries=len(self.prefixes.lru),
                             prefix_snapshot_bytes=self.prefixes.used, prefix_evictions=self.prefixes.evictions)
        wanted = s.pop("prefix_growth_mib", 0)
        next_capture = self.prefix_checkpoint_tokens or prefill_width or self.plan["chunk"]
        if wanted and s["at"] + next_capture < len(s["ids"]):
            # Grants refill the page pool first. Ask only when another snapshot can use the space.
            telemetry["optional_cache_growth"] = {
                "domain": self.accelerator,
                "debt_target_mib": max(0, self.prefixes.lent_mib - wanted),
            }
        if (self.host_prefixes and "optional_cache_growth" not in telemetry
                and self.can_share_prefix(s["task"], s["data"])):
            target = self.host_prefixes.growth_target()
            if target is not None:
                telemetry["optional_cache_growth"] = {"domain": "cpu:0", "debt_target_mib": target}
        if self.device == "cuda":
            storage = self.graph.weights.storage
            demand = self.graph.weights.renewal.demand()
            if demand:
                telemetry["optional_resident_object"] = dict(domain=self.accelerator, **demand)
            reclaimable = storage.reclaimable("cuda", self.pinned_weights())
            telemetry["reclaimable_weight_mib"] = {self.accelerator: reclaimable // 1048576}
            if self.elastic_cache:
                prefix_bytes = self.reclaimable_prefix_bytes()
                telemetry["reclaimable_prefix_bytes"] = prefix_bytes
                telemetry["reclaimable_mib"] = {self.accelerator: (reclaimable + prefix_bytes + telemetry["kv_pages"]["releasable_bytes"]) // 1048576}
            telemetry["graph_pinned_weight_bytes"] = storage.bytes_by_device["cuda"] - reclaimable
            telemetry["cuda_peak_allocated_mib"] = (
                self.torch.cuda.max_memory_allocated() / 1048576
            )
        graphs = self.graph.weights.graphs
        if graphs:
            if graphs.entries:
                # All retained weights are eligible once their graph references retire.
                total = storage.bytes_by_device["cuda"] + graphs.owned_bytes
                if self.elastic_cache:
                    total += prefix_bytes + telemetry["kv_pages"]["releasable_bytes"]
                telemetry["reclaimable_mib"] = {self.accelerator: total // 1048576}
            wanted_graph = graphs.requested_object()
            if wanted_graph:
                telemetry["optional_resident_object"] = dict(domain=self.accelerator, **wanted_graph)
            telemetry.update(
                cuda_graph_owned_bytes=graphs.owned_bytes,
                cuda_graph_buckets=graphs.bucket_report(),
                cuda_graph_disabled_buckets=sorted(graphs.disabled.union(graphs.loans)),
                cuda_graph_replays=graphs.replays,
                cuda_graph_capture_ms=graphs.capture_ms,
            )
        if self.host_prefixes:
            telemetry.setdefault("reclaimable_mib", {})["cpu:0"] = self.host_prefixes.index.used // 1048576
        telemetry.update(self.session_report(s))
        telemetry.update(self.pool_report())
        return telemetry


def serve():
    worker = None
    fixed_pool = None
    for line in sys.stdin:
        op = None
        try:
            r = json.loads(line)
            op = r["op"]
            value = None
            if op == "hello":
                value = {"abi": 1, "bounded_snapshot_staging": True, "step_budget": True}
            elif op == "prepare_fixed_pool":
                from plugins.devices.cuda.fixed_pool import FixedPool
                fixed_pool = FixedPool(r["domain"], r["peak_mib"], r["outside_pool_mib"])
                value = {"prepared": True}
            elif op == "fixed_ready":
                boundary = worker.fixed_warmup()
                value = dict(fixed_pool.receipt(), boundary=boundary)
            elif op == "profile_memory":
                from plugins.devices.cuda.profile_memory import snapshot
                value = snapshot(r["domain"], r["reset"])
                if not r["reset"] and worker:
                    value["resident_pool"] = worker.pool_report().get("resident_pool_bytes", {}).get(r["domain"])
            elif op == "load":
                worker = Instance(r["plan"])
                value = worker.load_report
            elif op == "open":
                worker.open(r["request"])
            elif op == "revoke_pool":
                value = worker.revoke_pool(r["domain"], r["mib"])
            elif op == "renew_resident":
                graphs = worker.graph.weights.graphs
                if r["domain"] != worker.accelerator:
                    raise ValueError("no resident object on the requested domain")
                grant = r["mib"]
                if r["object"].startswith("weight/"):
                    weights = worker.graph.weights
                    if not weights.renewal.renew(r["object"].removeprefix("weight/"), grant, weights.load_cuda_weight):
                        grant = 0
                elif graphs is not None:
                    graphs.renew(r["object"], grant)
                else:
                    raise ValueError("unknown resident object")
                value = dict(object=r["object"], granted_mib=grant, **worker.pool_report())
            elif op == "grow_cache":
                value = worker.grow_cache(r["domain"], r["mib"])
            elif op == "trim_memory":
                value = worker.trim_memory(r["domain"], r["mib"], r.get("keep_page_quota", False))
                if worker.host_prefixes:
                    value.setdefault("reclaimable_mib", {})["cpu:0"] = worker.host_prefixes.index.used // 1048576
                value.update(worker.pool_report())
            elif op == "trim_weights":
                value = worker.trim_weights(r["domain"], r["mib"])
                value.update(worker.pool_report())
            elif op == "tick_batch":
                value = worker.tick_batch(r["ids"])
            elif op == "tick":
                value = worker.tick(r["id"], r.get("budget_ms"))
                if value["output"] is not None:
                    worker.release_session(r["id"])
                    value["telemetry"].update(worker.pool_report())
            elif op in ("export", "restore"):
                import checkpoint

                handler = checkpoint.export if op == "export" else checkpoint.restore
                value = handler(worker, r["id"], r["directory"], r.get("staging_bytes"))
                if op == "restore":
                    session = worker.sessions[r["id"]]
                    worker.index_session(session)
                    value.update(worker.session_report(session))
                    value.update(worker.pool_report())
            elif op == "cancel":
                worker.release_session(r["id"])
                value = worker.pool_report()
            elif op == "unload":
                worker = None
            else:
                raise ValueError("unknown operation")
            wire = encode_reply(op, r, {"ok": value},
                                worker.release_session if worker else None,
                                worker.pool_report if worker else None)
        except Exception as err:
            response = {"error": str(err)}
            if op == "open" and isinstance(err, PlanInputMismatch):
                response["error_kind"] = "plan_input_mismatch"
            elif isinstance(err, SessionBusy) and (op == "open" or (op == "restore" and r["id"] not in worker.sessions)):
                response.update(error_kind="session_busy", owner=err.owner)
            if fixed_pool is not None:
                response.update(fixed_pool.oom(err))
            wire = json.dumps(response, ensure_ascii=False)
        print(wire, flush=True)
        if op == "unload":
            break


if __name__ == "__main__":
    serve()

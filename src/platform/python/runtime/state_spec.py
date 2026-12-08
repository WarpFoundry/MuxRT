"""Per-layer state shape a model package declares; mirrors ``contracts::StateSpec``.

The package owns the declaration (``plan["state_spec"]``); runtime cache management owns
the budget derived from it. Plans without a declaration keep the ABI 1 path in which the
package reports ``session_mib``/``cache_growth_mib`` itself. This module must stay free of
device libraries: planners import it before any worker exists.
"""

import hashlib
import json
import math

MIB = 1 << 20
KINDS = ("paged_kv", "recurrent", "sliding")
_OPTIONAL = ("page_tokens", "window", "domain")


def _group(row, i):
    if not isinstance(row, dict) or row.get("kind") not in KINDS:
        raise ValueError(f"state group {i} needs kind in {KINDS}")
    group = {
        "kind": row["kind"],
        "layers": int(row.get("layers", 0)),
        "bytes_per_token": int(row.get("bytes_per_token", 0)),
        "bytes_per_seq": int(row.get("bytes_per_seq", 0)),
        "dtype": row.get("dtype") or "",
        "format": row.get("format") or "",
    }
    for key in _OPTIONAL:
        if row.get(key) is not None:
            group[key] = row[key] if key == "domain" else int(row[key])
    if group["layers"] <= 0:
        raise ValueError(f"state group {i} declares no layers")
    if not group["dtype"] or not group["format"]:
        raise ValueError(f"state group {i} needs dtype and format")
    kind = group["kind"]
    if kind == "paged_kv":
        if group.get("page_tokens", 0) <= 0:
            raise ValueError(f"paged_kv state group {i} needs page_tokens")
        if group["bytes_per_token"] <= 0:
            raise ValueError(f"paged_kv state group {i} needs bytes_per_token")
        if "window" in group:
            raise ValueError(f"paged_kv state group {i} cannot declare a window")
    elif kind == "sliding":
        if group.get("window", 0) <= 0:
            raise ValueError(f"sliding state group {i} needs window")
        if group["bytes_per_token"] <= 0:
            raise ValueError(f"sliding state group {i} needs bytes_per_token")
    else:
        if group["bytes_per_seq"] <= 0:
            raise ValueError(f"recurrent state group {i} needs bytes_per_seq")
        if group["bytes_per_token"] or "page_tokens" in group or "window" in group:
            raise ValueError(f"recurrent state group {i} cannot grow with tokens")
    return group


def parse(spec):
    """Validated, normalized groups; ``None`` for an undeclared spec."""
    if spec is None:
        return None
    groups = spec.get("groups") if isinstance(spec, dict) else None
    if not groups:
        raise ValueError("state_spec declares no groups")
    out, seen = [], set()
    for i, row in enumerate(groups):
        group = _group(row, i)
        key = (group["kind"], group["format"], group.get("domain"))
        if key in seen:
            raise ValueError(f"state group {i} repeats kind/format/domain of an earlier group")
        seen.add(key)
        out.append(group)
    return {"groups": out}


def group_bytes(group, tokens, seqs):
    if group["kind"] == "paged_kv":
        page = max(group["page_tokens"], 1)
        held = -(-tokens // page) * page
    elif group["kind"] == "sliding":
        held = min(tokens, group["window"])
    else:
        held = 0
    return (held * group["bytes_per_token"] + group["bytes_per_seq"]) * group["layers"] * seqs


def state_mib(plan, tokens, seqs, default_domain=None):
    """Whole MiB per domain for ``seqs`` sequences of up to ``tokens`` tokens, or ``None``
    when the plan keeps package-reported figures."""
    spec = parse(plan.get("state_spec"))
    if spec is None:
        return None
    if default_domain is None:
        default_domain = next(iter(plan.get("resident_mib") or {}), "")
    total = {}
    for group in spec["groups"]:
        domain = group.get("domain", default_domain)
        total[domain] = total.get(domain, 0) + group_bytes(group, tokens, seqs)
    return {domain: math.ceil(n / MIB) for domain, n in sorted(total.items())}


def canonical(spec):
    """Same text as ``StateSpec::canonical`` in Rust."""
    return json.dumps(parse(spec), sort_keys=True, separators=(",", ":"))


def digest(spec):
    """``state_spec_digest`` for load receipts and checkpoint identity; ``None`` if undeclared."""
    if spec is None:
        return None
    return hashlib.sha256(canonical(spec).encode()).hexdigest()

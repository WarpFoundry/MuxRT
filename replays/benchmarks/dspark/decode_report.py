"""Compare paired wall-clock decode rates using the first generated token as the boundary."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import random
import statistics


def trace_bytes(path):
    raw = path.read_bytes()
    return gzip.decompress(raw) if path.suffix == ".gz" else raw


def load(path, raw=None):
    result = {}
    for line in (trace_bytes(path) if raw is None else raw).splitlines():
        row = json.loads(line)
        key = row['id'], row['repeat']
        n, seconds = row['decode_tokens'], row['decode_elapsed_s']
        if key in result or n != len(row['token_ids'][0]) - 1 or n < 0:
            raise ValueError(f'invalid output or duplicate trial: {key}')
        if not 0 <= seconds <= row['elapsed_s'] or (seconds > 0) != (n > 0):
            raise ValueError(f'invalid time window: {key}')
        result[key] = row
    if not result:
        raise ValueError(f'empty trace: {path}')
    return result


def throughput(rows):
    seconds = sum(row['decode_elapsed_s'] for row in rows)
    if not seconds:
        raise ValueError("throughput requires at least one token after prefill")
    return sum(row['decode_tokens'] for row in rows) / seconds


def by_source(rows):
    groups = {}
    total_seconds = sum(row['decode_elapsed_s'] for row in rows.values())
    for (prompt, _), row in rows.items():
        source = prompt.partition('/')[0]
        group = groups.setdefault(source, dict(decode_tokens=0, decode_seconds=0., verification_steps=0))
        group['decode_tokens'] += row['decode_tokens']
        group['decode_seconds'] += row['decode_elapsed_s']
        group['verification_steps'] += row.get('verification_steps', 0)
    for group in groups.values():
        tokens, seconds, steps = group['decode_tokens'], group['decode_seconds'], group['verification_steps']
        group.update(decode_tok_s=tokens / seconds if seconds else None,
                     fraction_of_decode_time=seconds / total_seconds,
                     tokens_per_verification=tokens / steps if steps else None)
    return groups


def paired(reference, candidate):
    if reference.keys() != candidate.keys():
        raise ValueError('reference and candidate must cover identical prompts and repeats')
    prompt_pairs = {}
    exact = 0
    for key, ref in reference.items():
        row = candidate[key]
        if ref['input_ids'] != row['input_ids']:
            raise ValueError(f'unmatched inputs: {key}')
        counts = prompt_pairs.setdefault(key[0], [0, 0., 0, 0.])
        for i, item in enumerate((ref, row)):
            counts[2*i] += item['decode_tokens']
            counts[2*i+1] += item['decode_elapsed_s']
        exact += ref['token_ids'] == row['token_ids']
    rng = random.Random(117)
    groups = list(prompt_pairs.values())
    ratios = []
    for _ in range(4000):
        b, bt, c, ct = map(sum, zip(*rng.choices(groups, k=len(groups))))
        if b and c:
            ratios.append((c/ct)/(b/bt))
    ci = statistics.quantiles(ratios, n=40, method='inclusive')
    return dict(ratio=throughput(candidate.values()) / throughput(reference.values()),
                paired_prompt_bootstrap_95=[ci[0], ci[-1]], exact_requests=exact,
                requests=len(reference), distinct_prompts=len(groups))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('traces', nargs='+', metavar='ARM=TRIALS')
    parser.add_argument('--compare-to', action='append', default=[], metavar='ARM',
                        help='also report paired speed and token agreement against this measured arm')
    parser.add_argument('--official-candidate', action='append', default=[], metavar='ARM',
                        help='compare against the fastest measured official arm on this same panel')
    parser.add_argument('--by-source', action='store_true', help='include throughput and time share by prompt source')
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    arms, hashes = {}, {}
    for spec in args.traces:
        name, value = spec.split('=', 1)
        source = Path(value)
        if name in arms:
            parser.error(f'duplicate arm: {name}')
        raw = trace_bytes(source)
        arms[name] = load(source, raw)
        (args.destination / f'{name}.jsonl.gz').write_bytes(gzip.compress(raw, mtime=0))
        hashes[name] = hashlib.sha256(raw).hexdigest()
    selection = {}
    if args.official_candidate:
        if "official" in arms or set(args.official_candidate).difference(arms):
            parser.error("supply separately named traces for all official candidates")
        chosen = max(args.official_candidate, key=lambda name: throughput(arms[name].values()))
        arms["official"] = arms[chosen]
        hashes["official"] = hashes[chosen]
        (args.destination / "official.jsonl.gz").write_bytes((args.destination / f"{chosen}.jsonl.gz").read_bytes())
        selection = dict(reference_selection=dict(candidates=args.official_candidate, selected=chosen,
                                                  criterion="highest measured aggregate decode throughput"))
    references = list(dict.fromkeys(['official', 'ar', *args.compare_to]))
    missing = set(references).difference(arms)
    if missing:
        parser.error('missing reference traces: ' + ', '.join(sorted(missing)))
    summary = {name: dict(decode_tok_s=throughput(rows.values()),
                          decode_tokens=sum(r['decode_tokens'] for r in rows.values()),
                          request_output_tok_s=(sum(len(r['token_ids'][0]) for r in rows.values())
                                                / sum(r['elapsed_s'] for r in rows.values())),
                          ratios={base: paired(arms[base], rows) for base in references})
               for name, rows in arms.items()}
    if args.by_source:
        for name, rows in arms.items():
            summary[name]['by_source'] = by_source(rows)
    (args.destination / 'report.json').write_text(json.dumps(dict(arms=summary, sha256=hashes, **selection), indent=2) + '\n')


if __name__ == '__main__':
    main()

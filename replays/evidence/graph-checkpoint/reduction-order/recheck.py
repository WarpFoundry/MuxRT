"""Check the paired BF16 diagnostic without loading models."""
import gzip
import hashlib
import json
from pathlib import Path

here = Path(__file__).resolve().parent


def read(path):
    with gzip.open(str(path) + '.json.gz') as f:
        return json.load(f)


for name in ('smol', 'qwen'):
    suite = here.parent / 'bounded-prefill' / name
    old = read(here.parent / 'native-forward' / (name + '-report'))
    report, source, quality, timing, audit, reference = [
        read(here / (name + '-' + key))
        for key in ('report', 'single', 'quality', 'timing', 'verified', 'generations')]
    assert report['sources'] == source['sources']
    assert report['panel'] == quality['panel'] == source['inputs_sha256'][0] == old['panel']
    scores = [r['top_scores'] for r in report['rows']]
    winners = [r[0][0] for r in scores]
    assert len(scores) == 384 and len(source['controls']) == 3
    for control in source['controls']:
        assert control['top8_sha256'] == hashlib.sha256(json.dumps(scores).encode()).hexdigest()
        assert control['ids'] == winners
    print(name, 'changed first IDs', sum(r['top_scores'][0][0] != i
                                       for r, i in zip(old['rows'], winners, strict=True)))
    answers = quality['answers']
    assert answers['onnx'] == answers['pt2']
    print('incremental vs full', sum(a != b for a, b in zip(answers['onnx'], winners, strict=True)))
    labels = read(suite / 'labels' if name == 'smol' else here.parents[1] / 'agent-mix/channel/labels')
    assert labels['prefix'] == quality['panel']
    gold = [labels['letters'][row['answer']] for row in labels['rows']]

    def correct(ids):
        return {i for i, (x, y) in enumerate(zip(ids, gold, strict=True)) if x == y}

    ours = correct(answers['onnx'])
    for peer in ('vllm', 'sglang'):
        theirs = correct(read(suite / (peer + '-answers'))['answers'][peer])
        print(peer, len(ours), len(theirs), 'lost', sorted(theirs - ours))
    runs = timing['runs']
    assert len(reference['samples']) == 24
    for kind, trace in [('native', old), ('body', report)]:
        rows = runs['onnx-' + kind]['samples']
        for fmt in ('pt2', 'onnx'):
            run = runs[fmt + '-' + kind]
            assert run['worker'] == trace['worker'] and run['weights'] == audit['weights_sha256']
            assert run['manifest'] == quality['manifest']
            for row, other, ref in zip(rows, run['samples'], reference['samples'], strict=True):
                assert row['ids'] == other['ids'] and len(row['ids']) == 16
                for key in ('case', 'length'):
                    assert row[key] == other[key] == ref[key]
        print(kind, 'different sequences', sum(r['ids'] != ref['ids']
              for r, ref in zip(rows, reference['samples'], strict=True)))

"""Time proposal and target verification on the decode stream of a staged eager package."""
import argparse
import importlib
import json
from pathlib import Path
import sys

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('package', type=Path)
    parser.add_argument('panel', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    root = args.package.resolve()
    sys.path.insert(0, str(root.parent))
    manifest = json.loads((root / 'muxrt_model.json').read_text())
    options = manifest['targets']['cuda'][1]['speculative_decoding']['options']
    package = importlib.import_module(root.name + '.target')
    target = package.load(dict(root=root, device='cuda:0'))
    if hasattr(target, 'open_dspark_verifier'):
        raise ValueError('target-forward instrumentation requires an eager verifier package')
    plugin = importlib.import_module(root.name + '.dspark').bind(target, dict(root=root), options)
    stops = target.speculative_target.generation_config.eos_token_id
    if isinstance(stops, int):
        stops = [stops]
    rows = [json.loads(line) for line in args.panel.read_text().splitlines()]

    def drive(row):
        session = plugin.open('spec-generate', dict(input_ids=row['input_ids'][0], max_new_tokens=row.get('max_new_tokens',64),
                                                    stop_ids=stops, temperature=0))
        try:
            while 'output' not in (step := plugin.step(session)):
                pass
            return step['output']
        finally:
            session.close()

    for row in rows[:4]:
        drive(row)

    stages = {}
    def clock():
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def measure(owner, name, tag):
        original = getattr(owner, name)
        def timed(*args, **kwargs):
            start = clock()
            result = original(*args, **kwargs)
            stages.setdefault(tag, []).append((start, clock()))
            return result
        setattr(owner, name, timed)

    measure(plugin, 'propose', 'draft')
    measure(plugin.decoder, 'forward', 'target')
    measure(plugin.draft, '_forward_backbone', 'draft_body')
    measure(plugin.draft, 'compute_logits', 'draft_vocabulary')
    if plugin.selector is not None:
        measure(plugin, 'selector', 'draft_selection')
    result = []
    for row in rows:
        stages.clear()
        output = drive(row)
        torch.cuda.synchronize()
        stages['target'] = stages['target'][1:]  # first target forward is prefill
        if not len(stages['target']) == output['verification_steps'] == len(stages.get('draft', [])):
            raise ValueError('decode round count disagrees with sampled boundaries')
        result.append(dict(id=row['id'], steps=output['verification_steps'], tokens=len(output['token_ids'])-1,
                           stage_ms={k:sum(a.elapsed_time(b) for a,b in pairs) for k,pairs in stages.items()}))
    args.output.write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()

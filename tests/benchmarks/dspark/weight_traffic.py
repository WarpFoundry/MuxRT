"""Estimate the verification ceiling when every active projection streams from device memory."""
import argparse
import ctypes
import json
from pathlib import Path
import struct


def projection_bytes(root):
    cfg = json.loads((root / 'config.json').read_text())
    if cfg.get('model_type') != 'qwen3':
        raise ValueError('this estimate covers dense Qwen3 only')
    sizes = {}
    for path in root.glob('*.safetensors'):
        with path.open('rb') as file:
            header = json.loads(file.read(struct.unpack('<Q', file.read(8))[0]))
        for name, info in header.items():
            if name != '__metadata__':
                start, end = info['data_offsets']
                sizes[name] = end - start
    head = 'lm_head.weight' if 'lm_head.weight' in sizes else 'model.embed_tokens.weight'
    if head == 'model.embed_tokens.weight' and not cfg['tie_word_embeddings']:
        raise ValueError('cannot identify the output projection')
    return sizes[head] + sum(n for k, n in sizes.items() if k.startswith('model.layers.')
                             and k.endswith(('proj.weight', 'proj.weight_scale_inv')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', type=Path)
    parser.add_argument('draft', type=Path)
    args = parser.parse_args()
    cuda = ctypes.CDLL('libcuda.so.1')
    if cuda.cuInit(0):
        raise RuntimeError('CUDA initialization failed')
    def attribute(index):
        out = ctypes.c_int()
        if cuda.cuDeviceGetAttribute(ctypes.byref(out), index, 0):
            raise RuntimeError(f'CUDA attribute {index} unavailable')
        return out.value
    clock_khz, bus_bits, cache = map(attribute, (36, 37, 38))
    bandwidth = 2 * clock_khz * 1000 * bus_bits / 8
    size = projection_bytes(args.target)
    span = json.loads((args.draft / 'config.json').read_text())['block_size'] + 1
    if size <= cache:
        raise ValueError('streaming bound requires matrices larger than L2')
    seconds = (size - cache) / bandwidth
    print(json.dumps(dict(target=args.target.name, draft=args.draft.name, peak_memory_clock_khz=clock_khz,
                          bus_bits=bus_bits, l2_bytes=cache, projection_bytes=size, peak_bytes_s=bandwidth,
                          max_tokens_per_round=span, optimistic_target_only_ms=seconds*1000,
                          optimistic_decode_tok_s=span/seconds), indent=2))


if __name__ == '__main__':
    main()

"""Local-only, explicit TensorRT preparation. Never compile from a WebSocket request."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'native'))
from tensorrt_profiles import DEFAULT_INPUT_SHAPES, parse_custom_shape
from rtx_runtime import bindings, check_gpu


def requested_shapes(values, all_shapes=False):
    shapes = list(DEFAULT_INPUT_SHAPES) if all_shapes else []
    for value in values:
        shape = parse_custom_shape(value)
        if shape not in shapes:
            shapes.append(shape)
    # performance preset, including every adaptive fallback for 16:9
    return shapes or list(DEFAULT_INPUT_SHAPES[-3:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', action='append', help='Repeat for multiple models, default adore')
    parser.add_argument('--shape', action='append', default=[], help='Exact WIDTHxHEIGHT, repeatable')
    parser.add_argument('--all-shapes', action='store_true')
    parser.add_argument('--probe', action='store_true', help='Check GPU and runtime without building')
    args = parser.parse_args()
    try:
        shapes = requested_shapes(args.shape, args.all_shapes)
    except ValueError as error:
        parser.error(str(error))
    import torch
    print(json.dumps(check_gpu(torch, bindings())))
    if args.probe:
        return
    from model_registry import build_registry
    registry = build_registry(ROOT)
    os.environ['ANIMESCALER_TRT_BUILD'] = '1'
    for name in dict.fromkeys(args.model or ['adore']):
        if name not in registry.entries:
            parser.error(f'Missing local model {name}. Run npm run setup:models and npm run setup:fp16.')
        model = registry.load(name, backend='tensorrt', root=ROOT)
        try:
            for width, height in shapes:
                model.prepare((1, 3, height, width))
                print(f'OK {name} {width}x{height}', flush=True)
        finally:
            registry.unload(name)


if __name__ == '__main__':
    main()

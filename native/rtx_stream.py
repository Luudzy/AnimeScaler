"""Measure the running loopback service and compare two GPU outputs to ONNX CPU."""
import argparse
import asyncio
import json
import math
from pathlib import Path
import sys
import time

import aiohttp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'native'))
from protocol import HEADER, MAGIC
from qualify_rtx import Samples, pattern
from tensorrt_profiles import parse_custom_shape


def reference(model, pixels):
    x = pixels[..., :3].transpose(2,0,1)[None].astype(np.float16)/np.float16(255)
    y = model.infer(x.astype(np.float32))
    if not np.isfinite(y).all():
        raise RuntimeError('Non-finite reference')
    return np.rint(np.clip(y[0],0,1)*255).astype(np.uint8).transpose(1,2,0)


async def probe(socket, model, size, count, oracle):
    width, height = size
    info = await socket.receive_json(timeout=15)
    if (info.get('backend'), info.get('model'), info.get('transport'), info.get('protocol')) != ('tensorrt',model,'rgb',1):
        raise RuntimeError('Unexpected service')
    if info['revisions'][model] != oracle.artifact['sha256']:
        raise RuntimeError('Different ONNX revisions')
    await socket.send_json({'type':'profile-check','model':model,'shapes':[list(size)]})
    availability = await socket.receive_json(timeout=30)
    if availability.get('available') is not True or availability.get('shapes') != [list(size)]:
        raise RuntimeError('Prepare the requested profile first')
    pixels = pattern(width, height)
    samples = Samples()
    errors = []
    for index in range(count+3):
        # Exactly one deliberate duplicate following the first frame.
        if index != 1:
            pixels[0,:4,0] = np.frombuffer(index.to_bytes(4,'little'),dtype=np.uint8)
        request = HEADER.pack(MAGIC,index,width,height,width*2,height*2) + pixels.tobytes()
        started = time.perf_counter()
        await socket.send_bytes(request)
        timing = await socket.receive_json(timeout=60)
        if 'errorCode' in timing:
            raise RuntimeError('Renderer rejected frame')
        response = await socket.receive_bytes(timeout=60)
        elapsed = (time.perf_counter()-started)*1000
        duplicate = index == 1
        magic = 0x34435341 if duplicate else 0x33435341
        expected = HEADER.pack(magic,index,width*2,height*2,width*2,height*2)
        if not response.startswith(expected) or len(response) != HEADER.size + (0 if duplicate else width*height*12):
            raise RuntimeError('Invalid frame identity or repeat response')
        if timing['reused'] != duplicate:
            raise RuntimeError('Unexpected frame reuse')
        if duplicate:
            continue
        if index < 3:
            rgb = np.frombuffer(response, np.uint8, offset=HEADER.size).reshape(height*2,width*2,3)
            expected_rgb = reference(oracle, pixels)
            diff = rgb.astype(np.float32) - expected_rgb
            mse = float(np.mean(diff**2))
            errors.append(dict(mae=float(np.mean(abs(diff))), maximum=int(abs(diff).max()),
                               psnrDb=10*math.log10(255**2/mse) if mse else None, exact=mse == 0))
        else:
            samples.add(dict(socketMs=elapsed, serverMs=timing['processingMs'],
                             outsideServerMs=max(0,elapsed-timing['processingMs']),
                             inferenceMs=timing['gpu']['inferenceMs']))
    return dict(model=model, provider=info.get('provider'), sha256=oracle.artifact['sha256'],
                size=size, frames=count, stages=samples.summary(), referenceErrors=errors, presentedFps=None)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['adore','animejanai'], default='adore')
    parser.add_argument('--shape', type=parse_custom_shape, default='320x180')
    parser.add_argument('--frames', type=int, default=60)
    args = parser.parse_args()
    if not 1 <= args.frames <= 100000:
        parser.error('Expected 1..100000 frames')
    from model_registry import build_registry
    registry = build_registry(ROOT)
    config = json.loads((ROOT/'native/connection.json').read_text())
    if config['url'] != 'http://127.0.0.1:8766':
        raise RuntimeError('Expected local TensorRT service')
    model = registry.load(args.model, backend='onnx')
    try:
        async with aiohttp.ClientSession() as client:
            async with client.ws_connect('http://127.0.0.1:8766/stream',
                    params={'model':args.model,'transport':'rgb','repeat':'1'}, max_msg_size=32<<20) as socket:
                await socket.send_str(config['token'])
                result = await probe(socket, args.model, args.shape, args.frames, model)
                print(json.dumps(result, indent=2, allow_nan=False))
                if any(item['mae'] > 1 or item['maximum'] > 8 for item in result['referenceErrors']):
                    raise RuntimeError('Exceeded screening thresholds versus CPU reference')
    finally:
        registry.unload(args.model)


if __name__ == '__main__':
    asyncio.run(main())

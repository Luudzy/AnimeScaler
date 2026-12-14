"""Run the real renderer on deterministic, non-repeated synthetic inputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'native'))
from protocol import HEADER, MAGIC
from rtx_runtime import bindings, check_gpu, publish
from tensorrt_profiles import parse_custom_shape


class Samples:
    """Bounded reservoir for long runs, exact totals and maxima."""
    def __init__(self, capacity=16384):
        self.capacity = capacity
        self.rng = random.Random(5060)
        self.rows = []
        self.count = 0
        self.totals = {}
        self.peaks = {}

    def add(self, row):
        if self.count and row.keys() != self.totals.keys():
            raise ValueError('Incomplete measurement')
        for key, value in row.items():
            if not np.isfinite(value) or value < 0:
                raise ValueError('Invalid timing')
            self.totals[key] = self.totals.get(key, 0) + value
            self.peaks[key] = max(value, self.peaks.get(key, 0))
        self.count += 1
        if len(self.rows) < self.capacity:
            self.rows.append(row)
        else:
            index = self.rng.randrange(self.count)
            if index < self.capacity:
                self.rows[index] = row

    def summary(self):
        if not self.count:
            raise ValueError('No completed frames')
        result = {}
        for key, total in self.totals.items():
            p50, p95, p99 = np.percentile([row[key] for row in self.rows], [50, 95, 99])
            result[key] = dict(mean=total/self.count, p50=p50, p95=p95, p99=p99, maximum=self.peaks[key])
        return result


def pattern(width, height):
    return np.random.default_rng(5060).integers(0, 256, (height, width, 4), dtype=np.uint8)


def render(renderer, pixels, index, model, target):
    height, width = pixels.shape[:2]
    ow, oh = target
    pixels[0, :4, 0] = np.frombuffer(index.to_bytes(4, 'little'), dtype=np.uint8)
    request = HEADER.pack(MAGIC, index, width, height, ow, oh) + pixels.tobytes()
    response, ms = renderer.render(request, model, 'rgb')
    if HEADER.unpack_from(response) != (0x33435341, index, ow, oh, ow, oh) or len(response) != HEADER.size + ow*oh*3:
        raise RuntimeError('Unexpected frame response')
    if renderer.last_reused or not renderer.last_gpu:
        raise RuntimeError('Unexpected reuse or missing CUDA timing')
    return response, ms


def measure(renderer, model, size, target, seconds, graphs, cuda):
    pixels = pattern(*size)
    renderer.lane.graphs = graphs
    renderer.shape = None
    first = time.perf_counter()
    hashes = []
    for index in range(8):
        # Vary the entire image during parity tests, catching stale graph outputs.
        pixels ^= np.uint8(17 + index)
        response, _ = render(renderer, pixels, index, model, target)
        if index == 0:
            cold = (time.perf_counter()-first)*1000
        hashes.append(hashlib.sha256(memoryview(response)[HEADER.size:]).hexdigest())
    if renderer.last_gpu['graph'] != graphs:
        raise RuntimeError('Requested graph mode not active for this profile')
    if len(set(hashes)) < 2:
        raise RuntimeError('Output is constant on changing inputs')
    cuda.reset_peak_memory_stats()
    initial_free = cuda.mem_get_info()[0]
    min_free = initial_free
    samples = Samples()
    started = time.perf_counter()
    while not samples.count or time.perf_counter() - started < seconds:
        response, ms = render(renderer, pixels, samples.count+8, model, target)
        stages = {k: v for k, v in renderer.last_gpu.items() if k not in ('graph', 'freeRatio')}
        samples.add(dict(rendererMs=ms, **stages))
        if samples.count % 30 == 1:
            min_free = min(min_free, cuda.mem_get_info()[0])
    elapsed = time.perf_counter() - started
    end_free, total = cuda.mem_get_info()
    return dict(graph=graphs, firstFrameMs=cold, warmupFrames=8, paritySha256=hashes,
                frames=samples.count, elapsedSeconds=elapsed, harnessFps=samples.count/elapsed,
                presentedFps=None, stages=samples.summary(), quantileSamples=len(samples.rows),
                torchPeakBytes=cuda.max_memory_allocated(), deviceUsedPeakSampleBytes=total-min(min_free,end_free),
                deviceUsedGrowthBytes=initial_free-end_free)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='adore')
    parser.add_argument('--shape', default='640x360', type=parse_custom_shape)
    parser.add_argument('--output-size', help='WIDTHxHEIGHT, defaults to 2x')
    parser.add_argument('--seconds', type=int, default=30)
    parser.add_argument('--compare-graphs', action='store_true')
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.seconds < 1 or args.report.exists():
        parser.error('Choose positive duration and a new output path')
    target = tuple(map(int, args.output_size.lower().split('x'))) if args.output_size else tuple(2*d for d in args.shape)
    if len(target) != 2 or any(v < 2 or v > 3840 or v % 2 for v in target) or target[0]*target[1] > 3840*2160:
        parser.error('Unsupported output dimensions')
    os.environ.update(ANIMESCALER_BACKEND='tensorrt', ANIMESCALER_TRT_BUILD='0')
    import torch
    from server import Renderer
    gpu = check_gpu(torch, bindings())
    try:
        gpu['driverVersions'] = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],
            text=True, timeout=5).splitlines()
    except (OSError, subprocess.SubprocessError):
        gpu['driverVersions'] = None
    renderer = Renderer()
    try:
        renderer.select_model(args.model)
        report = dict(hardware=gpu, model=args.model, sha256=renderer.model.artifact['sha256'],
                      shape=args.shape, target=target, scope='synthetic renderer only, no browser or socket')
        report['eager'] = measure(renderer, args.model, args.shape, target, args.seconds, False, torch.cuda)
        if args.compare_graphs:
            report['graph'] = measure(renderer, args.model, args.shape, target, args.seconds, True, torch.cuda)
            report['exactParity'] = report['eager']['paritySha256'] == report['graph']['paritySha256']
        args.report.parent.mkdir(exist_ok=True, parents=True)
        publish(args.report, json.dumps(report, indent=2, allow_nan=False).encode())
        if report.get('exactParity') is False:
            raise RuntimeError('CUDA Graph parity failed. Keep graphs disabled.')
        print(args.report)
    finally:
        renderer.close()


if __name__ == '__main__':
    main()

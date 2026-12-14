"""Offline, constant-frame-rate desktop pipeline experiment. Local files, video only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'native'))
from protocol import HEADER, MAGIC
from tensorrt_profiles import parse_custom_shape


def pipeline(read, process, present, fps, realtime=False, clock=time.perf_counter, sleep=time.sleep):
    """One frame decoding, one in the caller-owned context and one at the sink."""
    with ThreadPoolExecutor(1) as decoder, ThreadPoolExecutor(1) as sink:
        decoded = decoder.submit(read)
        delivery = None
        count = dropped = 0
        start = clock()
        while True:
            pixels = decoded.result()
            if pixels is None:
                break
            index = count
            count += 1
            decoded = decoder.submit(read)
            pts = index / fps
            if realtime:
                delay = start + pts - clock()
                if delay > 0:
                    sleep(delay)
                elif index and -delay > 1/fps:
                    dropped += 1
                    continue
            result = process(index, pixels)
            if delivery is not None:
                delivery.result()
            delivery = sink.submit(present, index, pts, result)
        if delivery is not None:
            delivery.result()
        if count == 0:
            raise RuntimeError('No frames decoded')
        return dict(decoded=count, submitted=count-dropped, dropped=dropped, elapsedSeconds=clock()-start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('--shape', type=parse_custom_shape, default='640x360')
    parser.add_argument('--fps', type=int, choices=range(1,121), default=24, metavar='FPS')
    parser.add_argument('--model', default='animejanai')
    parser.add_argument('--backend', choices=['tensorrt','onnx'], default='tensorrt')
    parser.add_argument('--preview', action='store_true', help='Send RGB frames to local ffplay')
    parser.add_argument('--realtime', action='store_true', help='Skip inputs more than one frame behind')
    args = parser.parse_args()
    if not args.video.is_file():
        parser.error('Local video required')
    w,h = args.shape
    from model_registry import build_registry
    registry = build_registry(ROOT)
    if args.model not in registry.entries or registry.get(args.model).native_scale != 2:
        parser.error('A registered 2x ONNX model is required')
    if args.backend == 'onnx':
        model = registry.load(args.model, backend='onnx')
        def process(index, pixels):
            rgba = np.frombuffer(pixels, np.uint8).reshape(h,w,4)
            x = rgba[..., :3].transpose(2,0,1)[None].astype(np.float16)/np.float16(255)
            y = model.infer(x.astype(np.float32))
            if y.shape != (1,3,h*2,w*2) or not np.isfinite(y).all():
                raise ValueError('Invalid ONNX output')
            return np.rint(np.clip(y[0],0,1)*255).astype(np.uint8).transpose(1,2,0).tobytes()
        def release():
            registry.unload(args.model)
    else:
        os.environ.update(ANIMESCALER_BACKEND='tensorrt', ANIMESCALER_TRT_BUILD='0')
        from server import Renderer
        renderer = Renderer()
        def process(index, pixels):
            request = HEADER.pack(MAGIC,index,w,h,w*2,h*2) + pixels
            output, _ = renderer.render(request, args.model, 'rgb')
            if HEADER.unpack_from(output) != (0x33435341,index,w*2,h*2,w*2,h*2):
                raise ValueError('Unexpected RGB response')
            return memoryview(output)[HEADER.size:]
        release = renderer.close

    digest = hashlib.sha256()
    video = player = None
    try:
        video = subprocess.Popen(['ffmpeg','-nostdin','-loglevel','error','-xerror','-protocol_whitelist','file,pipe',
            '-i',str(args.video.resolve()),'-an','-vf',f'fps={args.fps},scale={w}:{h}',
            '-pix_fmt','rgba','-f','rawvideo','pipe:1'], stdout=subprocess.PIPE)
        if args.preview:
            player = subprocess.Popen(['ffplay','-loglevel','error','-autoexit','-f','rawvideo',
                '-pixel_format','rgb24','-video_size',f'{2*w}x{2*h}','-framerate',str(args.fps),'pipe:0'], stdin=subprocess.PIPE)
        def read():
            pixels = video.stdout.read(w*h*4)
            if pixels and len(pixels) != w*h*4:
                raise RuntimeError('Truncated decoder frame')
            return pixels or None
        def present(index, pts, pixels):
            digest.update(pixels)
            if player:
                player.stdin.write(pixels)
        report = pipeline(read, process, present, args.fps, args.realtime)
        if video.wait() != 0:
            raise RuntimeError('FFmpeg failed')
        if player:
            player.stdin.close()
            if player.wait() != 0:
                raise RuntimeError('ffplay failed')
        print(json.dumps(dict(**report, backend=args.backend, model=args.model, shape=args.shape,
                              fps=args.fps, rgbSha256=digest.hexdigest(), presentedFps=None)))
    finally:
        for child in (video, player):
            if child:
                if child.poll() is None:
                    child.kill()
                child.wait()
                for stream in (child.stdin, child.stdout):
                    if stream:
                        stream.close()
        release()


if __name__ == '__main__':
    main()

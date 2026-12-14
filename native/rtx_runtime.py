"""Runtime policy shared by the local compiler, qualification and server."""
import hashlib
import importlib
import os
from functools import lru_cache
from pathlib import Path
import tempfile

MIB = 1 << 20
PRESETS = {'eco': 256, 'balanced': 512, 'quality': 1024, 'maximum': 2048}


def provider():
    selected = os.getenv('ANIMESCALER_TRT_PROVIDER', 'tensorrt')
    if selected not in ('tensorrt', 'tensorrt_rtx'):
        raise ValueError('ANIMESCALER_TRT_PROVIDER must be tensorrt or tensorrt_rtx')
    return selected


def bindings():
    name = provider()
    trt = importlib.import_module(name)
    if name == 'tensorrt' and not trt.__version__.startswith(('10.', '11.')):
        raise RuntimeError('Conventional backend requires TensorRT 10.x or 11.x')
    return trt


def workspace_mib(total_mib, env):
    preset = env.get('ANIMESCALER_RTX_PRESET', 'balanced')
    if preset not in PRESETS:
        raise ValueError('Unknown RTX memory preset')
    limit = int(env.get('ANIMESCALER_TRT_WORKSPACE_MB', PRESETS[preset]))
    if not 64 <= limit <= 4096:
        raise ValueError('Workspace must be 64..4096 MiB')
    return min(limit, max(64, total_mib // 8))


def check_gpu(torch, trt):
    if not torch.cuda.is_available() or not torch.version.cuda or torch.version.hip:
        raise RuntimeError('CUDA unavailable. Check NVIDIA driver and PyTorch CUDA wheel.')
    cuda = torch.cuda
    sm = cuda.get_device_capability()
    version = tuple(map(int, torch.version.cuda.split('.')[:2]))
    if sm == (12, 0) and version < (12, 8):
        raise RuntimeError('SM 120 requires PyTorch built for CUDA 12.8 or later')
    # A metadata check alone cannot detect missing kernels or incompatible DLLs.
    probe = torch.ones((16, 16), device='cuda', dtype=torch.float16)
    if (probe @ probe)[0, 0].item() != 16:
        raise RuntimeError('CUDA FP16 probe failed')
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    if runtime is None:
        raise RuntimeError('TensorRT initialization failed')
    free, total = cuda.mem_get_info()
    return dict(gpu=cuda.get_device_name(), sm=list(sm), torch=torch.__version__,
                cuda=torch.version.cuda, provider=provider(), version=trt.__version__,
                freeMiB=free // MIB, totalMiB=total // MIB,
                workspaceMiB=workspace_mib(total // MIB, os.environ))


@lru_cache(maxsize=64)
def _digest(path, identity):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(MIB), b''):
            digest.update(block)
    if identity != _identity(path):
        raise RuntimeError('Model changed during hashing')
    return digest.hexdigest()


def _identity(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def model_digest(path):
    path = Path(path).resolve()
    return _digest(path, _identity(path))


def publish(path, payload):
    # Never expose a partial engine, including when two local compilers race.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix='.tmp') as f:
        temp = Path(f.name)
        try:
            f.write(payload)
            f.close()
            os.replace(temp, path)
        finally:
            f.close()
            temp.unlink(missing_ok=True)


def attach_timing_cache(config, path):
    if not hasattr(config, 'create_timing_cache'):
        return None
    if path.is_file():
        try:
            cache = config.create_timing_cache(path.read_bytes())
            if cache is not None and config.set_timing_cache(cache, False):
                return cache
        except (RuntimeError, OSError):
            pass
        print('Incompatible timing cache. Rebuilding with strict verification.')
    cache = config.create_timing_cache(b'')
    if cache is None or not config.set_timing_cache(cache, False):
        raise RuntimeError('Failed to initialize TensorRT timing cache')
    return cache

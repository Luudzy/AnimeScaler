import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from legacy_loaders import register_legacy
from model_registry import ModelRegistry
from prepare_tensorrt import requested_shapes
from rtx_runtime import attach_timing_cache, check_gpu, model_digest, provider, publish, workspace_mib


class RuntimeTests(unittest.TestCase):
    def test_onnx_does_not_require_torch_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'models').mkdir()
            (root/'models/2x_Adore_renarchi_webgpu_fp16.onnx').write_bytes(b'onnx')
            reg = ModelRegistry()
            register_legacy(reg, root)
            with patch('importlib.util.find_spec', return_value=True):
                self.assertTrue(reg.availability('adore', 'tensorrt', root)['available'])
            self.assertFalse(reg.availability('adore', 'torch', root)['available'])

    def test_hash_invalidation_and_atomic_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'sample'
            publish(path, b'old')
            first = model_digest(path)
            with patch.object(Path, 'open', side_effect=AssertionError):
                self.assertEqual(first, model_digest(path))
            with patch('os.replace', side_effect=PermissionError), self.assertRaises(PermissionError):
                publish(path, b'new')
            self.assertEqual(list(Path(tmp).iterdir()), [path])
            self.assertEqual(path.read_bytes(), b'old')
            publish(path, b'updated')
            self.assertNotEqual(first, model_digest(path))

    def test_incompatible_timing_cache_never_relaxes_device_check(self):
        config = Mock()
        config.set_timing_cache.side_effect = [False, True]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'cache'
            path.write_bytes(b'bad')
            attach_timing_cache(config, path)
        self.assertEqual([call.args[0] for call in config.create_timing_cache.call_args_list], [b'bad', b''])
        self.assertEqual([call.args[1] for call in config.set_timing_cache.call_args_list], [False, False])

    def test_workspace_and_explicit_profiles(self):
        self.assertEqual(requested_shapes([]), [(320,180),(240,132),(160,88)])
        self.assertEqual(requested_shapes(['640x360']*2), [(640,360)])
        self.assertEqual(len(requested_shapes([], True)), 8)
        for gb in (4, 6, 8, 12, 16, 24):
            self.assertEqual(workspace_mib(gb*1024, {'ANIMESCALER_RTX_PRESET':'maximum'}), min(2048, gb*128))
        with self.assertRaises(ValueError):
            workspace_mib(8192, {'ANIMESCALER_TRT_WORKSPACE_MB':'0'})

    def test_no_silent_provider_fallback(self):
        with patch.dict(os.environ, ANIMESCALER_TRT_PROVIDER='unknown'), self.assertRaises(ValueError):
            provider()
        torch = Mock(version=SimpleNamespace(cuda='12.6', hip=None))
        torch.cuda.get_device_capability.return_value = (12, 0)
        with self.assertRaisesRegex(RuntimeError, 'SM 120'):
            check_gpu(torch, None)

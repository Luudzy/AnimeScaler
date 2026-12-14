"""Real CPU tensor math with simulated CUDA stream, events and graph scheduling."""
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock
import unittest
import numpy as np
import torch

from protocol import HEADER, MAGIC
from rtx_frames import FrameLane
from server import Renderer


class CpuTorch:
    float16 = torch.float16
    uint8 = torch.uint8
    nn = torch.nn
    inference_mode = torch.inference_mode

    def __init__(self):
        self.cuda = Mock()
        self.cuda.mem_get_info.return_value = (4096, 8192)
        self.cuda.stream.side_effect = lambda stream: nullcontext()
        self.cuda.graph.side_effect = lambda graph, stream: nullcontext()
        self.cuda.Event.side_effect = lambda **kw: Mock(elapsed_time=lambda other: 1.)

    def empty(self, shape, dtype, pin_memory):
        return torch.empty(shape, dtype=dtype)

    def empty_like(self, tensor, **options):
        return torch.empty_like(tensor, dtype=options.get('dtype'))


class Runner:
    def __init__(self, dtype):
        self.dtype = dtype
        self.calls = 0
        self.release_context = Mock()

    def prepare(self, shape):
        self.input = torch.empty(shape, dtype=self.dtype)

    def execute(self):
        self.calls += 1
        self.output = torch.nn.functional.interpolate(self.input, scale_factor=2)
        return self.output


class FrameTests(unittest.TestCase):
    def setUp(self):
        self.api = CpuTorch()
        self.lane = FrameLane(self.api)
        self.pixels = np.random.default_rng(1).integers(256, size=(40,40,4), dtype=np.uint8)

    def test_persistent_normalization_resize_and_rgba(self):
        for dtype in (torch.float16, torch.float32):
            runner = Runner(dtype)
            self.lane.reset()
            for index in range(2):
                stats = self.lane.process(runner, self.pixels, (40,40,64,64), 4, False)
                self.assertEqual(set(stats), set(FrameLane.STAGES))
                if index == 0:
                    ptr = runner.input.data_ptr()
                self.assertEqual(ptr, runner.input.data_ptr())
                x = torch.from_numpy(self.pixels[..., :3]).permute(2,0,1)[None].half().contiguous().div_(255)
                torch.testing.assert_close(runner.input, x.to(dtype), rtol=0, atol=0)
                ref = torch.nn.functional.interpolate(x.to(dtype), scale_factor=2)
                ref = torch.nn.functional.interpolate(ref, size=(64,64), mode='bilinear', align_corners=False)
                np.testing.assert_array_equal(self.lane.result[..., :3], ref[0].permute(1,2,0).mul(255).round().byte())
                self.assertTrue(torch.all(self.lane.result[..., 3] == 255))
        self.api.cuda.synchronize.assert_not_called()
        self.assertEqual(self.lane.events[-1].synchronize.call_count, 4)

    def test_graph_warmup_capture_replay_and_oom_invalidation(self):
        runner = Runner(torch.float16)
        self.lane.graphs = True
        args = (runner, self.pixels, (40,40,80,80), 3, True)
        self.lane.process(*args)
        graph = self.lane.graph
        graph.replay.assert_called_once()
        self.assertEqual(runner.calls, 4)
        graph.replay.side_effect = torch.OutOfMemoryError('simulated')
        with self.assertRaises(torch.OutOfMemoryError):
            self.lane.process(*args)
        self.assertIsNone(self.lane.graph)
        self.assertFalse(self.lane.ready)
        runner.release_context.assert_called_once()
        self.lane.process(*args)
        self.assertEqual(runner.calls, 5)

    def test_wire_repeat_and_transport_switch(self):
        r = Renderer.__new__(Renderer)
        runner = Runner(torch.float16)
        r.backend, r.torch, r.lane = 'tensorrt', self.api, self.lane
        r.select_model = Mock()
        r.model = SimpleNamespace(metadata=SimpleNamespace(capture_graph=True), backend=SimpleNamespace(model=runner))
        def frame(i):
            return HEADER.pack(MAGIC,i,40,40,80,80) + self.pixels.tobytes()
        rgb, _ = r.render(frame(1), transport='rgb')
        self.assertEqual(len(rgb), HEADER.size + 80*80*3)
        repeat, _ = r.render(frame(2), transport='rgb', allow_repeat=True)
        self.assertEqual(repeat, HEADER.pack(0x34435341,2,80,80,80,80))
        self.assertIsNone(r.last_gpu)
        rgba, _ = r.render(frame(3), allow_repeat=True)
        self.assertEqual(len(rgba), HEADER.size + 80*80*4)
        self.assertEqual(runner.calls, 2)
        self.pixels[0,0,0] ^= 1
        r.render(frame(4), allow_repeat=True)
        self.assertEqual(runner.calls, 3)

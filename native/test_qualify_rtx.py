import unittest
from types import SimpleNamespace
from unittest.mock import Mock
from qualify_rtx import Samples, measure
from protocol import HEADER


class QualificationTests(unittest.TestCase):
    def test_bounded_sampling_and_incomplete_runs(self):
        samples = Samples(4)
        with self.assertRaises(ValueError):
            samples.summary()
        for i in range(100):
            samples.add({'upload': i})
        self.assertEqual(len(samples.rows), 4)
        self.assertEqual(samples.summary()['upload']['mean'], 49.5)
        self.assertEqual(samples.summary()['upload']['maximum'], 99)
        with self.assertRaises(ValueError):
            samples.add({'inference': 0})

    def test_simulated_report_requires_distinct_binary_output_and_events(self):
        cuda = Mock()
        cuda.mem_get_info.return_value = (1000, 2000)
        renderer = SimpleNamespace(lane=SimpleNamespace(), last_reused=False)
        def render(data, model, transport):
            _, idx, w, h, ow, oh = HEADER.unpack_from(data)
            renderer.last_gpu = dict(inferenceMs=1., graph=renderer.lane.graphs)
            return HEADER.pack(0x33435341,idx,ow,oh,ow,oh)+bytes([idx])*(ow*oh*3), 2.
        renderer.render = render
        result = measure(renderer,'fake',(40,40),(80,80),0,True,cuda)
        self.assertEqual(result['frames'], 1)
        self.assertIsNone(result['presentedFps'])
        renderer.last_reused = True
        with self.assertRaises(RuntimeError):
            measure(renderer,'fake',(40,40),(80,80),0,True,cuda)

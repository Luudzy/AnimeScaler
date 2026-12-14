import unittest
from threading import Event
from rtx_video import pipeline


class PipelineTests(unittest.TestCase):
    def test_order_and_decode_overlap(self):
        received = []
        inputs = iter(range(10))
        second = Event()
        def read():
            item = next(inputs, None)
            if item == 1:
                second.set()
            return item
        def infer(i, item):
            self.assertEqual(i, item)
            self.assertTrue(second.wait(2))
            return item
        report = pipeline(read, infer, lambda *args: received.append(args), 24)
        self.assertEqual(received, [(i,i/24,i) for i in range(10)])
        self.assertEqual(report['submitted'], 10)

    def test_deadlines_skip_old_inputs_and_propagate_failure(self):
        inputs = iter(range(5))
        now = [0.]
        def infer(i, item):
            now[0] += .101
            return item
        report = pipeline(lambda:next(inputs, None), infer, lambda *args:None, 30, True,
                          clock=lambda:now[0], sleep=lambda seconds:None)
        self.assertEqual(report['dropped'], 3)
        with self.assertRaisesRegex(RuntimeError,'No frames'):
            pipeline(lambda:None, infer, lambda *args:None, 30)
        inputs = iter([1])
        with self.assertRaises(ZeroDivisionError):
            pipeline(lambda:next(inputs,None), infer, lambda *args:1/0, 30)

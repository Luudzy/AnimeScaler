import tempfile
import unittest
from pathlib import Path
import torch
from zenkai_rtx import VARIANTS, ZenkaiRTX, export_verified, restoration_loss


class CandidateTests(unittest.TestCase):
    def test_fold_and_export_after_nonzero_update(self):
        with torch.random.fork_rng(), tempfile.TemporaryDirectory() as tmp:
            torch.manual_seed(5060)
            for variant in VARIANTS:
                with self.subTest(variant=variant):
                    model = ZenkaiRTX(variant)
                    x = torch.rand(1,3,8,9)
                    y = model(x)
                    self.assertEqual(tuple(y.shape), (1,3,16,18))
                    torch.testing.assert_close(y, torch.nn.functional.interpolate(x,scale_factor=2,mode='bilinear',align_corners=False))
                    restoration_loss(y, torch.rand_like(y)).backward()
                    torch.optim.SGD(model.parameters(), lr=.1).step()
                    self.assertGreater(torch.count_nonzero(model.tail.weight).item(), 0)
                    torch.testing.assert_close(model(x), model.deploy()(x))
                    export_verified(model, Path(tmp)/(variant+'.onnx'))

    def test_temporal_cut_duplicate_and_gradient(self):
        model = ZenkaiRTX('temporal')
        torch.nn.init.normal_(model.tail.weight, std=.01)
        frame = torch.full((1,3,10,10), .25)
        torch.testing.assert_close(model(frame, frame), model(frame))
        torch.testing.assert_close(model(frame, 1-frame), model(frame))
        self.assertFalse(torch.equal(model(frame, frame+.01), model(frame)))
        self.assertEqual(restoration_loss(frame, frame).item(), 0.)

"""One stream, one owner (render executor), one live fixed-shape graph."""
import numpy as np


class FrameLane:
    STAGES = ('uploadMs', 'preMs', 'inferenceMs', 'postMs', 'downloadMs')

    def __init__(self, torch, graphs=False):
        self.torch = torch
        self.stream = torch.cuda.Stream()
        self.events = [torch.cuda.Event(enable_timing=True) for _ in range(len(self.STAGES)+1)]
        self.graphs = graphs
        self.graph = None
        self.ready = False

    def reset(self):
        self.stream.synchronize()
        self.graph = None
        self.ready = False
        self.normalized = self.upload = self.download = None
        self.source = self.result = None

    def allocate(self, runner, shape, channels):
        torch = self.torch
        h, w, oh, ow = shape
        runner.prepare((1, 3, h, w))
        self.source = torch.empty((h, w, 4), dtype=torch.uint8, pin_memory=True)
        self.result = torch.empty((oh, ow, channels), dtype=torch.uint8, pin_memory=True)
        self.upload = torch.empty_like(self.source, device='cuda')
        self.download = torch.empty_like(self.result, device='cuda')
        if channels == 4:
            self.download[..., 3].fill_(255)
        # Preserve original FP16 normalization even for models with float32 I/O.
        self.normalized = (runner.input if runner.input.dtype == torch.float16
                           else torch.empty_like(runner.input, dtype=torch.float16))

    def infer(self, runner, allowed):
        if self.graphs and allowed and self.graph is None:
            # Flush shape updates and lazy initialization outside capture.
            for _ in range(3):
                runner.execute()
            self.stream.synchronize()
            graph = self.torch.cuda.CUDAGraph()
            with self.torch.cuda.graph(graph, stream=self.stream):
                runner.execute()
            self.graph = graph
        if self.graph is None:
            return runner.execute()
        self.graph.replay()
        return runner.output

    def process(self, runner, incoming, shape, channels, allowed):
        torch = self.torch
        with torch.inference_mode(), torch.cuda.stream(self.stream):
            try:
                if not self.ready:
                    self.allocate(runner, shape, channels)
                np.copyto(self.source.numpy(), incoming)
                start, uploaded, prepared, inferred, processed, done = self.events
                start.record()
                self.upload.copy_(self.source, non_blocking=True)
                uploaded.record()
                self.normalized[0].copy_(self.upload[..., :3].permute(2, 0, 1))
                self.normalized.div_(255)
                if self.normalized is not runner.input:
                    runner.input.copy_(self.normalized)
                prepared.record()
                result = self.infer(runner, allowed)
                inferred.record()
                if tuple(result.shape[-2:]) != shape[-2:]:
                    result = torch.nn.functional.interpolate(result, size=shape[-2:], mode='bilinear', align_corners=False)
                self.download[..., :3].copy_(result[0].permute(1, 2, 0).clamp_(0, 1).mul_(255).round_())
                processed.record()
                self.result.copy_(self.download, non_blocking=True)
                done.record()
                done.synchronize()  # Only the D2H dependency, never a device barrier per frame.
                self.ready = True
                return {key: a.elapsed_time(b) for key, a, b in zip(self.STAGES, self.events, self.events[1:])}
            except Exception:
                # Fail this request explicitly. Rebuild bindings on a later session.
                self.graphs = False
                self.reset()
                runner.release_context()
                raise

"""Experimental 2x networks. No pretrained weights, no service registration."""
import argparse
import copy
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

VARIANTS = {'nano': (16, 2), 'balanced': (32, 4), 'quality': (48, 6), 'temporal': (32, 4)}


class RepBlock(nn.Module):
    """Train with three linear branches, deploy as one 3x3 followed by SiLU."""
    def __init__(self, channels):
        super().__init__()
        self.spatial = nn.Conv2d(channels, channels, 3, padding=1)
        self.point = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        return F.silu(x + self.spatial(x) + self.point(x))

    @torch.no_grad()
    def folded(self):
        conv = copy.deepcopy(self.spatial)
        identity = torch.eye(conv.in_channels, device=conv.weight.device, dtype=conv.weight.dtype)
        conv.weight[:, :, 1, 1].add_(self.point.weight[:, :, 0, 0] + identity)
        conv.bias.add_(self.point.bias)
        return nn.Sequential(conv, nn.SiLU())


class ZenkaiRTX(nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        channels, depth = VARIANTS[variant]
        self.head = nn.Conv2d(6 if variant == 'temporal' else 3, channels, 3, padding=1)
        self.body = nn.Sequential(*(RepBlock(channels) for _ in range(depth)))
        self.tail = nn.Conv2d(channels, 12, 3, padding=1)
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)

    def forward(self, current, previous=None):
        features = current
        if self.variant == 'temporal':
            if previous is None:
                previous = current
            delta = previous - current
            # A single, co-located previous frame. No extrapolation through cuts.
            change = delta.abs().amax(dim=1, keepdim=True)
            stable = (1 - change * 16).clamp(0, 1)
            continuous = (change.mean(dim=(2,3), keepdim=True) < .15).to(current.dtype)
            features = torch.cat([current, delta * stable * continuous], dim=1)
        base = F.interpolate(current, scale_factor=2, mode='bilinear', align_corners=False)
        residual = F.pixel_shuffle(self.tail(self.body(self.head(features))), 2)
        return base + 0.25 * residual.tanh()

    def deploy(self):
        model = copy.deepcopy(self).eval()
        model.body = nn.Sequential(*(block.folded() for block in self.body))
        return model


def restoration_loss(prediction, target):
    residual = prediction - target
    # Match signed gradients, including flat regions, without rewarding overshoot.
    gradients = sum(residual.diff(dim=d).abs().mean() for d in (-1, -2))
    return residual.abs().mean() + 0.1 * gradients


def export_verified(model, path):
    import onnxruntime as ort
    import io
    deployed = model.cpu().float().deploy()
    inputs = ['current'] + (['previous'] if model.variant == 'temporal' else [])
    axes = {name:{2:'height', 3:'width'} for name in inputs}
    axes['output'] = {2:'height2x', 3:'width2x'}
    data = io.BytesIO()
    generator = torch.Generator().manual_seed(5060)
    def sample(h,w):
        frame = torch.rand(1,3,h,w,generator=generator)
        return (frame,) if len(inputs)==1 else (frame, (frame + .02).clamp(0,1))
    torch.onnx.export(deployed, sample(16,24), data, input_names=inputs, output_names=['output'],
                      opset_version=18, dynamic_axes=axes, dynamo=False)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(data.getvalue(), options, providers=['CPUExecutionProvider'])
    with torch.no_grad():
        for shape in [(16,24),(19,13)]:
            args = sample(*shape)
            actual = session.run(None, {k:v.numpy() for k,v in zip(inputs,args)})[0]
            np.testing.assert_allclose(actual, model(*args).numpy(), atol=2e-5, rtol=1e-4)
    with Path(path).open('xb') as stream:
        stream.write(data.getvalue())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variant', choices=VARIANTS)
    parser.add_argument('pairs', type=Path, help='Training-only NPZ with lr, hr and optional previous NCHW float32 [0,1]')
    parser.add_argument('output', type=Path, help='New directory for experimental weights and verified FP32 ONNX')
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('steps must be positive')
    temporal = args.variant == 'temporal'
    with np.load(args.pairs, allow_pickle=False) as data:
        lr, hr = (torch.from_numpy(data[name]) for name in ('lr','hr'))
        previous = torch.from_numpy(data['previous']) if temporal else lr
    if (lr.ndim != 4 or lr.shape[1] != 3 or min(lr.shape) < 1 or previous.shape != lr.shape
            or hr.shape != (*lr.shape[:2], 2*lr.shape[2], 2*lr.shape[3])):
        parser.error('Mismatched NCHW pairs')
    for item in (lr, hr, previous):
        if item.dtype != torch.float32 or not (item.amin() >= 0 and item.amax() <= 1):
            parser.error('Expected finite float32 in [0,1]')
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(5060)
    model = ZenkaiRTX(args.variant).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
    amp = args.device == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    for step in range(args.steps):
        idx = torch.randint(len(lr), (min(4,len(lr)),))
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(args.device, enabled=amp):
            result = model(lr[idx].to(args.device), previous[idx].to(args.device) if temporal else None)
        loss = restoration_loss(result.float(), hr[idx].to(args.device))
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite training loss')
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if step % 100 == 0:
            print(step, loss.item(), flush=True)
    torch.save(model.cpu().state_dict(), args.output/'experimental.pt')
    export_verified(model, args.output/'experimental.onnx')


if __name__ == '__main__':
    main()

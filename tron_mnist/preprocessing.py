"""Deterministic center-of-mass and deskew, performed before timing."""
import torch
import torch.nn.functional as F


def deskew_center(images, batch_size=1024):
    out = []
    device = images.device
    y, x = torch.meshgrid(torch.arange(28, device=device, dtype=torch.float32),
                          torch.arange(28, device=device, dtype=torch.float32), indexing='ij')
    for part in images.split(batch_size):
        a = part.float().div(255) if part.dtype == torch.uint8 else part.float()
        mass = a.sum((1, 2)).clamp_min(1e-6)
        cx = (a * x).sum((1, 2)) / mass
        cy = (a * y).sum((1, 2)) / mass
        dx, dy = x[None] - cx[:, None, None], y[None] - cy[:, None, None]
        skew = (a * dx * dy).sum((1, 2)) / (a * dy.square()).sum((1, 2)).clamp_min(1e-6)
        skew = skew.clamp(-1, 1)
        gx = x[None] - 13.5 + cx[:, None, None] + skew[:, None, None] * (y[None] - 13.5)
        gy = (y[None] - 13.5 + cy[:, None, None]).expand_as(gx)
        grid = torch.stack((gx / 13.5 - 1, gy / 13.5 - 1), -1)
        out.append(F.grid_sample(a[:, None], grid, align_corners=True)[:, 0])
    return torch.cat(out)

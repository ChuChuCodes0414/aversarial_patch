"""Rotate/scale patch transforms with masked pasting (eval + EoT training)."""
import torch
from torchvision.transforms.functional import InterpolationMode, resize, rotate


def transform_patch(patch, angle, scale):
    """Rotate then scale a (1,C,H,W) patch; return (patch, mask).

    The mask marks valid patch pixels (False for rotation fill-in). The
    identity transform returns the input untouched for exact comparability.
    """
    if angle == 0 and scale == 1:
        mask = torch.ones(1, 1, *patch.shape[-2:], device=patch.device, dtype=torch.bool)
        return patch, mask
    turned = rotate(patch, angle, interpolation=InterpolationMode.BILINEAR, expand=False)
    new = max(1, round(patch.shape[-1] * scale))
    turned = resize(turned, [new, new], interpolation=InterpolationMode.BILINEAR)
    mask = torch.ones(1, 1, *patch.shape[-2:], device=patch.device, dtype=patch.dtype)
    mask = rotate(mask, angle, interpolation=InterpolationMode.NEAREST, expand=False)
    mask = resize(mask, [new, new], interpolation=InterpolationMode.NEAREST)
    return turned, mask > 0.5


def place_masked(images, patch, mask, positions):
    """Paste a patch honoring a boolean pixel mask; grads flow into patch."""
    batch, _, height, width = images.shape
    size = patch.shape[-1]
    rows = torch.arange(height, device=images.device).view(1, height, 1)
    cols = torch.arange(width, device=images.device).view(1, 1, width)
    y = rows - positions[:, 0, None, None]
    x = cols - positions[:, 1, None, None]
    inside = ((y >= 0) & (y < size) & (x >= 0) & (x < size)).unsqueeze(1)
    yi = y.expand(batch, height, width).clamp(0, size - 1)
    xi = x.expand(batch, height, width).clamp(0, size - 1)
    pixels = patch[0][:, yi, xi].permute(1, 0, 2, 3)
    keep = mask[0][:, yi, xi].permute(1, 0, 2, 3)
    return torch.where(inside & keep, pixels, images)


def locations_for(batch, patch_size, canvas_size, device, generator):
    limit = canvas_size - patch_size + 1
    if limit < 1:
        raise ValueError("Transformed patch is larger than the canvas")
    return torch.randint(0, limit, (batch, 2), device=device, generator=generator)

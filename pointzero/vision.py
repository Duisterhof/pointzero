"""Frozen DINOv2 features from the first RGB image and foreground mask."""

import torch
import torch.nn.functional as F

DINO_REVISION = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"


def load_dino(device="cpu", repository=None):
    if repository is None:
        model = torch.hub.load(
            f"facebookresearch/dinov2:{DINO_REVISION}", "dinov2_vitb14_reg", trust_repo=True
        )
    else:
        model = torch.hub.load(str(repository), "dinov2_vitb14_reg", source="local")
    return model.to(device).eval().requires_grad_(False)


@torch.no_grad()
def dino_features(rgb, mask, model):
    """rgb is uint8 [B,3,H,W]; mask is [B,1,H,W]. Output: [B,1530,3072]."""
    rgb, mask = rgb.cpu(), mask.cpu()
    if rgb.shape[-2:] != (480, 640):
        rgb = F.interpolate(rgb, (480, 640), mode="bilinear", align_corners=False)
        mask = F.interpolate(mask.float(), (480, 640), mode="nearest")
    rgb = (rgb * mask).float().to(next(model.parameters()).device)
    # DINO needs multiples of 14. Center crop, preserving the training image geometry.
    height, width = rgb.shape[-2:]
    crop_height, crop_width = height // 14 * 14, width // 14 * 14
    top, left = round((height - crop_height) / 2), round((width - crop_width) / 2)
    rgb = rgb[:, :, top : top + crop_height, left : left + crop_width]
    mean = rgb.new_tensor([123.675, 116.28, 103.53])[None, :, None, None]
    std = rgb.new_tensor([58.395, 57.12, 57.375])[None, :, None, None]
    return torch.cat(model.get_intermediate_layers((rgb - mean) / std, [2, 5, 8, 11]), dim=-1)

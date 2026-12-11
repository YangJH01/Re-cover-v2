"""Spatial motion controls for Wan video latents."""

import math

import cv2
import numpy as np
import torch


def _boxes(boxes):
    for box in () if boxes is None else boxes:
        x1, y1, x2, y2 = np.clip(box, 0.0, 1.0).tolist()
        if x1 < x2 and y1 < y2:
            yield [x1, y1, x2, y2]


def _points(polygon):
    points = np.asarray(polygon, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("polygon must contain finite (x, y) pairs")
    return np.clip(points, 0.0, 1.0)


def build_motion_mask(width: int, height: int, boxes=None, polygons=None,
                      feather_px: int = 24) -> np.ndarray:
    """Rasterize allowed motion regions, optionally softening their edges."""
    if width <= 0 or height <= 0 or feather_px < 0:
        raise ValueError("dimensions must be positive and feather_px nonnegative")
    mask = np.zeros((height, width), dtype=np.float32)
    for x1, y1, x2, y2 in _boxes(boxes):
        mask[int(y1 * height):math.ceil(y2 * height), int(x1 * width):math.ceil(x2 * width)] = 1.0
    for polygon in () if polygons is None else polygons:
        points = _points(polygon)
        if len(points) < 3:
            raise ValueError("polygon requires at least three points")
        pixels = np.rint(points * (width - 1, height - 1)).astype(np.int32)
        cv2.fillPoly(mask, [pixels], 1.0)
    if feather_px > 0 and mask.any():
        sigma = feather_px / 2.0
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=sigma, sigmaY=sigma,
                                borderType=cv2.BORDER_REPLICATE).clip(0.0, 1.0)
    return mask


def motion_mask_to_latent(mask_hw: np.ndarray, latent_height: int, latent_width: int,
                          device, dtype) -> torch.Tensor:
    """Resize a spatial motion mask for broadcasting over video latents."""
    mask = np.asarray(mask_hw, dtype=np.float32)
    if mask.ndim != 2 or not mask.size or latent_height <= 0 or latent_width <= 0:
        raise ValueError("expected a non-empty 2D mask and positive latent dimensions")
    shrinking = latent_width < mask.shape[1] or latent_height < mask.shape[0]
    resized = cv2.resize(mask, (latent_width, latent_height),
                         interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR)
    return torch.as_tensor(resized.clip(0.0, 1.0), device=device, dtype=dtype)[None, None, None]


def encode_static_video_latents(pipe, image, height: int, width: int, num_frames: int,
                               device, dtype=None) -> torch.Tensor:
    """Encode a repeated reference image in Wan's normalized latent space."""
    dtype = torch.float32 if dtype is None else dtype
    image_tensor = pipe.video_processor.preprocess(image, height=height, width=width)
    static_video = image_tensor.unsqueeze(2).repeat(1, 1, num_frames, 1, 1)
    static_video = static_video.to(device=next(pipe.vae.parameters()).device, dtype=pipe.vae.dtype)
    with torch.no_grad():
        z = pipe.vae.encode(static_video).latent_dist.mode()
    del static_video
    config = pipe.vae.config
    shape = (1, config.z_dim, 1, 1, 1)
    mean = torch.tensor(config.latents_mean, device=device, dtype=dtype).view(shape)
    inv_std = torch.tensor(config.latents_std, device=device, dtype=dtype).reciprocal().view(shape)
    return (z.to(device=device, dtype=dtype) - mean) * inv_std


def make_wan_latent_motion_mask_callback(z_static, init_noise, latent_mask, num_inference_steps: int,
                                        anchor_ratio: float = 0.85, anchor_strength: float = 1.0):
    """Anchor static regions to the reference at the next scheduler noise level."""
    if z_static.ndim != 5 or z_static.shape != init_noise.shape:
        raise ValueError("static and noise latents must have matching 5D shapes")
    if latent_mask.ndim != 5 or latent_mask.shape[-2:] != z_static.shape[-2:]:
        raise ValueError("expected a 5D mask matching the latent spatial dimensions")
    if num_inference_steps <= 0 or not 0 <= anchor_ratio <= 1 or not 0 <= anchor_strength <= 1:
        raise ValueError("steps must be positive and anchor ratio and strength must be in [0, 1]")
    anchor_until = math.ceil(num_inference_steps * anchor_ratio)

    def callback(pipe, step_index, timestep, callback_kwargs):
        if step_index >= anchor_until or anchor_strength == 0.0:
            return callback_kwargs
        latents = callback_kwargs["latents"]
        scheduler = pipe.scheduler
        next_idx = step_index + 1
        sigma = (scheduler.sigmas[next_idx].to(latents) if next_idx < len(scheduler.sigmas)
                 else latents.new_zeros(()))
        if hasattr(scheduler, "_sigma_to_alpha_sigma_t"):
            alpha_t, sigma_t = scheduler._sigma_to_alpha_sigma_t(sigma)
        else:
            alpha_t, sigma_t = 1.0 - sigma, sigma
        z_anchor = alpha_t * z_static[:, :, 1:].to(latents) + sigma_t * init_noise[:, :, 1:].to(latents)
        w_static = (1.0 - latent_mask.to(latents)) * anchor_strength
        updated = latents.clone()
        updated[:, :, 1:] = (1.0 - w_static) * latents[:, :, 1:] + w_static * z_anchor
        return {**callback_kwargs, "latents": updated}

    return callback


def motion_roi_boxes(boxes=None, polygons=None) -> list[list[float]]:
    """Collect normalized bounding boxes for motion ROI evaluation."""
    result = list(_boxes(boxes))
    for polygon in () if polygons is None else polygons:
        if len(polygon) >= 3:
            points = _points(polygon)
            lower, upper = points.min(axis=0), points.max(axis=0)
            if (lower < upper).all():
                result.append(lower.tolist() + upper.tolist())
    return result

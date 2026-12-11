"""RGB overlap blending and temporal latent shifts for Exp 02."""
import math

import cv2
import numpy as np


def normalize_frames_uint8(frames) -> np.ndarray:
    pixels = np.asarray(frames)
    if pixels.ndim != 4 or pixels.shape[-1] != 3 or not pixels.size:
        raise ValueError("Expected non-empty RGB frames of shape (T, H, W, 3)")
    if np.issubdtype(pixels.dtype, np.floating):
        if pixels.min() < 0:
            pixels = (pixels + 1) / 2
        pixels = np.rint(np.clip(pixels, 0, 1) * 255)
    elif pixels.dtype != np.uint8:
        if not np.issubdtype(pixels.dtype, np.integer):
            raise ValueError("Expected numeric RGB frames")
        pixels = np.clip(pixels, 0, 255)
    return np.ascontiguousarray(pixels, dtype=np.uint8)


def _segments(frames, overlap):
    pixels = normalize_frames_uint8(frames)
    if overlap < 2 or len(pixels) < 2 * overlap:
        raise ValueError("overlap must be >= 2 and frame count must be >= 2 * overlap")
    return pixels[:overlap], pixels[overlap:-overlap], pixels[-overlap:]


def _weight(j, overlap):
    return 0.5 * (1 - math.cos(math.pi * (j + 1) / (overlap + 1)))


def _blend(a, b, w):
    return np.clip(np.rint((1 - w) * a + w * b), 0, 255).astype(np.uint8)


def overlap_blend_cosine(frames, overlap: int) -> np.ndarray:
    head, middle, tail = _segments(frames, overlap)
    weights = np.array([_weight(j, overlap) for j in range(overlap)], dtype=np.float32)
    blended = _blend(tail.astype(np.float32), head.astype(np.float32), weights[:, None, None, None])
    return np.concatenate((middle, blended))


def overlap_blend_flow(frames, overlap: int, flow_scale: int = 256) -> np.ndarray:
    head, middle, tail = _segments(frames, overlap)
    if flow_scale < 1:
        raise ValueError("flow_scale must be positive")
    h, w = head.shape[1:3]
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    fw = min(w, flow_scale)
    fh = max(1, round(h * fw / w))

    def gray(frame):
        return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), (fw, fh), interpolation=cv2.INTER_AREA)

    def warp(frame, source, target, fraction):
        flow = cv2.calcOpticalFlowFarneback(source, target, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        if (fw, fh) != (w, h):
            flow = cv2.resize(flow, (w, h), interpolation=cv2.INTER_LINEAR)
            flow[..., 0] *= w / fw
            flow[..., 1] *= h / fh
        return cv2.remap(frame.astype(np.float32), x - fraction * flow[..., 0],
                         y - fraction * flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    blended = np.empty_like(head)
    for j, (a, b) in enumerate(zip(tail, head)):
        ga, gb = gray(a), gray(b)
        weight = _weight(j, overlap)
        blended[j] = _blend(warp(a, ga, gb, weight), warp(b, gb, ga, 1 - weight), weight)
    return np.concatenate((middle, blended))


def circular_shift_temporal_latents(latents_5d, shift: int, keep_anchor: bool = True):
    import torch

    if latents_5d.ndim != 5:
        raise ValueError("Expected latents of shape [B, C, F, H, W]")
    start = int(keep_anchor)
    if shift == 0 or latents_5d.size(2) - start < 2:
        return latents_5d
    shifted = torch.roll(latents_5d[:, :, start:], shifts=shift, dims=2)
    return torch.cat((latents_5d[:, :, :1], shifted), dim=2) if keep_anchor else shifted


def make_ltx_circular_shift_callback(latent_num_frames: int, latent_height: int, latent_width: int,
                                     num_inference_steps: int, shift_per_step: int = 1, keep_anchor: bool = True):
    accumulated_shift = 0

    def callback(pipe, step_index, timestep, callback_kwargs):
        nonlocal accumulated_shift
        shift = shift_per_step if step_index < num_inference_steps - 1 else -accumulated_shift
        accumulated_shift += shift
        patches = (pipe.transformer_spatial_patch_size, pipe.transformer_temporal_patch_size)
        latents = pipe._unpack_latents(callback_kwargs["latents"], latent_num_frames, latent_height, latent_width, *patches)
        shifted = circular_shift_temporal_latents(latents, shift, keep_anchor)
        return {"latents": pipe._pack_latents(shifted, *patches)}

    return callback

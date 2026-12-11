import io
import json
import math
import unittest
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace

import numpy as np

from inference.benchmark import eval_sheet, exp02_loop_ablation
from inference.looping import make_ltx_circular_shift_callback, overlap_blend_cosine, overlap_blend_flow


def bar_frame(size, phase, period):
    # Texture along the bar makes both components of its flow observable.
    y, x = np.indices((size, size))
    distance = (x - phase - 2 * np.sin(y / 7) + period / 2) % period - period / 2
    coverage = np.clip(4.5 - np.abs(distance), 0, 1)
    intensity = coverage * (180 + 70 * np.cos(y / 3))
    return np.repeat(np.rint(intensity).astype(np.uint8)[:, :, None], 3, axis=2)


class Exp02LoopingTests(unittest.TestCase):
    def test_overlap_blend_cosine_seamless_and_no_pingpong(self):
        frames = [bar_frame(128, t, 48) for t in range(65)]
        out = overlap_blend_cosine(frames, 16)
        self.assertEqual(out.shape, (49, 128, 128, 3))
        self.assertEqual(out.dtype, np.uint8)
        metrics, _, _ = eval_sheet.analyze(list(out), {})
        seam = metrics["seam_bundle"]
        self.assertIs(seam["duplicate_boundary_frame"], False)
        self.assertIsNotNone(seam["seam_ratio"])
        self.assertLess(seam["seam_ratio"], 1.3)
        self.assertGreater(metrics["motion_metrics"]["half_flow_cosine"], 0.5)

    def test_overlap_blend_flow_reduces_ghosting(self):
        frames = [bar_frame(96, t, 41) for t in range(65)]
        j = 8
        weight = 0.5 * (1 - math.cos(math.pi * (j + 1) / 17))
        # The tail is 49 pixels ahead, equivalent to 8 pixels at period 41.
        target = bar_frame(96, j + 8 * (1 - weight), 41).astype(np.float32)
        cosine = overlap_blend_cosine(frames, 16)
        flow = overlap_blend_flow(frames, 16)
        self.assertEqual(flow.shape, (49, 96, 96, 3))
        self.assertEqual(flow.dtype, np.uint8)
        index = len(flow) - 16 + j
        self.assertLess(np.abs(flow[index] - target).mean(), 0.6 * np.abs(cosine[index] - target).mean())

    def test_circular_shift_preserves_anchor_and_unrolls(self):
        import torch

        class Pipe:
            transformer_spatial_patch_size = transformer_temporal_patch_size = 1

            @staticmethod
            def _pack_latents(z, p, pt):
                b, c, f, h, w = z.shape
                z = z.reshape(b, c, f // pt, pt, h // p, p, w // p, p)
                return z.permute(0, 2, 4, 6, 1, 3, 5, 7).flatten(4, 7).flatten(1, 3)

            @staticmethod
            def _unpack_latents(z, f, h, w, p, pt):
                z = z.reshape(z.size(0), f, h, w, -1, pt, p, p)
                return z.permute(0, 4, 1, 5, 2, 6, 3, 7).flatten(6, 7).flatten(4, 5).flatten(2, 3)

        pipe = Pipe()
        z0 = torch.arange(112, dtype=torch.float32).reshape(1, 4, 7, 2, 2)
        callback = make_ltx_circular_shift_callback(7, 2, 2, num_inference_steps=8)
        kwargs = {"latents": pipe._pack_latents(z0, 1, 1)}
        for step in range(8):
            kwargs = callback(pipe, step, None, kwargs)
            z = pipe._unpack_latents(kwargs["latents"], 7, 2, 2, 1, 1)
            self.assertTrue(torch.equal(z[:, :, :1], z0[:, :, :1]))
            if step == 0:
                self.assertFalse(torch.equal(z[:, :, 1:], z0[:, :, 1:]))
        self.assertTrue(torch.equal(z, z0))

    def test_exp02_cli_dry_run(self):
        output = io.StringIO()
        with redirect_stdout(output):
            result = exp02_loop_ablation.main([
                "--dry-run", "--cases", "yoasobi_idol,detox_jp",
                "--methods", "baseline,soft_end,overlap_cosine,overlap_flow,circular_shift",
            ])
        self.assertEqual(result, 0)
        rows = json.loads(output.getvalue())
        self.assertEqual(len(rows), 10)
        for row in rows:
            if row["method"].startswith("overlap_"):
                self.assertEqual((row["gen_frames"], row["effective_overlap"]), (65, 16))
            self.assertEqual(row["output_frames"], 48 if row["method"] == "soft_end" else 49)

    def test_exp02b_wan_cli_dry_run(self):
        from unittest.mock import patch
        from inference.benchmark import exp02b_wan_quality

        output = io.StringIO()
        with patch.object(exp02b_wan_quality.Path, "is_file", return_value=True), redirect_stdout(output):
            result = exp02b_wan_quality.main(["--dry-run", "--cases", "waves,yoasobi_idol", "--lora-path", "none"])
        self.assertEqual(result, 0)
        plan = json.loads(output.getvalue())
        self.assertEqual(list(plan["cases"]), ["waves", "yoasobi_idol"])
        self.assertEqual(plan["lora_scale"], 0.65)
        self.assertEqual(plan["steps"], 24)

    def test_exp02b_wan_albums5_dry_run(self):
        from inference.benchmark import exp02b_wan_quality

        names = "detox_jp,hotel_origin,yoasobi_idol,billie_hmhas,radwimps_yourname"
        output = io.StringIO()
        with redirect_stdout(output):
            result = exp02b_wan_quality.main([
                "--dry-run", "--cases", names, "--lora-path", "none", "--lora-scale", "0.5",
            ])
        self.assertEqual(result, 0)
        plan = json.loads(output.getvalue())
        self.assertEqual(plan["lora_scale"], 0.5)
        self.assertEqual(list(plan["cases"]), names.split(","))
        for name, case in plan["cases"].items():
            filename = "DETOX_JP.jpg" if name == "detox_jp" else f"{name}.jpg"
            self.assertEqual(case["image_path"], str(exp02b_wan_quality.REPO_ROOT / "album_arts" / filename))
            self.assertIsNone(case["roi_path"])

    def test_static_lock_preserves_text_roi_and_keeps_outer_motion(self):
        from inference.static_lock import apply_static_lock

        rng = np.random.default_rng(42)
        frames = rng.integers(0, 256, (16, 64, 64, 3), dtype=np.uint8)
        reference = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
        locked = apply_static_lock(frames, reference, boxes=[[0.25, 0.10, 0.75, 0.35]],
                                   border_ratio=0.05, feather_px=4)
        self.assertEqual(locked.shape, frames.shape)
        self.assertEqual(locked.dtype, np.uint8)
        error = np.abs(locked.astype(np.int16) - reference)
        self.assertLessEqual(error[:, 10:19, 20:45].max(), 0.5)
        self.assertEqual(error[:, 0].max(), 0)
        self.assertEqual(error[:, :, 0].max(), 0)
        motion = np.diff(locked[:, 32:53, 16:49].astype(np.int16), axis=0)
        self.assertGreater(np.abs(motion).mean(), 10.0)

    def test_exp02b_wan_static_lock_dry_run(self):
        from inference.benchmark import exp02b_wan_quality

        output = io.StringIO()
        with redirect_stdout(output):
            result = exp02b_wan_quality.main([
                "--dry-run", "--cases", "detox_jp,hotel_origin,radwimps_yourname",
                "--static-lock", "--lora-path", "none", "--lora-scale", "0.45",
            ])
        self.assertEqual(result, 0)
        plan = json.loads(output.getvalue())
        self.assertIs(plan["static_lock"], True)
        cases = plan["cases"]
        self.assertEqual(cases["detox_jp"]["static_boxes"], [[0.38, 0.05, 0.62, 0.20]])
        self.assertEqual(cases["radwimps_yourname"]["static_boxes"], [[0.015, 0.560, 0.070, 0.785]])
        self.assertEqual(cases["hotel_origin"]["static_border_ratio"], 0.035)


class WanMotionMaskTests(unittest.TestCase):
    def test_box_polygon_and_feather(self):
        from inference.motion_mask import build_motion_mask

        boxes = [(-0.2, 0.25, 0.313, 0.75)]
        polygon = [(0.6, 0.2), (1.1, 0.2), (1, 0.8)]
        mask = build_motion_mask(64, 32, boxes, [polygon], feather_px=0)
        self.assertEqual(mask.shape, (32, 64))
        self.assertEqual(mask.dtype, np.float32)
        self.assertTrue(np.all(mask[8:24, :21] == 1))
        self.assertEqual(mask[16, 21], 0)
        self.assertEqual(mask[16, 63], 1)
        self.assertEqual(mask[23, 40], 0)
        soft = build_motion_mask(64, 32, boxes, feather_px=4)
        edge = soft[16, 18:24]
        self.assertTrue(np.all(np.diff(edge) < 0))
        self.assertTrue(np.all((0 < edge) & (edge < 1)))

    def test_invalid_mask_inputs(self):
        from inference.motion_mask import build_motion_mask

        for width, height, feather in [(0, 8, 1), (8, -1, 1), (8, 8, -1)]:
            with self.subTest(width=width, height=height, feather=feather), self.assertRaises(ValueError):
                build_motion_mask(width, height, feather_px=feather)
        for polygon in [[], [(0, 0), (1, 1)], [(0, 0, 0)] * 3, [1, 2, 3]]:
            with self.subTest(polygon=polygon), self.assertRaises(ValueError):
                build_motion_mask(8, 8, polygons=[polygon])

    def test_latent_mask_resize(self):
        import torch
        from inference.motion_mask import motion_mask_to_latent

        mask = np.tile([-1.0, -1.0, 2.0, 2.0], (4, 1))
        for h, w in [(2, 2), (6, 8)]:
            result = motion_mask_to_latent(mask, h, w, device="cpu", dtype=torch.float64)
            self.assertEqual(result.shape, (1, 1, 1, h, w))
            self.assertEqual(result.dtype, torch.float64)
            self.assertEqual(result.device, torch.device("cpu"))
            self.assertEqual((result.min().item(), result.max().item()), (0, 1))

    def test_motion_roi_boxes(self):
        from inference.motion_mask import motion_roi_boxes

        boxes = [(-1, 0.1, 0.5, 0.6), (1, 0, 2, 1)]
        polygons = [[(0.2, -1), (2, 0.4), (0.3, 0.7)], [(0, 0)] * 3]
        self.assertEqual(motion_roi_boxes(boxes, polygons), [[0, 0.1, 0.5, 0.6], [0.2, 0, 1, 0.7]])

    def test_anchor_callback(self):
        import torch
        from inference.motion_mask import make_wan_latent_motion_mask_callback

        model = torch.arange(12, dtype=torch.float32).reshape(1, 1, 3, 2, 2)
        static, noise = model + 5, model - 2
        mask = torch.tensor([[0, 1], [0.5, 1]]).reshape(1, 1, 1, 2, 2)
        callback = make_wan_latent_motion_mask_callback(static, noise, mask, 3, anchor_ratio=0.4)
        kwargs = {"latents": model}
        for custom in (False, True):
            scheduler = SimpleNamespace(sigmas=torch.tensor([1.0, 0.75, 0.25]))
            if custom:
                scheduler._sigma_to_alpha_sigma_t = lambda s: (1 - s, s / 2)
            pipe = SimpleNamespace(scheduler=scheduler)
            for step, sigma in enumerate([0.75, 0.25]):
                out = callback(pipe, step, None, kwargs)["latents"]
                anchor = (1 - sigma) * static + (sigma / 2 if custom else sigma) * noise
                torch.testing.assert_close(out[:, :, :1], model[:, :, :1])
                torch.testing.assert_close(out[:, :, 1:], (model * mask + anchor * (1 - mask))[:, :, 1:])
            self.assertIs(callback(pipe, 2, None, kwargs), kwargs)

    def test_motion_mask_cli(self):
        from inference.benchmark import exp02b_wan_quality

        names = "detox_jp,hotel_origin,radwimps_yourname"
        argv = ["--dry-run", "--cases", names, "--motion-mask", "--static-lock", "--lora-path", "none"]
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(exp02b_wan_quality.main(argv), 0)
        plan = json.loads(output.getvalue())
        self.assertTrue(plan["motion_mask"] and plan["static_lock"])
        for name in names.split(","):
            case = plan["cases"][name]
            self.assertTrue(case["motion_boxes"] or case["motion_polygons"])
        for flag, value in [("--anchor-ratio", "1.5"), ("--anchor-strength", "-0.1"), ("--motion-feather-px", "-1")]:
            error = io.StringIO()
            with redirect_stderr(error), self.assertRaises(SystemExit) as caught:
                exp02b_wan_quality.main(argv + [flag, value])
            self.assertEqual(caught.exception.code, 2)
            self.assertIn(flag, error.getvalue().split("error:")[-1])

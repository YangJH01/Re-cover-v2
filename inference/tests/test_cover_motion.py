"""Regression tests for patch learning and image-only animation. No model downloads."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from inference.cover_motion.animate import CoverAnimator, display_image
from inference.cover_motion.encoder import grid_size
from inference.cover_motion.head import MotionHead, head_loss, load_head, save_head
from inference.cover_motion.inputs import MEAN, STD
from inference.cover_motion.lite import inputs
from inference.cover_motion.metrics import average_precision, vector_metrics
from inference.cover_motion.planner import Plan, isolate, make_plan
from inference.cover_motion.prepare import prepare_view
from inference.cover_motion.render import Loop, write_loop
from inference.cover_motion.split import split_groups
from inference.cover_motion.train import check_cache, split_rows


class PatchLearningTests(unittest.TestCase):
    def test_cpu_input_normalization_and_aspect(self):
        sample = np.random.default_rng(7).integers(0, 256, (48, 64, 3), dtype=np.uint8)
        for shape, budget in [((1600, 900), 576), ((512, 512), 1296), ((220, 300), 576)]:
            image = Image.fromarray(sample).resize(shape)
            w, h = grid_size(shape, budget)
            expected = image.resize((w * 14, h * 14), Image.Resampling.BICUBIC)
            x = torch.from_numpy(np.array(expected)).permute(2, 0, 1) / 255
            x = (x - torch.tensor(MEAN)[:, None, None]) / torch.tensor(STD)[:, None, None]
            pixels = inputs(image, budget)["pixels"]
            self.assertEqual(pixels.dtype, np.float32)
            self.assertTrue(pixels.flags.c_contiguous)
            np.testing.assert_array_equal(pixels, x[None].numpy())

    def test_model_directory_has_unambiguous_runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                CoverAnimator(folder)
            (folder / "motion.onnx").touch()
            with self.assertRaisesRegex(ValueError, "CPU"):
                CoverAnimator(folder, device="cuda")
            (folder / "head.safetensors").touch()
            with self.assertRaisesRegex(ValueError, "separate"):
                CoverAnimator(folder)

    def test_aspect_and_crop_units(self):
        self.assertEqual(grid_size((1600, 900), 576), (32, 18))
        self.assertEqual(grid_size((800, 800), 576), (24, 24))
        rgb = np.zeros((48, 96, 3), np.uint8)
        rgb[:, 48:, 0] = 255
        maps = np.zeros((24, 48, 7), np.float32)
        maps[:, 24:, 0] = 0.25
        maps[:, 24:, 1] = -0.125
        photo, grid, y = prepare_view(Image.fromarray(rgb), maps, "active", 576)
        self.assertEqual(grid, (24, 24))
        self.assertTrue((np.asarray(photo)[:, :, 0] == 255).all())
        np.testing.assert_allclose(y[0], 0.50)
        np.testing.assert_allclose(y[1], -0.125)
        np.testing.assert_allclose(y[4], np.hypot(0.25, 0.125))
        self.assertEqual(maps[0, -1, 0], 0.25)

    def test_holdout_cannot_leak_by_author_or_transitive_copy(self):
        rows = [{"id": str(i), "group": str(i), "digest": str(i)} for i in range(12)]
        rows[1]["group"] = rows[0]["group"]
        rows[2]["digest"] = rows[1]["digest"]
        vectors = np.eye(12)
        vectors[3] = vectors[2]
        data = split_groups(rows, vectors, seed=7, development=["0"])
        self.assertEqual(len({r["fold"] for r in data[:4]}), 1)
        self.assertGreaterEqual(data[3]["fold"], 0)
        train, val = split_rows(data, "cv", 0)
        _, test = split_rows(data, "test")
        self.assertTrue(test)
        self.assertFalse(set(test).intersection(train + val))
        data[1]["fold"] = -1
        with self.assertRaises(ValueError):
            split_rows(data, "cv", 1)

    def test_metrics_do_not_reward_blank_motion_or_favorable_tie_order(self):
        self.assertEqual(average_precision([0, 0, 0], [True, False, False]), 1 / 3)
        self.assertEqual(average_precision([0, 0, 0], [False, False, True]), 1 / 3)
        self.assertIsNone(average_precision([1], [False]))
        field = np.zeros((2, 9, 7), np.float32)
        field[0, 1:, :] = 1
        self.assertEqual(vector_metrics(-field, field)["cosine"], -1)
        self.assertEqual(vector_metrics(np.zeros_like(field), field)["active_epe"], 1)

    def test_author_leakage_even_if_split_file_renames_a_group(self):
        records = [{"id": "a", "group": "x", "fold": 0}, {"id": "b", "group": "y", "fold": -1}]
        cache = [
            {"id": "a", "group": "same", "digest": "one", "patch_budget": 576},
            {"id": "b", "group": "same", "digest": "two", "patch_budget": 576},
        ]
        with self.assertRaises(ValueError):
            check_cache(records, cache, 576)
        cache[1]["group"] = "different"
        with self.assertRaises(ValueError):
            check_cache(records, cache, 1296)

    def test_padding_mask_and_checkpoint_roundtrip(self):
        x = torch.randn(1, 384, 5, 7)
        m = MotionHead("spatial", 384, 32).eval()
        y = m(x)
        t = torch.zeros_like(y)
        valid = torch.ones((1, 1, 5, 7), dtype=torch.bool)
        valid[..., -1] = False
        loss = head_loss(y, t, valid, smoothness=0.2, direction_weight=0.1)
        loss.backward()
        self.assertTrue(torch.isfinite(m.net[0].weight.grad).all())
        t[..., -1] = 1
        self.assertAlmostEqual(loss.item(), head_loss(y, t, valid, smoothness=0.2).item())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "head.safetensors"
            save_head(m, path, budget=576)
            restored, budget = load_head(path, "cpu")
            self.assertEqual(budget, 576)
            torch.testing.assert_close(restored(x), y)


class RenderTests(unittest.TestCase):
    def test_hair_mask_stays_on_supported_part_of_same_color_object(self):
        rgb = np.full((128, 128, 3), 20, np.uint8)
        rgb[15:100, 40:80] = [150, 80, 90]
        prior = np.zeros((128, 128), np.float32)
        prior[15:50, 40:80] = 1
        mask = isolate(rgb, prior, hair=True)
        self.assertIsNotNone(mask)
        self.assertTrue(mask[25:40, 45:75].all())
        self.assertFalse(mask[50:].any())

    def setUp(self):
        self.image = np.random.default_rng(7).integers(0, 256, (48, 84, 3), dtype=np.uint8)
        self.zero = np.zeros(self.image.shape[:2], np.float32)
        self.xy = np.zeros((*self.zero.shape, 2), np.float32)

    def test_oscillation_and_hold(self):
        # Reproduces float64 promotion by percentile-based hair anchors.
        for kind in ("hair", "fabric", "water", "scene"):
            with self.subTest(subject=kind):
                guard = self.zero.copy()
                guard[:12] = 1
                plan = Plan(
                    self.xy + 0.12,
                    self.zero + 0.8,
                    self.xy,
                    self.zero + 0.4,
                    self.zero + 0.1,
                    guard,
                    None,
                    kind,
                )
                loop = Loop(self.image, plan)
                np.testing.assert_array_equal(loop.frame(0), loop.frame(1))
                np.testing.assert_array_equal(loop.frame(0.37)[:12], self.image[:12])
                self.assertFalse(np.array_equal(loop.frame(0.1), loop.frame(0.25)))
                np.testing.assert_array_equal(Loop(self.image, plan, 0).frame(0.4), self.image)

    def test_parallel_frames_preserve_order_and_drain_final_partial_batch(self):
        mask = np.zeros_like(self.zero, np.uint8)
        mask[10:32, 23:41] = 1
        plan = Plan(
            self.xy + 0.2, self.zero + 0.8, self.xy, self.zero + 0.5, self.zero, self.zero, mask, "hair"
        )
        loop = Loop(self.image, plan)
        baseline = list(loop.frames(11))
        for workers in (2, 3, 4):
            np.testing.assert_array_equal(list(loop.frames(11, workers=workers)), baseline)
        np.testing.assert_array_equal(list(loop.frames(2, workers=4)), list(loop.frames(2)))
        with self.assertRaises(ValueError):
            list(loop.frames(10, workers=0))

    def test_negative_evidence_preserves_cutout_and_whole_frame(self):
        mask = np.zeros_like(self.zero, np.uint8)
        mask[15:30, 20:40] = 1
        plan = Plan(self.xy, self.zero, self.xy, self.zero, self.zero, self.zero, mask, "low-confidence")
        np.testing.assert_array_equal(Loop(self.image, plan).frame(0.3), self.image)

    def test_full_text_protection_and_non_square_encoding(self):
        p = np.ones((9, 4, 7), np.float32)
        plan = make_plan(self.image, p, {}, self.zero + 1)
        np.testing.assert_array_equal(Loop(self.image, plan).frame(0.25), self.image)
        resized = display_image(Image.fromarray(self.image), 97)
        self.assertTrue(all(d % 2 == 0 for d in resized.shape[:2]))
        moving = Loop(self.image, make_plan(self.image, p, {}, self.zero))
        with tempfile.TemporaryDirectory() as tmp:
            final = Path(tmp) / "loop.mp4"
            write_loop(moving, final, 8, 8)
            cap = cv2.VideoCapture(str(final))
            try:
                self.assertEqual(cap.get(cv2.CAP_PROP_FRAME_COUNT), 8)
                self.assertEqual(cap.read()[1].shape, self.image.shape)
            finally:
                cap.release()
            previous = final.read_bytes()
            with self.assertRaises(ValueError):
                write_loop(moving, final, 0, 8)
            self.assertEqual(previous, final.read_bytes())

    def test_low_confidence_preserves_geometry_and_protected_text(self):
        x = np.full((9, 6, 10), -15, np.float32)
        x[:4] = 0
        ink = self.zero.copy()
        ink[:5] = 1
        plan = make_plan(self.image, x, {}, ink)
        self.assertEqual(plan.subject, "low-confidence")
        loop = Loop(self.image, plan)
        self.assertIsNone(loop.wind)
        self.assertIsNone(loop.flow)
        self.assertIsNone(loop.ripple)
        np.testing.assert_array_equal(loop.frame(0.3)[:5], self.image[:5])
        np.testing.assert_array_equal(loop.frame(0), loop.frame(1))


if __name__ == "__main__":
    unittest.main()

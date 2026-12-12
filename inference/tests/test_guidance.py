"""Encoded edit requests, per-patch instructions and frame-level hold guarantees."""

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from inference.cover_motion.cinema.actor import PointHead
from inference.cover_motion.cinema.director import Direction
from inference.cover_motion.cinema.guidance import Flex
from inference.cover_motion.cinema.rain import Beads, hanging_drops
from inference.cover_motion.cinema.roles import POINTS
from inference.cover_motion.controls import ACTIONS, Guide
from inference.cover_motion.evidence import Evidence
from inference.tests.test_studio import blank


def instruction(action="wind", **changes):
    options = {
        "action": action,
        "amount": 125,
        "angle": 30,
        "strokes": [["move", 200, [[200, 500], [800, 500]]], ["hold", 65, [[500, 500]]]],
    }
    return Guide.parse(json.dumps({**options, **changes}))


class BrushTests(unittest.TestCase):
    def test_rejects_malformed_unbounded_or_ambiguous_actions(self):
        for raw in (None, "x" * 6145, "[]", '"이동"', "{", "[0]", "{}"):
            with self.subTest(raw=str(raw)[:10]), self.assertRaises(ValueError):
                Guide.parse(raw)
        for change in (
            {"action": "unsupported"},
            {"angle": 360},
            {"angle": False},
            {"amount": 176},
            {"amount": 24},
            {"file": "unexpected"},
            {"action": "auto"},
            {"strokes": []},
            {"strokes": [["hold", 20, [[100, 100]]]]},
            {"strokes": [["move", 50, []]]},
            {"strokes": [["move", 351, [[100, 100]]]]},
            {"strokes": [["move", 100, [[True, 50]]]]},
            {"strokes": [["move", 100, [[50, np.inf]]]]},
            {"strokes": [["move", 100, [[-1, 50]]]]},
            {"strokes": [["move", 100, [[1001, 50]]]]},
            {"strokes": [["move", 100, [[100, 50]]]] * 33},
            {"strokes": [["move", 100, [[100, 50]] * 385]]},
        ):
            with self.subTest(field=next(iter(change))), self.assertRaises(ValueError):
                instruction(**change)

    def test_brush_scales_to_short_side_and_holds_win_over_paint(self):
        guide = instruction()
        self.assertEqual(Guide.parse(guide.encode()), guide)
        self.assertEqual(guide.angle, 30)
        self.assertEqual(instruction("water").angle, 0)
        for shape in ((101, 201), (201, 101)):
            move, fixed = guide.masks(shape)
            h, w = shape[0] // 2, shape[1] // 2
            self.assertEqual((move[h, w], fixed[h, w]), (1, 1))
            self.assertEqual((move[h + 18, w], fixed[h + 18, w]), (1, 0))
            self.assertEqual((move[h + 22, w], fixed[h + 22, w]), (0, 1))
            self.assertEqual((move[0, 0], fixed[0, 0]), (0, 1))

    def test_local_scenes_loop_and_protect_unpainted_and_held_pixels(self):
        y, x = np.indices((192, 256))
        img = np.uint8(np.dstack((x, y, 120 + 64 * np.cos(x * 0.18 + y * 0.25))))
        prior, text, materials = blank(*img.shape[:2])
        for action in ACTIONS:
            if action == "auto":
                continue
            with self.subTest(action=action):
                guide = instruction(action)
                scene = guide.compose(img, prior, materials, text, Evidence(), 1.25, self.fail)
                _, held = guide.masks(img.shape[:2])
                first = scene.frame(0)
                np.testing.assert_array_equal(first, scene.frame(1))
                other = scene.frame(0.36)
                self.assertGreater(np.count_nonzero(first != other), 100)
                np.testing.assert_array_equal(other[held > 0], img[held > 0])
                scene.strength = 0
                np.testing.assert_array_equal(scene.frame(0.36), img)

    def test_auto_uses_existing_motion_and_holds_only_the_brushed_area(self):
        y, x = np.indices((120, 160))
        img = np.uint8(np.dstack((x, y, 110 + 90 * np.sin(0.4 * x))))
        prior, text, materials = blank(*img.shape[:2])

        def automatic():
            return Flex(img, 1, np.ones_like(text), text, "wind")

        guide = instruction("auto", strokes=[["hold", 125, [[500, 500]]]])
        scene = guide.compose(img, prior, materials, text, Evidence(), 1, automatic)
        expected = automatic().frame(0.37)
        edited = scene.frame(0.37)
        self.assertEqual(scene.name, automatic().name)
        self.assertFalse(np.array_equal(expected[54:66, 75:85], img[54:66, 75:85]))
        np.testing.assert_array_equal(edited[54:66, 75:85], img[54:66, 75:85])
        np.testing.assert_array_equal(edited[:, :30], expected[:, :30])
        self.assertFalse(text.any())


class InstructionTests(unittest.TestCase):
    def test_whole_cover_points_use_percentages_and_leave_unknown_patches_unlabeled(self):
        from inference.train_points import examples

        grid = np.arange(2 * 3 * 5, dtype=np.float32).reshape(2, 3, 5)
        x, y = examples(grid, {"water": [[0, 0], [99.9, 99.9]], "hold": [[25, 50]]})
        self.assertEqual(x.shape, (3, 4))
        np.testing.assert_array_equal(y, [0, 0, 8])
        np.testing.assert_array_equal(x[:, :2], [[0, 15], [14, 29], [6, 21]])
        np.testing.assert_array_equal(x[:, 2:], [[7, 22]] * 3)
        for bad in ({"wind": [[1, 2]]}, {"hold": [[1, 2]]}, {"hold": [[0, 0]], "wind": [[100, 7]]}):
            with self.assertRaises(ValueError):
                examples(grid, bad)

    def test_context_and_patch_coefficients_have_distinct_roles(self):
        import torch

        with tempfile.TemporaryDirectory() as temp, torch.inference_mode():
            path = Path(temp) / "coefficients.npy"
            weights = np.zeros((1537, len(POINTS)), np.float32)
            weights[0, 0], weights[768, 1], weights[-1, 2] = 2, 3, -1
            np.save(path, weights)
            patches = torch.zeros(1, 2, 768)
            patches[0, 1, 0] = 2
            result = PointHead(path)(patches).numpy()
            np.testing.assert_array_equal(result[0, :, :3], [[0, 3, -1], [4, 3, -1]])
            weights[0, 0] = np.nan
            np.save(path, weights)
            with self.assertRaises(ValueError):
                PointHead(path)

    def test_points_are_finite_normalized_and_aligned_with_actors(self):
        evidence = Evidence()
        evidence.actors = {"leaf": np.zeros((3, 4), np.float32)}
        good = np.zeros((len(POINTS), 3, 4), np.float32)
        good[1, 0, 1] = 1000
        evidence.set_points(good)
        np.testing.assert_allclose(evidence.points.sum(axis=0), 1)
        self.assertEqual(evidence.points[1, 0, 1], 1)
        for wrong in (good[:-1], good[:, :0], good[0], good.transpose(0, 2, 1), good + np.nan):
            with self.assertRaises(ValueError):
                evidence.set_points(wrong)

    def test_beads_follow_separate_tracks_and_avoid_a_colored_foreground(self):
        img = np.full((320, 480, 3), 183, np.uint8)
        prior, text, materials = blank(*img.shape[:2])
        for x in range(32, 456, 30):
            cv2.circle(img, (x, 91), 5, (39, 39, 39), 1)
        img[86:205, 210:246] = [217, 43, 48]
        hint = Direction(img, prior, materials, text, Evidence())
        tracks = hanging_drops(hint)
        self.assertGreaterEqual(len(tracks), 6)
        scene = Beads(hint, 1, tracks)
        np.testing.assert_array_equal(scene.frame(0), scene.frame(1))
        self.assertFalse(np.array_equal(scene.frame(0), scene.frame(0.4)))
        np.testing.assert_array_equal(scene.frame(0.4)[90:198, 212:244], img[90:198, 212:244])
        hint.guard[:] = 1
        self.assertEqual(hanging_drops(hint), [])

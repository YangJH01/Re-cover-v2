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
        "strokes": [
            ["move", 200, [[200, 500], [800, 500]]],
            ["hold", 65, [[500, 500]]],
        ],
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

    def test_selection_requires_an_eligible_effect_and_single_point_strokes(self):
        seed = ["pick", 175, [[0, 1000]]]
        for action in ("auto", "float", "spin"):
            with self.subTest(action=action), self.assertRaises(ValueError):
                instruction(action, strokes=[seed])
        for lines in ([seed] * 9, [["pick", 15, [[70, 80], [90, 20]]]]):
            with self.assertRaises(ValueError):
                instruction(strokes=lines)
        g = instruction(strokes=[seed] * 8)
        self.assertEqual(g.picks, [(0, 1000)] * 8)
        self.assertEqual(g, instruction(strokes=[["pick", 15, [[0, 1000]]]] * 8))
        paint, fixed = g.masks((65, 99))
        self.assertEqual((paint[-1, 0], paint[0, -1], fixed.max()), (1, 0, 0))

    def test_suggestion_and_preview_use_saved_patch_scores_and_respect_protection(self):
        from inference.cover_motion.cinema.affinity import preview, save_selection, suggestions
        from inference.cover_motion.cinema.roles import DETAILS, ROLES
        from inference.cover_motion.inputs import SURFACES

        y, x = np.indices((128, 256))
        img = np.uint8(np.dstack((x, y, 120 + 67 * np.sin(x / 7 + y / 10))))
        prior, text, materials = blank(*x.shape)
        text[:, :64] = 1
        plane = np.zeros((8, 16), np.float32)
        materials = dict.fromkeys(materials, plane)
        points = np.zeros((len(POINTS), 8, 16), np.float32)
        points[2, 3:6, 7:11] = 0.86
        points[2, 2:6, :4] = 0.99  # The strongest area is covered with text.
        points[-1] = 1 - points[2]
        e = Evidence(
            points=points, actors=dict.fromkeys(ROLES, plane),
            details=dict.fromkeys(DETAILS, plane), surfaces=dict.fromkeys(SURFACES, plane),
            response=np.zeros((4, 8, 16), np.float32),
        )
        weights = np.zeros(47, np.float32)
        weights[6], weights[-1] = 16, -8
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "edit.npz"
            save_selection(path, e, text)
            hints = suggestions(path)
            self.assertEqual(set(hints), set(POINTS[:7]))
            self.assertTrue(410 < hints["wind"][0] < 670)

            from inference.cover_motion.cinema import anchor

            trained = Path(tmp) / anchor.FILE
            location = np.zeros(anchor.WIDTH, np.float32)
            location[2], location[8] = 4, -12  # Neighborhood score minus text.
            np.save(trained, location)
            self.assertTrue(410 < suggestions(path, img, trained)["wind"][0] < 670)
            guide = instruction(strokes=[["pick", 15, [hints["wind"]]], ["hold", 55, [[500, 500]]]])
            raw = preview(img, guide, path, weights)
        alpha = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)[:, :, 3]
        scene = guide.compose(img, prior, materials, text, e, 1.25, self.fail, affinity=weights)
        _, hold = guide.masks(text.shape)
        self.assertGreater(alpha[:, 139:165].max(), 100)
        self.assertEqual(alpha[hold > 0].max(), 0)
        self.assertEqual(alpha[:, :58].max(), 0)
        frame = scene.frame(0.37)
        np.testing.assert_array_equal(frame[hold > 0], img[hold > 0])
        np.testing.assert_array_equal(frame[:, :58], img[:, :58])
        np.testing.assert_array_equal(scene.frame(0), scene.frame(1))
        self.assertGreater((frame != img).sum(), 200)
        with self.assertRaises(ValueError):
            guide.compose(img, prior, materials, text, e, 1.25, self.fail)

    def test_selection_parameters_have_a_fixed_shape_and_finite_values(self):
        from inference.cover_motion.cinema.affinity import load_weights

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "weights.npy"
            for bad in (np.zeros((47, 1), np.float32), np.zeros(47), np.full(47, np.nan, np.float32)):
                np.save(path, bad)
                with self.assertRaises(ValueError):
                    load_weights(path)
            good = np.zeros(47, np.float32)
            np.save(path, good)
            np.testing.assert_array_equal(load_weights(path), good)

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

    def test_air_samples_do_not_carry_a_colored_marker_or_bridge_disconnected_areas(self):
        from inference.cover_motion.cinema.guidance import Drift

        y, x = np.indices((256, 320))
        img = np.uint8(np.full((256, 320, 3), [66, 102, 148]))
        img[127:] = 220
        img[56:60, 158:162] = [240, 1, 1]
        mask = np.float32((y < 115) | ((x - 152) ** 2 + (y - 160) ** 2 < 8 ** 2))
        scene = Drift(img, 1, mask, np.zeros_like(mask))
        np.testing.assert_array_equal(scene.frame(0), scene.frame(1))
        for p in (0.17, 0.38, 0.75):
            frame = scene.frame(p)
            np.testing.assert_array_equal(frame[56:60, 158:162], img[56:60, 158:162])
            self.assertLess(np.max(np.abs(frame[140:185].astype(int) - 220)), 16)
            self.assertEqual(np.count_nonzero(frame[:115, :, 0] > 180), 16)
            self.assertGreater(np.count_nonzero(frame[:110] != img[:110]), 200)

    def test_printed_stripes_cover_the_moving_pigment_in_either_orientation(self):
        from inference.cover_motion.cinema.stencil import screened_ink, print_motion

        y, x = np.indices((240, 292))
        sheet = np.full((240, 292, 3), 250, np.uint8)
        sheet[(x - 146) ** 2 + (y - 120) ** 2 < 79 ** 2] = [226, 62, 12]
        self.assertIsNone(screened_ink(sheet))
        sheet[y % 12 < 4] = 1
        self.assertIsNone(screened_ink(np.repeat(sheet[:, :, :1], 3, axis=2)))
        for rgb in (sheet, sheet.transpose(1, 0, 2)):
            layer = screened_ink(rgb)
            self.assertIsNotNone(layer)
            v, u = np.indices(rgb.shape[:2], np.float32)
            moved = print_motion(layer, u, v, 9, 7, 1)
            stripes = rgb.max(2) == 1
            np.testing.assert_array_equal(moved[stripes], rgb[stripes])
            self.assertGreater(np.count_nonzero(np.abs(moved - rgb) > 50), 600)

    def test_local_scenes_loop_and_protect_unpainted_and_held_pixels(self):
        y, x = np.indices((192, 256))
        img = np.uint8(np.dstack((x, y, 120 + 64 * np.cos(x * 0.18 + y * 0.25))))
        prior, text, materials = blank(*img.shape[:2])
        for action in ACTIONS:
            if action == "auto":
                continue
            with self.subTest(action=action):
                guide = instruction(action)
                scene = guide.compose(
                    img, prior, materials, text, Evidence(), 1.25, self.fail
                )
                _, held = guide.masks(img.shape[:2])
                first = scene.frame(0)
                np.testing.assert_array_equal(first, scene.frame(1))
                other = scene.frame(0.36)
                self.assertGreater(np.count_nonzero(first != other), 100)
                np.testing.assert_array_equal(other[held > 0], img[held > 0])
                scene.strength = 0
                np.testing.assert_array_equal(scene.frame(0.36), img)

    def test_turntable_moves_material_and_never_copies_held_ink(self):
        img = np.full((201, 301, 3), 51, np.uint8)
        prior, text, materials = blank(*img.shape[:2])
        # Two separate disks, each with a blue marker above the pivot.
        img[57:64, 72:79] = img[57:64, 222:229] = [0, 0, 240]
        img[97:104, 102:109] = [230, 0, 0]
        strokes = [
            ["move", 320, [[250, 500]]],
            ["move", 320, [[750, 500]]],
            ["hold", 50, [[350, 500]]],
        ]
        clockwise = instruction("spin", angle=0, strokes=strokes)
        self.assertEqual(clockwise, instruction("spin", angle=30, strokes=strokes))
        self.assertNotEqual(clockwise, instruction("spin", angle=180, strokes=strokes))
        for angle, strength, offset in ((0, 1, 40), (180, 1, -40), (0, 1.5, 0)):
            guide = instruction("spin", angle=angle, strokes=strokes)
            scene = guide.compose(img, prior, materials, text, Evidence(), strength, self.fail)
            turned = scene.frame(0.25)
            self.assertEqual(turned[100 if offset else 140, 225 + offset, 2], 240)
            if offset == 40:
                # The hold occludes the left part of the rotated marker.
                self.assertEqual(turned[100, 115, 2], 51)
                self.assertEqual(turned[100, 117, 2], 240)
            else:
                self.assertEqual(turned[100 if offset else 140, 75 + offset, 2], 240)
            np.testing.assert_array_equal(turned[:, :, 0] > 200, img[:, :, 0] > 200)
            np.testing.assert_array_equal(scene.frame(0), scene.frame(1))
        large = [["move", 500, [[500, 500]]]]
        instruction("spin", strokes=large)
        with self.assertRaises(ValueError):
            instruction("wind", strokes=large)
        with self.assertRaises(ValueError):
            instruction("spin", strokes=large + [["hold", 351, [[500, 500]]]])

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
    def test_whole_cover_points_use_percentages_and_leave_unknown_patches_unlabeled(
        self,
    ):
        from inference.train_points import examples

        grid = np.arange(2 * 3 * 5, dtype=np.float32).reshape(2, 3, 5)
        x, y = examples(grid, {"water": [[0, 0], [99.9, 99.9]], "hold": [[25, 50]]})
        self.assertEqual(x.shape, (3, 4))
        np.testing.assert_array_equal(y, [0, 0, 8])
        np.testing.assert_array_equal(x[:, :2], [[0, 15], [14, 29], [6, 21]])
        np.testing.assert_array_equal(x[:, 2:], [[7, 22]] * 3)
        for bad in (
            {"wind": [[1, 2]]},
            {"hold": [[1, 2]]},
            {"hold": [[0, 0]], "wind": [[100, 7]]},
        ):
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
        for wrong in (
            good[:-1],
            good[:, :0],
            good[0],
            good.transpose(0, 2, 1),
            good + np.nan,
        ):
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
        np.testing.assert_array_equal(
            scene.frame(0.4)[90:198, 212:244], img[90:198, 212:244]
        )
        hint.guard[:] = 1
        self.assertEqual(hanging_drops(hint), [])


class GraphicTests(unittest.TestCase):
    def test_printed_spokes_counter_rotate_only_with_repeating_teeth(self):
        from inference.cover_motion.cinema.clockwork import clockwork

        y, x = np.indices((640, 640), dtype=np.float32)
        prior, text, materials = blank(640, 640)
        for teeth in ((0, 0), (64, 80)):
            image = np.full((640, 640, 3), 250, np.uint8)
            for i, (cx, cy) in enumerate(((173, 352), (467, 288))):
                a = np.arctan2(y - cy, x - cx)
                r = np.hypot(x - cx, y - cy)
                outer = 150 * (1 + 0.032 * np.tanh(2.45 * np.cos(a * teeth[i])))
                arm = r * np.abs(
                    np.sin((a - 0.125 + np.pi / 6) % (np.pi / 3) - np.pi / 6)
                )
                mask = np.minimum(
                    outer - r, np.maximum.reduce([48 - r, 6.9 - arm, r - 130.5])
                )
                image[mask > 0] = (74, 44, 19)
                image[mask > 1.85] = (158, 80, 43)
                for radius, color, width in (
                    (44, (41, 21, 17), 3),
                    (36, (255, 168, 74), -1),
                    (15, (42, 17, 32), -1),
                ):
                    cv2.circle(image, (cx, cy), radius, color, width, cv2.LINE_AA)
            s = Direction(image, prior, materials, text, Evidence())
            scene = clockwork(s, 1)
            if not teeth[0]:
                self.assertIsNone(scene)
                continue
            self.assertCountEqual([item[2] for item in scene.info["axes"]], teeth)
            np.testing.assert_array_equal(scene.frame(0), scene.frame(1))
            # Follow one spoke per wheel. At the quarter cycle, the nearest
            # visible material on the same circle must move in opposite directions.
            turned = scene.frame(0.25)
            for i, (cx, cy, n) in enumerate(scene.info["axes"]):
                angle = 0.125 + (-1) ** i * 0.442 * scene.info["axes"][0][2] / n
                u, v = round(cx + 90 * np.cos(angle)), round(cy + 90 * np.sin(angle))
                self.assertLess(turned[v, u].min(), 170)
                self.assertGreater(image[v, u].min(), 230)

    def test_spiral_requires_same_handed_curvature_and_returns_to_origin(self):
        from inference.cover_motion.cinema.spiral import Spiral, spiral_center

        y, x = np.indices((210, 284), dtype=np.float32)
        y -= 104
        x -= 152
        radius = np.hypot(x, y)
        prior, text, materials = blank(*x.shape)
        for pitch in (0, -0.1, 0.1):
            angle = (
                np.arctan2(y, x) - np.log(1 + radius) / pitch if pitch else radius * 0.3
            )
            v = 0.5 + 0.5 * np.cos(angle)
            image = np.uint8(np.stack([61 + 148 * v, 52 + 144 * v, 20 + 41 * v], 2))
            pivot = spiral_center(image, text)
            if not pitch:
                self.assertIsNone(pivot)
                continue
            np.testing.assert_allclose(pivot[:2], (152, 104), atol=2)
            self.assertAlmostEqual(pivot[-1], pitch, delta=0.01)
            s = Direction(image, prior, materials, text, Evidence())
            for strength in (0.5, 1.0):
                scene = Spiral(s, strength, pivot)
                np.testing.assert_array_equal(scene.frame(0), scene.frame(1))
                self.assertGreater(
                    np.count_nonzero(scene.frame(0.23) != scene.frame(0)), 300
                )

    def test_flock_uses_separate_silhouettes_and_only_releases_predicted_birds(self):
        from inference.cover_motion.cinema.flock import flying_birds

        img = np.full((280, 320, 3), (166, 194, 225), np.uint8)
        for cx, cy in [(102, 138), (215, 174)]:
            wing = np.array(
                [(-24, 5), (-8, -4), (0, -1), (8, -4), (24, 5), (8, 0), (0, 4), (-8, 0)]
            ) + [cx, cy]
            cv2.fillPoly(img, [wing.astype(np.int32)], (51, 68, 82))
        cv2.putText(
            img, "BIRDS", (12, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1
        )
        p, words, m = blank(*img.shape[:2])
        words[100:210] = 1
        words[:43] = 1
        e = Evidence()
        e.actors = {"animal": np.ones((12, 12), np.float32)}
        e.details = {
            "bird": np.full((12, 12), 12, np.float32),
            "wing": np.ones((12, 12), np.float32),
        }
        s = Direction(img, p, m, words, e)
        self.assertIsNone(flying_birds(s, e, 1))
        e.details["wing"] *= 7
        scene = flying_birds(s, e, 1)
        self.assertEqual(scene.info["silhouettes"], 2)
        a, b = scene.frame(0), scene.frame(0.23)
        np.testing.assert_array_equal(a, scene.frame(1))
        np.testing.assert_array_equal(b[:65], img[:65])
        for x in [102, 215]:
            self.assertTrue(
                np.any(a[80:210, x - 40 : x + 40] != b[80:210, x - 40 : x + 40])
            )

    def test_rotor_requires_repetition_and_keeps_axle_and_surround_in_place(self):
        from inference.cover_motion.cinema.rotor import turning_part

        h, w = 320, 385
        y, x = np.indices((h, w), dtype=np.float32)
        dx, dy = x - 179, y - 158
        dist, theta = np.hypot(dx, dy), np.arctan2(dy, dx)
        prior, text, materials = blank(h, w)
        e = Evidence()
        e.actors = {
            "circle": cv2.resize(
                np.float32(dist < 54), (32, 32), interpolation=cv2.INTER_AREA
            )
        }
        for count in (0, 13, 28):
            img = np.full((h, w, 3), (22, 53, 76), np.uint8)
            rim = (
                77 * (0.91 + 0.09 * np.tanh(2 * np.cos(count * theta))) if count else 77
            )
            img[dist < rim] = (144, 166, 139)
            for r, color in (
                (19, (54, 38, 47)),
                (15, (244, 238, 137)),
                (9, (34, 43, 33)),
            ):
                cv2.circle(img, (179, 158), r, color, -1, cv2.LINE_AA)
            cv2.circle(img, (222, 158), 4, (42, 38, 35), -1)
            s = Direction(img, prior, materials, text, e)
            scene = turning_part(s, e, 1)
            if count == 0:
                self.assertIsNone(scene)
                continue
            self.assertEqual(scene.info["sectors"], count)
            np.testing.assert_array_equal(scene.frame(1), scene.frame(0))
            rotated = scene.frame(0.25)
            fixed = (dist < 17) | (dist > 110)
            np.testing.assert_array_equal(rotated[fixed], img[fixed])
            self.assertLess(rotated[201, 179].max(), 64)
            self.assertGreater(rotated[158, 222].min(), 95)
            s.guard[:] = 1
            self.assertIsNone(turning_part(s, e, 1))

    def test_ink_survives_crossing_color_boundaries_and_respects_held_marks(self):
        from inference.cover_motion.cinema.stencil import SwayingPrint, separate

        y, x = np.indices((240, 308))
        left = x < 125
        paper = np.uint8(np.where(left[:, :, None], [30, 90, 66], [150, 64, 70]))
        drawing = np.abs(y - 116 - 19 * np.sin(x / 22)) < 15
        img = paper.copy()
        img[drawing] += np.array([93, 70, 18], np.uint8)
        split = separate(img)
        self.assertIsNotNone(split)
        prior, text, materials = blank(*x.shape)
        s = Direction(img, prior, materials, text, Evidence())
        s.guard[100:144, 33:50] = 1
        scene = SwayingPrint(s, 1, split)
        np.testing.assert_array_equal(scene.frame(0), scene.frame(1))
        changed = scene.frame(0.21)
        np.testing.assert_array_equal(changed[:70], img[:70])
        np.testing.assert_array_equal(changed[s.guard > 0], img[s.guard > 0])
        self.assertFalse(np.array_equal(changed[:, 123:127], img[:, 123:127]))
        self.assertLess(changed[:, :125, 0].max(), changed[:, 125:, 0].min())
        # Two unrelated designs that end on each side must be rejected.
        img[:, 115:148] = paper[:, 115:148]
        self.assertIsNone(separate(img))
        self.assertIsNone(separate(paper))

    def test_second_motion_cannot_unlock_the_first_or_bleed_across_the_guard(self):
        from inference.cover_motion.cinema.guidance import Together

        y, x = np.indices((144, 268))
        img = np.uint8(np.dstack((x % 255, y, 110 + 90 * np.sin(x * 0.4 + y * 0.5))))
        free = np.ones(x.shape, np.float32)
        a = Flex(img, 1, free, np.float32(x > 116), "wind")
        b = Flex(img, 1, free, np.float32(x < 156), "flow")
        both = Together(a, b, "flow")
        np.testing.assert_array_equal(both.frame(1), both.frame(0))
        actual = both.frame(0.388)
        np.testing.assert_array_equal(actual[:, :116], a.frame(0.388)[:, :116])
        np.testing.assert_array_equal(actual[:, 156:], b.frame(0.388)[:, 156:])
        np.testing.assert_array_equal(actual[:, 117:156], img[:, 117:156])

    def test_plant_confirmation_requires_matching_spatial_support(self):
        from inference.cover_motion.cinema.advisor import choose

        e = Evidence()
        probability = np.zeros((12, 12), np.float32)
        probability[:, 6:] = 0.81
        e.actors = {tag: probability for tag in ("leaf", "tree", "flower")}
        e.points = np.zeros((len(POINTS), 12, 12), np.float32)
        e.points[POINTS.index("wind")] = probability
        scores = np.zeros(9, np.float32)
        scores[5] = 0.85
        e.actors["light"] = probability * 0.4
        self.assertEqual(choose("local-wind", e, scores, {"light": 0.75}), "")
        e.points[POINTS.index("wind")] = probability[:, ::-1]
        self.assertEqual(choose("local-wind", e, scores, {"light": 0.75}), "light")
        self.assertEqual(choose("meteor", e, scores, {"light": 0.75}), "")
        scores[3], scores[8] = 0.45, 0.60
        self.assertEqual(choose("local-light", e, scores, {"body": 0.50}), "")
        scores[3] = 0.91
        self.assertEqual(choose("local-light", e, scores, {"body": 0.50}), "body")

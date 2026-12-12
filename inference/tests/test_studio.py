"""Studio regression checks with synthetic surfaces. No cover-specific coordinates or downloads."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

from inference.cover_motion.activity import (
    DynamicsHead,
    activity_loss,
    load_activity,
    save_activity,
)
from inference.cover_motion.evidence import Evidence
from inference.cover_motion.geometry import PatchGeometry
from inference.cover_motion.inputs import CONCEPTS, MATERIALS, SURFACES
from inference.cover_motion.preview import midranks, preview_changes
from inference.cover_motion.studio.core import split_layer
from inference.cover_motion.studio.director import build_scene
from inference.cover_motion.studio.ink import InkScene, prepare_ink
from inference.cover_motion.studio.meteor import MeteorScene, find_meteor
from inference.cover_motion.studio.ribbon import RibbonScene, ribbon_mask
from inference.cover_motion.surface import SurfaceHead


def blank(height, width):
    prior = np.zeros((9, 12, 16), np.float32)
    guard = np.zeros((height, width), np.float32)
    fields = {k: np.zeros((18, 24), np.float32) for k in MATERIALS}
    return prior, guard, fields


class StudioLearningTests(unittest.TestCase):
    def test_relative_depth_is_robust_to_scale_and_constant_images(self):
        evidence = Evidence()
        plane = np.arange(300, dtype=np.float32).reshape(15, 20)
        evidence.set_depth(plane)
        map_a = evidence.depth
        evidence.set_depth(3 * plane + 9)
        np.testing.assert_allclose(evidence.depth, map_a, atol=1e-6)
        evidence.set_depth(np.full((8, 11), 5, np.float32))
        self.assertFalse(evidence.depth.any())
        for broken in (np.full((2, 2), np.nan), np.zeros((1, 2, 3)), np.empty((0, 2))):
            with self.assertRaises(ValueError):
                evidence.set_depth(broken)

    def test_shared_depth_decoder_supports_rectangular_token_grids(self):
        from inference.cover_motion.depth import SharedDepth

        model = SharedDepth().eval()
        with torch.no_grad():
            for h, w in [(5, 8), (9, 7)]:
                states = [torch.zeros((1, 1 + h * w, 384))] * 13
                depth = model(states, h, w)
                self.assertEqual(depth.shape, (1, 1, 8 * h, 8 * w))
                self.assertTrue(torch.isfinite(depth).all())

    def test_temporal_labels_keep_the_axis_when_a_texture_reverses(self):
        texture = np.random.default_rng(3406).integers(0, 255, (112, 128, 3), dtype=np.uint8)
        for dim, expected in [(1, 1), (0, -1)]:
            later = np.roll(texture, 2, axis=dim)
            field = preview_changes([texture, later, texture], (8, 7))
            self.assertAlmostEqual(float(np.median(field[0])), 2.0, delta=0.13)
            self.assertGreater(float(np.median(field[2])) * expected, 0.94)
        flat = preview_changes([texture, texture], (8, 7))
        self.assertFalse(flat[1].any())
        np.testing.assert_allclose(midranks(flat[1:2]), 0.5)
        with self.assertRaises(ValueError):
            preview_changes([texture], (8, 7))

    def test_padded_regions_and_zero_energy_never_teach_an_axis(self):
        z = torch.zeros(1, 4, 5, 7, requires_grad=True)
        rank = torch.full((1, 2, 5, 7), 0.8)
        mask = torch.ones(1, 1, 5, 7, dtype=torch.bool)
        mask[:, :, :, :2] = False
        energy = torch.ones_like(mask, dtype=torch.float32)
        energy[:, :, -1] = 0
        loss = activity_loss(z, rank, torch.ones_like(rank), energy, mask)
        loss.backward()
        self.assertTrue(z.grad[0, 2, 0, 4].item() < 0)
        self.assertFalse(z.grad[:, 2:, -1].any())
        self.assertFalse(z.grad[:, :, :, :2].any())

    def test_texture_tensor_is_invariant_to_reversed_gradient(self):
        op = PatchGeometry()
        x = torch.linspace(-1, 1, 182).view(1, 1, 1, -1).expand(1, 3, 98, 182)
        along = op(x)
        reverse = op(-x)
        vertical = op(x.transpose(2, 3))
        self.assertEqual(along.shape, (1, 9, 7, 13))
        self.assertGreater(along[:, 0].mean().item(), 0.65)
        self.assertLess(vertical[:, 0].mean().item(), -0.65)
        torch.testing.assert_close(along[:, :2], reverse[:, :2], atol=1e-5, rtol=1e-4)

    def test_heads_share_backbone_and_round_trip_at_non_square_sizes(self):
        heads = [DynamicsHead(width=48).eval() for _ in range(2)]
        pixels = torch.rand(1, 3, 140, 182)
        patches = torch.randn(1, 768, 10, 13)
        with tempfile.TemporaryDirectory() as root, torch.no_grad():
            path = Path(root) / "activity.safetensors"
            save_activity(heads, path)
            actual = load_activity(path, "cpu")(patches, pixels)
            texture = PatchGeometry()(pixels)
            expected = torch.stack([net(patches, texture) for net in heads]).mean(0)
        self.assertEqual(actual.shape, (1, 4, 10, 13))
        torch.testing.assert_close(actual, expected)

    def test_context_uses_whole_image_even_when_subsampling_patches(self):
        net = SurfaceHead().eval()
        x = torch.randn(2, 23, 768)
        with torch.no_grad():
            region, global_scores = net(x)
            small, shared = net(x[:, :4], x.mean(1))
        self.assertEqual(region.shape, (2, 23, len(SURFACES)))
        self.assertEqual(global_scores.shape, (2, len(CONCEPTS)))
        torch.testing.assert_close(small, region[:, :4], atol=2e-5, rtol=1e-4)
        torch.testing.assert_close(shared, global_scores, atol=2e-5, rtol=1e-4)
        with self.assertRaises(ValueError):
            Evidence().set_context(np.full(len(CONCEPTS), np.nan), "student")

    def test_semantic_rank_does_not_create_missing_geometry(self):
        image = np.full((72, 164, 3), 60, np.uint8)
        prior, guard, fields = blank(72, 164)
        fields["sky"][:] = 0.9
        signals = Evidence(concepts={"meteor": -1.0, "sky": -4.0}, source="student")
        scene = build_scene(image, prior, fields, guard, evidence=signals)
        self.assertNotEqual(scene.name, "meteor")
        np.testing.assert_array_equal(scene.frame(0.0), scene.frame(1.0))


class StudioRenderTests(unittest.TestCase):
    def test_warm_sky_above_a_wave_is_not_hot_liquid(self):
        p, t, m = blank(144, 256)
        rgb = np.full((144, 256, 3), (250, 123, 30), np.uint8)
        rgb[65:] = (11, 132, 181)
        m["water"][8:] = 0.92
        m["sky"][:8] = 0.85
        e = Evidence(concepts={"waves": -3.2, "fluid": -3.5}, source="vision")
        scene = build_scene(rgb, p, m, t, evidence=e)
        self.assertEqual(scene.name, "tide")
        self.assertGreater(float(scene.extra["water"][90:].mean()), 0.56)

    def test_printed_accent_inside_a_logo_is_not_lost_on_a_coarse_type_map(self):
        from inference.cover_motion.studio.hair import overlay_letters

        rgb = np.full((200, 248, 3), (14, 39, 101), np.uint8)
        types = np.zeros((200, 248), np.float32)
        color = (239, 12, 218)
        for x, y in ((39, 66), (187, 67), (119, 135)):
            rgb[y : y + 24, x : x + 16] = color
            types[y : y + 24, x : x + 16] = 0.85
        rgb[91:102, 123:134] = color
        rgb[14:25, 119:130] = color
        guard = overlay_letters(rgb, types, (types > 0.5).astype(np.float32))
        self.assertEqual(guard[95, 129], 1)
        self.assertEqual(guard[17, 122], 0)

    def test_handwriting_can_change_with_no_motion_on_a_grid(self):
        rgb = np.full((160, 224, 3), 248, np.uint8)
        rgb[::12, :] = 180
        rgb[:, ::15] = 180
        p, t, m = blank(160, 224)
        t[38:121, 50:174] = 1
        m["type"][:] = 0.76
        for x in range(58, 169, 19):
            cv2.line(rgb, (x, 45), (x - 7, 110), (205, 30, 40), 4)
        e = Evidence(concepts={"type": -4.0})
        sc = build_scene(rgb, p, m, t, evidence=e)
        self.assertEqual(sc.info.get("ink"), "color")
        a, b = sc.frame(0.16), sc.frame(0.64)
        gray = np.ptp(rgb, axis=2) == 0
        np.testing.assert_array_equal(a[gray], b[gray])
        self.assertGreater(float(cv2.absdiff(a, b)[~gray].mean()), 15)

    def test_rigid_rider_on_a_moving_surface(self):
        h, w = 190, 270
        rgb = np.full((h, w, 3), (130, 194, 230), np.uint8)
        rgb[103:] = (35, 56, 97)
        rgb[76:119, 118:150] = (115, 37, 22)
        p, t, m = blank(h, w)
        m["figure"][7:12, 10:14] = 0.8
        m["water"][10:] = 0.97
        m["sky"][:10] = 0.9
        d = np.zeros((h, w), np.float32)
        d[76:119, 118:150] = 0.78
        e = Evidence(concepts={"water": -3.0}, source="vision", depth=d)
        sc = build_scene(rgb, p, m, t, evidence=e)
        self.assertEqual(sc.name, "afloat")
        xy = []
        for v in (0, 0.17, 0.43, 0.79):
            result = sc.frame(v)
            ys, xs = np.nonzero(result[..., 0] > result[..., 1])
            xy.append([xs.mean(), ys.mean(), np.ptp(xs)])
        self.assertGreater(float(np.ptp(xy, axis=0)[:2].max()), 1.0)
        self.assertLessEqual(float(np.ptp(xy, axis=0)[2]), 3)
        np.testing.assert_array_equal(sc.frame(1.0), sc.frame(0.0))

    def test_text_box_protects_the_stroke_but_not_its_negative_space(self):
        rgb = np.full((120, 210, 3), (127, 36, 42), np.uint8)
        p, t, m = blank(120, 210)
        t[22:37, 41:143] = 1
        rgb[23:36, 48:50] = 251
        e = Evidence(concepts={"light": -3.0}, source="vision")
        scene = build_scene(rgb, p, m, t, evidence=e)
        self.assertEqual(scene.name, "light-sweep")
        a, b = scene.frame(0.17), scene.frame(0.78)
        np.testing.assert_array_equal(a[24:35, 48:50], rgb[24:35, 48:50])
        self.assertGreater(float(cv2.absdiff(a, b)[24:35, 80:131].mean()), 0.25)

    def test_falling_snow_cannot_drag_the_ground(self):
        rgb = np.full((160, 224, 3), 211, np.uint8)
        rgb[132:] = 36
        p, t, m = blank(*rgb.shape[:2])
        m["sky"][:12, :] = 0.8
        m["foliage"][:10, :12] = 0.6
        depth = np.zeros((160, 224), np.float32)
        depth[111:, :] = 1.0
        e = Evidence(concepts={"snow": -5.1}, depth=depth, source="vision")
        scene = build_scene(rgb, p, m, t, evidence=e)
        self.assertEqual(scene.name, "snowfall")
        self.assertFalse(scene.extra["branches"][135:].any())
        np.testing.assert_array_equal(scene.frame(0.125), scene.frame(1.125))
        frames = np.stack([scene.frame(q / 5) for q in range(5)])
        self.assertGreater(float(np.ptp(frames[:, :90], axis=0).max()), 5)
        self.assertLess(int(frames[:, 138:].max()), 93)

    def test_depth_separates_a_floating_shape_and_a_smooth_floor(self):
        rgb = np.full((192, 224, 3), (147, 207, 228), np.uint8)
        cv2.circle(rgb, (114, 92), 34, (138, 43, 25), -1)
        p, t, m = blank(192, 224)
        m["sky"][:] = 0.81
        depth = (rgb[:, :, 2] < 120).astype(np.float32)
        e = Evidence(concepts={"sky": -4.0}, depth=depth, source="vision")
        scene = build_scene(rgb, p, m, t, evidence=e)
        self.assertEqual(scene.name, "suspended")
        self.assertGreater(float(np.ptp(np.stack([scene.frame(v) for v in (0, 0.5)]), axis=0).max()), 80)
        m["sky"][:] = 0
        self.assertEqual(build_scene(rgb, p, m, t, evidence=e).name, "pulse")
        m["sky"][:] = 0.81
        e.depth = np.broadcast_to(np.linspace(0, 1, 192, dtype=np.float32)[:, None], depth.shape)
        self.assertNotEqual(build_scene(rgb, p, m, t, evidence=e).name, "suspended")

    def test_foreground_ink_and_waveform_remain_attached(self):
        h, w = 160, 300
        rgb = np.full((h, w, 3), 12, np.uint8)
        x = np.arange(w)
        path = np.column_stack((x, 80 + 24 * np.sin(x * 0.25))).astype(np.int32)
        cv2.polylines(rgb, [path], False, (251, 252, 252), 2, cv2.LINE_AA)
        p, t, m = blank(h, w)
        t[49:111, :] = 1
        e = Evidence(concepts={"music": -4.0}, source="vision")
        s = build_scene(rgb, p, m, t, evidence=e)
        self.assertEqual(s.name, "signal-line")
        a, b = s.frame(0.12), s.frame(0.73)
        self.assertGreater(float(cv2.absdiff(a, b).mean()), 2)
        self.assertGreater(float((a.max((0, 2)) > 135).mean()), 0.98)

    def test_ink_pulse_keeps_a_blank_page_and_colored_margin_still(self):
        rgb = np.full((180, 200, 3), 246, np.uint8)
        rgb[:, 12:16] = (41, 92, 175)
        for y in range(20, 162, 12):
            rgb[y : y + 3, 38:175] = 52
        p, t, m = blank(180, 200)
        t[11:169, 26:181] = 1
        scene = build_scene(rgb, p, m, t, evidence=Evidence(concepts={"type": -4.0}))
        self.assertEqual(scene.name, "ink-sweep")
        a = scene.frame(0.14)
        b = scene.frame(0.76)
        np.testing.assert_array_equal(a[:, :34], rgb[:, :34])
        np.testing.assert_array_equal(b[:, :34], rgb[:, :34])
        self.assertGreater(cv2.absdiff(a, b).max(), 20)

    def test_flag_without_drips_moves_away_from_either_pole(self):
        for side in ["left", "right"]:
            rgb = np.full((252, 336, 3), [103, 167, 222], np.uint8)
            m = np.zeros(rgb.shape[:2], np.uint8)
            cv2.rectangle(m, (66, 37), (256, 136), 1, -1)
            rgb[m > 0] = (194, 54, 61)
            rgb[78:92, 66:257] = [219, 215, 128]
            pole = 62 if side == "left" else 260
            cv2.line(rgb, (pole, 20), (pole, 242), (22, 24, 30), 4)
            pred, text, maps = blank(*m.shape)
            maps["sky"][:] = 0.86
            maps["fabric"] = maps["flag"] = cv2.resize(
                m.astype(np.float32), (24, 18), interpolation=cv2.INTER_AREA
            )
            evidence = Evidence(concepts={"flag": -2.0, "sky": -6.0}, source="vision")
            scene = build_scene(rgb, pred, maps, text, 1.0, evidence)
            self.assertEqual(scene.name, "wind-fabric")
            self.assertEqual(scene.info["anchor"], side)
            self.assertIsNotNone(scene.cutout)
            frames = np.stack([scene.frame(i / 8) for i in range(8)])
            self.assertEqual(np.ptp(frames[:, 175:, pole], 0).max(), 0)
            mid = np.ptp(frames[:, 30:150, 80:235], 0)
            self.assertGreater(mid.mean(), 6.0)
            if side == "right":
                mid = mid[:, ::-1]
            self.assertGreater(mid[:, -45:].mean(), mid[:, :45].mean())

    def test_smoke_does_not_push_a_tower(self):
        y, x = np.indices((180, 240), dtype=np.float32)
        gray = (82 + 61 * np.sin(x * 0.04 + y * 0.27)).astype(np.uint8)
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        rgb[72:, 88:148] = [85, 48, 24]
        p, t, m = blank(180, 240)
        m["sky"][:] = 0.7
        extra = {"building": np.zeros((18, 24), np.float32), "smoke": np.full((18, 24), 0.56, np.float32)}
        extra["building"][6:, 8:16] = 1.0
        sc = build_scene(
            rgb, p, m, t, evidence=Evidence(surfaces=extra, concepts={"smoke": -4.0}, source="vision")
        )
        self.assertEqual(sc.name, "rising-smoke")
        a, b = sc.frame(0), sc.frame(0.23)
        np.testing.assert_array_equal(a[93:, 112:121], b[93:, 112:121])
        self.assertGreater(cv2.absdiff(a[:42], b[:42]).mean(), 5)
        np.testing.assert_array_equal(sc.frame(0), sc.frame(1))

    def test_premultiplied_edges_reconstruct_the_source(self):
        rgb = np.random.default_rng(712).integers(0, 256, (71, 121, 3), np.uint8)
        mask = np.zeros(rgb.shape[:2], np.uint8)
        cv2.ellipse(mask, (76, 40), (18, 24), -32, 0, 360, 1, -1)
        for fringe in (False, True):
            plate, fg = split_layer(rgb, mask, 0.17, fringe=fringe)
            restored = plate * (1 - fg[:, :, 3:]) + fg[:, :, :3]
            np.testing.assert_allclose(restored, rgb, atol=1e-4)

    def test_ink_neck_releases_a_real_component_and_restores_background(self):
        rgb = np.full((320, 320, 3), 14, np.uint8)
        mask = np.zeros(rgb.shape[:2], np.uint8)
        mask[35:106, 52:261] = 1
        for x, h in [(69, 222), (111, 242), (170, 202), (216, 212)]:
            mask[102:h, x - 3 : x + 3] = 1
        rgb[mask > 0] = (56, 98, 182)
        shape = prepare_ink(rgb, mask)
        self.assertIsNotNone(shape)
        scene = InkScene(rgb, 1, np.zeros_like(mask), shape)
        self.assertEqual(len(scene.info["release"]), 4)
        x, t = scene.info["release"][0]
        centers = []
        for dt in (0.034, 0.046):
            f = scene.frame(t + dt)
            _n, _, stats, c = cv2.connectedComponentsWithStats((f[:, :, 2] > 84).astype(np.uint8))
            found = [
                y for i, (cx, y) in enumerate(c) if i and abs(cx - x) < 12 and stats[i, 1] > scene.root + 10
            ]
            self.assertTrue(found)
            centers.append(max(found))
        self.assertGreater(centers[1], centers[0])
        np.testing.assert_array_equal(scene.frame(0.0), scene.frame(1.0))

    def test_ink_requires_multiple_strands(self):
        rgb = np.full((120, 150, 3), 30, np.uint8)
        mask = np.zeros(rgb.shape[:2], np.uint8)
        mask[12:74, 41:119] = 1
        rgb[mask > 0] = (41, 94, 180)
        self.assertIsNone(prepare_ink(rgb, mask))

    def test_low_absolute_fabric_score_keeps_a_well_supported_drip_edge(self):
        canvas = np.full((320, 320, 3), 16, np.uint8)
        mask = np.zeros(canvas.shape[:2], np.uint8)
        mask[41:139, 74:232] = 1
        for x, y in [(90, 240), (128, 275), (169, 211), (208, 242)]:
            mask[127:y, x - 3 : x + 3] = 1
        canvas[mask > 0] = (43, 77, 161)
        pred, t, fields = blank(320, 320)
        fields["fabric"] = 0.135 * cv2.resize(mask.astype(np.float32), (24, 18), interpolation=cv2.INTER_AREA)
        signals = Evidence(concepts={"flag": -5.0, "drop": -5.1}, source="vision")
        sc = build_scene(canvas, pred, fields, t, 1.0, signals)
        self.assertEqual(sc.name, "viscous-fabric")
        self.assertEqual(len(sc.info["release"]), 4)

    def test_letters_follow_their_band_but_do_not_move_the_wall(self):
        rgb = np.full((300, 300, 3), (53, 83, 38), np.uint8)
        rgb[18:275, 112:188] = (164, 72, 34)
        text = np.zeros((300, 300), np.float32)
        for y in (69, 189):
            rgb[y - 8 : y + 42, 25:270] = (240, 233, 214)
            text[y : y + 32, 41:254] = 1
            for x in range(54, 250, 21):
                rgb[y + 3 : y + 30, x : x + 8] = (185, 33, 18)
        shape = ribbon_mask(rgb, text, np.full((18, 18), 0.55, np.float32))
        self.assertIsNotNone(shape)
        scene = RibbonScene(rgb, 1.0, text, shape)
        frames = np.stack([scene.frame(t / 9) for t in range(9)])
        self.assertTrue(
            np.array_equal(frames[:, 143:164, 121:166].max(0), frames[:, 143:164, 121:166].min(0))
        )
        self.assertGreater(float(np.ptp(frames, 0)[text > 0].mean()), 10)

    def test_meteor_passes_a_cloud_gap_in_the_source_direction(self):
        rgb = np.full((240, 320, 3), (25, 45, 78), np.uint8)
        cv2.line(rgb, (242, -3), (74, 232), (85, 207, 251), 7)
        rgb[93:112] = (53, 80, 98)
        trace = find_meteor(rgb)
        self.assertIsNotNone(trace)
        scene = MeteorScene(rgb, 1, np.zeros(rgb.shape[:2], np.float32), trace)
        peaks = []
        for t in (0.27, 0.61):
            f = scene.frame(t).mean(2, dtype=np.float32)
            _, _, _, point = cv2.minMaxLoc(cv2.GaussianBlur(f, (0, 0), 1.7))
            peaks.append(point)
        self.assertLess(peaks[1][0], peaks[0][0] - 40)
        self.assertGreater(peaks[1][1], peaks[0][1] + 70)
        self.assertLess(float(scene.occlusion[99:105].max()), 0.03)
        np.testing.assert_array_equal(scene.frame(0.0), scene.frame(1.0))

    def test_submerged_subject_moves_and_protected_pixels_do_not(self):
        rgb = np.full((160, 210, 3), (33, 95, 163), np.uint8)
        cv2.ellipse(rgb, (112, 105), (28, 17), 20, 0, 360, (6, 22, 36), -1)
        prior, guard, m = blank(160, 210)
        guard[:8] = 1
        m["water"][:] = 0.71
        m["figure"][9:15, 9:16] = 0.91
        e = Evidence(concepts={"submerged": -1.0, "sky": -8.0})
        scene = build_scene(rgb, prior, m, guard, evidence=e)
        self.assertEqual(scene.name, "buoyancy")
        a, b = scene.frame(0.20), scene.frame(0.71)
        np.testing.assert_array_equal(a[:8], rgb[:8])
        self.assertGreater(float(cv2.absdiff(a, b)[77:136, 69:148].mean()), 4.0)

    def test_zeros_and_parallel_export_are_deterministic(self):
        rgb = np.random.default_rng(712).integers(0, 255, (122, 194, 3), dtype=np.uint8)
        p, t, m = blank(122, 194)
        m["water"][7:] = 0.94
        m["sky"][:7] = 0.84
        e = Evidence(activity=np.random.default_rng(7).normal(size=(4, 12, 16)).astype(np.float32))
        scene = build_scene(rgb, p, m, t, strength=0, evidence=e)
        np.testing.assert_array_equal(rgb, scene.frame(0.31))
        scene = build_scene(rgb, p, m, t, evidence=e)
        self.assertEqual(scene.name, "tide")
        a = list(scene.frames(7, workers=1))
        b = list(scene.frames(7, workers=3))
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(scene.frame(-0.5), scene.frame(0.5))
        self.assertGreater(cv2.absdiff(a[0], a[3]).mean(), 0.25)
        with self.assertRaises(ValueError):
            scene.frame(float("inf"))
        with self.assertRaises(ValueError):
            build_scene(rgb, p, m, t, strength=2.1)

"""Regional motion and layer regression tests on synthetic artwork, without model downloads."""

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from inference.cover_motion.activity import DynamicsHead, load_activity, save_activity
from inference.cover_motion.animate import CoverAnimator
from inference.cover_motion.cinema.actor import (
    ActorHead,
    load_actors,
    load_details,
    save_actors,
    save_details,
)
from inference.cover_motion.cinema.choice import ChoiceHead, load_choice, save_choice
from inference.cover_motion.cinema.director import (
    Direction,
    artwork,
    compose,
    direct,
    framed_fabric,
    prefer_supported,
)
from inference.cover_motion.cinema.featured import dripping_paint, enrich
from inference.cover_motion.cinema.garment import garment
from inference.cover_motion.cinema.graphics import (
    RadianceScene,
    WheelScene,
    light_source,
    moonlight,
    starlight,
)
from inference.cover_motion.cinema.grounding import (
    Region,
    Suggestion,
    select_mask,
    suggestions,
)
from inference.cover_motion.cinema.intent import (
    OUTPUTS,
    SIZE,
    IntentHead,
    preferred_family,
)
from inference.cover_motion.cinema.matting import Inpaint, matte, narrow_part
from inference.cover_motion.cinema.objects import folded_span, over
from inference.cover_motion.cinema.pigment import striped
from inference.cover_motion.cinema.print_light import (
    ReliefLight,
    border,
    caption_margin,
    hard_surface,
    inset_window,
    regular_dots,
)
from inference.cover_motion.cinema.roles import DETAILS, ROLES
from inference.cover_motion.cinema.select import animal_scene, object_scene
from inference.cover_motion.cinema.shore import ShoreScene, crest_angle, painted_tide
from inference.cover_motion.cinema.silhouette import (
    SilhouetteScene,
    StreamerScene,
    silhouettes,
)
from inference.cover_motion.cinema.student import (
    appendage_parts,
    component_at,
    covered_disc,
    motion_hint,
    paint_parts,
    portrait_parts,
    proposal,
    proposal_regions,
    wing_surface,
)
from inference.cover_motion.cinema.vision import CHOICES, agreement
from inference.cover_motion.cinema.weather import WeatherScene, envelopes, sky_glow
from inference.cover_motion.evidence import Evidence
from inference.cover_motion.inputs import CONCEPTS, SURFACES
from inference.cover_motion.studio.buoyancy import BuoyancyScene
from inference.cover_motion.studio.painting import QuillScene, speckle_mask
from inference.cover_motion.studio.shapes import OrbitScene
from inference.cover_motion.studio.water import TideScene
from inference.tests.test_studio import blank


class RegionTests(unittest.TestCase):
    def test_mask_can_contain_a_second_object_that_must_not_move(self):
        mask = np.zeros((96, 192), np.uint8)
        cv2.circle(mask, (48, 40), 36, 1, -1)
        cv2.ellipse(mask, (136, 66), (28, 12), 0, 0, 360, 1, -1)
        support = np.zeros_like(mask, dtype=np.float32)
        support[52:82, 95:178] = 9
        region = component_at(mask, support)
        self.assertFalse(region[:, :90].any())
        self.assertEqual(region.sum(), mask[:, 90:].sum())

    def test_tip_can_extend_beyond_a_high_response_without_eroding_the_body(self):
        mask = np.zeros((112, 134), np.uint8)
        mask[52:94, 16:78] = 1
        mask[33:58, 63:130] = 1
        score = np.zeros_like(mask, np.float32)
        score[34:58, 72:118] = 9.5
        score[33:58, 118:130] = 5
        result = wing_surface(mask, score, 9.5)
        self.assertTrue(result[47, 127])
        self.assertFalse(result[62, 67])
        self.assertFalse(np.any(result & (1 - mask)))

    def test_detail_head_has_signed_scores_and_its_own_format(self):
        import torch

        with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
            p = Path(tmp) / "details.safetensors"
            bias = torch.linspace(-2, 4, len(DETAILS))
            save_details(torch.zeros(len(DETAILS), 768), bias, p)
            model = load_details(p, "cpu")
            torch.testing.assert_close(model(torch.zeros(3, 768))[0], bias)
            with self.assertRaisesRegex(ValueError, "motion choice"):
                load_choice(p, "cpu")

    def test_student_abstains_on_ambiguous_or_malformed_choice_scores(self):
        scores = np.zeros(len(CHOICES), np.float32)
        scores[:2] = 0.51, 0.49
        self.assertEqual(motion_hint(scores)["motion"], "")
        scores[:2] = 0.19, 0.81
        self.assertEqual(motion_hint(scores)["motion"], CHOICES[1])
        for bad in (None, scores[:-1], scores * 2, scores - 1, scores * np.nan):
            with self.assertRaisesRegex(ValueError, "choice scores"):
                motion_hint(bad)

    def test_student_motion_and_region_checkpoints_cannot_be_interchanged(self):
        import torch

        with tempfile.TemporaryDirectory() as root, torch.inference_mode():
            path = Path(root) / "tiny.safetensors"
            save_choice([ChoiceHead(), ChoiceHead()], path)
            choice = load_choice(path, "cpu")
            out = choice(torch.zeros(1, 768, 7, 8))
            self.assertEqual(tuple(out.shape), (1, len(CHOICES)))
            self.assertAlmostEqual(out.sum().item(), 1.0, places=5)
            with self.assertRaisesRegex(ValueError, "object mask"):
                load_actors(path, "cpu")
            save_actors([ActorHead(context=True)], path)
            areas = load_actors(path, "cpu")(torch.zeros(1, 56, 768))
            self.assertEqual(tuple(areas.shape), (1, 56, len(ROLES)))
            with self.assertRaisesRegex(ValueError, "motion choice"):
                load_choice(path, "cpu")

    def test_student_region_scaling_and_rejects_corrupt_maps(self):
        image = np.zeros((168, 280, 3), np.uint8)
        text = np.zeros(image.shape[:2], np.float32)
        signals = Evidence(actors={k: np.zeros((12, 20), np.float32) for k in ROLES})
        signals.actors["water"][7:, 4:15] = 0.72
        self.assertEqual(proposal_regions(image, signals, "", text), [])
        selected = proposal_regions(image, signals, "water", text)
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0].mask.shape, text.shape)
        self.assertEqual(selected[0].label, "water")
        self.assertLess(selected[0].mask[:80].sum(), 1)
        self.assertTrue(selected[0].mask[125, 110])
        signals.actors["leaf"][3, 3] = np.nan
        with self.assertRaisesRegex(ValueError, "finite actor"):
            proposal_regions(image, signals, "", text)

    def test_both_prompt_orders_must_agree_above_the_threshold(self):
        first = {"flow": 0.84, "spin": 0.16}
        second = {"spin": 0.26, "flow": 0.74}
        self.assertEqual(agreement([first, second])["motion"], "flow")
        for uncertain in ({"spin": 0.9, "flow": 0.1}, {"spin": 0.46, "flow": 0.54}):
            self.assertEqual(agreement([first, uncertain])["motion"], "")

    def test_cinema_configuration_errors_do_not_load_heavy_models(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(ValueError):
                CoverAnimator(Path(root), low_memory=True)
            with self.assertRaises(ValueError):
                CoverAnimator(Path(root), cinema=Path(root), motion_only=True)
            with self.assertRaisesRegex(FileNotFoundError, "motion.onnx"):
                CoverAnimator(Path(root), cinema=Path(root))

    def test_reject_bad_response_geometry(self):
        pred, text, fields = blank(74, 102)
        for bad in (
            np.zeros((4, 1)),
            np.zeros((4, 0, 0)),
            np.zeros((3, 12, 16)),
            np.zeros((4, 1, 2)),
            np.full((4, 12, 16), np.inf),
        ):
            ev = Evidence(response=bad, activity=np.zeros((4, 12, 16), np.float32))
            with self.assertRaisesRegex(ValueError, "response maps"):
                Direction(np.zeros((74, 102, 3), np.uint8), pred, fields, text, ev)

    def test_only_bounded_recognized_proposals_are_parsed(self):
        good = {
            "label": "  Paper  Kite ",
            "bbox_2d": [100, 200, 900, 800],
            "action": "float",
        }
        bad = [
            {"bbox_2d": b}
            for b in (
                [0, 0, 10],
                [0, 0, False, 1000],
                [9, 0, 2, 10],
                [5, 8, 1001, 90],
                [1, 1, 90, float("nan")],
                ["5", 0, 20, 80],
            )
        ] + [{"action": "open"}, {"action": []}, {"label": "a\nb"}, {"label": " "}]
        for change in bad:
            self.assertEqual(suggestions(json.dumps([good | change])), [])
        for partial in ("", "[{", "[]", "[" * 2000, " " * 8193, None):
            self.assertEqual(suggestions(partial), [])
        picks = suggestions("```json\n" + json.dumps([good] * 9) + "\n```")
        self.assertLessEqual(len(picks), 6)
        self.assertEqual(picks[0].label, "paper kite")
        np.testing.assert_allclose(picks[0].pixels(320, 180), [32, 36, 288, 144])

    def test_contained_stable_shape_beats_a_stray_high_confidence_sliver(self):
        box = Suggestion("kite", (0.25, 0.2, 0.75, 0.8), "float")
        masks = np.full((3, 60, 100), -4, np.float32)
        masks[0, 4:10, 2:20] = 4
        masks[1, 17:43, 31:69] = 4
        masks[2, :, :] = 4
        region = select_mask(masks, [0.99, 0.75, 0.96], box)
        np.testing.assert_array_equal(region.mask, masks[1] > 0)
        self.assertIsNone(select_mask(masks, [0.99, np.nan, 0.96], box))

    def test_matching_output_width_does_not_allow_a_swapped_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "response.safetensors"
            save_activity([DynamicsHead(width=48)], path, response=True)
            with self.assertRaises(ValueError):
                load_activity(path, "cpu")
            self.assertEqual(load_activity(path, "cpu", response=True).heads[0].width, 48)


class LayerTests(unittest.TestCase):
    def test_intent_head_scores_are_independent_and_abstain_when_uncertain(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "intent-v1.npy"
            weights = np.zeros((SIZE + 1, len(OUTPUTS)), np.float32)
            weights[-1] = -2
            # Only a strong leaf peak can activate the foliage output.
            weights[len(CHOICES) + ROLES.index("leaf"), OUTPUTS.index("foliage")] = 4
            np.save(path, weights)
            head = IntentHead(path)
            blank_field = np.zeros((3, 4), np.float32)
            e = Evidence(
                actors={k: blank_field.copy() for k in ROLES},
                details={k: blank_field for k in DETAILS},
                surfaces={k: blank_field for k in SURFACES},
                concepts={k: -8.0 for k in CONCEPTS},
                choices=np.full(len(CHOICES), 1 / len(CHOICES), np.float32),
            )
            self.assertEqual(preferred_family(e, "air"), "air")
            e.intent = head(e)
            before = e.intent.copy()
            self.assertEqual(preferred_family(e, "air"), "")
            e.actors["leaf"][0:2] = 1
            e.intent = head(e)
            self.assertEqual(preferred_family(e, "air"), "foliage")
            self.assertEqual(e.intent["air"], before["air"])
            self.assertGreater(e.intent["foliage"], 0.8)
            weights[-1, 0] = np.nan
            np.save(path, weights)
            with self.assertRaisesRegex(ValueError, "finite"):
                IntentHead(path)
            np.save(path, weights[:-1])
            with self.assertRaisesRegex(ValueError, "Student intent"):
                IntentHead(path)

    def test_almost_uniform_pigment_can_catch_light_without_a_printed_rectangle(self):
        rgb = np.full((226, 226, 3), 57, np.uint8)
        cv2.circle(rgb, (113, 113), 75, (82, 82, 82), -1)
        pred, text, fields = blank(*rgb.shape[:2])
        text[102:121, 109:116] = 1
        scene = RadianceScene(Direction(rgb, pred, fields, text, Evidence()), 1, "ink-light", [])
        self.assertTrue(scene.info["relative_ink"])
        span = np.ptp([scene.frame(i / 6) for i in range(6)], axis=0)
        self.assertGreater(span[55:84, 81:151].mean(), 8)
        self.assertEqual(span[105:116, 110:114].max(), 0)
        self.assertEqual(span[:8].max(), 0)
        np.testing.assert_array_equal(scene.frame(0), scene.frame(1))

    def test_intent_must_have_local_support_to_replace_a_generic_effect(self):
        rgb = np.full((120, 185, 3), 110, np.uint8)
        pred, text, fields = blank(*rgb.shape[:2])
        e = Evidence(
            actors={name: np.zeros((16, 24), np.float32) for name in ROLES},
            intent={name: float(name == "foliage") for name in OUTPUTS},
        )
        s = Direction(rgb, pred, fields, text, e)
        scene = RadianceScene(s, 1, "street-lights", [])
        self.assertIs(prefer_supported(scene, s, [], 1, e), scene)
        e.actors["leaf"][:10] = 0.88
        part = proposal("leaf", "sway", np.uint8(np.indices(text.shape)[0] < 65), 0.89)
        new = prefer_supported(scene, s, [part], 1, e)
        self.assertEqual(new.name, "canopy")
        self.assertGreater(new.canopy[:50].mean(), new.canopy[-20:].mean())
        np.testing.assert_array_equal(new.frame(0), new.frame(1))

    def test_snow_hypothesis_yields_to_a_lake_only_with_material_support(self):
        rgb = np.full((156, 225, 3), (95, 112, 140), np.uint8)
        rgb[106:136:4] = (151, 170, 185)
        pred, text, fields = blank(*rgb.shape[:2])
        fields["sky"][:10] = 1
        fields["cloud"] = fields["sky"].copy()
        water = np.zeros_like(text, np.uint8)
        water[104:138] = 1
        parts = [proposal("water", "ripple", water, 0.94)]
        for aligned in (False, True):
            fields["water"][:] = 0
            if aligned:
                fields["water"][12:16] = 1
            else:
                fields["water"][:3] = 1
            s = Direction(rgb, pred, fields, text, Evidence(concepts={"snow": -2.0, "lake": -2.4}))
            s.student = True
            result = direct(s, parts, 1, Inpaint(None))
            self.assertEqual(result.name, "shore" if aligned else "moving-mist")

    def test_plain_cloud_path_keeps_the_inset_rules_even_in_high_wind(self):
        rgb = np.full((240, 320, 3), 148, np.uint8)
        cv2.rectangle(rgb, (31, 40), (284, 190), (249, 249, 249), 1)
        pred, guard, fields = blank(*rgb.shape[:2])
        fields["sky"][:] = 1
        fields["cloud"] = np.ones_like(fields["sky"])
        layer = WeatherScene(Direction(rgb, pred, fields, guard, Evidence()), 2, [], "canopy")
        self.assertTrue(layer.fixed[75:149, 284].all())
        self.assertTrue(layer.fixed[40, 50:234].all())
        self.assertLess(layer.fixed.mean(), 0.10)
        for t in (0.05, 0.44, 0.81):
            frame = layer.frame(t)
            np.testing.assert_array_equal(frame[60:170, 284], rgb[60:170, 284])
            self.assertLess(frame[67:165, 274:281].max(), 215)

    def test_identical_margin_marks_are_not_free_floating_lights(self):
        rgb = np.zeros((320, 320, 3), np.uint8)
        for x, y in [(264, 286), (276, 286), (288, 286), (264, 230), (30, 31)]:
            cv2.circle(rgb, (x, y), 4, (225, 225, 225), -1)
        pred, text, fields = blank(320, 320)
        dots = speckle_mask(Direction(rgb, pred, fields, text, Evidence()))
        self.assertFalse(dots[277:295, 256:298].any())
        self.assertTrue(dots[230, 264])
        self.assertTrue(dots[31, 30])

    def test_a_night_field_uses_existing_emission_and_keeps_text_fixed(self):
        rgb = np.full((180, 260, 3), 18, np.uint8)
        cv2.circle(rgb, (140, 77), 38, (84, 96, 140), -1)
        for x, y in [(36, 39), (164, 85), (91, 122)]:
            cv2.circle(rgb, (x, y), 2, (225, 225, 233), -1)
        pred, text, fields = blank(*rgb.shape[:2])
        text[:58] = 1
        s = Direction(rgb, pred, fields, text, Evidence(concepts={"stars": -2.0}))
        light = starlight(s, 1, [])
        self.assertIsNotNone(light)
        frames = np.array([light.frame(i / 8) for i in range(8)])
        changes = np.ptp(frames, axis=0)
        self.assertGreater(changes[67:100, 109:172].mean(), 10)
        self.assertFalse(changes[:50].any())
        np.testing.assert_array_equal(light.frame(0), light.frame(1))
        s.context["lake"] = -2.0
        self.assertIsNone(starlight(s, 1, []))

    def test_paint_on_a_wall_must_reach_the_filament_detector(self):
        rgb = np.full((161, 236, 3), 170, np.uint8)
        pred, text, fields = blank(*rgb.shape[:2])
        fields["water"][:] = 0.85
        s = Direction(rgb, pred, fields, text, Evidence())
        mask = np.ones_like(text, np.uint8)
        wall, floor, drip = [
            Region(Suggestion(word, (0, 0, 1, 1), "protect"), mask, 0.81)
            for word in ("wall", "floor", "ink drips")
        ]
        source = TideScene(s, 1)
        source.name = "paper-motion"
        s.intent = "drip"
        self.assertIsNone(hard_surface(s, [wall, floor, drip], 1, source))
        self.assertIsNotNone(hard_surface(s, [wall, floor], 1, source))

    def test_crest_orientation_uses_only_repeating_patterns_on_the_water(self):
        y, x = np.indices((162, 211))
        gray = np.uint8(122 + 94 * np.cos((x + y) * 0.61))
        water = np.zeros_like(gray, np.float32)
        water[48:103, 30:190] = 1
        gray[water == 0] = np.uint8(122 + 94 * np.sin(x[water == 0] * 0.52))
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        self.assertAlmostEqual(crest_angle(rgb, water), -np.pi / 4, delta=0.06)
        self.assertEqual(crest_angle(rgb, 0 * water), 0)
        self.assertEqual(crest_angle(rgb * 0 + 127, water), 0)

    def test_connected_silhouettes_keep_the_background_text_and_close_the_loop(self):
        rgb = np.full((161, 236, 3), 44, np.uint8)
        pred, text, fields = blank(*rgb.shape[:2])
        text[126:150, 98:152] = 1
        rgb[132:144, 104:145:4] = 242
        figures = []
        for x in (40, 112):
            mask = np.zeros_like(text, np.uint8)
            mask[46:100, x + 20 : x + 51] = 1
            mask[63:80, x : x + 74] = 1
            rgb[mask > 0] = (212, 130, 81)
            figures.append(
                Region(Suggestion("figure", (x / 236, 0.26, (x + 74) / 236, 0.64), "float"), mask, 0.89)
            )
        s = Direction(rgb, pred, fields, text, Evidence())
        scene = SilhouetteScene(s, 1, figures, True)
        for t in (0, 0.13, 0.42, 0.78):
            image = scene.frame(t)
            self.assertEqual(cv2.connectedComponents(np.uint8(image[:118, :, 0] > 155))[0], 2)
            self.assertTrue((image[132:144, 104:145:4] > 226).all())
        np.testing.assert_array_equal(scene.frame(0), scene.frame(1))

    def test_small_streamers_stay_anchored(self):
        rgb = np.full((193, 264, 3), 100, np.uint8)
        pred, text, fields = blank(*rgb.shape[:2])
        mask = np.zeros_like(text, np.uint8)
        mask[40:83, 92:109] = 1
        rgb[mask > 0] = (231, 52, 23)
        rgb[83:132, 99:101] = 180
        flag = Region(Suggestion("flag", (0.32, 0.2, 0.42, 0.45), "flutter"), mask, 0.91)
        s = Direction(rgb, pred, fields, text, Evidence())
        scene = StreamerScene(s, 1, [flag])
        self.assertTrue(np.any(scene.frame(0.2)[40:72] != scene.frame(0.75)[40:72]))
        np.testing.assert_array_equal(scene.frame(0.3)[110:], rgb[110:])
        np.testing.assert_array_equal(scene.frame(1), scene.frame(0))

    def test_a_hand_connected_to_an_arm_is_not_a_floating_prop(self):
        rgb = np.full((200, 200, 3), 80, np.uint8)
        pred, text, fields = blank(200, 200)
        palm = np.zeros_like(text, np.uint8)
        palm[50:112, 65:118] = 1
        arm = np.zeros_like(palm)
        arm[110:, 70:100] = 1
        hand = Region(Suggestion("hand", (0.3, 0.25, 0.6, 0.56), "float"), palm, 0.9)
        limb = Region(Suggestion("forearm", (0.35, 0.55, 0.5, 1), "protect"), arm, 0.92)
        s = Direction(rgb, pred, fields, text, Evidence())
        self.assertIsNone(object_scene(s, [hand, limb], 1, Inpaint()))
        self.assertEqual(object_scene(s, [hand], 1, Inpaint()).name, "suspended-object")

    def test_intersecting_foreground_keeps_its_contour_across_a_disc(self):
        rgb = np.full((190, 190, 3), 58, np.uint8)
        pred, text, fields = blank(190, 190)
        motif = np.zeros_like(text, np.uint8)
        motif[82:99, 42:134] = 1
        rgb[motif > 0] = (236, 58, 216)
        part = Region(Suggestion("animal", (0.2, 0.4, 0.7, 0.6), "breathe"), motif, 0.90)
        s = Direction(rgb, pred, fields, text, Evidence())
        circle = (1.3, 95, 95, 39, 1)
        self.assertEqual(WheelScene(s, 1, circle).name, "dial")
        scene = WheelScene(s, 1, circle, [part])
        self.assertEqual(scene.name, "radial-light")
        for phase in (0, 0.27, 0.62):
            frame = scene.frame(phase).astype(int)
            np.testing.assert_array_equal(frame[:, :, 0] - frame[:, :, 1] > 50, motif > 0)
        self.assertTrue(np.any(scene.frame(0.27) != scene.frame(0.63)))
        np.testing.assert_array_equal(scene.frame(0), scene.frame(1))

    def test_visible_flame_uses_one_burner_and_no_sparks_on_a_wick(self):
        rgb = np.full((220, 220, 3), 33, np.uint8)
        pred, text, fields = blank(220, 220)
        flame = np.zeros_like(text, np.uint8)
        cv2.ellipse(flame, (100, 88), (7, 30), 0, 0, 360, 1, -1)
        rgb[flame > 0] = (169, 140, 86)
        r = Region(Suggestion("candle flame", (0.4, 0.2, 0.53, 0.6), "flicker"), flame, 0.94)
        scene = compose(rgb, pred, fields, text, 1, Evidence(), [r, r], Inpaint(), advice={"motion": "flame"})
        self.assertEqual(scene.info["plumes"], 1)
        self.assertEqual(scene.info["embers"], 0)
        self.assertTrue(np.any(scene.frame(0.15)[57:90] != scene.frame(0.8)[57:90]))
        np.testing.assert_array_equal(scene.frame(0), scene.frame(1))

    def test_a_vessel_can_pitch_without_freezing_the_rest_of_the_water(self):
        rgb = np.full((200, 200, 3), 80, np.uint8)
        pred, text, fields = blank(200, 200)
        fields["water"][:] = 0.88
        mask = np.zeros_like(text, np.uint8)
        mask[59:103, 80:121] = 1
        rgb[mask > 0] = 222
        rgb[140::6] = 144
        scene = TideScene(Direction(rgb, pred, fields, text, Evidence()), 1)
        scene.carry(mask)
        a, b = scene.frame(0.10), scene.frame(0.45)
        self.assertTrue(np.any(a[50:118] != b[50:118]))
        self.assertTrue(np.any(a[150:] != b[150:]))
        np.testing.assert_array_equal(scene.frame(0), scene.frame(1))

    def test_a_title_touching_a_photo_does_not_make_its_margins_clouds(self):
        rgb = np.full((200, 200, 3), 243, np.uint8)
        rgb[39:183, 20:180] = 121
        rgb[14:46, 79:123] = 8
        pred, text, fields = blank(200, 200)
        s = Direction(rgb, pred, fields, text, Evidence())
        fixed, free = envelopes(s, [])
        self.assertTrue(fixed[:, :19].all() and fixed[:, 181:].all())
        self.assertGreater(free[102, 102], 0.95)

    def test_moving_eye_inside_a_title_keeps_bright_letter_strokes(self):
        image = np.full((184, 208, 3), 22, np.uint8)
        area = np.zeros(image.shape[:2], np.uint8)
        cv2.circle(area, (100, 85), 17, 1, -1)
        image[area > 0] = (22, 104, 43)
        cv2.circle(image, (100, 85), 15, (244, 245, 247), 4)
        prior, guard, m = blank(*area.shape)
        guard[50:120, 70:130] = 1
        s = Direction(image, prior, m, guard, Evidence(concepts={"animal": 0.0}))
        eye = Region(Suggestion("eye", (0.38, 0.33, 0.61, 0.61), "glow"), area, 0.88)
        scene = animal_scene(s, [eye], 1)
        a, b = scene.frame(0.04), scene.frame(0.37)
        self.assertTrue(np.any(a != b))
        white = image.min(2) > 225
        np.testing.assert_array_equal(a[white], image[white])
        np.testing.assert_array_equal(b[white], image[white])

    def test_reject_unexpected_paint_checkpoint_before_loading(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "paint.pt"
            path.write_bytes(b"not a model")
            area = np.zeros((40, 40), np.uint8)
            with self.assertRaisesRegex(ValueError, "Unexpected Big-LaMa"):
                Inpaint(path)(np.dstack([area] * 3), area, 2)

    def test_printed_margin_needs_an_edge_and_type(self):
        rgb = np.full((160, 200, 3), 228, np.uint8)
        rgb[112:] = 248
        pred, text, fields = blank(*rgb.shape[:2])

        def check():
            return caption_margin(Direction(rgb, pred, fields, text, Evidence()))

        self.assertFalse(check().any())
        text[129:137, 40:120] = 1
        mask = check()
        self.assertTrue(mask[116:].all())
        self.assertFalse(mask[:100].any())
        rgb[:] = np.linspace(208, 249, len(rgb), dtype=np.uint8)[:, None, None]
        self.assertFalse(check().any())

    def test_drape_has_a_stationary_top_and_a_separate_water_layer(self):
        rgb = np.full((200, 240, 3), 208, np.uint8)
        rgb[132:] = (46, 105, 155)
        rgb[138::8] = (116, 165, 211)
        pred, text, fields = blank(*rgb.shape[:2])
        fields["apparel"][:] = 0.81
        fields["water"][12:] = 0.92
        cloth = np.zeros_like(text, np.uint8)
        cv2.fillConvexPoly(cloth, np.array([[90, 39], [130, 39], [166, 181], [61, 181]]), 1)
        rgb[cloth > 0] = (193, 50, 31)
        water = np.uint8((cloth == 0) & (np.arange(200)[:, None] >= 132))
        parts = [
            Region(Suggestion("dress", (0.25, 0.2, 0.7, 0.9), "flutter"), cloth, 0.92),
            Region(Suggestion("ocean", (0, 0.65, 1, 1), "ripple"), water, 0.94),
        ]
        scene = garment(Direction(rgb, pred, fields, text, Evidence()), parts, 1, Inpaint())
        self.assertEqual(scene.info["backdrop"], "shore")
        a, b = scene.frame(0.1), scene.frame(0.68)
        np.testing.assert_array_equal(a[38:58, 76:143], b[38:58, 76:143])
        self.assertTrue(np.any(a[143:, 55:176] != b[143:, 55:176]))
        self.assertTrue(np.any(a[143:, :46] != b[143:, :46]))
        np.testing.assert_array_equal(scene.frame(0), scene.frame(1))

    def test_lit_sign_changes_brightness_without_moving_print(self):
        rgb = np.full((142, 220, 3), 64, np.uint8)
        mask = np.zeros_like(rgb[..., 0])
        cv2.line(mask, (17, 61), (191, 61), 1, 5)
        rgb[mask > 0] = (255, 166, 135)
        pred, text, fields = blank(*mask.shape)
        sign = Region(Suggestion("neon sign", (0.08, 0.38, 0.9, 0.46), "glow"), mask, 0.9)
        scene = light_source(Direction(rgb, pred, fields, text, Evidence()), [sign], 1)
        a, b = scene.frame(0.15), scene.frame(0.43)
        for frame in (a, b):
            self.assertTrue(np.all(frame[mask > 0, 0] > 180))
            self.assertTrue(np.all(frame[:5, :, 0] < 120))
        self.assertTrue(np.any(a[mask > 0] != b[mask > 0]))
        np.testing.assert_array_equal(scene.frame(0), scene.frame(1))

    def test_premultiplied_color_reconstructs_antialiased_edges(self):
        rgb = np.full((100, 160, 3), (220, 242, 215), np.uint8)
        cv2.circle(rgb, (80, 51), 23, (19, 38, 120), -1, cv2.LINE_AA)
        mask = (rgb[..., 0] < 128).astype(np.uint8)
        plate, rgba = matte(rgb, mask, Inpaint())
        np.testing.assert_allclose(over(plate, rgba), rgb, atol=0.00005)
        self.assertTrue(np.any((rgba[..., 3] > 0) & (rgba[..., 3] < 1)))
        self.assertTrue(np.all(plate[mask > 0] == rgb[0, 0]))
        for invalid in (np.zeros_like(mask), np.ones_like(mask)):
            with self.assertRaises(ValueError):
                matte(rgb, invalid, Inpaint())

    def test_thin_attached_strand_is_separated_from_its_broad_support(self):
        rgb = np.full((200, 240, 3), 244, np.uint8)
        rgb[30:175, 108:117] = 26
        mask = np.zeros(rgb.shape[:2], np.uint8)
        mask[30:175, 97:136] = 1
        refined = narrow_part(rgb, mask)
        self.assertGreater(refined[32:173, 111:115].mean(), 0.95)
        self.assertLess(refined.sum(), 0.55 * mask.sum())
        self.assertFalse(refined[:, 124:].any())

    def test_cropped_palm_leaf_stays_attached_to_poster(self):
        rgb = np.full((192, 240, 3), 232, np.uint8)
        mask = np.zeros(rgb.shape[:2], np.uint8)
        cv2.fillConvexPoly(mask, np.array([[20, 22], [128, 22], [171, 128], [20, 62]]), 1)
        rgb[mask > 0] = (23, 92, 27)
        pred, text, fields = blank(*mask.shape)
        fields["foliage"] = np.full_like(fields["hair"], 0.95)
        signals = Direction(rgb, pred, fields, text, Evidence())
        part = Region(Suggestion("palm frond", (0.08, 0.1, 0.72, 0.69), "sway"), mask, 0.92)
        scene = object_scene(signals, [part], 1, Inpaint())
        self.assertEqual(scene.name, "stem")
        a, b = scene.frame(0.0), scene.frame(0.25)
        np.testing.assert_array_equal(a, scene.frame(1.0))
        np.testing.assert_array_equal(a[22, 25:103], b[22, 25:103])
        self.assertTrue(np.any(a[95:] != b[95:]))

    def test_suspended_subject_moves_without_dragging_print(self):
        rgb = np.full((180, 240, 3), 244, np.uint8)
        mask = np.zeros(rgb.shape[:2], np.uint8)
        cv2.circle(mask, (104, 84), 36, 1, -1)
        rgb[mask > 0] = (224, 39, 58)
        rgb[:12] = (34, 42, 63)
        pred, text, fields = blank(*mask.shape)
        text[:12] = 1
        part = Region(Suggestion("balloon", (0.27, 0.22, 0.63, 0.67), "float"), mask, 0.92)
        ev = Evidence(response=np.full((4, 12, 16), 0.38, np.float32))
        scene = compose(rgb, pred, fields, text, 1, ev, [part], Inpaint())
        self.assertEqual(scene.name, "buoyant")
        np.testing.assert_array_equal(scene.extra["region_masks"][0], mask)
        np.testing.assert_array_equal(scene.frame(0), scene.frame(1))
        np.testing.assert_array_equal(scene.frame(0.25)[:12], rgb[:12])
        self.assertTrue(np.any(scene.frame(0.25) != scene.frame(0.75)))
        np.testing.assert_allclose(scene.extra["persistence"], 0.38, atol=1e-6)
        still = compose(rgb, pred, fields, text, 0, ev, [part], Inpaint())
        np.testing.assert_array_equal(still.frame(0.25), rgb)

    def test_water_cannot_warp_a_solid_pier(self):
        rgb = np.full((112, 208, 3), (35, 75, 96), np.uint8)
        pred, text, fields = blank(*rgb.shape[:2])
        pier = np.zeros_like(text, np.uint8)
        pier[65:82, 60:] = 1
        part = Region(Suggestion("wooden pier", (0.28, 0.56, 1, 0.75), "protect"), pier, 0.9)
        fixed, free = envelopes(Direction(rgb, pred, fields, text, Evidence()), [part])
        self.assertTrue(np.all(fixed[pier > 0] == 1))
        self.assertTrue(np.all(free[pier > 0] == 0))
        self.assertTrue(np.all(free[:8] == 1))

    def test_a_resting_wing_must_leave_the_outer_silhouette_intact(self):
        rgb = np.zeros((180, 240, 3), np.uint8)
        pred, text, fields = blank(*rgb.shape[:2])
        bird = np.zeros_like(text, np.uint8)
        bird[24:160, 50:170] = 1
        wing = np.zeros_like(bird)
        wing[44:152, 50:105] = 1
        rgb[bird > 0] = (190, 180, 162)
        rgb[51:151:8, 52:104] = 63
        s = Direction(rgb, pred, fields, text, Evidence())
        parts = [
            Region(Suggestion("bird", (0.2, 0.13, 0.71, 0.89), "float"), bird, 0.93),
            Region(Suggestion("wing", (0.2, 0.24, 0.45, 0.85), "flutter"), wing, 0.93),
        ]
        scene = object_scene(s, parts, 1, Inpaint())
        self.assertEqual(scene.name, "folded-wing")
        a, b = scene.frame(0), scene.frame(0.15)
        np.testing.assert_array_equal(a, scene.frame(1))
        for frame in (a, b):
            np.testing.assert_array_equal(frame[wing == 0], rgb[wing == 0])
            self.assertGreater(frame[bird > 0].min(), 35)
        self.assertTrue(np.any(a[wing > 0] != b[wing > 0]))

    def test_short_wing_reserves_a_hinge(self):
        body = np.zeros((128, 144), np.uint8)
        body[54:99, 10:41] = 1
        wing = np.zeros_like(body)
        wing[58:86, 41:133] = 1
        self.assertFalse(folded_span(body, wing))

    def test_rain_or_a_window_does_not_make_a_standing_person_float(self):
        rgb = np.full((204, 230, 3), 114, np.uint8)
        pred, text, fields = blank(*rgb.shape[:2])
        fields["figure"] = np.ones_like(fields["water"])
        fields["water"].fill(0.28)
        s = Direction(rgb, pred, fields, text, Evidence(concepts={"rain": 0.0}))
        mask = np.zeros_like(text, np.uint8)
        mask[64:147, 84:127] = 1
        p = Region(Suggestion("person", (0.35, 0.33, 0.53, 0.71), "protect"), mask, 0.96)
        self.assertIsNone(silhouettes(s, [p], 1))
        s.context = {"submerged": 0.0}
        scene = silhouettes(s, [p], 1)
        self.assertTrue(scene.wet)
        self.assertTrue(scene.pose[100, 105] > 0.95)

    def test_partial_mask_underwater_cannot_strand_a_hand_on_the_plate(self):
        rgb = np.full((168, 225, 3), (12, 38, 54), np.uint8)
        pred, text, fields = blank(*rgb.shape[:2])
        fields["figure"][6:13, 8:17] = 1
        s = Direction(rgb, pred, fields, text, Evidence())
        for full in (False, True):
            scene = BuoyancyScene(rgb, 1, fields, text)
            mask = scene.matte.copy()
            if not full:
                x, _, w, _ = cv2.boundingRect(mask)
                mask[:, : x + w // 4] = 0
            body = Region(Suggestion("person", (0.3, 0.3, 0.75, 0.75), "protect"), mask, 0.97)
            enrich(scene, s, [body], Inpaint())
            self.assertEqual(scene.plate is not None, full)
            self.assertEqual(scene.source.shape[2], 4 if full else 3)
            np.testing.assert_array_equal(scene.frame(0), scene.frame(1))

    def test_buildings_keep_the_solar_disc_behind_them(self):
        rgb = np.full((180, 248, 3), [188, 80, 45], np.uint8)
        mask = np.zeros(rgb.shape[:2], np.uint8)
        cv2.circle(mask, (124, 75), 24, 1, -1)
        rgb[mask > 0] = 248
        rgb[:, :95] = 12
        rgb[:, 153:] = 12
        pred, text, fields = blank(*rgb.shape[:2])
        fields["sky"].fill(0.7)
        fields["building"] = np.full_like(fields["sky"], 0.7)
        scene = OrbitScene(Direction(rgb, pred, fields, text, Evidence()), 1, (mask, (124, 75, 24)))
        self.assertTrue(scene.obstructed)
        frames = np.stack([scene.frame(t) for t in np.arange(8) / 8])
        self.assertLess(frames[:, :, :95].max(), 55)
        self.assertLess(frames[:, :, 153:].max(), 55)
        self.assertGreater(np.ptp(frames[:, 75, 124, 0]), 20)
        np.testing.assert_array_equal(scene.frame(0), scene.frame(1))

    def test_a_window_contained_in_a_scan_is_not_the_white_paper(self):
        image = np.full((192, 216, 3), 248, np.uint8)
        image[:4] = 4
        image[:, :3] = 4
        image[41:160, 12:203] = 51
        image[65:107, 40:56] = 238
        pred, text, fields = blank(*image.shape[:2])
        s = Direction(image, pred, fields, text, Evidence())
        view = border(image)
        self.assertEqual(cv2.boundingRect(view), (12, 41, 191, 119))
        self.assertEqual(inset_window(s, view), (40, 65, 16, 42))
        s.guard[65:107, 40:56] = 1
        self.assertIsNone(inset_window(s, view))

    def test_crisp_lines_need_repetition_even_with_a_strong_label(self):
        image = np.full((160, 184, 3), 70, np.uint8)
        pred, text, fields = blank(*image.shape[:2])
        s = Direction(image, pred, fields, text, Evidence(concepts={"line": 0.0}))
        s.intent = "flow"
        image[80:82] = 245
        self.assertFalse(striped(s))
        image[:, 8::12] = 245
        self.assertTrue(striped(s))

    def test_moonlight_is_anchored_to_a_visible_arc(self):
        image = np.full((248, 240, 3), 24, np.uint8)
        pred, text, fields = blank(*image.shape[:2])
        s = Direction(image, pred, fields, text, Evidence(concepts={"moon": 0.0}))
        cv2.rectangle(image, (52, 43), (92, 85), (255, 255, 255), 2)
        self.assertIsNone(moonlight(s, 1))
        image.fill(24)
        cv2.circle(image, (65, 66), 26, (235, 235, 235), -1)
        cv2.circle(image, (74, 60), 26, (24, 24, 24), -1)
        scene = moonlight(s, 1)
        self.assertIsNotNone(scene)
        np.testing.assert_array_equal(scene.frame(0), scene.frame(1))
        self.assertGreater(np.ptp(np.stack([scene.frame(0), scene.frame(0.5)]), axis=0).max(), 20)
        np.testing.assert_array_equal(scene.frame(0.25)[-24:], image[-24:])

    def test_paired_wings_keep_the_center_and_raise_both_tips(self):
        image = np.full((184, 288, 3), 209, np.uint8)
        pred, text, fields = blank(*image.shape[:2])
        mask = np.zeros_like(text, np.uint8)
        cv2.ellipse(mask, (144, 87), (108, 7), 0, 0, 360, 1, -1)
        cv2.circle(mask, (144, 87), 14, 1, -1)
        image[mask > 0] = (42, 38, 51)
        wing = mask.copy()
        wing[:, 115:] = 0
        parts = [
            Region(Suggestion(label, (0, 0, 1, 1), action), part, 0.94)
            for label, action, part in [("bird", "float", mask), ("wing", "flutter", wing)]
        ]
        scene = object_scene(Direction(image, pred, fields, text, Evidence()), parts, 1, Inpaint())
        self.assertEqual(scene.info["attachment"], "paired")
        a, b = scene.frame(0.09), scene.frame(0.21)
        np.testing.assert_array_equal(a[:, 135:153], image[:, 135:153])
        for x in (58, 230):
            self.assertLess(np.argmin(a[:, x, 0]), np.argmin(b[:, x, 0]))
        np.testing.assert_array_equal(scene.frame(0), scene.frame(1))

    def test_a_narrow_white_border_is_not_part_of_the_print(self):
        rgb = np.full((220, 210, 3), 250, np.uint8)
        rgb[12:-13, 13:-10] = (95, 126, 205)
        mask = border(rgb)
        self.assertEqual(cv2.boundingRect(mask), (13, 12, 187, 195))
        self.assertIsNone(border(rgb[12:-13, 13:-10]))

    def test_an_inset_with_a_dark_outer_sleeve_preserves_the_mat(self):
        rgb = np.full((150, 160, 3), 41, np.uint8)
        rgb[6:-6, 6:-6] = 248
        rgb[34:-24, 28:-28] = (60, 103, 156)
        mask = border(rgb)
        self.assertEqual(cv2.boundingRect(mask), (28, 34, 104, 92))
        self.assertIsNone(border(np.full_like(rgb, 240)))

    def test_repeating_printed_dots_are_distinct_from_random_highlights(self):
        image = np.zeros((240, 280, 3), np.uint8)
        for y in range(32, 199, 40):
            for x in range(64, 229, 48):
                cv2.circle(image, (x, y), 3, (235, 235, 235), -1)
        cv2.circle(image, (17, 22), 3, (255, 255, 255), -1)
        mask = regular_dots(image, 0.4)
        self.assertEqual(mask[32, 64], 1)
        self.assertEqual(mask[22, 17], 0)
        self.assertFalse(regular_dots(image[:75], 0.4).any())

    def test_cloud_advection_cannot_copy_a_dark_foreground_across_the_sky(self):
        rgb = np.full((180, 240, 3), 186, np.uint8)
        rgb[:, 113:125] = 12
        pred, text, fields = blank(*rgb.shape[:2])
        fields["sky"][:] = 1
        fields["cloud"] = np.ones_like(fields["sky"])
        sky = Direction(rgb, pred, fields, text, Evidence())
        scene = WeatherScene(sky, 2, [], "canopy")
        self.assertIsNotNone(scene.drift)
        for t in (0.12, 0.25, 0.63):
            frame = scene.frame(t)
            self.assertGreater(frame[:, :112].min(), 115)
            self.assertGreater(frame[:, 126:].min(), 115)

    def test_hand_touching_a_silhouette_is_not_free(self):
        rgb = np.full((200, 200, 3), 88, np.uint8)
        pred, text, fields = blank(200, 200)
        forearm = np.zeros_like(text, np.uint8)
        palm = forearm.copy()
        forearm[112:, 80:100] = 1
        palm[91:112, 78:100] = 1
        hand = Region(Suggestion("hand", (0.39, 0.45, 0.5, 0.56), "float"), palm, 0.95)
        figure = Region(Suggestion("silhouette", (0.4, 0.56, 0.5, 1), "breathe"), forearm, 0.9)
        s = Direction(rgb, pred, fields, text, Evidence())
        self.assertIsNone(object_scene(s, [hand, figure], 1, Inpaint()))

    def test_streaming_copy_counts_only_frames_sent_and_keeps_old_clip_on_cancel(self):
        from inference.cover_motion.render import write_loop

        rgb = np.full((112, 144, 3), [52, 108, 161], np.uint8)
        pred, text, fields = blank(112, 144)
        mask = np.zeros_like(text, np.uint8)
        mask[25:49, 58:81] = 1
        rgb[mask > 0] = 217
        scene = object_scene(
            Direction(rgb, pred, fields, text, Evidence()),
            [Region(Suggestion("balloon", (0.40, 0.22, 0.56, 0.44), "float"), mask, 0.92)],
            1,
            Inpaint(),
        )
        observed = []
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "cover.mp4"
            write_loop(
                scene, video, 10, 5, workers=2, web=True, progress=lambda done, n: observed.append((done, n))
            )
            self.assertEqual(observed, [(i, 10) for i in range(1, 11)])
            original = video.read_bytes()

            def cancel(done, n):
                if done == 4:
                    raise InterruptedError

            with self.assertRaises(InterruptedError):
                write_loop(scene, video, 10, 5, web=True, progress=cancel)
            self.assertEqual(video.read_bytes(), original)
            self.assertEqual(list(Path(tmp).iterdir()), [video])

    def test_neutral_ink_needs_three_attached_tails_and_retains_their_highlights(self):
        rgb = np.full((300, 320, 3), (22, 93, 188), np.uint8)
        pred, text, fields = blank(*rgb.shape[:2])
        rgb[55:135, 50:270] = 143
        for x in (80, 215):
            rgb[132:214, x : x + 10] = 143
        self.assertFalse(paint_parts(rgb))
        rgb[132:230, 146:158] = 143
        rgb[168:197, 149:151] = 249
        parts = paint_parts(rgb)
        self.assertEqual(len(parts), 2)
        s = Direction(rgb, pred, fields, text, Evidence())
        self.assertIsNone(dripping_paint(s, parts, 1, Inpaint()))
        s.maps["drop"] = np.ones_like(fields["sky"])
        scene = dripping_paint(s, parts, 1, Inpaint())
        self.assertEqual(len(scene.parts), 3)
        self.assertGreater(scene.parts[1].texture.max(), 220)
        seq = np.stack([scene.frame(i / 10) for i in range(10)])
        self.assertGreater(np.ptp(seq[:, 210:, 145:159, 0], axis=0).max(), 65)
        self.assertFalse(np.ptp(seq[:, :, :35], axis=0).any())
        np.testing.assert_array_equal(scene.frame(0), scene.frame(1))

    def test_bezel_outside_a_flag_stays_rigid(self):
        rgb = np.zeros((200, 244, 3), np.uint8)
        pred, text, fields = blank(*rgb.shape[:2])
        rgb[30:170, 28:216] = (208, 53, 25)
        for y in range(40, 166, 20):
            rgb[y : y + 8, 28:216] = 235
        s = Direction(rgb, pred, fields, text, Evidence(concepts={"flag": 0.0}))
        self.assertIsNone(framed_fabric(s, 1))
        s.maps["flag"] = np.ones_like(fields["sky"])
        scene = framed_fabric(s, 1)
        self.assertTrue(scene.info["inset"])
        samples = np.stack([scene.frame(i / 6) for i in range(6)])
        self.assertFalse(np.ptp(samples[:, :, :29], axis=0).any())
        self.assertFalse(np.ptp(samples[:, :31], axis=0).any())
        self.assertGreater(np.ptp(samples[:, 50:150, 70:180], axis=0).max(), 30)
        np.testing.assert_array_equal(scene.frame(0), scene.frame(1))

    def test_fish_proposal_cannot_take_a_stronger_bird(self):
        rgb = np.full((136, 240, 3), 165, np.uint8)
        mask = np.zeros(rgb.shape[:2], np.uint8)
        mask[63:88, 52:165] = 1
        fields = {k: np.full((10, 14), z, np.float32) for k, z in (("wing", 1), ("fish", 9), ("bird", 6))}
        self.assertEqual(appendage_parts(rgb, mask, fields, 1)[0].label, "swimming fish")
        fields["bird"][:] = 10
        self.assertFalse(appendage_parts(rgb, mask, fields, 1))

    def test_folded_bird_on_a_perch_keeps_the_contact(self):
        rgb = np.full((210, 230, 3), 234, np.uint8)
        pred, text, fields = blank(*rgb.shape[:2])
        body = np.zeros_like(text, np.uint8)
        cv2.ellipse(body, (114, 99), (41, 57), 0, 0, 360, 1, -1)
        rgb[body > 0] = 45
        rgb[156:160, 38:215] = 89
        wing = body.copy()
        wing[:78] = 0
        wing[:, :117] = 0
        fields["foliage"][:] = 1
        s = Direction(rgb, pred, fields, text, Evidence())
        regions = [proposal("bird", "float", body, 1), proposal("wing", "flutter", wing, 1)]
        scene = object_scene(s, regions, 1, Inpaint())
        self.assertEqual(scene.name, "perched")
        samples = np.stack([scene.frame(i / 8) for i in range(8)])
        self.assertFalse(np.ptp(samples[:, 152:], axis=0).any())
        self.assertGreater(np.ptp(samples[:, :75], axis=0).max(), 50)
        np.testing.assert_array_equal(scene.frame(0), scene.frame(1))

    def test_foreground_crossing_the_disc_does_not_reflect_with_it(self):
        rgb = np.full((300, 300, 3), 234, np.uint8)
        pred, text, fields = blank(*rgb.shape[:2])
        for r, value in (
            (110, 48),
            (107, 165),
            (100, 102),
            (96, 156),
            (40, 95),
            (32, 148),
            (23, 56),
            (16, 214),
        ):
            cv2.circle(rgb, (150, 150), r, (value,) * 3, -1)
        self.assertFalse(covered_disc(rgb))
        rgb[125:166, 197:284] = (237, 72, 156)
        parts = covered_disc(rgb)
        self.assertEqual([p.label for p in parts], ["disc", "sleeve tab"])
        s = Direction(rgb, pred, fields, text, Evidence())
        s.intent = "spin"
        scene = hard_surface(s, parts, 1, None)
        self.assertEqual(scene.name, "diffraction")
        seq = np.stack([scene.frame(i / 8) for i in range(8)])
        self.assertGreater(np.ptp(seq[:, 78:120, 110:190], axis=0).max(), 25)
        self.assertFalse(np.ptp(seq[:, 125:166, 197:284], axis=0).any())
        np.testing.assert_array_equal(scene.frame(0), scene.frame(1))

    def test_glowing_sky_leaves_the_foreground_and_title_still(self):
        rgb = np.full((208, 208, 3), 16, np.uint8)
        pred, text, fields = blank(*rgb.shape[:2])
        rgb[36:103] = (14, 171, 94)
        rgb[48:63, 35:71] = 217
        text[48:63, 35:71] = 1
        tree = np.zeros_like(text, np.uint8)
        tree[70:, 111:126] = 1
        rgb[tree > 0] = 9
        fields["sky"][:] = 1
        s = Direction(rgb, pred, fields, text, Evidence(concepts={"stars": 0.0}))
        s.intent = "air"
        parts = [proposal("tree", "sway", tree, 1), proposal("sky", "drift", 1 - tree, 1)]
        scene = sky_glow(s, parts, 1)
        self.assertEqual(scene.name, "sky-glow")
        frames = np.stack([scene.frame(i / 8) for i in range(8)])
        self.assertGreater(np.ptp(frames[:, 66:89, 62:94], axis=0).max(), 30)
        self.assertFalse(np.ptp(frames[:, tree > 0], axis=0).any())
        self.assertFalse(np.ptp(frames[:, 51:60, 40:65], axis=0).any())
        np.testing.assert_array_equal(scene.frame(0), scene.frame(1))

    def test_animal_portrait_matches_ears_above_the_eyes_only(self):
        rgb = np.zeros((196, 198, 3), np.uint8)
        pred, text, fields = blank(*rgb.shape[:2])
        animal = np.zeros_like(text, np.uint8)
        eyes = np.zeros_like(text)
        ears = np.zeros_like(text)
        animal[78:149, 53:143] = 1
        for x in (60, 115):
            ears[30:91, x : x + 21] = 10
            eyes[101:110, x + 7 : x + 14] = 10
        animal[ears > 0] = 1
        rgb[animal > 0] = (110, 172, 152)
        rgb[eyes > 0] = 15
        rgb[172:181, 42:157] = 205
        self.assertFalse(portrait_parts(animal, {"eye": eyes, "ear": ears[::-1]}, 0.9))
        parts = portrait_parts(animal, {"eye": eyes, "ear": ears}, 0.9)
        self.assertEqual([r.label for r in parts], ["animal", "eye", "eye", "ear", "ear"])
        fields["face"][:] = 0.74
        s = Direction(rgb, pred, fields, text, Evidence())
        s.student = True
        scene = animal_scene(s, parts, 1)
        self.assertEqual(scene.name, "animal")
        np.testing.assert_array_equal(scene.frame(0), scene.frame(1))
        a, b = scene.frame(0), scene.frame(0.41)
        self.assertGreater(cv2.absdiff(a, b)[:70].max(), 100)
        np.testing.assert_array_equal(a[164:], b[164:])

    def test_bent_quill_never_copies_a_protected_caption(self):
        rgb = np.full((240, 280, 3), 205, np.uint8)
        rgb[:, 30:60] = 145
        rgb[52:67, 38:255] = (182, 10, 10)
        pred, text, fields = blank(*rgb.shape[:2])
        fields["feather"] = np.full_like(fields["sky"], 0.97)
        text[52:67, 38:255] = 1
        scene = QuillScene(Direction(rgb, pred, fields, text, Evidence()), 2.0)
        for t in (0, 0.22, 0.52, 0.69, 0.85):
            frame = scene.frame(t)
            self.assertFalse(np.any(frame[text == 0, 1] < 110))
            np.testing.assert_array_equal(frame[text > 0], rgb[text > 0])
        self.assertGreater(cv2.absdiff(scene.frame(0.19), scene.frame(0.6)).max(), 10)

    def test_dim_highlights_can_pulse_without_manufacturing_light_on_a_blank(self):
        rgb = np.full((176, 202, 3), 12, np.uint8)
        pred, text, fields = blank(*rgb.shape[:2])
        s = Direction(rgb, pred, fields, text, Evidence())
        dark = RadianceScene(s, 1, "street-lights", [])
        np.testing.assert_array_equal(dark.frame(0.5), rgb)
        cv2.circle(rgb, (112, 54), 8, (56, 60, 70), -1)
        dim = RadianceScene(s, 1, "street-lights", [])
        peak = np.ptp(np.stack([dim.frame(i / 12) for i in range(12)]), axis=0)
        self.assertGreater(peak[54, 112].max(), 20)
        self.assertEqual(peak[10, 10].max(), 0)
        np.testing.assert_array_equal(dim.frame(0), dim.frame(1))

    def test_a_bright_sky_source_can_overrule_weak_water_but_not_a_strong_lake(self):
        rgb = np.full((208, 240, 3), 42, np.uint8)
        pred, text, fields = blank(*rgb.shape[:2])
        fields["sky"][:8, :] = 1
        fields["sun"] = fields["sky"].copy()
        glow = np.zeros_like(text, np.uint8)
        glow[32:58, 102:130] = 1
        rgb[glow > 0] = 251
        water = np.zeros_like(glow)
        water[133:, :] = 1
        liquid = proposal("water", "ripple", water, 1)
        parts = [liquid, proposal("light", "glow", glow, 1)]
        for confidence in (0.24, 0.92):
            fields["water"][10:] = confidence
            s = Direction(rgb, pred, fields, text, Evidence())
            s.student = True
            scene = ShoreScene(s, 1, parts, [liquid])
            self.assertIsNotNone(scene.halo)
            self.assertEqual(bool(scene.amp.any()), confidence > 0.5)
            np.testing.assert_array_equal(scene.frame(0), scene.frame(1))

    def test_flat_blue_bands_do_not_float_an_animal_without_an_uneven_waterline(self):
        rgb = np.full((192, 228, 3), (182, 190, 208), np.uint8)
        pred, text, fields = blank(*rgb.shape[:2])
        fields["water"][10:] = 0.83
        animal = np.zeros_like(text, np.uint8)
        cv2.ellipse(animal, (118, 93), (61, 35), 0, 0, 360, 1, -1)
        rgb[animal > 0] = (95, 91, 110)
        rgb[0:21] = 8
        rgb[169:] = 8
        rgb[125:169] = (45, 115, 164)
        rgb[92:98, 95:103] = 3
        regions = [proposal("animal", "protect", animal, 0.90)]
        state = Direction(rgb, pred, fields, text, Evidence())
        self.assertIsNone(painted_tide(state, regions, 1))
        for x in range(rgb.shape[1]):
            y = 123 + round(4 * np.cos(x * 0.16))
            rgb[y:169, x] = (45, 115, 164)
            rgb[117:y, x] = (95, 91, 110)
        s = painted_tide(state, regions, 1)
        self.assertIsNotNone(s)
        frames = np.stack([s.frame(t) for t in np.arange(16) / 16])
        change = np.ptp(frames, axis=0)
        self.assertFalse(change[:22].any())
        self.assertFalse(change[169:].any())
        self.assertGreater(change[85:105, 90:110].max(), 50)
        self.assertGreater(change[117:132].max(), 35)
        np.testing.assert_array_equal(s.frame(0), s.frame(1))

    def test_dense_texture_does_not_lock_the_entire_canopy(self):
        rgb = np.random.default_rng(12).integers(0, 240, (256, 256, 3), dtype=np.uint8)
        rgb[60:64] = 249
        pred, text, fields = blank(*rgb.shape[:2])
        fields["foliage"][:] = 1
        state = Direction(rgb, pred, fields, text, Evidence())
        scene = WeatherScene(state, 1, [], "canopy", preserve_lines=True)
        self.assertGreater(scene.canopy.mean(), 0.30)
        self.assertLess(scene.canopy[61].mean(), 0.22)
        np.testing.assert_array_equal(scene.frame(0), scene.frame(1))

    def test_lighting_uses_relief_and_keeps_blank_margin(self):
        rgb = np.full((140, 225, 3), 18, np.uint8)
        pred, text, fields = blank(*rgb.shape[:2])
        cv2.circle(rgb, (95, 76), 39, (135, 121, 148), -1)
        flat = Direction(rgb, pred, fields, text, Evidence())
        ramp = np.linspace(0.05, 0.95, 225, dtype=np.float32)[None, :].repeat(140, 0)
        scene = ReliefLight(flat, 1)
        flat.depth = ramp
        lit = ReliefLight(flat, 1)
        self.assertGreater(cv2.absdiff(scene.frame(0.05), lit.frame(0.05)).max(), 6)
        self.assertGreater(cv2.absdiff(lit.frame(0.15), lit.frame(0.58)).max(), 24)
        np.testing.assert_array_equal(lit.frame(0.2)[:, :34], rgb[:, :34])
        np.testing.assert_array_equal(lit.frame(0), lit.frame(1))
        np.testing.assert_array_equal(ReliefLight(flat, 0).frame(0.41), rgb)

    def test_printed_box_intersecting_a_round_motif_does_not_cut_a_hole_in_the_spin(self):
        rgb = np.full((280, 280, 3), 245, np.uint8)
        pred, text, fields = blank(*rgb.shape[:2])
        for r, v in [(102, 33), (95, 90), (78, 156), (60, 127), (42, 155), (16, 76)]:
            cv2.circle(rgb, (139, 139), r, (v, v, v), -1)
        text[118:131, 73:113] = 1
        rgb[120:129, 77:105] = (195, 80, 102)
        state = Direction(rgb, pred, fields, text, Evidence(concepts={"circle": 0.0}))
        state.student = True
        scene = artwork(state, [], 1)
        self.assertEqual(scene.name, "radial-light")
        self.assertTrue(scene.fixed)
        np.testing.assert_array_equal(scene.frame(0), scene.frame(1))
        self.assertGreater(cv2.absdiff(scene.frame(0.5), scene.frame(0.0))[118:131, 73:113].max(), 10)

import unittest

import numpy as np

from inference.motion_field import FlowField


class FlowFieldTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((12, 24, 3), np.uint8)
        self.image[:, 12] = 200
        self.ones = np.ones((12, 24), np.float32)

    def test_opposite_directions_and_wrap(self):
        dx = self.ones * 8
        dx[6:] *= -1
        field = FlowField(dx, self.ones * 0)
        frame = field.render(self.image, 0.125)
        self.assertEqual(frame[2, 13, 0], 150)
        self.assertEqual(frame[9, 11, 0], 150)
        np.testing.assert_array_equal(frame, field.render(self.image, 1.125))
        for phase in (0, 0.5, 1):
            np.testing.assert_array_equal(field.render(self.image, phase), self.image)

    def test_phase_mix_and_opacity_are_independent(self):
        dx, dy = self.ones * 8, self.ones * 0
        opacity = self.ones.copy()
        opacity[:4] = 0
        mix = self.ones.copy()
        mix[4:8] = 0
        field = FlowField(dx, dy, opacity=opacity, phase_mix=mix)
        actual = field.render(self.image, 0.125)
        pair = FlowField(dx, dy)
        np.testing.assert_array_equal(actual[:4], self.image[:4])
        np.testing.assert_array_equal(actual[4:8], pair.render(self.image, 0.125)[4:8])
        np.testing.assert_array_equal(actual[8:], pair.render(self.image, 0.375)[8:])

    def test_rg_sampling_offsets_and_pixel_aspect(self):
        # Leave two neutral texels so bilinear sampling stays inside the plateau.
        rg = np.full((1, 4, 2), 127, np.uint8)
        rg[0, 0] = 255
        rg[0, -1] = 0
        phase = np.array([[0, 255]], np.uint8)
        field = FlowField.from_water_flow(rg, (24, 12), strength=1,
                                          phase_texture=phase, phase_scale=2)
        np.testing.assert_allclose(field.dx[0, [0, -1]], [-2.4096, 2.3904], atol=1e-5)
        np.testing.assert_allclose(field.dy, field.dx / 2)
        self.assertLess(field.opacity[0, 12], 0.001)
        self.assertGreater(field.opacity[0, 8], field.opacity[0, 12])
        np.testing.assert_allclose(field.phase_mix[:, :12], field.phase_mix[:, 12:], atol=1e-6)
        self.assertEqual(field.phase_mix.max(), 1)
        self.assertEqual(field.phase_mix.min(), 0)
        frame = field.render(self.image, 0.25)
        np.testing.assert_array_equal(frame[:, 12], self.image[:, 12])

    def test_invalid_maps(self):
        for bad in (self.ones.T, self.ones * np.nan, self.ones * np.inf):
            with self.assertRaises(ValueError):
                FlowField(self.ones, bad)
        with self.assertRaises(ValueError):
            FlowField(self.ones, self.ones, opacity=self.ones * 2)
        with self.assertRaises(ValueError):
            FlowField(self.ones, self.ones).render(self.image[:, :-1], 0)

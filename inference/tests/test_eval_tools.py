"""CPU failure injection through the H.264 encoder and both benchmark CLIs."""

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageChops

from inference.benchmark import eval_sheet, extract_loop_gt
from inference.engines.wan_lite import export_video_mp4


ROIS = {"motion": [0.25, 0.55, 0.75, 0.90], "static_text": [0.30, 0.05, 0.70, 0.25],
        "static_bg": [0.05, 0.05, 0.25, 0.45]}


def album_loop():
    canvas = np.full((128, 128, 3), 32, np.uint8)
    rng = np.random.default_rng(720)
    for y in range(9, 55, 5):
        for x in range(8, 30, 5):
            value = int(rng.integers(105, 240))
            cv2.circle(canvas, (x, y), 1, (value,)*3, -1)
    cv2.rectangle(canvas, (40, 8), (87, 30), (234,)*3)
    cv2.putText(canvas, "GT", (46, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.57, (249,)*3, 2)
    yy, xx = np.mgrid[:44, :64]
    frames = []
    for t in range(48):
        frame = canvas.copy()
        angle = 2*np.pi*t/48
        phase = 2*(angle-0.82*np.sin(angle))
        wave = 132 + 94*np.cos(2*np.pi*xx/18 + 0.7*np.sin(yy/6) - phase)
        frame[71:115, 32:96] = wave.astype(np.uint8)[:, :, None]
        frames.append(frame)
    return np.stack(frames)


class EvalToolsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = cv2.getNumThreads()
        cv2.setNumThreads(1)
        cls.addClassCleanup(cv2.setNumThreads, threads)
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.rois = cls.root / "rois.json"
        cls.rois.write_text(json.dumps({"default": ROIS}), encoding="utf-8")
        cls.base = album_loop()
        cls.source = cls.root / "album.png"
        Image.fromarray(cls.base[0]).save(cls.source)
        cls.clean = cls.evaluate("clean_loop", cls.base)

    @classmethod
    def evaluate(cls, name, frames):
        path = export_video_mp4(frames, cls.root / f"{name}.mp4", 16)
        if name != "clean_loop":
            decoded, _ = eval_sheet.read_video(path)
            regions = eval_sheet.load_rois(cls.rois, name)
            metrics, _, _ = eval_sheet.analyze(decoded, regions)
            return metrics
        eval_sheet.main(["--video", str(path), "--source-image", str(cls.source),
                         "--roi-config", str(cls.rois)])
        return json.loads((cls.root / f"{name}.eval.json").read_text(encoding="utf-8"))

    def extract(self, name, frames, *args):
        path = export_video_mp4(frames, self.root / f"{name}.mp4", 16)
        extract_loop_gt.main(["--input", str(path), "--output-dir", str(self.root),
                              "--size", "128", "--fps", "16", *args])
        return json.loads((self.root / name / "loop_report.json").read_text(encoding="utf-8"))

    def test_right_crop_period(self):
        template = np.full((360, 640, 3), 38, np.uint8)
        cv2.putText(template, "STATIC", (30, 160), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (250,)*3, 3)
        frames = np.repeat(template[None], 140, axis=0)
        for t, frame in enumerate(frames):
            angle = 2*np.pi*(t % 40)/40
            center = (int(460+105*np.cos(angle)), int(180+90*np.sin(angle)))
            cv2.circle(frame, center, 42, (245,)*3, -1)
        report = self.extract("oscillator", frames, "--crop", "right", "--min-frames", "30",
                              "--max-frames", "55", "--top-k", "1", "--export-49f-variant")
        self.assertEqual(report["status"], "candidates_extracted")
        self.assertEqual(report["review_status"], "candidate")
        self.assertEqual(report["crop"], dict(x=280, y=0, size=360, spec="right"))
        self.assertEqual(report["resampling"]["resampled_frame_count"], 140)
        row = report["candidates"][0]
        self.assertIn(row["length_frames"], range(38, 43))
        self.assertEqual(row["decoded_frames"], row["length_frames"])
        self.assertEqual(row["decoded_fps"], 16)
        self.assertTrue(Path(row["mp4_path"]).is_file())
        with Image.open(row["f0_path"]) as f0:
            self.assertEqual(f0.size, (128, 128))
        variant = row["derivative_49f"]
        self.assertEqual(variant["note"], "speed_altered_derivative")
        self.assertEqual(len(eval_sheet.read_video(variant["path"])[0]), 49)

    def test_extract_static(self):
        report = self.extract("still", np.full((120, 64, 64, 3), 56, np.uint8))
        self.assertEqual(report["status"], "no_valid_loop")
        self.assertEqual(report["candidates"], [])
        self.assertFalse(list((self.root / "still").glob("candidate_*.mp4")))

    def test_extract_reconciles_reruns(self):
        frames = np.tile(self.base[::6], (4, 1, 1, 1))
        source = export_video_mp4(frames, self.root / "rerun.mp4", 16)
        out = self.root / source.stem
        args = ["--input", str(source), "--output-dir", str(self.root), "--size", "64"]

        def run(*options):
            extract_loop_gt.main([*args, *options])
            return json.loads((out / "loop_report.json").read_text(encoding="utf-8"))

        report = run("--fixed-frames", "8", "--top-k", "2", "--export-49f-variant")
        self.assertEqual(report["status"], "candidates_extracted")
        self.assertEqual(len(report["candidates"]), 2)
        for row in report["candidates"]:
            for path in (row["mp4_path"], row["f0_path"], row["derivative_49f"]["path"]):
                self.assertTrue(Path(path).is_file())
        review = out / "candidate_02_review.png"
        Image.fromarray(frames[0]).save(review)

        report = run("--fixed-frames", "8", "--top-k", "1")
        self.assertEqual(len(report["candidates"]), 1)
        self.assertEqual({p.name for p in out.iterdir()},
                         {"candidate_01.mp4", "candidate_01_f0.png", review.name, "loop_report.json"})

        report = run("--fixed-frames", "48")
        self.assertEqual(report["status"], "no_valid_loop")
        self.assertEqual(report["candidates"], [])
        self.assertEqual({p.name for p in out.iterdir()}, {review.name, "loop_report.json"})

    def test_clean_loop(self):
        m = self.clean
        self.assertFalse(m["motion_metrics"]["is_static_trap"])
        self.assertLess(m["seam_bundle"]["abs_seam_diff"], 2)
        self.assertLess(m["roi_metrics"]["static_bg"]["camera_shift_px_max"], 1.5)
        self.assertLess(m["roi_metrics"]["static_text"]["edge_diff_max"], 12)
        self.assertGreater(m["source_to_f0"]["ssim"], 0.95)
        with (Image.open(self.root / "clean_loop.eval_sheet.png") as human,
              Image.open(self.root / "clean_loop.vlm_sheet.png") as blind):
            self.assertEqual((human.mode, blind.mode), ("RGB", "RGB"))
            self.assertEqual(human.size, blind.size)
            bbox = ImageChops.difference(human, blind).getbbox()
            self.assertIsNotNone(bbox)
            self.assertGreaterEqual(bbox[0], 3*human.width//4)
            self.assertLess(bbox[3], human.height//2)

    def test_static(self):
        m = self.evaluate("static", np.repeat(self.base[:1], 48, axis=0))
        self.assertTrue(m["motion_metrics"]["is_static_trap"])
        self.assertIsNone(m["seam_bundle"]["seam_ratio"])

    def test_duplicate_boundary(self):
        # Fade through a solid boundary so lossy I/P prediction cannot introduce
        # a false difference between the deliberately duplicated endpoints.
        weights = np.minimum(1, np.minimum(np.arange(48), np.arange(48)[::-1])/5)
        frames = np.rint(128 + (self.base.astype(np.float32)-128)*weights[:, None, None, None]).astype(np.uint8)
        frames[-1] = frames[0]
        m = self.evaluate("dup_boundary", frames)
        self.assertTrue(m["seam_bundle"]["duplicate_boundary_frame"])

    def test_bad_cut(self):
        frames = self.base.copy()
        frames[32:] = self.base[:16]
        seam = self.evaluate("bad_cut", frames)["seam_bundle"]
        clean = self.clean["seam_bundle"]
        self.assertGreater(seam["abs_seam_diff"], clean["abs_seam_diff"]+3)
        self.assertGreater(seam["seam_percentile_in_interior"], clean["seam_percentile_in_interior"]+30)

    def test_flicker(self):
        frames = self.base.copy()
        frames[12] = 255
        # A slight afterglow makes entry into the single flash the largest step.
        frames[13] = np.clip(frames[13].astype(np.float32)+8, 0, 255).astype(np.uint8)
        seam = self.evaluate("flicker", frames)["seam_bundle"]
        self.assertEqual(seam["max_jump_frame_idx"], 12)
        self.assertGreater(seam["interior_step_max"], self.clean["seam_bundle"]["interior_step_max"]+100)

    def test_camera_shake(self):
        frames = self.base.copy()
        for t, frame in enumerate(self.base):
            phase = 2*np.pi*t/48
            frames[t] = np.roll(frame, (round(3*np.sin(2*phase)), round(6*np.sin(phase))), axis=(0, 1))
        bg = self.evaluate("camera_shake", frames)["roi_metrics"]["static_bg"]
        self.assertEqual(bg["camera_status"], "ok")
        self.assertGreater(bg["camera_shift_px_max"], 1.5)

    def test_logo_corrupt(self):
        frames = self.base.copy()
        frames[16:33, 9:30, 40:88:4] = 255
        text = self.evaluate("logo_corrupt", frames)["roi_metrics"]["static_text"]
        clean = self.clean["roi_metrics"]["static_text"]
        for key in ("edge_diff_max", "f0_l1_max"):
            self.assertGreater(text[key], clean[key]+10)

    def test_ping_pong(self):
        forward = self.base[:24]
        m = self.evaluate("ping_pong", np.concatenate([forward, forward[::-1]]))
        self.assertLess(m["motion_metrics"]["half_flow_cosine"], -0.5)

    def test_localized_motion_not_static_trap(self):
        config = self.root / "localized_rois.json"
        config.write_text(json.dumps({"motion": [0.35, 0.35, 0.55, 0.55]}), encoding="utf-8")
        frames = np.full((48, 128, 128, 3), 32, np.uint8)
        yy, xx = np.mgrid[44:71, 44:71]
        for t, frame in enumerate(frames):
            angle = 2*np.pi*t/len(frames)
            dx = xx - (57 + 3*np.cos(angle))
            dy = yy - (57 + 3*np.sin(angle))
            spot = 32 + 200*np.exp(-(dx*dx + dy*dy)/18)
            frame[44:71, 44:71] = spot.round().astype(np.uint8)[:, :, None]

        path = export_video_mp4(frames, self.root / "localized.mp4", 16)
        res = eval_sheet.evaluate(path, None, config, self.root, "center", 5.0)
        motion = res["motion_metrics"]
        roi = res["roi_metrics"]["motion"]
        self.assertLess(res["seam_bundle"]["interior_step_median"], 0.5)
        self.assertLess(motion["flow_mean"], 0.15)
        self.assertGreaterEqual(roi["step_median"], 0.5)
        self.assertGreaterEqual(roi["flow_mean"], 0.15)
        self.assertIsNone(res["seam_bundle"]["seam_ratio"])
        self.assertIs(motion["is_static_trap"], False)
        self.assertEqual(motion["static_trap_scope"], "motion_roi")
        self.assertIsNotNone(roi["seam_ratio"])

    def test_oscillating_exempt_from_ping_pong(self):
        forward = self.base[:24]
        path = export_video_mp4(np.concatenate([forward, forward[::-1]]), self.root / "reversal.mp4", 16)
        for motion_type, expected in (("oscillating", None), ("unidirectional", True)):
            with self.subTest(motion_type=motion_type):
                eval_sheet.main(["--video", str(path), "--motion-type", motion_type])
                res = json.loads(path.with_suffix(".eval.json").read_text(encoding="utf-8"))
                self.assertIs(res["motion_metrics"]["is_ping_pong_suspect"], expected)
                self.assertEqual(res["motion_metrics"]["motion_type"], motion_type)


if __name__ == "__main__":
    unittest.main()

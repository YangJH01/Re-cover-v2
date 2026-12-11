import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import imageio.v2 as imageio
import numpy as np
from PIL import Image

from inference.benchmark import exp01_spike as spike
from inference.engines.base import GenerationRequest, LoRASpec, prepare_square_image
from inference.engines.ltx_lite import LTXLiteConfig, LTXLiteEngine
from inference.engines.wan_lite import WanLiteConfig, WanLiteEngine


class Exp01Tests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_center_crop(self) -> None:
        for mode, size in [("RGB", (64, 32)), ("RGB", (32, 64)), ("RGBA", (64, 32))]:
            with self.subTest(mode=mode, size=size):
                source = Image.new(mode, size, "red")
                left, top = (size[0] - 32) // 2, (size[1] - 32) // 2
                source.paste("blue", (left, top, left + 32, top + 32))
                source.paste("white", (left + 8, top + 8, left + 24, top + 24))
                path = self.root / "source.png"
                source.save(path)
                result = prepare_square_image(path, 512, 512)
                self.assertEqual((result.mode, result.size), ("RGB", (512, 512)))
                for point in [(64, 64), (448, 448), (256, 64), (64, 256)]:
                    self.assertEqual(result.getpixel(point), (0, 0, 255))
                self.assertEqual(result.getpixel((256, 256)), (255, 255, 255))

    def test_load_order(self) -> None:
        events = Mock()
        pipe = events.pipe
        diffusers = events.diffusers
        transformers = events.transformers
        transformer = diffusers.WanTransformer3DModel.from_pretrained.return_value
        text_encoder = transformers.UMT5EncoderModel.from_pretrained.return_value
        vae = diffusers.AutoencoderKLWan.from_pretrained.return_value
        diffusers.WanImageToVideoPipeline.return_value = events.shell
        diffusers.WanImageToVideoPipeline.from_pretrained.return_value = pipe
        quanto = SimpleNamespace(quantize=events.quantize, freeze=events.freeze, qfloat8="fp8", qint8="int8")
        torch = SimpleNamespace(float32="fp32", bfloat16="bf16")
        adapter = self.root / "album.safetensors"
        config = WanLiteConfig(loras=[LoRASpec(str(adapter), scale=0.95)])
        engine = WanLiteEngine(config)
        with patch.dict(sys.modules, {"torch": torch, "diffusers": diffusers, "transformers": transformers,
                                      "optimum.quanto": quanto}):
            engine.load()
            engine.load()

        self.assertEqual(events.mock_calls, [
            call.diffusers.WanTransformer3DModel.from_pretrained(
                config.model_id, subfolder="transformer", torch_dtype="bf16", low_cpu_mem_usage=True),
            call.diffusers.WanImageToVideoPipeline(
                tokenizer=None, text_encoder=None, vae=None, scheduler=None, transformer=transformer),
            call.shell.load_lora_weights(str(self.root), weight_name=adapter.name, adapter_name="live2d"),
            call.shell.set_adapters(["live2d"], adapter_weights=[0.95]),
            call.shell.fuse_lora(lora_scale=1.0), call.shell.unload_lora_weights(),
            call.quantize(transformer, weights="fp8"), call.freeze(transformer),
            call.transformers.UMT5EncoderModel.from_pretrained(
                config.model_id, subfolder="text_encoder", dtype="bf16", low_cpu_mem_usage=True),
            call.quantize(text_encoder, weights="fp8"), call.freeze(text_encoder),
            call.diffusers.AutoencoderKLWan.from_pretrained(
                config.model_id, subfolder="vae", torch_dtype="fp32", low_cpu_mem_usage=True),
            call.diffusers.WanImageToVideoPipeline.from_pretrained(
                config.model_id, transformer=transformer, text_encoder=text_encoder, vae=vae, torch_dtype="bf16"),
            call.pipe.vae.enable_tiling(), call.pipe.enable_model_cpu_offload(),
        ])

    def test_generate_export_and_restore(self) -> None:
        engine = WanLiteEngine(WanLiteConfig())
        req = GenerationRequest(self.root / "cover.png", "gentle sway", width=32, height=32,
                                num_frames=4, output_path=self.root / "clips" / "loop.mp4")
        Image.new("RGB", (32, 32)).save(req.image_path)
        pipe = Mock()
        encode, decode = Mock(), Mock()
        pipe.encode_prompt = encode
        pipe.vae = SimpleNamespace(decode=decode)
        engine.pipe = pipe

        def generate(**kwargs: object) -> SimpleNamespace:
            self.assertIsNot(pipe.encode_prompt, encode)
            self.assertIsNot(pipe.vae.decode, decode)
            pipe.encode_prompt()
            pipe.vae.decode()
            return SimpleNamespace(frames=np.full((1, 4, 32, 32, 3), 0.5, dtype=np.float32))

        torch = Mock()
        torch.cuda.is_available.return_value = False
        with patch.dict(sys.modules, {"torch": torch}):
            pipe.side_effect = RuntimeError("pipeline failed")
            with self.assertRaisesRegex(RuntimeError, "pipeline failed"):
                engine.generate(req)
            self.assertIs(pipe.encode_prompt, encode)
            self.assertIs(pipe.vae.decode, decode)
            pipe.side_effect = generate
            result = engine.generate(req)
        self.assertIs(pipe.encode_prompt, encode)
        self.assertIs(pipe.vae.decode, decode)
        with imageio.get_reader(str(req.output_path)) as reader:
            self.assertEqual(reader.get_meta_data()["codec"], "h264")
            self.assertEqual(reader.count_frames(), 4)
            self.assertLess(abs(reader.get_data(0).mean() - 128), 4)
        metrics = json.loads(req.output_path.with_suffix(".metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(metrics, result.to_dict())
        self.assertEqual(set(metrics), {"video_path", "metadata", "timings", "memory"})
        self.assertEqual(set(metrics["timings"]), {"model_load_sec", "prompt_encode_sec", "denoise_sec",
                                                   "vae_decode_sec", "postprocess_sec", "total_sec"})
        self.assertEqual(set(metrics["memory"]), {"peak_vram_gb", "peak_ram_gb",
                                                  "start_free_ram_gb", "start_free_vram_gb"})
        config = vars(spike._parser().parse_args([]))
        summary = spike.format_markdown_summary("cpu-test", config, [metrics])
        self.assertIn("### cpu-test", summary)
        self.assertIn("| cover.png |", summary)
        self.assertIn("Peak VRAM (GiB)", summary)
        self.assertIn("TBD", summary)

    def test_ltx_load_order(self) -> None:
        events = Mock()
        diffusers = events.diffusers
        transformers = events.transformers
        transformer = diffusers.LTXVideoTransformer3DModel.from_single_file.return_value
        vae = diffusers.AutoencoderKLLTXVideo.from_single_file.return_value
        encoder = transformers.T5EncoderModel.from_pretrained.return_value
        tokenizer = transformers.T5Tokenizer.from_pretrained.return_value
        scheduler = diffusers.FlowMatchEulerDiscreteScheduler.from_pretrained.return_value
        diffusers.LTXImageToVideoPipeline.return_value = events.pipe
        events.hub.hf_hub_download.return_value = "local.safetensors"
        quanto = SimpleNamespace(quantize=events.quantize, freeze=events.freeze, qfloat8="fp8", qint8="int8")
        cfg = LTXLiteConfig()
        engine = LTXLiteEngine(cfg)
        with patch.dict(sys.modules, {"torch": SimpleNamespace(bfloat16="bf16"), "huggingface_hub": events.hub,
                                      "diffusers": diffusers, "transformers": transformers, "optimum.quanto": quanto}):
            engine.load()
            engine.load()
        self.assertIs(engine.pipe, events.pipe)
        self.assertEqual(events.mock_calls, [
            call.hub.hf_hub_download(cfg.checkpoint_repo, cfg.checkpoint_filename),
            call.diffusers.LTXVideoTransformer3DModel.from_single_file("local.safetensors", torch_dtype="bf16"),
            call.diffusers.AutoencoderKLLTXVideo.from_single_file("local.safetensors", torch_dtype="bf16"),
            call.transformers.T5EncoderModel.from_pretrained(cfg.text_encoder_id, dtype="bf16", low_cpu_mem_usage=True),
            call.transformers.T5Tokenizer.from_pretrained(cfg.text_encoder_id),
            call.quantize(encoder, weights="fp8"), call.freeze(encoder),
            call.diffusers.FlowMatchEulerDiscreteScheduler.from_pretrained(cfg.scheduler_repo, subfolder="scheduler"),
            call.diffusers.LTXImageToVideoPipeline(scheduler=scheduler, vae=vae, text_encoder=encoder,
                                                   tokenizer=tokenizer, transformer=transformer),
            call.pipe.vae.enable_tiling(), call.pipe.enable_model_cpu_offload(),
        ])

    def test_ltx_generate_export_and_restore(self) -> None:
        cfg = LTXLiteConfig(decode_timestep=0.08, decode_noise_scale=0.04)
        engine = LTXLiteEngine(cfg)
        req = GenerationRequest(self.root / "cover.png", "gentle sway", width=32, height=32,
                                num_frames=4, fps=12, output_path=self.root / "clips" / "ltx.mp4")
        Image.new("RGB", (32, 32)).save(req.image_path)
        pipe = Mock()
        encode, decode = Mock(), Mock(side_effect=RuntimeError("decode failed"))
        pipe.encode_prompt = encode
        pipe.vae = SimpleNamespace(decode=decode)
        engine.pipe = pipe
        engine._model_load_sec = 3.0

        def generate(**kwargs: object) -> SimpleNamespace:
            self.assertNotIn("timesteps", kwargs)
            self.assertEqual(kwargs["frame_rate"], req.fps)
            self.assertEqual(kwargs["decode_timestep"], cfg.decode_timestep)
            self.assertEqual(kwargs["decode_noise_scale"], cfg.decode_noise_scale)
            self.assertIsNot(pipe.encode_prompt, encode)
            self.assertIsNot(pipe.vae.decode, decode)
            pipe.encode_prompt()
            pipe.vae.decode()
            return SimpleNamespace(frames=np.full((1, 4, 32, 32, 3), 0.5, dtype=np.float32))

        pipe.side_effect = generate
        torch = Mock()
        torch.cuda.is_available.return_value = False
        with patch.dict(sys.modules, {"torch": torch}):
            with self.assertRaisesRegex(RuntimeError, "decode failed"):
                engine.generate(req)
            torch.Generator.assert_called_once_with(device="cpu")
            self.assertIs(pipe.encode_prompt, encode)
            self.assertIs(pipe.vae.decode, decode)
            decode.side_effect = None
            torch.cuda.is_available.return_value = True
            torch.cuda.mem_get_info.return_value = (0, 0)
            torch.cuda.max_memory_allocated.return_value = 0
            result = engine.generate(req)
            self.assertEqual(torch.Generator.call_args_list, [call(device="cpu"), call(device="cuda")])
        self.assertIs(pipe.encode_prompt, encode)
        self.assertIs(pipe.vae.decode, decode)
        with imageio.get_reader(str(req.output_path)) as reader:
            self.assertEqual(reader.get_meta_data()["codec"], "h264")
            self.assertEqual(reader.get_meta_data()["fps"], req.fps)
            self.assertEqual(reader.count_frames(), 4)
            self.assertLess(abs(reader.get_data(0).mean() - 128), 4)
        metrics = json.loads(req.output_path.with_suffix(".metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(metrics, result.to_dict())
        self.assertEqual(metrics["timings"]["model_load_sec"], 3.0)
        self.assertEqual(engine._model_load_sec, 0.0)

    def test_ltx_cli_dry_run(self) -> None:
        names = ["DETOX_JP.jpg", "hotel_origin.jpg"]
        for name in names:
            (self.root / name).touch()
        with patch.object(spike, "_free_vram_gb", return_value=11.0), redirect_stdout(io.StringIO()) as out:
            status = spike.main(["--engine", "ltx", "--dry-run", "--images", ",".join(names),
                                 "--album-dir", str(self.root)])
        report = json.loads(out.getvalue())
        self.assertEqual(status, 0)
        self.assertTrue(report["readiness"]["ok"])
        self.assertIsNone(report["config"]["lora_path"])
        self.assertEqual(report["prompts"], {name: "Static camera. " + spike.TEST_CASES[name] for name in names})
        summary = spike.format_markdown_summary(report["run_id"], report["config"], [])
        self.assertIn("ltxv-2b-0.9.8-distilled", summary)

    def test_lora_readiness_distinguishes_hub_ids_from_local_paths(self) -> None:
        cases = [
            ("team/live2d.v2", None),
            ("live2d.v2", None),
            ("team/missing.SAFETENSORS", False),
            ("team/missing.pt", False),
            ("team/missing.bin", False),
            ("./team/live2d.v2", False),
            (str(self.root / "missing.v2"), False),
        ]
        with patch.object(spike, "_free_vram_gb", return_value=11.0):
            for adapter, exists in cases:
                with self.subTest(adapter=adapter):
                    report = spike.check_system_readiness(self.root, [], adapter)
                    self.assertIs(report["local_lora_exists"], exists)
                    self.assertEqual(report["ok"], exists is None)

    def test_cli_prompt_override(self) -> None:
        with patch.object(spike, "check_system_readiness", return_value={"ok": True}):
            for lora, prefix in [("none", ""), ("team/adapter", f"{spike.TRIGGER}, ")]:
                for value in ["  custom test prompt  ", "   "]:
                    with self.subTest(lora=lora, value=value), redirect_stdout(io.StringIO()) as out:
                        status = spike.main(["--dry-run", "--images", "all", "--lora-path", lora,
                                             "--prompt-override", value])
                        self.assertEqual(status, 0)
                        expected = {name: prefix + ("custom test prompt" if value.strip() else "Static camera. " + prompt)
                                    for name, prompt in spike.TEST_CASES.items()}
                        self.assertEqual(json.loads(out.getvalue())["prompts"], expected)

    def test_cli_dry_run(self) -> None:
        for name in spike.TEST_CASES:
            (self.root / name).touch()
        adapter = self.root / "weights.safetensors"
        adapter.touch()
        for selection, names, lora in [
            ("DETOX_JP.jpg", ["DETOX_JP.jpg"], "none"),
            ("all", list(spike.TEST_CASES), str(adapter)),
        ]:
            with self.subTest(selection=selection), patch.object(spike, "_free_vram_gb", return_value=11.0), \
                    patch.object(spike, "WanLiteEngine") as engine, redirect_stdout(io.StringIO()) as out:
                status = spike.main(["--dry-run", "--images", selection, "--album-dir", str(self.root),
                                     "--lora-path", lora])
                report = json.loads(out.getvalue())
                self.assertEqual(status, 0)
                self.assertTrue(report["readiness"]["ok"])
                self.assertEqual(list(report["prompts"]), names)
                for prompt in report["prompts"].values():
                    self.assertEqual(prompt.startswith(spike.TRIGGER), lora != "none")
                engine.assert_not_called()


if __name__ == "__main__":
    unittest.main()

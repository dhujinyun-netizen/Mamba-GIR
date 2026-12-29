"""Synthetic CPU checks for the additional controls. No dataset or model downloads."""
from contextlib import redirect_stdout
from io import StringIO
import json
import shlex
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import torch
from torch.nn import functional as F
from mambagir.model import MambaGIR
from mambagir import runtime as rt
from scripts import reproduce_cub_controls as cub
from tests.test_model import PatchEncoder, CumulativeDecoder
from tests.test_runtime import TinySpatialEncoder


def build(control="standard", seed=131):
    torch.manual_seed(7)
    return MambaGIR(PatchEncoder(8), CumulativeDecoder(8, 13), torch.randn(3, 4, 8),
                    num_classes=2, num_heads=2, dropout=0., memory_control=control, slot_seed=seed)


class ControlTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        self.images = torch.randn(2, 49, 8)
        self.targets = torch.tensor([[0, 2, 3], [1, 3, 2]])

    def test_prompt_and_prediction_memory_routing(self):
        base = build().eval()
        prompts, rvq = base.encode(self.images)
        head = build("embedding_only_head").eval()
        other, embeddings = head.encode(self.images)
        torch.testing.assert_close(other, prompts)
        torch.testing.assert_close(embeddings, head.decoder.embed_tokens(torch.arange(12).view(3, 4)))
        self.assertFalse(torch.allclose(embeddings, rvq))
        align = torch.einsum("bld,lvd->blv", F.normalize(other.mean(2), dim=-1),
                             F.normalize(embeddings, dim=-1)) / head.alignment_temperature
        loss = F.cross_entropy(align.flatten(0, 1), self.targets.flatten())
        torch.testing.assert_close(head(self.images, self.targets)["loss_align"], loss)
        for control in ("learnable_prompt_memory", "fixed_gaussian_prompt"):
            varied = build(control).eval()
            p, memory = varied.encode(self.images)
            torch.testing.assert_close(memory, rvq)
            self.assertFalse(torch.allclose(p, prompts))
            with torch.no_grad():
                varied.codebooks.neg_()
                q, updated = varied.encode(self.images)
            torch.testing.assert_close(p, q)
            self.assertFalse(torch.allclose(updated, memory))

    def test_parameter_counts_gradient_and_restore(self):
        base = rt.parameter_counts(build())
        for name in ("embedding_only_head", "fixed_gaussian_prompt", "learnable_prompt_memory"):
            model = build(name)
            trainable = name == "learnable_prompt_memory"
            for key, count in rt.parameter_counts(model).items():
                self.assertEqual(count - base[key], 3 * 4 * 8 if trainable else 0)
            model(self.images, self.targets)["loss"].backward()
            self.assertGreater(model.memory_projection.weight.grad.abs().sum().item(), 0)
            if trainable:
                self.assertGreater(model.prompt_slots.grad.abs().sum().item(), 0)
                with torch.no_grad():
                    model.prompt_slots.add_(torch.randn_like(model.prompt_slots))
            if name == "fixed_gaussian_prompt":
                self.assertFalse(model.prompt_slots.requires_grad)
                self.assertFalse(torch.equal(model.prompt_slots, build(name, 132).prompt_slots))
            state = rt._trainable_state(model)
            self.assertEqual("prompt_slots" in state, trainable)
            restored = build(name)
            rt._restore_trainable(restored, state)
            torch.testing.assert_close(restored.eval().encode(self.images), model.eval().encode(self.images))

    def test_cached_attention_and_cached_patches(self):
        for name in ("embedding_only_head", "fixed_gaussian_prompt", "learnable_prompt_memory"):
            m = build(name).eval()
            with torch.no_grad():
                patches = m.encoder.forward_patches(self.images)
                expected = m(self.images, self.targets)
                cached = m(patches, self.targets, cached_patches=True)
                torch.testing.assert_close(expected, cached)
                fixed = m.encode(self.images, conditioning_cache=m.cache_conditioning())
                torch.testing.assert_close(m.encode(self.images), fixed, atol=1e-6, rtol=1e-5)
                step0 = m.next_logits(*fixed, self.targets[:, :0])
                torch.testing.assert_close(step0, expected["logits"][:, 0], atol=1e-6, rtol=1e-5)

    def test_one_seed_keeps_averages_without_calling_summarize(self):
        command = [sys.executable, str(cub.ROOT / "scripts/reproduce_ablations.py"), "--run-root", "data",
                   "--mamba-model", "decoder", "--output", "results", "--variants",
                   "embedding_only_head", "learnable_prompt_memory", "--seeds", "13"]
        plan = subprocess.check_output(command, text=True)
        self.assertEqual(plan.count("-m mambagir train "), 8)
        self.assertEqual(plan.count("-m mambagir average "), 2)
        self.assertNotIn("mambagir summarize ", plan)
        multi = subprocess.check_output(command + ["14"], text=True)
        self.assertEqual(multi, plan)

    def test_default_schedule_and_matched_tokenizers(self):
        plan = subprocess.check_output([
            sys.executable, str(cub.ROOT / "scripts/reproduce_ablations.py"),
            "--run-root", "main runs", "--mamba-model", "decoder", "--output", "results",
        ], text=True)
        self.assertEqual(plan.count("-m mambagir train "), 208)
        self.assertEqual(plan.count("-m mambagir evaluate "), 208)
        self.assertEqual(plan.count("-m mambagir average "), 52)
        self.assertEqual(plan.count("-m mambagir summarize "), 50)
        seeds = {}
        for line in plan.splitlines():
            if "-m mambagir train " not in line:
                continue
            command = shlex.split(line)
            seed = int(command[command.index("--seed") + 1])
            work = Path(command[command.index("--output") + 1])
            variant, dataset = work.parts[-4:-2]
            tokenizer = Path(command[command.index("--tokenizer") + 1])
            self.assertEqual(tokenizer.parts[-4:], (dataset, f"seed{seed}", "tokenizer", "tokenizer.pt"))
            seeds.setdefault(variant, set()).add(seed)
        self.assertEqual(len(seeds), 12)
        for variant, values in seeds.items():
            single = variant in ("embedding_only_head", "learnable_prompt_memory")
            self.assertEqual(values, {3407} if single else set(range(3407, 3412)))

    def test_paired_hit_accounting(self):
        left = torch.tensor([True, True, True, False]), torch.tensor([True, True, True, False])
        right = torch.tensor([True, True, False, True]), torch.tensor([True, False, False, True])
        self.assertEqual(cub.compare(left, right), dict(common_valid=2, left_hits_common=2,
                         right_hits_common=1, net_hits_one_valid=0, net_hits=1))

    def test_five_control_training_and_evaluation_round_trip(self):
        cfg = cub.settings(rt.load_config(), 7, "unused")
        self.assertEqual((cfg["generator"]["epochs"], cfg["generator"]["batch_size"],
                          cfg["generator"]["lr"], cfg["evaluation"]["beam_size"]), (10, 64, 1e-4, 8))
        cfg.update(workers=0, image={"resize": 16, "crop": 14})
        cfg["tokenizer"].update(epochs=1, batch_size=2, head_depth=2, head_hidden_dim=8,
                                warmup_epochs=0, allow_random_encoder=True, rvq_dim=6)
        cfg["rvq"].update(levels=2, codebook_size=2, iterations=1)
        cfg["decoder"].update(family="transformer", d_model=8, layers=1, num_heads=2, model_path=None)
        cfg["model"].update(queries_per_level=2, num_heads=2, dropout=0.)
        cfg["generator"].update(epochs=1, batch_size=2)
        cfg["evaluation"].update(beam_size=2, ks=[1, 2], batch_size=2)
        with tempfile.TemporaryDirectory() as d, patch("mambagir.runtime.VisualEncoder", TinySpatialEncoder), \
                redirect_stdout(StringIO()):
            root = Path(d)
            records = []
            for i in range(6):
                image = root / f"{i}.png"
                Image.new("RGB", (16, 16), (i * 40, 140, 100)).save(image)
                records.append({"path": str(image), "label": i % 2})
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps(dict(targets=records[:4], queries=records[4:],
                                                 gallery_indices=[0, 1, 2, 3])))
            tokenizer = rt.train_tokenizer(cfg, manifest, root / "tok", "cpu")
            result = cub.run(cfg, manifest, tokenizer, root / "study", "cpu")
            self.assertEqual(set(result["results"]), set(cub.CONTROLS))
            self.assertEqual(result, json.loads((root / "study/controls.json").read_text()))
            for row in result["results"].values():
                self.assertTrue(0 <= row["hits"] <= row["valid"] <= 2)
            cfg["model"]["memory_control"] = "learnable_prompt_memory"
            path = rt.train_generator(cfg, manifest, tokenizer, root / "learn", "cpu")
            rt.evaluate(path, manifest, root / "eval", "cpu")
            self.assertIn("prompt_slots", torch.load(path, weights_only=True)["trainable_state"])

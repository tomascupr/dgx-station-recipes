"""CPU checks for the Inkling 2 Small recipe. No GPU, no torch, no checkpoint download."""
from __future__ import annotations

import json
import os
import py_compile
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / "placement"),
    str(ROOT / "peer"),
]

import plan_experts  # noqa: E402
import rows as rows_mod  # noqa: E402
from layout import assert_uniform, classify  # noqa: E402
from preflight import cmdline_hits, gpu_blockers, port_listening  # noqa: E402

GIB = 1 << 30
NV = 17_915_912
MX = 32_845_824


def _nv_tensors(layer: int) -> dict:
    p = f"model.llm.layers.{layer}.mlp.experts"
    return {
        f"{p}.w13_weight": {"dtype": "U8", "shape": [384, 4608, 2304], "data_offsets": [0, 1]},
        f"{p}.w13_weight_scale": {"dtype": "F8_E4M3", "shape": [384, 4608, 288], "data_offsets": [0, 1]},
        f"{p}.w13_weight_amax": {"dtype": "F32", "shape": [384], "data_offsets": [0, 1]},
        f"{p}.w13_weight_outer_scale_denominator": {"dtype": "F32", "shape": [1], "data_offsets": [0, 1]},
        f"{p}.w2_weight": {"dtype": "U8", "shape": [384, 4608, 1152], "data_offsets": [0, 1]},
        f"{p}.w2_weight_scale": {"dtype": "F8_E4M3", "shape": [384, 4608, 144], "data_offsets": [0, 1]},
        f"{p}.w2_weight_amax": {"dtype": "F32", "shape": [384], "data_offsets": [0, 1]},
        f"{p}.w2_weight_outer_scale_denominator": {"dtype": "F32", "shape": [1], "data_offsets": [0, 1]},
    }


def _mx_tensors(layer: int) -> dict:
    p = f"model.llm.layers.{layer}.mlp.experts"
    return {
        f"{p}.w13_weight": {"dtype": "F8_E4M3", "shape": [384, 4608, 4608], "data_offsets": [0, 1]},
        f"{p}.w13_weight_scale": {"dtype": "U8", "shape": [384, 4608, 144], "data_offsets": [0, 1]},
        f"{p}.w2_weight": {"dtype": "F8_E4M3", "shape": [384, 4608, 2304], "data_offsets": [0, 1]},
        f"{p}.w2_weight_scale": {"dtype": "U8", "shape": [384, 4608, 72], "data_offsets": [0, 1]},
    }


def full_headers() -> dict:
    tensors = {"model.llm.norm.weight": {"dtype": "BF16", "shape": [4608], "data_offsets": [0, 1]}}
    for layer in range(40):
        tensors.update(_nv_tensors(layer))
    for layer in range(40, 48):
        tensors.update(_mx_tensors(layer))
    return {"model.safetensors": {**tensors, "__metadata__": {"format": "pt"}}}


class PlacementTest(unittest.TestCase):
    def test_classify_and_byte_sizes(self):
        layers, expert_bytes, other_bytes = classify(full_headers())
        self.assertEqual(len(layers), 48)
        sizes = assert_uniform(layers)
        self.assertEqual(sizes["nvfp4"], NV)
        self.assertEqual(sizes["mxfp8"], MX)
        self.assertEqual(expert_bytes, 40 * 384 * NV + 40 * 8 + 8 * 384 * MX)
        self.assertEqual(other_bytes, 4608 * 2)

    def test_place_uniform_166_138_80(self):
        layers, _, _ = classify(full_headers())
        sizes = assert_uniform(layers)
        placed = plan_experts.place(layers, sizes, round(204.8 * GIB), round(92.2 * GIB), None)
        c = placed["meta"]["counts"]
        self.assertEqual((c["gb300_nvfp4"], c["rtx_nvfp4"], c["grace_nvfp4"]), (166, 138, 80))
        self.assertEqual(c["gb300_mxfp8"], 384)
        for l in range(40):
            row = placed["layers"][str(l)]
            self.assertEqual(row["quant"], "nvfp4")
            self.assertEqual(sorted(row["hot"] + row["cold"] + row["spill"]), list(range(384)))
        for l in range(40, 48):
            row = placed["layers"][str(l)]
            self.assertEqual(row["quant"], "mxfp8")
            self.assertEqual(row["hot"], list(range(384)))
            self.assertEqual(row["cold"], [])
            self.assertEqual(row["spill"], [])

    def test_place_profile_v2_and_global_rank(self):
        layers, _, _ = classify(full_headers())
        sizes = assert_uniform(layers)
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            counts = [
                [[(384 - e) if l < 20 else (e + 1) for e in range(384)] for l in range(48)]
                for _ in range(4)
            ]
            json.dump(
                {
                    "schema": "inkling2-route-counts-v2",
                    "bucket_edges": [8, 64, 512],
                    "decode_max_tokens": 64,
                    "n_experts": 384,
                    "counts": counts,
                },
                tf,
            )
            prof_path = tf.name
        try:
            prof = plan_experts.load_profile(prof_path, decode_weight=0.7)
            self.assertEqual(len(prof), 48)
            placed_unif = plan_experts.place(layers, sizes, round(200.8 * GIB), round(89.5 * GIB), prof)
            self.assertEqual(placed_unif["layers"]["0"]["hot"][0], 0)
            self.assertIn(383, placed_unif["layers"]["30"]["hot"])
            placed_rtx = plan_experts.place(
                layers, sizes, round(200.8 * GIB), round(89.5 * GIB), prof, rtx_hottest=True
            )
            self.assertIn(0, placed_rtx["layers"]["0"]["cold"])
            placed_glob = plan_experts.place(
                layers, sizes, round(200.8 * GIB), round(89.5 * GIB), prof, global_rank=True
            )
            tot_hot = sum(len(placed_glob["layers"][str(l)]["hot"]) for l in range(40))
            tot_cold = sum(len(placed_glob["layers"][str(l)]["cold"]) for l in range(40))
            self.assertEqual(tot_hot, 160 * 40)
            self.assertEqual(tot_cold, 134 * 40)
            for l in range(40):
                row = placed_glob["layers"][str(l)]
                self.assertEqual(sorted(row["hot"] + row["cold"] + row["spill"]), list(range(384)))
        finally:
            os.unlink(prof_path)

    def test_mxfp8_overflow_refused(self):
        layers, _, _ = classify(full_headers())
        sizes = assert_uniform(layers)
        with self.assertRaises(SystemExit):
            plan_experts.place(layers, sizes, round(50.0 * GIB), round(80.0 * GIB), None)

    def test_bundled_placements_and_profile(self):
        prof_path = ROOT / "routing" / "profile-mix-v1.json"
        self.assertTrue(prof_path.is_file())
        prof = json.loads(prof_path.read_text())
        self.assertEqual(prof["schema"], "inkling2-route-counts-v2")
        self.assertEqual(prof["n_experts"], 384)
        self.assertEqual(len(prof["counts"][0]), 48)

        for rel, exp_counts in (
            ("routing/placement-mix-v1.json", (166, 138, 80)),
            ("routing/placement-mix-kv340k.json", (160, 134, 90)),
        ):
            pl = json.loads((ROOT / rel).read_text())
            self.assertEqual(pl["schema"], "inkling2-placement-v1")
            c = pl["meta"]["counts"]
            self.assertEqual((c["gb300_nvfp4"], c["rtx_nvfp4"], c["grace_nvfp4"]), exp_counts)
            self.assertEqual(c["gb300_mxfp8"], 384)
            for l in range(40):
                row = pl["layers"][str(l)]
                self.assertEqual(row["quant"], "nvfp4")
                self.assertEqual(sorted(row["hot"] + row["cold"] + row["spill"]), list(range(384)))
            for l in range(40, 48):
                row = pl["layers"][str(l)]
                self.assertEqual(row["quant"], "mxfp8")
                self.assertEqual(row["hot"], list(range(384)))
                self.assertEqual(row["cold"], [])
                self.assertEqual(row["spill"], [])

    def test_rows_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            sf = os.path.join(tmp, "mini.safetensors")
            raw = bytes(range(16))
            rows_mod.write_safetensors(sf, [("t", "U8", [4, 4], raw)])
            self.assertEqual(rows_mod.read_expert_row(sf, "t", 2, n_experts=4), raw[8:12])


class CodeAndChannelTest(unittest.TestCase):
    def test_all_python_files_compile(self):
        py_files = sorted(
            p for p in ROOT.rglob("*.py")
            if "__pycache__" not in p.parts
        )
        self.assertGreaterEqual(len(py_files), 15)
        for p in py_files:
            py_compile.compile(str(p), doraise=True)

    def test_channel_alignment_constants(self):
        src = (ROOT / "peer" / "channel.py").read_text()
        ns: dict[str, int] = {}
        for line in src.splitlines():
            if re.match(r"^(H|MAXM|HDR|OFF_PAD|OFF_X|OFF_Y|SIZE)\s*=", line):
                exec(line, {}, ns)
        self.assertEqual(ns["H"], 4608)
        self.assertEqual(ns["MAXM"], 8192)
        self.assertEqual(ns["OFF_PAD"] % 4096, 0)
        self.assertEqual(ns["OFF_X"] % 4096, 0)
        self.assertEqual(ns["OFF_Y"] % 4096, 0)
        self.assertGreater(ns["SIZE"], ns["OFF_Y"])

    def test_published_json(self):
        pub = json.loads((ROOT / "verify" / "published.json").read_text())
        self.assertGreater(pub["coding_effort_low_tok_s"], 250)
        for k in ("C1", "C4", "C8", "C16", "C32"):
            self.assertIn(k, pub["decode_tok_s"])


class PreflightAndDockerTest(unittest.TestCase):
    def test_preflight_blockers(self):
        self.assertEqual(cmdline_hits(["python3 peer_server3.py", "vllm serve"]), ["python3 peer_server3.py"])
        self.assertEqual(cmdline_hits(["inkling2 up"]), [])
        sample = "sl local_address rem_address st\n0: 00000000:7533 00000000:0000 0A\n"
        self.assertTrue(port_listening(sample, 30003))
        self.assertFalse(port_listening(sample, 30008))
        rows = [
            {"uuid": "GPU-GB", "pci": "0000:81:00.0", "name": "NVIDIA GB300", "used_mib": 200000},
            {"uuid": "GPU-RTX", "pci": "0000:01:00.0", "name": "NVIDIA RTX PRO 6000", "used_mib": 10},
        ]
        blocked = gpu_blockers(rows, [{"uuid": "GPU-GB", "pid": "9", "process": "VLLM::EngineCore"}], 2048)
        self.assertTrue(any("compute app" in line for line in blocked))
        self.assertTrue(any("200000" in line for line in blocked))
        self.assertEqual(
            gpu_blockers(
                [
                    {"uuid": "GPU-GB", "pci": "x", "name": "NVIDIA GB300", "used_mib": 10},
                    {"uuid": "GPU-RTX", "pci": "y", "name": "NVIDIA RTX PRO 6000", "used_mib": 10},
                ],
                [],
                2048,
            ),
            [],
        )

    def test_docker_error_is_not_an_absent_container(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "docker"
            fake.write_text("#!/bin/sh\necho permission denied >&2\nexit 1\n")
            fake.chmod(0o755)
            denied = subprocess.run(
                ["bash", "-c", "set -euo pipefail; . serve/docker.sh; container_state ds41"],
                cwd=ROOT,
                capture_output=True,
                text=True,
                env={**os.environ, "DOCKER": str(fake)},
            )
            self.assertNotEqual(denied.returncode, 0)
            self.assertIn("not treated as absent", denied.stderr)
            missing = Path(tmp) / "missing"
            missing.write_text("#!/bin/sh\necho 'Error: No such object: ds41' >&2\nexit 1\n")
            missing.chmod(0o755)
            gone = subprocess.run(
                ["bash", "-c", "set -euo pipefail; . serve/docker.sh; container_state ds41"],
                cwd=ROOT,
                capture_output=True,
                text=True,
                env={**os.environ, "DOCKER": str(missing)},
            )
            self.assertEqual(gone.returncode, 0, gone.stderr)
            self.assertEqual(gone.stdout.strip(), "absent")


class ScriptTest(unittest.TestCase):
    def test_launch_scripts_do_not_stop_dsv41(self):
        for rel in ("inkling2", "serve/serve.sh", "serve/docker.sh", "verify/verify.sh"):
            text = (ROOT / rel).read_text()
            code = "\n".join(line.split("#", 1)[0] for line in text.splitlines())
            code = re.sub(r"<<EOF.*?^EOF", "", code, count=1, flags=re.M | re.S)
            code = re.sub(r'"[^"\n]*"', '""', code)
            self.assertNotIn("ds41 down", code)
            self.assertNotRegex(code, r"docker\s+(rm|stop)[^\n]*ds41")
            proc = subprocess.run(["bash", "-n", str(ROOT / rel)], check=False)
            self.assertEqual(proc.returncode, 0, rel)
        serve = (ROOT / "serve" / "serve.sh").read_text()
        self.assertIn("ds41", serve)
        self.assertNotIn("docker rm -f ds41", serve)
        self.assertNotIn("docker stop ds41", serve)
        self.assertIn("30008", (ROOT / "config" / "recipe.env").read_text())
        banned = []
        for path in ROOT.rglob("*"):
            if not path.is_file() or path.suffix in {".so", ".pyc"}:
                continue
            if "__pycache__" in path.parts:
                continue
            data = path.read_bytes()
            if b"\0" in data:
                continue
            if b"3000" + b"6" in data:
                banned.append(str(path.relative_to(ROOT)))
        self.assertEqual(banned, [])


if __name__ == "__main__":
    unittest.main()

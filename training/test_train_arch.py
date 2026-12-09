"""python -m unittest discover -s training (skips without torch + onnx + onnxruntime)"""
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    import onnxruntime as ort
    import torch  # noqa: F401
    import onnx  # noqa: F401
except ImportError:
    ort = None

HERE = Path(__file__).resolve().parent


@unittest.skipUnless(ort, "needs torch + onnx + onnxruntime")
class ArchExport(unittest.TestCase):
    def test_every_arch_exports_the_contract_the_rust_service_reads(self):
        # service/src/behavior.rs feeds x [1, seq_len, 17, 6] and reads logits (#18)
        with tempfile.TemporaryDirectory() as d:
            subprocess.run([sys.executable, HERE / "gen_synth_corpus.py", "--out", d],
                           check=True, capture_output=True)
            for arch, extra in (("tcn", []), ("transformer", ["--pretrain-epochs", "1"])):
                with self.subTest(arch=arch):
                    out = Path(d) / f"{arch}.onnx"
                    r = subprocess.run(
                        [sys.executable, HERE / "train.py", "--corpus", f"{d}/corpus.jsonl",
                         "--labels-csv", f"{d}/labels.csv", "--seq-len", "48", "--epochs", "1",
                         "--device", "cpu", "--holdout-cuts", "", "--arch", arch, "--out", out, *extra],
                        capture_output=True, text=True)
                    self.assertEqual(r.returncode, 0, r.stderr[-800:])
                    meta = json.loads(Path(f"{out}.classes.json").read_text())
                    self.assertEqual((meta["seq_len"], meta["channels"]), (48, 6))
                    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
                    self.assertEqual([i.name for i in sess.get_inputs()], ["x"])
                    for b in (1, 3):
                        logits = sess.run(["logits"], {"x": np.zeros((b, 48, 17, 6), np.float32)})[0]
                        self.assertEqual(logits.shape, (b, len(meta["classes"])))
                    if arch == "transformer":
                        n = int(re.search(r"model transformer: ([\d,]+) params", r.stdout)[1].replace(",", ""))
                        self.assertGreater(n, 1_000_000)


if __name__ == "__main__":
    unittest.main()

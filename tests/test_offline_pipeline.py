import json
from pathlib import Path
import tempfile
import unittest

from rap_generator.demo import run_demo
from rap_generator.evaluation.selection import select_candidates
from rap_generator.runs import read_candidates, sha256, verify_sha256


class OfflinePipelineTest(unittest.TestCase):
    def test_artifacts_and_demo_are_reproducible(self):
        with tempfile.TemporaryDirectory() as work:
            first, second = (Path(work) / name for name in ("first", "second"))
            for root in (first, second):
                run_demo(root)
                self.assertEqual(len(read_candidates(root / "generation")), 4)
                evaluation = root / "evaluation"
                manifest = json.loads((evaluation / "manifest.json").read_text())
                self.assertEqual(manifest["generation_manifest_sha256"],
                                 sha256(root / "generation/manifest.json"))
                for name, digest in manifest["files"].items():
                    verify_sha256(evaluation / name, digest)
                result = json.loads((evaluation / "selected.json").read_text())
                self.assertEqual(len(result["selected"]), 2)
                self.assertTrue(all(result["selected"].values()))
            for name in ("scored.jsonl", "selected.json", "summary.json"):
                self.assertEqual((first / "evaluation" / name).read_bytes(),
                                 (second / "evaluation" / name).read_bytes())

    def test_rejects_modified_generation_artifact(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work) / "run"
            run_demo(root)
            path = root / "generation/candidates.jsonl"
            path.write_bytes(path.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                read_candidates(root / "generation")

    def test_selection_preserves_order_on_ties_and_skips_ineligible_rows(self):
        rows = [
            dict(artist="A", candidate=1, score=1.0, artist_probability=1.0, within_line_range=False),
            dict(artist="A", candidate=2, score=0.5, artist_probability=0.5, within_line_range=True),
            dict(artist="A", candidate=3, score=0.5, artist_probability=0.6, within_line_range=True),
            dict(artist="B", candidate=1, within_line_range=True),
        ]
        result = select_candidates(rows)
        self.assertEqual(result["selected"], {"A": rows[1], "B": None})
        self.assertEqual(result["classifier_only"]["A"], rows[2])


if __name__ == "__main__":
    unittest.main()

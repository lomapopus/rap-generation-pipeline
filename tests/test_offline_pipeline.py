from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rap_generator.cli import main
from rap_generator.demo import run_demo
from rap_generator.runs import read_candidates, sha256, verify_sha256


class OfflinePipelineTest(unittest.TestCase):
    def test_artifacts_are_reproducible_and_keep_all_verses_in_input_order(self):
        with tempfile.TemporaryDirectory() as work:
            first, second = (Path(work) / name for name in ("first", "second"))
            for root in (first, second):
                run_demo(root)
                rows = read_candidates(root / "generation")
                evaluation = root / "evaluation"
                manifest = json.loads((evaluation / "manifest.json").read_text())
                self.assertEqual(manifest["generation_manifest_sha256"],
                                 sha256(root / "generation/manifest.json"))
                self.assertEqual(set(manifest["files"]), {"diagnostics.jsonl", "summary.json"})
                for name, digest in manifest["files"].items():
                    verify_sha256(evaluation / name, digest)
                diagnostics = [json.loads(line) for line in (evaluation / "diagnostics.jsonl").read_text().splitlines()]
                self.assertEqual(len(diagnostics), 2)
                self.assertEqual([x["attempt_id"] for x in diagnostics], [x["attempt_id"] for x in rows])
                self.assertTrue(all("rhyme" in row and "score" not in row for row in diagnostics))
            for name in ("diagnostics.jsonl", "summary.json"):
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

    def test_cli_reports_existing_output_directory(self):
        with (tempfile.TemporaryDirectory() as work, redirect_stderr(StringIO()) as stderr):
            out = Path(work) / "run"
            (out / "generation").mkdir(parents=True)
            with patch("sys.argv", ["rap-generator", "demo", "--out", str(out)]):
                with self.assertRaises(SystemExit) as error:
                    main()
            self.assertEqual(error.exception.code, 2)
            self.assertIn("choose a new --out directory", stderr.getvalue())

    def test_generation_defaults_to_one_verse_and_accepts_a_topic_without_adapter(self):
        config = Path(__file__).resolve().parents[1] / "configs/production/generate.toml"
        with (patch("sys.argv", ["rap-generator", "generate", "--config", str(config),
                                "--out", "demo", "--topic", "ночной город"]),
              patch("rap_generator.generation.llama_cpp.generate", return_value=0) as generate):
            self.assertEqual(main(), 0)
        settings, adapter, *_ = generate.call_args.args
        self.assertIsNone(adapter)
        self.assertEqual(settings["attempts"], 1)
        self.assertNotIn("seed_base", settings)
        self.assertEqual(settings["topic"], "ночной город")


if __name__ == "__main__":
    unittest.main()

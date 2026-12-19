"""CPU-only contracts for scenario planning, job completion and metric counts."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from evaluation_integrity import checked_confusion_matrix, validate_test_artifact
from experiment_runner import Job, SPECS, launch, load_scenarios, output_lock, run_job, scenario_jobs


class ConfusionTests(unittest.TestCase):
    def test_missing_classes_keep_full_output_space(self):
        matrix = checked_confusion_matrix([0, 2, 2], [0, 0, 2], 4, total=3, correct=2)
        expected = np.array([[1, 0, 0, 0], [0, 0, 0, 0], [1, 0, 1, 0], [0, 0, 0, 0]])
        np.testing.assert_array_equal(matrix, expected)

    def test_invalid_indices_and_shapes(self):
        for labels, predictions in (([-1], [0]), ([4], [0]), ([0], [4]),
                                     ([0.5], [0]), ([0], [0.0]), ([], []),
                                     ([0, 1], [0]), ([[0]], [0])):
            with self.subTest(labels=labels, predictions=predictions):
                with self.assertRaises(ValueError):
                    checked_confusion_matrix(labels, predictions, 4, total=1, correct=1)

    def test_independent_counts_must_agree(self):
        for total, correct in ((3, 1), (2, 2)):
            with self.subTest(total=total, correct=correct):
                with self.assertRaisesRegex(ValueError, "reported test counts"):
                    checked_confusion_matrix([0, 2], [0, 0], 4, total=total, correct=correct)

    def test_saved_matrix_checked_against_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = root / "test.txt"
            cm = root / "confusion_matrix.npy"
            log.write_text("Test loss: 0.1, Accuracy: 2/3 (66.67%)\n", encoding="utf-8")
            matrix = checked_confusion_matrix([0, 2, 2], [0, 0, 2], 4, total=3, correct=2)
            np.save(cm, matrix)
            validate_test_artifact(log, cm, 4)
            for invalid in (matrix[:-1, :-1], matrix.astype(float), -matrix, matrix * 2):
                np.save(cm, invalid)
                with self.assertRaises(ValueError):
                    validate_test_artifact(log, cm, 4)
            np.save(cm, matrix)
            log.write_text("incomplete", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exactly one"):
                validate_test_artifact(log, cm, 4)


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="cycnn space ")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.input = self.root / "source file"
        self.input.write_bytes(b"input")
        self.output = self.root / "saved model.pt"
        self.log = self.root / "train log.txt"
        self.recovery = self.root / "recovery"
        self.command = (
            sys.executable, "-c",
            "from pathlib import Path; import sys; "
            "Path(sys.argv[1]).write_bytes(b'checkpoint'); print('Training Done!')",
            str(self.output),
        )

    def job(self, command=None):
        return Job(command or self.command, self.log, (self.output,),
                   (self.input,), "Training Done!")

    def execute(self, job=None, **options):
        return run_job(job or self.job(), cwd=self.root, recovery=self.recovery, **options)

    def test_success_and_resume_with_spaces(self):
        self.assertEqual(self.execute(), "ran")
        self.assertTrue(self.job().receipt.is_file())
        self.assertEqual(self.execute(), "reused")
        self.assertEqual(self.output.read_bytes(), b"checkpoint")

    def test_failed_process_archived_and_retry_succeeds(self):
        job = self.job(self.command[:-2] + (
            "from pathlib import Path; import sys; Path(sys.argv[1]).write_bytes(b'partial'); "
            "print('Training Done!'); sys.exit(7)", str(self.output)))
        with self.assertRaises(subprocess.CalledProcessError):
            self.execute(job)
        self.assertFalse(self.log.exists())
        self.assertFalse(self.output.exists())
        self.assertFalse(job.receipt.exists())
        self.assertTrue(any(p.read_bytes() == b"partial" for p in self.recovery.rglob("*.bak")))
        self.assertEqual(self.execute(), "ran")

    def test_zero_return_without_checkpoint_is_failure(self):
        job = self.job((sys.executable, "-c", "print('Training Done!')"))
        with self.assertRaises((OSError, ValueError)):
            self.execute(job)
        self.assertFalse(job.receipt.exists())
        self.assertFalse(self.log.exists())

    def test_zero_return_without_completion_marker_is_failure(self):
        job = self.job((sys.executable, "-c",
                        "from pathlib import Path; import sys; Path(sys.argv[1]).write_bytes(b'x')",
                        str(self.output)))
        with self.assertRaisesRegex(ValueError, "completion marker"):
            self.execute(job)
        self.assertFalse(job.receipt.exists())
        self.assertFalse(self.output.exists())

    def test_stale_input_or_output_rejected(self):
        self.execute()
        self.input.write_bytes(b"changed input")
        with self.assertRaisesRegex(RuntimeError, "no longer matches"):
            self.execute()
        self.assertEqual(self.execute(overwrite=True), "ran")
        self.output.write_bytes(b"tampered")
        with self.assertRaisesRegex(RuntimeError, "no longer matches"):
            self.execute()

    def test_legacy_requires_opt_in_and_complete_pair(self):
        self.output.write_bytes(b"old")
        self.log.write_text("Training Done!\n", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "no completion record"):
            self.execute()
        self.assertEqual(self.execute(reuse_legacy=True), "reused")
        self.assertFalse(self.job().receipt.exists())
        self.log.write_text("failed\n", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "completion marker"):
            self.execute(reuse_legacy=True)
        self.assertEqual(self.output.read_bytes(), b"old")
        self.assertEqual(self.execute(overwrite=True), "ran")
        self.assertTrue(any(p.read_bytes() == b"old" for p in self.recovery.rglob("*.bak")))

    def test_explicit_overwrite_failure_preserves_old_files(self):
        self.execute()
        job = self.job((sys.executable, "-c", "raise SystemExit(4)"))
        with self.assertRaises(subprocess.CalledProcessError):
            self.execute(job, overwrite=True)
        self.assertTrue(any(p.read_bytes() == b"checkpoint" for p in self.recovery.rglob("*.bak")))
        self.assertFalse(self.output.exists())
        self.assertFalse(job.receipt.exists())

    def test_lock_excludes_other_launcher(self):
        with output_lock(self.root):
            with self.assertRaisesRegex(RuntimeError, "lock exists"):
                with output_lock(self.root):
                    self.fail("Concurrent launcher entered")
        self.assertFalse((self.root / ".cycnn_launcher_lock").exists())

    def test_partial_legacy_result_preserved(self):
        self.log.write_bytes(b"partial")
        with self.assertRaises(RuntimeError):
            self.execute()
        self.assertEqual(self.log.read_bytes(), b"partial")

    def test_valid_test_receipt_binds_checkpoint(self):
        checkpoint = self.root / "checkpoint.pt"
        checkpoint.write_bytes(b"first model")
        log = self.root / "test.txt"
        matrix = self.root / "confusion_matrix.npy"
        png = self.root / "confusion_matrix.png"
        script = (
            "import sys; from pathlib import Path; import numpy as np; "
            "np.save(sys.argv[1], np.eye(2, dtype=int)); Path(sys.argv[2]).write_bytes(b'png'); "
            "print('Test loss: 0.2, Accuracy: 2/2 (100%)'); print('Confusion Matrix saved as: done')"
        )
        job = Job((sys.executable, "-c", script, str(matrix), str(png)),
                  log, (matrix, png), (checkpoint,), "Confusion Matrix saved as:", 2)
        self.assertEqual(self.execute(job), "ran")
        self.assertEqual(self.execute(job), "reused")
        checkpoint.write_bytes(b"replacement model")
        with self.assertRaisesRegex(RuntimeError, "no longer matches"):
            self.execute(job, reuse_legacy=True)

    def test_input_changed_during_run_is_rejected(self):
        script = (
            "from pathlib import Path; import sys; "
            "Path(sys.argv[1]).write_bytes(b'checkpoint'); "
            "Path(sys.argv[2]).write_bytes(b'changed source'); print('Training Done!')"
        )
        job = self.job((sys.executable, "-c", script, str(self.output), str(self.input)))
        with self.assertRaisesRegex(RuntimeError, "Inputs changed"):
            self.execute(job)
        self.assertFalse(job.receipt.exists())
        self.assertFalse(self.output.exists())

    def test_validation_failure_cannot_create_test_receipt(self):
        log = self.root / "test.txt"
        matrix = self.root / "confusion_matrix.npy"
        png = self.root / "confusion_matrix.png"
        script = (
            "import sys; from pathlib import Path; import numpy as np; "
            "np.save(sys.argv[1], np.eye(2, dtype=int)); Path(sys.argv[2]).write_bytes(b'png'); "
            "print('Test loss: 0.2, Accuracy: 3/3 (100%)'); print('Confusion Matrix saved as: done')"
        )
        job = Job((sys.executable, "-c", script, str(matrix), str(png)),
                  log, (matrix, png), (self.input,), "Confusion Matrix saved as:", 2)
        with self.assertRaisesRegex(ValueError, "reported test counts"):
            self.execute(job)
        self.assertFalse(job.receipt.exists())
        self.assertFalse(matrix.exists())


class PlanTests(unittest.TestCase):
    def test_historical_plan_and_paths(self):
        cwd = Path(__file__).resolve().parents[1]
        for name, spec in SPECS.items():
            with self.subTest(dataset=name):
                scenarios = load_scenarios(cwd / f"train_test_scenarios_{name}.json")
                jobs = list(scenario_jobs(spec, scenarios, cwd / "data" / spec.data_dir, cwd, cwd))
                self.assertEqual(len(jobs), 344)
                self.assertEqual(sum(len(tests) for _, tests in jobs), 14792)
                train, tests = jobs[0]
                self.assertIn(f"--dataset={spec.dataset_arg}", train.command)
                self.assertIn("--train", train.command)
                self.assertIn("--use-prerotated-test-set", tests[0].command)
                self.assertIn(train.outputs[0], tests[0].inputs)
                self.assertTrue(tests[0].outputs[0].name == "confusion_matrix.npy")
                self.assertTrue(train.log.name.endswith("_train.txt"))

    def test_reject_unsafe_and_colliding_scenarios(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scenarios.json"
            for data in ({"../outside": ["x"]}, {"a/b": ["a_b"]}, {"x": ["y", "y"]}):
                path.write_text(json.dumps(data), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_scenarios(path)

    def test_missing_dataset_preflight_does_not_create_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            from contextlib import redirect_stdout, redirect_stderr
            from io import StringIO
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                result = launch("MNIST", ["--data-root", str(root / "absent"),
                                          "--output-root", str(root / "out")])
            self.assertEqual(result, 1)
            self.assertFalse((root / "out").exists())


if __name__ == "__main__":
    unittest.main()

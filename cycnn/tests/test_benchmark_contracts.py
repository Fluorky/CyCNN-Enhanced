"""Pure Python validation of benchmark planning, evidence and reporting."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmark_backends import (
    main, make_plan, quantile, stats, summarize, validate_result,
)


def sample(job, times=(4.,6.), identity="a"):
    return {"job":job,"status":"pass","wall_ms":list(times),"cuda_event_ms":list(times),
            **stats(times,job["batch"]),"initial_state_sha256":identity*64,
            "input_sha256":"b"*64,"peak_allocated_mib":100.,
            "peak_reserved_mib":120.,"warmup_peak_allocated_mib":110.,
            "warmup_peak_reserved_mib":130.,"workspace_mib":10.,"final_loss":1.0}


class BenchmarkContracts(unittest.TestCase):
    def plan(self,modes=("legacy-fp32","torch-fp32"),repeats=2):
        return make_plan(["cyresnet56"],[64],list(modes),repeats,42,3,2)

    def test_paired_seed_and_reproducible_order(self):
        plan = self.plan()
        self.assertEqual(plan,self.plan())
        self.assertEqual(len(plan),4)
        for i in (1,2):
            subset = [j for j in plan if j["repeat"]==i]
            self.assertEqual({j["seed"] for j in subset},{41+i})
            self.assertEqual({j["mode"] for j in subset},{"legacy-fp32","torch-fp32"})

    def test_invalid_plan(self):
        for args in [
            (["invalid"],[64],["legacy-fp32"],1,42,1,1),
            (["cyresnet56"],[1],["legacy-fp32"],1,42,1,1),
            (["cyresnet56"],[64],["invalid"],1,42,1,1),
            (["cyresnet56"],[64,64],["legacy-fp32"],1,42,1,1),
            (["cyresnet56"],[64],["legacy-fp32"],0,42,1,1),
        ]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                make_plan(*args)

    def test_stats(self):
        self.assertEqual(quantile([1,2,3],.95),2.9)
        self.assertEqual(stats([4.,6.],64)["samples_per_second"],12800.)
        for times in ([],[0.],[float("inf")],[float("nan")]):
            with self.assertRaises(ValueError):
                stats(times,64)

    def test_validate_result_rejects_bad_evidence(self):
        job = self.plan()[0]
        result = sample(job)
        validate_result(result,job)
        for key,bad in [("wall_ms",[1.]),("median_ms",123.),("input_sha256","x"),
                        ("peak_allocated_mib",-1.),("cuda_event_ms",[1.,float("nan")]),
                        ("job",{})]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                validate_result(dict(result,**{key:bad}),job)

    def test_summary_speedup_and_peak_memory(self):
        results = [sample(j,(4.,6.) if j["mode"]=="legacy-fp32" else (2.,3.)) for j in self.plan()]
        rows,mismatches = summarize(results)
        self.assertFalse(mismatches)
        by_mode = {r["mode"]:r for r in rows}
        self.assertEqual(by_mode["legacy-fp32"]["speedup_vs_legacy"],1.)
        self.assertEqual(by_mode["torch-fp32"]["speedup_vs_legacy"],2.)
        self.assertEqual(by_mode["torch-fp32"]["peak_reserved_mib"],120.)

    def test_incomplete_group_not_ranked(self):
        plan = self.plan()
        results = [sample(j) for j in plan]
        results[0] = {"job":plan[0],"status":"oom"}
        rows,_ = summarize(results)
        incomplete = next(r for r in rows if r["mode"]==plan[0]["mode"])
        self.assertEqual(incomplete["status"],"incomplete")
        self.assertNotIn("speedup_vs_legacy",incomplete)
        self.assertNotIn("median_ms",incomplete)

    def test_identity_conflict_blocks_comparison(self):
        results = [sample(j,identity="a" if j["mode"]=="legacy-fp32" else "c") for j in self.plan()]
        rows,mismatches = summarize(results)
        self.assertEqual(len(mismatches),2)
        self.assertTrue(all("speedup_vs_legacy" not in r for r in rows))

    def test_dry_run_needs_no_gpu_or_output(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(main(["--models","cyresnet56","--batches","32","--modes","torch-fp32",
                                   "--repeats","1","--dry-run"]),0)
        self.assertEqual(len(json.loads(buf.getvalue())),1)

    def test_atomic_evidence_and_existing_output_protected(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)/"new"
            args = ["--models","cyresnet56","--batches","32","--modes","torch-fp32",
                    "--repeats","1","--steps","2","--out",str(out)]
            with patch("benchmark_backends.run_case",side_effect=lambda j,*_:sample(j)):
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(main(args),0)
                    with self.assertRaises(FileExistsError):
                        main(args)
            self.assertTrue(json.loads((out/"summary.json").read_text())["all_required_pass"])
            self.assertTrue((out/"summary.csv").is_file())
            self.assertTrue((out/"runs.json").is_file())
            self.assertFalse(list(out.glob("*.tmp")))

    def test_failed_gate_retains_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)/"new"
            with patch("benchmark_backends.run_case",side_effect=lambda j,*_:{"job":j,"status":"oom"}):
                with contextlib.redirect_stdout(io.StringIO()):
                    rc = main(["--models","cyresnet56","--batches","32","--modes","torch-fp32",
                               "--repeats","1","--out",str(out)])
            self.assertEqual(rc,1)
            self.assertFalse(json.loads((out/"summary.json").read_text())["all_required_pass"])


if __name__=="__main__":
    unittest.main()

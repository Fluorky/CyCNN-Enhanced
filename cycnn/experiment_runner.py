"""Shared scenario runner. Keep historical paths and fail closed on partial runs."""
import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

from evaluation_integrity import validate_test_artifact


IDX_FILES = (
    "train-images-idx3-ubyte", "train-labels-idx1-ubyte",
    "test-images-idx3-ubyte", "test-labels-idx1-ubyte",
)
NPY_FILES = ("train_images.npy", "train_labels.npy", "test_images.npy", "test_labels.npy")
MODELS = ("cyvgg19", "cyresnet56", "vgg19", "resnet56")
POLARS = ("logpolar", "linearpolar")


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    data_dir: str
    dataset_arg: str
    classes: int
    files: tuple


SPECS = {
    "MNIST": DatasetSpec("MNIST", "MNIST_WIN", "mnist-custom", 10, IDX_FILES),
    "LEGO": DatasetSpec("LEGO", "LEGO", "LEGO", 50, IDX_FILES),
    "GTSRB": DatasetSpec("GTSRB", "GTSRB_WIN", "GTSRB-custom", 43, IDX_FILES),
    "GTSRB_RGB": DatasetSpec("GTSRB_RGB", "GTSRB_RGB", "GTSRB-RGB-custom", 43, NPY_FILES),
}


@dataclass(frozen=True)
class Job:
    command: tuple
    log: Path
    outputs: tuple
    inputs: tuple
    marker: str
    test_classes: int | None = None

    @property
    def receipt(self):
        return self.log.with_suffix(".completion.json")


def fingerprint(paths):
    """Cheap local identity check, not a cryptographic provenance claim."""
    result = []
    for path in paths:
        path = Path(path)
        stat = path.stat()
        if not path.is_file() or stat.st_size <= 0:
            raise ValueError(f"Missing or empty file: {path}")
        result.append([str(path.resolve()), stat.st_size, stat.st_mtime_ns])
    return result


def check_result(job, log):
    text = log.read_text(encoding="utf-8", errors="replace")
    if not any(
        line.strip() == job.marker if job.test_classes is None
        else line.startswith(job.marker) for line in text.splitlines()
    ):
        raise ValueError(f"Missing completion marker: {log}")
    fingerprint(job.outputs)
    if job.test_classes is not None:
        validate_test_artifact(log, job.outputs[0], job.test_classes)


def completion_record(job):
    return {
        "schema": 1,
        "command": list(job.command),
        "inputs": fingerprint(job.inputs),
        "outputs": fingerprint((job.log, *job.outputs)),
    }


def archive_files(paths, recovery):
    present = [path for path in paths if path.exists()]
    if not present:
        return
    folder = recovery / uuid.uuid4().hex
    folder.mkdir(parents=True)
    for index, path in enumerate(present):
        shutil.move(str(path), str(folder / f"{index}-{path.name}.bak"))
    print(f"Preserved previous or failed files in {folder}")


def run_job(job, *, cwd, recovery, overwrite=False, reuse_legacy=False):
    """Return 'ran' or 'reused'. A failed child never produces a receipt."""
    fingerprint(job.inputs)
    related = (job.log, job.receipt, *job.outputs)
    existing = any(path.exists() for path in related)
    if existing and not overwrite:
        try:
            check_result(job, job.log)
            if job.receipt.is_file():
                record = json.loads(job.receipt.read_text(encoding="utf-8"))
                if record != completion_record(job):
                    raise ValueError("Completion record no longer matches inputs or outputs")
            elif reuse_legacy:
                print(f"WARNING: reusing unverified legacy result: {job.log}")
            else:
                raise ValueError("Legacy output has no completion record")
        except (OSError, ValueError, EOFError) as exc:
            raise RuntimeError(
                f"Cannot safely reuse {job.log}: {exc}. Existing files preserved. "
                "Use --reuse-legacy for complete legacy results, an overwrite "
                "option to archive and rerun, or a fresh --output-root."
            ) from exc
        print(f"Reusing {job.log}")
        return "reused"

    # Explicit overwrite preserves previous artifacts before starting a new job.
    if existing:
        archive_files(related, recovery)
    before = fingerprint(job.inputs)
    for path in (job.log, *job.outputs):
        path.parent.mkdir(parents=True, exist_ok=True)
    pending = job.log.with_name(f".{job.log.name}.{uuid.uuid4().hex}.pending")
    temp_receipt = job.receipt.with_name(f".{job.receipt.name}.{uuid.uuid4().hex}.pending")
    try:
        print("Running:", subprocess.list2cmdline(job.command), flush=True)
        with pending.open("w", encoding="utf-8") as handle:
            subprocess.run(
                job.command, cwd=cwd, stdout=handle, stderr=subprocess.STDOUT, check=True
            )
        check_result(job, pending)
        if fingerprint(job.inputs) != before:
            raise RuntimeError("Inputs changed during execution")
        pending.replace(job.log)
        record = completion_record(job)
        if record["inputs"] != before:
            raise RuntimeError("Inputs changed during finalization")
        temp_receipt.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        temp_receipt.replace(job.receipt)
    except BaseException:
        archive_files((pending, temp_receipt, *related), recovery)
        raise
    return "ran"


@contextmanager
def output_lock(root):
    """Prevent simultaneous launchers from writing to the same output root."""
    root.mkdir(parents=True, exist_ok=True)
    lock = root / ".cycnn_launcher_lock"
    try:
        lock.mkdir()
    except FileExistsError as exc:
        raise RuntimeError(
            f"Launcher lock exists: {lock}. If the previous process crashed, "
            "verify it is stopped before removing the empty lock directory."
        ) from exc
    try:
        yield
    finally:
        lock.rmdir()


def load_scenarios(path):
    scenarios = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(scenarios, dict) or not scenarios:
        raise ValueError("Scenario configuration must be a nonempty object")
    names = set()
    for train, tests in scenarios.items():
        if (not isinstance(tests, list) or not tests
                or not all(isinstance(test, str) for test in tests)
                or len(set(tests)) != len(tests)):
            raise ValueError(f"Invalid or duplicate test scenarios for {train}")
        names.update((train, *tests))
    safe = {}
    for name in names:
        if not isinstance(name, str) or not name or Path(name).is_absolute():
            raise ValueError(f"Invalid scenario path: {name!r}")
        parts = name.split("/")
        if any(part in ("", ".", "..") or "\\" in part or ":" in part for part in parts):
            raise ValueError(f"Invalid scenario path: {name!r}")
        key = name.replace("/", "_")
        if key in safe and safe[key] != name:
            raise ValueError(f"Scenario output-name collision: {name}")
        safe[key] = name
    return scenarios


def cli_path(path, cwd):
    try:
        return "./" + path.relative_to(cwd).as_posix()
    except ValueError:
        return str(path)


def scenario_jobs(spec, scenarios, data_root, output_root, cwd):
    """Build the same model/transform/scenario matrix and output naming as V1."""
    source = tuple(cwd / name for name in (
        "main.py", "data.py", "custom_loader.py", "image_transforms.py",
        "utils.py", "polar_cache.py", "evaluation_integrity.py", "experiment_runner.py",
    )) + tuple(cwd / "models" / name for name in (
        "getmodel.py", "vgg.py", "resnet.py", "cyvgg.py", "cyresnet.py", "cyconvlayer.py",
    ))
    # Bind local runs to the scenario configuration, dependency declaration and
    # source metadata as well as dataset/checkpoint file metadata.
    source += (
        cwd / f"train_test_scenarios_{spec.name}.json",
        cwd / "requirements.txt",
    )
    save_dir = output_root / "saves" / spec.name
    logs = output_root / "logs" / f"json_{spec.name}"
    for model in MODELS:
        for polar in POLARS:
            for train, tests in scenarios.items():
                train_dir = data_root / train
                train_safe = train.replace("/", "_")
                stem = f"{spec.dataset_arg}-{model}-{polar}_{train_safe}"
                checkpoint = save_dir / f"{stem}.pt"
                common = (
                    sys.executable, "main.py", f"--model={model}",
                    f"--dataset={spec.dataset_arg}", f"--polar-transform={polar}",
                    f"--data-dir={cli_path(train_dir, cwd)}",
                )
                train_job = Job(
                    common + (
                        "--train", f"--model-save-path={cli_path(checkpoint, cwd)}",
                        f"--output-dir={cli_path(logs / 'confusion_matrices' / train_safe, cwd)}",
                    ),
                    logs / "train" / f"{stem}_train.txt", (checkpoint,),
                    source + tuple(train_dir / name for name in spec.files), "Training Done!",
                )
                test_jobs = []
                for test in tests:
                    test_dir = data_root / test
                    test_safe = test.replace("/", "_")
                    case = f"{train_safe}_test_on_{test_safe}"
                    cm_dir = logs / "confusion_matrices" / stem / case
                    test_jobs.append(Job(
                        common + (
                            "--test", f"--test-data-dir={cli_path(test_dir, cwd)}",
                            f"--output-dir={cli_path(cm_dir, cwd)}",
                            f"--model-path={cli_path(checkpoint, cwd)}",
                            "--use-prerotated-test-set",
                        ),
                        logs / "test" / stem / f"{stem}_test_on_{test_safe}.txt",
                        (cm_dir / "confusion_matrix.npy", cm_dir / "confusion_matrix.png"),
                        source + (checkpoint,) + tuple(test_dir / name for name in spec.files),
                        "Confusion Matrix saved as:", spec.classes,
                    ))
                yield train_job, test_jobs


def launch(name, argv=None):
    spec = SPECS[name]
    cwd = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=f"Execute {name} rotation scenarios")
    parser.add_argument("--data-root", type=Path, default=cwd / "data" / spec.data_dir)
    parser.add_argument("--output-root", type=Path, default=cwd)
    parser.add_argument("--reuse-legacy", action="store_true",
                        help="Allow verified counts/completion markers from unverified legacy runs")
    parser.add_argument("--overwrite-models", action="store_true",
                        help="Archive and rerun training and its dependent tests")
    parser.add_argument("--overwrite-logs", action="store_true",
                        help="Archive and rerun test jobs")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print planned training/test counts without executing or checking files")
    args = parser.parse_args(argv)
    data_root = args.data_root.resolve()
    output_root = args.output_root.resolve()
    scenarios = load_scenarios(cwd / f"train_test_scenarios_{name}.json")
    jobs = list(scenario_jobs(spec, scenarios, data_root, output_root, cwd))
    print(
        f"{name}: {len(jobs)} training jobs, "
        f"{sum(len(tests) for _, tests in jobs)} test jobs"
    )
    if args.dry_run:
        print(f"Data: {data_root}\nOutput: {output_root}")
        return 0

    # Preflight the complete plan before changing any experiment files.
    dataset_names = set(scenarios)
    for tests in scenarios.values():
        dataset_names.update(tests)
    missing = [
        str(data_root / scenario / file)
        for scenario in sorted(dataset_names) for file in spec.files
        if not (data_root / scenario / file).is_file()
        or (data_root / scenario / file).stat().st_size == 0
    ]
    if missing:
        print(f"Missing or empty dataset files ({len(missing)}):", file=sys.stderr)
        print("\n".join(missing), file=sys.stderr)
        return 1

    recovery = output_root / ".cycnn_recovery"
    results = {"ran": 0, "reused": 0}
    try:
        with output_lock(output_root):
            for train_job, test_jobs in jobs:
                outcome = run_job(
                    train_job, cwd=cwd, recovery=recovery,
                    overwrite=args.overwrite_models, reuse_legacy=args.reuse_legacy,
                )
                results[outcome] += 1
                for test_job in test_jobs:
                    # Any newly trained model invalidates previous tests. Do not
                    # silently reuse legacy results associated with the old model.
                    outcome_test = run_job(
                        test_job, cwd=cwd, recovery=recovery,
                        overwrite=args.overwrite_logs or args.overwrite_models,
                        reuse_legacy=args.reuse_legacy and outcome == "reused",
                    )
                    results[outcome_test] += 1
    except (OSError, ValueError, EOFError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"Experiment stopped: {exc}", file=sys.stderr)
        print(f"Completed during this invocation: {results}", file=sys.stderr)
        return 1
    print(f"All planned jobs complete. {results}")
    return 0

"""Isolated synthetic CUDA training-step benchmark for CyCNN backends."""
import argparse
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

SCHEMA = 1
MODELS = ("cyresnet56", "cyresnet110", "cyvgg19")
MODES = {
    "legacy-fp32": ("legacy", False, False),
    "torch-fp32": ("torch", False, False),
    "torch-bf16": ("torch", True, False),
    "torch-bf16-cl": ("torch", True, True),
}
MIB = 1024**2


def make_plan(models, batches, modes, repeats, seed, warmup, steps):
    """Same model initialization and input seed for paired repeats."""
    if (not models or not batches or not modes
            or len(set(models)) != len(models)
            or len(set(batches)) != len(batches)
            or len(set(modes)) != len(modes)
            or not set(models) <= set(MODELS)
            or not set(modes) <= MODES.keys()
            or min(batches) < 2 or min(repeats, warmup, steps) < 1
            or not 0 <= seed <= 2**32-repeats):
        raise ValueError("Invalid benchmark plan (unique selections, positive counts and seed required)")
    jobs = [
        dict(model=model, batch=batch, mode=mode, repeat=i+1,
             seed=seed+i, warmup=warmup, steps=steps)
        for i, model, batch, mode in itertools.product(range(repeats), models, batches, modes)
    ]
    # Reproducible interleaving reduces systematic order/temperature bias.
    random.Random(seed).shuffle(jobs)
    return jobs


def quantile(values, q):
    if not values or not 0 <= q <= 1:
        raise ValueError("Invalid quantile input")
    xs = sorted(values)
    index = (len(xs)-1)*q
    i = int(index)
    return xs[i] + (xs[min(i+1, len(xs)-1)]-xs[i])*(index-i)


def stats(values, batch):
    if not values or any(not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError("Invalid timing samples")
    med = statistics.median(values)
    return {
        "median_ms": med,
        "p95_ms": quantile(values, .95),
        "samples_per_second": batch*1000/med,
    }


def save_json(path, data):
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    temporary.replace(path)


def case_name(job):
    return f"{job['model']}-b{job['batch']}-{job['mode']}-r{job['repeat']}"


def tensor_hash(items):
    """Fingerprint actual CPU model state and synthetic input before conversion."""
    h = hashlib.sha256()
    for name, tensor in items:
        a = tensor.detach().cpu().contiguous().numpy()
        h.update(json.dumps([name,a.dtype.str,a.shape], separators=(",",":")).encode())
        h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def run_worker(job):
    # Imports and GPU allocations occur only in this fresh process.
    import torch

    backend, bf16, channels_last = MODES[job["mode"]]
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if bf16 and not torch.cuda.is_bf16_supported():
        return {"job":job, "status":"unsupported", "error":"BF16 unavailable"}
    os.environ["CYCNN_CONV_BACKEND"] = backend
    from models.cyconvlayer import CyConv2d
    from models.getmodel import get_model

    torch.set_num_threads(1)
    torch.manual_seed(job["seed"])
    torch.cuda.manual_seed_all(job["seed"])
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    model = get_model(job["model"], "cifar100")
    layers = [m for m in model.modules() if isinstance(m,CyConv2d)]
    if not layers or any(m.backend != backend for m in layers):
        raise RuntimeError("Backend selection mismatch")
    initial_state = tensor_hash(model.state_dict().items())
    generator = torch.Generator(device="cpu").manual_seed(job["seed"])
    x = torch.randn(job["batch"],3,32,32,generator=generator)
    y = torch.randint(0,100,(job["batch"],),generator=generator)
    input_identity = tensor_hash([("input",x),("targets",y)])
    model = model.to(device).train()
    x,y = x.to(device),y.to(device)
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
        x = x.contiguous(memory_format=torch.channels_last)
    opt = torch.optim.SGD(model.parameters(),lr=.001,momentum=.9,weight_decay=1e-5)
    criterion = torch.nn.CrossEntropyLoss()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    def step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda",dtype=torch.bfloat16,enabled=bf16):
            logits = model(x)
            loss = criterion(logits,y)
        loss.backward()
        opt.step()
        return loss

    def finite_check(loss):
        if not math.isfinite(loss.item()):
            raise RuntimeError("Training loss is nonfinite")
        if not all(p.grad is not None and torch.isfinite(p.grad).all().item()
                   and torch.isfinite(p).all().item() for p in model.parameters()):
            raise RuntimeError("Nonfinite parameters or invalid gradients")

    for _ in range(job["warmup"]):
        loss = step()
    torch.cuda.synchronize(device)
    warmup_allocated = torch.cuda.max_memory_allocated(device)
    warmup_reserved = torch.cuda.max_memory_reserved(device)
    warmup_loss = loss.item()
    if not math.isfinite(warmup_loss):
        raise RuntimeError("Warmup loss is nonfinite")
    # Reset peaks after warmup; its allocated buffers remain accounted for.
    torch.cuda.reset_peak_memory_stats(device)
    times, device_times = [], []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(job["steps"]):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        start.record()
        loss = step()
        end.record()
        torch.cuda.synchronize(device)
        times.append((time.perf_counter()-t0)*1000)
        device_times.append(start.elapsed_time(end))
    peak_alloc = torch.cuda.max_memory_allocated(device)
    peak_reserved = torch.cuda.max_memory_reserved(device)
    finite_check(loss)
    return {
        "job":job, "status":"pass",
        "backend":backend, "bf16":bf16, "channels_last":channels_last,
        "environment":{
            "torch":str(torch.__version__), "cuda":str(torch.version.cuda),
            "cudnn":torch.backends.cudnn.version(), "gpu":props.name,
            "capability":list(torch.cuda.get_device_capability(device)),
            "gpu_memory_bytes":props.total_memory, "tf32":False,
            "cudnn_benchmark":False, "cpu_threads":1,
        },
        "initial_state_sha256":initial_state,"input_sha256":input_identity,
        "parameter_count":sum(p.numel() for p in model.parameters()),
        "warmup_loss":warmup_loss, "final_loss":loss.item(),
        "wall_ms":times, "cuda_event_ms":device_times,
        **stats(times,job["batch"]),
        "cuda_median_ms":statistics.median(device_times),
        "warmup_peak_allocated_mib":warmup_allocated/MIB,
        "warmup_peak_reserved_mib":warmup_reserved/MIB,
        "peak_allocated_mib":peak_alloc/MIB,
        "peak_reserved_mib":peak_reserved/MIB,
        "workspace_mib":0 if CyConv2d._workspace is None else CyConv2d._workspace.numel()*4/MIB,
    }


def worker_main(job, path):
    try:
        result = run_worker(job)
    except Exception as exc:
        # Keep a failed case visible; never publish bogus zero timing.
        import traceback
        traceback.print_exc()
        result = {"job":job, "status":"oom" if type(exc).__name__=="OutOfMemoryError" else "failed",
                  "error":f"{type(exc).__name__}: {exc}"}
    save_json(path,result)
    return 0 if result["status"]=="pass" else 1


def validate_result(result, job):
    if not isinstance(result,dict) or result.get("job") != job:
        raise ValueError("Worker result identity mismatch")
    if result.get("status") != "pass":
        if result.get("status") not in {"failed","oom","unsupported","timeout"}:
            raise ValueError("Unknown worker status")
        return
    times = result["wall_ms"]
    cuda_times = result["cuda_event_ms"]
    if len(times)!=job["steps"] or len(cuda_times)!=job["steps"]:
        raise ValueError("Worker sample count mismatch")
    expected = stats(times,job["batch"])
    if any(not math.isfinite(v) or v <= 0 for v in cuda_times):
        raise ValueError("Invalid CUDA timing samples")
    for key,value in expected.items():
        if not math.isclose(result[key],value,rel_tol=1e-12):
            raise ValueError("Invalid timing summary")
    for key in ("initial_state_sha256","input_sha256"):
        if (not isinstance(result.get(key),str) or len(result[key])!=64
                or any(c not in "0123456789abcdef" for c in result[key])):
            raise ValueError("Invalid paired-run digest")
    for key in ("peak_allocated_mib","peak_reserved_mib",
                "warmup_peak_allocated_mib","warmup_peak_reserved_mib","workspace_mib"):
        if not math.isfinite(result[key]) or result[key]<0:
            raise ValueError("Invalid memory evidence")
    if not math.isfinite(result["final_loss"]):
        raise ValueError("Invalid loss evidence")


def run_case(job, out, timeout):
    name = case_name(job)
    result_path = out/f"{name}.json"
    log_path = out/f"{name}.log"
    cp = None
    with log_path.open("w",encoding="utf-8") as log:
        try:
            cp = subprocess.run([sys.executable,str(Path(__file__).resolve()),
                                 "--worker",json.dumps(job),"--result",str(result_path)],
                                stdout=log,stderr=subprocess.STDOUT,timeout=timeout,check=False)
        except subprocess.TimeoutExpired:
            return {"job":job,"status":"timeout","error":f"Worker exceeded {timeout} seconds"}
    try:
        result = json.loads(result_path.read_text(encoding="utf-8"))
        validate_result(result,job)
        if cp.returncode != 0 and result["status"]=="pass":
            raise ValueError("Worker returned success evidence with failing exit status")
        return result
    except (OSError,ValueError,TypeError,KeyError) as exc:
        return {"job":job,"status":"failed","error":f"Worker exit {cp.returncode}: {exc}"}


def summarize(results):
    groups = {}
    identities = {}
    for result in results:
        j = result["job"]
        groups.setdefault((j["model"],j["batch"],j["mode"]),[]).append(result)
        if result["status"]=="pass":
            identities.setdefault((j["model"],j["batch"],j["repeat"]),set()).add(
                (result["initial_state_sha256"],result["input_sha256"]))
    mismatches = [list(k) for k,v in sorted(identities.items()) if len(v)>1]
    rows = []
    for (model,batch,mode),group in sorted(groups.items()):
        ok = [r for r in group if r["status"]=="pass"]
        row = dict(model=model,batch=batch,mode=mode,passed=len(ok),planned=len(group),
                   status="pass" if len(ok)==len(group) else "incomplete")
        if row["status"]=="pass":
            row.update(
                median_ms=statistics.median(r["median_ms"] for r in ok),
                median_repeat_p95_ms=statistics.median(r["p95_ms"] for r in ok),
                peak_allocated_mib=max(r["peak_allocated_mib"] for r in ok),
                peak_reserved_mib=max(r["peak_reserved_mib"] for r in ok),
                workspace_mib=max(r["workspace_mib"] for r in ok),
            )
            row["samples_per_second"] = batch*1000/row["median_ms"]
        rows.append(row)
    references = {(r["model"],r["batch"]):r["median_ms"] for r in rows
                  if r["mode"]=="legacy-fp32" and r["status"]=="pass"}
    for row in rows:
        key = (row["model"],row["batch"])
        if row["status"]=="pass" and key in references and not any(m[:2]==list(key) for m in mismatches):
            row["speedup_vs_legacy"] = references[key]/row["median_ms"]
    return rows,mismatches


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models",nargs="+",choices=MODELS,default=list(MODELS))
    p.add_argument("--batches",nargs="+",type=int,default=[64,128])
    p.add_argument("--modes",nargs="+",choices=list(MODES),default=list(MODES))
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--warmup",type=int,default=3)
    p.add_argument("--steps",type=int,default=8)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--timeout",type=int,default=600,help="Seconds per isolated worker")
    p.add_argument("--out",type=Path)
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--worker",help=argparse.SUPPRESS)
    p.add_argument("--result",type=Path,help=argparse.SUPPRESS)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.worker is not None:
        if args.result is None:
            raise ValueError("Worker result path required")
        return worker_main(json.loads(args.worker),args.result)
    jobs = make_plan(args.models,args.batches,args.modes,args.repeats,args.seed,args.warmup,args.steps)
    if args.dry_run:
        print(json.dumps(jobs,indent=2))
        return 0
    if args.out is None or args.timeout < 1:
        raise ValueError("Provide a new --out directory and positive --timeout")
    out = args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    save_json(out/"plan.json",{"schema":SCHEMA,"jobs":jobs,
              "dataset":"synthetic CIFAR100-shaped 3x32x32, GPU-resident",
              "optimizer":"SGD lr=.001 momentum=.9 weight_decay=1e-5"})
    try:
        smi = subprocess.run(["nvidia-smi"],capture_output=True,text=True,timeout=15,check=False)
        (out/"nvidia-smi.txt").write_text(smi.stdout+smi.stderr,encoding="utf-8")
    except (OSError,subprocess.TimeoutExpired):
        pass
    results = []
    for i,job in enumerate(jobs,1):
        print(f"[{i}/{len(jobs)}] {case_name(job)}",flush=True)
        result = run_case(job,out,args.timeout)
        results.append(result)
        # Persist partial evidence after every case, including failures.
        save_json(out/"runs.json",{"schema":SCHEMA,"runs":results})
        if result["status"]=="pass":
            print(f"  {result['median_ms']:.2f} ms; {result['peak_allocated_mib']:.1f} MiB",flush=True)
        else:
            print(f"  {result['status']}: {result.get('error','')}",flush=True)
    rows,mismatches = summarize(results)
    success = len(results)==len(jobs) and all(r["status"]=="pass" for r in results) and not mismatches
    save_json(out/"summary.json",{"schema":SCHEMA,"rows":rows,"identity_mismatches":mismatches,
              "all_required_pass":success})
    columns = ["model","batch","mode","status","passed","planned","median_ms","median_repeat_p95_ms",
               "samples_per_second","peak_allocated_mib","peak_reserved_mib","workspace_mib","speedup_vs_legacy"]
    with (out/"summary.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Evidence: {out} | complete={success}",flush=True)
    return 0 if success else 1


if __name__=="__main__":
    raise SystemExit(main())

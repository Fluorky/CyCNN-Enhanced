"""Offline CLI train -> checkpoint -> test smoke gate; no research datasets."""
import os
from pathlib import Path
import re
import struct
import subprocess
import sys

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parents[1]


def write_idx(root, train=True):
    rng = np.random.default_rng(123 if train else 456)
    n = 40 if train else 11
    images = rng.integers(0,256,(n,28,28),dtype=np.uint8)
    labels = np.arange(n,dtype=np.uint8)%3
    split = "train" if train else "test"
    (root/f"{split}-images-idx3-ubyte").write_bytes(
        struct.pack(">IIII",2051,n,28,28)+images.tobytes())
    (root/f"{split}-labels-idx1-ubyte").write_bytes(
        struct.pack(">II",2049,n)+labels.tobytes())
    return labels


def run_cli(tmp_path, args, env, name):
    cp = subprocess.run([sys.executable,str(HERE/"main.py"),*args],
                        cwd=tmp_path, env=env, text=True, encoding="utf-8",
                        errors="replace", stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, timeout=300)
    (tmp_path/f"{name}.log").write_text(cp.stdout,encoding="utf-8")
    assert cp.returncode==0,cp.stdout
    return cp.stdout


@pytest.mark.parametrize("backend,gpu,extra", [
    ("torch",False,[]),
    ("legacy",True,[]),
    ("torch",True,[]),
    ("torch",True,["--amp","--channels-last"]),
], ids=["torch-cpu","legacy-cuda","torch-cuda","torch-bf16-cl-cuda"])
def test_offline_train_checkpoint_evaluate(tmp_path,backend,gpu,extra):
    if gpu and not torch.cuda.is_available():
        if os.environ.get("CYCNN_REQUIRE_CUDA")=="1":
            pytest.fail("CUDA required for release smoke gate")
        pytest.skip("CUDA unavailable")
    if "--amp" in extra and not torch.cuda.is_bf16_supported():
        if os.environ.get("CYCNN_REQUIRE_CUDA")=="1":
            pytest.fail("BF16 required for this GPU release gate")
        pytest.skip("BF16 unavailable")
    root = tmp_path/"dataset"
    root.mkdir()
    write_idx(root,True)
    targets = write_idx(root,False)
    env = dict(os.environ,PYTHONUTF8="1",MPLBACKEND="Agg",
               OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
    if not gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    save = tmp_path/"checkpoints"/"model.pt"
    output = tmp_path/"evaluation"
    common = ["--model","cyresnet20","--dataset","mnist-custom",
              "--data-dir",str(root),"--batch-size","8","--num-workers","0",
              "--polar-transform","linearpolar","--seed","42",
              "--cyconv-backend",backend,*extra]
    train = run_cli(tmp_path,common+["--train","--num-epochs","1","--lr","0.001",
                                   "--model-save-path",str(save)],env,"train")
    assert "Training Done!" in train
    expected_device = "cuda:" if gpu else "cpu"
    assert f"Using device:  {expected_device}" in train
    assert re.search(r"Train Loss: [0-9]+\.[0-9]+",train)
    assert re.search(r"Validation loss: [0-9]+\.[0-9]+",train)
    assert save.is_file()
    ckpt = torch.load(save,map_location="cpu",weights_only=True)
    assert ckpt["epoch"]==0 and 0<=ckpt["acc"]<=100
    assert ckpt["state_dict"] and all(
        torch.isfinite(v).all().item() for v in ckpt["state_dict"].values()
    )
    evaluation = run_cli(tmp_path,common+["--test","--model-path",str(save),
                     "--test-data-dir",str(root),"--output-dir",str(output),
                     "--use-prerotated-test-set"],env,"evaluate")
    assert "Model loaded successfully." in evaluation
    match = re.search(r"Test loss: [0-9]+\.[0-9]+, Accuracy: (\d+)/(\d+)",evaluation)
    assert match, evaluation
    cm = np.load(output/"confusion_matrix.npy",allow_pickle=False)
    assert cm.shape==(10,10) and np.issubdtype(cm.dtype,np.integer)
    assert np.all(cm>=0)
    assert cm.sum()==len(targets)==int(match.group(2))
    assert np.trace(cm)==int(match.group(1))
    np.testing.assert_array_equal(cm.sum(axis=1),np.bincount(targets,minlength=10))
    assert (output/"confusion_matrix.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

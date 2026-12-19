"""Real tensor cache tests with a small deterministic CIFAR-like dataset."""
import numpy as np
import pytest
import torch
from PIL import Image
from torchvision import transforms

import image_transforms
import polar_cache


class Dataset:
    def __init__(self):
        self.data = np.random.default_rng(42).integers(0,256,(3,8,8,3),dtype=np.uint8)
        self.targets = [0, 1, 2]
        self.train = True
        self.transform = transforms.Compose([transforms.ToTensor(),
                         transforms.Normalize((.5,.4,.3),(.2,.3,.4))])
        self.target_transform = None

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        return self.transform(Image.fromarray(self.data[i])), self.targets[i]


def build(dataset, path, kind="linearpolar", rebuild=False):
    return polar_cache.build_or_load_polar_cache(dataset,path,kind,workers=0,batch_size=2,rebuild=rebuild)


@pytest.mark.parametrize("kind", ["linearpolar","logpolar"])
def test_cache_exact_matches_online_and_reloads(tmp_path,kind):
    ds = Dataset()
    path = tmp_path/"cache.pt"
    cached = build(ds,path,kind)
    expected = image_transforms.polar_transform(torch.stack([ds[i][0] for i in range(len(ds))]),kind)
    assert torch.equal(cached.tensors[0],expected)
    assert torch.equal(cached.tensors[1],torch.tensor(ds.targets))
    loaded = build(ds,path,kind)
    assert torch.equal(loaded.tensors[0],expected)


@pytest.mark.parametrize("change", ["pixel","label","normalization","transform"])
def test_cache_rejects_stale_identity(tmp_path,change):
    ds = Dataset()
    path = tmp_path/"cache.pt"
    build(ds,path)
    original = path.read_bytes()
    kind = "linearpolar"
    if change == "pixel":
        ds.data[0,0,0,0] ^= 1
    elif change == "label":
        ds.targets[0] = 2
    elif change == "normalization":
        ds.transform = transforms.Compose([transforms.ToTensor(),transforms.Normalize((.4,.4,.3),(.2,.3,.4))])
    else:
        kind = "logpolar"
    with pytest.raises(RuntimeError,match="identity mismatch"):
        build(ds,path,kind)
    assert path.read_bytes() == original
    build(ds,path,kind,rebuild=True)


def test_cache_rejects_corrupted_tensor(tmp_path):
    ds = Dataset()
    path = tmp_path/"cache.pt"
    build(ds,path)
    payload = torch.load(path,weights_only=True)
    payload["images"][0,0,0,0] += 1
    torch.save(payload,path)
    with pytest.raises(RuntimeError,match="content mismatch"):
        build(ds,path)


def test_failed_rebuild_preserves_previous_cache(tmp_path,monkeypatch):
    ds = Dataset()
    path = tmp_path/"cache.pt"
    build(ds,path)
    old = path.read_bytes()
    def fail(_payload,destination):
        from pathlib import Path
        Path(destination).write_bytes(b"partial")
        raise OSError("simulated failure")
    monkeypatch.setattr(polar_cache.torch,"save",fail)
    with pytest.raises(OSError):
        build(ds,path,rebuild=True)
    assert path.read_bytes() == old
    assert list(tmp_path.iterdir()) == [path]

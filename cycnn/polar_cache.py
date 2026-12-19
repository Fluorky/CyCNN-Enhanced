import os
import hashlib
import tempfile
from pathlib import Path

import numpy as np
import torchvision
from PIL import __version__ as pillow_version
from torchvision import transforms
from cache_identity import array_digest, cache_identity

import cv2 as cv
import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset

import image_transforms


CACHE_VERSION = 2


def _identity(dataset, transform_type):
    if transform_type not in ("linearpolar", "logpolar"):
        raise ValueError("Unsupported polar cache transform")
    # Only the deterministic CIFAR preprocessing used by data.py is supported.
    transform = dataset.transform
    if (type(transform) is not transforms.Compose
            or [type(t) for t in transform.transforms] != [transforms.ToTensor, transforms.Normalize]
            or getattr(dataset, "target_transform", None) is not None):
        raise ValueError("Polar cache requires ToTensor followed by Normalize and no target transform")
    metadata = {
        "version": CACHE_VERSION,
        "type": transform_type,
        "dataset": f"{type(dataset).__module__}.{type(dataset).__qualname__}",
        "train": getattr(dataset, "train", None),
        "preprocess": repr(transform),
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "opencv": cv.__version__,
        "numpy": np.__version__,
        "pillow": pillow_version,
        "default_dtype": str(torch.get_default_dtype()),
        "polar_source": hashlib.sha256(Path(image_transforms.__file__).read_bytes()).hexdigest(),
    }
    return cache_identity(dataset.data, dataset.targets, metadata)


def _validate(payload, dataset, identity, transform_type):
    if (not isinstance(payload, dict)
            or payload.get("version") != CACHE_VERSION
            or payload.get("transform_type") != transform_type
            or payload.get("identity") != identity):
        raise RuntimeError("Polar cache identity mismatch. Use --rebuild-polar-cache.")
    images, labels = payload.get("images"), payload.get("labels")
    n, h, w, c = dataset.data.shape
    if (not isinstance(images, torch.Tensor) or not isinstance(labels, torch.Tensor)
            or images.shape != (n, c, h, w) or labels.shape != (n,)
            or images.dtype != torch.float32 or labels.dtype != torch.long
            or images.device.type != "cpu" or labels.device.type != "cpu"
            or not images.is_contiguous() or not labels.is_contiguous()):
        raise RuntimeError("Invalid polar cache tensor contract. Use --rebuild-polar-cache.")
    if not torch.equal(labels, torch.as_tensor(dataset.targets, dtype=torch.long)):
        raise RuntimeError("Polar cache labels mismatch. Use --rebuild-polar-cache.")
    if any(not torch.isfinite(block).all().item() for block in images.split(256)):
        raise RuntimeError("Nonfinite polar cache values. Use --rebuild-polar-cache.")
    if payload.get("image_digest") != array_digest(images.numpy()):
        raise RuntimeError("Polar cache content mismatch. Use --rebuild-polar-cache.")
    return images, labels


class PolarCachedDatasetBuilder(Dataset):
    """
    Apply the existing project polar_transform() during cache creation.
    """

    def __init__(self, dataset, transform_type):
        self.dataset = dataset
        self.transform_type = transform_type

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, label = self.dataset[index]

        # polar_transform expects a batch: [N, C, H, W]
        image = image.unsqueeze(0)

        image = image_transforms.polar_transform(
            image,
            transform_type=self.transform_type
        ).squeeze(0)

        return image.contiguous(), int(label)


def _worker_init_fn(_worker_id):
    # 5950X: parallelism is handled by DataLoader processes.
    # Do not let every worker create its own thread pool.
    cv.setNumThreads(1)
    torch.set_num_threads(1)


def build_or_load_polar_cache(
    dataset,
    cache_path,
    transform_type,
    workers=16,
    batch_size=512,
    rebuild=False,
):
    if workers < 0 or batch_size <= 0:
        raise ValueError("Invalid cache workers or batch size")
    cache_path = os.fspath(cache_path)
    identity = _identity(dataset, transform_type)
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)

    if os.path.exists(cache_path) and not rebuild:
        print(f"Loading polar cache: {cache_path}")
        try:
            payload = torch.load(cache_path, map_location="cpu", weights_only=True)
        except Exception as exc:
            raise RuntimeError("Cannot load polar cache. Use --rebuild-polar-cache.") from exc
        images, labels = _validate(payload, dataset, identity, transform_type)

        size_mib = (
            images.numel() * images.element_size()
            + labels.numel() * labels.element_size()
        ) / 1024**2

        print(
            f"✔️ Polar cache loaded: "
            f"{len(images)} samples "
            f"({size_mib:.1f} MiB in RAM)"
        )

        return TensorDataset(
            images,
            labels
        )

    # ---------------------------------------------------------
    # Build new cache
    # ---------------------------------------------------------

    print(
        f"⚙️ Building {transform_type} polar cache "
        f"for {len(dataset)} samples "
        f"using {workers} CPU workers..."
    )

    wrapped_dataset = PolarCachedDatasetBuilder(
        dataset=dataset,
        transform_type=transform_type
    )

    loader_kwargs = {
        "dataset": wrapped_dataset,
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": workers,
        "pin_memory": False,
        "drop_last": False,
    }

    if workers > 0:
        loader_kwargs["prefetch_factor"] = 2
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["worker_init_fn"] = _worker_init_fn

    loader = DataLoader(
        **loader_kwargs
    )

    image_chunks = []
    label_chunks = []

    for batch_idx, (images, labels) in enumerate(loader):
        image_chunks.append(
            images.contiguous()
        )

        label_chunks.append(
            labels.to(
                dtype=torch.long
            ).contiguous()
        )

        if (
            batch_idx == 0
            or (batch_idx + 1) % 20 == 0
        ):
            done = min(
                (batch_idx + 1) * batch_size,
                len(dataset)
            )

            print(
                f"   cache progress: "
                f"{done}/{len(dataset)}"
            )

    images = torch.cat(
        image_chunks,
        dim=0
    )

    labels = torch.cat(
        label_chunks,
        dim=0
    )

    if _identity(dataset, transform_type) != identity:
        raise RuntimeError("Polar cache source changed during construction")
    payload = {
        "version": CACHE_VERSION,
        "transform_type": transform_type,
        "identity": identity,
        "images": images,
        "labels": labels,
        "image_digest": array_digest(images.numpy()),
    }
    _validate(payload, dataset, identity, transform_type)

    # Unique sibling file: a failed build or concurrent writer cannot
    # truncate the previously verified cache.
    with tempfile.NamedTemporaryFile(
        dir=os.path.dirname(cache_path) or ".", prefix=os.path.basename(cache_path) + ".",
        suffix=".tmp", delete=False
    ) as temporary:
        temporary_path = temporary.name
    try:
        torch.save(payload, temporary_path)
        os.replace(temporary_path, cache_path)
    finally:
        if os.path.exists(temporary_path):
            os.unlink(temporary_path)

    file_size_mib = (
        os.path.getsize(cache_path)
        / 1024**2
    )

    print(
        f"✔️ Polar cache saved: "
        f"{cache_path} "
        f"({file_size_mib:.1f} MiB)"
    )

    return TensorDataset(
        images,
        labels
    )
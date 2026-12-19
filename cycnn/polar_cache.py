import os

import cv2 as cv
import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset

import image_transforms


CACHE_VERSION = 1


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
    os.makedirs(
        os.path.dirname(cache_path),
        exist_ok=True
    )

    # ---------------------------------------------------------
    # Load existing cache
    # ---------------------------------------------------------

    if os.path.exists(cache_path) and not rebuild:
        print(f"⚡ Loading polar cache: {cache_path}")

        payload = torch.load(
            cache_path,
            map_location="cpu",
            weights_only=False
        )

        if payload.get("version") != CACHE_VERSION:
            raise RuntimeError(
                "Polar cache version mismatch. "
                "Use --rebuild-polar-cache."
            )

        if payload.get("transform_type") != transform_type:
            raise RuntimeError(
                "Polar cache transform mismatch. "
                "Use --rebuild-polar-cache."
            )

        images = payload["images"]
        labels = payload["labels"]

        if len(images) != len(dataset):
            raise RuntimeError(
                f"Polar cache size mismatch: "
                f"{len(images)} != {len(dataset)}. "
                "Use --rebuild-polar-cache."
            )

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

    payload = {
        "version": CACHE_VERSION,
        "transform_type": transform_type,
        "images": images,
        "labels": labels,
    }

    temporary_path = (
        cache_path + ".tmp"
    )

    torch.save(
        payload,
        temporary_path
    )

    os.replace(
        temporary_path,
        cache_path
    )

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
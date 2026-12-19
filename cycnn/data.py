import os

import torch
import torchvision
import torchvision.transforms as transforms

from custom_loader import CustomIDXDataset, CustomNPYDataset
from polar_cache import CACHE_VERSION, build_or_load_polar_cache


def load_mnist_data(data_dir='./data'):
    train_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_set = torchvision.datasets.MNIST(
        root=data_dir,
        train=True,
        download=True,
        transform=train_transform
    )

    test_set = torchvision.datasets.MNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=test_transform
    )

    return train_set, test_set


def load_cifar10_data(data_dir='./data'):
    train_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            (0.4914, 0.4822, 0.4465),
            (0.2470, 0.2435, 0.2616)
        )
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            (0.4914, 0.4822, 0.4465),
            (0.2470, 0.2435, 0.2616)
        )
    ])

    train_set = torchvision.datasets.CIFAR10(
        root=data_dir,
        train=True,
        download=True,
        transform=train_transform
    )

    test_set = torchvision.datasets.CIFAR10(
        root=data_dir,
        train=False,
        download=True,
        transform=test_transform
    )

    return train_set, test_set


def load_custom_mnist_data(data_dir='./data'):
    train_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_set = CustomIDXDataset(
        images_path=os.path.join(data_dir, 'train-images-idx3-ubyte'),
        labels_path=os.path.join(data_dir, 'train-labels-idx1-ubyte'),
        transform=train_transform
    )

    test_set = CustomIDXDataset(
        images_path=os.path.join(data_dir, 'test-images-idx3-ubyte'),
        labels_path=os.path.join(data_dir, 'test-labels-idx1-ubyte'),
        transform=test_transform
    )

    return train_set, test_set


def load_custom_GTSRB_data(data_dir='./data'):
    train_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_set = CustomIDXDataset(
        images_path=os.path.join(data_dir, 'train-images-idx3-ubyte'),
        labels_path=os.path.join(data_dir, 'train-labels-idx1-ubyte'),
        transform=train_transform
    )

    test_set = CustomIDXDataset(
        images_path=os.path.join(data_dir, 'test-images-idx3-ubyte'),
        labels_path=os.path.join(data_dir, 'test-labels-idx1-ubyte'),
        transform=test_transform
    )

    return train_set, test_set


def load_LEGO_data(data_dir='./data'):
    train_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_set = CustomIDXDataset(
        images_path=os.path.join(data_dir, 'train-images-idx3-ubyte'),
        labels_path=os.path.join(data_dir, 'train-labels-idx1-ubyte'),
        transform=train_transform
    )

    test_set = CustomIDXDataset(
        images_path=os.path.join(data_dir, 'test-images-idx3-ubyte'),
        labels_path=os.path.join(data_dir, 'test-labels-idx1-ubyte'),
        transform=test_transform
    )

    return train_set, test_set


def load_cifar100_data(data_dir='./data'):
    normalize_mean = (0.5071, 0.4867, 0.4408)
    normalize_std = (0.2675, 0.2565, 0.2761)

    train_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(normalize_mean, normalize_std)
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(normalize_mean, normalize_std)
    ])

    train_set = torchvision.datasets.CIFAR100(
        root=data_dir,
        train=True,
        download=True,
        transform=train_transform
    )

    test_set = torchvision.datasets.CIFAR100(
        root=data_dir,
        train=False,
        download=True,
        transform=test_transform
    )

    return train_set, test_set


def load_svhn_data(data_dir='./data'):
    normalize_mean = (0.4378, 0.4439, 0.4729)
    normalize_std = (0.1980, 0.2011, 0.1971)

    train_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(normalize_mean, normalize_std)
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(normalize_mean, normalize_std)
    ])

    train_set = torchvision.datasets.SVHN(
        root=data_dir,
        split='train',
        transform=train_transform,
        download=True
    )

    test_set = torchvision.datasets.SVHN(
        root=data_dir,
        split='test',
        transform=test_transform,
        download=True
    )

    return train_set, test_set


def load_custom_GTSRB_RGB_data(data_dir='./data'):
    normalize_mean = (0.3403, 0.3121, 0.3214)
    normalize_std = (0.2724, 0.2608, 0.2669)

    transform = transforms.Compose([
        transforms.Normalize(normalize_mean, normalize_std)
    ])

    train_set = CustomNPYDataset(
        images_path=os.path.join(data_dir, 'train_images.npy'),
        labels_path=os.path.join(data_dir, 'train_labels.npy'),
        transform=transform
    )

    test_set = CustomNPYDataset(
        images_path=os.path.join(data_dir, 'test_images.npy'),
        labels_path=os.path.join(data_dir, 'test_labels.npy'),
        transform=transform
    )

    return train_set, test_set


def load_data(
    dataset='cifar10',
    data_dir='./data',
    batch_size=128,
    num_workers=8,
    prefetch_factor=2,
    seed=42,
    polar_transform=None,
    cache_polar=False,
    cache_workers=16,
    cache_batch_size=512,
    rebuild_polar_cache=False
):
    if dataset == 'cifar10':
        train_set, test_set = load_cifar10_data(data_dir=data_dir)
    elif dataset == 'mnist':
        train_set, test_set = load_mnist_data(data_dir=data_dir)
    elif dataset == 'mnist-custom':
        train_set, test_set = load_custom_mnist_data(data_dir=data_dir)
    elif dataset == 'GTSRB-custom':
        train_set, test_set = load_custom_GTSRB_data(data_dir=data_dir)
    elif dataset == 'GTSRB-RGB-custom':
        train_set, test_set = load_custom_GTSRB_RGB_data(data_dir=data_dir)
    elif dataset == 'LEGO':
        train_set, test_set = load_LEGO_data(data_dir=data_dir)
    elif dataset == 'cifar100':
        train_set, test_set = load_cifar100_data(data_dir=data_dir)
    elif dataset == 'svhn':
        train_set, test_set = load_svhn_data(data_dir=data_dir)
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    # Cache only deterministic CIFAR preprocessing for now.
    # MNIST/SVHN are resized in main.py before polar mapping, so caching them
    # here would change the current preprocessing order.
    if cache_polar:
        if polar_transform not in ('linearpolar', 'logpolar'):
            raise ValueError(
                "--cache-polar requires --polar-transform "
                "linearpolar or logpolar"
            )

        if dataset not in ('cifar10', 'cifar100'):
            raise ValueError(
                "--cache-polar currently supports cifar10/cifar100 only"
            )

        cache_path = os.path.join(
            data_dir,
            '.cycnn_cache',
            f'{dataset}_{polar_transform}_train_v{CACHE_VERSION}.pt'
        )

        train_set = build_or_load_polar_cache(
            dataset=train_set,
            cache_path=cache_path,
            transform_type=polar_transform,
            workers=cache_workers,
            batch_size=cache_batch_size,
            rebuild=rebuild_polar_cache
        )

    validation_size = len(train_set) // 10
    train_size = len(train_set) - validation_size

    split_generator = torch.Generator()
    split_generator.manual_seed(seed)

    train_set, validation_set = torch.utils.data.random_split(
        train_set,
        [train_size, validation_size],
        generator=split_generator
    )

    common_kwargs = {
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
    }

    if num_workers > 0:
        common_kwargs["persistent_workers"] = True
        common_kwargs["prefetch_factor"] = prefetch_factor

    train_generator = torch.Generator()
    train_generator.manual_seed(seed)

    train_loader = torch.utils.data.DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        generator=train_generator,
        **common_kwargs
    )

    validation_loader = torch.utils.data.DataLoader(
        validation_set,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        **common_kwargs
    )

    test_loader = torch.utils.data.DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        **common_kwargs
    )

    return train_loader, validation_loader, test_loader

import torch
import torch.nn as nn
import torch.nn.functional as F

import torch.autograd as autograd

import torchvision
import torchvision.transforms as transforms

import cv2 as cv
import numpy as np

import sys, os, argparse, time, random

from models.getmodel import get_model

from PIL import Image

from data import load_data

import utils, image_transforms

import pickle

from evaluation_integrity import checked_confusion_matrix
from cycnn_version import __version__
import matplotlib.pyplot as plt
import seaborn as sns

torch.backends.cudnn.benchmark = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cuda.matmul.allow_tf32 = True

def plot_confusion_matrix(cm, classes, save_path):
    """ Plot and save the confusion matrix as an image """
    plt.figure(figsize=(max(10, len(classes) // 2), max(8, len(classes) // 2)))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def save_confusion_matrix(cm, train_set, test_set, output_dir):
    cm_path = os.path.join(output_dir, f"confusion_matrix_{train_set}_test_on_{test_set}.npy")
    np.save(cm_path, cm)

    num_classes = cm.shape[0]
    class_labels = list(range(num_classes))

    plot_confusion_matrix(cm, classes=class_labels, save_path=cm_path.replace('.npy', '.png'))
    print(f"Confusion Matrix saved as: {cm_path} and {cm_path.replace('.npy', '.png')}")


def train(model, device, optimizer, criterion, train_loader, epoch, args):
    model.train()
    # train_loss = 0
    loss_sum = torch.zeros((), device=device)
    for batch_idx, (images, labels) in enumerate(train_loader):

        """Resize images to fit into the model"""
        if args['dataset'] in ['mnist', 'mnist-custom', 'svhn']:  
            images = image_transforms.resize_images(images, 32, 32)

        """Apply image transforms"""
        if args['augmentation'] is not None and 'scale' in args['augmentation']:
            images = image_transforms.random_scale(images)
        if args['augmentation'] is not None and 'rot' in args['augmentation']:
            images = image_transforms.random_rotate(images)
        if args['augmentation'] is not None and 'trans' in args['augmentation']:
            images = image_transforms.random_translate(images)

        """Apply polar mapping"""
        if (
            args['polar_transform'] is not None
            and not args.get('cache_polar', False)
        ):
            images = image_transforms.polar_transform(
                images,
                transform_type=args['polar_transform']
            )

        # images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        # images = images.contiguous(memory_format=torch.contiguous_format)

        images = images.to(
            device,
            non_blocking=True
        )

        labels = labels.to(
            device,
            non_blocking=True
        )

        if args.get("channels_last", False):
            images = images.contiguous(
                memory_format=torch.channels_last
            )
        else:
            images = images.contiguous(
                memory_format=torch.contiguous_format
            )

        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=(
                args.get("amp", False)
                and device.type == "cuda"
                and args["cyconv_backend"] == "torch"
            )
        ):
            result = model(images)

            if args['model'] == 'hnet':
                result = result.sum(dim=(2, 3))

            loss = criterion(result, labels)
        # result = model(images)

        # if args['model'] == 'hnet':
        #     result = result.sum(dim=(2, 3))

        # loss = criterion(result, labels)

        loss_sum += loss.detach() 

        # backward
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    # """Print training summary"""
    train_loss = (loss_sum / len(train_loader)).item()
    print('[Epoch {}] Train Loss: {:.6f}'.format(epoch, train_loss))
    return train_loss


def validate(model, device, criterion, test_loader, epoch, args):
    model.eval()
    # validation_loss, correct, num_data = 0, 0, 0
    val_loss_sum = torch.zeros((), device=device)
    correct = torch.zeros((), device=device, dtype=torch.long)
    num_data = 0

    with torch.inference_mode():
        for batch_idx, (images, labels) in enumerate(test_loader):

            if args['dataset'] == 'svhn':
                labels[labels == 9] = 6

            """Resize images to fit into the model"""
            if args['dataset'] in ['mnist', 'mnist-custom', 'svhn']:  
                images = image_transforms.resize_images(images, 32, 32)

            """Apply image transforms"""
            if args['augmentation'] is not None and 'scale' in args['augmentation']:
                images = image_transforms.random_scale(images)
            if args['augmentation'] is not None and 'rot' in args['augmentation']:
                images = image_transforms.random_rotate(images)
            if args['augmentation'] is not None and 'trans' in args['augmentation']:
                images = image_transforms.random_translate(images)

            """Apply polar transforms"""
            if (
                args['polar_transform'] is not None
                and not args.get('cache_polar', False)
            ):
                images = image_transforms.polar_transform(
                    images,
                    transform_type=args['polar_transform']
                )

            # images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            # images = images.contiguous(memory_format=torch.contiguous_format)

            images = images.to(
                device,
                non_blocking=True
            )

            labels = labels.to(
                device,
                non_blocking=True
            )

            if args.get("channels_last", False):
                images = images.contiguous(
                    memory_format=torch.channels_last
                )
            else:
                images = images.contiguous(
                    memory_format=torch.contiguous_format
                )

            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=(
                    args.get("amp", False)
                    and device.type == "cuda"
                    and args["cyconv_backend"] == "torch"
                )
            ):
                result = model(images)

                if args['model'] == 'hnet':
                    result = result.sum(dim=(2, 3))

                loss = criterion(result, labels)
            # result = model(images)

            # if args['model'] == 'hnet':
            #     result = result.sum(dim=(2, 3))

            # loss = criterion(result, labels)

            val_loss_sum += loss.detach()
            pred = result.argmax(dim=1)
            correct += (pred == labels).sum()
            num_data += labels.size(0)

    validation_loss = (val_loss_sum / len(test_loader)).item()
    accuracy = (correct.float() * 100.0 / num_data).item()

    print('[Epoch {}] Validation loss: {:.4f}, Accuracy: {}/{} ({:.2f}%)'.format(
        epoch, validation_loss, int(correct.item()), num_data, accuracy))

    return validation_loss, accuracy


def test(model, device, criterion, test_loader, args, output_dir):
    model.eval()
    test_loss_sum = torch.zeros((), device=device)
    correct = torch.zeros((), device=device, dtype=torch.long)
    num_data = 0
    all_preds, all_labels = [], []
    num_classes = None
    with torch.inference_mode():
        for batch_idx, (images, labels) in enumerate(test_loader):

            if args['dataset'] == 'svhn':
                labels[labels == 9] = 6

            """Resize images to fit into the model"""
            if args['dataset'] in ['mnist', 'mnist-custom', 'svhn']:  
                images = image_transforms.resize_images(images, 32, 32)

            if not args.get('use_prerotated_test_set', False):
                if batch_idx == 0:
                    print("Applying random rotation to test images.")
                images = image_transforms.random_rotate(images)

            """Apply polar transforms"""
            if args['polar_transform'] is not None:
                images = image_transforms.polar_transform(images, transform_type=args['polar_transform'])

            # images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            # images = images.contiguous(memory_format=torch.contiguous_format)

            images = images.to(
                device,
                non_blocking=True
            )

            labels = labels.to(
                device,
                non_blocking=True
            )

            if args.get("channels_last", False):
                images = images.contiguous(
                    memory_format=torch.channels_last
                )
            else:
                images = images.contiguous(
                    memory_format=torch.contiguous_format
                )
            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=(
                    args.get("amp", False)
                    and device.type == "cuda"
                    and args["cyconv_backend"] == "torch"
                )
            ):
                logits = model(images)
                if logits.ndim != 2 or logits.shape[1] == 0:
                    raise ValueError("Expected nonempty [batch, classes] logits")
                if num_classes is not None and logits.shape[1] != num_classes:
                    raise ValueError("Model class count changed between test batches")
                num_classes = logits.shape[1]
                loss = criterion(logits, labels)

            test_loss_sum += loss.detach()
            pred = logits.argmax(dim=1)
            correct += (pred == labels).sum()
            num_data += labels.size(0)

            all_labels.extend(labels.detach().cpu().numpy())
            all_preds.extend(pred.detach().cpu().numpy())

    if num_data == 0 or num_classes is None:
        raise ValueError("Cannot evaluate an empty test set")
    test_loss = (test_loss_sum / len(test_loader)).item()
    accuracy = (correct.float() * 100.0 / num_data).item()

    print('Test loss: {:.4f}, Accuracy: {}/{} ({:.2f}%)'.format(
        test_loss, int(correct.item()), num_data, accuracy))

    cm = checked_confusion_matrix(
        all_labels, all_preds, num_classes, total=num_data, correct=int(correct.item())
    )
    os.makedirs(output_dir, exist_ok=True)
    cm_file = os.path.join(output_dir, 'confusion_matrix.npy')
    np.save(cm_file, cm)
    plot_confusion_matrix(cm, classes=list(range(num_classes)), save_path=cm_file.replace('.npy', '.png'))
    print(f"Confusion Matrix saved as: {cm_file} and {cm_file.replace('.npy', '.png')}")

    return test_loss, accuracy


def main():

    ###################################################################
    ## argument
    ###################################################################

    parser = argparse.ArgumentParser(description='CyCNN-Enhanced')
    parser.add_argument('--version', action='version', version=__version__)

    parser.add_argument('--model', type=str, default='resnet20', help='Model to train.')
    parser.add_argument('--model-path', type=str, default=None, help='Path to the trained model file.')
    parser.add_argument('--train', action='store_true', help='If used, run the script with training mode.')
    parser.add_argument('--test', action='store_true', help='If used, run the script with test mode.')
    parser.add_argument('--polar-transform', choices=['linearpolar', 'logpolar'], default=None, help='Polar transformation. Should be one of linearpolar/logpolar.')
    parser.add_argument('--augmentation', type=str, default=None, help='Training data augmentation. Should be one of rot/trans/rottrans.')
    parser.add_argument('--data-dir', type=str, default='./data', help='Directory path to save datasets.')
    parser.add_argument('--batch-size', type=int, default=128, help='Batch size used in training.')
    parser.add_argument('--num-epochs', type=int, default=9999999, help='Number of maximum epochs.')
    parser.add_argument('--lr', type=float, default=0.05, help='learning rate.')
    parser.add_argument('--dataset', type=str, default='cifar10', help='Dataset. Should be one of mnist/svhn/cifar10/cifar100')
    parser.add_argument('--redirect', action='store_true', help='If used, redirect stdout to log file in logs/ .')
    parser.add_argument('--early-stop-epochs', type=float, default=15, help='Epochs to wait until early stopping.')
    parser.add_argument('--test-while-training', action='store_true', help='If used with --train, run tests at every training epoch.')
    parser.add_argument('--test-data-dir', type=str, default=None, help='Optional directory for test data.')
    parser.add_argument('--model-save-path', type=str, default=None, help='Path to save the trained model.')
    parser.add_argument('--output-dir', type=str, help='Output directory for confusion matrices.')
    parser.add_argument('--use-prerotated-test-set', action='store_true', help='If set, disables test-time random rotation.')

    parser.add_argument(
        "--channels-last",
        action="store_true",
        help="Use channels_last memory format for torch CyConv backend."
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        help="Use BF16 automatic mixed precision on CUDA."
    )

    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--cache-polar",
        action="store_true",
        help="Cache deterministic polar-transformed CIFAR train/validation data."
    )
    parser.add_argument(
        "--rebuild-polar-cache",
        action="store_true",
        help="Force rebuilding the cached polar dataset."
    )
    parser.add_argument(
        "--cache-workers",
        type=int,
        default=16,
        help="CPU workers used to build the polar cache."
    )
    parser.add_argument(
        "--cache-batch-size",
        type=int,
        default=512,
        help="Batch size used while building the polar cache."
    )

    parser.add_argument(
        "--cyconv-backend",
        choices=["legacy", "torch"],
        default="legacy",
        help="CyConv2d implementation: legacy CUDA or PyTorch/cuDNN."
    )

    parser.add_argument(
        "--compile",
        action="store_true",
        help="Compile the model with torch.compile."
    )

    parser.add_argument(
        "--compile-mode",
        choices=["default", "reduce-overhead", "max-autotune"],
        default="reduce-overhead"
    )


    args = vars(parser.parse_args())

    if args["cache_polar"] and args["augmentation"] is not None:
        parser.error(
            "--cache-polar cannot currently be combined with random "
            "augmentation because the existing order is augmentation -> polar."
        )

    if args["cache_polar"] and args["dataset"] not in ["cifar10", "cifar100"]:
        parser.error(
            "--cache-polar currently supports cifar10/cifar100 only."
        )


    if (
        args["channels_last"]
        and args["cyconv_backend"] != "torch"
    ):
        parser.error(
            "--channels-last is currently supported only "
            "with --cyconv-backend torch"
        )

    # Seed model initialization and Python/NumPy RNGs as well as the DataLoader.
    random.seed(args["seed"])
    np.random.seed(args["seed"])
    torch.manual_seed(args["seed"])

    if torch.cuda.is_available():
        torch.cuda.manual_seed(args["seed"])
        torch.cuda.manual_seed_all(args["seed"])

    os.environ["CYCNN_CONV_BACKEND"] = args["cyconv_backend"]


    fname =  utils.generate_fname(args['dataset'], args['model'], args['polar_transform'], args['augmentation'])

    if (
        args["model"].startswith("cy")
        and args["cyconv_backend"] != "legacy"
    ):
        fname += f"_{args['cyconv_backend']}"

    print('configuration: ', args)

    if args['redirect']:
        sys.stdout = open('logs/' + fname + '.txt', 'w')
        print('configuration: ', args)

    if torch.cuda.is_available():
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    else:
        device = torch.device("cpu")
    print('Using device: ', device)
    print('{} devices available'.format(torch.cuda.device_count()))

    model = get_model(model=args['model'], dataset=args['dataset'])
    # print(model)
    print('# Parameters: {:.1f}K'.format(
        sum([p.numel() for p in model.parameters()]) / 1000
    ))

    criterion = nn.CrossEntropyLoss()


    train_loader = None
    validation_loader = None
    test_loader = None

    """Load data"""
    if args['test'] and args['test_data_dir'] is not None:
        print(f"⚡ Loading test data from {args['test_data_dir']} ...")
        _, _, test_loader = load_data(
            dataset=args['dataset'],
            data_dir=args['test_data_dir'],
            batch_size=args['batch_size'],
            num_workers=args['num_workers'],
            prefetch_factor=args['prefetch_factor'],
            seed=args['seed']
        )
    else:
        try:
            train_loader, validation_loader, test_loader = load_data(
                dataset=args['dataset'],
                data_dir=args['data_dir'],
                batch_size=args['batch_size'],
                num_workers=args['num_workers'],
                prefetch_factor=args['prefetch_factor'],
                seed=args['seed'],
                polar_transform=args['polar_transform'],
                cache_polar=args['cache_polar'],
                cache_workers=args['cache_workers'],
                cache_batch_size=args['cache_batch_size'],
                rebuild_polar_cache=args['rebuild_polar_cache']
            )
        except Exception as e:
            print(f"❌ Error loading training/validation data: {e}")
            sys.exit(1)

    if train_loader:
        print(f"✔️ Train data: {len(train_loader.dataset)} samples")
    else:
        print("⚠️ Train data not loaded.")

    if validation_loader:
        print(f"✔️ Validation data: {len(validation_loader.dataset)} samples")
    else:
        print("⚠️ Validation data not loaded.")

    if test_loader:
        print(f"✔️ Test data: {len(test_loader.dataset)} samples")
    else:
        print("⚠️ Test data not loaded.")

    """ Test-Only (Using saved .pt file) """

    if args['test']:
        model_path = args.get('model_path')
        if model_path is None:
            model_path = os.path.join('saves', fname + '.pt')

        print(f"===> Testing model from {model_path}")
        checkpoint = torch.load(model_path, map_location='cpu')
        model.load_state_dict(checkpoint['state_dict'])

        if args.get("channels_last", False):
            model = model.to(
                device=device,
                memory_format=torch.channels_last
            )
        else:
            model = model.to(device)

        # BatchNorm running_mean/running_var are buffers, not Parameters.
        # Check both before torch.compile so Dynamo never sees CPU buffers
        # together with CUDA activations.
        for name, param in model.named_parameters():
            if param.device.type != device.type or (
                device.type == "cuda" and param.device.index != device.index
            ):
                raise RuntimeError(
                    f"Parameter {name} is on {param.device}, expected {device}"
                )

        for name, buffer in model.named_buffers():
            if buffer.device.type != device.type or (
                device.type == "cuda" and buffer.device.index != device.index
            ):
                raise RuntimeError(
                    f"Buffer {name} is on {buffer.device}, expected {device}"
                )

        print(f"✔️ All model parameters and buffers are on: {device}")

        if args.get("compile", False):
            if args["cyconv_backend"] != "torch":
                raise ValueError(
                    "--compile is currently supported only "
                    "with --cyconv-backend torch"
                )

            print(
                f"Compiling model with torch.compile "
                f"(mode={args['compile_mode']})..."
            )
            model.compile(mode=args["compile_mode"])

        print('Model loaded successfully.')

        train_set_name = args.get('train_set') or args.get('dataset') or 'unknown_train'
        test_set_name = args.get('test_set') or args.get('dataset') or 'unknown_test'
        output_dir = args.get('output_dir') or f"./logs/{train_set_name}_test_on_{test_set_name}"

        os.makedirs(output_dir, exist_ok=True)
        test_loss, test_accuracy = test(
            model, device, criterion, test_loader, args, output_dir
        )
        sys.exit(0)

    # ---------------------------------------------------------
    # Training model setup
    # Move the complete module (parameters + BatchNorm buffers)
    # to the target device BEFORE compilation and optimizer setup.
    # ---------------------------------------------------------

    if args.get("channels_last", False):
        model = model.to(
            device=device,
            memory_format=torch.channels_last
        )
    else:
        model = model.to(device)

    for name, param in model.named_parameters():
        if param.device.type != device.type or (
            device.type == "cuda" and param.device.index != device.index
        ):
            raise RuntimeError(
                f"Parameter {name} is on {param.device}, expected {device}"
            )

    for name, buffer in model.named_buffers():
        if buffer.device.type != device.type or (
            device.type == "cuda" and buffer.device.index != device.index
        ):
            raise RuntimeError(
                f"Buffer {name} is on {buffer.device}, expected {device}"
            )

    print(f"✔️ All model parameters and buffers are on: {device}")

    # Compile ONCE, after model.to(...), before the optimizer is created.
    # nn.Module.compile() compiles forward in-place, preserving the normal
    # module/state_dict layout used by the existing checkpoint code.
    if args.get("compile", False):
        if args["cyconv_backend"] != "torch":
            raise ValueError(
                "--compile is currently supported only "
                "with --cyconv-backend torch"
            )

        print(
            f"Compiling model with torch.compile "
            f"(mode={args['compile_mode']})..."
        )
        model.compile(mode=args["compile_mode"])

    print('===> Training {} begin'.format(fname))

    optimizer = torch.optim.SGD(model.parameters(), lr=args['lr'], momentum=0.9, weight_decay=1e-5) #
    # Keep the original scheduler parameters; omit the deprecated verbose kwarg.
    lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 'min', factor=0.2, patience=10, cooldown=5, min_lr=1e-6
    )

    max_acc, last_saved = 0, 0

    if args['train']:
        for epoch in range(args['num_epochs']):

            # start_time = time.time()

            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)

            epoch_start = time.perf_counter()

            train_loss = train(model, device, optimizer, criterion, train_loader, epoch, args)
            validation_loss, accuracy = validate(model, device, criterion, validation_loader, epoch, args)
            lr_scheduler.step(validation_loss)

            if args['test_while_training']:
                train_test_output_dir = (
                    args.get('output_dir')
                    or f"./logs/{args['dataset']}_test_during_training"
                )
                test_loss, test_accuracy = test(
                    model,
                    device,
                    criterion,
                    test_loader,
                    args,
                    train_test_output_dir
                )
    

            if epoch == 0 or accuracy > max_acc:
                last_saved, max_acc = epoch, accuracy
                save_path = args['model_save_path'] if args['model_save_path'] else f'saves/{fname}.pt'
                os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
                torch.save({
                    'state_dict': model.state_dict(),
                    'acc': max_acc,
                    'epoch': epoch,
                }, save_path)
                print(f"💾 Model saved at: {save_path}")

            """Elapsed time per epoch"""
            # end_time = time.time()
            # print('Elapsed time: {:.1f} sec'.format(end_time - start_time))

            if device.type == "cuda":
                torch.cuda.synchronize(device)

            epoch_seconds = time.perf_counter() - epoch_start

            print(f"Epoch time: {epoch_seconds:.3f} s")

            if device.type == "cuda":
                peak_allocated = (
                    torch.cuda.max_memory_allocated(device) / 1024**3
                )
                peak_reserved = (
                    torch.cuda.max_memory_reserved(device) / 1024**3
                )

                print(f"Peak allocated: {peak_allocated:.3f} GiB")
                print(f"Peak reserved:  {peak_reserved:.3f} GiB")

            """
            Check for ealry stop
            Look at recent 15 epochs
            If no significant improvment, terminate
            """
            if epoch >= 20 and epoch - last_saved > args['early_stop_epochs']:
                break

    print('Training Done!')


if __name__ == '__main__':
    main()
    

"""Compact CPU uint8 pipeline with persistent, epoch-reproducible workers."""

import hashlib
import multiprocessing as mp
from itertools import islice
import torch
from torch.utils.data import DataLoader, Dataset, DistributedSampler, Subset
from torchvision import datasets, transforms as T
from torchvision.datasets.folder import pil_loader
from torchvision.io import ImageReadMode, decode_jpeg, read_file
from torchvision.transforms import functional as F
from .imagenet_compact_manifest import CompactImageFolder
from .imagenet_uint8_crop import Uint8BicubicCropAndFlip


def decode(path):
    try:
        return decode_jpeg(read_file(path), mode=ImageReadMode.RGB)
    except (RuntimeError, OSError):
        return F.pil_to_tensor(pil_loader(path))


class EpochSampler(DistributedSampler):
    def __iter__(self):
        return ((self.epoch, index) for index in super().__iter__())


class Training(Dataset):
    def __init__(self, source, scale):
        self.source = source
        self.crop = Uint8BicubicCropAndFlip(
            T.RandomResizedCrop(
                224, scale=(scale, 1.0), interpolation=T.InterpolationMode.BICUBIC
            )
        )

    def __len__(self):
        return len(self.source)

    def __getitems__(self, keys):
        # Derive each task's CPU stream from its epoch and first global image.
        # This avoids dependence on worker assignment, lookahead or restarts.
        epoch, first = keys[0]
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(501 + epoch * len(self.source) + first)
            return [(self.crop(x), y) for _, idx in keys for x, y in [self.source[idx]]]


class Clean(Dataset):
    def __init__(self, source):
        self.source = source
        self.transform = T.Compose(
            [
                T.Resize(256, interpolation=T.InterpolationMode.BICUBIC),
                T.CenterCrop(224),
                T.PILToTensor(),
            ]
        )

    def __len__(self):
        return len(self.source)

    def __getitem__(self, idx):
        if isinstance(self.source, CompactImageFolder):
            path, y = self.source.sample(idx)
            x = pil_loader(path)
        else:
            x, y = self.source[idx]
            x = F.to_pil_image(x)
        return self.transform(x), y


class DeviceBatches:
    def __init__(self, loader, limit, ra=None, seed=0):
        self.loader, self.limit, self.ra, self.seed = loader, limit, ra, seed

    def __len__(self):
        return min(len(self.loader), self.limit)

    def __iter__(self):
        from alphabet.async_h2d_prefetch import async_h2d_batches
        from .device_input import prepare

        device = torch.device("cuda", torch.cuda.current_device())
        source = islice(self.loader, len(self))
        return async_h2d_batches(
            source, device, prepare=prepare(device, self.ra, self.seed)
        )


def loaders(args, cfg, rank, world, classes):
    n = args.micro_batch_size
    if args.synthetic:
        length = args.batch_size * (args.steps if args.preflight else 2)
        train = datasets.FakeData(
            length, (3, 224, 224), classes, transform=T.PILToTensor()
        )
        val = datasets.FakeData(
            n * 2 * world,
            (3, 224, 224),
            classes,
            transform=T.PILToTensor(),
            random_offset=length,
        )
    else:
        train = CompactImageFolder(args.data_root / "train", None, decode, mapped=True)
        val = CompactImageFolder(args.data_root / "val", None, pil_loader, mapped=True)
        if train.class_to_idx != val.class_to_idx or len(train.classes) != classes:
            raise ValueError(
                "Expected matching train/val class directories for the chosen dataset"
            )
    counts = len(train), len(val)
    identity = hashlib.sha256()
    if args.synthetic:
        identity.update(f"FakeData:{classes}:{counts}".encode())
    else:
        expected = {"in1k": (1281167, 50000), "in100": (130000, 5000)}[args.dataset]
        if counts != expected and not args.allow_custom_counts:
            raise ValueError(f"Expected train/val {expected}, got {counts}")
        for ds in (train, val):
            # Ordered relative filenames, offsets and labels are independent of the mount.
            for buf in (ds.path_bytes, ds.offsets, ds.labels):
                identity.update(memoryview(buf))
    args.identity = dict(
        num_classes=classes,
        train_samples=counts[0],
        val_samples=counts[1],
        manifest_hash=identity.hexdigest(),
        synthetic=args.synthetic,
    )
    if (
        getattr(args, "manifest_hash", None)
        and args.manifest_hash != identity.hexdigest()
    ):
        raise ValueError("Dataset manifest mismatch")
    if args.workers:
        # Start a CPU-only forkserver per rank. Share imported libraries between workers.
        mp.set_forkserver_preload(["va_v1.data"])

    def loader(ds, sampler=None, persistent=True):
        return DataLoader(
            ds,
            batch_size=n,
            sampler=sampler,
            num_workers=args.workers,
            multiprocessing_context="forkserver" if args.workers else None,
            generator=torch.Generator().manual_seed(501 + rank),
            pin_memory=True,
            persistent_workers=persistent and args.workers > 0,
            drop_last=sampler is not None,
            prefetch_factor=args.prefetch_factor if args.workers else None,
        )

    steps = len(train) // args.batch_size
    limit = (args.steps if args.preflight else steps) * (args.batch_size // (n * world))
    sampler = EpochSampler(train, world, rank, shuffle=True, seed=501, drop_last=True)
    stream = loader(Training(train, cfg["rrc_min"]), sampler)

    def epoch_loader(epoch, augment):
        sampler.set_epoch(epoch)
        return DeviceBatches(
            stream,
            limit,
            cfg["randaugment"] if augment else None,
            501 + epoch * world + rank,
        )

    cached = {}

    def evaluation(split, subset=False):
        key = (split, subset)
        if key not in cached:
            ds = train if split == "train" else val
            ids = range(len(ds))
            if subset:
                ids = torch.randperm(
                    len(ds), generator=torch.Generator().manual_seed(501)
                )[:4096].tolist()
            if args.preflight:
                ids = ids[: n * world]
            it = loader(Subset(Clean(ds), ids[rank::world]), persistent=split == "val")
            cached[key] = DeviceBatches(it, len(it))
        return cached[key]

    return steps, epoch_loader, evaluation

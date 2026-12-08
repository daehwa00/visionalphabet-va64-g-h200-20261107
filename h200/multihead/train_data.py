"""Seed-501 augmentation with independent crop and RandAugment streams."""
import hashlib
import shutil

import torch
from torch.utils.data import DataLoader

import imagenet100_data_runtime as data
from imagenet100_fast_augment import Uint8TrainingTransform, collate_uint8, load_rgb
from imagenet_compact_manifest import CompactImageFolder
from recipe import BATCH, SEED
from subset import check_manifest

TRAIN_WORKERS = 24
TRAIN_PREFETCH = 4


class IndependentRandAugment:
    def __init__(self, transform):
        self.transform = transform
        self.generator = None

    def __call__(self, image):
        if self.generator is None:
            key = b"S1/branch-A/randaugment/" + torch.get_rng_state().numpy().tobytes()
            seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
            self.generator = torch.Generator().manual_seed(seed)
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(self.generator.get_state())
            image = self.transform(image)
            self.generator.set_state(torch.get_rng_state())
        return image


class EpochCrop:
    def __init__(self, epoch_seed, augmented):
        crop, _, randaugment, *_ = data.transforms_for_imagenet100(rrc_scale_min=0.20)[0].transforms
        self.randaugment = IndependentRandAugment(randaugment)
        self.augmented_crop = Uint8TrainingTransform(crop, self.randaugment)
        self.clean_crop = Uint8TrainingTransform(crop, None)
        self.epoch_seed = epoch_seed
        self.augmented = augmented
        self.last_seed = None

    def __call__(self, image):
        seed = self.epoch_seed.value
        if seed != self.last_seed:
            torch.manual_seed(seed + 100 + torch.utils.data.get_worker_info().id)
            self.randaugment.generator = None
            self.last_seed = seed
        transform = self.augmented_crop if self.augmented.value else self.clean_crop
        return transform(image)


def safe_chunk(maximum, workers, prefetch=2):
    free = shutil.disk_usage("/dev/shm").free
    maximum = min(maximum, int(0.65 * free) // (3 * 224 * 224 * workers * (prefetch + 1)))
    if maximum < 1:
        raise RuntimeError("Insufficient shared memory for the requested loader workers")
    return maximum


def setup_loader(root):
    context = data.clean_worker_context()
    epoch_seed, augmented = context.RawValue("q", 0), context.RawValue("b", 1)
    dataset = CompactImageFolder(root / "train", EpochCrop(epoch_seed, augmented), load_rgb, mapped=True)
    check_manifest(dataset, "train")
    capacity = safe_chunk(BATCH, TRAIN_WORKERS, TRAIN_PREFETCH)
    chunk = next(n for n in range(capacity, 0, -1) if BATCH % n == 0)
    loader = DataLoader(
        dataset, batch_size=chunk, shuffle=True, drop_last=True, num_workers=TRAIN_WORKERS,
        pin_memory=True, persistent_workers=True, prefetch_factor=TRAIN_PREFETCH, multiprocessing_context=context,
        worker_init_fn=data.init_loader_worker, collate_fn=collate_uint8,
        generator=torch.Generator().manual_seed(SEED),
    )
    loader.sampler.generator = torch.Generator()
    loader.training_batch_size = BATCH
    return loader, epoch_seed, augmented

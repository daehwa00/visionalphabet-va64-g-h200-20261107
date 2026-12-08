"""Select the qlab ImageNet-100 WNIDs on the certified H200 ImageFolder."""
import hashlib
from pathlib import Path

import numpy as np

from imagenet_compact_manifest import CompactImageFolder

WNIDS = tuple("""
n01440764
n01443537
n01484850
n01491361
n01494475
n01496331
n01498041
n01514668
n01514859
n01531178
n01537544
n01560419
n01582220
n01592084
n01601694
n01608432
n01614925
n01622779
n01630670
n01632458
n01632777
n01644900
n01664065
n01665541
n01667114
n01667778
n01675722
n01677366
n01685808
n01687978
n01693334
n01695060
n01698640
n01728572
n01729322
n01729977
n01734418
n01735189
n01739381
n01740131
n01742172
n01749939
n01751748
n01753488
n01755581
n01756291
n01770081
n01770393
n01773157
n01773549
n01773797
n01774384
n01774750
n01775062
n01776313
n01795545
n01796340
n01798484
n01806143
n01818515
n01819313
n01820546
n01824575
n01828970
n01829413
n01833805
n01843383
n01847000
n01855672
n01860187
n01877812
n01883070
n01910747
n01914609
n01924916
n01930112
n01943899
n01944390
n01950731
n01955084
n01968897
n01978287
n01978455
n01984695
n01985128
n01986214
n02002556
n02006656
n02007558
n02011460
n02012849
n02013706
n02018207
n02018795
n02027492
n02028035
n02037110
n02051845
n02058221
n02077923
""".split())
FILENAME_SHA256 = {
    "train": "667dc6d290e422d17b43d78dec14193b06d003bed9f80528678e27e69e607367",
    "val": "bf86c081341758a47c649594f83dd985c28b18b40e1c207d7087cdf8e9114b66",
}
IMAGENET_1K = Path("/app/data/ImageNet-2012")


def prepare_subset(root):
    subset = root / "ImageNet100"
    for split in ("train", "val"):
        source = IMAGENET_1K / split
        classes = sorted(path.name for path in source.iterdir() if path.is_dir())
        if len(classes) != 1000 or not set(WNIDS).issubset(classes):
            raise RuntimeError(f"Invalid ImageNet-1K class directories for {split}")
        destination = subset / split
        destination.mkdir(parents=True, exist_ok=True)
        for wnid in WNIDS:
            link = destination / wnid
            if not link.is_symlink():
                link.symlink_to(source / wnid, target_is_directory=True)
            if link.readlink() != source / wnid:
                raise RuntimeError(f"Unexpected class mapping at {link}")
        manifest = CompactImageFolder(destination, None, None)
        check_manifest(manifest, split)
        names = sorted(
            Path(manifest.sample(index)[0]).relative_to(destination).as_posix().encode()
            for index in range(len(manifest))
        )
        if hashlib.sha256(b"\n".join(names)).hexdigest() != FILENAME_SHA256[split]:
            raise RuntimeError(f"H200 {split} filenames differ from the qlab reference")
    return subset


def check_manifest(dataset, split):
    if dataset.classes != list(WNIDS) or dataset.class_to_idx != dict(zip(WNIDS, range(100), strict=True)):
        raise RuntimeError(f"Incorrect {split} WNID-to-label map")
    per_class = 1300 if split == "train" else 50
    counts = tuple(np.bincount(dataset.labels, minlength=100))
    if counts != (per_class,) * 100:
        raise RuntimeError(f"Incorrect {split} image counts per WNID: {counts}")

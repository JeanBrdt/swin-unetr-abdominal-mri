"""Pipeline de données. Deux protocoles :
  native : nos réglages (résolution d'origine, crops 128x128x32)
  sara   : ceux du notebook de Sara (voxels 1,5x1,5x2 mm, crops 64^3, crops équilibrés par classe)
"""
from monai.data import CacheDataset, DataLoader
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd, Spacingd,
    ScaleIntensityRangePercentilesd, CropForegroundd, SpatialPadd,
    RandCropByPosNegLabeld, RandCropByLabelClassesd, RandFlipd, RandRotate90d,
    RandGaussianNoised, RandAdjustContrastd, RandShiftIntensityd, RandScaleIntensityd,
)

TRAIN_IDS = [1, 2, 3, 5, 8, 10]
VAL_IDS = [13, 19]
TEST_IDS = [21, 22, 32, 39]  # ne servent qu'à l'évaluation finale
LABELS = ["foie", "rein D", "rein G", "rate"]

PROTOCOLS = {
    "native": dict(roi=(128, 128, 32), eval_roi=(128, 128, 32), sw_batch=1, overlap=0.5,
                   batch=2, iters=2000, val_every=100, sched="cosine"),
    "sara": dict(roi=(64, 64, 64), eval_roi=(96, 96, 96), sw_batch=4, overlap=0.25,
                 batch=1, iters=8000, val_every=400, sched="plateau"),
}


def files(data_dir, ids, masks=True):
    out = []
    for i in ids:
        d = {"image": f"{data_dir}/{i:02d}-T2SPIR-src.nii.gz"}
        if masks:
            d["label"] = f"{data_dir}/{i:02d}-T2SPIR-mask.nii.gz"
        out.append(d)
    return out


def _spacing(k):
    mode = ("bilinear", "nearest") if len(k) == 2 else "bilinear"
    return Spacingd(keys=k, pixdim=(1.5, 1.5, 2.0), mode=mode)


def train_transforms(protocol="native"):
    k = ["image", "label"]
    roi = PROTOCOLS[protocol]["roi"]
    if protocol == "sara":
        return Compose([
            LoadImaged(keys=k), EnsureChannelFirstd(keys=k), _spacing(k),
            ScaleIntensityRangePercentilesd(keys="image", lower=1, upper=99, b_min=0.0, b_max=1.0, clip=True),
            CropForegroundd(keys=k, source_key="image"),
            SpatialPadd(keys=k, spatial_size=roi),
            # crops équilibrés : fond 40 %, chaque organe 15 %
            RandCropByLabelClassesd(keys=k, label_key="label", spatial_size=roi, ratios=[8, 3, 3, 3, 3],
                                    num_classes=5, num_samples=2, image_key="image", image_threshold=0.0),
            RandFlipd(keys=k, spatial_axis=[1], prob=0.1),
            RandFlipd(keys=k, spatial_axis=[2], prob=0.1),
            RandRotate90d(keys=k, prob=0.1, max_k=3, spatial_axes=(1, 2)),
        ])
    return Compose([
        LoadImaged(keys=k), EnsureChannelFirstd(keys=k), Orientationd(keys=k, axcodes="RAS"),
        ScaleIntensityRangePercentilesd(keys="image", lower=0.5, upper=99.5, b_min=0.0, b_max=1.0, clip=True),
        CropForegroundd(keys=k, source_key="image", select_fn=lambda x: x > 0.05, margin=8),
        SpatialPadd(keys=k, spatial_size=roi),
        RandCropByPosNegLabeld(keys=k, label_key="label", spatial_size=roi, pos=2, neg=1,
                               num_samples=2, image_key="image", image_threshold=0.05),
        # PAS de flip gauche-droite : il échangerait rein droit / rein gauche
        RandShiftIntensityd(keys="image", offsets=0.1, prob=0.3),
        RandScaleIntensityd(keys="image", factors=0.1, prob=0.3),
        RandGaussianNoised(keys="image", prob=0.2, std=0.02),
        RandAdjustContrastd(keys="image", prob=0.3, gamma=(0.8, 1.2)),
    ])


def eval_transforms(protocol="native", masks=True):
    """Volume entier ; le Dice est calculé dans l'espace de ce protocole."""
    k = ["image", "label"] if masks else ["image"]
    if protocol == "sara":
        return Compose([
            LoadImaged(keys=k), EnsureChannelFirstd(keys=k), _spacing(k),
            ScaleIntensityRangePercentilesd(keys="image", lower=1, upper=99, b_min=0.0, b_max=1.0, clip=True),
            CropForegroundd(keys=k, source_key="image"),
        ])
    roi = PROTOCOLS["native"]["roi"]
    return Compose([
        LoadImaged(keys=k), EnsureChannelFirstd(keys=k), Orientationd(keys=k, axcodes="RAS"),
        ScaleIntensityRangePercentilesd(keys="image", lower=0.5, upper=99.5, b_min=0.0, b_max=1.0, clip=True),
        SpatialPadd(keys=k, spatial_size=roi),
    ])


def train_loader(data_dir, ids=TRAIN_IDS, protocol="native", batch_size=None):
    ds = CacheDataset(files(data_dir, ids), train_transforms(protocol), cache_rate=1.0, num_workers=0)
    return DataLoader(ds, batch_size=batch_size or PROTOCOLS[protocol]["batch"], shuffle=True, num_workers=0)


def eval_loader(data_dir, ids, protocol="native", masks=True):
    ds = CacheDataset(files(data_dir, ids, masks), eval_transforms(protocol, masks),
                      cache_rate=1.0, num_workers=0)
    return DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

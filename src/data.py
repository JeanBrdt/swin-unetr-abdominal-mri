"""Pipeline de données : mêmes transforms pour tous les modèles."""
from monai.data import CacheDataset, DataLoader
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd,
    ScaleIntensityRangePercentilesd, CropForegroundd, SpatialPadd,
    RandCropByPosNegLabeld, RandFlipd, RandGaussianNoised, RandAdjustContrastd,
)

ROI = (128, 128, 32)
TRAIN_IDS = [1, 2, 3, 5, 8, 10]
VAL_IDS = [13, 19]
TEST_IDS = [21, 22, 32, 39]  # ne servent qu'à l'évaluation finale
LABELS = ["foie", "rein D", "rein G", "rate"]


def files(data_dir, ids, masks=True):
    out = []
    for i in ids:
        d = {"image": f"{data_dir}/{i:02d}-T2SPIR-src.nii.gz"}
        if masks:
            d["label"] = f"{data_dir}/{i:02d}-T2SPIR-mask.nii.gz"
        out.append(d)
    return out


def _base(keys):
    return [
        LoadImaged(keys=keys),
        EnsureChannelFirstd(keys=keys),
        Orientationd(keys=keys, axcodes="RAS"),
        ScaleIntensityRangePercentilesd(keys="image", lower=0.5, upper=99.5,
                                        b_min=0.0, b_max=1.0, clip=True),
    ]


def train_transforms(roi=ROI, num_samples=2):
    k = ["image", "label"]
    return Compose(_base(k) + [
        CropForegroundd(keys=k, source_key="image", select_fn=lambda x: x > 0.05, margin=8),
        SpatialPadd(keys=k, spatial_size=roi),
        # ~2/3 des crops centrés sur un organe, ~1/3 sur le fond
        RandCropByPosNegLabeld(keys=k, label_key="label", spatial_size=roi, pos=2, neg=1,
                               num_samples=num_samples, image_key="image", image_threshold=0.05),
        RandFlipd(keys=k, prob=0.5, spatial_axis=0),
        RandGaussianNoised(keys="image", prob=0.2, std=0.02),
        RandAdjustContrastd(keys="image", prob=0.3, gamma=(0.8, 1.2)),
    ])


def eval_transforms(roi=ROI, masks=True):
    """Volume entier (pas de recadrage du fond) : le Dice est calculé sur tout le volume."""
    k = ["image", "label"] if masks else ["image"]
    return Compose(_base(k) + [SpatialPadd(keys=k, spatial_size=roi)])


def train_loader(data_dir, ids=TRAIN_IDS, roi=ROI, batch_size=2):
    ds = CacheDataset(files(data_dir, ids), train_transforms(roi), cache_rate=1.0, num_workers=0)
    return DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0)


def eval_loader(data_dir, ids, roi=ROI, masks=True):
    ds = CacheDataset(files(data_dir, ids, masks), eval_transforms(roi, masks),
                      cache_rate=1.0, num_workers=0)
    return DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

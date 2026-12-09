"""U-Net et Swin UNETR (MONAI), 5 sorties : fond, foie, rein D, rein G, rate."""
import torch
from monai.networks.nets import UNet, SwinUNETR

N_CLASSES = 5


def build_model(name, roi=(128, 128, 32), feature_size=24):
    if name == "unet":
        return UNet(spatial_dims=3, in_channels=1, out_channels=N_CLASSES,
                    channels=(16, 32, 64, 128, 256), strides=(2, 2, 2, 2),
                    num_res_units=2, norm="instance")
    if name == "swin":
        kw = dict(in_channels=1, out_channels=N_CLASSES, feature_size=feature_size,
                  use_checkpoint=True)
        try:  # selon la version de MONAI, img_size est requis ou supprimé
            return SwinUNETR(img_size=roi, **kw)
        except TypeError:
            return SwinUNETR(**kw)
    raise ValueError(f"modèle inconnu : {name}")


def load_pretrained(model, path):
    """Charge les poids pré-entraînés de l'encodeur Swin (checkpoint SSL de NVIDIA)."""
    w = torch.load(path, map_location="cpu", weights_only=False)
    try:
        model.load_from(weights=w)
        print("poids pré-entraînés chargés via model.load_from")
    except Exception as e:  # format différent : chargement manuel, non strict
        print("load_from a échoué (", e, "), chargement manuel de l'encodeur")
        sd = w.get("state_dict", w)
        sd = {k.replace("module.", "").replace("swinViT.", ""): v for k, v in sd.items()}
        res = model.swinViT.load_state_dict(sd, strict=False)
        print(f"clés manquantes : {len(res.missing_keys)}, inattendues : {len(res.unexpected_keys)}")


def freeze_encoder(model):
    for p in model.swinViT.parameters():
        p.requires_grad = False

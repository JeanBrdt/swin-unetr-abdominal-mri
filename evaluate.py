"""Évaluation : python evaluate.py --run runs/nom --ids 13 19 --split val
Pour les examens de test sans masque : ajouter --no_masks (prédictions seulement)."""
import argparse, json
import numpy as np, torch
from monai.inferers import sliding_window_inference
from src.data import ROI, LABELS, eval_loader
from src.models import build_model, load_pretrained

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--ids", type=int, nargs="+", required=True)
p.add_argument("--split", default="val")
p.add_argument("--data", default="chaos-data")
p.add_argument("--ckpt", default="best.pt")
p.add_argument("--no_masks", action="store_true")
a = p.parse_args()

cfg = json.load(open(f"{a.run}/config.json"))
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = build_model(cfg["model"], ROI, cfg["feature_size"]).to(dev)
model.load_state_dict(torch.load(f"{a.run}/{a.ckpt}", map_location=dev))
model.eval()


def dice(res, gt, k):
    A, B = gt == k, res == k
    tp = (A & B).sum(); fp = (~A & B).sum(); fn = (A & ~B).sum()
    return 100.0 * 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0


per, qual = {}, {}
loader = eval_loader(a.data, a.ids, ROI, masks=not a.no_masks)
with torch.no_grad():
    for i, b in zip(a.ids, loader):
        x = b["image"].to(dev)
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            out = sliding_window_inference(x, ROI, 1, model, overlap=0.5)
        pred = out.argmax(1)[0].cpu().numpy()
        img = b["image"][0, 0].numpy()
        if "label" in b:
            gt = b["label"][0, 0].numpy().astype(int)
            per[i] = [float(dice(pred, gt, k)) for k in (1, 2, 3, 4)]
            print(i, np.round(per[i], 1))
            z = int(np.argmax((gt > 0).sum((0, 1))))
            np.savez_compressed(f"{a.run}/qual_{a.split}_{i}.npz", img=img[:, :, z], gt=gt[:, :, z], pred=pred[:, :, z])
        else:
            z = int(np.argmax((pred > 0).sum((0, 1))))
            np.savez_compressed(f"{a.run}/qual_{a.split}_{i}.npz", img=img[:, :, z], pred=pred[:, :, z])
        np.save(f"{a.run}/pred_{a.split}_{i}.npy", pred.astype(np.uint8))

if per:
    mean = np.mean(list(per.values()), axis=0)
    res = {"labels": LABELS, "per_exam": per, "mean": mean.tolist(), "overall": float(mean.mean())}
    json.dump(res, open(f"{a.run}/metrics_{a.split}.json", "w"), indent=2)
    print("Dice moyen par organe :", dict(zip(LABELS, np.round(mean, 1))), "| global", round(float(mean.mean()), 1))

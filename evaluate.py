"""Évaluation : python evaluate.py --run runs/nom --ids 13 19 --split val
Le protocole est lu dans config.json. Dice brut ET avec post-traitement
(plus grande composante connexe par organe, comme dans le notebook de Sara).
Examens de test sans masque : ajouter --no_masks (prédictions seulement)."""
import argparse, json
import numpy as np, torch
import scipy.ndimage as ndi
from monai.inferers import sliding_window_inference
from src.data import PROTOCOLS, LABELS, eval_loader
from src.models import build_model

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--ids", type=int, nargs="+", required=True)
p.add_argument("--split", default="val")
p.add_argument("--data", default="chaos-data")
p.add_argument("--ckpt", default="best.pt")
p.add_argument("--no_masks", action="store_true")
a = p.parse_args()

cfg = json.load(open(f"{a.run}/config.json"))
protocol = cfg.get("protocol", "native")
P = PROTOCOLS[protocol]
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = build_model(cfg["model"], P["roi"], cfg["feature_size"]).to(dev)
model.load_state_dict(torch.load(f"{a.run}/{a.ckpt}", map_location=dev))
model.eval()


def dice(res, gt, k):
    A, B = gt == k, res == k
    tp = (A & B).sum(); fp = (~A & B).sum(); fn = (A & ~B).sum()
    return 100.0 * 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0


def keep_largest(seg, n=5):
    out = np.zeros_like(seg)
    for c in range(1, n):
        b = seg == c
        if not b.any():
            continue
        lab, k = ndi.label(b)
        sizes = ndi.sum(b, lab, range(1, k + 1))
        out[lab == int(np.argmax(sizes)) + 1] = c
    return out


per, per_cc = {}, {}
loader = eval_loader(a.data, a.ids, protocol, masks=not a.no_masks)
with torch.no_grad():
    for i, b in zip(a.ids, loader):
        x = b["image"].to(dev)
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            out = sliding_window_inference(x, P["eval_roi"], P["sw_batch"], model, overlap=P["overlap"])
        pred = out.argmax(1)[0].cpu().numpy()
        pred_cc = keep_largest(pred)
        img = b["image"][0, 0].numpy()
        if "label" in b:
            gt = b["label"][0, 0].numpy().astype(int)
            per[i] = [float(dice(pred, gt, k)) for k in (1, 2, 3, 4)]
            per_cc[i] = [float(dice(pred_cc, gt, k)) for k in (1, 2, 3, 4)]
            print(i, "brut", np.round(per[i], 1), "| avec CC", np.round(per_cc[i], 1))
            z = int(np.argmax((gt > 0).sum((0, 1))))
            np.savez_compressed(f"{a.run}/qual_{a.split}_{i}.npz", img=img[:, :, z], gt=gt[:, :, z], pred=pred[:, :, z])
        else:
            z = int(np.argmax((pred > 0).sum((0, 1))))
            np.savez_compressed(f"{a.run}/qual_{a.split}_{i}.npz", img=img[:, :, z], pred=pred[:, :, z])
        np.save(f"{a.run}/pred_{a.split}_{i}.npy", pred.astype(np.uint8))

if per:
    mean = np.mean(list(per.values()), axis=0); mean_cc = np.mean(list(per_cc.values()), axis=0)
    res = {"labels": LABELS, "protocol": protocol, "per_exam": per, "per_exam_cc": per_cc,
           "mean": mean.tolist(), "overall": float(mean.mean()),
           "mean_cc": mean_cc.tolist(), "overall_cc": float(mean_cc.mean())}
    json.dump(res, open(f"{a.run}/metrics_{a.split}.json", "w"), indent=2)
    print("Dice moyen par organe (brut)  :", dict(zip(LABELS, np.round(mean, 1))), "| global", round(float(mean.mean()), 1))
    print("Dice moyen par organe (avec CC):", dict(zip(LABELS, np.round(mean_cc, 1))), "| global", round(float(mean_cc.mean()), 1))

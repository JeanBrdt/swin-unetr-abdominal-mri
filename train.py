"""Entraînement : python train.py --model unet|swin --run runs/nom [--protocol native|sara]
                  [--pretrained w.pt] [--freeze_encoder]"""
import argparse, csv, json, os, time
import numpy as np, torch
from monai.losses import DiceCELoss
from monai.inferers import sliding_window_inference
from monai.metrics import DiceMetric
from monai.data import decollate_batch
from monai.transforms import AsDiscrete, Compose
from monai.utils import set_determinism
from src.data import PROTOCOLS, TRAIN_IDS, VAL_IDS, train_loader, eval_loader
from src.models import build_model, load_pretrained, freeze_encoder, N_CLASSES

p = argparse.ArgumentParser()
p.add_argument("--model", choices=["unet", "swin"], required=True)
p.add_argument("--run", required=True)
p.add_argument("--protocol", choices=list(PROTOCOLS), default="native")
p.add_argument("--data", default="chaos-data")
p.add_argument("--iters", type=int, default=None)
p.add_argument("--val_every", type=int, default=None)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--batch", type=int, default=None)
p.add_argument("--feature_size", type=int, default=24)
p.add_argument("--pretrained", default=None)
p.add_argument("--freeze_encoder", action="store_true")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--val_ids", type=int, nargs="+", default=VAL_IDS)  # validation croisée
a = p.parse_args()
ALL_IDS = sorted(TRAIN_IDS + VAL_IDS)  # les 8 examens avec masques, jamais le test
if not set(a.val_ids) <= set(ALL_IDS):
    raise SystemExit(f"--val_ids doit être choisi parmi {ALL_IDS}")
a.train_ids = [i for i in ALL_IDS if i not in a.val_ids]
if a.pretrained and a.feature_size != 48:
    raise SystemExit("Les poids pré-entraînés de NVIDIA exigent --feature_size 48 (avec --batch 1 pour tenir en 8 Go).")

P = PROTOCOLS[a.protocol]
a.iters = a.iters or P["iters"]
a.val_every = a.val_every or P["val_every"]
a.batch = a.batch or P["batch"]
ROI, EVAL_ROI = P["roi"], P["eval_roi"]

os.makedirs(a.run, exist_ok=True)
set_determinism(seed=a.seed)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
json.dump({**vars(a), "roi": ROI}, open(f"{a.run}/config.json", "w"), indent=2)

model = build_model(a.model, ROI, a.feature_size).to(dev)
if a.pretrained:
    load_pretrained(model, a.pretrained)
if a.freeze_encoder:
    freeze_encoder(model)
params = [q for q in model.parameters() if q.requires_grad]
print(f"{a.model} [{a.protocol}] : {sum(q.numel() for q in params)/1e6:.1f} M paramètres entraînés, "
      f"{a.iters} itérations, batch {a.batch}")

loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-5)
if P["sched"] == "plateau":
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2, min_lr=1e-6)
else:
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.iters)
scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
tl = train_loader(a.data, a.train_ids, a.protocol, a.batch)
vl = eval_loader(a.data, a.val_ids, a.protocol)
post_p = Compose([AsDiscrete(argmax=True, to_onehot=N_CLASSES)])
post_l = Compose([AsDiscrete(to_onehot=N_CLASSES)])
dice = DiceMetric(include_background=False, reduction="mean_batch")


def validate():
    model.eval()
    with torch.no_grad():
        for b in vl:
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                out = sliding_window_inference(b["image"].to(dev), EVAL_ROI, P["sw_batch"], model,
                                               overlap=P["overlap"])
            o = [post_p(x) for x in decollate_batch(out)]
            y = [post_l(x).to(dev) for x in decollate_batch(b["label"])]
            dice(o, y)
    d = dice.aggregate().cpu().numpy() * 100
    dice.reset()
    model.train()
    return d


with open(f"{a.run}/history.csv", "w", newline="") as f:
    csv.writer(f).writerow(["iter", "loss", "foie", "rein_D", "rein_G", "rate", "moyenne"])
best, it, run_loss, t0 = -1, 0, [], time.time()
model.train()
while it < a.iters:
    for b in tl:
        x, y = b["image"].to(dev), b["label"].to(dev)
        opt.zero_grad()
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            loss = loss_fn(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt); scaler.update()
        if P["sched"] == "cosine":
            sched.step()
        run_loss.append(loss.item()); it += 1
        if it % a.val_every == 0 or it == a.iters:
            d = validate(); m = float(d.mean()); l = float(np.mean(run_loss)); run_loss = []
            if P["sched"] == "plateau":
                sched.step(m)
            with open(f"{a.run}/history.csv", "a", newline="") as f:
                csv.writer(f).writerow([it, f"{l:.4f}", *[f"{v:.2f}" for v in d], f"{m:.2f}"])
            print(f"it {it}/{a.iters} loss {l:.3f} dice {np.round(d,1)} moy {m:.1f} ({time.time()-t0:.0f}s)")
            if m > best:
                best = m; torch.save(model.state_dict(), f"{a.run}/best.pt")
        if it >= a.iters:
            break
torch.save(model.state_dict(), f"{a.run}/last.pt")
print("meilleur Dice moyen de validation :", round(best, 2))

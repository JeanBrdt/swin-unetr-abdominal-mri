"""Tableau + figures : python make_report.py --split val  (lit tous les dossiers runs/*)"""
import argparse, csv, glob, json, os
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--split", default="val")
p.add_argument("--runs", default="runs")
a = p.parse_args()
os.makedirs("figures", exist_ok=True)
runs = sorted(d for d in glob.glob(f"{a.runs}/*") if os.path.isdir(d))

# 1) tableau Dice par organe
rows = []
for r in runs:
    f = f"{r}/metrics_{a.split}.json"
    if os.path.exists(f):
        m = json.load(open(f))
        rows.append((os.path.basename(r), m["mean"], m["overall"]))
lines = ["| Modèle | Foie | Rein D | Rein G | Rate | Moyenne |", "|---|---|---|---|---|---|"]
for n, m, o in rows:
    lines.append(f"| {n} | " + " | ".join(f"{v:.1f}" for v in m) + f" | {o:.1f} |")
open(f"results_{a.split}.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

if rows:  # barres par organe
    x = np.arange(4); w = 0.8 / len(rows)
    plt.figure(figsize=(8, 4))
    for k, (n, m, _) in enumerate(rows):
        plt.bar(x + k * w, m, w, label=n)
    plt.xticks(x + 0.4 - w / 2, ["Foie", "Rein D", "Rein G", "Rate"])
    plt.ylabel("Dice (%)"); plt.legend(); plt.title(f"Dice par organe ({a.split})")
    plt.tight_layout(); plt.savefig(f"figures/dice_{a.split}.png", dpi=150); plt.close()

# 2) courbes de validation
plt.figure(figsize=(7, 4))
for r in runs:
    f = f"{r}/history.csv"
    if os.path.exists(f):
        h = list(csv.DictReader(open(f)))
        plt.plot([int(v["iter"]) for v in h], [float(v["moyenne"]) for v in h], label=os.path.basename(r))
plt.xlabel("itération"); plt.ylabel("Dice moyen validation (%)"); plt.legend(); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig("figures/courbes_validation.png", dpi=150); plt.close()

# 3) exemples qualitatifs : image | vérité | prédiction de chaque modèle
ids = sorted({os.path.basename(f).split("_")[-1][:-4] for r in runs for f in glob.glob(f"{r}/qual_{a.split}_*.npz")})
for i in ids:
    names = [os.path.basename(r) for r in runs if os.path.exists(f"{r}/qual_{a.split}_{i}.npz")]
    d = {n: np.load(f"{a.runs}/{n}/qual_{a.split}_{i}.npz") for n in names}
    first = d[names[0]]
    cols = ["image"] + (["vérité"] if "gt" in first else []) + names
    fig, ax = plt.subplots(1, len(cols), figsize=(3.2 * len(cols), 3.4))
    ax[0].imshow(first["img"].T, cmap="gray", origin="lower")
    c = 1
    if "gt" in first:
        ax[1].imshow(first["gt"].T, vmin=0, vmax=4, origin="lower", cmap="viridis"); c = 2
    for k, n in enumerate(names):
        ax[c + k].imshow(d[n]["pred"].T, vmin=0, vmax=4, origin="lower", cmap="viridis")
    for axx, t in zip(ax, cols):
        axx.set_title(t, fontsize=9); axx.axis("off")
    plt.tight_layout(); plt.savefig(f"figures/qualitatif_{a.split}_{i}.png", dpi=150); plt.close()
print("figures écrites dans figures/")

"""Synthèse de la validation croisée : python cv_report.py [--root runs_cv]
Moyenne et écart-type entre patients. last = poids à la dernière itération (aucun choix sur la validation),
best = meilleur point de validation."""
import argparse, glob, json, os, statistics as st

p = argparse.ArgumentParser()
p.add_argument("--root", default="runs_cv")
a = p.parse_args()
ORGANS = ["Foie", "Rein D", "Rein G", "Rate"]
out, warn = [], []

for split, sname in (("last", "dernière itération"), ("val", "meilleur point")):
    for key, kname in (("per_exam", "brut"), ("per_exam_cc", "avec post-traitement")):
        out += [f"**Dice (%), {sname}, {kname}**", "",
                "| Modèle | " + " | ".join(ORGANS) + " | Moyenne | Patients |", "|---" * 7 + "|"]
        for m in ("unet", "swin_scratch_f48", "swin_pretrained"):
            rows = {}
            for f in sorted(glob.glob(f"{a.root}/fold*/{m}/metrics_{split}.json")):
                rows.update(json.load(open(f))[key])
            if not rows:
                continue
            cols = [list(c) for c in zip(*rows.values())] + [[st.mean(r) for r in rows.values()]]
            cells = [f"{st.mean(c):.1f} ± {st.stdev(c) if len(c) > 1 else 0:.1f}" for c in cols]
            out.append(f"| {m} | " + " | ".join(cells) + f" | {len(rows)}/8 |")
        out.append("")

for h in sorted(glob.glob(f"{a.root}/fold*/*/history.csv")):
    if ",nan," in open(h).read():
        warn.append(f"ATTENTION : perte nan dans {os.path.dirname(h)}, résultat à ne pas utiliser")

txt = "\n".join(out + warn)
name = "results_cv.md" if a.root == "runs_cv" else f"results_{os.path.basename(a.root)}.md"
open(name, "w", encoding="utf-8").write(txt + "\n")
print(txt)

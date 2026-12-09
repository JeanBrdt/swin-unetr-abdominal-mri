# Utilisation

Données dans `chaos-data/` (non versionnées) puis, depuis la racine du repo, venv activé :

**Tout d'un coup (PowerShell) :**
```powershell
.\run_all.ps1 -Pretrained model_swinvit.pt
```
Il saute les modèles déjà entraînés (`runs/<nom>/best.pt`), donc on peut le relancer sans tout refaire.

**Étape par étape :**
```bash
# 1. Entraînements (même pipeline, même loss, même optimiseur, même nombre d'itérations)
python train.py --model unet --run runs/unet --lr 1e-3 --iters 2000
python train.py --model swin --run runs/swin_scratch --lr 1e-4 --iters 2000
python train.py --model swin --run runs/swin_pretrained --pretrained model_swinvit.pt --iters 2000
python train.py --model swin --run runs/swin_frozen --pretrained model_swinvit.pt --freeze_encoder --iters 2000

# 2. Évaluation sur les examens de validation (13, 19)
python evaluate.py --run runs/unet --ids 13 19 --split val
# (idem pour chaque dossier de runs/)

# 3. Tableau et figures
python make_report.py --split val

# 4. Évaluation finale, une seule fois, quand les masques de test sont fournis
python evaluate.py --run runs/<meilleur> --ids 21 22 32 39 --split test
python evaluate.py --run runs/<meilleur> --ids 21 22 32 39 --split test --no_masks   # sans masques
python make_report.py --split test
```

- Les poids pré-entraînés `model_swinvit.pt` viennent du tutoriel MONAI BTCV (non versionnés).
- Si la mémoire GPU manque (8 Go) : `--batch 1` ou `--feature_size 12`.
- Les checkpoints `*.pt` et le dossier `runs/` ne doivent pas être poussés (voir `.gitignore`).

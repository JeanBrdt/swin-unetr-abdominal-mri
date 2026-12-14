# Swin UNETR pour la segmentation multi-organes en IRM abdominale

Projet TAF Health (UE cœur « Analyse d'images médicales ») : IMT Atlantique, 2A, 2026.
Sujet E : Transformers, Swin UNETR pour la segmentation sémantique.

**Équipe :** Sara, Walid, Jean
**Encadrants :** P.-H. Conze, F. Rousseau

## Objectif

Segmenter automatiquement quatre organes (foie, rein droit, rein gauche, rate) sur des IRM T2 abdominales (jeu de données CHAOS, T2-SPIR), et **étudier l'apport d'un Transformer pour capturer des dépendances à longue distance** par rapport à un U-Net convolutif.

Nous comparons, à armes égales (mêmes données, même loss, même entraînement) :

1. un **U-Net** de référence ;
2. **Swin UNETR** entraîné depuis zéro ;
3. **Swin UNETR** initialisé avec des poids pré-entraînés.

Métrique : **score Dice**, par organe, sur les 4 examens de test.

## Données

12 examens IRM T2 (fournis sur Moodle, **non versionnés dans ce dépôt**) :

| Rôle | Examens |
|---|---|
| Apprentissage (masques fournis) | 1, 2, 3, 5, 8, 10, 13, 19 |
| Test (masques fournis en fin de projet) | 21, 22, 32, 39 |

Étiquettes : 1 = foie, 2 = rein droit, 3 = rein gauche, 4 = rate.

Placer les fichiers `*-T2SPIR-src.nii.gz` et `*-T2SPIR-mask.nii.gz` dans `chaos-data/` (ce dossier est ignoré par git).

## Stratégie

- **Même protocole pour les trois modèles** (« sara », issu de `notebooks/notebook_prefinal.ipynb`) : voxels 1,5 × 1,5 × 2 mm, blocs 64³, 8000 itérations, AdamW `lr 1e-4`, Dice + entropie croisée.
- **Validation croisée à 4 folds** sur les 8 examens avec masques : {2,10}, {1,19}, {3,8}, {5,13}.
- **Chiffre présenté** : Dice à la dernière itération, avec plus grande composante connexe par organe, moyenne ± écart-type sur 8 patients.
- **Test** (21, 22, 32, 39) : une seule évaluation, à la fin.

## Résultats

Validation croisée sur les folds de l'équipe, 8 patients (détails dans [`resultats/`](resultats/)) :

| Modèle | Foie | Rein D | Rein G | Rate | Moyenne |
|---|---|---|---|---|---|
| U-Net | 87,6 ± 4,4 | 87,7 ± 6,2 | 80,2 ± 16,2 | 71,2 ± 20,4 | 81,7 ± 8,5 |
| Swin UNETR (depuis zéro) | 89,2 ± 4,7 | 91,8 ± 3,0 | 90,1 ± 4,3 | 61,9 ± 37,4 | 83,2 ± 9,7 |
| Swin UNETR (pré-entraîné) | à faire | | | | |

## Lancer les expériences (PowerShell, depuis la racine, venv activé)

```powershell
$D = "C:\chemin\vers\chaos-data"
.\run_folds.ps1 -Data $D -Only unet              # ou swin_pretrained, swin_scratch_f48
```

Un run terminé est sauté. Les poids `model_swinvit.pt` (tutoriel MONAI) se placent à la racine. Autres commandes : [`USAGE.md`](USAGE.md).

## Structure du dépôt

```
README.md, USAGE.md, requirements.txt
train.py, evaluate.py        entraînement et évaluation d'un modèle
run_folds.ps1, cv_report.py  validation croisée et synthèse
run_all.ps1, make_report.py  découpage unique (13, 19), figures
src/                         data.py (protocoles), models.py
notebooks/                   exploration et notebook Swin UNETR
project.ipynb                notebook fourni (baseline)
resultats/                   résultats à conserver
chaos-data/                  données (non versionnées)
```

## Installation

```bash
git clone https://github.com/JeanBrdt/swin-unetr-abdominal-mri
cd swin-unetr-abdominal-mri
pip install -r requirements.txt
```

Un GPU est nécessaire (8 Go suffisent pour le U-Net).

## Planning

| Date | Étape |
|---|---|
| 18/11 | Mise en place, pipeline de données |
| 01/12 | U-Net de référence, début Swin UNETR |
| 09/12 | Swin UNETR (avec et sans pré-entraînement), analyse |
| 16/12 | Restitution finale et challenge |

## Références

- A. Hatamizadeh et al., *Swin UNETR: Swin Transformers for semantic segmentation of brain tumors in MR images*, 2021.
- MONAI : [SwinUNETR](https://docs.monai.io/en/stable/networks.html#swinunetr) et [tutoriel BTCV](https://github.com/Project-MONAI/tutorials/blob/main/3d_segmentation/swin_unetr_btcv_segmentation_3d.ipynb).
- A. E. Kavur et al., *CHAOS Challenge: Combined (CT-MR) Healthy Abdominal Organ Segmentation*, 2021.

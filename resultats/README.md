# Résultats (Dice, %)

Aucun de ces chiffres ne porte sur les examens de test (21, 22, 32, 39).

| Fichier | Contenu | À présenter ? |
|---|---|---|
| `unet_validation_croisee_folds_equipe.md` | U-Net, protocole « sara », folds de l'équipe {2,10}, {1,19}, {3,8}, {5,13}, 8 patients | **oui** (« dernière itération, avec post-traitement ») |
| `validation_croisee_folds_equipe.md` | U-Net et Swin from scratch, folds de l'équipe, 8 patients | **oui**, tableau le plus complet |
| `unet_validation_croisee_4folds.md` | U-Net, autre découpage {13,19}, {1,2}, {3,5}, {8,10} | non, remplacé |
| `unet_protocole_sara_patients_13_19.md` | U-Net, protocole « sara », un seul découpage | non, découpage favorable |
| `protocole_natif_patients_13_19.md` | U-Net et Swin, premier protocole, 2000 itérations | historique |
| `images/` | courbes, barres de Dice et exemples de segmentation | |

Les fichiers `natif_*` et `unet_sara_*` portent sur les patients 13 et 19 seulement.

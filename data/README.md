# Données

- Source : Moroccan Zellige (Kaggle, anassiguedmi/moroccan-zellige), licence DbCL-1.0
- Téléchargement : `bash data/download.sh anassiguedmi/moroccan-zellige`
- Préparation : `python -m src.dataset --size 128`
  - suppression des doublons exacts (MD5) : 2 supprimés sur 1 560
  - recadrage carré centré puis redimensionnement en 128 x 128
  - max 1 500 images, split 70 / 15 / 15 (graine 42) : 1 050 train / 225 val / 225 test
- `data/manifest.csv` : fichier, split, source d'origine, taille d'origine
- Les images (`data/raw/`, `data/processed/`) ne sont pas versionnées.

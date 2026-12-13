#!/usr/bin/env bash
# Usage : bash data/download.sh proprietaire/nom-du-dataset
set -e
SLUG="${1:?Usage: bash data/download.sh <proprietaire/dataset>}"
mkdir -p data/raw
kaggle datasets download -d "$SLUG" -p data/raw --unzip
echo "Telechargement termine dans data/raw"

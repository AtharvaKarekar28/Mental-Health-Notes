#!/usr/bin/env bash
# Runs once when the Codespace is created. Safe to re-run by hand:  bash .devcontainer/setup.sh
set -e
cd "$(dirname "$0")/.."

echo ">> System packages: ffmpeg (audio/video), libgl (OpenCV/MediaPipe), compiler + cmake (dlib for LibreFace)"
sudo rm -f /etc/apt/sources.list.d/yarn.list   # base image ships an expired Yarn key that breaks apt-get update
sudo apt-get update -y
sudo apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 build-essential cmake

echo ">> Main Python packages (CPU-only PyTorch)"
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

echo ">> LibreFace in its own environment (.venv-face), ~10 min the first time"
if ! bash scripts/setup_face_env.sh; then
  echo "!! LibreFace setup failed. The app still runs voice + text. See README > Troubleshooting."
fi

echo ">> Synthetic placeholder data and a first model"
python scripts/make_synthetic.py --out data/synthetic --n 80
python scripts/build_features.py --root data/synthetic --out data/processed/features_synthetic.csv --sentiment lexicon
python scripts/train.py --features data/processed/features_synthetic.csv

echo ">> Done. Next:"
echo "   1) python scripts/manage_users.py add --username yourname --name \"Your Name\""
echo "   2) python -m streamlit run app.py"

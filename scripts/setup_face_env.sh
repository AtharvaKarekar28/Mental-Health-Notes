#!/usr/bin/env bash
# Separate Python 3.11 environment just for LibreFace (.venv-face).
# LibreFace pins old versions (e.g. mediapipe==0.10.5) that are no longer downloadable, so we install it
# without its pins, then install its dependencies with relaxed versions, keeping mediapipe on an older
# 0.10.x release that still has the mp.solutions face-mesh API LibreFace uses.
set -e
cd "$(dirname "$0")/.."
PY=.venv-face/bin/python

python -m pip install --quiet uv
python -m uv venv --clear --python 3.11 .venv-face

echo ">> Installing LibreFace itself (without its pinned dependencies)"
python -m uv pip install --python $PY --no-deps libreface

echo ">> Installing LibreFace's dependencies with relaxed versions"
$PY - > /tmp/libreface_reqs.txt <<'EOF'
import importlib.metadata as md, re
for req in md.requires("libreface") or []:
    if "extra ==" in req:
        continue
    name = re.split(r"[ ;<>=!~\[]", req.strip(), maxsplit=1)[0]
    if name.lower() in {"mediapipe", "numpy", "cmake", "dlib", "torch", "torchvision"}:
        continue
    print(name)
EOF
echo "   relaxed list: $(tr '\n' ' ' < /tmp/libreface_reqs.txt)"
python -m uv pip install --python $PY \
  --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
  "numpy<2" torch torchvision -r /tmp/libreface_reqs.txt

echo ">> Finding a mediapipe version that still has the face-mesh API"
OK=""
for v in 0.10.21 0.10.20 0.10.18 0.10.14 0.10.11 0.10.9; do
  if python -m uv pip install --quiet --python $PY "mediapipe==$v" "numpy<2" 2>/dev/null \
     && $PY -c "import mediapipe as mp; mp.solutions.face_mesh" 2>/dev/null; then
    echo "   using mediapipe $v"; OK=1; break
  fi
done
[ -n "$OK" ] || { echo "!! No compatible mediapipe found"; exit 1; }

echo ">> dlib (only if LibreFace needs it; compiling takes a few minutes)"
if ! $PY -c "import libreface" 2>/dev/null; then
  python -m uv pip install --python $PY dlib || echo "   (dlib failed; continuing)"
fi

$PY -c "import libreface; print('LibreFace environment OK')"

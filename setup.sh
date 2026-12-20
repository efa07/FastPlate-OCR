#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -d upstream/.git ]]; then
  git clone --depth 1 https://github.com/ankandrew/fast-plate-ocr.git upstream
fi
if [[ ! -x .venv/bin/python ]]; then
  python3 -m venv .venv
fi
export PIP_DEFAULT_TIMEOUT="${PIP_DEFAULT_TIMEOUT:-300}"
export PIP_RETRIES="${PIP_RETRIES:-10}"
export PIP_DISABLE_PIP_VERSION_CHECK=1
# Older pip versions restart large transfers after a dropped connection.
if ! .venv/bin/python -m pip install --help | grep -- '--resume-retries' >/dev/null; then
  .venv/bin/python -m pip install 'pip>=25.2'
fi
export PIP_RESUME_RETRIES="${PIP_RESUME_RETRIES:-15}"
.venv/bin/python -m pip install 'Pillow>=10' './upstream[onnx]'
.venv/bin/python - <<'PY'
from server import load_model
model = load_model()
print("FastPlateOCR sample prediction (expected AB12CDE)", model.run("static/1.png")[0].plate)
PY

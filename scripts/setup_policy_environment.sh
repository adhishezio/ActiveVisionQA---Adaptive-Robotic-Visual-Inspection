#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"
if [[ -x .venv-policy/bin/python ]] && .venv-policy/bin/python -c 'import torch; assert torch.__version__ == "2.15.0+cpu"' 2>/dev/null; then
  echo 'CPU PyTorch 2.15.0 is ready in .venv-policy.'
  exit 0
fi
python3 -m venv --system-site-packages .venv-policy
.venv-policy/bin/python -m pip install -r requirements-policy.txt
echo 'Training environment ready. ROS continues to use system Python.'

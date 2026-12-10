#!/usr/bin/env bash
# Local checks only. Simulator/browser evidence is a separate release gate.
set -euo pipefail
project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"
for script in scripts/*.sh; do
  bash -n "$script"
done
python3 -m compileall -q activevisionqa tests launch scripts/check_dashboard.py
bash scripts/test.sh
bash scripts/build.sh
echo 'Local code/build checks passed. Review recorded simulator and browser results before release.'

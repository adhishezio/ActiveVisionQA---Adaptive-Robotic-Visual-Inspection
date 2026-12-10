#!/usr/bin/env bash
# Local checks only. Simulator/browser evidence is a separate release gate.
set -euo pipefail
project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"
for script in scripts/*.sh; do
  bash -n "$script"
done
python3 -m compileall -q activevisionqa tests launch scripts/check_dashboard.py scripts/record_demo.py
bash scripts/test.sh
bash scripts/build.sh
python3 -m activevisionqa.release_audit
echo 'Code/build checks and recorded simulation release evidence passed.'

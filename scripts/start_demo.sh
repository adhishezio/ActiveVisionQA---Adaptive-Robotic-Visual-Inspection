#!/usr/bin/env bash
# Restart the verified local tray demo; no installs or automatic training.
set -euo pipefail
project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"
ocr_model_dir="${AVQA_OCR_MODEL:-outputs/ocr-model-final-01}"
if [[ ! -f "$ocr_model_dir/model.json" ]]; then
  echo "OCR bundle missing: $ocr_model_dir" >&2
  echo 'Generate/train it using README.md, then set AVQA_OCR_MODEL to its directory.' >&2
  exit 1
fi
exec bash scripts/dashboard.sh --ocr-model "$ocr_model_dir" \
  --view-model models/tray_view_selector_v1.json "$@"

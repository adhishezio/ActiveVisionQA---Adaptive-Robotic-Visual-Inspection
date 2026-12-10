#!/usr/bin/env bash
set -eo pipefail
project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"
if [[ ! -x .venv-policy/bin/python ]]; then
  echo 'Create .venv-policy and install requirements-policy.txt; see docs/ADVANCED.md.' >&2
  exit 1
fi
exec .venv-policy/bin/python -m activevisionqa.train_views "$@"

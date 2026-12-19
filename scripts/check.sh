#!/usr/bin/env bash
# The merge gate: run the whole test suite against this checkout's venv.
#
# CI (.github/workflows/tests.yml) runs exactly this, so a green run here is
# what CI will see. Needs the dev extra:  uv sync --locked --extra dev
#
# Usage: bash scripts/check.sh
set -euo pipefail

if [ "$#" -ne 0 ]; then
  echo "usage: bash scripts/check.sh   (takes no arguments)" >&2
  exit 2
fi

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
py="$repo/.venv/Scripts/python.exe"          # Windows venv layout
[ -x "$py" ] || py="$repo/.venv/bin/python"  # POSIX venv layout
if [ ! -x "$py" ]; then
  echo "No venv in $repo/.venv. Create it:" >&2
  echo "  uv venv --python 3.13 && uv sync --locked --extra dev" >&2
  exit 1
fi

# Some hosts (Hermes, IDE terminals) export PYTHONPATH at their own
# site-packages; the venv would then import their pydantic instead of its own.
unset PYTHONPATH

cd "$repo"
exec "$py" -m pytest tests -n 4 -q

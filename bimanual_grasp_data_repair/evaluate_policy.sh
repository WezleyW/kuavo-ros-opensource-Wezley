#!/usr/bin/env bash
set -euo pipefail
research=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec /usr/bin/python3 -Bu "$research/src/eval/auto_eval.py" "$@"

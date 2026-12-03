#!/usr/bin/env bash
set -eo pipefail
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PYTHONPATH="$project${PYTHONPATH:+:$PYTHONPATH}"
exec /usr/bin/python3 -B -m src.repair.container_workflow repair_and_replay "$@"

#!/usr/bin/env bash
set -euo pipefail
research=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
workspace=$(dirname -- "$research")
if [[ -f /.dockerenv ]]; then
  cd "$workspace"
  # Catkin reads positional arguments when sourced. Keep collector flags for Python.
  load_workspace() {
    set +u
    source installed/setup.bash
    source devel/setup.bash
    set -u
  }
  load_workspace
  export ROBOT_VERSION=400062 KUAVO_RUNTIME_PARTITION=0
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
  if [[ -n "${KUAVO_COLLECT_PIDFILE:-}" ]]; then
    printf '%s\n' "$$" > "$KUAVO_COLLECT_PIDFILE"
  fi
  exec python3 src/kuavo_sim_scenarios/scripts/collect_sort_box.py \
    --config "$research/config/collect_data.yaml" "$@"
fi
container=${KUAVO_COLLECT_CONTAINER:-kuavo_container_GPU_4be8c937}
docker inspect "$container" >/dev/null
mount=$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/root/kuavo_ws"}}{{.Source}}{{end}}{{end}}' "$container")
if [[ "$mount" != "$workspace" ]]; then
  echo "Container workspace is $mount; expected $workspace" >&2
  exit 1
fi
if [[ $(docker inspect -f '{{.State.Running}}' "$container") != true ]]; then
  docker start "$container" >/dev/null
fi
if command -v xhost >/dev/null; then xhost +SI:localuser:root >/dev/null; fi
docker exec "$container" nvidia-smi -L >/dev/null
# Keep the shared collection/replay lock directory writable by the host user.
mkdir -p -- "$workspace/rosbag"
pidfile="/tmp/kuavo_auto_collect_$(id -u)_${BASHPID}.pid"
forward_interrupt() {
  docker exec "$container" bash -c \
    'if [[ -s "$1" ]]; then read -r collector_pid < "$1"; kill -INT "$collector_pid"; fi' \
    collect-interrupt "$pidfile" >/dev/null 2>&1 || true
}
trap forward_interrupt INT TERM
docker exec -e DISPLAY="${DISPLAY:-:1}" -e KUAVO_COLLECT_PIDFILE="$pidfile" -e KUAVO_HOST_WORKSPACE="$workspace" "$container" \
  bash /root/kuavo_ws/bimanual_grasp_data_repair/collect_data.sh --host_uid "$(id -u)" --host_gid "$(id -g)" "$@" &
client_pid=$!
status=0
wait "$client_pid" || status=$?
# An interrupted wait can return before the container has flushed its bag.
if kill -0 "$client_pid" 2>/dev/null; then wait "$client_pid" || status=$?; fi
docker exec "$container" rm -f -- "$pidfile" >/dev/null 2>&1 || true
exit "$status"

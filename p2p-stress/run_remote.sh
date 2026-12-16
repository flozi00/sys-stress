#!/usr/bin/env bash
# Run the PCIe / interconnect stress test on a remote GPU host.
#
# The target is NEVER stored in this repository.  Export it for the session:
#
#   export SYS_STRESS_HOST=user@host        # ssh target
#   export SYS_STRESS_PYTHON=~/bench-venv/bin/python   # optional
#
# Then:
#
#   ./run_remote.sh p2p --duration 600
#   ./run_remote.sh all --duration 300 --json results.json
#   ./run_remote.sh system --duration 600
#
# Results are copied back into ./results/ (git-ignored).
set -euo pipefail

: "${SYS_STRESS_HOST:?Set SYS_STRESS_HOST to the ssh target (user@host). It is intentionally not stored in the repo.}"
REMOTE_DIR="${SYS_STRESS_REMOTE_DIR:-sys-stress-p2p}"
REMOTE_PYTHON="${SYS_STRESS_PYTHON:-~/bench-venv/bin/python}"
LOCAL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_DIR="${LOCAL_DIR}/results"
mkdir -p "${OUT_DIR}"

echo ">> syncing ${LOCAL_DIR} -> ${SYS_STRESS_HOST}:${REMOTE_DIR}"
if ssh "${SYS_STRESS_HOST}" 'command -v rsync >/dev/null 2>&1'; then
    rsync -az --delete \
        --exclude results --exclude __pycache__ --exclude '*.pyc' \
        "${LOCAL_DIR}/" "${SYS_STRESS_HOST}:${REMOTE_DIR}/"
else
    # rsync is not installed on every target — fall back to tar over ssh.
    ssh "${SYS_STRESS_HOST}" "mkdir -p ${REMOTE_DIR}"
    tar -C "${LOCAL_DIR}" --exclude results --exclude __pycache__ --exclude '*.pyc' -czf - . \
        | ssh "${SYS_STRESS_HOST}" "tar -C ${REMOTE_DIR} -xzf -"
fi

echo ">> running: p2p_stress.py $*"
# Allow `./run_remote.sh p2p --duration 600` as well as `--mode p2p`.
MODE_ARGS=()
case "${1:-}" in
    p2p|host|single|nccl|system|all) MODE_ARGS=(--mode "$1"); shift ;;
esac
ssh "${SYS_STRESS_HOST}" \
    "cd ${REMOTE_DIR} && ${REMOTE_PYTHON} p2p_stress.py ${MODE_ARGS[*]} $* --json results-${STAMP}.json --log results-${STAMP}.log" \
    | tee "${OUT_DIR}/p2p-stress-${STAMP}.log"

echo ">> fetching JSON report"
scp -q "${SYS_STRESS_HOST}:${REMOTE_DIR}/results-${STAMP}.json" \
    "${OUT_DIR}/p2p-stress-${STAMP}.json"
echo ">> done: ${OUT_DIR}/p2p-stress-${STAMP}.json"

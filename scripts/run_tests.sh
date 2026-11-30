#!/usr/bin/env bash
# QNX Target Test Runner (SSH-based)
set -euo pipefail

QNX_HOST="${QNX_HOST:-qnxuser@127.0.0.1}"
QNX_PORT="${QNX_PORT:-2222}"
REMOTE_DIR="${REMOTE_DIR:-/tmp}"

echo "[run_tests] Running detinfer & ladecide unit tests on ${QNX_HOST}:${QNX_PORT}"
ssh -p "${QNX_PORT}" "${QNX_HOST}" \
  "${REMOTE_DIR}/test_detinfer && ${REMOTE_DIR}/test_ladecide && ${REMOTE_DIR}/ladecided --demo --allow-synthetic"

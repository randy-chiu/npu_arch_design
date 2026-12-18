#!/usr/bin/env bash
# ==============================================================================
# Edge-AI NPU Iter-1 — KV260 On-Board Smoke Bring-up Script (WP-17b)
# Executes: xmutil overlay load -> UIO/udmabuf0 validation -> CSU ID probe
#           -> 2-Layer INT8 MLP Bit-Exact check (LinuxUioBackend == PVBackend)
# ==============================================================================
set -euo pipefail

APP_NAME="${APP_NAME:-npu_kv260_iter1}"
UIO_DEV="${UIO_DEV:-/dev/uio0}"
UDMABUF_DEV="${UDMABUF_DEV:-/dev/udmabuf0}"
BUNDLE_DIR="${1:-./mlp_iter1_bundle}"
SMOKE_BIN="${SMOKE_BIN:-./npu_mlp_smoke}"

echo "=== [Step 1/5] Loading KV260 FPGA Overlay: ${APP_NAME} ==="
if command -v xmutil >/dev/null 2>&1; then
  sudo xmutil unloadapp || true
  sudo xmutil loadapp "${APP_NAME}"
else
  echo "WARN: xmutil not found; assuming PL bitstream + DTBO already loaded."
fi

echo "=== [Step 2/5] Verifying UIO & udmabuf0 Kernel Nodes ==="
test -e "${UIO_DEV}"     || { echo "FAIL: ${UIO_DEV} missing"; exit 1; }
test -e "${UDMABUF_DEV}" || { echo "FAIL: ${UDMABUF_DEV} missing"; exit 1; }

UIO_IDX="$(basename "${UIO_DEV}")"
UIO_NAME="$(cat "/sys/class/uio/${UIO_IDX}/name")"
UIO_ADDR="$(cat "/sys/class/uio/${UIO_IDX}/maps/map0/addr")"
UIO_SIZE="$(cat "/sys/class/uio/${UIO_IDX}/maps/map0/size")"
DMA_SIZE="$(cat /sys/class/u-dma-buf/udmabuf0/size)"

echo "  UIO name = ${UIO_NAME}, addr = ${UIO_ADDR}, size = ${UIO_SIZE}"
echo "  udmabuf0 size = ${DMA_SIZE} bytes"

echo "${UIO_NAME}" | grep -q "edge-npu" || { echo "FAIL: unexpected UIO name ${UIO_NAME}"; exit 1; }
test "${UIO_ADDR}" = "0x00000000a0000000" || { echo "FAIL: expected 0x00000000a0000000, got ${UIO_ADDR}"; exit 1; }
test "${UIO_SIZE}" = "0x0000000000010000" || { echo "FAIL: expected 0x0000000000010000, got ${UIO_SIZE}"; exit 1; }
test "${DMA_SIZE}" = "67108864"           || { echo "FAIL: expected 67108864 (64 MiB), got ${DMA_SIZE}"; exit 1; }

echo "=== [Step 3/5] Probing Global CSU Read-Only Discovery IDs ==="
if [ -x "${SMOKE_BIN}" ]; then
  "${SMOKE_BIN}" --backend uio --dev "${UIO_DEV}" --probe-only
else
  echo "WARN: ${SMOKE_BIN} not found/executable; skipping live runtime execution."
  echo "      Build sw/runtime first, then re-run: $0 <bundle_dir>"
  exit 0
fi

echo "=== [Step 4/5] Running 2-Layer INT8 MLP (LinuxUioBackend vs PVBackend) ==="
test -d "${BUNDLE_DIR}" || { echo "FAIL: Bundle directory ${BUNDLE_DIR} not found"; exit 1; }
"${SMOKE_BIN}" --backend uio --dev "${UIO_DEV}" --bundle "${BUNDLE_DIR}" --out /tmp/uio_out.bin
"${SMOKE_BIN}" --backend pv                     --bundle "${BUNDLE_DIR}" --out /tmp/pv_out.bin

echo "=== [Step 5/5] Bit-Exact Byte Comparison & Hardware IRQ Audit ==="
cmp -s /tmp/uio_out.bin /tmp/pv_out.bin || { echo "FAIL: Bit-exact mismatch between UIO and PV!"; exit 1; }
grep "edge-npu" /proc/interrupts || true
echo "PASS: KV260 Iter-1 Smoke Bring-up 100% Bit-Exact!"

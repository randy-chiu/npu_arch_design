#!/usr/bin/env bash
# Vivado xsim 4-state smoke script (run on x86_64 Linux Vivado host before KV260 bitstream sign-off)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
WORK_DIR="${REPO_ROOT}/build/xsim_smoke"
mkdir -p "${WORK_DIR}"
cd "${WORK_DIR}"

if ! command -v xvlog >/dev/null 2>&1; then
    echo "[SKIP] Vivado xsim (xvlog/xelab/xsim) not installed on this host (expected on macOS)."
    exit 0
fi

SV_SRCS=(
    "${REPO_ROOT}/rtl/common/npu_p1_pkg.sv"
    "${REPO_ROOT}/rtl/global_csu/global_csu.sv"
    "${REPO_ROOT}/rtl/core_frontend/scalar_rf_256x32.sv"
    "${REPO_ROOT}/rtl/core_frontend/core_frontend.sv"
    "${REPO_ROOT}/rtl/tma/axi4_4kb_splitter.sv"
    "${REPO_ROOT}/rtl/tma/tma_top.sv"
    "${REPO_ROOT}/rtl/mxu/acc_dual_bank_32kb.sv"
    "${REPO_ROOT}/rtl/mxu/ibuf_a_diag_8x256b.sv"
    "${REPO_ROOT}/rtl/mxu/mac_pe.sv"
    "${REPO_ROOT}/rtl/mxu/mxu_top.sv"
    "${REPO_ROOT}/rtl/ppu/ppu_top.sv"
    "${REPO_ROOT}/rtl/vector/lut_sram_4kb.sv"
    "${REPO_ROOT}/rtl/vector/vector_top.sv"
    "${REPO_ROOT}/rtl/l1_xbar/sp_sram_512x256.sv"
    "${REPO_ROOT}/rtl/l1_xbar/l1_xbar.sv"
    "${REPO_ROOT}/rtl/soc_top/async_fifo_gray.sv"
    "${REPO_ROOT}/rtl/soc_top/npu_top.sv"
    "${REPO_ROOT}/verif/ut/xsim/tb_xsim_npu_top.sv"
)

xvlog --sv -i "${REPO_ROOT}/rtl/include" -i "${REPO_ROOT}/rtl/common" "${SV_SRCS[@]}"
xelab -debug typical tb_xsim_npu_top -s tb_xsim_npu_top_sim
xsim tb_xsim_npu_top_sim -runall

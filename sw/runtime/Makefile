# Edge-AI NPU Host Runtime & Job-Level NpuHal Makefile (SW-ECO-03)
# Dual-artifact build:
#   - lib_mac        : PVBackend + SimBackend + Core Runtime (zero Linux headers)
#   - lib_kv260      : LinuxUioBackend + PVBackend + Core Runtime (zero Verilator deps)
#   - lib_kv260_so   : Shared library libnpu_runtime_kv260.so for ctypes / board scripts
#   - npu_mlp_smoke  : Standalone CLI tool (PVBackend + LinuxUioBackend, aligns run_kv260_smoke.sh)
#   - test           : Compiles with -Wall -Wextra -Werror and runs all unit & CLI self-tests

CC      ?= clang
CXX     ?= clang++
AR      ?= ar
PYTHON3 ?= python3

BUILD_DIR ?= build

COMMON_INC := -Iinclude -Ihal -Icore
CFLAGS     := -std=c11 -O2 -fPIC -Wall -Wextra -Werror -pedantic $(COMMON_INC)
CXXFLAGS   := -std=c++17 -O2 -fPIC -Wall -Wextra -Werror $(COMMON_INC)
LDFLAGS    := -pthread

CORE_C_SRCS := \
	core/npu_crc32.c \
	core/npub_loader.c \
	core/npu_runtime.c

HAL_COMMON_C_SRCS := \
	hal/csu_mmio_helper.c \
	hal/pv_backend.c \
	hal/linux_uio_backend.c

HAL_SIM_CXX_SRCS := \
	hal/sim_backend.cpp

CORE_OBJS       := $(patsubst %.c,$(BUILD_DIR)/%.o,$(CORE_C_SRCS))
HAL_COMMON_OBJS := $(patsubst %.c,$(BUILD_DIR)/%.o,$(HAL_COMMON_C_SRCS))
HAL_SIM_OBJS    := $(patsubst %.cpp,$(BUILD_DIR)/%.o,$(HAL_SIM_CXX_SRCS))

LIB_MAC      := $(BUILD_DIR)/libnpu_runtime_mac.a
LIB_KV260    := $(BUILD_DIR)/libnpu_runtime_kv260.a
LIB_KV260_SO := $(BUILD_DIR)/libnpu_runtime_kv260.so
TEST_BIN     := $(BUILD_DIR)/test_runtime_unit
SMOKE_BIN    := $(BUILD_DIR)/npu_mlp_smoke

.PHONY: all lib_mac lib_kv260 lib_kv260_so npu_mlp_smoke test clean

all: lib_mac npu_mlp_smoke

$(BUILD_DIR)/core/%.o: core/%.c include/npu_hal.h include/npu_isa_v1.h include/npu_sku_params.h core/npub_loader.h core/npu_crc32.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/hal/%.o: hal/%.c include/npu_hal.h include/npu_isa_v1.h include/npu_sku_params.h hal/npu_hal_internal.h hal/npu_pv_ipc.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/hal/%.o: hal/%.cpp include/npu_hal.h include/npu_isa_v1.h include/npu_sku_params.h hal/npu_hal_internal.h hal/npu_sim_bridge.h
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/tests/%.o: tests/%.cpp include/npu_hal.h core/npub_loader.h core/npu_crc32.h hal/npu_sim_bridge.h hal/npu_hal_internal.h hal/npu_pv_ipc.h
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/tools/%.o: tools/%.cpp include/npu_hal.h hal/npu_hal_internal.h
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

lib_mac: $(LIB_MAC)

$(LIB_MAC): $(CORE_OBJS) $(HAL_COMMON_OBJS) $(HAL_SIM_OBJS)
	@mkdir -p $(dir $@)
	$(AR) rcs $@ $^

lib_kv260: $(LIB_KV260)

$(LIB_KV260): $(CORE_OBJS) $(HAL_COMMON_OBJS)
	@mkdir -p $(dir $@)
	$(AR) rcs $@ $^

lib_kv260_so: $(LIB_KV260_SO)

$(LIB_KV260_SO): $(CORE_OBJS) $(HAL_COMMON_OBJS)
	@mkdir -p $(dir $@)
	$(CC) -shared $^ $(LDFLAGS) -o $@

npu_mlp_smoke: $(SMOKE_BIN)

$(SMOKE_BIN): $(LIB_KV260) $(BUILD_DIR)/tools/npu_mlp_smoke.o
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(BUILD_DIR)/tools/npu_mlp_smoke.o $(LIB_KV260) $(LDFLAGS) -o $@

$(TEST_BIN): $(LIB_MAC) $(BUILD_DIR)/tests/mock_sim_bridge.o $(BUILD_DIR)/tests/test_runtime_unit.o
	$(CXX) $(CXXFLAGS) $(BUILD_DIR)/tests/test_runtime_unit.o $(BUILD_DIR)/tests/mock_sim_bridge.o $(LIB_MAC) $(LDFLAGS) -o $@

test: $(TEST_BIN) $(SMOKE_BIN)
	@mkdir -p $(BUILD_DIR)
	$(PYTHON3) -c "import sys; sys.path.insert(0, '../..'); from sw.compiler.ir.npub_format import pack_npub; import struct; cmd = struct.pack('<QQ', 0xDEADBEEF00000001, 0); wgt = bytes([7]*64); const = bytes([3]*64); open('$(BUILD_DIR)/fixture_valid.npub', 'wb').write(pack_npub(cmd, wgt, const, arena_size=256, kv_size=128, ext_io_min_bytes=(64, 64, 0))); open('$(BUILD_DIR)/fixture_in.bin', 'wb').write(bytes(range(64))); open('$(BUILD_DIR)/fixture_exp.bin', 'wb').write(bytes((i + 7) & 0xFF for i in range(64)))"
	$(TEST_BIN) $(BUILD_DIR)/fixture_valid.npub tests/mock_pv_worker.py
	$(SMOKE_BIN) --help >/dev/null
	$(SMOKE_BIN) --backend pv --worker tests/mock_pv_worker.py --python $(PYTHON3) --probe-only
	$(SMOKE_BIN) --backend pv --worker tests/mock_pv_worker.py --python $(PYTHON3) --npub $(BUILD_DIR)/fixture_valid.npub --input $(BUILD_DIR)/fixture_in.bin --output $(BUILD_DIR)/fixture_out.bin --expected $(BUILD_DIR)/fixture_exp.bin

clean:
	rm -rf $(BUILD_DIR)

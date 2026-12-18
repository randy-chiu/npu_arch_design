# Edge-AI NPU Host Runtime & Job-Level NpuHal Makefile (Iter-1)
# Dual-artifact build:
#   - lib_mac   : PVBackend + SimBackend + Core Runtime (zero Linux headers)
#   - lib_kv260 : LinuxUioBackend + PVBackend + Core Runtime (zero Verilator deps)
#   - test      : Compiles with -Wall -Wextra -Werror and runs all unit & parity self-tests

CC      ?= clang
CXX     ?= clang++
AR      ?= ar
PYTHON3 ?= python3

BUILD_DIR ?= ../../build/sw_runtime

COMMON_INC := -Iinclude -Ihal -Icore
CFLAGS     := -std=c11 -O2 -Wall -Wextra -Werror -pedantic $(COMMON_INC)
CXXFLAGS   := -std=c++17 -O2 -Wall -Wextra -Werror $(COMMON_INC)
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

LIB_MAC   := $(BUILD_DIR)/libnpu_runtime_mac.a
LIB_KV260 := $(BUILD_DIR)/libnpu_runtime_kv260.a
TEST_BIN  := $(BUILD_DIR)/test_runtime_unit

.PHONY: all lib_mac lib_kv260 test clean

all: lib_mac

$(BUILD_DIR)/core/%.o: core/%.c include/npu_hal.h include/npu_isa_v1.h include/npu_sku_params.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/hal/%.o: hal/%.c include/npu_hal.h include/npu_isa_v1.h include/npu_sku_params.h hal/npu_hal_internal.h hal/npu_pv_ipc.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/hal/%.o: hal/%.cpp include/npu_hal.h include/npu_isa_v1.h include/npu_sku_params.h hal/npu_hal_internal.h hal/npu_sim_bridge.h
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/tests/%.o: tests/%.cpp hal/npu_sim_bridge.h hal/npu_hal_internal.h hal/npu_pv_ipc.h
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

$(TEST_BIN): $(LIB_MAC) $(BUILD_DIR)/tests/mock_sim_bridge.o $(BUILD_DIR)/tests/test_runtime_unit.o
	$(CXX) $(CXXFLAGS) $(BUILD_DIR)/tests/test_runtime_unit.o $(BUILD_DIR)/tests/mock_sim_bridge.o $(LIB_MAC) $(LDFLAGS) -o $@

test: $(TEST_BIN)
	@mkdir -p $(BUILD_DIR)
	$(PYTHON3) -c "import sys; sys.path.insert(0, '../..'); from sw.compiler.ir.npub_format import pack_npub; import struct; cmd = struct.pack('<QQ', 0xDEADBEEF00000001, 0); wgt = bytes([7]*64); const = bytes([3]*64); open('$(BUILD_DIR)/fixture_valid.npub', 'wb').write(pack_npub(cmd, wgt, const, arena_size=256, kv_size=128))"
	$(TEST_BIN) $(BUILD_DIR)/fixture_valid.npub tests/mock_pv_worker.py

clean:
	rm -rf $(BUILD_DIR)

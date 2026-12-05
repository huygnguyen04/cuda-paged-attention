# make        everything (needs nvcc)      make cpu    host-only programs (g++ only)
# make test   run all tests                make test-cpu   host-only tests
CXX      ?= g++
NVCC     ?= nvcc
BUILD    ?= build
ARCH     ?= -mavx2 -mfma -mf16c
WARN     := -Wall -Wextra
OPT      := -O3 -fopenmp $(ARCH)
CXXFLAGS := -std=c++17 $(OPT) $(WARN) -Iinclude -MMD -MP
# Native code for sm_80, sm_89 and sm_90, plus PTX that newer GPUs compile at load time.
GENCODE  ?= -gencode arch=compute_80,code=sm_80 -gencode arch=compute_89,code=sm_89 \
            -gencode arch=compute_90,code=sm_90 \
            -gencode arch=compute_80,code=compute_80
NVFLAGS  := -std=c++17 -O3 $(GENCODE) -Iinclude -MMD -MP -Xcompiler "$(OPT) -Wall"
LDLIBS   := -lgomp

CORE_OBJ := $(addprefix $(BUILD)/,cpu_attention.o page_allocator.o trace.o scheduler.o sim_executor.o)
GPU_OBJ  := $(addprefix $(BUILD)/,gpu_attention.o gpu_kvgen.o gpu_executor.o)

CPU_BIN := $(BUILD)/test_cpu $(BUILD)/bench_cpu $(BUILD)/replay_sim
GPU_BIN := $(BUILD)/test_gpu $(BUILD)/bench_gpu $(BUILD)/replay

.PHONY: all cpu test test-cpu test-gpu clean
all: cpu $(GPU_BIN)
cpu: $(CPU_BIN)

$(BUILD):
	mkdir -p $@

$(BUILD)/%.o: src/%.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@
$(BUILD)/%.o: tests/%.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@
$(BUILD)/%.o: bench/%.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@
$(BUILD)/%.o: src/%.cu | $(BUILD)
	$(NVCC) $(NVFLAGS) -c $< -o $@
$(BUILD)/%.o: tests/%.cu | $(BUILD)
	$(NVCC) $(NVFLAGS) -c $< -o $@
$(BUILD)/%.o: bench/%.cu | $(BUILD)
	$(NVCC) $(NVFLAGS) -c $< -o $@

$(BUILD)/test_cpu: $(BUILD)/test_cpu.o $(CORE_OBJ)
	$(CXX) $^ -o $@ $(LDLIBS)
$(BUILD)/bench_cpu: $(BUILD)/bench_cpu.o $(CORE_OBJ)
	$(CXX) $^ -o $@ $(LDLIBS)
$(BUILD)/replay_sim: $(BUILD)/replay_main.o $(BUILD)/gpu_executor_stub.o $(CORE_OBJ)
	$(CXX) $^ -o $@ $(LDLIBS)

$(BUILD)/test_gpu: $(BUILD)/test_gpu.o $(CORE_OBJ) $(GPU_OBJ)
	$(NVCC) $^ -o $@ $(LDLIBS)
$(BUILD)/bench_gpu: $(BUILD)/bench_gpu.o $(CORE_OBJ) $(GPU_OBJ)
	$(NVCC) $^ -o $@ $(LDLIBS)
$(BUILD)/replay: $(BUILD)/replay_main.o $(CORE_OBJ) $(GPU_OBJ)
	$(NVCC) $^ -o $@ $(LDLIBS)

test: test-cpu test-gpu
test-cpu: $(BUILD)/test_cpu
	$(BUILD)/test_cpu
test-gpu: $(BUILD)/test_gpu
	$(BUILD)/test_gpu

clean:
	rm -rf $(BUILD)

-include $(wildcard $(BUILD)/*.d)

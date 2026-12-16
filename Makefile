# quickasr — low-latency speech-to-text runtime (Qwen3-ASR)
# Makefile

CC = gcc
# Override for portable builds, e.g. -march=x86-64-v3
ARCH_FLAGS ?= -march=native
CFLAGS_BASE = -Wall -Wextra -O3 $(ARCH_FLAGS) -ffast-math
LDFLAGS = -lm -lpthread

# Platform detection
UNAME_S := $(shell uname -s)

# Source files
SRCS = qwen_asr.c qwen_asr_kernels.c qwen_asr_kernels_generic.c qwen_asr_kernels_neon.c qwen_asr_kernels_avx.c qwen_asr_audio.c qwen_asr_encoder.c qwen_asr_decoder.c qwen_asr_tokenizer.c qwen_asr_safetensors.c qwen_asr_quantize.c qwen_asr_ggml.c cohere_asr.c cohere_ggml.c
OBJS = $(SRCS:.c=.o)
MAIN = main.c
ifeq ($(OS),Windows_NT)
TARGET = quickasr.exe
else
TARGET = quickasr
endif

# Debug build flags
DEBUG_CFLAGS = -Wall -Wextra -g -O0 -DDEBUG -fsanitize=address

.PHONY: all clean debug info help blas gpu gpu-runtime test test-stream-cache

# Default: show available targets
all: help

help:
	@echo "quickasr — Build Targets"
	@echo ""
	@echo "Choose a backend:"
	@echo "  make blas     - With BLAS acceleration (Accelerate/OpenBLAS)"
	@echo "  make gpu      - blas plus --device gpu (Metal on macOS, Vulkan elsewhere; fetches ggml)"
	@echo ""
	@echo "Other targets:"
	@echo "  make debug    - Debug build with AddressSanitizer"
	@echo "  make test     - Run regression suite (requires ./quickasr and model files)"
	@echo "  make test-stream-cache - Run stream cache on/off equivalence check"
	@echo "  make clean    - Remove build artifacts"
	@echo "  make info     - Show build configuration"
	@echo ""
	@echo "Example: make blas && ./quickasr -d model_dir -i audio.wav"

# =============================================================================
# Backend: blas (Accelerate on macOS, OpenBLAS on Linux and Windows)
# =============================================================================
ifeq ($(UNAME_S),Darwin)
blas: CFLAGS = $(CFLAGS_BASE) -DUSE_BLAS -DACCELERATE_NEW_LAPACK
blas: LDFLAGS += -framework Accelerate
else
# Override to link a custom OpenBLAS
ifeq ($(OS),Windows_NT)
# MSYS2 MinGW shell (UCRT64 / MINGW64)
OPENBLAS_CFLAGS ?= -I$(MINGW_PREFIX)/include/openblas
else
OPENBLAS_CFLAGS ?= -I/usr/include/openblas
endif
OPENBLAS_LIBS ?= -lopenblas
blas: CFLAGS = $(CFLAGS_BASE) -DUSE_BLAS -DUSE_OPENBLAS $(OPENBLAS_CFLAGS)
blas: LDFLAGS := $(OPENBLAS_LIBS) $(LDFLAGS)
endif

# =============================================================================
# Backend: gpu (blas plus --device gpu: Metal on macOS, Vulkan elsewhere, via ggml)
# scripts/build-ggml.sh fetches and builds a pinned ggml in .ggml/;
# GGML_SRC=dir builds a local ggml checkout instead.
# =============================================================================
GGML_OUT ?= .ggml
GGML_INC = $(if $(GGML_SRC),$(GGML_SRC),$(GGML_OUT)/src)/include
GGML_B = $(GGML_OUT)/build
ifeq ($(UNAME_S),Darwin)
gpu: CFLAGS = $(CFLAGS_BASE) -DUSE_BLAS -DACCELERATE_NEW_LAPACK -DUSE_GGML -I$(GGML_INC)
gpu: LDFLAGS += $(GGML_B)/src/libggml.a $(GGML_B)/src/ggml-metal/libggml-metal.a \
                $(GGML_B)/src/libggml-cpu.a $(GGML_B)/src/libggml-base.a \
                -framework Accelerate -framework Metal -framework MetalKit -framework Foundation -lc++
GGML_RUNTIME =
else
# Backends are modules loaded at run time, so a missing Vulkan driver leaves the
# CPU path working; they and libggml are copied next to the binary.
ifeq ($(OS),Windows_NT)
# Import libraries by path, so a -static in OPENBLAS_LIBS doesn't hide them
GGML_LIBS = $(GGML_B)/src/libggml.dll.a $(GGML_B)/src/libggml-base.dll.a
else
GGML_LIBS = -L$(GGML_B)/src -L$(GGML_B)/bin -lggml -lggml-base
endif
gpu: CFLAGS = $(CFLAGS_BASE) -DUSE_BLAS -DUSE_OPENBLAS $(OPENBLAS_CFLAGS) -DUSE_GGML -DGGML_BACKEND_DL -I$(GGML_INC)
gpu: LDFLAGS := $(OPENBLAS_LIBS) $(GGML_LIBS) $(LDFLAGS)
GGML_RUNTIME = $(wildcard $(GGML_B)/src/libggml*.so $(GGML_B)/bin/libggml*.so $(GGML_B)/bin/ggml*.dll)
endif
gpu:
	@GGML_SRC="$(GGML_SRC)" scripts/build-ggml.sh $(GGML_OUT)
	@$(MAKE) clean
	@$(MAKE) $(TARGET) CFLAGS="$(CFLAGS)" LDFLAGS="$(LDFLAGS)"
	@$(MAKE) --no-print-directory gpu-runtime
	@echo ""
	@echo "Built with BLAS + GPU (ggml) backend"

# Evaluated after the ggml build, so the wildcard sees its outputs.
gpu-runtime:
	@$(if $(strip $(GGML_RUNTIME)),cp $(GGML_RUNTIME) .,true)

blas:
	@$(MAKE) clean
	@$(MAKE) $(TARGET) CFLAGS="$(CFLAGS)" LDFLAGS="$(LDFLAGS)"
	@echo ""
	@echo "Built with BLAS backend"

# =============================================================================
# Build rules
# =============================================================================
# The ggml libraries sit next to the binary. Added here, not in LDFLAGS: the
# recursive make passes LDFLAGS through the shell, which would expand $ORIGIN.
ifneq ($(UNAME_S),Darwin)
ifneq ($(OS),Windows_NT)
GGML_RPATH = $(if $(findstring -DUSE_GGML,$(CFLAGS)),-Wl$(comma)-rpath$(comma)'$$ORIGIN')
endif
endif
comma := ,

$(TARGET): $(OBJS) main.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS) $(GGML_RPATH)

%.o: %.c qwen_asr.h qwen_asr_kernels.h
	$(CC) $(CFLAGS) -c -o $@ $<

# Debug build
debug: CFLAGS = $(DEBUG_CFLAGS)
debug: LDFLAGS += -fsanitize=address
debug:
	@$(MAKE) clean
	@$(MAKE) $(TARGET) CFLAGS="$(CFLAGS)" LDFLAGS="$(LDFLAGS)"

# =============================================================================
# Utilities
# =============================================================================
clean:
	rm -f $(OBJS) main.o quickasr quickasr.exe libggml*.so* ggml*.dll

info:
	@echo "Platform: $(UNAME_S)"
	@echo "Compiler: $(CC)"
	@echo ""
ifeq ($(UNAME_S),Darwin)
	@echo "Backend: blas (Apple Accelerate)"
else
	@echo "Backend: blas (OpenBLAS)"
endif

test:
	./asr_regression.py --binary ./quickasr --model-dir qwen3-asr-1.7b

# =============================================================================
# Dependencies
# =============================================================================
qwen_asr.o: qwen_asr.c qwen_asr.h qwen_asr_kernels.h qwen_asr_safetensors.h qwen_asr_audio.h qwen_asr_tokenizer.h
qwen_asr_kernels.o: qwen_asr_kernels.c qwen_asr_kernels.h qwen_asr_kernels_impl.h
qwen_asr_kernels_generic.o: qwen_asr_kernels_generic.c qwen_asr_kernels_impl.h
qwen_asr_kernels_neon.o: qwen_asr_kernels_neon.c qwen_asr_kernels_impl.h
qwen_asr_kernels_avx.o: qwen_asr_kernels_avx.c qwen_asr_kernels_impl.h
qwen_asr_audio.o: qwen_asr_audio.c qwen_asr_audio.h
qwen_asr_encoder.o: qwen_asr_encoder.c qwen_asr.h qwen_asr_kernels.h qwen_asr_safetensors.h
qwen_asr_decoder.o: qwen_asr_decoder.c qwen_asr.h qwen_asr_kernels.h qwen_asr_safetensors.h
qwen_asr_tokenizer.o: qwen_asr_tokenizer.c qwen_asr_tokenizer.h
qwen_asr_safetensors.o: qwen_asr_safetensors.c qwen_asr_safetensors.h
main.o: main.c qwen_asr.h qwen_asr_kernels.h

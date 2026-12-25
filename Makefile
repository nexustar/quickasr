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
SRCS = qwen_asr.c qwen_asr_kernels.c qwen_asr_kernels_generic.c qwen_asr_kernels_neon.c qwen_asr_kernels_avx.c qwen_asr_audio.c qwen_asr_encoder.c qwen_asr_decoder.c qwen_asr_tokenizer.c qwen_asr_safetensors.c qwen_asr_quantize.c qwen_asr_ggml.c cohere_asr.c cohere_ggml.c quickasr_gguf.c quickasr_log.c quickasr_proc.c quickasr_models.c
OBJS = $(SRCS:.c=.o)
MAIN = main.c
ifeq ($(OS),Windows_NT)
TARGET = quickasr.exe
else
TARGET = quickasr
endif

# Debug build flags
DEBUG_CFLAGS = -Wall -Wextra -g -O0 -DDEBUG -fsanitize=address

.PHONY: all clean debug info help blas gpu gpu-runtime test test-stream-cache lib gpu-lib libs install sdk-test examples

# Default: show available targets
all: help

help:
	@echo "quickasr — Build Targets"
	@echo ""
	@echo "Choose a backend:"
	@echo "  make blas     - With BLAS acceleration (Accelerate/OpenBLAS)"
	@echo "  make gpu      - blas plus --device gpu (Metal on macOS, Vulkan elsewhere; fetches ggml)"
	@echo ""
	@echo "C library (quickasr.h; these also build the CLI):"
	@echo "  make lib      - libquickasr, static and shared, blas backend"
	@echo "  make gpu-lib  - the same with the gpu backend"
	@echo "  make install  - install the header, libraries and quickasr.pc (PREFIX=/usr/local)"
	@echo "  make sdk-test - build and run tests/sdk_test (MODEL=model_dir)"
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
blas lib: CFLAGS = $(CFLAGS_BASE) -DUSE_BLAS -DACCELERATE_NEW_LAPACK
blas lib: LDFLAGS += -framework Accelerate
else
# Override to link a custom OpenBLAS
ifeq ($(OS),Windows_NT)
# MSYS2 MinGW shell (UCRT64 / MINGW64)
OPENBLAS_CFLAGS ?= -I$(MINGW_PREFIX)/include/openblas
else
OPENBLAS_CFLAGS ?= -I/usr/include/openblas
endif
OPENBLAS_LIBS ?= -lopenblas
blas lib: CFLAGS = $(CFLAGS_BASE) -DUSE_BLAS -DUSE_OPENBLAS $(OPENBLAS_CFLAGS)
blas lib: LDFLAGS := $(OPENBLAS_LIBS) $(LDFLAGS)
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
gpu gpu-lib: CFLAGS = $(CFLAGS_BASE) -DUSE_BLAS -DACCELERATE_NEW_LAPACK -DUSE_GGML -I$(GGML_INC)
gpu gpu-lib: LDFLAGS += $(GGML_B)/src/libggml.a $(GGML_B)/src/ggml-metal/libggml-metal.a \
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
# -ldl: dladdr (finds the backend modules next to the binary or library), glibc < 2.34
GGML_LIBS = -L$(GGML_B)/src -L$(GGML_B)/bin -lggml -lggml-base -ldl
endif
gpu gpu-lib: CFLAGS = $(CFLAGS_BASE) -DUSE_BLAS -DUSE_OPENBLAS $(OPENBLAS_CFLAGS) -DUSE_GGML -DGGML_BACKEND_DL -I$(GGML_INC)
gpu gpu-lib: LDFLAGS := $(OPENBLAS_LIBS) $(GGML_LIBS) $(LDFLAGS)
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
# C library: libquickasr (public API in quickasr.h)
# The shared library exports only the quickasr_* functions. A static link
# needs the backend's libraries too: Libs.private in quickasr.pc.
# =============================================================================
VERSION ?= $(patsubst v%,%,$(shell git describe --tags --always --dirty 2>/dev/null || echo dev))
PREFIX ?= /usr/local
LIB_STATIC = libquickasr.a
ifeq ($(UNAME_S),Darwin)
LIB_SHARED = libquickasr.dylib
# Only the API: not the symbols of the static ggml linked in
LIB_SHARED_FLAGS = -dynamiclib -install_name @rpath/$(LIB_SHARED) '-Wl,-exported_symbol,_quickasr_*'
LIB_PIC =
else ifeq ($(OS),Windows_NT)
LIB_SHARED = quickasr.dll
LIB_SHARED_FLAGS = -shared -Wl,--out-implib,libquickasr.dll.a
LIB_PIC =
else
LIB_SHARED = libquickasr.so
# --exclude-libs: nor those of the static OpenBLAS
LIB_SHARED_FLAGS = -shared -Wl,-soname,$(LIB_SHARED) -Wl,--exclude-libs,ALL
LIB_PIC = -fPIC
endif
LIB_CFLAGS = $(LIB_PIC) -fvisibility=hidden
LIB_OBJS = $(OBJS) quickasr_api.o

lib:
	@$(MAKE) clean
	@$(MAKE) $(TARGET) libs CFLAGS="$(CFLAGS) $(LIB_CFLAGS)" LDFLAGS="$(LDFLAGS)"
	@echo ""
	@echo "Built $(LIB_STATIC) and $(LIB_SHARED) (BLAS backend)"

gpu-lib:
	@GGML_SRC="$(GGML_SRC)" scripts/build-ggml.sh $(GGML_OUT)
	@$(MAKE) clean
	@$(MAKE) $(TARGET) libs CFLAGS="$(CFLAGS) $(LIB_CFLAGS)" LDFLAGS="$(LDFLAGS)"
	@$(MAKE) --no-print-directory gpu-runtime
	@echo ""
	@echo "Built $(LIB_STATIC) and $(LIB_SHARED) (BLAS + GPU backend)"

libs: $(LIB_STATIC) $(LIB_SHARED) quickasr.pc

$(LIB_STATIC): $(LIB_OBJS)
	rm -f $@
	ar rcs $@ $^

$(LIB_SHARED): $(LIB_OBJS)
	$(CC) $(CFLAGS) $(LIB_SHARED_FLAGS) -o $@ $^ $(LDFLAGS) $(GGML_RPATH)

quickasr_api.o: quickasr_api.c quickasr.h qwen_asr.h qwen_asr_audio.h qwen_asr_kernels.h cohere_asr.h
	$(CC) $(CFLAGS) -DQUICKASR_BUILD -DQUICKASR_VERSION_STR='"$(VERSION)"' -c -o $@ $<

# Libs.private: what a static link needs besides libquickasr.a
quickasr.pc:
	@printf '%s\n' 'prefix=$(PREFIX)' 'libdir=$${prefix}/lib' 'includedir=$${prefix}/include' '' \
		'Name: quickasr' 'Description: Low-latency speech-to-text runtime (Qwen3-ASR, Cohere Transcribe)' \
		'Version: $(VERSION)' 'Cflags: -I$${includedir}' 'Libs: -L$${libdir} -lquickasr' \
		'Libs.private: $(strip $(LDFLAGS))' > $@

install: $(LIB_STATIC) $(LIB_SHARED) quickasr.pc
	install -d $(DESTDIR)$(PREFIX)/include $(DESTDIR)$(PREFIX)/lib/pkgconfig
	install -m 644 quickasr.h $(DESTDIR)$(PREFIX)/include/
	install -m 644 $(LIB_STATIC) $(DESTDIR)$(PREFIX)/lib/
	install -m 755 $(LIB_SHARED) $(DESTDIR)$(PREFIX)/lib/
	install -m 644 quickasr.pc $(DESTDIR)$(PREFIX)/lib/pkgconfig/

# Programs on the C API, linked with the static library (make lib first)
SDK_LDFLAGS = $(shell sed -n 's/^Libs.private: //p' quickasr.pc 2>/dev/null)
examples: examples/c/transcribe
examples/c/transcribe: examples/c/transcribe.c quickasr.h $(LIB_STATIC)
	$(CC) -O2 -Wall -Wextra -I. -o $@ $< $(LIB_STATIC) $(SDK_LDFLAGS)

tests/sdk_test: tests/sdk_test.c quickasr.h $(LIB_STATIC)
	$(CC) -O2 -Wall -Wextra -I. -o $@ $< $(LIB_STATIC) $(SDK_LDFLAGS)

MODEL ?= qwen3-asr-0.6b
sdk-test: tests/sdk_test
	./tests/sdk_test $(MODEL) samples/jfk.wav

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

%.o: %.c qwen_asr.h qwen_asr_kernels.h quickasr_log.h quickasr_draft.h
	$(CC) $(CFLAGS) -c -o $@ $<

# GPU build on macOS: links in ggml's pre-compiled Metal shaders
METALLIB_DIR = $(abspath $(GGML_B))/bin
qwen_asr_ggml.o: qwen_asr_ggml.c qwen_asr.h qwen_asr_kernels.h quickasr_log.h qwen_asr_ggml.h
	$(CC) $(CFLAGS) $(if $(and $(findstring -DUSE_GGML,$(CFLAGS)),$(filter Darwin,$(UNAME_S))),-DQUICKASR_METALLIB_DIR='"$(METALLIB_DIR)"') -c -o $@ $<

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
	rm -f quickasr_api.o libquickasr.a libquickasr.dylib libquickasr.so quickasr.dll libquickasr.dll.a quickasr.pc
	rm -f examples/c/transcribe tests/sdk_test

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
qwen_asr_kernels_generic.o: qwen_asr_kernels_generic.c qwen_asr_kernels_impl.h qwen_asr_kernels.h
qwen_asr_kernels_neon.o: qwen_asr_kernels_neon.c qwen_asr_kernels_impl.h qwen_asr_kernels.h
qwen_asr_kernels_avx.o: qwen_asr_kernels_avx.c qwen_asr_kernels_impl.h qwen_asr_kernels.h
qwen_asr_audio.o: qwen_asr_audio.c qwen_asr_audio.h
qwen_asr_encoder.o: qwen_asr_encoder.c qwen_asr.h qwen_asr_kernels.h qwen_asr_safetensors.h
qwen_asr_decoder.o: qwen_asr_decoder.c qwen_asr.h qwen_asr_kernels.h qwen_asr_safetensors.h
qwen_asr_tokenizer.o: qwen_asr_tokenizer.c qwen_asr_tokenizer.h quickasr_gguf.h
qwen_asr_safetensors.o: qwen_asr_safetensors.c qwen_asr_safetensors.h qwen_asr_kernels.h quickasr_gguf.h
quickasr_gguf.o: quickasr_gguf.c quickasr_gguf.h qwen_asr_safetensors.h qwen_asr.h qwen_asr_kernels.h
main.o: main.c qwen_asr.h qwen_asr_kernels.h quickasr_gguf.h
cohere_asr.o: cohere_asr.c cohere_asr.h cohere_asr_impl.h qwen_asr.h qwen_asr_kernels.h qwen_asr_safetensors.h quickasr_gguf.h
cohere_ggml.o: cohere_ggml.c cohere_asr_impl.h qwen_asr.h qwen_asr_kernels.h qwen_asr_ggml.h

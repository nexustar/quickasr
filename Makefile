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
SRCS = $(addprefix src/,qwen_asr.c quickasr_kernels.c quickasr_kernels_generic.c quickasr_kernels_neon.c quickasr_kernels_avx.c quickasr_audio.c quickasr_resample.c qwen_encoder.c qwen_decoder.c qwen_tokenizer.c quickasr_safetensors.c qwen_ggml.c cohere_asr.c cohere_ggml.c quickasr_gguf.c quickasr_log.c quickasr_fs.c quickasr_proc.c quickasr_models.c quickasr_sha256.c quickasr_lang.c quickasr_cpu.c quickasr_subtitle.c)
HDRS = $(wildcard src/*.h cli/*.h cli/vendor/*.h)
OBJS = $(SRCS:.c=.o)
CLI_OBJS = cli/main.o cli/audio.o cli/decode.o
ifeq ($(OS),Windows_NT)
TARGET = quickasr.exe
else
TARGET = quickasr
endif

# Debug build flags
DEBUG_CFLAGS = -Wall -Wextra -g -O0 -DDEBUG -fsanitize=address

.PHONY: all clean debug info help blas gpu test test-stream-cache lib gpu-lib libs install sdk-test examples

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
else
# Static too, and the Vulkan loader is opened at run time (scripts/ggml-vulkan-loader.patch):
# nothing to ship next to the binary, and without a Vulkan driver it runs on the CPU.
# By path: MinGW's have no lib prefix
GGML_A = $(if $(filter Windows_NT,$(OS)),,lib)
GGML_LIBS = $(GGML_B)/src/$(GGML_A)ggml.a $(GGML_B)/src/ggml-vulkan/$(GGML_A)ggml-vulkan.a \
            $(GGML_B)/src/$(GGML_A)ggml-cpu.a $(GGML_B)/src/$(GGML_A)ggml-base.a \
            $(GGML_B)/vk-shaderc/lib/Release/$(GGML_A)shaderc_combined.a -lstdc++ \
            $(if $(filter Windows_NT,$(OS)),,-ldl)
gpu gpu-lib: CFLAGS = $(CFLAGS_BASE) -DUSE_BLAS -DUSE_OPENBLAS $(OPENBLAS_CFLAGS) -DUSE_GGML -I$(GGML_INC)
gpu gpu-lib: LDFLAGS := $(OPENBLAS_LIBS) $(GGML_LIBS) $(LDFLAGS)
endif
gpu:
	@GGML_SRC="$(GGML_SRC)" scripts/build-ggml.sh $(GGML_OUT)
	@$(MAKE) clean
	@$(MAKE) $(TARGET) CFLAGS="$(CFLAGS)" LDFLAGS="$(LDFLAGS)"
	@echo ""
	@echo "Built with BLAS + GPU (ggml) backend"

blas:
	@$(MAKE) clean
	@$(MAKE) $(TARGET) CFLAGS="$(CFLAGS)" LDFLAGS="$(LDFLAGS)"
	@echo ""
	@echo "Built with BLAS backend"

# =============================================================================
# C library: libquickasr (public API in quickasr.h)
# Both libraries define only the quickasr_* functions (not the static one on Windows).
# A static link needs system libraries too: Libs.private in quickasr.pc.
# =============================================================================
# In a release build the tag from CI: MSYS2 there has no git
VERSION ?= $(patsubst v%,%,$(if $(filter tag,$(GITHUB_REF_TYPE)),$(GITHUB_REF_NAME),$(shell git describe --tags --always --dirty 2>/dev/null || echo dev)))
VERSION_DEF = -DQUICKASR_VERSION_STR='"$(VERSION)"'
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
# glibc before 2.31 with -ffast-math turns expf into __expf_finite, which later ones do not
# link: undone, for the static library
LIB_PIC = -fPIC -U__FINITE_MATH_ONLY__
endif
# -fno-common: a tentative definition (int x;) would stay visible in $(LIB_STATIC)
LIB_CFLAGS = $(LIB_PIC) -fvisibility=hidden -fno-common
LIB_OBJS = $(OBJS) src/quickasr_api.o

# Node-API addon of the npm package (bindings/node/quickasr_node.c), built with the
# libraries when the Node-API headers are found: NODE_API_INC, by default
# those of the node on PATH (CI passes the node-api-headers package's).
NODE_API_INC ?= $(shell node -p "require('path').join(process.execPath, '..', '..', 'include', 'node')" 2>/dev/null)
NODE_ADDON = $(if $(wildcard $(NODE_API_INC)/node_api.h),quickasr.node)
ifeq ($(UNAME_S),Darwin)
NODE_ADDON_FLAGS = -bundle -undefined dynamic_lookup '-Wl,-exported_symbol,_napi_register_module_v*' \
                   '-Wl,-exported_symbol,_node_api_module_get_api_version_v*'
NODE_ADDON_SRCS = bindings/node/quickasr_node.c
else ifeq ($(OS),Windows_NT)
NODE_ADDON_FLAGS = -shared
NODE_ADDON_SRCS = bindings/node/quickasr_node.c bindings/node/quickasr_node_win.c
else
# nodelete: Node unloads the addon with the last worker that used it, and ggml
# aborts when it is loaded a second time
NODE_ADDON_FLAGS = -shared -Wl,--exclude-libs,ALL -Wl,-z,nodelete
NODE_ADDON_SRCS = bindings/node/quickasr_node.c
endif

# What the npm and Python packages of a platform hold (scripts/build-lib.sh, PACKAGE=1),
# in pkg/: one library, with the CLI's code in it, that the small CLI and addon next to
# it share.
PKG = pkg/$(LIB_SHARED) pkg/$(TARGET) $(NODE_ADDON:%=pkg/%)
PKG_OBJS = $(LIB_OBJS) cli/audio.o cli/decode.o cli/main_lib.o
ifeq ($(UNAME_S),Darwin)
PKG_LINK = pkg/$(LIB_SHARED) -Wl,-rpath,@loader_path
else ifeq ($(OS),Windows_NT)
PKG_LINK = pkg/libquickasr.dll.a -static-libgcc
else
PKG_LINK = pkg/$(LIB_SHARED) -Wl,-rpath,'$$ORIGIN'
endif

lib:
	@$(MAKE) clean
	@$(MAKE) $(TARGET) libs $(NODE_ADDON) $(if $(PACKAGE),$(PKG)) CFLAGS="$(CFLAGS) $(LIB_CFLAGS)" LDFLAGS="$(LDFLAGS)"
	@echo ""
	@echo "Built $(LIB_STATIC) and $(LIB_SHARED) $(NODE_ADDON) (BLAS backend)"

gpu-lib:
	@GGML_SRC="$(GGML_SRC)" scripts/build-ggml.sh $(GGML_OUT)
	@$(MAKE) clean
	@$(MAKE) $(TARGET) libs $(NODE_ADDON) $(if $(PACKAGE),$(PKG)) CFLAGS="$(CFLAGS) $(LIB_CFLAGS)" LDFLAGS="$(LDFLAGS)"
	@echo ""
	@echo "Built $(LIB_STATIC) and $(LIB_SHARED) $(NODE_ADDON) (BLAS + GPU backend)"

libs: $(LIB_STATIC) $(LIB_SHARED) quickasr.pc

quickasr.node: $(LIB_OBJS) $(NODE_ADDON_SRCS) src/quickasr.h
	$(CC) $(CFLAGS) -Isrc -I$(NODE_API_INC) $(NODE_ADDON_FLAGS) -o $@ $(NODE_ADDON_SRCS) $(LIB_OBJS) $(LDFLAGS)

cli/main.o: cli/main.c $(HDRS)
	$(CC) $(CFLAGS) $(VERSION_DEF) -Isrc -c -o $@ $<

cli/main_lib.o: cli/main.c $(HDRS)
	$(CC) $(CFLAGS) $(VERSION_DEF) -DQUICKASR_CLI_IN_LIB -Isrc -c -o $@ $<

pkg/$(LIB_SHARED): $(PKG_OBJS)
	@mkdir -p pkg
	$(CC) $(CFLAGS) $(subst libquickasr.dll.a,pkg/libquickasr.dll.a,$(LIB_SHARED_FLAGS)) -o $@ $^ $(LDFLAGS)

pkg/$(TARGET): cli/launcher.c pkg/$(LIB_SHARED)
	$(CC) -O2 -Wall -o $@ $< $(PKG_LINK)

pkg/quickasr.node: $(NODE_ADDON_SRCS) src/quickasr.h pkg/$(LIB_SHARED)
	$(CC) $(CFLAGS) -Isrc -I$(NODE_API_INC) $(NODE_ADDON_FLAGS) -o $@ $(NODE_ADDON_SRCS) $(PKG_LINK) -lm

# One object with what it needs of the static libraries (ggml, a static OpenBLAS), that
# defines only the API: a program can link another ggml too. Not on Windows: inline C++
# functions made local in a COFF object clash with libstdc++'s.
LIB_DEPS = $(filter %.a,$(LDFLAGS))
# What a newer GCC on an older system (Red Hat's gcc-toolset, manylinux) needs beyond the
# system's libstdc++: linked in, as programs link the library elsewhere
LIBSTDCXX_NONSHARED = $(wildcard $(shell $(CC) -print-file-name=libstdc++_nonshared.a))
$(LIB_STATIC): $(LIB_OBJS)
	rm -f $@
ifeq ($(UNAME_S),Darwin)
	$(CC) $(CFLAGS) -r -nostdlib '-Wl,-exported_symbol,_quickasr_*' -o libquickasr.o $^ $(LIB_DEPS)
	ar rcs $@ libquickasr.o
	rm libquickasr.o
else ifeq ($(OS),Windows_NT)
	ar rcs $@ $^
else
	$(CC) $(CFLAGS) -r -nostdlib -Wl,--force-group-allocation -o libquickasr.o $^ -Wl,--start-group $(LIB_DEPS) $(LIBSTDCXX_NONSHARED) -Wl,--end-group
	scripts/hide-symbols.sh libquickasr.o
	ar rcs $@ libquickasr.o
	rm libquickasr.o
endif

$(LIB_SHARED): $(LIB_OBJS)
	$(CC) $(CFLAGS) $(LIB_SHARED_FLAGS) -o $@ $^ $(LDFLAGS)

src/quickasr_api.o: src/quickasr_api.c $(HDRS)
	$(CC) $(CFLAGS) -DQUICKASR_BUILD $(VERSION_DEF) -c -o $@ $<

# Libs.private: what a static link needs besides libquickasr.a
quickasr.pc:
	@printf '%s\n' 'prefix=$(PREFIX)' 'libdir=$${prefix}/lib' 'includedir=$${prefix}/include' '' \
		'Name: quickasr' 'Description: Low-latency speech-to-text runtime (Qwen3-ASR, Cohere Transcribe)' \
		'Version: $(VERSION)' 'Cflags: -I$${includedir}' 'Libs: -L$${libdir} -lquickasr' \
		'Libs.private: $(strip $(if $(filter Windows_NT,$(OS)),$(LDFLAGS),$(filter-out %.a,$(LDFLAGS))))' > $@

install: $(LIB_STATIC) $(LIB_SHARED) quickasr.pc
	install -d $(DESTDIR)$(PREFIX)/include $(DESTDIR)$(PREFIX)/lib/pkgconfig
	install -m 644 src/quickasr.h $(DESTDIR)$(PREFIX)/include/
	install -m 644 $(LIB_STATIC) $(DESTDIR)$(PREFIX)/lib/
	install -m 755 $(LIB_SHARED) $(DESTDIR)$(PREFIX)/lib/
ifeq ($(UNAME_S),Darwin)
	install_name_tool -id $(PREFIX)/lib/$(LIB_SHARED) $(DESTDIR)$(PREFIX)/lib/$(LIB_SHARED)
endif
	sed 's|^prefix=.*|prefix=$(PREFIX)|' quickasr.pc > $(DESTDIR)$(PREFIX)/lib/pkgconfig/quickasr.pc

# Programs on the C API, linked with the static library (make lib first)
SDK_LDFLAGS = $(shell sed -n 's/^Libs.private: //p' quickasr.pc 2>/dev/null)
examples: examples/c/transcribe
examples/c/transcribe: examples/c/transcribe.c src/quickasr.h $(LIB_STATIC)
	$(CC) -O2 -Wall -Wextra -Isrc -o $@ $< $(LIB_STATIC) $(SDK_LDFLAGS)

tests/sdk_test: tests/sdk_test.c src/quickasr.h $(LIB_STATIC)
	$(CC) -O2 -Wall -Wextra -Isrc -o $@ $< $(LIB_STATIC) $(SDK_LDFLAGS)

tests/resample_test: tests/resample_test.c src/quickasr_resample.c src/quickasr_resample.h
	$(CC) $(CFLAGS_BASE) -Isrc -o $@ tests/resample_test.c src/quickasr_resample.c -lm

# An internal function, which the library hides: from the objects make lib left
KERNEL_OBJS = $(filter src/quickasr_kernels%,$(OBJS)) src/quickasr_log.o
tests/silu_test: tests/silu_test.c src/quickasr_kernels.h $(LIB_STATIC)
	$(CC) -O2 -Wall -Wextra -Isrc -o $@ $< $(KERNEL_OBJS) $(SDK_LDFLAGS)

MODEL ?= qwen3-asr-0.6b
sdk-test: tests/sdk_test tests/resample_test tests/silu_test
	./tests/resample_test
	./tests/silu_test
	./tests/sdk_test $(MODEL) samples/jfk.wav

# =============================================================================
# Build rules
# =============================================================================
$(TARGET): $(OBJS) $(CLI_OBJS)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

%.o: %.c $(HDRS)
	$(CC) $(CFLAGS) -Isrc -c -o $@ $<

# GPU build on macOS: links in ggml's pre-compiled Metal shaders
METALLIB_DIR = $(abspath $(GGML_B))/bin
src/qwen_ggml.o: src/qwen_ggml.c $(HDRS)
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
	rm -f $(OBJS) $(CLI_OBJS) quickasr quickasr.exe
	rm -f src/quickasr_api.o libquickasr.a libquickasr.dylib libquickasr.so quickasr.dll libquickasr.dll.a quickasr.pc quickasr.node
	rm -f examples/c/transcribe tests/sdk_test tests/resample_test tests/silu_test cli/main_lib.o
	rm -rf pkg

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
	./tests/asr_regression.py --binary ./quickasr --model-dir qwen3-asr-1.7b

// Compiles the C library in src/ (at the repository root, like Cargo.toml) with the
// flags of the release builds: Accelerate on macOS, OpenBLAS (pkg-config)
// elsewhere; x86-64-v3 on x86_64. CFLAGS=-march=native tunes it to this machine.
// With the `gpu` feature, also builds ggml (scripts/build-ggml.sh) and links it in. With the
// `system` feature, links an installed libquickasr instead; with QUICKASR_DIR, the one of a
// GitHub release (libquickasr-<version>-<platform>), the only way for the MSVC toolchain.

use std::path::{Path, PathBuf};
use std::process::Command;

/// The library's C files and headers: all of src/, as cgo takes them.
fn sources(src: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(src)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "c" || x == "h"))
        .collect();
    v.sort();
    v
}

/// Runs a build step; its output shows when the build fails.
fn run(what: &str, cmd: &mut Command) {
    match cmd.status() {
        Ok(s) if s.success() => {}
        Ok(s) => panic!("{what} failed ({s})"),
        Err(e) => panic!("{what}: cannot run {:?}: {e}", cmd.get_program()),
    }
}

/// Builds ggml with its GPU backend (Metal on macOS, else Vulkan) in `out` and sets up `b`
/// for the GPU path.
fn build_ggml(b: &mut cc::Build, root: &Path, out: &Path, os: &str, arch: &str) {
    println!("cargo:rerun-if-env-changed=GGML_SRC");
    println!("cargo:rerun-if-env-changed=MACOSX_DEPLOYMENT_TARGET");
    let scripts = root.join("scripts");
    let script = scripts.join("build-ggml.sh");
    println!("cargo:rerun-if-changed={}", script.display());
    println!("cargo:rerun-if-changed={}", scripts.join("hide-symbols.sh").display());
    for e in std::fs::read_dir(&scripts).unwrap() {
        let p = e.unwrap().path();
        if p.extension().is_some_and(|x| x == "patch") && p.file_name().unwrap().to_string_lossy().starts_with("ggml-") {
            println!("cargo:rerun-if-changed={}", p.display());
        }
    }
    let metal = os == "macos"
        && Command::new("xcrun").args(["-sdk", "macosx", "metal", "--version"]).output().is_ok_and(|o| o.status.success());
    if os == "macos" && !metal {
        println!(
            "cargo:warning=no Metal Toolchain (xcodebuild -downloadComponent MetalToolchain): \
             the first GPU run will compile the shaders, which takes some seconds"
        );
    }
    // Tentative definitions (int x;) would stay visible in link_with_ggml()
    b.flag("-fno-common");
    let mut cmd = Command::new("bash");
    cmd.arg(unix_path(&script)).arg(unix_path(out));
    if os == "macos" {
        cmd.env("QUICKASR_METAL_SOURCE", if metal { "0" } else { "1" })
            .env("CMAKE_OSX_ARCHITECTURES", if arch == "aarch64" { "arm64" } else { arch });
    }
    run("building ggml (scripts/build-ggml.sh; needs CMake, on Linux and Windows patch and Python too)", &mut cmd);
    let src = std::env::var_os("GGML_SRC").filter(|s| !s.is_empty()).map_or(out.join("src"), PathBuf::from);
    b.include(src.join("include")).define("USE_GGML", None);
    if metal {
        b.define("QUICKASR_METALLIB_DIR", Some(format!("\"{}\"", out.join("build/bin").display()).as_str()));
    }
}

/// With forward slashes, for bash on Windows (MSYS2).
fn unix_path(p: &Path) -> String {
    let s = p.to_str().expect("the path is not UTF-8");
    if cfg!(windows) { s.trim_start_matches(r"\\?\").replace('\\', "/") } else { s.to_string() }
}

/// Makes libquickasr.a of `lib` and ggml, except on Windows as one object that defines only the
/// quickasr_* functions, so that a program can have another ggml too (whisper-rs, llama-cpp-2).
fn link_with_ggml(b: &cc::Build, root: &Path, lib: &Path, ggml: &Path, out: &Path, os: &str) {
    let build = ggml.join("build");
    println!("cargo:rustc-link-search=native={}", out.display());
    if os == "windows" {
        // Not hidden: a COFF object's inline C++ functions made local clash with libstdc++'s
        println!("cargo:rustc-link-lib=static=quickasr_c");
        for (dir, name) in [
            ("src", "ggml"),
            ("src/ggml-vulkan", "ggml-vulkan"),
            ("src", "ggml-cpu"),
            ("src", "ggml-base"),
            ("vk-shaderc/lib/Release", "shaderc_combined"),
        ] {
            println!("cargo:rustc-link-search=native={}", build.join(dir).display());
            println!("cargo:rustc-link-lib=static:+verbatim={name}.a");
        }
        // Static, else the program needs MinGW's libstdc++-6.dll
        let stdcxx = b.get_compiler().to_command().arg("-print-file-name=libstdc++.a").output().unwrap().stdout;
        let stdcxx = String::from_utf8(stdcxx).unwrap();
        std::fs::copy(stdcxx.trim(), out.join("libstdc++.a")).expect("no libstdc++.a");
        println!("cargo:rustc-link-lib=static=stdc++");
        println!("cargo:rustc-link-lib=advapi32");
        return;
    }
    let gpu = if os == "macos" { "metal" } else { "vulkan" };
    let ggml = [format!("ggml-{gpu}/libggml-{gpu}.a"), "libggml.a".into(), "libggml-cpu.a".into(), "libggml-base.a".into()];
    let obj = out.join("quickasr_gpu.o");
    let mut ld = b.get_compiler().to_command();
    ld.args(["-r", "-nostdlib", "-o"]).arg(&obj);
    if os == "macos" {
        ld.args(["-Wl,-all_load", "-Wl,-exported_symbol,_quickasr_*"]);
    } else {
        // Inline C++ functions leave their COMDAT groups, else the linker drops them for other copies
        ld.args(["-Wl,--force-group-allocation", "-Wl,--whole-archive"]);
        ld.arg(build.join("vk-shaderc/lib/Release/libshaderc_combined.a"));
    }
    run("linking ggml", ld.arg(lib).args(ggml.map(|l| build.join("src").join(l))));
    if os != "macos" {
        run("hiding ggml's symbols (scripts/hide-symbols.sh)", Command::new("bash").arg(root.join("scripts/hide-symbols.sh")).arg(&obj));
    }
    let a = out.join("libquickasr.a");
    let _ = std::fs::remove_file(&a);
    run("ar", b.get_archiver().arg("rcs").arg(&a).arg(&obj));
    println!("cargo:rustc-link-lib=static=quickasr");
    link_gpu_deps(os);
}

/// What the GPU path needs of the system, on macOS and Linux.
fn link_gpu_deps(os: &str) {
    if os == "macos" {
        for f in ["Metal", "MetalKit", "Foundation"] {
            println!("cargo:rustc-link-lib=framework={f}");
        }
        println!("cargo:rustc-link-lib=c++");
    } else {
        println!("cargo:rustc-link-lib=stdc++");
        println!("cargo:rustc-link-lib=dl");
    }
}

/// Links the library of a release archive, unpacked in `dir`: the static one, or on Windows
/// quickasr.dll, which the program must ship (its directory: DEP_QUICKASR_RUNTIME_DIR).
fn link_prebuilt(dir: &Path, out: &Path, os: &str) {
    let lib = dir.join("lib");
    let name = if os == "windows" { "quickasr.dll" } else { "libquickasr.a" };
    let file = lib.join(name);
    assert!(file.is_file(), "QUICKASR_DIR: no {}", file.display());
    println!("cargo:rerun-if-changed={}", file.display());
    // From a directory without the shared library, which macOS' linker would prefer. cargo run
    // and cargo test find the DLL in the search paths inside the target directory.
    std::fs::copy(&file, out.join(name)).unwrap();
    println!("cargo:rustc-link-search=native={}", out.display());
    if os == "windows" {
        println!("cargo:rustc-cfg=quickasr_dll"); // sys.rs names the DLL: no import library
        println!("cargo:runtime_dir={}", lib.display());
        return;
    }
    println!("cargo:rustc-link-lib=static=quickasr");
    link_gpu_deps(os);
    if os == "macos" {
        println!("cargo:rustc-link-lib=framework=Accelerate");
    } else {
        println!("cargo:rustc-link-lib=m");
        println!("cargo:rustc-link-lib=pthread");
    }
}

fn main() {
    println!("cargo:rustc-check-cfg=cfg(quickasr_dll)");
    println!("cargo:rerun-if-env-changed=QUICKASR_DIR");
    if std::env::var_os("CARGO_FEATURE_SYSTEM").is_some() {
        pkg_config::probe_library("quickasr").expect("the `system` feature needs an installed libquickasr (make gpu-lib install)");
        return;
    }
    let root = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let src = root.join("src");
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap();
    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    if let Some(dir) = std::env::var_os("QUICKASR_DIR").filter(|d| !d.is_empty()) {
        link_prebuilt(Path::new(&dir), &out, &os);
        return;
    }
    if std::env::var("CARGO_CFG_TARGET_ENV").is_ok_and(|e| e == "msvc") {
        panic!(
            "quickasr's C code does not build with MSVC: unpack libquickasr-<version>-win32-x64.zip from \
             https://github.com/nexustar/quickasr/releases and set QUICKASR_DIR to its directory"
        );
    }
    let gpu = std::env::var_os("CARGO_FEATURE_GPU").is_some();
    if gpu && !matches!(os.as_str(), "macos" | "linux" | "windows") {
        panic!("the `gpu` feature builds for macOS, Linux and Windows (gnu toolchain) only");
    }

    let mut b = cc::Build::new();
    b.include(&src)
        .opt_level(3)
        .flag("-ffast-math")
        .define("USE_BLAS", None)
        .define("QUICKASR_STATIC", None)
        .define(
            "QUICKASR_VERSION_STR",
            Some(format!("\"{}\"", std::env::var("CARGO_PKG_VERSION").unwrap()).as_str()),
        )
        .warnings(false);
    for f in sources(&src) {
        println!("cargo:rerun-if-changed={}", f.display());
        if f.extension().unwrap() == "c" {
            b.file(f);
        }
    }

    match (os.as_str(), arch.as_str()) {
        ("macos", a) => {
            b.define("ACCELERATE_NEW_LAPACK", None);
            if a == "aarch64" {
                b.flag("-mcpu=apple-m1");
            }
            println!("cargo:rustc-link-lib=framework=Accelerate");
        }
        _ => {
            b.define("USE_OPENBLAS", None);
            match pkg_config::probe_library("openblas") {
                Ok(lib) => {
                    for p in lib.include_paths {
                        b.include(p);
                    }
                }
                Err(_) => {
                    b.include("/usr/include/openblas");
                    println!("cargo:rustc-link-lib=openblas");
                }
            }
            if os == "linux" {
                println!("cargo:rustc-link-lib=m");
                println!("cargo:rustc-link-lib=pthread");
            }
        }
    }
    match arch.as_str() {
        "x86_64" => {
            b.flag("-march=x86-64-v3");
        }
        "aarch64" if os != "macos" => {
            b.flag("-march=armv8-a");
        }
        _ => {}
    }
    if gpu {
        let ggml = out.join("ggml");
        build_ggml(&mut b, &root, &ggml, &os, &arch);
        b.cargo_metadata(false).compile("quickasr_c");
        link_with_ggml(&b, &root, &out.join("libquickasr_c.a"), &ggml, &out, &os);
    } else {
        b.compile("quickasr");
    }
}

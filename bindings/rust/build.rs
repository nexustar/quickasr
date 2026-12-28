// Compiles the C library in src/ (at the repository root, like Cargo.toml) with the
// flags of the release builds: Accelerate on macOS, OpenBLAS (pkg-config)
// elsewhere; x86-64-v3 on x86_64. CFLAGS=-march=native tunes it to this machine.
// With the `gpu` feature, also builds ggml (scripts/build-ggml.sh) and links it in: macOS
// only so far. With the `system` feature, links an installed libquickasr instead.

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

/// Builds ggml with its Metal backend in `out` and sets up `b` for the GPU path.
fn build_ggml(b: &mut cc::Build, root: &Path, out: &Path, arch: &str) {
    println!("cargo:rerun-if-env-changed=GGML_SRC");
    println!("cargo:rerun-if-env-changed=MACOSX_DEPLOYMENT_TARGET");
    let scripts = root.join("scripts");
    let script = scripts.join("build-ggml.sh");
    println!("cargo:rerun-if-changed={}", script.display());
    for e in std::fs::read_dir(&scripts).unwrap() {
        let p = e.unwrap().path();
        if p.extension().is_some_and(|x| x == "patch") && p.file_name().unwrap().to_string_lossy().starts_with("ggml-") {
            println!("cargo:rerun-if-changed={}", p.display());
        }
    }
    let metal = Command::new("xcrun").args(["-sdk", "macosx", "metal", "--version"]).output();
    let metal = metal.is_ok_and(|o| o.status.success());
    if !metal {
        println!(
            "cargo:warning=no Metal Toolchain (xcodebuild -downloadComponent MetalToolchain): \
             the first GPU run will compile the shaders, which takes some seconds"
        );
    }
    // Tentative definitions (int x;) would stay visible in link_with_ggml()
    b.flag("-fno-common");
    let cflags = format!("{} -fno-common", std::env::var("CFLAGS").unwrap_or_default());
    run(
        "building ggml (scripts/build-ggml.sh; needs CMake)",
        Command::new("bash")
            .arg(&script)
            .arg(out)
            .env("CFLAGS", cflags)
            .env("QUICKASR_METAL_SOURCE", if metal { "0" } else { "1" })
            .env("CMAKE_OSX_ARCHITECTURES", if arch == "aarch64" { "arm64" } else { arch }),
    );
    let src = std::env::var_os("GGML_SRC").filter(|s| !s.is_empty()).map_or(out.join("src"), PathBuf::from);
    b.include(src.join("include")).define("USE_GGML", None);
    if metal {
        b.define("QUICKASR_METALLIB_DIR", Some(format!("\"{}\"", out.join("build/bin").display()).as_str()));
    }
}

/// Links `lib` and ggml into one object that defines only the quickasr_* functions, so that
/// a program can have another ggml too (whisper-rs, llama-cpp-2), and makes libquickasr.a of it.
fn link_with_ggml(b: &cc::Build, lib: &Path, ggml: &Path, out: &Path) {
    let obj = out.join("quickasr_gpu.o");
    let build = ggml.join("build/src");
    run(
        "linking ggml",
        b.get_compiler()
            .to_command()
            .args(["-r", "-nostdlib", "-Wl,-all_load", "-Wl,-exported_symbol,_quickasr_*", "-o"])
            .arg(&obj)
            .arg(lib)
            .args(["libggml.a", "ggml-metal/libggml-metal.a", "libggml-cpu.a", "libggml-base.a"].map(|l| build.join(l))),
    );
    let a = out.join("libquickasr.a");
    let _ = std::fs::remove_file(&a);
    run("ar", b.get_archiver().arg("rcs").arg(&a).arg(&obj));
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=quickasr");
    for f in ["Metal", "MetalKit", "Foundation"] {
        println!("cargo:rustc-link-lib=framework={f}");
    }
    println!("cargo:rustc-link-lib=c++");
}

fn main() {
    if std::env::var_os("CARGO_FEATURE_SYSTEM").is_some() {
        pkg_config::probe_library("quickasr").expect("the `system` feature needs an installed libquickasr (make gpu-lib install)");
        return;
    }
    let root = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let src = root.join("src");
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap();
    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    let gpu = std::env::var_os("CARGO_FEATURE_GPU").is_some();
    if gpu && os != "macos" {
        panic!(
            "the `gpu` feature builds for macOS only so far; elsewhere build and install the C library \
             with the GPU path (make gpu-lib install) and use the `system` feature"
        );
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
        build_ggml(&mut b, &root, &ggml, &arch);
        b.cargo_metadata(false).compile("quickasr_c");
        link_with_ggml(&b, &out.join("libquickasr_c.a"), &ggml, &out);
    } else {
        b.compile("quickasr");
    }
}

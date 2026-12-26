// Compiles the C library in src/ (at the repository root, like Cargo.toml) with the
// flags of the release builds: Accelerate on macOS, OpenBLAS (pkg-config)
// elsewhere; x86-64-v3 on x86_64. CFLAGS=-march=native tunes it to this machine.
// With the `system` feature, links an installed libquickasr instead.

use std::path::{Path, PathBuf};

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

fn main() {
    if std::env::var_os("CARGO_FEATURE_SYSTEM").is_some() {
        pkg_config::probe_library("quickasr").expect("the `system` feature needs an installed libquickasr (make gpu-lib install)");
        return;
    }
    let src = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("src");
    let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap();
    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap();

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
    b.compile("quickasr");
}

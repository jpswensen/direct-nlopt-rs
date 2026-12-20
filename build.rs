// build.rs - Optionally compiles NLOPT DIRECT C source files for comparison testing.
// Feature-gated behind "nlopt-compare" to avoid requiring a C compiler for normal builds.
//
// The C reference is built from the NLOPT sources in ../nlopt (read-only) with
// -O2 -ffp-contract=off -fno-fast-math and no -march. Its floating-point results are the
// baseline for bitwise parity tests, so they must not depend on the host CPU.

fn main() {
    #[cfg(feature = "nlopt-compare")]
    {
        build_nlopt_direct();
    }
}

#[cfg(feature = "nlopt-compare")]
fn build_nlopt_direct() {
    let nlopt_direct_dir = std::path::Path::new("../nlopt/src/algs/direct");
    let nlopt_cdirect_dir = std::path::Path::new("../nlopt/src/algs/cdirect");
    let nlopt_util_dir = std::path::Path::new("../nlopt/src/util");
    let shim_dir = std::path::Path::new("nlopt-shim");

    // Verify source files exist
    assert!(
        nlopt_direct_dir.join("DIRect.c").exists(),
        "NLOPT DIRECT source not found at {:?}",
        nlopt_direct_dir
    );
    assert!(
        nlopt_cdirect_dir.join("cdirect.c").exists(),
        "NLOPT cdirect source not found at {:?}",
        nlopt_cdirect_dir
    );

    let c_sources = [
        // NLOPT DIRECT algorithm source files (Gablonsky translation)
        nlopt_direct_dir.join("DIRect.c"),
        nlopt_direct_dir.join("DIRsubrout.c"),
        nlopt_direct_dir.join("DIRserial.c"),
        nlopt_direct_dir.join("direct_wrap.c"),
        // NLOPT cdirect algorithm source files (SGJ re-implementation)
        nlopt_cdirect_dir.join("cdirect.c"),
        // NLOPT utility source files: stopping, red-black tree, qsort_r fallback,
        // MT19937 RNG (nlopt_iurand), and timer (nlopt_seconds)
        nlopt_util_dir.join("stop.c"),
        nlopt_util_dir.join("redblack.c"),
        nlopt_util_dir.join("qsort_r.c"),
        nlopt_util_dir.join("mt19937ar.c"),
        nlopt_util_dir.join("timer.c"),
        // Shims providing test helpers (thirds, levels, hull, diameter) and the tracing wrapper
        shim_dir.join("nlopt_util_shim.c"),
        shim_dir.join("nlopt_trace_shim.c"),
        // Native-C objectives for the small-budget timing test (tests/perf_gablonsky.rs)
        shim_dir.join("nlopt_perf_shim.c"),
    ];

    cc::Build::new()
        .files(&c_sources)
        // Include paths: shim headers first (provide nlopt_config.h, nlopt.h, nlopt-util.h),
        // then NLOPT source directories
        .include(shim_dir)
        .include(nlopt_direct_dir)
        .include(nlopt_cdirect_dir)
        .include(nlopt_util_dir)
        // Do not inherit rustc codegen flags (target-cpu from .cargo/config.toml) into C
        .inherit_rustflags(false)
        // Canonical FP semantics: no FMA contraction, no fast-math
        .flag_if_supported("-ffp-contract=off")
        .flag_if_supported("-fno-fast-math")
        .opt_level(2)
        .warnings(false)
        .compile("nlopt_direct");

    // Rebuild when any compiled C source, or any header in the include directories, changes
    for path in c_sources.iter() {
        println!("cargo:rerun-if-changed={}", path.display());
    }
    for dir in [shim_dir, nlopt_direct_dir, nlopt_cdirect_dir, nlopt_util_dir] {
        for entry in std::fs::read_dir(dir).expect("failed to read C include directory") {
            let path = entry.expect("failed to read C include directory entry").path();
            if path.extension().is_some_and(|ext| ext == "h") {
                println!("cargo:rerun-if-changed={}", path.display());
            }
        }
    }
    println!("cargo:rerun-if-changed=build.rs");
}

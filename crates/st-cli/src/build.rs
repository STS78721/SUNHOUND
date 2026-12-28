use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::io::{BufRead, BufReader, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use st_romfs::{
    ExpectedManifest, ROMFS_INDEX_V2_MAGIC, ROMFS_INDEX_V3_MAGIC,
    write_aoc_indexes_from_nup, write_romfs_config_from_existing_index,
    write_romfs_config_from_existing_v2_index, write_romfs_config_from_existing_v3_index,
    write_romfs_index, write_romfs_index_from_loose_dir, write_romfs_index_from_nup,
    write_romfs_placeholder,
};

const GENERATED_MARKER: &str = concat!("TOTK_RECOMP_", "GENERATED_FROM_GAME_CODE");
const INSTALL_SIDE: &[&str] = &["romfs.c", "patches.c", "ov_zstd.c"];

#[derive(Debug, Clone)]
pub struct BuildConfig {
    pub gen_dir: PathBuf,
    pub out_dir: PathBuf,
    pub exefs_dir: PathBuf,
    pub romfs_dir: PathBuf,
    pub profile_dir: PathBuf,
    pub expected_json: PathBuf,
    pub runtime_dir: PathBuf,
    pub runtime_lib: PathBuf,
    pub toolchain_dir: PathBuf,
    pub sysroot: Option<PathBuf>,
    pub deps_dir: PathBuf,
    pub bin_dir: Option<PathBuf>,
    pub ninja: PathBuf,
    pub modules: Option<Vec<String>>,
    pub jobs: usize,
    pub port_version: Option<String>,
}

#[derive(Debug, Deserialize)]
struct LayoutEntry {
    name: String,
    base: String,
    size: String,
    #[serde(default)]
    dynamic: bool,
    #[serde(default)]
    build_id: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ChunkManifest {
    #[serde(default)]
    chunks: Vec<String>,
    #[serde(default)]
    files: Vec<String>,
}

fn posix(p: &Path) -> String {
    p.to_string_lossy().replace('\\', "/")
}

fn ninja_escape(p: &Path) -> String {
    posix(p)
        .replace('$', "$$")
        .replace(':', "$:")
        .replace(' ', "$ ")
}

fn quote_arg(p: &Path) -> String {
    let s = posix(p);
    if s.contains(' ') {
        format!("\"{s}\"")
    } else {
        s
    }
}

fn write_if_changed(path: &Path, text: &str) -> Result<bool> {
    if let Ok(prev) = fs::read_to_string(path)
        && prev == text
    {
        return Ok(false);
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, text.as_bytes()).with_context(|| format!("write {}", path.display()))?;
    Ok(true)
}

fn parse_hex_u64(s: &str) -> Result<u64> {
    let trimmed = s.trim().trim_start_matches("0x").trim_start_matches("0X");
    u64::from_str_radix(trimmed, 16).with_context(|| format!("invalid hex integer: {s:?}"))
}

/// Pick the safest fast x86-64 microarchitecture for this host CPU.
/// Modern CPUs (AVX2 + FMA + BMI2 + F16C) compile lifted ARM64 FP/SIMD code with `-march=x86-64-v3`.
/// Older SSE4.2 CPUs (Nehalem/Sandy Bridge/Ivy Bridge/older Xeon) automatically fall back to `-march=x86-64-v2`
/// so player-built executables never crash with STATUS_ILLEGAL_INSTRUCTION (0xC000001D).
/// Override with `ST_CPU_ARCH=v2` or `ST_CPU_ARCH=v3`.
fn system_ram_gib() -> Option<f64> {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemoryStatusEx {
            dw_length: u32,
            dw_memory_load: u32,
            ull_total_phys: u64,
            ull_avail_phys: u64,
            ull_total_page_file: u64,
            ull_avail_page_file: u64,
            ull_total_virtual: u64,
            ull_avail_virtual: u64,
            ull_avail_extended_virtual: u64,
        }
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
        }
        let mut ms = MemoryStatusEx {
            dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
            dw_memory_load: 0,
            ull_total_phys: 0,
            ull_avail_phys: 0,
            ull_total_page_file: 0,
            ull_avail_page_file: 0,
            ull_total_virtual: 0,
            ull_avail_virtual: 0,
            ull_avail_extended_virtual: 0,
        };
        if unsafe { GlobalMemoryStatusEx(&mut ms) } != 0 && ms.ull_total_phys > 0 {
            return Some(ms.ull_total_phys as f64 / (1024.0 * 1024.0 * 1024.0));
        }
        None
    }
    #[cfg(target_os = "linux")]
    {
        let text = fs::read_to_string("/proc/meminfo").ok()?;
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
                return Some(kb as f64 / (1024.0 * 1024.0));
            }
        }
        None
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        None
    }
}

pub fn resolve_safe_jobs(requested: usize) -> usize {
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let ram_cap = system_ram_gib()
        .map(|gb| ((gb * 0.65) / 0.55).floor().max(1.0) as usize)
        .unwrap_or(cores);
    let auto_jobs = cores.min(ram_cap).clamp(1, 32);
    if requested == 0 {
        auto_jobs
    } else {
        requested.min(ram_cap.max(2)).max(1)
    }
}

pub fn host_x86_march() -> &'static str {
    if let Ok(v) = std::env::var("ST_CPU_ARCH") {
        match v.trim().to_ascii_lowercase().as_str() {
            "v2" | "sse" | "sse4.2" | "x86-64-v2" => return "x86-64-v2",
            "v3" | "avx2" | "x86-64-v3" => return "x86-64-v3",
            _ => {}
        }
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("bmi2")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            return "x86-64-v3";
        }
        return "x86-64-v2";
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        "x86-64-v2"
    }
}

fn find_clang(toolchain: &Path) -> Result<(PathBuf, PathBuf)> {
    let bin = toolchain.join("bin");
    let exe_sfx = if cfg!(windows) { ".exe" } else { "" };
    let clang = bin.join(format!("clang{exe_sfx}"));
    if !clang.is_file() {
        bail!("clang not found at {}", clang.display());
    }
    let windres_cands = [
        bin.join(format!("llvm-windres{exe_sfx}")),
        bin.join(format!("x86_64-w64-mingw32-windres{exe_sfx}")),
        bin.join(format!("windres{exe_sfx}")),
    ];
    let windres = windres_cands
        .into_iter()
        .find(|p| p.is_file())
        .unwrap_or_else(|| bin.join(format!("llvm-windres{exe_sfx}")));
    Ok((clang, windres))
}

fn has_libcxx(toolchain: &Path) -> bool {
    let cands = [
        toolchain.join("x86_64-w64-mingw32/lib/libc++.a"),
        toolchain.join("lib/libc++.a"),
        toolchain.join("lib/libc++.dll.a"),
    ];
    cands.iter().any(|p| p.is_file())
}

fn generate_modules_c(
    layout: &[LayoutEntry],
    linked: &[String],
    manifest: &ExpectedManifest,
    cfg: &BuildConfig,
) -> Result<String> {
    let static_layout: Vec<&LayoutEntry> = layout.iter().filter(|m| !m.dynamic).collect();
    let nro_layout: Vec<&LayoutEntry> = layout.iter().filter(|m| m.dynamic).collect();

    let mut s = String::with_capacity(8192);
    writeln!(
        s,
        "// Module glue written by st-recomp (Rust); do not edit. {GENERATED_MARKER}"
    )?;
    writeln!(s, "#include \"dispatch.h\"")?;
    writeln!(s, "#include \"host.h\"")?;
    writeln!(s, "#include \"layout.h\"")?;
    writeln!(s)?;

    for m in layout {
        let up = m.name.to_ascii_uppercase();
        let base = parse_hex_u64(&m.base)?;
        let size = parse_hex_u64(&m.size)?;
        writeln!(
            s,
            "_Static_assert(MOD_{up}_BASE == {base:#x}ull && MOD_{up}_SIZE == {size:#x}ull, \"layout.h and layout.json disagree on {}\");",
            m.name
        )?;
    }
    writeln!(s)?;

    writeln!(s, "const RtLayoutEntry rt_layout[] = {{")?;
    for m in &static_layout {
        let up = m.name.to_ascii_uppercase();
        writeln!(s, "    {{\"{}\", MOD_{up}_BASE, MOD_{up}_SIZE}},", m.name)?;
    }
    writeln!(s, "}};")?;
    writeln!(s, "const int rt_layout_count = {};", static_layout.len())?;
    writeln!(s)?;

    writeln!(s, "#ifdef RT_MAX_MODULES")?;
    if nro_layout.is_empty() {
        writeln!(s, "const RtNroLayoutEntry rt_nro_layout[1] = {{{{0}}}};")?;
        writeln!(s, "const int rt_nro_layout_count = 0;")?;
    } else {
        writeln!(s, "const RtNroLayoutEntry rt_nro_layout[] = {{")?;
        for n in &nro_layout {
            let up = n.name.to_ascii_uppercase();
            let bid = n.build_id.as_deref().unwrap_or("");
            writeln!(
                s,
                "    {{\"{}\", MOD_{up}_BASE, MOD_{up}_SIZE, \"{bid}\"}},",
                n.name
            )?;
        }
        writeln!(s, "}};")?;
        writeln!(s, "const int rt_nro_layout_count = {};", nro_layout.len())?;
    }
    writeln!(s, "#endif")?;
    writeln!(s)?;

    for name in linked {
        writeln!(s, "extern const uint64_t {name}_fn_addrs[];")?;
        writeln!(s, "extern const GuestFn {name}_fn_ptrs[];")?;
        writeln!(s, "extern const uint64_t {name}_fn_count;")?;
    }
    writeln!(s)?;

    writeln!(s, "int rt_linked_modules(RtModule *out, int max) {{")?;
    writeln!(s, "    int n = 0;")?;
    for name in linked {
        let up = name.to_ascii_uppercase();
        writeln!(
            s,
            "    if (n < max) out[n++] = (RtModule){{\"{name}\", MOD_{up}_BASE, MOD_{up}_SIZE, {name}_fn_addrs, {name}_fn_ptrs, {name}_fn_count}};"
        )?;
    }
    writeln!(s, "    return n;")?;
    writeln!(s, "}}")?;
    writeln!(s)?;

    let sorted_hashes: BTreeMap<&str, &str> = manifest
        .exefs_sha256
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    writeln!(s, "const RtFileHash rt_exefs_sha256[] = {{")?;
    for (k, v) in &sorted_hashes {
        writeln!(s, "    {{\"{k}\", \"{v}\"}},")?;
    }
    writeln!(s, "}};")?;
    writeln!(s, "const int rt_exefs_sha256_count = {};", sorted_hashes.len())?;
    writeln!(s)?;

    let title_id_hex = manifest.title_id.as_deref().unwrap_or("0");
    let app_id = parse_hex_u64(title_id_hex)?;
    let port_ver = cfg
        .port_version
        .as_deref()
        .or(manifest.port_version.as_deref())
        .unwrap_or("0.1.0");
    let disp_ver = manifest.display_version.as_deref().unwrap_or("1.0.0");
    let short_name = manifest.short_name.as_deref().unwrap_or("game");
    let disp_name = manifest.display_name.as_deref().unwrap_or(short_name);

    writeln!(
        s,
        "const char rt_default_exefs[] = \"{}\";",
        posix(&cfg.exefs_dir)
    )?;
    writeln!(
        s,
        "const char rt_default_romfs[] = \"{}\";",
        posix(&cfg.romfs_dir)
    )?;
    writeln!(
        s,
        "const char rt_default_profile[] = \"{}\";",
        posix(&cfg.profile_dir)
    )?;
    writeln!(s, "const uint64_t rt_application_id = {app_id:#x}ull;")?;
    writeln!(s, "const int rt_game_version = 0;")?;
    writeln!(s, "const char rt_port_version[] = \"{port_ver}\";")?;
    writeln!(s, "const char rt_game_display_version[] = \"{disp_ver}\";")?;
    writeln!(s, "const char rt_game_short_name[] = \"{short_name}\";")?;
    writeln!(s, "const char rt_game_display_name[] = \"{disp_name}\";")?;
    Ok(s)
}

pub fn run_build(cfg: &BuildConfig) -> Result<PathBuf> {
    let t0 = Instant::now();
    fs::create_dir_all(&cfg.out_dir)
        .with_context(|| format!("create {}", cfg.out_dir.display()))?;

    let manifest = ExpectedManifest::from_file(&cfg.expected_json)?;
    let short_name = manifest.short_name.as_deref().unwrap_or("game");
    let exe_name = if cfg!(windows) {
        format!("{short_name}.exe")
    } else {
        short_name.to_string()
    };

    // 1. Read layout.json generated by st-lifter
    let layout_path = cfg.gen_dir.join("layout.json");
    let layout: Vec<LayoutEntry> = serde_json::from_str(
        &fs::read_to_string(&layout_path)
            .with_context(|| format!("read {}", layout_path.display()))?,
    )
    .context("parse layout.json")?;

    let mut linked: Vec<String> = match &cfg.modules {
        Some(ms) if !ms.is_empty() => ms.clone(),
        _ => layout
            .iter()
            .filter(|m| !m.dynamic)
            .map(|m| m.name.clone())
            .collect(),
    };
    // Always append all pre-lifted dynamic NRO modules recorded in layout.json (deduplicated)
    for m in &layout {
        if m.dynamic && !linked.iter().any(|x| x == &m.name) {
            linked.push(m.name.clone());
        }
    }

    // 2. Write romfs-index.bin + romfs_config.h using st-romfs (TOTKRFS1 packed, TOTKRFS2 direct-NUP, TOTKRFS3 loose folder)
    let is_nup_file = cfg.romfs_dir.is_file()
        && cfg
            .romfs_dir
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("nup"));
    if is_nup_file {
        let tid = manifest
            .title_id
            .as_deref()
            .and_then(|s| parse_hex_u64(s).ok());
        let idx = write_romfs_index_from_nup(&cfg.romfs_dir, &cfg.out_dir, tid)?;
        eprintln!(
            "[st-build] romfs-index (direct-NUP TOTKRFS2): {} files ({} bytes) in {} ms",
            idx.file_count, idx.index_bytes_len, idx.elapsed_ms
        );
        if let Ok(aocs) = write_aoc_indexes_from_nup(&cfg.romfs_dir, &cfg.out_dir, tid) {
            for a in aocs {
                eprintln!(
                    "[st-build] aoc-{} index (direct-NUP TOTKRFS2): {} files ({} bytes) in {} ms",
                    a.aoc_index, a.file_count, a.index_bytes_len, a.elapsed_ms
                );
            }
        }
    } else if cfg.romfs_dir.is_file() {
        let hdr = fs::read(&cfg.romfs_dir).unwrap_or_default();
        if hdr.len() >= 8 && &hdr[0..8] == ROMFS_INDEX_V3_MAGIC {
            let idx = write_romfs_config_from_existing_v3_index(&cfg.romfs_dir, &cfg.out_dir)?;
            eprintln!(
                "[st-build] romfs-index (existing TOTKRFS3 {}): {} files ({} bytes) in {} ms",
                cfg.romfs_dir.display(),
                idx.file_count,
                idx.index_bytes_len,
                idx.elapsed_ms
            );
        } else {
            let idx = write_romfs_config_from_existing_v2_index(&cfg.romfs_dir, &cfg.out_dir)?;
            eprintln!(
                "[st-build] romfs-index (existing TOTKRFS2 {}): {} files ({} bytes) in {} ms",
                cfg.romfs_dir.display(),
                idx.file_count,
                idx.index_bytes_len,
                idx.elapsed_ms
            );
        }
    } else if cfg.romfs_dir.join("index.json").is_file() {
        let idx = write_romfs_index(&cfg.romfs_dir, &cfg.out_dir)?;
        eprintln!(
            "[st-build] romfs-index: {} files ({} bytes) in {} ms",
            idx.file_count, idx.index_bytes_len, idx.elapsed_ms
        );
    } else if cfg.romfs_dir.join("romfs.bin").is_file() {
        let existing_idx = [
            cfg.romfs_dir.join("romfs-index.bin"),
            cfg.romfs_dir
                .parent()
                .map(|p| p.join("romfs-index.bin"))
                .unwrap_or_default(),
            cfg.out_dir.join("romfs-index.bin"),
        ]
        .into_iter()
        .find(|p| p.is_file());
        if let Some(idx_src) = existing_idx {
            let idx = write_romfs_config_from_existing_index(
                cfg.romfs_dir.join("romfs.bin"),
                &idx_src,
                &cfg.out_dir,
            )?;
            eprintln!(
                "[st-build] romfs-index (existing {}): {} files ({} bytes) in {} ms",
                idx_src.display(),
                idx.file_count,
                idx.index_bytes_len,
                idx.elapsed_ms
            );
        } else {
            write_romfs_placeholder(&cfg.out_dir)?;
        }
    } else if cfg.romfs_dir.join("romfs-index.bin").is_file() {
        let idx_file = cfg.romfs_dir.join("romfs-index.bin");
        let hdr = fs::read(&idx_file).unwrap_or_default();
        if hdr.len() >= 8 && &hdr[0..8] == ROMFS_INDEX_V3_MAGIC {
            let idx = write_romfs_config_from_existing_v3_index(&idx_file, &cfg.out_dir)?;
            eprintln!(
                "[st-build] romfs-index (existing TOTKRFS3): {} files ({} bytes) in {} ms",
                idx.file_count, idx.index_bytes_len, idx.elapsed_ms
            );
        } else if hdr.len() >= 8 && &hdr[0..8] == ROMFS_INDEX_V2_MAGIC {
            let idx = write_romfs_config_from_existing_v2_index(&idx_file, &cfg.out_dir)?;
            eprintln!(
                "[st-build] romfs-index (existing TOTKRFS2): {} files ({} bytes) in {} ms",
                idx.file_count, idx.index_bytes_len, idx.elapsed_ms
            );
        } else {
            write_romfs_placeholder(&cfg.out_dir)?;
        }
    } else if cfg.romfs_dir.is_dir() {
        let idx = write_romfs_index_from_loose_dir(&cfg.romfs_dir, &cfg.out_dir)?;
        eprintln!(
            "[st-build] romfs-index (direct loose-folder TOTKRFS3): {} files ({} bytes) in {} ms",
            idx.file_count, idx.index_bytes_len, idx.elapsed_ms
        );
    } else {
        write_romfs_placeholder(&cfg.out_dir)?;
    }

    // 3. Write modules.c
    let modules_c = cfg.out_dir.join("modules.c");
    let modules_text = generate_modules_c(&layout, &linked, &manifest, cfg)?;
    write_if_changed(&modules_c, &modules_text)?;

    // 4. Collect chunk C files for each linked module
    let mut gen_files: Vec<(String, PathBuf)> = Vec::new();
    for m in &linked {
        let mf_path = cfg.gen_dir.join(m).join("manifest.json");
        let mf: ChunkManifest = serde_json::from_str(
            &fs::read_to_string(&mf_path)
                .with_context(|| format!("read {}", mf_path.display()))?,
        )
        .with_context(|| format!("parse {}", mf_path.display()))?;
        let mut list = if !mf.chunks.is_empty() {
            mf.chunks
        } else {
            mf.files
        };
        let table = format!("{m}_table.c");
        if !list.iter().any(|x| x == &table) {
            list.push(table);
        }
        for fname in list {
            gen_files.push((m.clone(), cfg.gen_dir.join(m).join(fname)));
        }
    }

    // 5. Generate build.ninja
    let (clang, windres) = find_clang(&cfg.toolchain_dir)?;
    let deps_inc = cfg.deps_dir.join("include");
    let deps_vma_inc = deps_inc.join("vma");
    let deps_lib = cfg.deps_dir.join("lib");
    let imgui_inc = cfg.runtime_dir.join("third_party/imgui");

    // On Linux, automatically use <toolchain>/sysroot (Steam Runtime 3 "sniper" glibc 2.31)
    // when present so locally-built game binaries run across SteamOS / Steam Deck & modern distros.
    let linux_sysroot = if cfg!(windows) {
        None
    } else {
        cfg.sysroot.clone().or_else(|| {
            let cand = cfg.toolchain_dir.join("sysroot");
            cand.is_dir().then_some(cand)
        })
    };
    let sysroot_flags = if let Some(ref sr) = linux_sysroot {
        format!("--target=x86_64-linux-gnu --sysroot={} ", quote_arg(sr))
    } else {
        String::new()
    };

    let mut wraps = String::new();
    for w in &manifest.wraps {
        let _ = write!(wraps, " -Wl,--wrap,{w}");
    }

    let cxx_libs = if has_libcxx(&cfg.toolchain_dir) {
        "-l:libc++.a -l:libc++abi.a -l:libunwind.a -l:libwinpthread.a"
    } else {
        "-l:libstdc++.a -l:libwinpthread.a"
    };

    let ldflags = if cfg!(windows) {
        format!(
            "-fuse-ld=lld -Wl,--stack,16777216{wraps} -Xlinker \"--Map=$builddir/{short_name}.map\""
        )
    } else {
        format!(
            "{sysroot_flags}-fuse-ld=lld -no-pie -Wl,-z,noexecstack '-Wl,-rpath,$$ORIGIN'{wraps} \"-Wl,-Map=$builddir/{short_name}.map\""
        )
    };

    let libs = if cfg!(windows) {
        format!(
            "-L {} -lpsapi -lbcrypt -luser32 -lgdi32 -ldwmapi -limm32 -lwinmm -lmfplat -lmfuuid -lole32 -luuid -lvulkan-1 -lSDL3 -lopus -l:libvpx.a -l:libdav1d.a -l:libzstd.a {cxx_libs}",
            quote_arg(&deps_lib)
        )
    } else {
        format!(
            "-L {} -lvulkan -lSDL3 -l:libopus.a -l:libvpx.a -l:libdav1d.a -l:libzstd.a -l:libstdc++.a -lm -lpthread -ldl",
            quote_arg(&deps_lib)
        )
    };

    // Sync lifted-code headers (cpu.h, simd.h, simd_fp.h) into gen_dir/_hdr via write_if_changed
    // so extracting an updated release archive over an existing install never bumps header mtimes
    // and forces Ninja to recompile hundreds of unchanged lifted .o files on Update & Relink.
    let gen_hdr_dir = cfg.gen_dir.join("_hdr");
    let mut gen_hdr_inc = String::new();
    let mut synced_any_hdr = false;
    for hdr in ["cpu.h", "simd.h", "simd_fp.h"] {
        let src = cfg.runtime_dir.join(hdr);
        if let Ok(text) = fs::read_to_string(&src) {
            write_if_changed(&gen_hdr_dir.join(hdr), &text)?;
            synced_any_hdr = true;
        }
    }
    if synced_any_hdr {
        gen_hdr_inc = format!("-I {} ", quote_arg(&gen_hdr_dir));
    }

    let eff_jobs = resolve_safe_jobs(cfg.jobs);
    let march = host_x86_march();
    eprintln!(
        "st-recomp build: CPU ISA target = -march={march}, jobs = {eff_jobs} (set ST_CPU_ARCH=v2|v3 to override)"
    );
    let mut nj = String::with_capacity(gen_files.len() * 140 + 4096);
    writeln!(nj, "# Written by st-recomp (Rust); do not edit.")?;
    writeln!(nj, "ninja_required_version = 1.10")?;
    writeln!(nj, "builddir = {}", ninja_escape(&cfg.out_dir))?;
    writeln!(nj, "cc = {}", quote_arg(&clang))?;
    writeln!(
        nj,
        "genflags = {sysroot_flags}-O1 -fno-strict-aliasing -Wno-return-type -Wno-unused-label -fvisibility=hidden -march={march} {gen_hdr_inc}-I {} -I {}",
        quote_arg(&cfg.runtime_dir),
        quote_arg(&cfg.gen_dir)
    )?;
    let win_def = if cfg!(windows) {
        " -D_WIN32_WINNT=0x0A00"
    } else {
        ""
    };
    let vma_inc_flag = if deps_vma_inc.is_dir() {
        format!(" -I {}", quote_arg(&deps_vma_inc))
    } else {
        String::new()
    };
    writeln!(
        nj,
        "rtflags = {sysroot_flags}-O2 -g -Wall -fno-strict-aliasing -march={march}{win_def} -I {} -I {} -I {} -I {}{vma_inc_flag} -I {}",
        quote_arg(&cfg.runtime_dir),
        quote_arg(&cfg.gen_dir),
        quote_arg(&cfg.out_dir),
        quote_arg(&deps_inc),
        quote_arg(&imgui_inc),
    )?;
    writeln!(nj, "ldflags = {ldflags}")?;
    writeln!(nj, "libs = {libs}")?;
    writeln!(nj)?;
    writeln!(nj, "pool gen")?;
    writeln!(nj, "  depth = {eff_jobs}")?;
    writeln!(nj)?;
    writeln!(nj, "rule cc_gen")?;
    writeln!(nj, "  command = $cc $genflags -MMD -MF $out.d -c $in -o $out")?;
    writeln!(nj, "  deps = gcc")?;
    writeln!(nj, "  depfile = $out.d")?;
    writeln!(nj, "  description = CC $in")?;
    writeln!(nj)?;
    writeln!(nj, "rule cc_rt")?;
    writeln!(nj, "  command = $cc $rtflags -MMD -MF $out.d -c $in -o $out")?;
    writeln!(nj, "  deps = gcc")?;
    writeln!(nj, "  depfile = $out.d")?;
    writeln!(nj, "  description = CC $in")?;
    writeln!(nj)?;
    if cfg!(windows) {
        writeln!(nj, "rule rc")?;
        writeln!(
            nj,
            "  command = {} --preprocessor {} --preprocessor-arg -E --preprocessor-arg -xc-header --preprocessor-arg -DRC_INVOKED -I {} -O coff $in -o $out",
            quote_arg(&windres),
            quote_arg(&clang),
            quote_arg(&cfg.runtime_dir)
        )?;
        writeln!(nj, "  description = RC $in")?;
        writeln!(nj)?;
    }
    writeln!(nj, "rule link")?;
    writeln!(
        nj,
        "  command = $cc $ldflags @$out.rsp -Wl,--whole-archive {} -Wl,--no-whole-archive $libs -o $out",
        quote_arg(&cfg.runtime_lib)
    )?;
    writeln!(nj, "  rspfile = $out.rsp")?;
    writeln!(nj, "  rspfile_content = $in_newline")?;
    writeln!(nj, "  description = LINK $out")?;
    writeln!(nj)?;

    let obj_root = cfg.out_dir.join("obj");
    let mut objs: Vec<PathBuf> = Vec::with_capacity(gen_files.len() + 8);
    for (m, src) in &gen_files {
        let stem = src
            .file_stem()
            .and_then(|x| x.to_str())
            .context("bad chunk filename")?;
        let obj = obj_root.join(m).join(format!("{stem}.o"));
        writeln!(
            nj,
            "build {}: cc_gen {}",
            ninja_escape(&obj),
            ninja_escape(src)
        )?;
        writeln!(nj, "  pool = gen")?;
        objs.push(obj);
    }

    // INSTALL_SIDE C sources
    for name in INSTALL_SIDE {
        let src = cfg.runtime_dir.join(name);
        if src.is_file() {
            let stem = src.file_stem().and_then(|x| x.to_str()).unwrap();
            let obj = obj_root.join("rt").join(format!("{stem}.o"));
            writeln!(
                nj,
                "build {}: cc_rt {}",
                ninja_escape(&obj),
                ninja_escape(&src)
            )?;
            objs.push(obj);
        }
    }

    // modules.c
    let mod_obj = obj_root.join("modules.o");
    writeln!(
        nj,
        "build {}: cc_rt {}",
        ninja_escape(&mod_obj),
        ninja_escape(&modules_c)
    )?;
    objs.push(mod_obj);

    // Windows .rc resource
    if cfg!(windows) {
        let rc_src = cfg.runtime_dir.join(format!("{short_name}.rc"));
        if rc_src.is_file() {
            let rc_obj = obj_root.join("rt").join(format!("{short_name}.res.o"));
            let ico = cfg.runtime_dir.join(format!("{short_name}.ico"));
            let mf = cfg.runtime_dir.join(format!("{short_name}.manifest"));
            write!(
                nj,
                "build {}: rc {}",
                ninja_escape(&rc_obj),
                ninja_escape(&rc_src)
            )?;
            if ico.is_file() || mf.is_file() {
                write!(nj, " |")?;
                if mf.is_file() {
                    write!(nj, " {}", ninja_escape(&mf))?;
                }
                if ico.is_file() {
                    write!(nj, " {}", ninja_escape(&ico))?;
                }
            }
            writeln!(nj)?;
            objs.push(rc_obj);
        }
    }

    let exe_out = cfg.out_dir.join(&exe_name);
    write!(nj, "build {}: link", ninja_escape(&exe_out))?;
    for o in &objs {
        write!(nj, " {}", ninja_escape(o))?;
    }
    writeln!(nj, " | {}", ninja_escape(&cfg.runtime_lib))?;

    let ninja_file = cfg.out_dir.join("build.ninja");
    write_if_changed(&ninja_file, &nj)?;
    eprintln!(
        "[st-build] wrote build.ninja ({} objects, linking {})",
        objs.len(),
        exe_out.display()
    );

    // 6. Execute ninja with live flushed [done/total] streaming so launchers always see smooth progress
    let mut child = Command::new(&cfg.ninja)
        .arg("-f")
        .arg(&ninja_file)
        .arg("-j")
        .arg(eff_jobs.to_string())
        .env("NINJA_STATUS", "[%f/%t] ")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("spawn ninja at {}", cfg.ninja.display()))?;
    let out_pipe = child.stdout.take();
    let err_pipe = child.stderr.take();
    let t_err = std::thread::spawn(move || {
        if let Some(s) = err_pipe {
            for line in BufReader::new(s).lines().map_while(Result::ok) {
                eprintln!("{line}");
                let _ = std::io::stderr().flush();
            }
        }
    });
    if let Some(s) = out_pipe {
        for line in BufReader::new(s).lines().map_while(Result::ok) {
            eprintln!("{line}");
            let _ = std::io::stderr().flush();
        }
    }
    let _ = t_err.join();
    let status = child
        .wait()
        .with_context(|| format!("wait for ninja at {}", cfg.ninja.display()))?;
    if !status.success() {
        bail!("ninja failed with status {status}");
    }

    // 7. Copy sidecar runtime DLLs, ns2_xlate, and Roboto font next to exe
    let mut copy_from_dirs = vec![cfg.deps_dir.join("bin")];
    if let Some(ref b) = cfg.bin_dir {
        copy_from_dirs.push(b.clone());
    }
    for dir in &copy_from_dirs {
        if !dir.is_dir() {
            continue;
        }
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let name = entry.file_name();
            let s = name.to_string_lossy();
            let want = s.ends_with(".dll")
                || s.ends_with(".so")
                || s.contains(".so.")
                || s == "ns2_xlate.exe"
                || s == "ns2_xlate"
                || s == "ns2_xlate.id"
                || s == "Roboto-Medium.ttf"
                || s == "LICENSE-Roboto.txt";
            if want {
                let dst = cfg.out_dir.join(&name);
                if !dst.is_file()
                    || fs::metadata(&dst)?.len() != fs::metadata(&path)?.len()
                {
                    let _ = fs::remove_file(&dst);
                    fs::copy(&path, &dst)?;
                    #[cfg(unix)]
                    if s == "ns2_xlate" {
                        use std::os::unix::fs::PermissionsExt;
                        let _ = fs::set_permissions(&dst, fs::Permissions::from_mode(0o755));
                    }
                }
            }
        }
    }

    eprintln!(
        "[st-build] built {} in {:.2}s",
        exe_out.display(),
        t0.elapsed().as_secs_f64()
    );
    Ok(exe_out)
}

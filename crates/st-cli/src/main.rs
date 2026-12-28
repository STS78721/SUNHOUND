mod build;
mod mkw;

use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use st_lifter::{LiftConfig, run_lift};
use st_romfs::{
    ExpectedManifest, ExtractOnly, ExtractOptions, PackageSelect, extract_nros_from_nup,
    extract_nup, inspect_nup, pack_romfs, verify_exefs, write_aoc_indexes_from_nup,
    write_romfs_index, write_romfs_index_from_loose_dir, write_romfs_index_from_nup,
    write_romfs_placeholder,
};
use st_shaders::{
    DEFAULT_BATCH_TIMEOUT_SECS, DEFAULT_IDLE_TIMEOUT_SECS, Nvn2LowerOptions, PrewarmOptions,
    ScanOptions, StageCounts, compute_overlap, pack_shader_cache, read_answers_file,
    read_prepared_file, read_programs_file, run_prewarm, scan_shaders, write_seed_files,
};

#[derive(Parser)]
#[command(
    name = "st-recomp",
    version,
    about = "SteelTemple native Rust Switch 2 static recompilation toolchain (NUP, RomFS, ExeFS verify, ARM64 lifter)"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Clone, Copy, ValueEnum)]
enum OnlyArg {
    All,
    Exefs,
    Romfs,
}

#[derive(Subcommand)]
enum Cmd {
    /// Inspect packages and contents inside a .nup container
    InspectNup {
        /// Path to .nup file
        nup: PathBuf,
        /// Emit JSON instead of a human-readable table
        #[arg(long)]
        json: bool,
    },
    /// Extract ExeFS and/or RomFS from a .nup container (parallel zstd + SHA-256)
    ExtractNup {
        /// Path to .nup file
        nup: PathBuf,
        /// Output directory (receives exefs/ and/or romfs/)
        #[arg(long)]
        out: PathBuf,
        /// Which trees to extract
        #[arg(long, value_enum, default_value = "all")]
        only: OnlyArg,
        /// Overlay highest update package onto matching base title family
        #[arg(long)]
        overlay_update: bool,
        /// Select a specific package index instead of base/update
        #[arg(long)]
        package_index: Option<usize>,
        /// Target title ID in hex (e.g. 04007EF00011E001) to anchor Switch 2 Edition base+upgrade overlays
        #[arg(long)]
        title_id: Option<String>,
        /// Optional root folder into which matching DLC / Switch 2 Upgrade Pack addons are packed as aoc-<idx>/
        #[arg(long)]
        extract_aoc_to: Option<PathBuf>,
        /// Optional output directory for extracting dynamic .nro modules directly from RomFS
        #[arg(long)]
        extract_nros_to: Option<PathBuf>,
        /// Optional RomFS path prefix when extracting .nro modules (e.g. "nro/Ounce_Release")
        #[arg(long, default_value = "")]
        extract_nros_prefix: String,
        /// Skip SHA-256 verification of extracted files
        #[arg(long)]
        no_verify: bool,
    },
    /// Pack a loose RomFS folder into 16-byte aligned romfs.bin + index.json
    PackRomfs {
        /// Source loose RomFS directory
        #[arg(long)]
        dir: PathBuf,
        /// Output directory for romfs.bin and index.json
        #[arg(long)]
        out: PathBuf,
    },
    /// Build binary TOTKRFS1 (packed), TOTKRFS2 (direct .nup), or TOTKRFS3 (direct loose folder) romfs-index.bin and romfs_config.h
    RomfsIndex {
        /// Packed RomFS directory, loose RomFS directory, OR a direct .nup container file
        #[arg(long)]
        romfs: PathBuf,
        /// Output build directory for romfs-index.bin and romfs_config.h
        #[arg(long)]
        out: PathBuf,
        /// Target title ID in hex (for multi-package direct .nup indexing)
        #[arg(long)]
        title_id: Option<String>,
        /// Optional root output directory to also emit zero-copy TOTKRFS2 aoc-<idx>/aoc-index.bin for matching addons
        #[arg(long)]
        aoc_v2_out: Option<PathBuf>,
        /// Emit ROMFS_MISSING placeholder instead of reading index.json
        #[arg(long)]
        placeholder: bool,
    },
    /// Verify ExeFS files against expected-*.json SHA-256 manifest in parallel
    VerifyExefs {
        /// ExeFS directory
        #[arg(long)]
        exefs: PathBuf,
        /// Path to expected-*.json
        #[arg(long)]
        expected: PathBuf,
    },
    /// Convert a runtime-captured NRO0 image into an uncompressed NSO0 binary (e.g. subsdk0)
    NroToNso {
        /// Input NRO0 binary path
        #[arg(long, alias = "in")]
        input: PathBuf,
        /// Output NSO0 binary path
        #[arg(long, alias = "out")]
        output: PathBuf,
        /// Optional expected SHA-256 hex digest to match header variant
        #[arg(long)]
        want_sha256: Option<String>,
    },
    /// Lift ARM64 Switch 2 NSO/NRO modules into portable C chunks (drop-in for recomp/gen.py)
    Lift {
        /// ExeFS directory containing NSO modules
        #[arg(long)]
        exefs: PathBuf,
        /// Output directory for generated C chunks, layout.h/json, patches.h, manifests
        #[arg(long)]
        out: PathBuf,
        /// Comma-separated static module list (e.g. main,subsdk3,sdk); empty = all
        #[arg(long)]
        modules: Option<String>,
        /// Optional directory of dynamic .nro modules to pre-lift alongside static modules
        #[arg(long)]
        nro_dir: Option<PathBuf>,
        /// Optional comma-separated subset of .nro stems to lift (empty = all .nro files in --nro-dir)
        #[arg(long)]
        nro_filter: Option<String>,
        /// Optional code patch table (patches-*.txt)
        #[arg(long)]
        patches: Option<PathBuf>,
        /// Optional mods directory
        #[arg(long)]
        mods: Option<PathBuf>,
        /// Worker threads (default: all CPUs)
        #[arg(long)]
        jobs: Option<usize>,
        /// Max functions per chunk
        #[arg(long, default_value_t = 3000)]
        chunk_fns: usize,
        /// Max estimated bytes per chunk
        #[arg(long, default_value_t = 3_000_000)]
        chunk_bytes: i64,
        /// Functions above this byte estimate get their own chunk
        #[arg(long, default_value_t = 300_000)]
        big_fn: i64,
        /// Max functions per module (0 = unlimited)
        #[arg(long, default_value_t = 0)]
        limit: usize,
        /// Function-local GPR count (0 disables)
        #[arg(long, default_value_t = 6)]
        reg_locals: usize,
        /// Reload callee-saved X19..X29 and SP after calls
        #[arg(long)]
        no_callee_saved_trust: bool,
        /// Suppress stderr progress lines
        #[arg(long)]
        quiet: bool,
    },
    /// Compile and link lifted C chunks + runtime library via Ninja (zero Python)
    Build {
        /// Generated C directory (from `st-recomp lift`)
        #[arg(long)]
        gen_dir: PathBuf,
        /// Output build directory (receives <game>.exe, romfs-index.bin, modules.c, build.ninja)
        #[arg(long)]
        out: PathBuf,
        /// ExeFS directory
        #[arg(long)]
        exefs: PathBuf,
        /// Packed RomFS directory (containing romfs.bin and index.json)
        #[arg(long)]
        romfs: PathBuf,
        /// Player profile / save directory
        #[arg(long)]
        profile: PathBuf,
        /// Path to expected-*.json
        #[arg(long)]
        expected: PathBuf,
        /// Runtime headers & INSTALL_SIDE C directory
        #[arg(long)]
        runtime: PathBuf,
        /// Prebuilt runtime archive (libyatmbrt.a / libstarfoxrt.a)
        #[arg(long)]
        runtime_lib: PathBuf,
        /// LLVM toolchain root (contains bin/clang or bin/clang.exe)
        #[arg(long)]
        toolchain: PathBuf,
        /// Optional Linux sysroot (defaults to <toolchain>/sysroot when present)
        #[arg(long)]
        sysroot: Option<PathBuf>,
        /// Runtime dependencies dir (contains include/ and lib/)
        #[arg(long)]
        deps: PathBuf,
        /// Optional bin dir containing ns2_xlate, SDL3.dll, Roboto-Medium.ttf
        #[arg(long)]
        bin: Option<PathBuf>,
        /// Path to ninja executable
        #[arg(long)]
        ninja: PathBuf,
        /// Comma-separated module list (default: all static modules in expected-*.json)
        #[arg(long)]
        modules: Option<String>,
        /// Parallel compile jobs (0 = auto-capped by CPU cores and system RAM)
        #[arg(long, default_value_t = 0)]
        jobs: usize,
        /// Override port version string
        #[arg(long)]
        port_version: Option<String>,
    },
    /// Scan RomFS (packed/loose/zip/UE5/BFSHA) and optional ExeFS for Switch 2 shaders
    ScanShaders {
        /// Path to RomFS directory (packed or loose) or archive
        #[arg(long)]
        romfs: PathBuf,
        /// Optional additional RomFS / AOC / Switch 2 Upgrade Pack directories (repeatable)
        #[arg(long = "extra-romfs")]
        extra_romfs: Vec<PathBuf>,
        /// Optional ExeFS directory
        #[arg(long)]
        exefs: Option<PathBuf>,
        /// Include separate texture/sampler counts in DKC1 (Star Fox / newer runtimes)
        #[arg(long)]
        separate_samplers: bool,
        /// Skip UE5 IoStore .utoc/.ucas scan (scan GlobalShaderCache in .pak only)
        #[arg(long)]
        no_iostore: bool,
        /// Scan every non-media Nintendo RomFS file
        #[arg(long)]
        all_nintendo: bool,
        /// Optional runtime shader-programs.bin to measure overlap against
        #[arg(long)]
        compare: Option<PathBuf>,
        /// Optional directory to write seed-programs.bin and seed-answers.bin
        #[arg(long)]
        out: Option<PathBuf>,
        /// Emit full JSON report to stdout
        #[arg(long)]
        json: bool,
    },
    /// Scan RomFS shaders and run batched watchdog-protected `<game>.exe --prepare-shaders`
    PrewarmShaders {
        /// Path to RomFS directory (packed or loose) or archive
        #[arg(long)]
        romfs: PathBuf,
        /// Optional additional RomFS / AOC / Switch 2 Upgrade Pack directories (repeatable)
        #[arg(long = "extra-romfs")]
        extra_romfs: Vec<PathBuf>,
        /// Build directory holding `<game>.exe` and `ns2_xlate.exe`
        #[arg(long)]
        build_dir: PathBuf,
        /// Optional explicit `<game>.exe` path
        #[arg(long)]
        exe: Option<PathBuf>,
        /// Optional ExeFS directory
        #[arg(long)]
        exefs: Option<PathBuf>,
        /// Include separate texture/sampler counts in DKC1 (Star Fox / newer runtimes)
        #[arg(long)]
        separate_samplers: bool,
        /// Skip UE5 IoStore .utoc/.ucas scan (GlobalShaderCache only)
        #[arg(long)]
        no_iostore: bool,
        /// Optional existing shader-programs.bin to merge into the seed
        #[arg(long)]
        merge_programs: Option<PathBuf>,
        /// Optional existing shader-answers.bin to merge into the seed
        #[arg(long)]
        merge_answers: Option<PathBuf>,
        /// Write seed files only without invoking `<game>.exe --prepare-shaders`
        #[arg(long)]
        no_run: bool,
        /// Optional max shader count to write to the seed
        #[arg(long)]
        max_shaders: Option<usize>,
        /// Optional max lowered Maxwell code length in bytes
        #[arg(long)]
        max_code_bytes: Option<usize>,
        /// Shaders per `--prepare-shaders` batch (0 = single batch)
        #[arg(long, default_value_t = 500)]
        batch_size: usize,
        /// Per-batch idle watchdog timeout in seconds (0 disables)
        #[arg(long, default_value_t = DEFAULT_IDLE_TIMEOUT_SECS)]
        idle_timeout: u64,
        /// Per-batch hard wall-clock timeout in seconds (0 disables)
        #[arg(long, default_value_t = DEFAULT_BATCH_TIMEOUT_SECS)]
        batch_timeout: u64,
        /// Continue with remaining batches if a batch trips the watchdog
        #[arg(long)]
        skip_stalled_batches: bool,
        /// Parallel translator process count (`TOTK_PREWARM_XLATE`)
        #[arg(long)]
        xlate_procs: Option<usize>,
    },
    /// Inspect an existing TOTKSPRG, TOTKSANS, or TOTKSPRP binary shader cache file
    InspectShaders {
        /// Path to shader-programs.bin, shader-answers.bin, or shader-prepared.bin
        path: PathBuf,
    },
    /// Fold loose shader-cache files (.spv, .res.json, .use, in/*.in) into a single shader-cache.pack
    PackShaderCache {
        /// Path to the shader-cache directory next to the game executable
        #[arg(long)]
        dir: PathBuf,
        /// Keep the loose files instead of deleting them after packing
        #[arg(long)]
        keep: bool,
    },
    /// Pure-Rust Mario Kart World (1.0.0 / 1.8.0) ARM64 lift + compile + link into mkwgame.dll
    MkwBuild {
        /// ExeFS directory (main, subsdk0, [subsdk1], sdk)
        #[arg(long)]
        exefs: PathBuf,
        /// Game directory receiving mkwgame.dll and mkwgame.id
        #[arg(long)]
        out: PathBuf,
        /// Working directory for generated C and incremental .o files
        #[arg(long)]
        work: PathBuf,
        /// Runtime headers root (directory containing cpu/ and core/boot/gamelib.h)
        #[arg(long)]
        runtime_headers: PathBuf,
        /// Patches directory (containing patches-mkw.txt / patches-mkw-180.txt) or exact file
        #[arg(long)]
        patches: PathBuf,
        /// Path to libmkw.dll.a import library
        #[arg(long)]
        import_lib: PathBuf,
        /// RT_GAME_ID hex string (matching mkw.exe's mkwgame.id)
        #[arg(long)]
        game_id: String,
        /// LLVM toolchain directory (containing bin/clang.exe)
        #[arg(long)]
        toolchain: PathBuf,
        /// Path to ninja.exe
        #[arg(long)]
        ninja: PathBuf,
        /// Optional mods directory
        #[arg(long)]
        mods: Option<PathBuf>,
        /// Worker threads (0 = auto)
        #[arg(long, default_value_t = 0)]
        jobs: usize,
        /// Emit compact progress lines
        #[arg(long)]
        progress: bool,
    },
    /// Pure-Rust Mario Kart World offline shader extractor + Ampere SM86 -> Vulkan SPIR-V compiler
    MkwShaders {
        /// RomFS directory OR .nup archive
        #[arg(long)]
        romfs: PathBuf,
        /// ExeFS directory (for embedded BNSH in main)
        #[arg(long)]
        exefs: PathBuf,
        /// Output directory receiving <key>.spv and <key>.res.json
        #[arg(long)]
        out: PathBuf,
        /// Scan entire RomFS instead of Shader/Effect/Layout/Lib
        #[arg(long)]
        everything: bool,
        /// Worker threads (0 = all CPUs)
        #[arg(long, default_value_t = 0)]
        jobs: usize,
        /// Emit progress <done> <total> lines
        #[arg(long)]
        progress: bool,
        /// Optional dir to dump raw task/mesh .ctl+.code for inspection
        #[arg(long)]
        dump_raw: Option<PathBuf>,
    },
}

fn run() -> Result<ExitCode> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::InspectNup { nup, json } => {
            let info = inspect_nup(&nup)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&info)?);
            } else {
                println!(
                    "NUP: {} ({:.2} MiB, {} files, {} packages)",
                    info.path.display(),
                    info.file_size as f64 / (1024.0 * 1024.0),
                    info.total_files,
                    info.packages.len()
                );
                for p in &info.packages {
                    println!(
                        "  [{}] {:016x} kind={:<6} ver={} disp={:?} name={:?} exefs={} ({:.1} MiB) romfs={} ({:.1} MiB)",
                        p.index,
                        p.title_id,
                        p.kind.as_str(),
                        p.version,
                        p.display_version,
                        p.title_name,
                        p.exefs_file_count,
                        p.exefs_total_bytes as f64 / (1024.0 * 1024.0),
                        p.romfs_file_count,
                        p.romfs_total_bytes as f64 / (1024.0 * 1024.0),
                    );
                }
            }
            Ok(ExitCode::SUCCESS)
        }
        Cmd::ExtractNup {
            nup,
            out,
            only,
            overlay_update,
            package_index,
            title_id,
            extract_aoc_to,
            extract_nros_to,
            extract_nros_prefix,
            no_verify,
        } => {
            let parsed_tid = match title_id {
                Some(ref s) if !s.trim().is_empty() => {
                    let h = s.trim().trim_start_matches("0x").trim_start_matches("0X");
                    Some(u64::from_str_radix(h, 16)?)
                }
                _ => None,
            };
            let opts = ExtractOptions {
                package: match package_index {
                    Some(i) => PackageSelect::Index(i),
                    None if overlay_update => PackageSelect::Update,
                    None => PackageSelect::Base,
                },
                overlay_update,
                only: match only {
                    OnlyArg::All => ExtractOnly::All,
                    OnlyArg::Exefs => ExtractOnly::ExeFs,
                    OnlyArg::Romfs => ExtractOnly::RomFs,
                },
                verify_sha256: !no_verify,
                target_title_id: parsed_tid,
                extract_aoc_to,
            };
            let rep = extract_nup(&nup, &out, &opts)?;
            let nro_cnt = if let Some(ref nro_out) = extract_nros_to {
                extract_nros_from_nup(&nup, &extract_nros_prefix, nro_out, parsed_tid)?
            } else {
                0
            };
            println!(
                "Extracted packages {:?} in {} ms (exefs: {} extracted / {} skipped; romfs: {} extracted / {} skipped; aoc packs: {}; nros: {})",
                rep.selected_packages,
                rep.elapsed_ms,
                rep.exefs.as_ref().map(|t| t.extracted_files).unwrap_or(0),
                rep.exefs.as_ref().map(|t| t.skipped_files).unwrap_or(0),
                rep.romfs.as_ref().map(|t| t.extracted_files).unwrap_or(0),
                rep.romfs.as_ref().map(|t| t.skipped_files).unwrap_or(0),
                rep.aoc.len(),
                nro_cnt,
            );
            Ok(ExitCode::SUCCESS)
        }
        Cmd::PackRomfs { dir, out } => {
            let rep = pack_romfs(&dir, &out)?;
            println!(
                "Packed {} files ({} bytes, sha256={}) in {} ms -> {}",
                rep.file_count,
                rep.total_bytes,
                rep.romfs_sha256,
                rep.elapsed_ms,
                out.display()
            );
            Ok(ExitCode::SUCCESS)
        }
        Cmd::RomfsIndex {
            romfs,
            out,
            title_id,
            aoc_v2_out,
            placeholder,
        } => {
            if placeholder {
                write_romfs_placeholder(&out)?;
                println!("Wrote ROMFS_MISSING placeholder to {}", out.display());
            } else if romfs.is_file()
                && romfs
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("nup"))
            {
                let parsed_tid = match title_id {
                    Some(ref s) if !s.trim().is_empty() => {
                        let h = s.trim().trim_start_matches("0x").trim_start_matches("0X");
                        Some(u64::from_str_radix(h, 16)?)
                    }
                    _ => None,
                };
                let res = write_romfs_index_from_nup(&romfs, &out, parsed_tid)?;
                println!(
                    "Wrote TOTKRFS2 direct-NUP romfs-index.bin ({} files, {} bytes, index_sha256={}) in {} ms",
                    res.file_count, res.index_bytes_len, res.index_sha256, res.elapsed_ms
                );
                if let Some(ref aoc_root) = aoc_v2_out {
                    let aocs = write_aoc_indexes_from_nup(&romfs, aoc_root, parsed_tid)?;
                    for a in aocs {
                        println!(
                            "Wrote TOTKRFS2 direct-NUP aoc-{}/aoc-index.bin ({} files, {} bytes) in {} ms",
                            a.aoc_index, a.file_count, a.index_bytes_len, a.elapsed_ms
                        );
                    }
                }
            } else if romfs.join("index.json").is_file() {
                let res = write_romfs_index(&romfs, &out)?;
                println!(
                    "Wrote TOTKRFS1 romfs-index.bin ({} files, {} bytes, index_sha256={}) in {} ms",
                    res.file_count, res.index_bytes_len, res.index_sha256, res.elapsed_ms
                );
            } else if romfs.is_dir() {
                let res = write_romfs_index_from_loose_dir(&romfs, &out)?;
                println!(
                    "Wrote TOTKRFS3 direct loose-folder romfs-index.bin ({} files, {} bytes, index_sha256={}) in {} ms",
                    res.file_count, res.index_bytes_len, res.index_sha256, res.elapsed_ms
                );
            } else {
                let res = write_romfs_index(&romfs, &out)?;
                println!(
                    "Wrote TOTKRFS1 romfs-index.bin ({} files, {} bytes, index_sha256={}) in {} ms",
                    res.file_count, res.index_bytes_len, res.index_sha256, res.elapsed_ms
                );
            }
            Ok(ExitCode::SUCCESS)
        }
        Cmd::VerifyExefs { exefs, expected } => {
            let manifest = ExpectedManifest::from_file(&expected)?;
            let rep = verify_exefs(&exefs, &manifest)?;
            let ok_count = rep
                .entries
                .iter()
                .filter(|e| e.status == st_romfs::FileVerifyStatus::Ok)
                .count();
            println!(
                "ExeFS verify ({} {}): {} / {} ok ({:.1} MiB) in {} ms",
                manifest.short_name.as_deref().unwrap_or("title"),
                manifest.display_version.as_deref().unwrap_or(""),
                ok_count,
                rep.entries.len(),
                rep.total_bytes as f64 / (1024.0 * 1024.0),
                rep.elapsed_ms
            );
            if !rep.is_ok() {
                for e in rep.failures() {
                    eprintln!("  FAIL {}: {:?}", e.name, e.status);
                }
                return Ok(ExitCode::FAILURE);
            }
            Ok(ExitCode::SUCCESS)
        }
        Cmd::NroToNso {
            input,
            output,
            want_sha256,
        } => {
            let nro_bytes = std::fs::read(&input)
                .with_context(|| format!("failed to read NRO {}", input.display()))?;
            let nso_bytes = st_romfs::nro_to_nso(&nro_bytes, want_sha256.as_deref())?;
            if let Some(parent) = output.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(&output, &nso_bytes)
                .with_context(|| format!("failed to write NSO {}", output.display()))?;
            use sha2::Digest;
            let got_sha = hex::encode(sha2::Sha256::digest(&nso_bytes));
            println!(
                "Synthesized {} ({} bytes, sha256={})",
                output.display(),
                nso_bytes.len(),
                got_sha
            );
            Ok(ExitCode::SUCCESS)
        }
        Cmd::Lift {
            exefs,
            out,
            modules,
            nro_dir,
            nro_filter,
            patches,
            mods,
            jobs,
            chunk_fns,
            chunk_bytes,
            big_fn,
            limit,
            reg_locals,
            no_callee_saved_trust,
            quiet,
        } => {
            let mut cfg = LiftConfig::new(exefs, out);
            cfg.modules = modules.map(|s| {
                s.split(',')
                    .map(str::trim)
                    .filter(|m| !m.is_empty())
                    .map(ToOwned::to_owned)
                    .collect()
            });
            cfg.nro_dir = nro_dir;
            cfg.nro_filter = nro_filter.map(|s| {
                s.split(',')
                    .map(str::trim)
                    .filter(|m| !m.is_empty())
                    .map(ToOwned::to_owned)
                    .collect()
            });
            cfg.patches = patches;
            cfg.mods_dir = mods;
            cfg.jobs = jobs;
            cfg.chunk_fns = chunk_fns;
            cfg.chunk_bytes = chunk_bytes;
            cfg.big_fn = big_fn;
            cfg.limit = limit;
            cfg.reg_locals = reg_locals;
            cfg.callee_saved = !no_callee_saved_trust;
            cfg.quiet = quiet;
            let rep = run_lift(&cfg)?;
            let total_fns: usize = rep.modules.iter().map(|m| m.discover_stats.functions).sum();
            let total_chunks: usize = rep.modules.iter().map(|m| m.chunks).sum();
            let total_mb: f64 = rep.modules.iter().map(|m| m.c_bytes).sum::<usize>() as f64
                / (1024.0 * 1024.0);
            println!(
                "Lifted {} modules ({} functions, {} chunks, {:.1} MiB C) in {:.2}s",
                rep.modules.len(),
                total_fns,
                total_chunks,
                total_mb,
                rep.total_s
            );
            Ok(ExitCode::SUCCESS)
        }
        Cmd::Build {
            gen_dir,
            out,
            exefs,
            romfs,
            profile,
            expected,
            runtime,
            runtime_lib,
            toolchain,
            sysroot,
            deps,
            bin,
            ninja,
            modules,
            jobs,
            port_version,
        } => {
            let cfg = build::BuildConfig {
                gen_dir,
                out_dir: out,
                exefs_dir: exefs,
                romfs_dir: romfs,
                profile_dir: profile,
                expected_json: expected,
                runtime_dir: runtime,
                runtime_lib,
                toolchain_dir: toolchain,
                sysroot,
                deps_dir: deps,
                bin_dir: bin,
                ninja,
                modules: modules.map(|s| {
                    s.split(',')
                        .map(str::trim)
                        .filter(|m| !m.is_empty())
                        .map(ToOwned::to_owned)
                        .collect()
                }),
                jobs,
                port_version,
            };
            let exe = build::run_build(&cfg)?;
            println!("Built {}", exe.display());
            Ok(ExitCode::SUCCESS)
        }
        Cmd::ScanShaders {
            romfs,
            extra_romfs,
            exefs,
            separate_samplers,
            no_iostore,
            all_nintendo,
            compare,
            out,
            json,
        } => {
            let mut opts = ScanOptions::for_romfs(romfs);
            opts.extra_romfs = extra_romfs;
            opts.exefs = exefs;
            opts.lower_opts = Nvn2LowerOptions {
                include_separate_samplers: separate_samplers,
            };
            opts.scan_ue5_iostore = !no_iostore;
            opts.scan_all_nintendo_files = all_nintendo;

            let res = scan_shaders(&opts)?;
            let overlap = if let Some(ref_path) = compare {
                Some(compute_overlap(&res.shaders, &ref_path)?)
            } else {
                None
            };
            if let Some(seed_dir) = out {
                let mut pw = PrewarmOptions::for_build_dir(seed_dir);
                pw.no_run = true;
                let rep = write_seed_files(&res.shaders, &pw)?;
                eprintln!(
                    "Wrote seed: {} programs ({:.2} MiB) & {} answers ({:.2} KiB) in {} ms",
                    rep.seed_programs_count,
                    rep.seed_programs_bytes as f64 / (1024.0 * 1024.0),
                    rep.seed_answers_count,
                    rep.seed_answers_bytes as f64 / 1024.0,
                    rep.seed_write_ms
                );
            }
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "stats": res.stats,
                        "overlap": overlap,
                    }))?
                );
            } else {
                let s = &res.stats;
                println!(
                    "Scanned {} unique programs (VS={}, TCS={}, TES={}, GS={}, FS={}, CS={}) in {} ms",
                    s.unique_programs,
                    s.stages.vs,
                    s.stages.tcs,
                    s.stages.tes,
                    s.stages.gs,
                    s.stages.fs,
                    s.stages.cs,
                    s.total_ms
                );
                if let Some(ov) = overlap {
                    println!(
                        "Overlap vs reference: {}/{} ({:.2}%)",
                        ov.matched_total, ov.reference_total, ov.overlap_pct
                    );
                }
            }
            Ok(ExitCode::SUCCESS)
        }
        Cmd::PrewarmShaders {
            romfs,
            mut extra_romfs,
            build_dir,
            exe,
            exefs,
            separate_samplers,
            no_iostore,
            merge_programs,
            merge_answers,
            no_run,
            max_shaders,
            max_code_bytes,
            batch_size,
            idle_timeout,
            batch_timeout,
            skip_stalled_batches,
            xlate_procs,
        } => {
            // Auto-discover Switch 2 Upgrade Pack / DLC `aoc-*` directories inside build_dir
            if let Ok(rd) = std::fs::read_dir(&build_dir) {
                let mut aocs: Vec<PathBuf> = rd
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| {
                        p.is_dir()
                            && p.file_name()
                                .and_then(|n| n.to_str())
                                .is_some_and(|n| n.to_ascii_lowercase().starts_with("aoc-"))
                            && (p.join("aoc-index.bin").is_file()
                                || (p.join("romfs.bin").is_file() && p.join("index.json").is_file()))
                    })
                    .collect();
                aocs.sort();
                for aoc in aocs {
                    if !extra_romfs.contains(&aoc) {
                        extra_romfs.push(aoc);
                    }
                }
            }

            let mut scan_opts = ScanOptions::for_romfs(romfs);
            scan_opts.extra_romfs = extra_romfs;
            scan_opts.exefs = exefs;
            scan_opts.lower_opts = Nvn2LowerOptions {
                include_separate_samplers: separate_samplers,
            };
            scan_opts.scan_ue5_iostore = !no_iostore;

            let scan = scan_shaders(&scan_opts)?;
            println!(
                "Scanned {} unique programs (VS={}, FS={}, CS={}, GS={}) in {} ms",
                scan.stats.unique_programs,
                scan.stats.stages.vs,
                scan.stats.stages.fs,
                scan.stats.stages.cs,
                scan.stats.stages.gs,
                scan.stats.total_ms
            );

            let auto_prg = build_dir.join("shader-programs.bin");
            let auto_ans = build_dir.join("shader-answers.bin");
            let mut pw = PrewarmOptions::for_build_dir(build_dir);
            pw.exe_path = exe;
            pw.merge_programs = merge_programs.or_else(|| auto_prg.is_file().then_some(auto_prg));
            pw.merge_answers = merge_answers.or_else(|| auto_ans.is_file().then_some(auto_ans));
            pw.no_run = no_run;
            pw.max_shaders = max_shaders;
            pw.max_code_bytes = max_code_bytes;
            pw.batch_size = if batch_size == 0 {
                None
            } else {
                Some(batch_size)
            };
            pw.idle_timeout_secs = idle_timeout;
            pw.batch_timeout_secs = batch_timeout;
            pw.skip_stalled_batches = skip_stalled_batches;
            pw.xlate_procs = xlate_procs;

            let rep = run_prewarm(&scan.shaders, &pw)?;
            println!(
                "Seed: {} programs ({:.2} MiB), {} answers ({:.2} KiB) written in {} ms (skipped_oversize={})",
                rep.seed_programs_count,
                rep.seed_programs_bytes as f64 / (1024.0 * 1024.0),
                rep.seed_answers_count,
                rep.seed_answers_bytes as f64 / 1024.0,
                rep.seed_write_ms,
                rep.skipped_oversize,
            );
            if let Some(code) = rep.exit_code {
                println!(
                    "Prepare: rc={} across {} batch(es) (stalled={}) in {} ms, prepared_variants={:?}, shader_cache_files={:?}",
                    code,
                    rep.batches_run,
                    rep.batches_stalled,
                    rep.prepare_ms,
                    rep.prepared_variants_count,
                    rep.shader_cache_files
                );
                if code != 0 {
                    return Ok(ExitCode::FAILURE);
                }
            }
            Ok(ExitCode::SUCCESS)
        }
        Cmd::InspectShaders { path } => {
            let magic = std::fs::read(&path)?;
            if magic.len() < 8 {
                anyhow::bail!("file too small: {}", path.display());
            }
            match &magic[0..8] {
                b"TOTKSPRG" => {
                    let progs = read_programs_file(&path)?;
                    let mut st = StageCounts::default();
                    for p in &progs {
                        st.inc(p.stage);
                    }
                    println!(
                        "TOTKSPRG {}: {} records (VS={}, TCS={}, TES={}, GS={}, FS={}, CS={})",
                        path.display(),
                        progs.len(),
                        st.vs,
                        st.tcs,
                        st.tes,
                        st.gs,
                        st.fs,
                        st.cs
                    );
                }
                b"TOTKSANS" => {
                    let ans = read_answers_file(&path)?;
                    let mut st = StageCounts::default();
                    for a in &ans {
                        st.inc(a.stage);
                    }
                    println!(
                        "TOTKSANS {}: {} records (VS={}, TCS={}, TES={}, GS={}, FS={}, CS={})",
                        path.display(),
                        ans.len(),
                        st.vs,
                        st.tcs,
                        st.tes,
                        st.gs,
                        st.fs,
                        st.cs
                    );
                }
                b"TOTKSPRP" => {
                    let prp = read_prepared_file(&path)?;
                    println!("TOTKSPRP {}: {} prepared variants", path.display(), prp.len());
                }
                other => {
                    anyhow::bail!("unrecognized magic {:?} in {}", other, path.display());
                }
            }
            Ok(ExitCode::SUCCESS)
        }
        Cmd::PackShaderCache { dir, keep } => {
            let rep = pack_shader_cache(&dir, keep)?;
            println!(
                "{}: {} entries, {:.1} MiB ({} loose files folded in{}) in {} ms",
                rep.pack_path.display(),
                rep.total_entries,
                rep.pack_bytes as f64 / (1024.0 * 1024.0),
                rep.folded_loose_files,
                if rep.skipped_invalid > 0 {
                    format!(", {} unreadable/empty skipped", rep.skipped_invalid)
                } else {
                    String::new()
                },
                rep.elapsed_ms,
            );
            Ok(ExitCode::SUCCESS)
        }
        Cmd::MkwBuild {
            exefs,
            out,
            work,
            runtime_headers,
            patches,
            import_lib,
            game_id,
            toolchain,
            ninja,
            mods,
            jobs,
            progress,
        } => {
            let cfg = mkw::MkwBuildConfig {
                exefs_dir: exefs,
                out_dir: out,
                work_dir: work,
                runtime_headers_dir: runtime_headers,
                patches_dir: patches,
                import_lib,
                game_id,
                toolchain_dir: toolchain,
                ninja,
                mods_dir: mods,
                jobs,
                progress,
            };
            mkw::run_mkw_build(&cfg)?;
            Ok(ExitCode::SUCCESS)
        }
        Cmd::MkwShaders {
            romfs,
            exefs,
            out,
            everything,
            jobs,
            progress,
            dump_raw,
        } => {
            let cfg = mkw::MkwShadersConfig {
                romfs,
                exefs,
                out_dir: out,
                everything,
                jobs,
                progress,
                dump_raw_dir: dump_raw,
            };
            mkw::run_mkw_shaders(&cfg)?;
            Ok(ExitCode::SUCCESS)
        }
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(err) => {
            eprintln!("error: {err:#}");
            ExitCode::FAILURE
        }
    }
}

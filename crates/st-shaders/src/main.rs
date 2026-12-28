//! `st-shaders` standalone CLI for offline Switch / Switch 2 shader scanning & precompilation.

use anyhow::Result;
use clap::{Parser, Subcommand};
use std::path::PathBuf;
use st_shaders::{
    Nvn2LowerOptions, PrewarmOptions, ScanOptions, StageCounts, compute_overlap,
    read_answers_file, read_prepared_file, read_programs_file, run_prewarm, scan_shaders,
    write_seed_files,
};

#[derive(Parser)]
#[command(
    name = "st-shaders",
    about = "Universal parallel Rust Switch / Switch 2 offline shader scanner & precompiler"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Scan a RomFS (packed index.json+romfs.bin, loose dir, or .zip) and optional ExeFS for shaders.
    Scan {
        /// Path to RomFS directory (packed or loose) or archive (.zip/.pak).
        romfs: PathBuf,
        /// Optional ExeFS directory (for NSO0 embedded BNSH shaders).
        #[arg(long)]
        exefs: Option<PathBuf>,
        /// Include control[0xb4..0xb5] separate texture/sampler counts in DKC1 (Star Fox / newer runtimes).
        #[arg(long)]
        separate_samplers: bool,
        /// Skip UE5 IoStore .utoc/.ucas scan (scan GlobalShaderCache in .pak only).
        #[arg(long)]
        no_iostore: bool,
        /// Scan every non-media Nintendo RomFS file (not just standard shader directories).
        #[arg(long)]
        all_nintendo: bool,
        /// Optional runtime-captured shader-programs.bin to measure exact code_hash overlap against.
        #[arg(long)]
        compare: Option<PathBuf>,
        /// Optional directory to write seed-programs.bin and seed-answers.bin without running --prepare-shaders.
        #[arg(long)]
        write_seed: Option<PathBuf>,
        /// Emit full JSON report to stdout.
        #[arg(long)]
        json: bool,
    },
    /// Scan RomFS and run `<game>.exe --prepare-shaders` to build shader-cache & shader-prepared.bin.
    Prewarm {
        /// Path to RomFS directory (packed or loose) or archive.
        romfs: PathBuf,
        /// Build directory holding `<game>.exe` and `ns2_xlate.exe`.
        build_dir: PathBuf,
        /// Optional explicit `<game>.exe` path.
        #[arg(long)]
        exe: Option<PathBuf>,
        /// Optional ExeFS directory.
        #[arg(long)]
        exefs: Option<PathBuf>,
        /// Include control[0xb4..0xb5] separate texture/sampler counts in DKC1 (Star Fox / newer runtimes).
        #[arg(long)]
        separate_samplers: bool,
        /// Skip UE5 IoStore .utoc/.ucas scan (GlobalShaderCache only).
        #[arg(long)]
        no_iostore: bool,
        /// Optional existing shader-programs.bin to merge into the seed.
        #[arg(long)]
        merge_programs: Option<PathBuf>,
        /// Optional existing shader-answers.bin to merge into the seed.
        #[arg(long)]
        merge_answers: Option<PathBuf>,
        /// Write seed files only (do not invoke `<game>.exe --prepare-shaders`).
        #[arg(long)]
        no_run: bool,
        /// Optional max shader count to write to the seed (for quick smoke tests).
        #[arg(long)]
        max_shaders: Option<usize>,
        /// Optional max lowered Maxwell code length in bytes (skips multi-MB SPIR-V megakernels).
        #[arg(long)]
        max_code_bytes: Option<usize>,
        /// Shaders per `--prepare-shaders` batch (0 = single batch; default 1000 to bound RAM).
        #[arg(long, default_value_t = 1000)]
        batch_size: usize,
        /// Per-batch idle watchdog timeout in seconds (default 45; 0 disables).
        #[arg(long, default_value_t = st_shaders::DEFAULT_IDLE_TIMEOUT_SECS)]
        idle_timeout: u64,
        /// Per-batch hard wall-clock timeout in seconds (default 180; 0 disables).
        #[arg(long, default_value_t = st_shaders::DEFAULT_BATCH_TIMEOUT_SECS)]
        batch_timeout: u64,
        /// Continue with remaining batches if a batch trips the watchdog instead of aborting.
        #[arg(long)]
        skip_stalled_batches: bool,
        /// Parallel translator process count (`TOTK_PREWARM_XLATE`).
        #[arg(long)]
        xlate_procs: Option<usize>,
    },
    /// Inspect an existing `TOTKSPRG`, `TOTKSANS`, or `TOTKSPRP` binary file.
    Inspect {
        /// Path to `shader-programs.bin`, `shader-answers.bin`, or `shader-prepared.bin`.
        path: PathBuf,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Scan {
            romfs,
            exefs,
            separate_samplers,
            no_iostore,
            all_nintendo,
            compare,
            write_seed,
            json,
        } => {
            let mut opts = ScanOptions::for_romfs(romfs);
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

            if let Some(seed_dir) = write_seed {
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
                let payload = serde_json::json!({
                    "stats": res.stats,
                    "overlap": overlap,
                });
                println!("{}", serde_json::to_string_pretty(&payload)?);
            } else {
                let s = &res.stats;
                println!("=== st-shaders scan ===");
                for c in &s.containers_scanned {
                    println!("  container: {c}");
                }
                println!(
                    "  raw NVN2 extracted: {} (unique: {})",
                    s.raw_nvn2_extracted, s.raw_nvn2_unique
                );
                println!(
                    "  NVN2 lowered: {} ok, {} failed; NVN1 direct: {}",
                    s.nvn2_lowered_ok, s.nvn2_lower_failed, s.nvn1_direct
                );
                println!(
                    "  unique runtime programs: {} (VS={}, TCS={}, TES={}, GS={}, FS={}, CS={})",
                    s.unique_programs,
                    s.stages.vs,
                    s.stages.tcs,
                    s.stages.tes,
                    s.stages.gs,
                    s.stages.fs,
                    s.stages.cs
                );
                println!(
                    "  timing: extract={} ms, lower={} ms, total={} ms",
                    s.extract_ms, s.lower_ms, s.total_ms
                );
                if !s.lower_failure_groups.is_empty() {
                    println!("  lowering failure groups (top 10):");
                    let mut groups: Vec<_> = s.lower_failure_groups.iter().collect();
                    groups.sort_by(|a, b| b.1.cmp(a.1));
                    for (msg, cnt) in groups.into_iter().take(10) {
                        println!("    {cnt:5}x  {msg}");
                    }
                }
                if let Some(ov) = overlap {
                    println!(
                        "  overlap vs reference: {}/{} ({:.2}%) [VS {}/{}, FS {}/{}, CS {}/{}, GS {}/{}]",
                        ov.matched_total,
                        ov.reference_total,
                        ov.overlap_pct,
                        ov.matched_by_stage.vs,
                        ov.reference_by_stage.vs,
                        ov.matched_by_stage.fs,
                        ov.reference_by_stage.fs,
                        ov.matched_by_stage.cs,
                        ov.reference_by_stage.cs,
                        ov.matched_by_stage.gs,
                        ov.reference_by_stage.gs,
                    );
                    if !ov.missing_sample_hashes.is_empty() {
                        println!("  missing sample: {:?}", ov.missing_sample_hashes);
                    }
                }
            }
        }
        Commands::Prewarm {
            romfs,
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
            let mut scan_opts = ScanOptions::for_romfs(romfs);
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

            let mut pw = PrewarmOptions::for_build_dir(build_dir);
            pw.exe_path = exe;
            pw.merge_programs = merge_programs;
            pw.merge_answers = merge_answers;
            pw.no_run = no_run;
            pw.max_shaders = max_shaders;
            pw.max_code_bytes = max_code_bytes;
            pw.batch_size = if batch_size == 0 { None } else { Some(batch_size) };
            pw.idle_timeout_secs = idle_timeout;
            pw.batch_timeout_secs = batch_timeout;
            pw.skip_stalled_batches = skip_stalled_batches;
            pw.xlate_procs = xlate_procs;

            let rep = run_prewarm(&scan.shaders, &pw)?;
            println!(
                "Seed: {} programs ({:.2} MiB), {} answers ({:.2} KiB) written in {} ms (merged {} progs / {} ans, skipped_oversize={})",
                rep.seed_programs_count,
                rep.seed_programs_bytes as f64 / (1024.0 * 1024.0),
                rep.seed_answers_count,
                rep.seed_answers_bytes as f64 / 1024.0,
                rep.seed_write_ms,
                rep.merged_existing_programs,
                rep.merged_existing_answers,
                rep.skipped_oversize,
            );
            if let Some(code) = rep.exit_code {
                println!(
                    "Prepare: rc={} across {} batch(es) in {} ms, prepared_variants={:?}, shader_cache_files={:?}",
                    code, rep.batches_run, rep.prepare_ms, rep.prepared_variants_count, rep.shader_cache_files
                );
                if code != 0 {
                    std::process::exit(code);
                }
            }
        }
        Commands::Inspect { path } => {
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
        }
    }
    Ok(())
}

//! Offline shader seed writer and `<game>.exe --prepare-shaders` prewarm orchestrator.
//!
//! Features:
//! - Concurrent background `stdout` & `stderr` pipe draining (never deadlocks on full Windows pipe buffers)
//! - Dual hard watchdog:
//!   1. **Per-batch idle watchdog** (default `45s` without new stdout/stderr output or `shader-cache/` growth)
//!   2. **Per-batch hard wall-clock timeout** (default `180s`)
//! - **Clean process-tree termination** (`taskkill /F /T /PID <pid>` on Windows, `kill -KILL` on Unix)
//!   so orphaned `<game>.exe` and `ns2_xlate.exe` worker trees can never remain resident in RAM
//! - Batched prewarm (`batch_size`) that frees Vulkan driver compiler memory between batches
//!   (safe for 16 GB RAM end-user machines) and merges all `shader-prepared.bin` (`TOTKSPRP`)
//!   records in priority order
//! - Optional `max_code_bytes` cap to skip pathological multi-MB SPIR-V engine megakernels

use crate::formats::nvn2::LoweredShader;
use crate::formats::totksprg::{
    GfxShaderAnswers, GfxStage, PreparedRecord, ProgramRecord, SeedAnswerRecord, read_answers_file,
    read_prepared_file, read_programs_file, write_answers_file, write_prepared_file,
    write_programs_file,
};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

pub const DEFAULT_IDLE_TIMEOUT_SECS: u64 = 45;
pub const DEFAULT_BATCH_TIMEOUT_SECS: u64 = 180;

/// Options for writing `seed-programs.bin` + `seed-answers.bin` and running `--prepare-shaders`.
#[derive(Debug, Clone)]
pub struct PrewarmOptions {
    /// Directory containing `<game>.exe`, `ns2_xlate.exe`, `ns2_xlate.id`, DLLs, etc.
    pub build_dir: PathBuf,
    /// Optional explicit executable path (auto-detected inside `build_dir` if `None`).
    pub exe_path: Option<PathBuf>,
    /// Optional path to an existing `shader-programs.bin` to merge alongside scanned shaders.
    pub merge_programs: Option<PathBuf>,
    /// Optional path to an existing `shader-answers.bin` to merge alongside default answers.
    pub merge_answers: Option<PathBuf>,
    /// If true, skips invoking `<game>.exe --prepare-shaders` (writes seed files only).
    pub no_run: bool,
    /// Priority byte assigned to offline-scanned shaders (`0=title, 1=warm, 2=rest`).
    pub default_priority: u8,
    /// Optional limit on the number of scanned shaders written to the seed.
    pub max_shaders: Option<usize>,
    /// Optional upper bound on lowered Maxwell `code.len()` in bytes for scanned shaders
    /// (e.g., `Some(16384)` or `Some(65536)` skips unused UE5 Nanite/Lumen megakernels whose
    /// SPIR-V exceeds 2-4 MB and can OOM/stall GPU drivers during 24-thread compilation).
    pub max_code_bytes: Option<usize>,
    /// Number of shader variants per `<game>.exe --prepare-shaders` batch (`None` = single run).
    /// Batching resets the Vulkan driver's compiler arena between chunks so 16 GB RAM PCs don't OOM.
    pub batch_size: Option<usize>,
    /// Parallel translator process count (`TOTK_PREWARM_XLATE`).
    pub xlate_procs: Option<usize>,
    /// Per-batch idle watchdog timeout in seconds (0 = disabled; default 45s without new
    /// stdout/stderr output or `shader-cache/` growth).
    pub idle_timeout_secs: u64,
    /// Per-batch hard wall-clock timeout in seconds (0 = disabled; default 180s).
    pub batch_timeout_secs: u64,
    /// When true, a batch that trips the watchdog is cleanly killed, recorded in
    /// `PrewarmReport.watchdog_trips`, and skipped so remaining batches can continue.
    /// When false (default), a watchdog trip cleans up the process tree and returns an error.
    pub skip_stalled_batches: bool,
    /// When true, streams child progress lines to stderr as they arrive.
    pub verbose_progress: bool,
}

/// Alias matching workspace naming conventions (`PrewarmConfig` / `PrewarmOptions`).
pub type PrewarmConfig = PrewarmOptions;

impl PrewarmOptions {
    pub fn for_build_dir(build_dir: impl Into<PathBuf>) -> Self {
        Self {
            build_dir: build_dir.into(),
            exe_path: None,
            merge_programs: None,
            merge_answers: None,
            no_run: false,
            default_priority: 2,
            max_shaders: None,
            max_code_bytes: None,
            batch_size: Some(1000),
            xlate_procs: None,
            idle_timeout_secs: DEFAULT_IDLE_TIMEOUT_SECS,
            batch_timeout_secs: DEFAULT_BATCH_TIMEOUT_SECS,
            skip_stalled_batches: false,
            verbose_progress: true,
        }
    }
}

/// Why the prewarm watchdog terminated a child process tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WatchdogReason {
    IdleTimeout,
    HardBatchTimeout,
}

/// Diagnostic record captured whenever the watchdog kills a stalled batch.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WatchdogTrip {
    pub batch_index: usize,
    pub batch_total: usize,
    pub shader_count: usize,
    pub reason: WatchdogReason,
    pub elapsed_ms: u64,
    pub pid: u32,
    pub message: String,
}

/// Summary report returned by `write_seed_files` and `run_prewarm`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrewarmReport {
    pub seed_programs_path: PathBuf,
    pub seed_answers_path: PathBuf,
    pub seed_programs_count: usize,
    pub seed_answers_count: usize,
    pub seed_programs_bytes: usize,
    pub seed_answers_bytes: usize,
    pub skipped_oversize: usize,
    pub merged_existing_programs: usize,
    pub merged_existing_answers: usize,
    pub batches_run: usize,
    pub batches_stalled: usize,
    pub watchdog_trips: Vec<WatchdogTrip>,
    pub exe_path: Option<PathBuf>,
    pub exit_code: Option<i32>,
    pub prepared_variants_count: Option<usize>,
    pub shader_cache_files: Option<usize>,
    pub seed_write_ms: u64,
    pub prepare_ms: u64,
    pub stdout_lines: Vec<String>,
    pub stderr_lines: Vec<String>,
}

/// Outcome of a single watchdog-monitored child process run.
#[derive(Debug)]
pub struct MonitoredRunOutcome {
    pub exit_code: Option<i32>,
    pub tripped: Option<WatchdogTrip>,
    pub elapsed_ms: u64,
    pub stdout_lines: Vec<String>,
    pub stderr_lines: Vec<String>,
}

struct SeedSet {
    progs: Vec<ProgramRecord>,
    ans: Vec<SeedAnswerRecord>,
    skipped_oversize: usize,
    merged_existing_programs: usize,
    merged_existing_answers: usize,
}

fn build_seed_set(scanned: &[LoweredShader], opts: &PrewarmOptions) -> Result<SeedSet> {
    let mut progs_by_hash: HashMap<[u8; 32], ProgramRecord> = HashMap::new();
    let mut ans_list: Vec<SeedAnswerRecord> = Vec::new();
    let mut seen_ans: HashSet<([u8; 32], [u8; 148])> = HashSet::new();

    let mut merged_existing_programs = 0usize;
    let mut merged_existing_answers = 0usize;
    let mut skipped_oversize = 0usize;

    if let Some(prg_path) = &opts.merge_programs
        && prg_path.is_file()
    {
        for p in read_programs_file(prg_path)? {
            if progs_by_hash.insert(p.code_hash, p).is_none() {
                merged_existing_programs += 1;
            }
        }
    }
    if let Some(ans_path) = &opts.merge_answers
        && ans_path.is_file()
    {
        for mut a in read_answers_file(ans_path)? {
            if !progs_by_hash.contains_key(&a.code_hash) {
                continue;
            }
            let packed = a.answers.pack_v2();
            if seen_ans.insert((a.code_hash, packed)) {
                a.input_id = [0u8; 32];
                ans_list.push(a);
                merged_existing_answers += 1;
            }
        }
    }

    let mut added_scanned = 0usize;
    for sh in scanned {
        if let Some(limit) = opts.max_shaders
            && added_scanned >= limit
        {
            break;
        }
        let stage = sh.program.stage;
        if !matches!(stage, GfxStage::Vs | GfxStage::Fs | GfxStage::Cs | GfxStage::Gs) {
            continue;
        }
        if stage == GfxStage::Gs && sh.is_passthrough_gs {
            continue;
        }
        if let Some(max_bytes) = opts.max_code_bytes
            && sh.program.code.len() > max_bytes
        {
            skipped_oversize += 1;
            continue;
        }
        let chash = sh.program.code_hash;
        progs_by_hash
            .entry(chash)
            .or_insert_with(|| sh.program.clone());
        let ans = GfxShaderAnswers::default_for_stage(stage, &sh.program.control, sh.geometry_input);
        let packed = ans.pack_v2();
        if seen_ans.insert((chash, packed)) {
            ans_list.push(SeedAnswerRecord {
                stage,
                code_hash: chash,
                input_id: [0u8; 32],
                answers: ans,
                priority: opts.default_priority.min(2),
            });
            added_scanned += 1;
        }
    }

    ans_list.sort_by(|a, b| a.priority.cmp(&b.priority).then(a.code_hash.cmp(&b.code_hash)));

    let mut progs: Vec<ProgramRecord> = progs_by_hash.into_values().collect();
    progs.sort_by(|a, b| a.code_hash.cmp(&b.code_hash));

    Ok(SeedSet {
        progs,
        ans: ans_list,
        skipped_oversize,
        merged_existing_programs,
        merged_existing_answers,
    })
}

/// Writes `seed-programs.bin` (`TOTKSPRG` v1) and `seed-answers.bin` (`TOTKSANS` v2) into
/// `opts.build_dir`.
pub fn write_seed_files(
    scanned: &[LoweredShader],
    opts: &PrewarmOptions,
) -> Result<PrewarmReport> {
    let t0 = Instant::now();
    std::fs::create_dir_all(&opts.build_dir)
        .with_context(|| format!("create build dir {}", opts.build_dir.display()))?;

    let set = build_seed_set(scanned, opts)?;
    let seed_programs_path = opts.build_dir.join("seed-programs.bin");
    let seed_answers_path = opts.build_dir.join("seed-answers.bin");
    let seed_programs_bytes = write_programs_file(&seed_programs_path, &set.progs)?;
    let seed_answers_bytes = write_answers_file(&seed_answers_path, &set.ans)?;

    Ok(PrewarmReport {
        seed_programs_path,
        seed_answers_path,
        seed_programs_count: set.progs.len(),
        seed_answers_count: set.ans.len(),
        seed_programs_bytes,
        seed_answers_bytes,
        skipped_oversize: set.skipped_oversize,
        merged_existing_programs: set.merged_existing_programs,
        merged_existing_answers: set.merged_existing_answers,
        batches_run: 0,
        batches_stalled: 0,
        watchdog_trips: Vec::new(),
        exe_path: None,
        exit_code: None,
        prepared_variants_count: None,
        shader_cache_files: None,
        seed_write_ms: t0.elapsed().as_millis() as u64,
        prepare_ms: 0,
        stdout_lines: Vec::new(),
        stderr_lines: Vec::new(),
    })
}

/// Auto-detects the game executable inside `build_dir` (matching `tools/prepare_shaders.py`).
pub fn detect_game_exe(build_dir: &Path) -> Option<PathBuf> {
    const KNOWN: &[&str] = &[
        "yatmb.exe",
        "starfox.exe",
        "sunhound.exe",
        "ff.exe",
        "dkb.exe",
        "mkw.exe",
        "mtf.exe",
        "totk.exe",
        "botw.exe",
        "yatmb",
        "starfox",
        "sunhound",
        "ff",
        "dkb",
        "mkw",
        "mtf",
        "totk",
        "botw",
    ];
    for name in KNOWN {
        let p = build_dir.join(name);
        if p.is_file() {
            return Some(p);
        }
    }
    let rd = std::fs::read_dir(build_dir).ok()?;
    for ent in rd.flatten() {
        let p = ent.path();
        if !p.is_file() {
            continue;
        }
        let low = ent.file_name().to_string_lossy().to_ascii_lowercase();
        if low.ends_with(".exe")
            && !low.ends_with("_xlate.exe")
            && !low.ends_with("launcher.exe")
            && low != "uninstall.exe"
        {
            return Some(p);
        }
    }
    None
}

/// Cleanly kills a process and its entire descendant process tree (e.g., `<game>.exe` + all
/// spawned `ns2_xlate.exe` worker processes) so nothing can remain resident in RAM.
pub fn kill_process_tree(pid: u32) {
    #[cfg(windows)]
    {
        let _ = Command::new("taskkill")
            .args(["/F", "/T", "/PID", &pid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    #[cfg(unix)]
    {
        let _ = Command::new("kill")
            .args(["-KILL", &format!("-{pid}")])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        let _ = Command::new("kill")
            .args(["-KILL", &pid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
}

/// Runs a configured `Command` under a dual hard watchdog:
/// - **Idle watchdog** (`idle_timeout`): fires if neither stdout/stderr nor optional
///   `watch_dir` (`shader-cache/`) shows any new activity within `idle_timeout`.
/// - **Hard wall-clock watchdog** (`hard_timeout`): fires unconditionally after `hard_timeout`
///   even if the child continues producing output.
///
/// Always drains `stdout` & `stderr` asynchronously on background threads, and invokes
/// `kill_process_tree(pid)` + `child.kill()` + `child.wait()` on timeout.
pub fn run_monitored_command(
    cmd: &mut Command,
    watch_dir: Option<&Path>,
    idle_timeout: Option<Duration>,
    hard_timeout: Option<Duration>,
    verbose: bool,
    batch_index: usize,
    batch_total: usize,
    shader_count: usize,
) -> Result<MonitoredRunOutcome> {
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd.spawn().context("spawn monitored child process")?;
    let pid = child.id();
    let start = Instant::now();
    let last_activity_ms = Arc::new(AtomicU64::new(0));
    let batch_label = format!("batch {batch_index}/{batch_total}");

    let stdout_pipe = child.stdout.take().expect("piped stdout");
    let stderr_pipe = child.stderr.take().expect("piped stderr");

    let act_out = Arc::clone(&last_activity_ms);
    let label_out = batch_label.clone();
    let t_out = std::thread::spawn(move || {
        let mut lines = Vec::new();
        let reader = BufReader::new(stdout_pipe);
        for line in reader.lines().map_while(Result::ok) {
            act_out.store(start.elapsed().as_millis() as u64, Ordering::Relaxed);
            if verbose {
                eprintln!("  [{label_out} stdout] {line}");
            }
            lines.push(line);
        }
        lines
    });

    let act_err = Arc::clone(&last_activity_ms);
    let label_err = batch_label.clone();
    let t_err = std::thread::spawn(move || {
        let mut lines = Vec::new();
        let reader = BufReader::new(stderr_pipe);
        for line in reader.lines().map_while(Result::ok) {
            act_err.store(start.elapsed().as_millis() as u64, Ordering::Relaxed);
            if verbose
                && (line.contains("prepare")
                    || line.contains("prebuild")
                    || line.contains("failed")
                    || line.contains("error"))
            {
                eprintln!("  [{label_err} stderr] {line}");
            }
            lines.push(line);
        }
        lines
    });

    let idle_ms = idle_timeout.map(|d| d.as_millis() as u64).filter(|&v| v > 0);
    let hard_ms = hard_timeout.map(|d| d.as_millis() as u64).filter(|&v| v > 0);
    let mut last_cache_check_ms = 0u64;
    let mut last_cache_mtime = watch_dir.and_then(dir_latest_mtime);

    let mut tripped: Option<WatchdogTrip> = None;
    let mut exit_code: Option<i32> = None;

    loop {
        if let Some(st) = child.try_wait()? {
            exit_code = st.code();
            break;
        }

        let now_ms = start.elapsed().as_millis() as u64;

        // Every 2 seconds, check O(1) directory mtime on `shader-cache/` and `shader-cache/in/`
        // (avoids walking hundreds of thousands of loose files on Windows NTFS).
        if let Some(dir) = watch_dir
            && now_ms.saturating_sub(last_cache_check_ms) >= 2000
        {
            last_cache_check_ms = now_ms;
            let cur_mtime = dir_latest_mtime(dir);
            if cur_mtime.is_some() && cur_mtime != last_cache_mtime {
                last_cache_mtime = cur_mtime;
                last_activity_ms.store(now_ms, Ordering::Relaxed);
            }
        }

        let hard_exceeded = hard_ms.is_some_and(|limit| now_ms >= limit);
        let idle_exceeded = idle_ms.is_some_and(|limit| {
            let last = last_activity_ms.load(Ordering::Relaxed);
            now_ms.saturating_sub(last) >= limit
        });

        if hard_exceeded || idle_exceeded {
            let reason = if hard_exceeded {
                WatchdogReason::HardBatchTimeout
            } else {
                WatchdogReason::IdleTimeout
            };
            let msg = match reason {
                WatchdogReason::IdleTimeout => format!(
                    "{batch_label} ({shader_count} shaders, pid {pid}) stalled with no output or shader-cache growth for >= {} ms; killed process tree",
                    idle_ms.unwrap_or(0)
                ),
                WatchdogReason::HardBatchTimeout => format!(
                    "{batch_label} ({shader_count} shaders, pid {pid}) exceeded hard batch wall-clock timeout ({} ms); killed process tree",
                    hard_ms.unwrap_or(0)
                ),
            };
            if verbose {
                eprintln!("  [watchdog] {msg}");
            }
            kill_process_tree(pid);
            let _ = child.kill();
            let _ = child.wait();
            tripped = Some(WatchdogTrip {
                batch_index,
                batch_total,
                shader_count,
                reason,
                elapsed_ms: start.elapsed().as_millis() as u64,
                pid,
                message: msg,
            });
            break;
        }

        std::thread::sleep(Duration::from_millis(50));
    }

    let stdout_lines = t_out.join().unwrap_or_default();
    let stderr_lines = t_err.join().unwrap_or_default();

    Ok(MonitoredRunOutcome {
        exit_code,
        tripped,
        elapsed_ms: start.elapsed().as_millis() as u64,
        stdout_lines,
        stderr_lines,
    })
}

/// Writes seed files and invokes `<game>.exe --prepare-shaders` (in bounded memory-safe batches
/// when `opts.batch_size` is set), guarded by dual idle + hard wall-clock watchdogs, then merges
/// all prepared variants into `shader-prepared.bin`.
pub fn run_prewarm(scanned: &[LoweredShader], opts: &PrewarmOptions) -> Result<PrewarmReport> {
    let t0 = Instant::now();
    std::fs::create_dir_all(&opts.build_dir)
        .with_context(|| format!("create build dir {}", opts.build_dir.display()))?;

    let set = build_seed_set(scanned, opts)?;
    let seed_programs_path = opts.build_dir.join("seed-programs.bin");
    let seed_answers_path = opts.build_dir.join("seed-answers.bin");
    let prp_path = opts.build_dir.join("shader-prepared.bin");
    let cache_dir = opts.build_dir.join("shader-cache");

    if opts.no_run {
        let seed_programs_bytes = write_programs_file(&seed_programs_path, &set.progs)?;
        let seed_answers_bytes = write_answers_file(&seed_answers_path, &set.ans)?;
        return Ok(PrewarmReport {
            seed_programs_path,
            seed_answers_path,
            seed_programs_count: set.progs.len(),
            seed_answers_count: set.ans.len(),
            seed_programs_bytes,
            seed_answers_bytes,
            skipped_oversize: set.skipped_oversize,
            merged_existing_programs: set.merged_existing_programs,
            merged_existing_answers: set.merged_existing_answers,
            batches_run: 0,
            batches_stalled: 0,
            watchdog_trips: Vec::new(),
            exe_path: None,
            exit_code: None,
            prepared_variants_count: None,
            shader_cache_files: None,
            seed_write_ms: t0.elapsed().as_millis() as u64,
            prepare_ms: 0,
            stdout_lines: Vec::new(),
            stderr_lines: Vec::new(),
        });
    }

    let exe = match &opts.exe_path {
        Some(p) => p.clone(),
        None => detect_game_exe(&opts.build_dir).ok_or_else(|| {
            anyhow::anyhow!(
                "no game executable found in {} to run --prepare-shaders",
                opts.build_dir.display()
            )
        })?,
    };
    if !exe.is_file() {
        bail!("game executable does not exist: {}", exe.display());
    }

    let prog_map: HashMap<[u8; 32], &ProgramRecord> =
        set.progs.iter().map(|p| (p.code_hash, p)).collect();

    let batch_sz = opts
        .batch_size
        .filter(|&n| n > 0)
        .unwrap_or(set.ans.len().max(1));
    let chunks: Vec<&[SeedAnswerRecord]> = if set.ans.is_empty() {
        Vec::new()
    } else {
        set.ans.chunks(batch_sz).collect()
    };

    let seed_write_ms = t0.elapsed().as_millis() as u64;
    let t_prep = Instant::now();

    let idle_timeout = (opts.idle_timeout_secs > 0).then(|| Duration::from_secs(opts.idle_timeout_secs));
    let hard_timeout = (opts.batch_timeout_secs > 0).then(|| Duration::from_secs(opts.batch_timeout_secs));

    let mut all_stdout = Vec::new();
    let mut all_stderr = Vec::new();
    let mut merged_prepared: Vec<PreparedRecord> = Vec::new();
    let mut seen_iids: HashSet<[u8; 32]> = HashSet::new();
    let mut watchdog_trips: Vec<WatchdogTrip> = Vec::new();
    let mut batches_run = 0usize;
    let mut last_code = 0i32;

    for (bi, ans_chunk) in chunks.iter().enumerate() {
        let mut batch_progs = Vec::new();
        let mut seen_ch = HashSet::new();
        for a in *ans_chunk {
            if seen_ch.insert(a.code_hash)
                && let Some(p) = prog_map.get(&a.code_hash)
            {
                batch_progs.push((*p).clone());
            }
        }
        write_programs_file(&seed_programs_path, &batch_progs)?;
        write_answers_file(&seed_answers_path, ans_chunk)?;

        if opts.verbose_progress {
            eprintln!(
                "Running {} --prepare-shaders (batch {}/{}: {} variants, idle={}s, hard={}s)...",
                exe.file_name().unwrap_or_default().to_string_lossy(),
                bi + 1,
                chunks.len(),
                ans_chunk.len(),
                opts.idle_timeout_secs,
                opts.batch_timeout_secs,
            );
        }

        let mut cmd = Command::new(&exe);
        cmd.arg("--prepare-shaders").current_dir(&opts.build_dir);
        if let Some(procs) = opts.xlate_procs {
            cmd.env("TOTK_PREWARM_XLATE", procs.to_string());
        }

        batches_run += 1;
        let outcome = run_monitored_command(
            &mut cmd,
            Some(&cache_dir),
            idle_timeout,
            hard_timeout,
            opts.verbose_progress,
            bi + 1,
            chunks.len(),
            ans_chunk.len(),
        )?;
        all_stdout.extend(outcome.stdout_lines);
        all_stderr.extend(outcome.stderr_lines);

        // Even if a batch stalled during driver GPL warm, preserve any translated variants
        // already written to shader-prepared.bin before the stall.
        if prp_path.is_file()
            && let Ok(recs) = read_prepared_file(&prp_path)
        {
            for r in recs {
                if seen_iids.insert(r.input_id) {
                    merged_prepared.push(r);
                }
            }
        }

        // Fold this batch's loose files into a lightweight `.batch-XXXX.pack` immediately so
        // `shader-cache/` never accumulates hundreds of thousands of loose files on NTFS/Defender.
        if chunks.len() > 1 && cache_dir.is_dir() {
            let batch_pack = cache_dir.join(format!(".batch-{bi:04}.pack"));
            if let Ok(folded) = pack_loose_into_batch_pack(&cache_dir, &batch_pack)
                && folded > 0
                && opts.verbose_progress
            {
                eprintln!(
                    "  [batch {}/{}] folded {} loose shader files into temporary batch pack",
                    bi + 1,
                    chunks.len(),
                    folded
                );
            }
        }

        if let Some(trip) = outcome.tripped {
            let msg = trip.message.clone();
            watchdog_trips.push(trip);
            if !opts.skip_stalled_batches {
                // Restore combined seed & partial shader-prepared.bin before returning error.
                let _ = write_programs_file(&seed_programs_path, &set.progs);
                let _ = write_answers_file(&seed_answers_path, &set.ans);
                if !merged_prepared.is_empty() {
                    merged_prepared.sort_by(|a, b| a.priority.cmp(&b.priority));
                    let _ = write_prepared_file(&prp_path, &merged_prepared);
                }
                bail!("watchdog tripped: {msg}");
            }
            last_code = 0;
            continue;
        }

        last_code = outcome.exit_code.unwrap_or(-1);
        if last_code != 0 {
            break;
        }
    }

    let seed_programs_bytes = write_programs_file(&seed_programs_path, &set.progs)?;
    let seed_answers_bytes = write_answers_file(&seed_answers_path, &set.ans)?;
    if chunks.len() > 1 && !merged_prepared.is_empty() {
        merged_prepared.sort_by(|a, b| a.priority.cmp(&b.priority));
        write_prepared_file(&prp_path, &merged_prepared)?;
    }

    let prepared_variants_count = if prp_path.is_file() {
        read_prepared_file(&prp_path).ok().map(|v| v.len())
    } else {
        None
    };

    // Remove temporary seed blobs once prewarm completed cleanly (normal play reads shader-prepared.bin + shader-cache.pack).
    if last_code == 0 && watchdog_trips.is_empty() {
        let _ = fs::remove_file(&seed_programs_path);
        let _ = fs::remove_file(&seed_answers_path);
    }

    // Fold thousands of loose shader-cache files (<key>.spv, .res.json, .use, in/*.in)
    // into a single binary `shader-cache/shader-cache.pack` (TKSPACK1) read directly by runtime/gfx_shader.c.
    if cache_dir.is_dir() {
        match pack_shader_cache(&cache_dir, false) {
            Ok(pack_rep) if pack_rep.folded_loose_files > 0 || pack_rep.total_entries > 0 => {
                if opts.verbose_progress {
                    eprintln!(
                        "Packed {}: {} entries ({:.1} MiB, folded {} loose files into 1 pack file in {} ms)",
                        pack_rep.pack_path.display(),
                        pack_rep.total_entries,
                        pack_rep.pack_bytes as f64 / (1024.0 * 1024.0),
                        pack_rep.folded_loose_files,
                        pack_rep.elapsed_ms,
                    );
                }
            }
            Ok(_) => {}
            Err(err) => {
                if opts.verbose_progress {
                    eprintln!("Note: shader-cache.pack skipped ({err:#}); loose cache files preserved");
                }
            }
        }
    }

    let shader_cache_files = if cache_dir.is_dir() {
        Some(count_files_recursive(&cache_dir))
    } else {
        None
    };

    Ok(PrewarmReport {
        seed_programs_path,
        seed_answers_path,
        seed_programs_count: set.progs.len(),
        seed_answers_count: set.ans.len(),
        seed_programs_bytes,
        seed_answers_bytes,
        skipped_oversize: set.skipped_oversize,
        merged_existing_programs: set.merged_existing_programs,
        merged_existing_answers: set.merged_existing_answers,
        batches_run,
        batches_stalled: watchdog_trips.len(),
        watchdog_trips,
        exe_path: Some(exe),
        exit_code: Some(last_code),
        prepared_variants_count,
        shader_cache_files,
        seed_write_ms,
        prepare_ms: t_prep.elapsed().as_millis() as u64,
        stdout_lines: all_stdout,
        stderr_lines: all_stderr,
    })
}

fn dir_latest_mtime(dir: &Path) -> Option<std::time::SystemTime> {
    let m0 = fs::metadata(dir).ok().and_then(|m| m.modified().ok());
    let m1 = fs::metadata(dir.join("in"))
        .ok()
        .and_then(|m| m.modified().ok());
    match (m0, m1) {
        (Some(a), Some(b)) => Some(if a >= b { a } else { b }),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

fn count_files_recursive(dir: &Path) -> usize {
    let mut total = 0usize;
    if let Ok(rd) = std::fs::read_dir(dir) {
        for ent in rd.flatten() {
            let p = ent.path();
            if p.is_dir() {
                total += count_files_recursive(&p);
            } else if p.is_file() {
                total += 1;
            }
        }
    }
    total
}

/// Magic header for `shader-cache/shader-cache.pack` (must match `runtime/gfx_shader.c` `pack_open`).
pub const SHADER_PACK_MAGIC: &[u8; 8] = b"TKSPACK1";
const SHADER_PACK_FILE: &str = "shader-cache.pack";
const SHADER_USER_PACK_FILE: &str = "shader-cache-user.pack";
const SHADER_USE_SIZE: usize = 20;

/// Summary returned by [`pack_shader_cache`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PackShaderCacheReport {
    pub pack_path: PathBuf,
    pub total_entries: usize,
    pub folded_loose_files: usize,
    pub skipped_invalid: usize,
    pub pack_bytes: u64,
    pub elapsed_ms: u64,
}

fn parse_hex32(s: &str) -> Option<[u8; 32]> {
    if s.len() != 64 {
        return None;
    }
    let bytes = s.as_bytes();
    let mut out = [0u8; 32];
    for i in 0..32 {
        let hi = match bytes[i * 2] {
            b'0'..=b'9' => bytes[i * 2] - b'0',
            b'a'..=b'f' => bytes[i * 2] - b'a' + 10,
            _ => return None,
        };
        let lo = match bytes[i * 2 + 1] {
            b'0'..=b'9' => bytes[i * 2 + 1] - b'0',
            b'a'..=b'f' => bytes[i * 2 + 1] - b'a' + 10,
            _ => return None,
        };
        out[i] = (hi << 4) | lo;
    }
    Some(out)
}

fn parse_loose_shader_entry(file_name: &str, in_subdir: bool) -> Option<(u32, [u8; 32])> {
    if in_subdir {
        let stem = file_name.strip_suffix(".in")?;
        return Some((4, parse_hex32(stem)?));
    }
    if let Some(stem) = file_name.strip_suffix(".cs.spv") {
        return Some((5, parse_hex32(stem)?));
    }
    if let Some(stem) = file_name.strip_suffix(".spv") {
        return Some((1, parse_hex32(stem)?));
    }
    if let Some(stem) = file_name.strip_suffix(".res.json") {
        return Some((2, parse_hex32(stem)?));
    }
    if let Some(stem) = file_name.strip_suffix(".use") {
        return Some((3, parse_hex32(stem)?));
    }
    None
}

fn read_existing_shader_pack(path: &Path) -> BTreeMap<(u32, [u8; 32]), (u64, u32)> {
    let mut out = BTreeMap::new();
    let Ok(mut f) = File::open(path) else {
        return out;
    };
    let Ok(meta) = f.metadata() else {
        return out;
    };
    let file_size = meta.len();
    let mut head = [0u8; 16];
    if f.read_exact(&mut head).is_err() || &head[0..8] != SHADER_PACK_MAGIC {
        return out;
    }
    let count = u32::from_le_bytes(head[8..12].try_into().unwrap()) as usize;
    let index_bytes = match count.checked_mul(48) {
        Some(n) if (n as u64) + 16 <= file_size => n,
        _ => return out,
    };
    let mut raw = vec![0u8; index_bytes];
    if f.read_exact(&mut raw).is_err() {
        return out;
    }
    for i in 0..count {
        let ent = &raw[i * 48..(i + 1) * 48];
        let mut name = [0u8; 32];
        name.copy_from_slice(&ent[0..32]);
        let kind = u32::from_le_bytes(ent[32..36].try_into().unwrap());
        let len = u32::from_le_bytes(ent[36..40].try_into().unwrap());
        let off = u64::from_le_bytes(ent[40..48].try_into().unwrap());
        if off.checked_add(len as u64).is_some_and(|end| end <= file_size) {
            out.insert((kind, name), (off, len));
        }
    }
    out
}

fn valid_pack_payload(kind: u32, data: &[u8]) -> bool {
    if kind == 3 {
        data.len() == SHADER_USE_SIZE
    } else {
        !data.is_empty()
    }
}

/// Folds only the loose shader files currently sitting in `cache_dir` (`.spv`, `.res.json`,
/// `.use`, `in/*.in`) into a standalone temporary `TKSPACK1` file (`batch_pack_path`) and deletes
/// the folded loose files immediately. This keeps per-batch disk I/O O(batch_size) instead of
/// rewriting a multi-GB `shader-cache.pack` after every batch while preventing 100k–300k loose
/// files from piling up on NTFS.
fn pack_loose_into_batch_pack(cache_dir: &Path, batch_pack_path: &Path) -> Result<usize> {
    let mut loose: BTreeMap<(u32, [u8; 32]), PathBuf> = BTreeMap::new();
    for (dir, in_sub) in [(cache_dir.to_path_buf(), false), (cache_dir.join("in"), true)] {
        if let Ok(rd) = fs::read_dir(&dir) {
            for ent in rd.flatten() {
                if !ent.file_type().map(|t| t.is_file()).unwrap_or(false) {
                    continue;
                }
                if let Some(name) = ent.file_name().to_str()
                    && let Some(key) = parse_loose_shader_entry(name, in_sub)
                {
                    loose.insert(key, ent.path());
                }
            }
        }
    }
    if loose.is_empty() {
        return Ok(0);
    }

    let tmp_path = batch_pack_path.with_extension("pack.tmp");
    let header_and_index_len = 16u64 + 48u64 * (loose.len() as u64);
    let mut written_loose: Vec<PathBuf> = Vec::with_capacity(loose.len());
    let mut index_entries: Vec<[u8; 48]> = Vec::with_capacity(loose.len());
    let mut cur_offset = header_and_index_len;

    {
        let out_file = File::create(&tmp_path)
            .with_context(|| format!("create {}", tmp_path.display()))?;
        let mut writer = BufWriter::with_capacity(4 << 20, out_file);
        writer.write_all(&vec![0u8; header_and_index_len as usize])?;
        for (key, p) in &loose {
            let Ok(bytes) = fs::read(p) else {
                continue;
            };
            if !valid_pack_payload(key.0, &bytes) {
                continue;
            }
            let Ok(len_u32) = u32::try_from(bytes.len()) else {
                continue;
            };
            writer.write_all(&bytes)?;
            let mut ent = [0u8; 48];
            ent[0..32].copy_from_slice(&key.1);
            ent[32..36].copy_from_slice(&key.0.to_le_bytes());
            ent[36..40].copy_from_slice(&len_u32.to_le_bytes());
            ent[40..48].copy_from_slice(&cur_offset.to_le_bytes());
            index_entries.push(ent);
            written_loose.push(p.clone());
            cur_offset += bytes.len() as u64;
        }
        writer.flush()?;
        let mut raw_file = writer.into_inner()?;
        raw_file.seek(SeekFrom::Start(0))?;
        let mut head = [0u8; 16];
        head[0..8].copy_from_slice(SHADER_PACK_MAGIC);
        head[8..12].copy_from_slice(&(index_entries.len() as u32).to_le_bytes());
        raw_file.write_all(&head)?;
        for ent in &index_entries {
            raw_file.write_all(ent)?;
        }
        raw_file.sync_all()?;
    }

    if let Err(first_err) = fs::rename(&tmp_path, batch_pack_path) {
        if batch_pack_path.exists() {
            let _ = fs::remove_file(batch_pack_path);
            fs::rename(&tmp_path, batch_pack_path).with_context(|| {
                format!(
                    "replace {} with {} (initial error: {first_err})",
                    batch_pack_path.display(),
                    tmp_path.display()
                )
            })?;
        } else {
            return Err(first_err.into());
        }
    }

    for p in &written_loose {
        let _ = fs::remove_file(p);
    }
    Ok(written_loose.len())
}

/// Folds loose shader-cache files (`<key>.spv`, `<key>.res.json`, `<key>.use`, `in/<key>.in`)
/// plus any per-batch `.batch-*.pack` temp packs into a single `TKSPACK1` binary archive
/// (`<cache_dir>/shader-cache.pack`) matching `runtime/gfx_shader.c` byte-for-byte, merging any
/// existing pack entries, streaming progress to stderr, and optionally deleting folded files.
pub fn pack_shader_cache(cache_dir: &Path, keep_loose: bool) -> Result<PackShaderCacheReport> {
    let t0 = Instant::now();
    if !cache_dir.is_dir() {
        bail!("shader-cache directory does not exist: {}", cache_dir.display());
    }
    let pack_path = cache_dir.join(SHADER_PACK_FILE);
    let user_pack_path = cache_dir.join(SHADER_USER_PACK_FILE);
    let existing = read_existing_shader_pack(&pack_path);
    let user_existing = read_existing_shader_pack(&user_pack_path);

    let mut batch_pack_paths: Vec<PathBuf> = Vec::new();
    let mut loose: BTreeMap<(u32, [u8; 32]), PathBuf> = BTreeMap::new();
    for (dir, in_sub) in [(cache_dir.to_path_buf(), false), (cache_dir.join("in"), true)] {
        if let Ok(rd) = fs::read_dir(&dir) {
            for ent in rd.flatten() {
                if !ent.file_type().map(|t| t.is_file()).unwrap_or(false) {
                    continue;
                }
                if let Some(name) = ent.file_name().to_str() {
                    if !in_sub && name.starts_with(".batch-") && name.ends_with(".pack") {
                        batch_pack_paths.push(ent.path());
                        continue;
                    }
                    if let Some(key) = parse_loose_shader_entry(name, in_sub) {
                        loose.insert(key, ent.path());
                    }
                }
            }
        }
    }
    batch_pack_paths.sort();

    let mut batch_indexes: Vec<(PathBuf, BTreeMap<(u32, [u8; 32]), (u64, u32)>)> = Vec::new();
    let mut batch_entry_map: HashMap<(u32, [u8; 32]), (usize, u64, u32)> = HashMap::new();
    let mut batch_total_folded = 0usize;
    for bp in &batch_pack_paths {
        let idx = read_existing_shader_pack(bp);
        if !idx.is_empty() {
            let b_i = batch_indexes.len();
            batch_total_folded += idx.len();
            for (&k, &(off, len)) in &idx {
                batch_entry_map.insert(k, (b_i, off, len));
            }
            batch_indexes.push((bp.clone(), idx));
        }
    }

    if loose.is_empty() && user_existing.is_empty() && batch_entry_map.is_empty() {
        let pack_bytes = fs::metadata(&pack_path).map(|m| m.len()).unwrap_or(0);
        return Ok(PackShaderCacheReport {
            pack_path,
            total_entries: existing.len(),
            folded_loose_files: 0,
            skipped_invalid: 0,
            pack_bytes,
            elapsed_ms: t0.elapsed().as_millis() as u64,
        });
    }

    let mut all_keys: Vec<(u32, [u8; 32])> = Vec::with_capacity(
        existing.len() + user_existing.len() + batch_entry_map.len() + loose.len(),
    );
    all_keys.extend(existing.keys().copied());
    all_keys.extend(user_existing.keys().copied());
    all_keys.extend(batch_entry_map.keys().copied());
    all_keys.extend(loose.keys().copied());
    all_keys.sort_unstable();
    all_keys.dedup();

    let total_keys = all_keys.len();
    eprintln!(
        "Packing shader-cache.pack: merging {} entries ({} loose, {} batch packs)...",
        total_keys,
        loose.len(),
        batch_indexes.len()
    );
    let _ = std::io::stderr().flush();

    let tmp_path = cache_dir.join(format!("{SHADER_PACK_FILE}.tmp"));
    let header_and_index_len = 16u64 + 48u64 * (total_keys as u64);
    let mut written_loose: Vec<PathBuf> = Vec::with_capacity(loose.len());
    let mut index_entries: Vec<[u8; 48]> = Vec::with_capacity(total_keys);
    let mut skipped_invalid = 0usize;
    let mut cur_offset = header_and_index_len;

    {
        let mut old_file = if !existing.is_empty() {
            File::open(&pack_path).ok()
        } else {
            None
        };
        let mut user_file = if !user_existing.is_empty() {
            File::open(&user_pack_path).ok()
        } else {
            None
        };
        let mut batch_files: Vec<Option<File>> = batch_indexes
            .iter()
            .map(|(p, _)| File::open(p).ok())
            .collect();
        let out_file = File::create(&tmp_path)
            .with_context(|| format!("create {}", tmp_path.display()))?;
        let mut writer = BufWriter::with_capacity(4 << 20, out_file);
        // Reserve header + index table space
        writer.write_all(&vec![0u8; header_and_index_len as usize])?;

        for (ki, key) in all_keys.iter().enumerate() {
            if ki > 0 && ki % 20_000 == 0 {
                eprintln!("Packing shader-cache.pack: {ki}/{total_keys} entries...");
                let _ = std::io::stderr().flush();
            }
            let mut payload: Option<Vec<u8>> = None;
            if let Some(p) = loose.get(key)
                && let Ok(bytes) = fs::read(p)
                && valid_pack_payload(key.0, &bytes)
            {
                written_loose.push(p.clone());
                payload = Some(bytes);
            }
            if payload.is_none()
                && let Some(&(b_i, off, len)) = batch_entry_map.get(key)
                && let Some(ref mut bf) = batch_files[b_i]
                && bf.seek(SeekFrom::Start(off)).is_ok()
            {
                let mut buf = vec![0u8; len as usize];
                if bf.read_exact(&mut buf).is_ok() && valid_pack_payload(key.0, &buf) {
                    payload = Some(buf);
                }
            }
            if payload.is_none()
                && let Some(&(off, len)) = user_existing.get(key)
                && let Some(ref mut uf) = user_file
                && uf.seek(SeekFrom::Start(off)).is_ok()
            {
                let mut buf = vec![0u8; len as usize];
                if uf.read_exact(&mut buf).is_ok() && valid_pack_payload(key.0, &buf) {
                    payload = Some(buf);
                }
            }
            if payload.is_none()
                && let Some(&(off, len)) = existing.get(key)
                && let Some(ref mut old) = old_file
                && old.seek(SeekFrom::Start(off)).is_ok()
            {
                let mut buf = vec![0u8; len as usize];
                if old.read_exact(&mut buf).is_ok() && valid_pack_payload(key.0, &buf) {
                    payload = Some(buf);
                }
            }
            let Some(data) = payload else {
                skipped_invalid += 1;
                continue;
            };
            let Ok(len_u32) = u32::try_from(data.len()) else {
                skipped_invalid += 1;
                continue;
            };
            writer.write_all(&data)?;
            let mut ent = [0u8; 48];
            ent[0..32].copy_from_slice(&key.1);
            ent[32..36].copy_from_slice(&key.0.to_le_bytes());
            ent[36..40].copy_from_slice(&len_u32.to_le_bytes());
            ent[40..48].copy_from_slice(&cur_offset.to_le_bytes());
            index_entries.push(ent);
            cur_offset += data.len() as u64;
        }

        writer.flush()?;
        let mut raw_file = writer.into_inner()?;
        raw_file.seek(SeekFrom::Start(0))?;
        let mut head = [0u8; 16];
        head[0..8].copy_from_slice(SHADER_PACK_MAGIC);
        head[8..12].copy_from_slice(&(index_entries.len() as u32).to_le_bytes());
        raw_file.write_all(&head)?;
        for ent in &index_entries {
            raw_file.write_all(ent)?;
        }
        raw_file.sync_all()?;
    }

    // Old pack & batch handles are now closed — atomic replace on Windows & Unix.
    if let Err(first_err) = fs::rename(&tmp_path, &pack_path) {
        if pack_path.exists() {
            let _ = fs::remove_file(&pack_path);
            fs::rename(&tmp_path, &pack_path).with_context(|| {
                format!(
                    "replace {} with {} (initial error: {first_err})",
                    pack_path.display(),
                    tmp_path.display()
                )
            })?;
        } else {
            return Err(first_err).with_context(|| {
                format!("rename {} to {}", tmp_path.display(), pack_path.display())
            });
        }
    }

    if !keep_loose {
        for p in &written_loose {
            let _ = fs::remove_file(p);
        }
        for bp in &batch_pack_paths {
            let _ = fs::remove_file(bp);
        }
        let _ = fs::remove_file(&user_pack_path);
        let _ = fs::remove_dir(cache_dir.join("in"));
    }

    Ok(PackShaderCacheReport {
        pack_path,
        total_entries: index_entries.len(),
        folded_loose_files: written_loose.len() + batch_total_folded,
        skipped_invalid,
        pack_bytes: cur_offset,
        elapsed_ms: t0.elapsed().as_millis() as u64,
    })
}

use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use sha2::{Digest, Sha256};

use crate::manifest::TitleManifest;

#[derive(Debug, Clone)]
pub struct InstallStatus {
    pub exefs_ready: bool,
    pub romfs_ready: bool,
    pub game_built: bool,
    pub game_needs_relink: bool,
    pub shaders_ready: bool,
    pub ini_exists: bool,
    pub st_recomp_path: Option<PathBuf>,
    pub expected_json_path: Option<PathBuf>,
    pub xlate_id_short: String,
}

#[derive(Debug, Clone, Default)]
pub struct SyncReport {
    pub translator_updated: bool,
    pub stale_caches_cleared: usize,
    pub files_synced: usize,
    pub new_xlate_id_short: String,
}

#[derive(Debug, Clone)]
pub struct PipelineProgress {
    pub running: bool,
    pub progress: f32,
    pub stage: String,
    pub last_error: Option<String>,
    pub logs: Vec<String>,
}

impl Default for PipelineProgress {
    fn default() -> Self {
        Self {
            running: false,
            progress: 0.0,
            stage: "Idle".to_owned(),
            last_error: None,
            logs: Vec::new(),
        }
    }
}

pub type SharedProgress = Arc<Mutex<PipelineProgress>>;

fn push_log(prog: &SharedProgress, line: impl Into<String>) {
    if let Ok(mut p) = prog.lock() {
        p.logs.push(line.into());
        if p.logs.len() > 2000 {
            let drain = p.logs.len() - 2000;
            p.logs.drain(..drain);
        }
    }
}

fn set_stage(prog: &SharedProgress, stage: impl Into<String>, progress: f32) {
    let stage = stage.into();
    if let Ok(mut p) = prog.lock() {
        p.stage = stage.clone();
        p.progress = progress.clamp(0.0, 1.0);
    }
    push_log(prog, format!("==> {stage}"));
}

pub fn find_st_recomp(root: &Path, bundle_dir: &Path) -> Option<PathBuf> {
    let exe = if cfg!(windows) {
        "st-recomp.exe"
    } else {
        "st-recomp"
    };
    let mut cands = vec![
        root.join(exe),
        root.join("bin").join(exe),
        bundle_dir.join(exe),
        bundle_dir.join("bin").join(exe),
    ];
    if let Ok(cur_exe) = std::env::current_exe()
        && let Some(dir) = cur_exe.parent()
    {
        cands.push(dir.join(exe));
        cands.push(dir.join("bin").join(exe));
    }
    if let Ok(cwd) = std::env::current_dir() {
        cands.push(cwd.join("target").join("release").join(exe));
        cands.push(cwd.join("bin").join(exe));
    }
    cands.into_iter().find(|p| p.is_file())
}

pub fn find_all_expected_jsons(
    manifest: &TitleManifest,
    root: &Path,
    bundle_dir: &Path,
) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for raw in std::iter::once(manifest.expected_json.as_str())
        .chain(manifest.alt_expected_jsons.iter().map(String::as_str))
    {
        let rel = Path::new(raw);
        let found = if rel.is_absolute() && rel.is_file() {
            Some(rel.to_path_buf())
        } else {
            let cands = [
                root.join(rel),
                bundle_dir.join(rel),
                root.join("tools")
                    .join("data")
                    .join(rel.file_name().unwrap_or_default()),
                bundle_dir
                    .join("tools")
                    .join("data")
                    .join(rel.file_name().unwrap_or_default()),
            ];
            cands.into_iter().find(|p| p.is_file())
        };
        if let Some(p) = found
            && !out.contains(&p)
        {
            out.push(p);
        }
    }
    out
}

pub fn find_expected_json(
    manifest: &TitleManifest,
    root: &Path,
    bundle_dir: &Path,
) -> Option<PathBuf> {
    find_all_expected_jsons(manifest, root, bundle_dir)
        .into_iter()
        .next()
}

pub fn compute_expected_build_stamp(manifest: &TitleManifest, bundle_dir: &Path) -> String {
    let rt_lib = bundle_dir.join(&manifest.runtime_lib);
    let lib_tag = if let Ok(bytes) = fs::read(&rt_lib) {
        let hex = hex::encode(Sha256::digest(&bytes));
        hex[..16].to_owned()
    } else {
        "missing".to_owned()
    };
    format!(
        "{}|{}|{}",
        manifest.port_version,
        lib_tag,
        manifest.modules.join(",")
    )
}

/// Keeps root runtime artifacts (`ns2_xlate.exe`, `ns2_xlate.id`, DLLs, Roboto font) synced with `bin/`
/// so upgrading from 0.1.x / 0.2.0 / Alpha-1g automatically upgrades the Pure-Rust SM86 shader compiler
/// and clears stale pipeline caches without touching saves, `.ini`, dumps, or mods.
pub fn sync_runtime_assets(
    _manifest: &TitleManifest,
    root: &Path,
    bundle_dir: &Path,
) -> Result<SyncReport> {
    let mut rep = SyncReport::default();
    let bin_dir = bundle_dir.join("bin");
    if !bin_dir.is_dir() {
        return Ok(rep);
    }

    let xlate_name = if cfg!(windows) {
        "ns2_xlate.exe"
    } else {
        "ns2_xlate"
    };
    let src_xlate = bin_dir.join(xlate_name);
    let src_id = bin_dir.join("ns2_xlate.id");

    if src_xlate.is_file() && src_id.is_file() {
        let want_id = fs::read_to_string(&src_id)
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        let want_short = want_id.chars().take(16).collect::<String>();
        rep.new_xlate_id_short = want_short.clone();

        let dst_xlate = root.join(xlate_name);
        let dst_id = root.join("ns2_xlate.id");
        let cur_id = fs::read_to_string(&dst_id)
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        let legacy_dkb_xlate = root.join("dkb_xlate.exe");
        let legacy_dkb_id = root.join("dkb_xlate.id");

        let need_xlate_sync = !dst_xlate.is_file()
            || cur_id != want_id
            || legacy_dkb_xlate.is_file()
            || legacy_dkb_id.is_file();

        if need_xlate_sync {
            let _ = fs::remove_file(&dst_xlate);
            let _ = fs::copy(&src_xlate, &dst_xlate);
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = fs::set_permissions(&dst_xlate, fs::Permissions::from_mode(0o755));
            }
            let _ = fs::copy(&src_id, &dst_id);
            let _ = fs::remove_file(&legacy_dkb_xlate);
            let _ = fs::remove_file(&legacy_dkb_id);
            rep.translator_updated = true;
            rep.files_synced += 2;

            // Clear stale translator-keyed caches when translator ID changed (never touch saves/ini/dumps).
            if !cur_id.is_empty() && cur_id != want_id || legacy_dkb_xlate.is_file() {
                for stale in [
                    "pipeline-cache.bin",
                    "pipeline-keys.bin",
                    "shader-prepared.bin",
                    "seed-programs.bin",
                    "seed-answers.bin",
                ] {
                    if fs::remove_file(root.join(stale)).is_ok() {
                        rep.stale_caches_cleared += 1;
                    }
                }
                let sc_dir = root.join("shader-cache");
                if sc_dir.is_dir() && !want_short.is_empty() {
                    // Remove stale packed shader caches built with an older translator ID
                    for stale_pack in ["shader-cache.pack", "shader-cache-user.pack"] {
                        if fs::remove_file(sc_dir.join(stale_pack)).is_ok() {
                            rep.stale_caches_cleared += 1;
                        }
                    }
                    if let Ok(entries) = fs::read_dir(&sc_dir) {
                        for entry in entries.flatten() {
                            let path = entry.path();
                            if path.is_file() {
                                let fname = entry.file_name().to_string_lossy().to_ascii_lowercase();
                                if (fname.ends_with(".spv") || fname.ends_with(".res.json"))
                                    && !fname.contains(&want_short)
                                {
                                    if fs::remove_file(&path).is_ok() {
                                        rep.stale_caches_cleared += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Sync runtime DLLs / shared libraries & font if missing or size differs
    for extra in [
        "SDL3.dll",
        "libopus-0.dll",
        "libiconv-2.dll",
        "sl.interposer.dll",
        "sl.common.dll",
        "sl.dlss.dll",
        "nvngx_dlss.dll",
        "sl.dlss_g.dll",
        "nvngx_dlssg.dll",
        "sl.reflex.dll",
        "sl.pcl.dll",
        "amd_fidelityfx_loader_vk.dll",
        "amd_fidelityfx_upscaler_vk.dll",
        "amd_fidelityfx_framegeneration_vk.dll",
        "LICENSE-AMD-FSR-SDK.md",
        "libxess.dll",
        "libxess_fg.dll",
        "libxell.dll",
        "LICENSE-INTEL-XESS-SDK.txt",
        "THIRD-PARTY-INTEL-XESS-SDK.txt",
        "libSDL3.so.0",
        "libavcodec.so.61",
        "libavutil.so.59",
        "Roboto-Medium.ttf",
        "LICENSE-Roboto.txt",
    ] {
        let src = bin_dir.join(extra);
        let dst = root.join(extra);
        if src.is_file() {
            let need_copy = match (fs::metadata(&src), fs::metadata(&dst)) {
                (Ok(sm), Ok(dm)) => sm.len() != dm.len(),
                (Ok(_), Err(_)) => true,
                _ => false,
            };
            if need_copy {
                let _ = fs::remove_file(&dst);
                if fs::copy(&src, &dst).is_ok() {
                    rep.files_synced += 1;
                }
            }
        }
    }

    // Sync Linux / Steam Deck native FSR 4 bridge directory (bin/fsr4/* -> <root>/fsr4/*)
    let fsr4_src = bin_dir.join("fsr4");
    if fsr4_src.is_dir() {
        let fsr4_dst = root.join("fsr4");
        let _ = fs::create_dir_all(&fsr4_dst);
        for extra in [
            "libffx_vk_linux.so",
            "amd_fidelityfx_upscaler_vk.so",
            "amd_fidelityfx_loader_vk.dll",
            "amd_fidelityfx_upscaler_vk.dll",
            "LICENSE-AMD-FSR-SDK.md",
        ] {
            let src = fsr4_src.join(extra);
            let dst = fsr4_dst.join(extra);
            if src.is_file() {
                let need_copy = match (fs::metadata(&src), fs::metadata(&dst)) {
                    (Ok(sm), Ok(dm)) => sm.len() != dm.len(),
                    (Ok(_), Err(_)) => true,
                    _ => false,
                };
                if need_copy {
                    let _ = fs::remove_file(&dst);
                    if fs::copy(&src, &dst).is_ok() {
                        rep.files_synced += 1;
                    }
                }
            }
        }
    }

    Ok(rep)
}

fn inspect_totkrfs2_nup_path(index_path: &Path) -> Option<PathBuf> {
    let bytes = fs::read(index_path).ok()?;
    if bytes.len() < 72 || &bytes[0..8] != b"TOTKRFS2" {
        return None;
    }
    let strings_offset = u64::from_le_bytes(bytes[16..24].try_into().ok()?) as usize;
    let nup_path_len = u32::from_le_bytes(bytes[64..68].try_into().ok()?) as usize;
    if nup_path_len <= 1 || strings_offset.checked_add(nup_path_len)? > bytes.len() {
        return None;
    }
    let s = std::str::from_utf8(&bytes[strings_offset..strings_offset + nup_path_len - 1]).ok()?;
    if s.is_empty() {
        None
    } else {
        Some(PathBuf::from(s))
    }
}

fn inspect_totkrfs3_dir_path(index_path: &Path) -> Option<PathBuf> {
    let bytes = fs::read(index_path).ok()?;
    if bytes.len() < 48 || &bytes[0..8] != b"TOTKRFS3" {
        return None;
    }
    let strings_offset = u64::from_le_bytes(bytes[16..24].try_into().ok()?) as usize;
    let root_path_len = u32::from_le_bytes(bytes[32..36].try_into().ok()?) as usize;
    if root_path_len <= 1 || strings_offset.checked_add(root_path_len)? > bytes.len() {
        return None;
    }
    let s = std::str::from_utf8(&bytes[strings_offset..strings_offset + root_path_len - 1]).ok()?;
    if s.is_empty() {
        None
    } else {
        Some(PathBuf::from(s))
    }
}

pub fn inspect_install_status(
    manifest: &TitleManifest,
    root: &Path,
    bundle_dir: &Path,
) -> InstallStatus {
    let exe_name = manifest.platform_exe_name();
    let game_exe_path = root.join(&exe_name);
    let game_built = game_exe_path.is_file();

    let exefs_dir = root.join("exefs");
    let exefs_ready = exefs_dir.join("main").is_file()
        && manifest
            .modules
            .iter()
            .all(|m| exefs_dir.join(m).is_file());

    let romfs_packed = root.join("romfs_packed");
    let index_path = root.join("romfs-index.bin");
    let direct_nup_ready = inspect_totkrfs2_nup_path(&index_path).is_some_and(|p| p.is_file());
    let direct_loose_ready = inspect_totkrfs3_dir_path(&index_path).is_some_and(|p| p.is_dir());
    let romfs_ready = (romfs_packed.join("romfs.bin").is_file()
        && romfs_packed.join("index.json").is_file())
        || (root.join("romfs").join("romfs.bin").is_file() && index_path.is_file())
        || direct_nup_ready
        || direct_loose_ready
        || root.join("romfs").is_dir();

    let expected_stamp = compute_expected_build_stamp(manifest, bundle_dir);
    let cur_stamp = fs::read_to_string(root.join(".st-build-stamp"))
        .unwrap_or_default()
        .trim()
        .to_owned();
    let game_needs_relink = game_built && exefs_ready && romfs_ready && cur_stamp != expected_stamp;

    let shader_cache_dir = root.join("shader-cache");
    let has_shader_cache_files = shader_cache_dir
        .read_dir()
        .ok()
        .map(|mut d| d.next().is_some())
        .unwrap_or(false);
    let shaders_ready = root.join("pipeline-cache.bin").is_file()
        || root.join("shader-answers.bin").is_file()
        || has_shader_cache_files;

    let ini_exists = root.join(&manifest.ini_name).is_file();
    let st_recomp_path = find_st_recomp(root, bundle_dir);
    let expected_json_path = find_expected_json(manifest, root, bundle_dir);
    let xlate_id_short = fs::read_to_string(root.join("ns2_xlate.id"))
        .or_else(|_| fs::read_to_string(bundle_dir.join("bin").join("ns2_xlate.id")))
        .unwrap_or_default()
        .trim()
        .chars()
        .take(16)
        .collect();

    InstallStatus {
        exefs_ready,
        romfs_ready,
        game_built,
        game_needs_relink,
        shaders_ready,
        ini_exists,
        st_recomp_path,
        expected_json_path,
        xlate_id_short,
    }
}

fn kill_process_tree(pid: u32) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let _ = Command::new("taskkill")
            .args(["/F", "/T", "/PID", &pid.to_string()])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(CREATE_NO_WINDOW)
            .status();
    }
    #[cfg(unix)]
    {
        let _ = Command::new("kill")
            .args(["-KILL", &format!("-{pid}")])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        let _ = Command::new("kill")
            .args(["-KILL", &pid.to_string()])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
}

fn maybe_update_build_progress(prog: &SharedProgress, line: &str) {
    // Parse live Ninja progress lines: `[42/268] CC ...` -> smoothly advance Step 5 bar (0.78..0.98)
    let trimmed = line.trim_start();
    if let Some(rest) = trimmed.strip_prefix('[')
        && let Some(end) = rest.find(']')
        && let Some((a, b)) = rest[..end].split_once('/')
        && let (Ok(done), Ok(total)) = (a.trim().parse::<u32>(), b.trim().parse::<u32>())
        && total > 0
        && done <= total
        && let Ok(mut p) = prog.lock()
        && p.progress >= 0.75
        && p.progress < 0.99
    {
        let frac = (done as f32) / (total as f32);
        let next = 0.78 + frac * 0.20;
        if next > p.progress {
            p.progress = next.min(0.98);
        }
    }
}

fn run_streaming_command(
    cmd_path: &Path,
    args: &[String],
    cwd: &Path,
    env_extra: &[(&str, String)],
    prog: &SharedProgress,
) -> Result<()> {
    run_streaming_command_watched(cmd_path, args, cwd, env_extra, prog, 300)
}

fn run_streaming_command_watched(
    cmd_path: &Path,
    args: &[String],
    cwd: &Path,
    env_extra: &[(&str, String)],
    prog: &SharedProgress,
    idle_watchdog_secs: u64,
) -> Result<()> {
    push_log(
        prog,
        format!("$ {} {}", cmd_path.display(), args.join(" ")),
    );
    let mut cmd = Command::new(cmd_path);
    cmd.args(args)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (k, v) in env_extra {
        cmd.env(k, v);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let mut child = cmd
        .spawn()
        .with_context(|| format!("failed to launch {}", cmd_path.display()))?;
    let pid = child.id();

    let start = Instant::now();
    let last_activity_ms = Arc::new(AtomicU64::new(0));

    let stdout = child.stdout.take();
    let stderr = child.stderr.take();

    let p_out = Arc::clone(prog);
    let act_out = Arc::clone(&last_activity_ms);
    let t_out = thread::spawn(move || {
        if let Some(s) = stdout {
            for line in BufReader::new(s).lines().map_while(Result::ok) {
                act_out.store(start.elapsed().as_millis() as u64, Ordering::Relaxed);
                maybe_update_build_progress(&p_out, &line);
                push_log(&p_out, line);
            }
        }
    });

    let p_err = Arc::clone(prog);
    let act_err = Arc::clone(&last_activity_ms);
    let t_err = thread::spawn(move || {
        if let Some(s) = stderr {
            for line in BufReader::new(s).lines().map_while(Result::ok) {
                act_err.store(start.elapsed().as_millis() as u64, Ordering::Relaxed);
                maybe_update_build_progress(&p_err, &line);
                push_log(&p_err, line);
            }
        }
    });

    let idle_ms = idle_watchdog_secs.saturating_mul(1000);
    let status = loop {
        if let Some(st) = child.try_wait().context("failed polling subprocess")? {
            break st;
        }
        if idle_ms > 0 {
            let elapsed = start.elapsed().as_millis() as u64;
            let last = last_activity_ms.load(Ordering::Relaxed);
            if elapsed.saturating_sub(last) > idle_ms {
                push_log(
                    prog,
                    format!(
                        "WATCHDOG: {} (pid {pid}) stalled with no output for > {idle_watchdog_secs}s — terminating process tree",
                        cmd_path.display()
                    ),
                );
                kill_process_tree(pid);
                let _ = child.kill();
                let _ = child.wait();
                let _ = t_out.join();
                let _ = t_err.join();
                bail!(
                    "{} stalled with no output for > {idle_watchdog_secs}s and was terminated by watchdog",
                    cmd_path.display()
                );
            }
        }
        thread::sleep(Duration::from_millis(100));
    };
    let _ = t_out.join();
    let _ = t_err.join();

    if !status.success() {
        bail!(
            "{} exited with code {:?}",
            cmd_path.display(),
            status.code()
        );
    }
    Ok(())
}

pub fn spawn_setup_pipeline(
    manifest: TitleManifest,
    root: PathBuf,
    bundle_dir: PathBuf,
    dump_source: PathBuf,
    prog: SharedProgress,
) {
    if let Ok(mut p) = prog.lock() {
        if p.running {
            return;
        }
        p.running = true;
        p.progress = 0.02;
        p.last_error = None;
        p.stage = "Starting setup pipeline...".to_owned();
        p.logs.clear();
    }

    thread::spawn(move || {
        let res = run_setup_pipeline_inner(&manifest, &root, &bundle_dir, &dump_source, &prog);
        if let Ok(mut p) = prog.lock() {
            p.running = false;
            match res {
                Ok(()) => {
                    p.progress = 1.0;
                    p.stage = format!("Ready! {} built cleanly.", manifest.platform_exe_name());
                }
                Err(err) => {
                    let msg = format!("{err:#}");
                    p.last_error = Some(msg.clone());
                    p.stage = format!("Failed: {msg}");
                    p.logs.push(format!("ERROR: {msg}"));
                }
            }
        }
    });
}

fn run_setup_pipeline_inner(
    manifest: &TitleManifest,
    root: &Path,
    bundle_dir: &Path,
    dump_source: &Path,
    prog: &SharedProgress,
) -> Result<()> {
    let st_recomp = find_st_recomp(root, bundle_dir)
        .context("st-recomp executable not found beside launcher or in bin/")?;
    let expected_cands = find_all_expected_jsons(manifest, root, bundle_dir);
    if expected_cands.is_empty() {
        bail!("missing expected manifest {}", manifest.expected_json);
    }
    for cand in &expected_cands {
        manifest.verify_expected_parity(cand)?;
    }

    let exefs_dir = root.join("exefs");
    let romfs_raw = root.join("romfs");
    let romfs_packed = root.join("romfs_packed");

    // Step 1: Extract .nup (ExeFS + AOC first; RomFS indexed directly in-place with zero duplication!) or locate dump
    let dump_is_nup = dump_source
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("nup"))
        .unwrap_or(false);
    let (src_exefs, src_romfs) = if dump_is_nup {
        set_stage(
            prog,
            "1/5 Extracting ExeFS & DLC/Upgrade Packs from .nup (direct in-place RomFS)...",
            0.12,
        );
        let extract_out = root.join("work").join("nup-extracted");
        fs::create_dir_all(&extract_out)?;
        let mut nup_args = vec![
            "extract-nup".to_owned(),
            dump_source.display().to_string(),
            "--out".to_owned(),
            extract_out.display().to_string(),
            "--only".to_owned(),
            "exefs".to_owned(),
            "--overlay-update".to_owned(),
            "--extract-aoc-to".to_owned(),
            root.display().to_string(),
        ];
        if !manifest.title_id.trim().is_empty() {
            nup_args.push("--title-id".to_owned());
            nup_args.push(manifest.title_id.trim().to_owned());
        }
        if !manifest.nro_prefix.trim().is_empty() {
            let nro_out = root.join("work").join("nro");
            fs::create_dir_all(&nro_out)?;
            nup_args.push("--extract-nros-to".to_owned());
            nup_args.push(nro_out.display().to_string());
            nup_args.push("--extract-nros-prefix".to_owned());
            nup_args.push(manifest.nro_prefix.trim().to_owned());
        }
        run_streaming_command(&st_recomp, &nup_args, root, &[], prog)?;
        (extract_out.join("exefs"), dump_source.to_path_buf())
    } else if dump_source.join("exefs").is_dir() && dump_source.join("romfs_packed").is_dir() {
        (dump_source.join("exefs"), dump_source.join("romfs_packed"))
    } else if dump_source.join("exefs").is_dir() && dump_source.join("romfs").is_dir() {
        (dump_source.join("exefs"), dump_source.join("romfs"))
    } else if dump_source.join("exefs").is_dir()
        && let Some(nup_p) = inspect_totkrfs2_nup_path(&dump_source.join("romfs-index.bin"))
        && nup_p.is_file()
    {
        (dump_source.join("exefs"), nup_p)
    } else if dump_source.join("exefs").is_dir()
        && let Some(loose_p) = inspect_totkrfs3_dir_path(&dump_source.join("romfs-index.bin"))
        && loose_p.is_dir()
    {
        (dump_source.join("exefs"), loose_p)
    } else if dump_source.join("main").is_file() {
        let sibling_romfs = dump_source
            .parent()
            .map(|p| p.join("romfs"))
            .unwrap_or_else(|| romfs_raw.clone());
        (dump_source.to_path_buf(), sibling_romfs)
    } else {
        bail!(
            "Could not find ExeFS/RomFS in {}. Select a .nup file or a dump folder containing exefs/ and romfs/.",
            dump_source.display()
        );
    };

    // Step 2: Verify ExeFS hashes (auto-detects supported game versions via alt_expected_jsons).
    // For titles whose `subsdk0` is a runtime-loaded RomFS NRO0 (e.g., Camelot's `basic.nrs` in Mario Tennis Fever),
    // a real dump's ExeFS only contains `main`, `main.npdm`, `rtld`, `sdk` until we run the headless capture pass.
    set_stage(prog, "2/5 Verifying ExeFS SHA-256 hashes...", 0.25);
    let mut matched_expected: Option<PathBuf> = None;
    let mut prenro_expected: Option<(PathBuf, PathBuf, Option<String>)> = None;
    let mut last_verify_err = None;
    for cand in &expected_cands {
        match run_streaming_command(
            &st_recomp,
            &[
                "verify-exefs".to_owned(),
                "--exefs".to_owned(),
                src_exefs.display().to_string(),
                "--expected".to_owned(),
                cand.display().to_string(),
            ],
            root,
            &[],
            prog,
        ) {
            Ok(()) => {
                push_log(
                    prog,
                    format!(
                        "Matched game manifest: {}",
                        cand.file_name().unwrap_or_default().to_string_lossy()
                    ),
                );
                matched_expected = Some(cand.clone());
                break;
            }
            Err(e) => {
                last_verify_err = Some(e);
            }
        }
    }
    if matched_expected.is_none()
        && !src_exefs.join("subsdk0").is_file()
        && src_exefs.join("main").is_file()
        && src_exefs.join("sdk").is_file()
        && manifest.modules.iter().any(|m| m == "subsdk0")
    {
        for cand in &expected_cands {
            let Ok(raw_json) = fs::read_to_string(cand) else {
                continue;
            };
            let Ok(mut val) = serde_json::from_str::<serde_json::Value>(&raw_json) else {
                continue;
            };
            let want_sub_sha = val
                .get_mut("exefs_sha256")
                .and_then(|m| m.as_object_mut())
                .and_then(|obj| obj.remove("subsdk0"))
                .and_then(|v| v.as_str().map(str::to_owned));
            let Some(want_sha) = want_sub_sha else {
                continue;
            };
            if let Some(obj) = val.as_object_mut() {
                obj.remove("wraps");
            }
            let tmp_exp = root.join("work").join("expected-prenro.json");
            let _ = fs::create_dir_all(root.join("work"));
            if fs::write(&tmp_exp, serde_json::to_string_pretty(&val)?).is_err() {
                continue;
            }
            if run_streaming_command(
                &st_recomp,
                &[
                    "verify-exefs".to_owned(),
                    "--exefs".to_owned(),
                    src_exefs.display().to_string(),
                    "--expected".to_owned(),
                    tmp_exp.display().to_string(),
                ],
                root,
                &[],
                prog,
            )
            .is_ok()
            {
                push_log(
                    prog,
                    format!(
                        "Base ExeFS verified against {} (subsdk0 will be synthesized automatically from RomFS runtime NRO).",
                        cand.file_name().unwrap_or_default().to_string_lossy()
                    ),
                );
                matched_expected = Some(cand.clone());
                prenro_expected = Some((cand.clone(), tmp_exp, Some(want_sha)));
                break;
            }
            let _ = fs::remove_file(&tmp_exp);
        }
    }
    let expected = match matched_expected {
        Some(p) => p,
        None => {
            return Err(last_verify_err.unwrap_or_else(|| {
                anyhow::anyhow!("ExeFS verification failed against all supported game manifests")
            }));
        }
    };

    // Copy verified ExeFS into install root/exefs if distinct
    if src_exefs != exefs_dir {
        fs::create_dir_all(&exefs_dir)?;
        for entry in fs::read_dir(&src_exefs)? {
            let entry = entry?;
            if entry.file_type()?.is_file() {
                fs::copy(entry.path(), exefs_dir.join(entry.file_name()))?;
            }
        }
    }

    // If setting up from an extracted folder dump, also copy any pre-packed aoc-* packs (e.g. BotW Upgrade Pack aoc-3)
    for cand_root in [
        dump_source.to_path_buf(),
        dump_source.join("playtest"),
        src_exefs
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| dump_source.to_path_buf()),
    ] {
        if cand_root == root || !cand_root.is_dir() {
            continue;
        }
        if let Ok(entries) = fs::read_dir(&cand_root) {
            for entry in entries.flatten() {
                let name = entry.file_name();
                let name_str = name.to_string_lossy();
                if !name_str.starts_with("aoc-") || !entry.path().is_dir() {
                    continue;
                }
                let src_dir = entry.path();
                let src_img = src_dir.join("romfs.bin");
                let src_idx = src_dir.join("aoc-index.bin");
                if !src_img.is_file() || !src_idx.is_file() {
                    continue;
                }
                let dst_dir = root.join(&name);
                let dst_img = dst_dir.join("romfs.bin");
                let dst_idx = dst_dir.join("aoc-index.bin");
                let already_ok = fs::metadata(&dst_img).ok().map(|m| m.len())
                    == fs::metadata(&src_img).ok().map(|m| m.len())
                    && dst_idx.is_file();
                if !already_ok {
                    push_log(prog, format!("Copying add-on pack {name_str}..."));
                    fs::create_dir_all(&dst_dir)?;
                    fs::copy(&src_idx, &dst_idx)?;
                    fs::copy(&src_img, &dst_img)?;
                }
            }
        }
    }

    // Step 3: Resolve or pack RomFS (supports direct in-place .nup TOTKRFS2, romfs_packed/, Alpha-1g romfs/romfs.bin, or loose romfs/)
    let src_is_nup = src_romfs.is_file()
        && src_romfs
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("nup"));
    let effective_romfs = if src_is_nup {
        set_stage(
            prog,
            "3/5 Indexing .nup RomFS directly in-place (zero disk duplication)...",
            0.42,
        );
        let probe_out = root.join("work").join("direct-nup-probe");
        let _ = fs::create_dir_all(&probe_out);
        let mut idx_args = vec![
            "romfs-index".to_owned(),
            "--romfs".to_owned(),
            src_romfs.display().to_string(),
            "--out".to_owned(),
            probe_out.display().to_string(),
        ];
        if !manifest.title_id.trim().is_empty() {
            idx_args.push("--title-id".to_owned());
            idx_args.push(manifest.title_id.trim().to_owned());
        }
        match run_streaming_command(&st_recomp, &idx_args, root, &[], prog) {
            Ok(()) => {
                push_log(
                    prog,
                    format!(
                        "Direct in-place .nup RomFS ready (saving full RomFS disk space): {}",
                        src_romfs.display()
                    ),
                );
                src_romfs.clone()
            }
            Err(err) => {
                push_log(
                    prog,
                    format!(
                        "Direct .nup indexing skipped ({err:#}); falling back to extracting & packing RomFS..."
                    ),
                );
                let extract_out = root.join("work").join("nup-extracted");
                fs::create_dir_all(&extract_out)?;
                let mut nup_args = vec![
                    "extract-nup".to_owned(),
                    src_romfs.display().to_string(),
                    "--out".to_owned(),
                    extract_out.display().to_string(),
                    "--only".to_owned(),
                    "romfs".to_owned(),
                    "--overlay-update".to_owned(),
                ];
                if !manifest.title_id.trim().is_empty() {
                    nup_args.push("--title-id".to_owned());
                    nup_args.push(manifest.title_id.trim().to_owned());
                }
                run_streaming_command(&st_recomp, &nup_args, root, &[], prog)?;
                run_streaming_command(
                    &st_recomp,
                    &[
                        "pack-romfs".to_owned(),
                        "--dir".to_owned(),
                        extract_out.join("romfs").display().to_string(),
                        "--out".to_owned(),
                        romfs_packed.display().to_string(),
                    ],
                    root,
                    &[],
                    prog,
                )?;
                romfs_packed.clone()
            }
        }
    } else if romfs_packed.join("romfs.bin").is_file()
        && romfs_packed.join("index.json").is_file()
    {
        push_log(
            prog,
            format!("Reusing packed RomFS at {}", romfs_packed.display()),
        );
        romfs_packed.clone()
    } else if src_romfs.join("romfs.bin").is_file() && src_romfs.join("index.json").is_file() {
        push_log(
            prog,
            format!("Using pre-packed RomFS at {}", src_romfs.display()),
        );
        src_romfs.clone()
    } else if src_romfs.join("romfs.bin").is_file()
        && (root.join("romfs-index.bin").is_file() || src_romfs.join("romfs-index.bin").is_file())
    {
        push_log(
            prog,
            format!(
                "Reusing existing packed RomFS + romfs-index.bin at {}",
                src_romfs.display()
            ),
        );
        src_romfs.clone()
    } else {
        set_stage(
            prog,
            "3/5 Indexing loose RomFS folder directly in-place (zero disk duplication)...",
            0.42,
        );
        push_log(
            prog,
            format!(
                "Direct in-place loose RomFS ready (TOTKRFS3, zero copy): {}",
                src_romfs.display()
            ),
        );
        src_romfs.clone()
    };
    let _ = fs::create_dir_all(root.join("work"));
    let _ = fs::write(
        root.join("work").join(".st-romfs-path"),
        effective_romfs.display().to_string(),
    );

    // Automatic Pure-Rust runtime NRO0 -> subsdk0 capture pass when the dump's ExeFS omits subsdk0
    // (e.g., Camelot titles like Mario Tennis Fever whose `basic.nrs` NRO0 lives inside RomFS archive `42`).
    if let Some((full_expected, tmp_prenro_exp, want_sub_sha)) = prenro_expected {
        set_stage(
            prog,
            "3.5/5 Capturing runtime NRO0 from RomFS to synthesize subsdk0...",
            0.50,
        );
        let pre_mods: Vec<String> = manifest
            .modules
            .iter()
            .filter(|m| m.as_str() != "subsdk0")
            .cloned()
            .collect();
        let pre_gen = root
            .join("work")
            .join("generated")
            .join(format!("{}-prenro", manifest.id));
        let pre_build = root
            .join("work")
            .join("build")
            .join(format!("{}-prenro", manifest.id));
        let _ = fs::remove_dir_all(&pre_gen);
        let _ = fs::remove_dir_all(&pre_build);
        fs::create_dir_all(&pre_gen)?;
        fs::create_dir_all(&pre_build)?;

        let mut pre_lift = vec![
            "lift".to_owned(),
            "--exefs".to_owned(),
            exefs_dir.display().to_string(),
            "--out".to_owned(),
            pre_gen.display().to_string(),
            "--modules".to_owned(),
            pre_mods.join(","),
        ];
        if !manifest.patches_file.trim().is_empty() {
            let patches = bundle_dir.join(&manifest.patches_file);
            if patches.is_file() {
                pre_lift.push("--patches".to_owned());
                pre_lift.push(patches.display().to_string());
            }
        }
        run_streaming_command(&st_recomp, &pre_lift, root, &[], prog)?;

        let ninja_pre = if cfg!(windows) {
            bundle_dir.join("bin").join("ninja.exe")
        } else {
            bundle_dir.join("bin").join("ninja")
        };
        let pre_build_args = vec![
            "build".to_owned(),
            "--gen-dir".to_owned(),
            pre_gen.display().to_string(),
            "--out".to_owned(),
            pre_build.display().to_string(),
            "--exefs".to_owned(),
            exefs_dir.display().to_string(),
            "--romfs".to_owned(),
            effective_romfs.display().to_string(),
            "--profile".to_owned(),
            root.join("profile").display().to_string(),
            "--expected".to_owned(),
            tmp_prenro_exp.display().to_string(),
            "--runtime".to_owned(),
            bundle_dir.join("runtime").display().to_string(),
            "--runtime-lib".to_owned(),
            bundle_dir.join(&manifest.runtime_lib).display().to_string(),
            "--toolchain".to_owned(),
            bundle_dir.join("llvm").display().to_string(),
            "--deps".to_owned(),
            bundle_dir.join("runtime").join("deps").display().to_string(),
            "--bin".to_owned(),
            bundle_dir.join("bin").display().to_string(),
            "--ninja".to_owned(),
            ninja_pre.display().to_string(),
            "--modules".to_owned(),
            pre_mods.join(","),
            "--port-version".to_owned(),
            manifest.port_version.clone(),
        ];
        run_streaming_command(&st_recomp, &pre_build_args, root, &[], prog)?;

        let pre_exe = pre_build.join(manifest.platform_exe_name());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&pre_exe, fs::Permissions::from_mode(0o755));
        }
        let tmp_nro = pre_build.join("captured_runtime.nro");
        let _ = fs::remove_file(&tmp_nro);
        let capture_env = [
            ("TOTK_GPU", "null".to_owned()),
            ("NS2_DUMP_NRO", tmp_nro.display().to_string()),
            ("SDL_VIDEODRIVER", "dummy".to_owned()),
            ("SDL_AUDIODRIVER", "dummy".to_owned()),
        ];
        let _ = run_streaming_command_watched(
            &pre_exe,
            &["--seconds".to_owned(), "15".to_owned()],
            &pre_build,
            &capture_env,
            prog,
            30,
        );
        if !tmp_nro.is_file() {
            let _ = fs::remove_dir_all(&pre_gen);
            let _ = fs::remove_dir_all(&pre_build);
            let _ = fs::remove_file(&tmp_prenro_exp);
            bail!(
                "Headless NRO capture pass did not produce {}. Ensure RomFS is intact and matches {}.",
                tmp_nro.display(),
                manifest.display_name
            );
        }

        let dst_subsdk0 = exefs_dir.join("subsdk0");
        let mut nro_conv_args = vec![
            "nro-to-nso".to_owned(),
            "--input".to_owned(),
            tmp_nro.display().to_string(),
            "--output".to_owned(),
            dst_subsdk0.display().to_string(),
        ];
        if let Some(ref want) = want_sub_sha {
            nro_conv_args.push("--want-sha256".to_owned());
            nro_conv_args.push(want.clone());
        }
        run_streaming_command(&st_recomp, &nro_conv_args, root, &[], prog)?;

        // Verify full ExeFS (including synthesized subsdk0) against the authoritative manifest
        run_streaming_command(
            &st_recomp,
            &[
                "verify-exefs".to_owned(),
                "--exefs".to_owned(),
                exefs_dir.display().to_string(),
                "--expected".to_owned(),
                full_expected.display().to_string(),
            ],
            root,
            &[],
            prog,
        )?;

        let _ = fs::remove_dir_all(&pre_gen);
        let _ = fs::remove_dir_all(&pre_build);
        let _ = fs::remove_file(&tmp_prenro_exp);
    }

    // Prepare dynamic .nro modules if the title manifest specifies `nro_prefix`
    let nro_dir = root.join("work").join("nro");
    let has_nro_prefix = !manifest.nro_prefix.trim().is_empty();
    let use_nro_dir = if has_nro_prefix {
        fs::create_dir_all(&nro_dir)?;
        let count_nros = |dir: &Path| -> usize {
            fs::read_dir(dir)
                .ok()
                .into_iter()
                .flatten()
                .flatten()
                .filter(|e| {
                    e.path()
                        .extension()
                        .and_then(|x| x.to_str())
                        .is_some_and(|x| x.eq_ignore_ascii_case("nro"))
                })
                .count()
        };
        if count_nros(&nro_dir) == 0 {
            // Try loose RomFS/<nro_prefix>, dump_source/nro, or re-extracting from direct .nup (e.g. relink)
            let mut copied = 0usize;
            for cand in [
                src_romfs.join(manifest.nro_prefix.trim()),
                dump_source.join("romfs").join(manifest.nro_prefix.trim()),
                dump_source.join("nro"),
            ] {
                if cand.is_dir() {
                    if let Ok(entries) = fs::read_dir(&cand) {
                        for entry in entries.flatten() {
                            let p = entry.path();
                            if p.is_file()
                                && p.extension()
                                    .and_then(|x| x.to_str())
                                    .is_some_and(|x| x.eq_ignore_ascii_case("nro"))
                            {
                                let dst = nro_dir.join(entry.file_name());
                                fs::copy(&p, &dst)?;
                                copied += 1;
                            }
                        }
                    }
                    if copied > 0 {
                        push_log(prog, format!("Staged {copied} dynamic .nro modules from {}", cand.display()));
                        break;
                    }
                }
            }
            if copied == 0 && src_is_nup {
                let tmp_out = root.join("work").join("nup-extracted");
                fs::create_dir_all(&tmp_out)?;
                let mut nro_args = vec![
                    "extract-nup".to_owned(),
                    src_romfs.display().to_string(),
                    "--out".to_owned(),
                    tmp_out.display().to_string(),
                    "--only".to_owned(),
                    "exefs".to_owned(),
                    "--overlay-update".to_owned(),
                    "--extract-nros-to".to_owned(),
                    nro_dir.display().to_string(),
                    "--extract-nros-prefix".to_owned(),
                    manifest.nro_prefix.trim().to_owned(),
                ];
                if !manifest.title_id.trim().is_empty() {
                    nro_args.push("--title-id".to_owned());
                    nro_args.push(manifest.title_id.trim().to_owned());
                }
                run_streaming_command(&st_recomp, &nro_args, root, &[], prog)?;
            }
        }
        let n = count_nros(&nro_dir);
        if n == 0 {
            bail!(
                "No dynamic .nro modules found for prefix `{}` (checked {} and {})",
                manifest.nro_prefix,
                nro_dir.display(),
                src_romfs.display()
            );
        }
        push_log(prog, format!("Using {n} dynamic .nro modules from {}", nro_dir.display()));
        true
    } else {
        false
    };

    // Step 4: Lift ARM64 -> C (skip cleanly if existing lifted C already matches ExeFS + patches + NROs)
    let gen_dir = root.join("work").join("generated").join(&manifest.id);
    let build_out = root.join("work").join("build").join(&manifest.id);
    fs::create_dir_all(&gen_dir)?;
    fs::create_dir_all(&build_out)?;

    let patches_opt = if !manifest.patches_file.trim().is_empty() {
        let p = bundle_dir.join(&manifest.patches_file);
        p.is_file().then_some(p)
    } else {
        None
    };
    let lift_stamp_path = gen_dir.join(".st-lift-stamp");
    let expected_lift_stamp = compute_lift_stamp(
        &manifest.modules,
        &expected,
        patches_opt.as_deref(),
        use_nro_dir.then_some(nro_dir.as_path()),
        &st_recomp,
    );
    let lift_ready = lift_stamp_path.is_file()
        && gen_dir.join("layout.json").is_file()
        && manifest
            .modules
            .iter()
            .all(|m| gen_dir.join(m).join("manifest.json").is_file())
        && fs::read_to_string(&lift_stamp_path)
            .ok()
            .is_some_and(|s| s.trim() == expected_lift_stamp);

    if lift_ready {
        set_stage(
            prog,
            "4/5 Lifted C modules already up to date (fast relink)...",
            0.70,
        );
        push_log(
            prog,
            "Skipping ARM64 re-lift: existing generated C matches ExeFS, patches, and toolchain.",
        );
    } else {
        set_stage(prog, "4/5 Lifting ARM64 modules to native C...", 0.60);
        let mut lift_args = vec![
            "lift".to_owned(),
            "--exefs".to_owned(),
            exefs_dir.display().to_string(),
            "--out".to_owned(),
            gen_dir.display().to_string(),
            "--modules".to_owned(),
            manifest.modules.join(","),
        ];
        if use_nro_dir {
            lift_args.push("--nro-dir".to_owned());
            lift_args.push(nro_dir.display().to_string());
        }
        if let Some(ref patches) = patches_opt {
            lift_args.push("--patches".to_owned());
            lift_args.push(patches.display().to_string());
        }
        run_streaming_command(&st_recomp, &lift_args, root, &[], prog)?;
        let _ = fs::write(&lift_stamp_path, format!("{expected_lift_stamp}\n"));
    }

    // Step 5: Compile & link via st-recomp build
    set_stage(
        prog,
        format!("5/5 Compiling & linking {}...", manifest.platform_exe_name()),
        0.78,
    );
    let ninja = if cfg!(windows) {
        bundle_dir.join("bin").join("ninja.exe")
    } else {
        bundle_dir.join("bin").join("ninja")
    };
    let build_args = vec![
        "build".to_owned(),
        "--gen-dir".to_owned(),
        gen_dir.display().to_string(),
        "--out".to_owned(),
        build_out.display().to_string(),
        "--exefs".to_owned(),
        exefs_dir.display().to_string(),
        "--romfs".to_owned(),
        effective_romfs.display().to_string(),
        "--profile".to_owned(),
        root.join("profile").display().to_string(),
        "--expected".to_owned(),
        expected.display().to_string(),
        "--runtime".to_owned(),
        bundle_dir.join("runtime").display().to_string(),
        "--runtime-lib".to_owned(),
        bundle_dir.join(&manifest.runtime_lib).display().to_string(),
        "--toolchain".to_owned(),
        bundle_dir.join("llvm").display().to_string(),
        "--deps".to_owned(),
        bundle_dir.join("runtime").join("deps").display().to_string(),
        "--bin".to_owned(),
        bundle_dir.join("bin").display().to_string(),
        "--ninja".to_owned(),
        ninja.display().to_string(),
        "--modules".to_owned(),
        manifest.modules.join(","),
        "--port-version".to_owned(),
        manifest.port_version.clone(),
    ];
    // Drop the previous build so Ninja always relinks, even when an update unpacked with old
    // timestamps leaves the new runtime archive looking older than the executable.
    let exe_name = manifest.platform_exe_name();
    let built_exe = build_out.join(&exe_name);
    match fs::remove_file(&built_exe) {
        Ok(()) => push_log(
            prog,
            format!("Removed the previous build of {exe_name} so it is relinked"),
        ),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => {
            return Err(e)
                .with_context(|| format!("remove {} before relinking", built_exe.display()));
        }
    }
    run_streaming_command(&st_recomp, &build_args, root, &[], prog)?;

    // Stage built executable & runtime support files into root
    if built_exe.is_file() {
        let dst_exe = root.join(&exe_name);
        let _ = fs::remove_file(&dst_exe);
        fs::copy(&built_exe, &dst_exe)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&dst_exe, fs::Permissions::from_mode(0o755));
        }
    }
    for extra in [
        "romfs-index.bin",
        if cfg!(windows) { "ns2_xlate.exe" } else { "ns2_xlate" },
        "ns2_xlate.id",
        "Roboto-Medium.ttf",
        "LICENSE-Roboto.txt",
        "SDL3.dll",
        "libopus-0.dll",
        "libiconv-2.dll",
        "sl.interposer.dll",
        "sl.common.dll",
        "sl.dlss.dll",
        "nvngx_dlss.dll",
        "sl.dlss_g.dll",
        "nvngx_dlssg.dll",
        "sl.reflex.dll",
        "sl.pcl.dll",
        "amd_fidelityfx_loader_vk.dll",
        "amd_fidelityfx_upscaler_vk.dll",
        "amd_fidelityfx_framegeneration_vk.dll",
        "LICENSE-AMD-FSR-SDK.md",
        "libxess.dll",
        "libxess_fg.dll",
        "libxell.dll",
        "LICENSE-INTEL-XESS-SDK.txt",
        "THIRD-PARTY-INTEL-XESS-SDK.txt",
        "libSDL3.so.0",
        "libavcodec.so.61",
        "libavutil.so.59",
    ] {
        let src = build_out.join(extra);
        if src.is_file() {
            let dst = root.join(extra);
            let _ = fs::remove_file(&dst);
            if fs::copy(&src, &dst).is_ok() {
                #[cfg(unix)]
                if extra == "ns2_xlate" {
                    use std::os::unix::fs::PermissionsExt;
                    let _ = fs::set_permissions(&dst, fs::Permissions::from_mode(0o755));
                }
            }
        }
    }
    // Stage any direct-NUP TOTKRFS2 AOC indexes (e.g. Switch 2 Upgrade Pack aoc-1/aoc-index.bin) into root
    if let Ok(entries) = fs::read_dir(&build_out) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let name_str = name.to_string_lossy();
            if !name_str.starts_with("aoc-") || !entry.path().is_dir() {
                continue;
            }
            let src_idx = entry.path().join("aoc-index.bin");
            if !src_idx.is_file() {
                continue;
            }
            let dst_dir = root.join(&name);
            let _ = fs::create_dir_all(&dst_dir);
            let _ = fs::copy(&src_idx, dst_dir.join("aoc-index.bin"));
            let src_img = entry.path().join("romfs.bin");
            if src_img.is_file() {
                let _ = fs::copy(&src_img, dst_dir.join("romfs.bin"));
            }
        }
    }
    let _ = sync_runtime_assets(manifest, root, bundle_dir);
    let stamp = compute_expected_build_stamp(manifest, bundle_dir);
    let _ = fs::write(root.join(".st-build-stamp"), format!("{stamp}\n"));

    Ok(())
}

/// println! for the prepare step's output, minus its panic: RecompLauncher may close the pipe it reads (or a shell may
/// not attach one), and losing a progress line must not stop the build.
macro_rules! emit {
    ($($arg:tt)*) => {{
        use std::io::Write as _;
        let _ = writeln!(std::io::stdout().lock(), $($arg)*);
    }};
}

/// Prints a pipeline's progress to stdout the way RecompLauncher's prepare step reads it (recomplauncher.json,
/// "prepare"): `progress <0-1> <text>` whenever the stage or the whole percent changes, and every log line as it is.
/// `base` and `span` place this pipeline's 0..1 inside the whole step's 0..1. Stops when `done` is set, after a last pass.
fn spawn_progress_printer(
    prog: SharedProgress,
    base: f32,
    span: f32,
    done: Arc<std::sync::atomic::AtomicBool>,
) -> thread::JoinHandle<()> {
    thread::spawn(move || {
        let mut last_line = (u32::MAX, String::new());
        loop {
            let finished = done.load(Ordering::Acquire);
            let (logs, stage, progress) = match prog.lock() {
                Ok(mut p) => (std::mem::take(&mut p.logs), p.stage.clone(), p.progress),
                Err(_) => (Vec::new(), String::new(), 0.0),
            };
            let overall = (base + span * progress.clamp(0.0, 1.0)).clamp(0.0, 1.0);
            for line in &logs {
                if let Some(stage_here) = line.strip_prefix("==> ") {
                    let key = ((overall * 100.0) as u32, stage_here.to_owned());
                    if key != last_line {
                        emit!("progress {overall:.2} {}", key.1);
                        last_line = key;
                    }
                } else {
                    emit!("{line}");
                }
            }
            let key = ((overall * 100.0) as u32, stage);
            if key != last_line && !key.1.is_empty() {
                emit!("progress {overall:.2} {}", key.1);
                last_line = key;
            }
            if finished {
                break;
            }
            thread::sleep(Duration::from_millis(250));
        }
    })
}

/// RecompLauncher's prepare step (`st-launcher --prepare --game <copy>`): builds the game with no window by running the
/// same pipeline as SETUP / BUILD GAME, then the shader pre-warm, printing progress for RecompLauncher. With no copy, or
/// one that is gone, it rebuilds from the `exefs/` and RomFS an earlier run staged in `root`, like UPDATE & RELINK.
/// A copy rejected while it is found or verified prints `wrong-input game <reason>`. Returns the process exit code.
pub fn run_prepare_headless(
    manifest: &TitleManifest,
    root: &Path,
    bundle_dir: &Path,
    game: Option<&Path>,
) -> u8 {
    let _ = sync_runtime_assets(manifest, root, bundle_dir);

    let dump_source = match game {
        Some(g) if g.exists() => g.to_path_buf(),
        _ if root.join("exefs").join("main").is_file() => {
            emit!(
                "No copy given or it was moved; rebuilding from the files staged in {}",
                root.display()
            );
            root.to_path_buf()
        }
        _ => {
            let shown = game
                .map(|g| g.display().to_string())
                .unwrap_or_else(|| "(none)".to_owned());
            emit!("wrong-input game The selected copy was not found: {shown}");
            return 1;
        }
    };

    let prog: SharedProgress = Arc::new(Mutex::new(PipelineProgress {
        running: true,
        progress: 0.02,
        stage: "Starting setup".to_owned(),
        ..Default::default()
    }));
    let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let printer = spawn_progress_printer(Arc::clone(&prog), 0.0, 0.9, Arc::clone(&done));
    let res = run_setup_pipeline_inner(manifest, root, bundle_dir, &dump_source, &prog);
    let failed_stage = prog.lock().map(|p| p.stage.clone()).unwrap_or_default();
    done.store(true, Ordering::Release);
    let _ = printer.join();
    if let Err(err) = res {
        let msg = format!("{err:#}").split_whitespace().collect::<Vec<_>>().join(" ");
        if failed_stage.starts_with("1/5")
            || failed_stage.starts_with("2/5")
            || failed_stage.starts_with("Starting")
        {
            emit!("wrong-input game {msg}");
        }
        emit!("Setup failed: {msg}");
        return 1;
    }

    let warm: SharedProgress = Arc::new(Mutex::new(PipelineProgress {
        running: true,
        progress: 0.0,
        stage: "Pre-warming shader cache".to_owned(),
        ..Default::default()
    }));
    let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let printer = spawn_progress_printer(Arc::clone(&warm), 0.9, 0.1, Arc::clone(&done));
    let warm_res = run_prewarm_inner(manifest, root, bundle_dir, &warm);
    done.store(true, Ordering::Release);
    let _ = printer.join();
    if let Err(err) = warm_res {
        emit!(
            "Shader pre-warm did not finish ({err:#}); the game translates the rest while you play."
        );
    }
    emit!("progress 1 {} is ready to play", manifest.platform_exe_name());
    0
}

/// Fast 1-click relink using existing `exefs/` + `romfs_packed/` (or `romfs/romfs.bin`) in `root`.
/// Ideal after upgrading the launcher/runtime to a new version (0.1.x / 0.2.0 / Alpha-1g -> 0.3.0).
pub fn spawn_relink_pipeline(
    manifest: TitleManifest,
    root: PathBuf,
    bundle_dir: PathBuf,
    prog: SharedProgress,
) {
    spawn_setup_pipeline(manifest, root.clone(), bundle_dir, root, prog);
}

fn compute_lift_stamp(
    modules: &[String],
    expected_json: &Path,
    patches: Option<&Path>,
    nro_dir: Option<&Path>,
    st_recomp: &Path,
) -> String {
    let mut h = Sha256::new();
    h.update(b"st-lift-stamp-v1\n");
    h.update(modules.join(",").as_bytes());
    h.update(b"\n");
    if let Ok(bytes) = fs::read(expected_json) {
        h.update(&bytes);
    }
    h.update(b"\n");
    if let Some(p) = patches
        && let Ok(bytes) = fs::read(p)
    {
        h.update(&bytes);
    }
    h.update(b"\n");
    if let Some(dir) = nro_dir
        && let Ok(rd) = fs::read_dir(dir)
    {
        let mut names: Vec<(String, u64)> = rd
            .flatten()
            .filter_map(|e| {
                let p = e.path();
                if p.is_file()
                    && p.extension()
                        .and_then(|x| x.to_str())
                        .is_some_and(|x| x.eq_ignore_ascii_case("nro"))
                {
                    let len = e.metadata().ok().map(|m| m.len()).unwrap_or(0);
                    Some((e.file_name().to_string_lossy().into_owned(), len))
                } else {
                    None
                }
            })
            .collect();
        names.sort();
        for (n, len) in names {
            h.update(n.as_bytes());
            h.update(&len.to_le_bytes());
        }
    }
    // Include st-recomp's reported version string so lifter codegen bumps re-lift cleanly,
    // while runtime-only or launcher-only point updates skip re-lifting.
    let ver = Command::new(st_recomp)
        .arg("--version")
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
        .unwrap_or_default();
    h.update(ver.as_bytes());
    hex::encode(h.finalize())
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<usize> {
    let mut files = 0usize;
    fs::create_dir_all(dst).with_context(|| format!("create {}", dst.display()))?;
    for entry in fs::read_dir(src).with_context(|| format!("read {}", src.display()))? {
        let entry = entry?;
        let sp = entry.path();
        let dp = dst.join(entry.file_name());
        if sp.is_dir() {
            files += copy_dir_recursive(&sp, &dp)?;
        } else if sp.is_file() {
            fs::copy(&sp, &dp)
                .with_context(|| format!("copy {} -> {}", sp.display(), dp.display()))?;
            files += 1;
        }
    }
    Ok(files)
}

fn backup_timestamp() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format!("{secs}")
}

/// Copies `root/profile` into a timestamped folder under `root/profile-backups/`.
pub fn backup_save_profile(root: &Path, title_id: &str) -> Result<PathBuf> {
    let profile_dir = root.join("profile");
    if !profile_dir.is_dir() {
        bail!("No save profile folder exists yet at {}", profile_dir.display());
    }
    let backups_root = root.join("profile-backups");
    let dst = backups_root.join(format!("{title_id}-backup-{}", backup_timestamp()));
    let copied = copy_dir_recursive(&profile_dir, &dst)?;
    if copied == 0 {
        let _ = fs::remove_dir_all(&dst);
        bail!("Save profile folder is currently empty (nothing to back up).");
    }
    Ok(dst)
}

/// Automatically backs up `root/profile` first (if non-empty), then resets `profile/save` and
/// `profile/save-tx` so the game starts cleanly with a fresh save profile (YATMB #63).
pub fn reset_save_profile(root: &Path, title_id: &str) -> Result<Option<PathBuf>> {
    let profile_dir = root.join("profile");
    let backup = if profile_dir.is_dir() {
        match backup_save_profile(root, title_id) {
            Ok(p) => Some(p),
            Err(_) => None,
        }
    } else {
        None
    };
    for sub in ["save", "save-tx"] {
        let p = profile_dir.join(sub);
        if p.exists() {
            fs::remove_dir_all(&p)
                .with_context(|| format!("remove {} while resetting save profile", p.display()))?;
        }
    }
    Ok(backup)
}

pub fn spawn_prewarm_shaders(
    manifest: TitleManifest,
    root: PathBuf,
    bundle_dir: PathBuf,
    prog: SharedProgress,
) {
    if let Ok(mut p) = prog.lock() {
        if p.running {
            return;
        }
        p.running = true;
        p.progress = 0.05;
        p.last_error = None;
        p.stage = "Pre-warming shader cache...".to_owned();
        p.logs.clear();
    }

    thread::spawn(move || {
        let res = run_prewarm_inner(&manifest, &root, &bundle_dir, &prog);
        if let Ok(mut p) = prog.lock() {
            p.running = false;
            match res {
                Ok(()) => {
                    p.progress = 1.0;
                    p.stage = "Shader cache pre-warmed and ready!".to_owned();
                }
                Err(err) => {
                    let msg = format!("{err:#}");
                    p.last_error = Some(msg.clone());
                    p.stage = format!("Shader pre-warm finished with note: {msg}");
                    p.logs.push(format!("NOTE: {msg}"));
                }
            }
        }
    });
}

fn run_prewarm_inner(
    manifest: &TitleManifest,
    root: &Path,
    bundle_dir: &Path,
    prog: &SharedProgress,
) -> Result<()> {
    let exe = root.join(manifest.platform_exe_name());
    if !exe.is_file() {
        bail!(
            "{} is not built yet. Run Setup / Build first.",
            manifest.platform_exe_name()
        );
    }

    let romfs = if root.join("romfs_packed").is_dir() {
        root.join("romfs_packed")
    } else if inspect_totkrfs2_nup_path(&root.join("romfs-index.bin")).is_some_and(|p| p.is_file())
    {
        root.join("romfs-index.bin")
    } else if let Some(loose) = inspect_totkrfs3_dir_path(&root.join("romfs-index.bin"))
        .filter(|p| p.is_dir())
    {
        loose
    } else if let Some(saved) = fs::read_to_string(root.join("work").join(".st-romfs-path"))
        .ok()
        .map(|s| PathBuf::from(s.trim()))
        .filter(|p| p.exists())
    {
        saved
    } else {
        root.join("romfs")
    };
    let sh = &manifest.shaders;

    // Scripted live warm-route prewarm (e.g. Fast Fusion / proprietary-archive titles):
    // 1. Run the game muted on a scratch profile with TOTK_INPUT_SCRIPT=<warm_route> to record
    //    exact (shader-programs.bin, shader-answers.bin, pipeline-keys.bin) and translate shaders.
    // 2. Run `<game> --prepare-shaders` to prebuild all variants into the Vulkan driver GPL cache.
    if let Some(ref route_rel) = sh.warm_route {
        let route_path = if bundle_dir.join(route_rel).is_file() {
            bundle_dir.join(route_rel)
        } else {
            root.join(route_rel)
        };
        if route_path.is_file() {
            let secs = sh.warm_route_secs.max(10);
            let scratch_save = root.join("work").join("warm_profile");
            let _ = fs::remove_dir_all(&scratch_save);
            let _ = fs::create_dir_all(&scratch_save);
            set_stage(
                prog,
                format!(
                    "1/2 Recording & translating shaders via warm route ({}s, muted)...",
                    secs
                ),
                0.25,
            );
            let env_warm = [
                ("TOTK_INPUT_SCRIPT", route_path.display().to_string()),
                ("TOTK_SAVE", scratch_save.display().to_string()),
                ("TOTK_VOLUME", "0".to_owned()),
                ("TOTK_FULLSCREEN", "0".to_owned()),
                ("TOTK_WINDOW_SIZE", "1280x720".to_owned()),
                ("NS2_VOLUME", "0".to_owned()),
                ("NS2_FULLSCREEN", "0".to_owned()),
                ("NS2_WINDOW_SIZE", "1280x720".to_owned()),
            ];
            let res_route = run_streaming_command_watched(
                &exe,
                &["--seconds".to_owned(), secs.to_string()],
                root,
                &env_warm,
                prog,
                secs.saturating_add(90),
            );
            let _ = fs::remove_dir_all(&scratch_save);
            res_route?;

            set_stage(
                prog,
                format!(
                    "2/2 Building Vulkan GPL & compute driver cache ({} --prepare-shaders)...",
                    manifest.platform_exe_name()
                ),
                0.75,
            );
            let env_prep = [
                ("TOTK_VOLUME", "0".to_owned()),
                ("NS2_VOLUME", "0".to_owned()),
            ];
            run_streaming_command_watched(
                &exe,
                &["--prepare-shaders".to_owned()],
                root,
                &env_prep,
                prog,
                sh.idle_timeout_secs.max(60),
            )?;
            let sc_dir = root.join("shader-cache");
            if sc_dir.is_dir()
                && let Some(st_recomp) = find_st_recomp(root, bundle_dir)
            {
                set_stage(prog, "Packing shader-cache into single shader-cache.pack...", 0.92);
                let _ = run_streaming_command_watched(
                    &st_recomp,
                    &[
                        "pack-shader-cache".to_owned(),
                        "--dir".to_owned(),
                        sc_dir.display().to_string(),
                    ],
                    root,
                    &[],
                    prog,
                    120,
                );
            }
            return Ok(());
        }
    }

    if let Some(st_recomp) = find_st_recomp(root, bundle_dir) {
        set_stage(
            prog,
            format!(
                "Scanning & precompiling shaders in safe batches ({} per batch, watchdog {}s)...",
                sh.batch_size, sh.idle_timeout_secs
            ),
            0.35,
        );
        let mut args = vec![
            "prewarm-shaders".to_owned(),
            "--romfs".to_owned(),
            romfs.display().to_string(),
            "--build-dir".to_owned(),
            root.display().to_string(),
            "--exe".to_owned(),
            exe.display().to_string(),
            "--batch-size".to_owned(),
            sh.batch_size.to_string(),
            "--idle-timeout".to_owned(),
            sh.idle_timeout_secs.to_string(),
            "--batch-timeout".to_owned(),
            sh.batch_timeout_secs.to_string(),
        ];
        if let Ok(rd) = fs::read_dir(root) {
            let mut aocs: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.is_dir()
                        && p.file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|n| n.to_ascii_lowercase().starts_with("aoc-"))
                        && p.join("romfs.bin").is_file()
                        && (p.join("aoc-index.bin").is_file() || p.join("index.json").is_file())
                })
                .collect();
            aocs.sort();
            for aoc in aocs {
                args.push("--extra-romfs".to_owned());
                args.push(aoc.display().to_string());
            }
        }
        let existing_prg = root.join("shader-programs.bin");
        if existing_prg.is_file() {
            args.push("--merge-programs".to_owned());
            args.push(existing_prg.display().to_string());
        }
        let existing_ans = root.join("shader-answers.bin");
        if existing_ans.is_file() {
            args.push("--merge-answers".to_owned());
            args.push(existing_ans.display().to_string());
        }
        if sh.separate_samplers {
            args.push("--separate-samplers".to_owned());
        }
        if sh.no_iostore {
            args.push("--no-iostore".to_owned());
        }
        if let Some(max_bytes) = sh.max_code_bytes {
            args.push("--max-code-bytes".to_owned());
            args.push(max_bytes.to_string());
        }
        if sh.skip_stalled_batches {
            args.push("--skip-stalled-batches".to_owned());
        }
        let exefs = root.join("exefs");
        if exefs.is_dir() {
            args.push("--exefs".to_owned());
            args.push(exefs.display().to_string());
        }
        // Outer launcher watchdog well above inner batch timeout; reset continuously by batch & pack progress
        let outer_watchdog = sh.batch_timeout_secs.saturating_add(120).max(300);
        run_streaming_command_watched(&st_recomp, &args, root, &[], prog, outer_watchdog)?;

        // Warm the GPU Vulkan driver's compute pipeline cache offline (per-thread VkPipelineCaches merged into
        // pipeline-cache.bin) so first-time UE5 Niagara/post-process compute shaders never hitch during gameplay.
        if root.join("shader-prepared.bin").is_file() {
            set_stage(
                prog,
                format!(
                    "Warming GPU Vulkan compute driver cache ({} --warm-shaders)...",
                    manifest.platform_exe_name()
                ),
                0.88,
            );
            let env_warm = [
                ("TOTK_WARM_COMPUTE_ONLY", "1".to_owned()),
                ("TOTK_VOLUME", "0".to_owned()),
                ("NS2_VOLUME", "0".to_owned()),
            ];
            if let Err(err) = run_streaming_command_watched(
                &exe,
                &["--warm-shaders".to_owned()],
                root,
                &env_warm,
                prog,
                sh.idle_timeout_secs.max(120),
            ) {
                push_log(
                    prog,
                    format!(
                        "NOTE: Optional GPU compute cache warm skipped ({err:#}); shader-cache.pack is ready."
                    ),
                );
            }
        }
        return Ok(());
    }

    // Fallback when st-recomp is unavailable: run game --prepare-shaders with hard idle watchdog
    set_stage(
        prog,
        format!(
            "Building Vulkan pipeline cache ({} --prepare-shaders)...",
            manifest.platform_exe_name()
        ),
        0.65,
    );
    let prefix = manifest.env_prefix_resolved();
    let env_extra = [
        (format!("{prefix}_VOLUME"), "0".to_owned()),
        (format!("{prefix}_FULLSCREEN"), "0".to_owned()),
        (format!("{prefix}_WINDOW_SIZE"), "1280x720".to_owned()),
    ];
    let env_refs: Vec<(&str, String)> = env_extra
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect();
    run_streaming_command_watched(
        &exe,
        &["--prepare-shaders".to_owned()],
        root,
        &env_refs,
        prog,
        sh.idle_timeout_secs.max(45),
    )?;
    Ok(())
}

pub fn launch_game_process(
    manifest: &TitleManifest,
    root: &Path,
    bundle_dir: &Path,
) -> Result<Child> {
    let _ = sync_runtime_assets(manifest, root, bundle_dir);
    let exe = root.join(manifest.platform_exe_name());
    if !exe.is_file() {
        bail!(
            "{} not found in {}. Complete Setup / Build first.",
            manifest.platform_exe_name(),
            root.display()
        );
    }
    let mut cmd = Command::new(&exe);
    cmd.current_dir(root);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&exe, fs::Permissions::from_mode(0o755));
        let prev = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
        let next = if prev.is_empty() {
            root.display().to_string()
        } else {
            format!("{}:{prev}", root.display())
        };
        cmd.env("LD_LIBRARY_PATH", next);
    }
    let child = cmd
        .spawn()
        .with_context(|| format!("failed to launch {}", exe.display()))?;
    Ok(child)
}

pub fn open_folder_native(path: &Path) {
    let _ = fs::create_dir_all(path);
    #[cfg(windows)]
    {
        let _ = Command::new("explorer.exe").arg(path).spawn();
    }
    #[cfg(target_os = "macos")]
    {
        let _ = Command::new("open").arg(path).spawn();
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let _ = Command::new("xdg-open").arg(path).spawn();
    }
}

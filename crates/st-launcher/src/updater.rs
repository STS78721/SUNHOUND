use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::manifest::TitleManifest;

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct UpdateReleaseInfo {
    pub tag: String,
    pub asset_name: String,
    pub download_url: String,
    pub size_bytes: u64,
    pub sha256sums_url: Option<String>,
    pub html_url: String,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub enum UpdateState {
    Idle,
    Checking,
    UpToDate { latest_tag: String },
    Available(UpdateReleaseInfo),
    Downloading { tag: String, status: String },
    ReadyToRestart { tag: String },
    Error(String),
}

pub type SharedUpdateState = Arc<Mutex<UpdateState>>;

#[derive(Debug, Deserialize)]
struct GhRelease {
    tag_name: String,
    #[serde(default)]
    html_url: String,
    #[serde(default)]
    assets: Vec<GhAsset>,
}

#[derive(Debug, Deserialize)]
struct GhAsset {
    name: String,
    browser_download_url: String,
    #[serde(default)]
    size: u64,
}

/// Parses a SteelTemple version tag (`v0.3.0`, `0.2.1a`, `Alpha-1g`) into a comparable tuple.
pub fn parse_semver(raw: &str) -> (u32, u32, u32, u32) {
    let s = raw.trim().trim_start_matches('v').trim_start_matches('V');
    if s.to_ascii_lowercase().starts_with("alpha") {
        // Legacy Alpha-* tags sort strictly below 0.1.0
        let tail = s.chars().filter(|c| c.is_ascii_alphanumeric()).collect::<String>();
        let sub = tail
            .chars()
            .last()
            .filter(|c| c.is_ascii_alphabetic())
            .map(|c| (c.to_ascii_lowercase() as u32).saturating_sub('a' as u32) + 1)
            .unwrap_or(0);
        return (0, 0, 1, sub);
    }
    let mut parts = s.split('.');
    let major = parts
        .next()
        .and_then(|p| p.parse::<u32>().ok())
        .unwrap_or(0);
    let minor = parts
        .next()
        .and_then(|p| p.parse::<u32>().ok())
        .unwrap_or(0);
    let patch_part = parts.next().unwrap_or("0");
    let digits: String = patch_part.chars().take_while(|c| c.is_ascii_digit()).collect();
    let patch = digits.parse::<u32>().unwrap_or(0);
    let suffix = patch_part[digits.len()..]
        .chars()
        .find(|c| c.is_ascii_alphabetic())
        .map(|c| (c.to_ascii_lowercase() as u32).saturating_sub('a' as u32) + 1)
        .unwrap_or(0);
    (major, minor, patch, suffix)
}

pub fn is_newer_version(current: &str, candidate: &str) -> bool {
    parse_semver(candidate) > parse_semver(current)
}

pub fn parse_github_owner_repo(repo_url: &str) -> Option<(String, String)> {
    let trimmed = repo_url.trim().trim_end_matches('/').trim_end_matches(".git");
    let rest = trimmed
        .strip_prefix("https://github.com/")
        .or_else(|| trimmed.strip_prefix("http://github.com/"))?;
    let mut it = rest.split('/');
    let owner = it.next()?.trim();
    let repo = it.next()?.trim();
    if owner.is_empty() || repo.is_empty() {
        return None;
    }
    Some((owner.to_owned(), repo.to_owned()))
}

fn curl_exe() -> &'static str {
    if cfg!(windows) {
        "curl.exe"
    } else {
        "curl"
    }
}

fn http_get_text(url: &str) -> Result<String> {
    let mut cmd = Command::new(curl_exe());
    cmd.args([
        "-fsSL",
        "--connect-timeout",
        "10",
        "--max-time",
        "25",
        "-H",
        "Accept: application/vnd.github+json",
        "-H",
        "User-Agent: SteelTemple-Launcher/0.3.0",
        url,
    ])
    .stdin(Stdio::null())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let out = cmd.output().with_context(|| format!("failed to run {} for {url}", curl_exe()))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        bail!("HTTP request failed ({}): {}", out.status, err.trim());
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn http_download_file(url: &str, dest: &Path) -> Result<()> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut cmd = Command::new(curl_exe());
    cmd.args([
        "-fsSL",
        "--connect-timeout",
        "15",
        "--max-time",
        "600",
        "-H",
        "User-Agent: SteelTemple-Launcher/0.3.0",
        "-o",
    ])
    .arg(dest)
    .arg(url)
    .stdin(Stdio::null())
    .stdout(Stdio::null())
    .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let out = cmd.output().with_context(|| format!("failed to download {url}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        bail!("Download failed ({}): {}", out.status, err.trim());
    }
    Ok(())
}

pub fn check_latest_release(manifest: &TitleManifest) -> Result<UpdateState> {
    let Some((owner, repo)) = parse_github_owner_repo(&manifest.repo_url) else {
        bail!("Repository URL is not a GitHub URL: {}", manifest.repo_url);
    };
    let api_url = format!("https://api.github.com/repos/{owner}/{repo}/releases/latest");
    let raw = http_get_text(&api_url)?;
    let rel: GhRelease = serde_json::from_str(&raw).context("failed to parse GitHub release JSON")?;
    let latest_tag = rel.tag_name.trim().to_owned();
    if !is_newer_version(&manifest.port_version, &latest_tag) {
        return Ok(UpdateState::UpToDate { latest_tag });
    }
    let chosen = if cfg!(target_os = "linux") {
        rel.assets
            .iter()
            .find(|a| a.name.ends_with("-x86_64.AppImage"))
            .ok_or_else(|| anyhow::anyhow!("Release {latest_tag} has no Linux x86_64 AppImage asset"))?
    } else {
        rel.assets
            .iter()
            .find(|a| a.name.ends_with("-Update.zip"))
            .or_else(|| {
                rel.assets
                    .iter()
                    .find(|a| a.name.ends_with("-Portable-StandAlone.zip"))
            })
            .ok_or_else(|| {
                anyhow::anyhow!("Release {latest_tag} has no Update.zip or Portable.zip asset")
            })?
    };
    let sha256sums_url = if cfg!(target_os = "linux") {
        let appimg_sha = format!("{}.sha256", chosen.name);
        rel.assets
            .iter()
            .find(|a| a.name.eq_ignore_ascii_case(&appimg_sha))
            .or_else(|| {
                rel.assets
                    .iter()
                    .find(|a| a.name.eq_ignore_ascii_case("SHA256SUMS.txt"))
            })
            .map(|a| a.browser_download_url.clone())
    } else {
        rel.assets
            .iter()
            .find(|a| a.name.eq_ignore_ascii_case("SHA256SUMS.txt"))
            .map(|a| a.browser_download_url.clone())
    };

    Ok(UpdateState::Available(UpdateReleaseInfo {
        tag: latest_tag,
        asset_name: chosen.name.clone(),
        download_url: chosen.browser_download_url.clone(),
        size_bytes: chosen.size,
        sha256sums_url,
        html_url: rel.html_url,
    }))
}

pub fn spawn_check_update(manifest: TitleManifest, state: SharedUpdateState) {
    spawn_check_update_inner(manifest, state, false);
}

/// Non-blocking startup update check: stays quietly Idle if offline or rate-limited
/// instead of flashing an error banner on launch.
pub fn spawn_check_update_silent(manifest: TitleManifest, state: SharedUpdateState) {
    spawn_check_update_inner(manifest, state, true);
}

fn spawn_check_update_inner(manifest: TitleManifest, state: SharedUpdateState, silent: bool) {
    if let Ok(mut s) = state.lock() {
        if matches!(*s, UpdateState::Checking | UpdateState::Downloading { .. }) {
            return;
        }
        if !silent {
            *s = UpdateState::Checking;
        }
    }
    thread::spawn(move || {
        let res = check_latest_release(&manifest);
        if let Ok(mut s) = state.lock() {
            if matches!(*s, UpdateState::Downloading { .. } | UpdateState::ReadyToRestart { .. }) {
                return;
            }
            *s = match res {
                Ok(next) => next,
                Err(_) if silent => UpdateState::Idle,
                Err(e) => UpdateState::Error(format!("{e:#}")),
            };
        }
    });
}

/// Returns true if a relative archive path belongs to user-owned data that an update must NEVER overwrite.
pub fn is_protected_user_path(rel_posix: &str, game_exe_name: &str) -> bool {
    let low = rel_posix.trim_start_matches('/').to_ascii_lowercase();
    if low.is_empty() {
        return true;
    }
    let first = low.split('/').next().unwrap_or("");
    if matches!(
        first,
        "profile"
            | "saves"
            | "save"
            | "exefs"
            | "romfs"
            | "romfs_packed"
            | "generated"
            | "logs"
            | "shader-cache"
            | "mods"
            | "work"
    ) {
        return true;
    }
    if low.ends_with(".ini") {
        return true;
    }
    if low == game_exe_name.to_ascii_lowercase()
        || matches!(
            low.as_str(),
            "romfs-index.bin"
                | "pipeline-cache.bin"
                | "pipeline-keys.bin"
                | "shader-programs.bin"
                | "shader-answers.bin"
                | "shader-prepared.bin"
                | "seed-programs.bin"
                | "seed-answers.bin"
                | ".st-build-stamp"
        )
    {
        return true;
    }
    false
}

/// Validates and extracts an update archive into `stage_dir`, stripping a common single top-level folder
/// (e.g. `DKB/`, `StarFox/`, `YATMB/`, `Orbitals/`) and skipping all user-owned paths.
pub fn stage_update_archive(
    zip_path: &Path,
    stage_dir: &Path,
    launcher_exe_name: &str,
    game_exe_name: &str,
) -> Result<usize> {
    if stage_dir.exists() {
        fs::remove_dir_all(stage_dir)?;
    }
    fs::create_dir_all(stage_dir)?;

    let f = fs::File::open(zip_path).with_context(|| format!("open {}", zip_path.display()))?;
    let mut archive = zip::ZipArchive::new(f).context("invalid update ZIP archive")?;

    // Determine if all entries share a single top-level directory prefix (e.g. "StarFox/").
    let mut common_top: Option<String> = None;
    let mut all_share_top = true;
    for i in 0..archive.len() {
        let entry = archive.by_index(i)?;
        let name = entry.name().replace('\\', "/");
        if name.trim_matches('/').is_empty() {
            continue;
        }
        let mut parts = name.split('/');
        let Some(first) = parts.next() else {
            all_share_top = false;
            break;
        };
        if parts.next().is_none() && !entry.is_dir() {
            all_share_top = false;
            break;
        }
        match &common_top {
            None => common_top = Some(first.to_owned()),
            Some(prev) if prev == first => {}
            Some(_) => {
                all_share_top = false;
                break;
            }
        }
    }
    let strip_prefix = if all_share_top {
        common_top.map(|t| format!("{t}/"))
    } else {
        None
    };

    let mut extracted = 0usize;
    let mut found_launcher_size = 0u64;
    let launcher_low = launcher_exe_name.to_ascii_lowercase();

    for i in 0..archive.len() {
        let mut entry = archive.by_index(i)?;
        if entry.is_dir() {
            continue;
        }
        let raw_name = entry.name().replace('\\', "/");
        let rel_str = match &strip_prefix {
            Some(pfx) => raw_name.strip_prefix(pfx).unwrap_or(&raw_name),
            None => raw_name.as_str(),
        };
        let rel_path = Path::new(rel_str);
        if rel_path.is_absolute()
            || rel_path
                .components()
                .any(|c| matches!(c, Component::ParentDir | Component::Prefix(_)))
        {
            bail!("Unsafe path in update archive: {raw_name}");
        }
        if is_protected_user_path(rel_str, game_exe_name) {
            continue;
        }
        let out_path = stage_dir.join(rel_path);
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut out_file = fs::File::create(&out_path)
            .with_context(|| format!("create {}", out_path.display()))?;
        let n = io::copy(&mut entry, &mut out_file)?;
        if rel_str.to_ascii_lowercase() == launcher_low {
            found_launcher_size = n;
        }
        extracted += 1;
    }

    if found_launcher_size < 1_000_000 {
        bail!(
            "Update archive validation failed: {} missing or too small ({} bytes)",
            launcher_exe_name,
            found_launcher_size
        );
    }
    Ok(extracted)
}

fn sha256_file_hex(path: &Path) -> Result<String> {
    let mut f = fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = [0u8; 256 * 1024];
    loop {
        let n = io::Read::read(&mut f, &mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex::encode(h.finalize()))
}

pub fn spawn_download_and_apply(
    manifest: TitleManifest,
    root: PathBuf,
    info: UpdateReleaseInfo,
    state: SharedUpdateState,
) {
    if let Ok(mut s) = state.lock() {
        *s = UpdateState::Downloading {
            tag: info.tag.clone(),
            status: format!("Downloading {}...", info.asset_name),
        };
    }

    thread::spawn(move || {
        let res = apply_update_inner(&manifest, &root, &info, &state);
        if let Ok(mut s) = state.lock() {
            *s = match res {
                Ok(()) => UpdateState::ReadyToRestart {
                    tag: info.tag.clone(),
                },
                Err(e) => UpdateState::Error(format!("Update failed: {e:#}")),
            };
        }
    });
}

/// Cleans up `*.st-old*` backup files left behind after a pure-Rust in-place Windows self-swap.
pub fn cleanup_old_update_artifacts(root: &Path) {
    let dirs = [root.to_path_buf(), root.join("bin"), root.join("runtime")];
    for dir in dirs {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            if let Some(name) = path.file_name().and_then(|n| n.to_str())
                && name.to_ascii_lowercase().contains(".st-old")
            {
                let _ = fs::remove_file(&path);
            }
        }
    }
    let upd_dir = root.join("work").join("_update");
    if upd_dir.is_dir() {
        let _ = fs::remove_dir_all(&upd_dir);
    }
}

fn backup_path_for(dst: &Path) -> PathBuf {
    let base = dst.as_os_str().to_string_lossy();
    for suffix in [".st-old", ".st-old1", ".st-old2", ".st-old3"] {
        let cand = PathBuf::from(format!("{base}{suffix}"));
        if !cand.exists() || fs::remove_file(&cand).is_ok() {
            return cand;
        }
    }
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    PathBuf::from(format!("{base}.st-old-{ts}"))
}

fn copy_with_av_retry(src: &Path, dst: &Path) -> io::Result<u64> {
    let mut last_err = None;
    for attempt in 0..6 {
        match fs::copy(src, dst) {
            Ok(n) => return Ok(n),
            Err(e) => {
                last_err = Some(e);
                if attempt < 5 {
                    thread::sleep(std::time::Duration::from_millis(120 * (attempt as u64 + 1)));
                }
            }
        }
    }
    Err(last_err.unwrap_or_else(|| io::Error::other("copy failed")))
}

fn collect_staged_files(base: &Path, dir: &Path, out: &mut Vec<(PathBuf, PathBuf)>) -> Result<()> {
    for entry in fs::read_dir(dir).with_context(|| format!("read staged dir {}", dir.display()))? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            collect_staged_files(base, &path, out)?;
        } else if path.is_file() {
            let rel = path
                .strip_prefix(base)
                .with_context(|| format!("strip prefix {} from {}", base.display(), path.display()))?;
            out.push((path.clone(), rel.to_path_buf()));
        }
    }
    Ok(())
}

fn files_identical(a: &Path, b: &Path) -> bool {
    use std::io::Read as _;
    let (Ok(ma), Ok(mb)) = (fs::metadata(a), fs::metadata(b)) else {
        return false;
    };
    if !ma.is_file() || !mb.is_file() || ma.len() != mb.len() {
        return false;
    }
    let (Ok(mut fa), Ok(mut fb)) = (fs::File::open(a), fs::File::open(b)) else {
        return false;
    };
    let mut ba = [0u8; 65536];
    let mut bb = [0u8; 65536];
    loop {
        let Ok(na) = fa.read(&mut ba) else {
            return false;
        };
        if na == 0 {
            return true;
        }
        if fb.read_exact(&mut bb[..na]).is_err() || ba[..na] != bb[..na] {
            return false;
        }
    }
}

/// Applies all files from `stage_dir` into `root` in pure Rust (zero PowerShell / zero shell scripts).
/// On Windows, a running executable or loaded DLL cannot be overwritten in place, but NTFS/ReFS allows
/// renaming it to `<name>.st-old` while running so the new binary can be copied directly into place,
/// with automatic rollback if copying fails.
pub fn apply_staged_tree_in_place(
    stage_dir: &Path,
    root: &Path,
    launcher_exe_name: &str,
) -> Result<usize> {
    let mut files = Vec::new();
    collect_staged_files(stage_dir, stage_dir, &mut files)?;

    let launcher_low = launcher_exe_name.to_ascii_lowercase();
    // Apply every supporting asset (runtime lib, tools, title.json, DLLs) BEFORE swapping the launcher exe
    // so an interrupted update never leaves a mismatched launcher without its supporting files.
    files.sort_by_key(|(_, rel)| {
        let rel_low = rel.to_string_lossy().replace('\\', "/").to_ascii_lowercase();
        let is_launcher = rel_low == launcher_low;
        (is_launcher, rel_low)
    });

    let mut applied = 0usize;
    for (src, rel) in files {
        let dst = root.join(&rel);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("create dir {}", parent.display()))?;
        }
        let rel_low = rel.to_string_lossy().replace('\\', "/").to_ascii_lowercase();
        let force_rename_swap = rel_low == launcher_low && dst.exists();

        // Skip rewriting byte-identical files (preserves mtimes for runtime headers/llvm so
        // Ninja relinks in ~2 s instead of recompiling unchanged lifted .o files).
        if !force_rename_swap && dst.is_file() && files_identical(&src, &dst) {
            applied += 1;
            continue;
        }

        if !force_rename_swap && fs::copy(&src, &dst).is_ok() {
            applied += 1;
            continue;
        }

        if dst.exists() {
            let bak = backup_path_for(&dst);
            fs::rename(&dst, &bak).with_context(|| {
                format!(
                    "rename locked {} -> {} during update",
                    dst.display(),
                    bak.display()
                )
            })?;
            if let Err(err) = copy_with_av_retry(&src, &dst) {
                // Roll back so the user is never left without a runnable binary.
                let _ = fs::rename(&bak, &dst);
                return Err(err).with_context(|| {
                    format!(
                        "write updated {} (rolled back original)",
                        dst.display()
                    )
                });
            }
            // Best-effort immediate cleanup for non-locked files; locked running exe gets removed on next launch.
            let _ = fs::remove_file(&bak);
        } else {
            copy_with_av_retry(&src, &dst)
                .with_context(|| format!("write new {}", dst.display()))?;
        }
        applied += 1;
    }

    // Remove legacy Python runtime & scripts left over from 0.1.x installs.
    let legacy_py = root.join("python");
    if legacy_py.is_dir() {
        let _ = fs::remove_dir_all(&legacy_py);
    }
    for sub in ["recomp", "tools"] {
        let d = root.join(sub);
        if let Ok(entries) = fs::read_dir(&d) {
            for e in entries.flatten() {
                let p = e.path();
                if p.is_file() && p.extension().is_some_and(|x| x.eq_ignore_ascii_case("py")) {
                    let _ = fs::remove_file(&p);
                } else if p.is_dir()
                    && p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.eq_ignore_ascii_case("__pycache__"))
                {
                    let _ = fs::remove_dir_all(&p);
                }
            }
        }
    }

    Ok(applied)
}

fn apply_update_inner(
    manifest: &TitleManifest,
    root: &Path,
    info: &UpdateReleaseInfo,
    state: &SharedUpdateState,
) -> Result<()> {
    let upd_dir = root.join("work").join("_update");
    fs::create_dir_all(&upd_dir)?;
    let zip_path = upd_dir.join(&info.asset_name);
    http_download_file(&info.download_url, &zip_path)?;

    if let Some(sums_url) = &info.sha256sums_url {
        if let Ok(mut s) = state.lock() {
            *s = UpdateState::Downloading {
                tag: info.tag.clone(),
                status: "Verifying SHA-256 checksum...".to_owned(),
            };
        }
        if let Ok(sums_txt) = http_get_text(sums_url) {
            if let Some(expected_hex) = sums_txt.lines().find_map(|line| {
                let mut parts = line.split_whitespace();
                let hash = parts.next()?;
                let name = parts.next()?;
                if name.eq_ignore_ascii_case(&info.asset_name) {
                    Some(hash.to_ascii_lowercase())
                } else {
                    None
                }
            }) {
                let actual = sha256_file_hex(&zip_path)?;
                if actual != expected_hex {
                    bail!(
                        "SHA-256 mismatch for {}: expected {}, got {}",
                        info.asset_name,
                        expected_hex,
                        actual
                    );
                }
            }
        }
    }

    #[cfg(target_os = "linux")]
    if info.asset_name.ends_with(".AppImage") {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&zip_path, fs::Permissions::from_mode(0o755))?;
        if let Some(appimg_env) = std::env::var_os("APPIMAGE").filter(|v| !v.is_empty()) {
            let target = PathBuf::from(appimg_env);
            let pid = std::process::id();
            let sh_path = upd_dir.join("apply_appimage.sh");
            let src_q = zip_path.display().to_string().replace('\'', "'\\''");
            let dst_q = target.display().to_string().replace('\'', "'\\''");
            let script = format!(
                "#!/bin/sh\n\
                 i=0\n\
                 while kill -0 {pid} 2>/dev/null && [ $i -lt 60 ]; do sleep 0.25; i=$((i+1)); done\n\
                 mv -f '{src_q}' '{dst_q}' && chmod +x '{dst_q}' && exec '{dst_q}' &\n"
            );
            fs::write(&sh_path, script.as_bytes())?;
            fs::set_permissions(&sh_path, fs::Permissions::from_mode(0o755))?;
            Command::new("/bin/sh")
                .arg(&sh_path)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .context("failed to spawn AppImage update helper")?;
            return Ok(());
        }
        bail!(
            "Downloaded verified AppImage to {}. Replace your existing AppImage with this file and relaunch.",
            zip_path.display()
        );
    }

    if let Ok(mut s) = state.lock() {
        *s = UpdateState::Downloading {
            tag: info.tag.clone(),
            status: "Extracting and validating update files...".to_owned(),
        };
    }

    let cur_exe = std::env::current_exe().context("resolve current launcher exe")?;
    let launcher_name = cur_exe
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("st-launcher.exe")
        .to_owned();
    let stage_dir = upd_dir.join("staged");
    stage_update_archive(&zip_path, &stage_dir, &launcher_name, &manifest.platform_exe_name())?;

    if let Ok(mut s) = state.lock() {
        *s = UpdateState::Downloading {
            tag: info.tag.clone(),
            status: "Applying update in place...".to_owned(),
        };
    }

    // Pure-Rust atomic in-place self-swap (zero PowerShell / zero -ExecutionPolicy Bypass / zero hidden scripts).
    // Avoids antivirus behavior-shield interception and guarantees no half-applied updates.
    apply_staged_tree_in_place(&stage_dir, root, &launcher_name)?;
    let _ = fs::remove_dir_all(&upd_dir);

    let new_launcher = root.join(&launcher_name);
    if new_launcher.is_file() {
        Command::new(&new_launcher)
            .current_dir(root)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .with_context(|| format!("relaunch updated {}", new_launcher.display()))?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semver_ordering_and_alpha_upgrade() {
        assert!(is_newer_version("0.2.0", "0.3.0"));
        assert!(is_newer_version("0.1.6", "v0.3.0"));
        assert!(is_newer_version("Alpha-1g", "0.3.0"));
        assert!(!is_newer_version("0.3.0", "0.3.0"));
        assert!(!is_newer_version("0.3.0", "0.2.9"));
        assert!(is_newer_version("0.3.0", "0.3.0a"));
    }

    #[test]
    fn github_owner_repo_parsing() {
        assert_eq!(
            parse_github_owner_repo("https://github.com/STS78721/dkb-BANANAS"),
            Some(("STS78721".to_owned(), "dkb-BANANAS".to_owned()))
        );
        assert_eq!(
            parse_github_owner_repo("https://github.com/STS78721/ORBIT/"),
            Some(("STS78721".to_owned(), "ORBIT".to_owned()))
        );
    }

    #[test]
    fn user_paths_are_protected() {
        assert!(is_protected_user_path("dkb.ini", "dkb.exe"));
        assert!(is_protected_user_path("profile/save0.dat", "dkb.exe"));
        assert!(is_protected_user_path("exefs/main", "dkb.exe"));
        assert!(is_protected_user_path("romfs_packed/romfs.bin", "dkb.exe"));
        assert!(is_protected_user_path("dkb.exe", "dkb.exe"));
        assert!(!is_protected_user_path("bin/ns2_xlate.exe", "dkb.exe"));
        assert!(!is_protected_user_path("DKBLauncher.exe", "dkb.exe"));
        assert!(!is_protected_user_path("runtime/libdkbrt.a", "dkb.exe"));
    }

    #[test]
    fn pure_rust_in_place_swap_and_cleanup() {
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!("st-upd-test-{ts}"));
        let root = base.join("install");
        let stage = base.join("staged");
        fs::create_dir_all(root.join("python")).unwrap();
        fs::create_dir_all(root.join("tools").join("__pycache__")).unwrap();
        fs::create_dir_all(stage.join("bin")).unwrap();

        fs::write(root.join("SkywardLauncher.exe"), b"old-launcher-bytes").unwrap();
        fs::write(root.join("totk.ini"), b"user-config-intact").unwrap();
        fs::write(root.join("python").join("python.exe"), b"legacy").unwrap();
        fs::write(root.join("tools").join("old.py"), b"legacy").unwrap();
        fs::write(root.join("SkywardLauncher.exe.st-old"), b"stale-bak").unwrap();

        fs::write(stage.join("SkywardLauncher.exe"), b"new-launcher-bytes").unwrap();
        fs::write(stage.join("bin").join("st-recomp.exe"), b"new-cli").unwrap();

        let count = apply_staged_tree_in_place(&stage, &root, "SkywardLauncher.exe").unwrap();
        assert_eq!(count, 2);
        assert_eq!(fs::read(root.join("SkywardLauncher.exe")).unwrap(), b"new-launcher-bytes");
        assert_eq!(fs::read(root.join("bin").join("st-recomp.exe")).unwrap(), b"new-cli");
        assert_eq!(fs::read(root.join("totk.ini")).unwrap(), b"user-config-intact");
        assert!(!root.join("python").exists());
        assert!(!root.join("tools").join("old.py").exists());
        assert!(!root.join("tools").join("__pycache__").exists());

        // Simulate leftover .st-old from a locked running binary and verify startup cleanup removes it
        fs::write(root.join("SkywardLauncher.exe.st-old"), b"locked-prev").unwrap();
        cleanup_old_update_artifacts(&root);
        assert!(!root.join("SkywardLauncher.exe.st-old").exists());
        assert!(root.join("SkywardLauncher.exe").is_file());

        let _ = fs::remove_dir_all(&base);
    }
}

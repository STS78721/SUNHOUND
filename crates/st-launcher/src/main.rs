#![cfg_attr(
    all(not(debug_assertions), target_os = "windows"),
    windows_subsystem = "windows"
)]

mod anim;
mod app;
mod ini;
mod manifest;
mod pipeline;
mod updater;
mod vulkan;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use clap::Parser;

use crate::app::{LauncherApp, LauncherConfig, Tab, load_window_icon};
use crate::ini::{read_ini_settings, save_ini_settings};
use crate::manifest::TitleManifest;
use crate::pipeline::{find_expected_json, run_prepare_headless};
use crate::vulkan::{enumerate_vulkan_adapters, enumerate_vulkan_adapters_in_process};

#[derive(Parser, Debug)]
#[command(
    name = "st-launcher",
    version,
    about = "SteelTemple universal data-driven native GUI launcher (Windows + Linux/Steam Deck)"
)]
struct Cli {
    /// Path to title.json manifest (default: title.json beside exe or ./titles/yatmb.json)
    #[arg(long)]
    title: Option<PathBuf>,

    /// Install / data root directory (default: exe dir, or XDG_DATA_HOME on read-only Linux bundles)
    #[arg(long)]
    root: Option<PathBuf>,

    /// Optional explicit path to expected-*.json (used by --selftest or custom bundle layouts)
    #[arg(long)]
    expected: Option<PathBuf>,

    /// Initial UI tab: play | setup | settings | diagnostics
    #[arg(long, default_value = "play")]
    tab: String,

    /// Run headless verification (manifest schema, expected-*.json module parity, languages, Vulkan enum, INI round-trip)
    #[arg(long)]
    selftest: bool,

    /// Render the live animated GUI window, capture ~20th frame to PNG, and exit cleanly
    #[arg(long)]
    screenshot: Option<PathBuf>,

    /// Build the game from --game with no window, printing progress for RecompLauncher's prepare step, then exit
    #[arg(long)]
    prepare: bool,

    /// With --prepare: the game's .nup file or a dump folder holding exefs/ and romfs/
    #[arg(long)]
    game: Option<PathBuf>,

    /// Internal: enumerate Vulkan adapters in an isolated child process and print JSON to stdout
    #[arg(long, hide = true)]
    probe_gpus: bool,

    /// Force software OpenGL rendering (disables hardware OpenGL acceleration)
    #[arg(long)]
    software: bool,
}

#[cfg(windows)]
mod crash_guard {
    use std::ffi::c_void;
    use std::path::Path;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const STAGE_NAMES: [&str; 8] = [
        "startup",
        "cli",
        "manifest",
        "icon",
        "eframe_init",
        "app_new",
        "running",
        "exit",
    ];
    static STAGE_IDX: AtomicUsize = AtomicUsize::new(0);
    static mut LOG_PATH_BUF: [u8; 520] = [0u8; 520];
    static mut LOG_PATH_LEN: usize = 0;

    pub fn set_stage(idx: usize) {
        STAGE_IDX.store(idx.min(STAGE_NAMES.len() - 1), Ordering::Relaxed);
    }

    #[repr(C)]
    struct ExceptionRecord {
        exception_code: u32,
        exception_flags: u32,
        exception_record: *const ExceptionRecord,
        exception_address: *const c_void,
        number_parameters: u32,
    }

    #[repr(C)]
    struct ExceptionPointers {
        exception_record: *const ExceptionRecord,
        context_record: *const c_void,
    }

    type HandlerFn = unsafe extern "system" fn(*const ExceptionPointers) -> i32;

    const GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS: u32 = 0x0000_0004;
    const GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT: u32 = 0x0000_0002;
    const GENERIC_WRITE: u32 = 0x4000_0000;
    const FILE_SHARE_READ: u32 = 0x0000_0001;
    const OPEN_ALWAYS: u32 = 4;
    const FILE_ATTRIBUTE_NORMAL: u32 = 0x80;
    const FILE_END: u32 = 2;

    unsafe extern "system" {
        fn SetUnhandledExceptionFilter(filter: Option<HandlerFn>) -> *const c_void;
        fn GetModuleHandleExA(flags: u32, name: *const c_void, out: *mut *const c_void) -> i32;
        fn GetModuleFileNameA(module: *const c_void, buf: *mut u8, size: u32) -> u32;
        fn CreateFileA(
            name: *const u8,
            access: u32,
            share: u32,
            sec: *const c_void,
            disp: u32,
            flags: u32,
            template: *const c_void,
        ) -> isize;
        fn SetFilePointer(file: isize, dist: i32, high: *mut i32, method: u32) -> u32;
        fn WriteFile(
            file: isize,
            buf: *const u8,
            len: u32,
            written: *mut u32,
            overlapped: *mut c_void,
        ) -> i32;
        fn CloseHandle(handle: isize) -> i32;
    }

    fn push_bytes(dst: &mut [u8], pos: &mut usize, src: &[u8]) {
        let avail = dst.len().saturating_sub(*pos);
        let n = src.len().min(avail);
        dst[*pos..*pos + n].copy_from_slice(&src[..n]);
        *pos += n;
    }

    fn push_hex(dst: &mut [u8], pos: &mut usize, mut val: u64, width: usize) {
        const HEX: &[u8; 16] = b"0123456789ABCDEF";
        let mut tmp = [b'0'; 16];
        for i in (0..16).rev() {
            tmp[i] = HEX[(val & 0xF) as usize];
            val >>= 4;
        }
        let start = 16usize.saturating_sub(width.min(16));
        push_bytes(dst, pos, &tmp[start..]);
    }

    unsafe extern "system" fn seh_filter(ptrs: *const ExceptionPointers) -> i32 {
        if ptrs.is_null() {
            return 0;
        }
        let rec = unsafe { (*ptrs).exception_record };
        if rec.is_null() {
            return 0;
        }
        let code = unsafe { (*rec).exception_code };
        let addr = unsafe { (*rec).exception_address } as usize;
        let stage = STAGE_NAMES[STAGE_IDX.load(Ordering::Relaxed).min(STAGE_NAMES.len() - 1)];

        let mut mod_handle: *const c_void = std::ptr::null();
        let mut mod_name = [0u8; 260];
        let mut mod_len: usize = 0;
        let mut rva: usize = 0;
        if unsafe {
            GetModuleHandleExA(
                GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
                    | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                addr as *const c_void,
                &mut mod_handle,
            )
        } != 0
            && !mod_handle.is_null()
        {
            rva = addr.saturating_sub(mod_handle as usize);
            let n = unsafe { GetModuleFileNameA(mod_handle, mod_name.as_mut_ptr(), 259) } as usize;
            mod_len = n.min(259);
        }

        let path_len = unsafe { LOG_PATH_LEN };
        if path_len > 0 {
            let mut msg = [0u8; 640];
            let mut pos = 0usize;
            push_bytes(&mut msg, &mut pos, b"[st-launcher CRASH] code=0x");
            push_hex(&mut msg, &mut pos, code as u64, 8);
            push_bytes(&mut msg, &mut pos, b" addr=0x");
            push_hex(&mut msg, &mut pos, addr as u64, 16);
            push_bytes(&mut msg, &mut pos, b" stage=");
            push_bytes(&mut msg, &mut pos, stage.as_bytes());
            push_bytes(&mut msg, &mut pos, b" module=");
            if mod_len > 0 {
                push_bytes(&mut msg, &mut pos, &mod_name[..mod_len]);
                push_bytes(&mut msg, &mut pos, b"+0x");
                push_hex(&mut msg, &mut pos, rva as u64, 8);
            } else {
                push_bytes(&mut msg, &mut pos, b"<unknown>");
            }
            push_bytes(&mut msg, &mut pos, b"\r\n");

            let h = unsafe {
                CreateFileA(
                    std::ptr::addr_of!(LOG_PATH_BUF) as *const u8,
                    GENERIC_WRITE,
                    FILE_SHARE_READ,
                    std::ptr::null(),
                    OPEN_ALWAYS,
                    FILE_ATTRIBUTE_NORMAL,
                    std::ptr::null(),
                )
            };
            if h != -1 && h != 0 {
                unsafe {
                    SetFilePointer(h, 0, std::ptr::null_mut(), FILE_END);
                    let mut written = 0u32;
                    WriteFile(h, msg.as_ptr(), pos as u32, &mut written, std::ptr::null_mut());
                    CloseHandle(h);
                }
            }
        }
        0 // EXCEPTION_CONTINUE_SEARCH so OS exit code (e.g. 0xC0000005) is preserved
    }

    pub fn install(log_path: &Path) {
        if let Some(parent) = log_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let s = log_path.to_string_lossy();
        let bytes = s.as_bytes();
        let n = bytes.len().min(519);
        unsafe {
            LOG_PATH_BUF[..n].copy_from_slice(&bytes[..n]);
            LOG_PATH_BUF[n] = 0;
            LOG_PATH_LEN = n;
            SetUnhandledExceptionFilter(Some(seh_filter));
        }
    }
}

pub fn set_boot_stage(idx: usize) {
    #[cfg(windows)]
    crash_guard::set_stage(idx);
    #[cfg(not(windows))]
    let _ = idx;
}

pub fn gl_guard_path(root_dir: &Path) -> PathBuf {
    root_dir.join(".launcher_gl_guard")
}

fn resolve_title_path(explicit: Option<PathBuf>) -> Result<PathBuf> {
    if let Some(p) = explicit {
        if p.is_file() {
            return Ok(p);
        }
        bail!("specified --title manifest not found: {}", p.display());
    }
    let mut cands = Vec::new();
    for env_key in ["ST_BUNDLE_DIR", "YATMB_BUNDLE_DIR"] {
        if let Some(dir) = std::env::var_os(env_key) {
            cands.push(PathBuf::from(dir).join("title.json"));
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        cands.push(dir.join("title.json"));
    }
    if let Ok(cwd) = std::env::current_dir() {
        cands.push(cwd.join("title.json"));
        cands.push(cwd.join("titles").join("yatmb.json"));
    }
    cands
        .into_iter()
        .find(|p| p.is_file())
        .context("could not find title.json (pass --title <path/to/title.json>)")
}

fn is_dir_writable(dir: &Path) -> bool {
    let probe = dir.join(".st_launcher_write_probe");
    if fs::write(&probe, b"").is_ok() {
        let _ = fs::remove_file(&probe);
        true
    } else {
        false
    }
}

fn resolve_roots(explicit_root: Option<PathBuf>, manifest: &TitleManifest) -> (PathBuf, PathBuf) {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
    let bundle_dir = ["ST_BUNDLE_DIR", "YATMB_BUNDLE_DIR"]
        .into_iter()
        .find_map(|k| std::env::var_os(k).map(PathBuf::from).filter(|p| p.is_dir()))
        .unwrap_or_else(|| exe_dir.clone());

    if let Some(r) = explicit_root {
        let _ = fs::create_dir_all(&r);
        let b = if r.join("title.json").is_file() || r.join("runtime").is_dir() {
            r.clone()
        } else {
            bundle_dir
        };
        return (r, b);
    }

    #[cfg(target_os = "linux")]
    {
        let env_data_key = format!("{}_DATA_DIR", manifest.env_prefix_resolved());
        let env_data = std::env::var_os(&env_data_key)
            .or_else(|| std::env::var_os("ST_DATA_DIR"))
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        if let Some(data_root) = env_data {
            let _ = fs::create_dir_all(&data_root);
            return (data_root, bundle_dir);
        }
        if !is_dir_writable(&bundle_dir) {
            let xdg = std::env::var_os("XDG_DATA_HOME")
                .map(PathBuf::from)
                .or_else(|| {
                    std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local").join("share"))
                })
                .unwrap_or_else(|| PathBuf::from("/tmp"));
            let data_root = xdg.join("SteelTemple").join(&manifest.id);
            let _ = fs::create_dir_all(&data_root);
            return (data_root, bundle_dir);
        }
    }

    let _ = is_dir_writable(&bundle_dir);
    let _ = manifest;
    (bundle_dir.clone(), bundle_dir)
}

fn run_selftest(
    manifest: &TitleManifest,
    manifest_path: &Path,
    root_dir: &Path,
    bundle_dir: &Path,
    expected_override: Option<&Path>,
) -> Result<()> {
    println!(
        "[selftest] Title: {} ({}, id={}, title_id={}, port={})",
        manifest.display_name,
        manifest.short_name,
        manifest.id,
        manifest.title_id,
        manifest.port_version
    );
    manifest.validate_basic()?;
    println!("[selftest] Manifest schema & clean default profile: OK");

    // 1-to-1 module parity check with expected-*.json
    let expected_path = expected_override
        .map(Path::to_path_buf)
        .or_else(|| find_expected_json(manifest, root_dir, bundle_dir))
        .with_context(|| {
            format!(
                "could not locate expected manifest `{}` (pass --expected <path> or --root <repo>)",
                manifest.expected_json
            )
        })?;
    let exp = manifest.verify_expected_parity(&expected_path)?;
    println!(
        "[selftest] Module parity vs {} ({} static modules: {}): OK",
        expected_path.display(),
        manifest.modules.len(),
        manifest.modules.join(", ")
    );
    if let Some(dv) = exp.display_version.as_deref() {
        println!("[selftest] Expected game display_version: {dv}");
    }

    // Supported languages sanity
    let codes: Vec<&str> = manifest
        .supported_languages
        .iter()
        .map(|l| l.code.as_str())
        .collect();
    println!(
        "[selftest] Supported languages ({} entries): {}",
        codes.len(),
        codes.join(", ")
    );

    // Vulkan GPU enumeration smoke check
    let adapters = enumerate_vulkan_adapters();
    if adapters.is_empty() {
        println!("[selftest] Vulkan enumeration: 0 adapters (graceful fallback OK)");
    } else {
        println!(
            "[selftest] Vulkan enumeration: {} adapter(s) -> {}",
            adapters.len(),
            adapters
                .iter()
                .map(|a| a.display_label())
                .collect::<Vec<_>>()
                .join(", ")
        );
    }

    // Clean-install INI round-trip test in temp dir
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let tmp_ini = std::env::temp_dir().join(format!(
        "st_launcher_selftest_{}_{}.ini",
        manifest.short_name, stamp
    ));
    let mut cfg = manifest.clean_defaults();
    let sample_lang = manifest
        .supported_languages
        .get(1)
        .map(|l| l.code.clone())
        .unwrap_or_else(|| "en-US".to_owned());
    cfg.insert("lang".to_owned(), sample_lang.clone());
    cfg.insert("fullscreen".to_owned(), "1".to_owned());
    save_ini_settings(&tmp_ini, &cfg)?;
    let parsed = read_ini_settings(&tmp_ini);
    if parsed.get("lang").map(String::as_str) != Some(sample_lang.as_str()) {
        let _ = fs::remove_file(&tmp_ini);
        bail!("INI round-trip failed for lang={sample_lang}");
    }
    if parsed.get("fullscreen").map(String::as_str) != Some("1") {
        let _ = fs::remove_file(&tmp_ini);
        bail!("INI round-trip failed for fullscreen=1");
    }
    // Now reset lang to "auto" and verify key is omitted cleanly
    let mut reset = BTreeMap::new();
    reset.insert("lang".to_owned(), "auto".to_owned());
    reset.insert("gpu_name".to_owned(), String::new());
    save_ini_settings(&tmp_ini, &reset)?;
    let parsed_auto = read_ini_settings(&tmp_ini);
    let _ = fs::remove_file(&tmp_ini);
    if parsed_auto.contains_key("lang") || parsed_auto.contains_key("gpu_name") {
        bail!("INI auto-reset failed to omit lang/gpu_name");
    }
    println!(
        "[selftest] Clean-install INI round-trip ({} from {}): OK",
        manifest.ini_name,
        manifest_path.display()
    );

    println!("[selftest] ALL CHECKS PASSED");
    Ok(())
}

fn run() -> Result<ExitCode> {
    set_boot_stage(1);
    let cli = Cli::parse();

    if cli.probe_gpus {
        let adapters = enumerate_vulkan_adapters_in_process();
        if let Ok(json) = serde_json::to_string(&adapters) {
            println!("{json}");
        }
        return Ok(ExitCode::SUCCESS);
    }

    set_boot_stage(2);
    let title_path = resolve_title_path(cli.title)?;
    let manifest = TitleManifest::from_file(&title_path)?;
    let (root_dir, bundle_dir) = resolve_roots(cli.root, &manifest);

    #[cfg(windows)]
    crash_guard::install(&root_dir.join("logs").join("launcher.log"));

    if cli.selftest {
        run_selftest(
            &manifest,
            &title_path,
            &root_dir,
            &bundle_dir,
            cli.expected.as_deref(),
        )?;
        return Ok(ExitCode::SUCCESS);
    }

    if cli.prepare {
        let game = cli.game.as_deref().filter(|g| !g.as_os_str().is_empty());
        return Ok(ExitCode::from(run_prepare_headless(
            &manifest,
            &root_dir,
            &bundle_dir,
            game,
        )));
    }

    updater::cleanup_old_update_artifacts(&root_dir);

    set_boot_stage(3);
    let mut search_roots = vec![root_dir.clone(), bundle_dir.clone()];
    if let Some(mp) = title_path.parent() {
        search_roots.push(mp.to_path_buf());
        if let Some(p2) = mp.parent() {
            search_roots.push(p2.to_path_buf());
        }
    }

    let mut viewport = egui::ViewportBuilder::default()
        .with_app_id(format!("{}-launcher", manifest.id))
        .with_title(format!(
            "SteelTemple  ·  {} v{}",
            manifest.display_name, manifest.port_version
        ))
        .with_inner_size([1060.0, 700.0])
        .with_min_inner_size([860.0, 580.0]);
    if let Some(icon) = load_window_icon(&manifest, &search_roots) {
        viewport = viewport.with_icon(std::sync::Arc::new(icon));
    }

    let guard = gl_guard_path(&root_dir);
    let prior_gl_crash = guard.is_file();
    let force_sw = cli.software
        || std::env::var("ST_LAUNCHER_SW_GL")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));

    if prior_gl_crash {
        let _ = fs::create_dir_all(root_dir.join("logs"));
        let _ = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(root_dir.join("logs").join("launcher.log"))
            .and_then(|mut f| {
                use std::io::Write as _;
                writeln!(
                    f,
                    "[st-launcher] Previous launch did not complete OpenGL init; retrying in safe OpenGL mode (vsync=off, msaa=0)."
                )
            });
    }

    let mut options = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };
    if prior_gl_crash {
        options.vsync = false;
        options.multisampling = 0;
    }
    if force_sw {
        options.hardware_acceleration = eframe::HardwareAcceleration::Off;
    }

    let _ = fs::write(&guard, b"init\n");
    set_boot_stage(4);

    let cfg = LauncherConfig {
        manifest,
        manifest_path: title_path,
        root_dir: root_dir.clone(),
        bundle_dir,
        initial_tab: Tab::from_str_opt(&cli.tab),
        screenshot_out: cli.screenshot,
    };

    let res = eframe::run_native(
        "SteelTemple Launcher",
        options,
        Box::new(move |_cc| {
            set_boot_stage(5);
            Ok(Box::new(LauncherApp::new(cfg)))
        }),
    )
    .map_err(|e| anyhow::anyhow!("eframe error: {e}"));

    set_boot_stage(7);
    let _ = fs::remove_file(&guard);
    res?;

    Ok(ExitCode::SUCCESS)
}

#[cfg(windows)]
fn attach_parent_console_if_cli() {
    let wants_console = std::env::args().skip(1).any(|a| {
        matches!(
            a.as_str(),
            "--selftest" | "--prepare" | "--help" | "-h" | "--version" | "-V"
        )
    });
    if !wants_console {
        return;
    }
    const STD_OUTPUT_HANDLE: u32 = (-11i32) as u32;
    const ATTACH_PARENT_PROCESS: u32 = u32::MAX;
    unsafe extern "system" {
        fn GetStdHandle(n_std_handle: u32) -> isize;
        fn GetFileType(h_file: isize) -> u32;
        fn AttachConsole(dw_process_id: u32) -> i32;
    }
    unsafe {
        let h = GetStdHandle(STD_OUTPUT_HANDLE);
        // Only attach if stdout is not already redirected to a pipe or file
        if h == 0 || h == -1 || GetFileType(h) == 0 {
            let _ = AttachConsole(ATTACH_PARENT_PROCESS);
        }
    }
}

fn main() -> ExitCode {
    #[cfg(windows)]
    {
        attach_parent_console_if_cli();
        if let Ok(exe) = std::env::current_exe()
            && let Some(dir) = exe.parent()
        {
            crash_guard::install(&dir.join("logs").join("launcher.log"));
        }
    }

    match run() {
        Ok(code) => code,
        Err(err) => {
            eprintln!("error: {err:#}");
            ExitCode::FAILURE
        }
    }
}

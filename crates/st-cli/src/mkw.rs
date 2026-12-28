//! Pure-Rust Mario Kart World (`MKW-THWOMP`) build & offline shader translation pipeline.
//!
//! Replaces MKW's legacy Python `recomp/gen.py`, `tools/prepare/gamecode.py`,
//! `tools/shaders/extract.py`, `sm86/spec/spec.py` (`nvdisasm` download),
//! `sm86/translate/` (Python GLSL), `glslc`, and Zig with 100% native Rust + bundled LLVM/Ninja.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use st_lifter::{LiftConfig, Nso, run_lift};
use st_romfs::Nup;
use st_shaders::containers::nintendo::{decompress_zstd, parse_sarc};
use st_sm86::ampere::bridge::{GfxStage, Nvn2LowerConfig, lower_nvn2_shader};
use st_sm86_spirv::compile_shader;
use st_sm86_spirv::emit::emit_mesh_cs_vs_spirv;
use st_sm86_spirv::protocol::JobConfig;

const MESH_CS_VS_KEY: &str = "6d6b772d6d6573682d63732d76732d316d6b772d6d6573682d63732d76732d31";

const CONTROL_MAGIC: [u8; 4] = [0x34, 0x12, 0x76, 0x98];
const CONTROL_SIZE: usize = 0xD8;
const SPH_SIZE: usize = 0x80;
const NOP_LOW16: u16 = 0x7918;
const CODE_SIZE_AT: usize = 0x44;
const SHADER_DIRS: &[&str] = &["Effect", "Layout", "Lib"];

#[derive(Debug, Clone, Copy)]
pub struct MkwVersion {
    pub name: &'static str,
    pub number: u32,
    pub main_build_id: &'static str,
    pub modules: &'static [&'static str],
    pub patches_filename: &'static str,
}

pub const MKW_VERSIONS: &[MkwVersion] = &[
    MkwVersion {
        name: "1.0.0",
        number: 100,
        main_build_id: "9e244438c3d8ef1c",
        modules: &["main", "subsdk0", "sdk"],
        patches_filename: "patches-mkw.txt",
    },
    MkwVersion {
        name: "1.8.0",
        number: 180,
        main_build_id: "d00e4f399e411d06",
        modules: &["main", "subsdk0", "subsdk1", "sdk"],
        patches_filename: "patches-mkw-180.txt",
    },
];

pub fn detect_mkw_version(exefs: &Path) -> Result<MkwVersion> {
    let main_path = exefs.join("main");
    let data = fs::read(&main_path)
        .with_context(|| format!("failed to read {}", main_path.display()))?;
    if data.len() < 0x48 || &data[0..4] != b"NSO0" {
        bail!("{} is not a decrypted NSO0 binary", main_path.display());
    }
    let id = hex::encode(&data[0x40..0x48]);
    for &v in MKW_VERSIONS {
        if v.main_build_id == id {
            return Ok(v);
        }
    }
    bail!(
        "exefs/main build id {id} is not a supported Mario Kart World version (expected 1.0.0 or 1.8.0)"
    );
}

#[derive(Debug, Clone)]
pub struct MkwBuildConfig {
    pub exefs_dir: PathBuf,
    pub out_dir: PathBuf,
    pub work_dir: PathBuf,
    pub runtime_headers_dir: PathBuf, // directory containing cpu/ and core/boot/gamelib.h (or flat headers)
    pub patches_dir: PathBuf,         // directory containing patches-mkw.txt & patches-mkw-180.txt (or exact file)
    pub import_lib: PathBuf,          // libmkw.dll.a
    pub game_id: String,              // RT_GAME_ID (e.g. from mkwgame.id beside mkw.exe)
    pub toolchain_dir: PathBuf,       // llvm/ directory with bin/clang.exe
    pub ninja: PathBuf,
    pub mods_dir: Option<PathBuf>,
    pub jobs: usize,
    pub progress: bool,
}

#[derive(Debug, Deserialize)]
struct LayoutEntry {
    name: String,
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

fn sha256_file_hex(path: &Path) -> Result<String> {
    let data = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let mut h = Sha256::new();
    h.update(&data);
    Ok(hex::encode(h.finalize()))
}

fn collect_header_dirs(root: &Path) -> Vec<PathBuf> {
    let mut dirs = std::collections::BTreeSet::new();
    fn walk(dir: &Path, out: &mut std::collections::BTreeSet<PathBuf>) {
        if let Ok(rd) = fs::read_dir(dir) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.is_dir() {
                    walk(&p, out);
                } else if p.extension().and_then(|s| s.to_str()) == Some("h")
                    && let Some(parent) = p.parent()
                {
                    out.insert(parent.to_path_buf());
                }
            }
        }
    }
    walk(root, &mut dirs);
    dirs.into_iter().collect()
}

fn generate_modules_c(
    gen_dir: &Path,
    exefs_dir: &Path,
    version_num: u32,
) -> Result<String> {
    let layout_text = fs::read_to_string(gen_dir.join("layout.json"))
        .with_context(|| format!("read {}", gen_dir.join("layout.json").display()))?;
    let layout: Vec<LayoutEntry> = serde_json::from_str(&layout_text)?;

    let mut out = String::with_capacity(4096);
    writeln!(
        out,
        "// Game code tables written by st-recomp mkw-build; do not edit."
    )?;
    writeln!(out, "#include \"gamelib.h\"")?;
    writeln!(out, "#include \"layout.h\"")?;
    writeln!(out, "#if __has_include(\"patches.h\")")?;
    writeln!(out, "#include \"patches.h\"")?;
    writeln!(out, "#endif\n")?;

    for m in &layout {
        writeln!(out, "extern const uint64_t {}_fn_addrs[];", m.name)?;
        writeln!(out, "extern const GuestFn {}_fn_ptrs[];", m.name)?;
        writeln!(out, "extern const uint64_t {}_fn_count;", m.name)?;
    }

    writeln!(out, "\nstatic const RtGameModule modules[] = {{")?;
    for m in &layout {
        let u = m.name.to_uppercase();
        writeln!(
            out,
            "    {{\"{name}\", MOD_{u}_BASE, MOD_{u}_SIZE, {name}_fn_addrs, {name}_fn_ptrs, &{name}_fn_count}},",
            name = m.name,
            u = u,
        )?;
    }
    writeln!(out, "}};\n")?;

    let mut exefs_files: Vec<PathBuf> = fs::read_dir(exefs_dir)?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| {
            p.is_file()
                && !p
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .starts_with('.')
        })
        .collect();
    exefs_files.sort_by(|a, b| a.file_name().cmp(&b.file_name()));

    writeln!(out, "static const RtFileHash exefs_sha256[] = {{")?;
    for p in &exefs_files {
        let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let hash = sha256_file_hex(p)?;
        writeln!(out, "    {{\"{fname}\", \"{hash}\"}},")?;
    }
    writeln!(out, "}};\n")?;

    out.push_str(
        r#"#ifdef RT_PATCH_COUNT
static const RtPatchSet patch_sets[] = {
#define X(i, n, e, d) {#n, e, d},
    RT_PATCH_SETS(X)
#undef X
};
#else
#define RT_PATCH_COUNT 0
#define RT_PATCH_PAGE 0
static const RtPatchSet *const patch_sets = 0;
#endif
#if defined(RT_IMAGE_PATCH_COUNT) && RT_IMAGE_PATCH_COUNT
static const RtImagePatch image_patches[] = {
#define X(m, off, b, n) {m, off, (const uint8_t *)b, n},
    RT_IMAGE_PATCHES(X)
#undef X
};
#else
#undef RT_IMAGE_PATCH_COUNT
#define RT_IMAGE_PATCH_COUNT 0
static const RtImagePatch *const image_patches = 0;
#endif

volatile int g_fnprof;
uint8_t rt_patch_on[RT_MAX_PATCH_SETS];

"#,
    );

    writeln!(
        out,
        "static const RtGame game = {{RT_GAME_ABI, RT_GAME_ID, modules, sizeof modules / sizeof *modules,"
    )?;
    writeln!(
        out,
        "                            exefs_sha256, sizeof exefs_sha256 / sizeof *exefs_sha256, patch_sets,"
    )?;
    writeln!(
        out,
        "                            RT_PATCH_COUNT, RT_PATCH_PAGE, {version_num}, &g_fnprof, rt_patch_on,"
    )?;
    writeln!(
        out,
        "                            image_patches, RT_IMAGE_PATCH_COUNT}};\n"
    )?;
    writeln!(
        out,
        "RT_GAME_EXPORT const RtGame *mkwgame_tables(void) {{ return &game; }}"
    )?;
    Ok(out)
}

pub fn run_mkw_build(cfg: &MkwBuildConfig) -> Result<()> {
    let t0 = Instant::now();
    let ver = detect_mkw_version(&cfg.exefs_dir)?;
    println!(
        "MKW build: detected Mario Kart World {} (version={}, build_id={}, modules={})",
        ver.name,
        ver.number,
        ver.main_build_id,
        ver.modules.join(",")
    );

    let patches_path = if cfg.patches_dir.is_file() {
        cfg.patches_dir.clone()
    } else {
        cfg.patches_dir.join(ver.patches_filename)
    };
    if !patches_path.is_file() {
        bail!("MKW patches file not found: {}", patches_path.display());
    }
    if !cfg.import_lib.is_file() {
        bail!("libmkw.dll.a not found: {}", cfg.import_lib.display());
    }
    let exe_sfx = if cfg!(windows) { ".exe" } else { "" };
    let clang = cfg.toolchain_dir.join("bin").join(format!("clang{exe_sfx}"));
    if !clang.is_file() {
        bail!("clang not found at {}", clang.display());
    }
    if !cfg.ninja.is_file() {
        bail!("ninja not found at {}", cfg.ninja.display());
    }

    let gen_dir = cfg.work_dir.join("generated");
    let obj_dir = cfg.work_dir.join("obj");
    fs::create_dir_all(&gen_dir)?;
    fs::create_dir_all(&obj_dir)?;
    fs::create_dir_all(&cfg.out_dir)?;

    // 1. Pure-Rust ARM64 -> C lift
    let mut lift_cfg = LiftConfig::new(&cfg.exefs_dir, &gen_dir);
    lift_cfg.modules = Some(ver.modules.iter().map(|s| s.to_string()).collect());
    lift_cfg.patches = Some(patches_path);
    lift_cfg.mods_dir = cfg.mods_dir.clone();
    if cfg.jobs > 0 {
        lift_cfg.jobs = Some(cfg.jobs);
    }
    let lift_rep = run_lift(&lift_cfg)?;
    let total_fns: usize = lift_rep.modules.iter().map(|m| m.emit_stats.functions).sum();
    let total_unsup: usize = lift_rep
        .modules
        .iter()
        .map(|m| m.emit_stats.unsupported)
        .sum();
    if total_unsup > 0 {
        bail!("MKW lift reported {total_unsup} unsupported instructions");
    }
    println!(
        "MKW lift: {} modules, {} functions in {:.2}s",
        lift_rep.modules.len(),
        total_fns,
        lift_rep.total_s
    );

    // 2. Write modules.c
    let modules_c = obj_dir.join("modules.c");
    let modules_src = generate_modules_c(&gen_dir, &cfg.exefs_dir, ver.number)?;
    write_if_changed(&modules_c, &modules_src)?;

    // 3. Collect all generated .c files (sorted largest first so heavy chunks start early)
    let layout: Vec<LayoutEntry> =
        serde_json::from_str(&fs::read_to_string(gen_dir.join("layout.json"))?)?;
    let mut c_files: Vec<(String, PathBuf, u64)> = Vec::new();
    for m in &layout {
        let mdir = gen_dir.join(&m.name);
        if let Ok(rd) = fs::read_dir(&mdir) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.extension().and_then(|s| s.to_str()) == Some("c") {
                    let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("chunk");
                    let sz = p.metadata().map(|x| x.len()).unwrap_or(0);
                    c_files.push((format!("{}_{}.o", m.name, stem), p, sz));
                }
            }
        }
    }
    c_files.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));

    // 4. Generate build.ninja
    let cpu_inc = if cfg.runtime_headers_dir.join("cpu").is_dir() {
        cfg.runtime_headers_dir.join("cpu")
    } else {
        cfg.runtime_headers_dir.clone()
    };
    let all_inc_dirs = collect_header_dirs(&cfg.runtime_headers_dir);
    let mut mod_inc_flags = String::new();
    for d in &all_inc_dirs {
        let _ = write!(mod_inc_flags, " -I{}", quote_arg(d));
    }
    let _ = write!(mod_inc_flags, " -I{}", quote_arg(&gen_dir));

    let dll_part = cfg.out_dir.join("mkwgame.dll.part");
    let dll_final = cfg.out_dir.join("mkwgame.dll");
    let rsp_file = obj_dir.join("link.rsp");
    let ninja_file = cfg.work_dir.join("build.ninja");

    let march = crate::build::host_x86_march();
    eprintln!("st-recomp mkw-build: CPU ISA target = -march={march} (set ST_CPU_ARCH=v2|v3 to override)");
    let mut ninja = String::with_capacity(64 * 1024);
    writeln!(ninja, "ninja_required_version = 1.5")?;
    writeln!(ninja, "cc = {}", quote_arg(&clang))?;
    writeln!(
        ninja,
        "gen_flags = -std=gnu11 -O1 -fno-strict-aliasing -Wno-return-type -Wno-unused-label -fvisibility=hidden -march={march} -I{}",
        quote_arg(&cpu_inc)
    )?;
    writeln!(
        ninja,
        "mod_flags = -std=gnu11 -O1 -fno-strict-aliasing -Wno-return-type -Wno-unused-label -fvisibility=hidden -march={march} -DRT_GAME_ID=\\\"{}\\\"{}",
        cfg.game_id.trim(),
        mod_inc_flags
    )?;
    writeln!(ninja, "\nrule cc_gen")?;
    writeln!(ninja, "  command = $cc $gen_flags -c $in -o $out")?;
    writeln!(ninja, "  description = CC $out\n")?;

    writeln!(ninja, "rule cc_mod")?;
    writeln!(ninja, "  command = $cc $mod_flags -c $in -o $out")?;
    writeln!(ninja, "  description = CC $out\n")?;

    writeln!(ninja, "rule link_dll")?;
    writeln!(
        ninja,
        "  command = $cc -shared -fuse-ld=lld -o $out @{} {}",
        quote_arg(&rsp_file),
        quote_arg(&cfg.import_lib)
    )?;
    writeln!(ninja, "  rspfile = {}", ninja_escape(&rsp_file))?;
    writeln!(ninja, "  rspfile_content = $in")?;
    writeln!(ninja, "  description = LINK $out\n")?;

    let mut objs: Vec<PathBuf> = Vec::with_capacity(c_files.len() + 1);
    for (obj_name, src, _) in &c_files {
        let o = obj_dir.join(obj_name);
        writeln!(
            ninja,
            "build {}: cc_gen {}",
            ninja_escape(&o),
            ninja_escape(src)
        )?;
        objs.push(o);
    }
    let mod_o = obj_dir.join("modules.o");
    writeln!(
        ninja,
        "build {}: cc_mod {}",
        ninja_escape(&mod_o),
        ninja_escape(&modules_c)
    )?;
    objs.push(mod_o);

    write!(ninja, "\nbuild {}: link_dll", ninja_escape(&dll_part))?;
    for o in &objs {
        write!(ninja, " {}", ninja_escape(o))?;
    }
    writeln!(ninja, "\ndefault {}", ninja_escape(&dll_part))?;

    write_if_changed(&ninja_file, &ninja)?;

    // 5. Run Ninja
    let jobs = if cfg.jobs > 0 {
        cfg.jobs
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8)
            .min(16)
    };
    println!(
        "MKW compile & link: running Ninja ({} objects, -j {})...",
        objs.len(),
        jobs
    );
    let mut cmd = Command::new(&cfg.ninja);
    cmd.args(["-f", &posix(&ninja_file), "-j", &jobs.to_string()]);
    if cfg.progress {
        // Let ninja print compact progress
        cmd.env("NINJA_STATUS", "[%f/%t] ");
    }
    let status = cmd
        .status()
        .with_context(|| format!("failed to launch {}", cfg.ninja.display()))?;
    if !status.success() {
        bail!("ninja build failed with exit code {:?}", status.code());
    }

    if !dll_part.is_file() {
        bail!("linker succeeded but {} missing", dll_part.display());
    }
    if dll_final.exists() {
        let _ = fs::remove_file(&dll_final);
    }
    fs::rename(&dll_part, &dll_final).with_context(|| {
        format!(
            "rename {} -> {}",
            dll_part.display(),
            dll_final.display()
        )
    })?;
    fs::write(cfg.out_dir.join("mkwgame.id"), cfg.game_id.trim())?;

    let dll_mb = fs::metadata(&dll_final)?.len() as f64 / (1024.0 * 1024.0);
    println!(
        "MKW build complete: {} ({:.1} MiB, RT_GAME_ID={}) in {:.1}s",
        dll_final.display(),
        dll_mb,
        cfg.game_id.trim(),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

// ============================================================================
// Pure-Rust MKW Offline Shader Extractor & SM86 -> SPIR-V Compiler
// ============================================================================

#[derive(Debug, Clone)]
pub struct MkwShadersConfig {
    pub romfs: PathBuf, // loose romfs/ directory OR .nup archive
    pub exefs: PathBuf, // exefs/ directory
    pub out_dir: PathBuf,
    pub everything: bool,
    pub jobs: usize,
    pub progress: bool,
    pub dump_raw_dir: Option<PathBuf>,
}

#[derive(Debug, Clone)]
struct ExtractedStage {
    key_hex: String, // sha256(ctl[0..0xd8] + trimmed_code) matching nvn2_program_key
    stage: &'static str,
    ctl: [u8; CONTROL_SIZE],
    raw_code: Vec<u8>,     // full code blob (preserving c1 tail for lower_nvn2_shader)
    trimmed_code: Vec<u8>, // exact trimmed code matching nvn2_program_key
    source: String,
}

#[inline]
fn u16_le(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}
#[inline]
fn u32_le(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
#[inline]
fn i32_le(b: &[u8], o: usize) -> i32 {
    i32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
#[inline]
fn u64_le(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes([
        b[o],
        b[o + 1],
        b[o + 2],
        b[o + 3],
        b[o + 4],
        b[o + 5],
        b[o + 6],
        b[o + 7],
    ])
}

fn sph_stage(code: &[u8]) -> Option<&'static str> {
    if code.len() < 4 {
        return None;
    }
    let w = u32_le(code, 0);
    let kind = w & 0x1F;
    let ver = (w >> 5) & 0x1F;
    if (kind != 1 && kind != 2) || ver != 4 {
        return None;
    }
    match (w >> 10) & 0xF {
        1 => Some("vs"),
        2 => Some("tcs"),
        3 => Some("tes?"),
        4 => Some("gs"),
        5 => Some("ps"),
        _ => None,
    }
}

fn trim_code<'a>(code: &'a [u8], stage: &str) -> &'a [u8] {
    let start = if stage == "cs" { 0 } else { SPH_SIZE };
    let mut at = start;
    while at + 16 <= code.len() {
        let word = &code[at..at + 16];
        if word.iter().all(|&b| b == 0) {
            return &code[..at];
        }
        let after_nop = at > start && u16_le(code, at - 16) == NOP_LOW16;
        if after_nop && sph_stage(word).is_some() {
            return &code[..at];
        }
        at += 16;
    }
    code
}

fn find_bytes(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if needle.is_empty() || from + needle.len() > haystack.len() {
        return None;
    }
    let first = needle[0];
    let mut i = from;
    let end = haystack.len() - needle.len() + 1;
    while i < end {
        if haystack[i] == first && &haystack[i..i + needle.len()] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

enum RawContainer {
    Bnsh(String, Vec<u8>),
    Bahs(String, Vec<u8>),
    Ndsr(String, Vec<u8>),
}

fn extract_containers(name: &str, data: &[u8], depth: usize, out: &mut Vec<RawContainer>) {
    if data.len() < 8 {
        return;
    }
    if data[..4] == [0x28, 0xB5, 0x2F, 0xFD] {
        if let Ok(dec) = decompress_zstd(data, None) {
            extract_containers(name, &dec, depth, out);
        }
        return;
    }
    if &data[..4] == b"SARC" && depth < 4 {
        if let Ok(members) = parse_sarc(data)
            && !members.is_empty()
        {
            for (mname, mbytes) in members {
                let sub = format!("{name}/{mname}");
                extract_containers(&sub, mbytes, depth + 1, out);
            }
            return;
        }
    }
    let mut pos = 0usize;
    while let Some(hit) = find_bytes(data, b"BNSH\0\0\0\0", pos) {
        let size = if hit + 32 <= data.len() {
            u32_le(data, hit + 28) as usize
        } else {
            0
        };
        if size > 0x64
            && hit + size <= data.len()
            && &data[hit + 0x60..hit + 0x64] == b"grsc"
        {
            out.push(RawContainer::Bnsh(
                format!("{name}@{hit:#x}"),
                data[hit..hit + size].to_vec(),
            ));
        }
        pos = hit + 8;
    }
    if &data[..4] == b"BAHS" || (data.len() >= 16 && find_bytes(&data[..16], b"BAHS", 0).is_some()) {
        out.push(RawContainer::Bahs(name.to_string(), data.to_vec()));
    } else if &data[..4] == b"NDSR" {
        out.push(RawContainer::Ndsr(name.to_string(), data.to_vec()));
    }
}

fn extract_bnsh_stages(name: &str, bnsh: &[u8], out: &mut Vec<ExtractedStage>) {
    if bnsh.len() < 136 || &bnsh[..4] != b"BNSH" || &bnsh[12..14] != b"\xff\xfe" || &bnsh[0x60..0x64] != b"grsc" {
        return;
    }
    let file_size = (u32_le(bnsh, 28) as usize).min(bnsh.len());
    let bnsh = &bnsh[..file_size];
    let count = u32_le(bnsh, 124) as usize;
    let variations = u64_le(bnsh, 128) as usize;
    const SLOT_STAGES: [(usize, &str); 6] = [
        (0x08, "vs"),
        (0x10, "tcs"),
        (0x18, "tes"),
        (0x20, "gs"),
        (0x28, "ps"),
        (0x30, "cs"),
    ];
    for i in 0..count {
        let voff = variations + i * 64 + 16;
        if voff + 8 > bnsh.len() {
            break;
        }
        let program = u64_le(bnsh, voff) as usize;
        for (rel, slot_stage) in SLOT_STAGES {
            if program + rel + 8 > bnsh.len() {
                continue;
            }
            let rec = u64_le(bnsh, program + rel) as usize;
            if rec == 0 || rec + 32 > bnsh.len() {
                continue;
            }
            let ctl_off = u64_le(bnsh, rec + 8) as usize;
            let code_off = u64_le(bnsh, rec + 16) as usize;
            let code_size = u32_le(bnsh, rec + 24) as usize;
            let ctl_size = u32_le(bnsh, rec + 28) as usize;
            if ctl_size < CONTROL_SIZE
                || ctl_off + CONTROL_SIZE > bnsh.len()
                || code_off + code_size > bnsh.len()
            {
                continue;
            }
            let ctl_slice = &bnsh[ctl_off..ctl_off + CONTROL_SIZE];
            if ctl_slice[..4] != CONTROL_MAGIC {
                continue;
            }
            let raw_code = &bnsh[code_off..code_off + code_size];
            push_extracted(name, Some(slot_stage), ctl_slice, raw_code, out);
        }
    }
}

fn extract_bahs_stages(name: &str, data: &[u8], out: &mut Vec<ExtractedStage>) {
    if data.len() < 32 {
        return;
    }
    let start = u32_le(data, 20) as usize;
    let pool_size = u32_le(data, 24) as usize;
    let pool = u32_le(data, 28) as usize;
    if start >= pool || pool + pool_size > data.len() {
        return;
    }
    let size_word = (CONTROL_SIZE as u32).to_le_bytes();
    let mut found: BTreeMap<usize, [u8; CONTROL_SIZE]> = BTreeMap::new();
    let mut at = start;
    while let Some(hit) = find_bytes(&data[..pool], &size_word, at) {
        at = hit + 4;
        if hit < start + 8 || (hit - 8) % 4 != 0 {
            continue;
        }
        let rec = hit - 8;
        if rec + 16 > pool {
            continue;
        }
        let code_off = u64_le(data, rec) as usize;
        let ctl_rel = i32_le(data, rec + 12) as isize;
        let ctl_at = (rec as isize + ctl_rel) as usize;
        if ctl_at < start || ctl_at + CONTROL_SIZE > pool || code_off >= pool_size {
            continue;
        }
        let ctl_slice = &data[ctl_at..ctl_at + CONTROL_SIZE];
        if ctl_slice[..4] == CONTROL_MAGIC {
            found.entry(code_off).or_insert_with(|| {
                let mut arr = [0u8; CONTROL_SIZE];
                arr.copy_from_slice(ctl_slice);
                arr
            });
        }
    }
    for (code_off, ctl) in found {
        let size = u32_le(&ctl, CODE_SIZE_AT) as usize;
        if code_off + size <= pool_size {
            let raw_code = &data[pool + code_off..pool + code_off + size];
            push_extracted(name, None, &ctl, raw_code, out);
        }
    }
}

fn extract_ndsr_stages(name: &str, data: &[u8], out: &mut Vec<ExtractedStage>) {
    let mut controls = Vec::new();
    let mut at = 0usize;
    while let Some(hit) = find_bytes(data, &CONTROL_MAGIC, at) {
        controls.push(hit);
        at = hit + 4;
    }
    let Some(&first_ctl) = controls.first() else {
        return;
    };
    for ctl_at in controls {
        if ctl_at + CONTROL_SIZE > data.len() || first_ctl <= 0x10 {
            continue;
        }
        let needle = (ctl_at as u32).to_le_bytes();
        if let Some(rec) = find_bytes(&data[..first_ctl], &needle, 0x10)
            && rec % 4 == 0
            && rec + 12 <= first_ctl
        {
            let code_off = u32_le(data, rec + 8) as usize;
            let ctl_slice = &data[ctl_at..ctl_at + CONTROL_SIZE];
            let size = u32_le(ctl_slice, CODE_SIZE_AT) as usize;
            if code_off + size <= data.len() {
                let raw_code = &data[code_off..code_off + size];
                push_extracted(name, None, ctl_slice, raw_code, out);
            }
        }
    }
}

fn push_extracted(
    source: &str,
    slot_stage: Option<&'static str>,
    ctl_slice: &[u8],
    raw_code: &[u8],
    out: &mut Vec<ExtractedStage>,
) {
    let stage = sph_stage(raw_code).or(slot_stage).unwrap_or("cs");
    let trimmed = trim_code(raw_code, stage);
    let mut ctl = [0u8; CONTROL_SIZE];
    ctl.copy_from_slice(&ctl_slice[..CONTROL_SIZE]);

    let mut h = Sha256::new();
    h.update(&ctl);
    h.update(trimmed);
    let key_hex = hex::encode(h.finalize());

    out.push(ExtractedStage {
        key_hex,
        stage,
        ctl,
        raw_code: raw_code.to_vec(),
        trimmed_code: trimmed.to_vec(),
        source: source.to_string(),
    });
}

fn collect_files_recursive(dir: &Path, skip_shader: bool, out: &mut Vec<PathBuf>) {
    if let Ok(rd) = fs::read_dir(dir) {
        for ent in rd.flatten() {
            let p = ent.path();
            if p.is_dir() {
                if skip_shader && p.file_name().and_then(|s| s.to_str()) == Some("Shader") {
                    continue;
                }
                collect_files_recursive(&p, skip_shader, out);
            } else if p.is_file() {
                out.push(p);
            }
        }
    }
}

fn extract_all_mkw_stages(cfg: &MkwShadersConfig) -> Result<Vec<ExtractedStage>> {
    let mut raw_containers: Vec<RawContainer> = Vec::new();

    if cfg.romfs.is_file() {
        // .nup archive source (walks base/update overlayed romfs trees)
        let nup = Nup::open(&cfg.romfs)?;
        let mut selected: BTreeMap<String, usize> = BTreeMap::new();
        for pkg in &nup.packages {
            if pkg.romfs_dir != u32::MAX
                && let Ok(entries) = nup.walk(pkg.romfs_dir)
            {
                for (parts, fidx) in entries {
                    let norm = parts.join("/");
                    let is_shader = norm.starts_with("Shader/")
                        && !norm["Shader/".len()..].contains('/')
                        && norm.ends_with(".zs");
                    let top = norm.split('/').next().unwrap_or("");
                    let want = is_shader || cfg.everything || SHADER_DIRS.contains(&top);
                    if want {
                        selected.insert(norm, fidx);
                    }
                }
            }
        }
        let jobs: Vec<(String, usize)> = selected.into_iter().collect();
        let parts: Vec<Vec<RawContainer>> = jobs
            .par_iter()
            .map(|(name, fidx)| {
                let mut local = Vec::new();
                if let Ok(bytes) = nup.read_file_bytes(*fidx) {
                    extract_containers(name, &bytes, 0, &mut local);
                }
                local
            })
            .collect();
        for p in parts {
            raw_containers.extend(p);
        }
    } else {
        // Loose romfs/ directory
        let mut files: Vec<PathBuf> = Vec::new();
        let shader_dir = cfg.romfs.join("Shader");
        if shader_dir.is_dir()
            && let Ok(rd) = fs::read_dir(&shader_dir)
        {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("zs") {
                    files.push(p);
                }
            }
        }
        if cfg.everything {
            collect_files_recursive(&cfg.romfs, true, &mut files);
        } else {
            for d in SHADER_DIRS {
                let sub = cfg.romfs.join(d);
                if sub.is_dir() {
                    collect_files_recursive(&sub, true, &mut files);
                }
            }
        }
        files.sort();
        let parts: Vec<Vec<RawContainer>> = files
            .par_iter()
            .map(|p| {
                let mut local = Vec::new();
                if let Ok(data) = fs::read(p) {
                    let name = p
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("file");
                    extract_containers(name, &data, 0, &mut local);
                }
                local
            })
            .collect();
        for p in parts {
            raw_containers.extend(p);
        }
    }

    // Also scan ExeFS NSOs (main keeps embedded BNSHs)
    if cfg.exefs.is_dir()
        && let Ok(rd) = fs::read_dir(&cfg.exefs)
    {
        let mut exefs_mods: Vec<PathBuf> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                let n = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                p.is_file() && (n == "main" || n == "sdk" || n.starts_with("subsdk"))
            })
            .collect();
        exefs_mods.sort();
        for p in exefs_mods {
            if let Ok(nso) = Nso::load(&p) {
                let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("nso");
                extract_containers(name, &nso.image, 0, &mut raw_containers);
            }
        }
    }

    // Parse stages from all containers in parallel, then deduplicate by sha256 key
    let extracted_lists: Vec<Vec<ExtractedStage>> = raw_containers
        .par_iter()
        .map(|c| {
            let mut local = Vec::new();
            match c {
                RawContainer::Bnsh(n, d) => extract_bnsh_stages(n, d, &mut local),
                RawContainer::Bahs(n, d) => extract_bahs_stages(n, d, &mut local),
                RawContainer::Ndsr(n, d) => extract_ndsr_stages(n, d, &mut local),
            }
            local
        })
        .collect();

    let mut by_key: HashMap<String, ExtractedStage> = HashMap::new();
    for list in extracted_lists {
        for st in list {
            by_key.entry(st.key_hex.clone()).or_insert(st);
        }
    }
    let mut out: Vec<ExtractedStage> = by_key.into_values().collect();
    out.sort_by(|a, b| b.trimmed_code.len().cmp(&a.trimmed_code.len()).then_with(|| a.key_hex.cmp(&b.key_hex)));
    Ok(out)
}

fn compile_one_mkw_stage(st: &ExtractedStage, out_dir: &Path) -> std::result::Result<&'static str, String> {
    let lowered = lower_nvn2_shader(
        &st.ctl,
        &st.raw_code,
        Nvn2LowerConfig {
            include_separate_samplers: false,
            native_redux: true,
        },
    )
    .map_err(|e| format!("lower: {e}"))?;

    let stage_str = match lowered.stage {
        GfxStage::Vs => "vs",
        GfxStage::Fs => "ps",
        GfxStage::Cs => "cs",
        GfxStage::Gs => "gs",
        GfxStage::Task => "task",
        GfxStage::Mesh => "mesh",
        other => return Err(format!("unsupported_stage:{other:?}")),
    };

    let skip = if lowered.stage == GfxStage::Cs { 0usize } else { 0x30usize };
    if lowered.code.len() <= skip {
        return Err("lowered code shorter than skip".to_string());
    }
    let code_slice = &lowered.code[skip..];

    let mut job = Map::new();
    job.insert("key".into(), Value::String(st.key_hex.clone()));
    job.insert("stage".into(), Value::String(stage_str.to_string()));
    job.insert("c1".into(), Value::String(hex::encode(&lowered.c1)));
    job.insert("mkw_mode".into(), Value::Bool(true));

    if lowered.stage == GfxStage::Cs {
        let c = &lowered.control;
        let lx = u32_le(c, 0x748).max(1);
        let ly = u32_le(c, 0x74c).max(1);
        let lz = u32_le(c, 0x750).max(1);
        job.insert("local".into(), serde_json::json!([lx, ly, lz]));
        if &c[0x860..0x864] == b"DKC1" {
            let shared = u32_le(c, 0x868);
            job.insert("shared".into(), Value::from(shared));
            job.insert("storage_candidates_version".into(), Value::from(1));
            job.insert("c0".into(), serde_json::json!([c[0x864], c[0x865], c[0x866], c[0x867]]));
            job.insert("c0_version".into(), Value::from(2));
            let roots: Vec<u8> = c[0x86c..0x874].to_vec();
            job.insert("c0_roots".into(), serde_json::json!(roots));
        }
    }

    let mut cfg = JobConfig::parse(&job, code_slice).map_err(|e| format!("job: {e}"))?;
    cfg.brx_remap = lowered.brx_remap;
    let compiled = compile_shader(code_slice, &cfg).map_err(|e| format!("compile: {e}"))?;

    fs::write(out_dir.join(format!("{}.spv", st.key_hex)), &compiled.spirv)
        .map_err(|e| format!("write spv: {e}"))?;
    let json_text = serde_json::to_string_pretty(&compiled.res_json)
        .map_err(|e| format!("json: {e}"))?;
    fs::write(out_dir.join(format!("{}.res.json", st.key_hex)), json_text)
        .map_err(|e| format!("write res.json: {e}"))?;

    // Emit compute-shader variant (<key>.cs.spv) for every Task and Mesh stage so AMD GPUs
    // (MKW_MESH_COMPUTE=1 default) and GPUs without VK_EXT_mesh_shader have matching Pure-Rust bindings.
    if matches!(lowered.stage, GfxStage::Task | GfxStage::Mesh) {
        let mut cs_cfg = cfg;
        cs_cfg.mesh_as_compute = true;
        let cs_compiled = compile_shader(code_slice, &cs_cfg)
            .map_err(|e| format!("compile cs variant: {e}"))?;
        fs::write(out_dir.join(format!("{}.cs.spv", st.key_hex)), &cs_compiled.spirv)
            .map_err(|e| format!("write cs.spv: {e}"))?;
    }
    Ok(stage_str)
}

pub fn run_mkw_shaders(cfg: &MkwShadersConfig) -> Result<()> {
    let t0 = Instant::now();
    fs::create_dir_all(&cfg.out_dir)?;

    // Emit fixed mesh-as-compute vertex shader (MESH_CS_VS)
    let mesh_vs_spv = emit_mesh_cs_vs_spirv();
    fs::write(cfg.out_dir.join(format!("{MESH_CS_VS_KEY}.spv")), &mesh_vs_spv)?;
    let mesh_vs_res = serde_json::json!({
        "stage": "vs",
        "cbufs": [],
        "sbufs": [],
        "textures": [],
        "images": [],
        "spec": []
    });
    fs::write(
        cfg.out_dir.join(format!("{MESH_CS_VS_KEY}.res.json")),
        serde_json::to_string_pretty(&mesh_vs_res)?,
    )?;

    let stages = extract_all_mkw_stages(cfg)?;
    let t_extract = t0.elapsed().as_secs_f64();
    let mut stage_counts: BTreeMap<&str, usize> = BTreeMap::new();
    for s in &stages {
        let ctl_st = u16_le(&s.ctl, 0x56);
        let label = match ctl_st {
            6 => "task",
            7 => "mesh",
            _ => s.stage,
        };
        *stage_counts.entry(label).or_insert(0) += 1;
    }
    println!(
        "MKW shaders extracted: {} unique stages ({:?}) in {:.2}s",
        stages.len(),
        stage_counts,
        t_extract
    );

    if let Some(raw_dir) = &cfg.dump_raw_dir {
        fs::create_dir_all(raw_dir)?;
        for s in &stages {
            let ctl_st = u16_le(&s.ctl, 0x56);
            if ctl_st == 6 || ctl_st == 7 {
                fs::write(raw_dir.join(format!("{}.ctl", s.key_hex)), &s.ctl)?;
                fs::write(raw_dir.join(format!("{}.code", s.key_hex)), &s.trimmed_code)?;
            }
        }
    }

    let pool = if cfg.jobs > 0 {
        Some(
            rayon::ThreadPoolBuilder::new()
                .num_threads(cfg.jobs)
                .build()?,
        )
    } else {
        None
    };

    let done = AtomicUsize::new(0);
    let total = stages.len();
    let t_compile = Instant::now();

    let work_fn = || {
        stages
            .par_iter()
            .map(|st| {
                let res = compile_one_mkw_stage(st, &cfg.out_dir);
                if res.is_err()
                    && let Some(raw_dir) = &cfg.dump_raw_dir
                {
                    let _ = fs::create_dir_all(raw_dir);
                    let _ = fs::write(raw_dir.join(format!("{}.ctl", st.key_hex)), &st.ctl);
                    let _ = fs::write(raw_dir.join(format!("{}.code", st.key_hex)), &st.trimmed_code);
                }
                let n = done.fetch_add(1, Ordering::Relaxed) + 1;
                if cfg.progress && (n % 250 == 0 || n == total) {
                    println!("progress {n} {total}");
                    let _ = std::io::stdout().flush();
                }
                (st.key_hex.clone(), st.source.clone(), res)
            })
            .collect::<Vec<_>>()
    };

    let results = match &pool {
        Some(p) => p.install(work_fn),
        None => work_fn(),
    };

    let mut ok_by_stage: BTreeMap<&str, usize> = BTreeMap::new();
    let mut failed_by_reason: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut ok_total = 0usize;
    let mut fail_total = 0usize;
    for (key, _src, res) in results {
        match res {
            Ok(st) => {
                ok_total += 1;
                *ok_by_stage.entry(st).or_insert(0) += 1;
            }
            Err(why) => {
                fail_total += 1;
                failed_by_reason.entry(why).or_default().push(key);
            }
        }
    }

    let mut tsv = String::new();
    let mut sorted_fails: Vec<(String, Vec<String>)> = failed_by_reason.into_iter().collect();
    sorted_fails.sort_by(|a, b| b.1.len().cmp(&a.1.len()));
    for (why, keys) in &sorted_fails {
        let _ = writeln!(tsv, "{why}\t{}", keys.join(" "));
    }
    fs::write(cfg.out_dir.join("failed.tsv"), tsv)?;

    let compile_s = t_compile.elapsed().as_secs_f64();
    println!(
        "MKW shaders compiled: {ok_total}/{total} ok ({:.1}%), {fail_total} failed ({:?}) in {:.2}s ({:.0} shaders/s; total {:.2}s)",
        100.0 * ok_total as f64 / total.max(1) as f64,
        ok_by_stage,
        compile_s,
        ok_total as f64 / compile_s.max(0.001),
        t0.elapsed().as_secs_f64()
    );
    for (why, keys) in sorted_fails.iter().take(20) {
        println!("  {:>5}  {why}", keys.len());
    }
    if ok_total == 0 || fail_total > 0 {
        bail!("MKW shader compilation failed ({fail_total}/{total} stages failed)");
    }
    let pack = st_shaders::pack_shader_cache(&cfg.out_dir, false)?;
    println!(
        "MKW shader pack: {} ({} entries, {:.1} MiB, {} loose files folded in {} ms)",
        pack.pack_path.display(),
        pack.total_entries,
        pack.pack_bytes as f64 / (1024.0 * 1024.0),
        pack.folded_loose_files,
        pack.elapsed_ms,
    );
    Ok(())
}

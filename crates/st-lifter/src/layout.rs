//! Guest address layout of loaded modules (static NSOs and dynamic NROs), parity with `recomp/layout.py`.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use crate::nso::Nso;

pub const FIRST_BASE: u64 = 0x70_0000_0000;
pub const ALIGN: u64 = 0x20_0000;
pub const NRO_ALIGN: u64 = 0x1_0000;
pub const ADDRESS_LIMIT: u64 = 1u64 << 39;

pub const ORDER: [&str; 12] = [
    "main", "subsdk0", "subsdk1", "subsdk2", "subsdk3", "subsdk4", "subsdk5", "subsdk6", "subsdk7",
    "subsdk8", "subsdk9", "sdk",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModuleLayout {
    pub name: String,
    pub base: u64,
    pub size: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NroLayout {
    pub name: String,
    pub base: u64,
    pub size: u64,
    pub build_id: String,
    pub path: PathBuf,
}

#[inline]
pub const fn align_up(v: u64, a: u64) -> u64 {
    (v + a - 1) & !(a - 1)
}

/// Compute `[(name, base, size)]` for all static modules present in `exefs`, in Horizon load order.
pub fn layout(exefs: &Path) -> Result<Vec<ModuleLayout>> {
    layout_filtered(exefs, None)
}

/// Compute `[(name, base, size)]` for static modules present in `exefs`, optionally filtered to `only`
/// (so unused GPU/CUDA/TensorRT subsdks can be omitted from the guest address window).
pub fn layout_filtered(exefs: &Path, only: Option<&[String]>) -> Result<Vec<ModuleLayout>> {
    let filter: Option<HashSet<&str>> = only
        .filter(|list| !list.is_empty())
        .map(|list| list.iter().map(|s| s.as_str()).collect());
    let mut out = Vec::new();
    let mut base = FIRST_BASE;
    for name in ORDER {
        if let Some(ref f) = filter
            && !f.contains(name)
        {
            continue;
        }
        let path = exefs.join(name);
        if !path.exists() {
            continue;
        }
        let size = Nso::image_size(&path)?;
        out.push(ModuleLayout {
            name: name.to_string(),
            base,
            size,
        });
        base = align_up(base + size, ALIGN);
    }
    if base > ADDRESS_LIMIT {
        bail!("modules end at {base:#x}, above 2^39");
    }
    Ok(out)
}

/// Compute `[(name, base, size, build_id, path)]` for dynamic `.nro` modules under `nro_dir`, placed after static modules.
pub fn layout_nros(
    start_base: u64,
    nro_dir: &Path,
    only: Option<&[String]>,
) -> Result<Vec<NroLayout>> {
    if !nro_dir.is_dir() {
        return Ok(Vec::new());
    }
    let filter: Option<HashSet<&str>> = only
        .filter(|list| !list.is_empty())
        .map(|list| list.iter().map(|s| s.as_str()).collect());
    let mut paths: Vec<PathBuf> = fs::read_dir(nro_dir)
        .with_context(|| format!("read_dir {}", nro_dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("nro"))
        })
        .collect();
    paths.sort();

    let mut out = Vec::new();
    let mut base = align_up(start_base, ALIGN);
    for path in paths {
        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .ok_or_else(|| anyhow::anyhow!("invalid NRO filename: {}", path.display()))?
            .to_string();
        if let Some(ref f) = filter
            && !f.contains(name.as_str())
        {
            continue;
        }
        let (size, build_id, is_nro) = Nso::header_info(&path)?;
        if !is_nro {
            bail!("{}: expected NRO0 header", path.display());
        }
        out.push(NroLayout {
            name,
            base,
            size,
            build_id,
            path,
        });
        base = align_up(base + size, NRO_ALIGN);
    }
    if base > ADDRESS_LIMIT {
        bail!("NRO modules end at {base:#x}, above 2^39");
    }
    Ok(out)
}

#[derive(Serialize, Deserialize)]
struct LayoutJsonEntry {
    name: String,
    base: String,
    size: String,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    dynamic: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    build_id: Option<String>,
}

/// Format `layout.json` matching Python's `json.dumps(..., indent=1) + '\n'`.
pub fn format_layout_json(mods: &[ModuleLayout]) -> String {
    format_layout_json_with_nros(mods, &[])
}

pub fn format_layout_json_with_nros(mods: &[ModuleLayout], nros: &[NroLayout]) -> String {
    let total = mods.len() + nros.len();
    let mut out = String::from("[\n");
    let mut idx = 0;
    for m in mods {
        out.push_str(" {\n");
        out.push_str(&format!("  \"name\": \"{}\",\n", m.name));
        out.push_str(&format!("  \"base\": \"{:#x}\",\n", m.base));
        out.push_str(&format!("  \"size\": \"{:#x}\"\n", m.size));
        idx += 1;
        out.push_str(if idx < total { " },\n" } else { " }\n" });
    }
    for n in nros {
        out.push_str(" {\n");
        out.push_str(&format!("  \"name\": \"{}\",\n", n.name));
        out.push_str(&format!("  \"base\": \"{:#x}\",\n", n.base));
        out.push_str(&format!("  \"size\": \"{:#x}\",\n", n.size));
        out.push_str("  \"dynamic\": true,\n");
        out.push_str(&format!("  \"build_id\": \"{}\"\n", n.build_id));
        idx += 1;
        out.push_str(if idx < total { " },\n" } else { " }\n" });
    }
    out.push_str("]\n");
    out
}

/// Format `layout.h` byte-exact with `recomp/layout.py`.
pub fn format_layout_h(mods: &[ModuleLayout]) -> String {
    format_layout_h_with_nros(mods, &[])
}

pub fn format_layout_h_with_nros(mods: &[ModuleLayout], nros: &[NroLayout]) -> String {
    let mut lines: Vec<String> = vec![
        "// Module layout chosen by recomp/layout.py. Generated; do not edit.".to_string(),
        "#pragma once".to_string(),
        String::new(),
    ];
    for m in mods {
        let up = m.name.to_uppercase();
        lines.push(format!("#define MOD_{up}_BASE {:#x}ull", m.base));
        lines.push(format!("#define MOD_{up}_SIZE {:#x}ull", m.size));
    }
    for n in nros {
        let up = n.name.to_uppercase();
        lines.push(format!("#define MOD_{up}_BASE {:#x}ull", n.base));
        lines.push(format!("#define MOD_{up}_SIZE {:#x}ull", n.size));
    }
    lines.push(String::new());
    lines.push(format!("#define MOD_COUNT {}", mods.len()));
    if !nros.is_empty() {
        lines.push(format!("#define NRO_COUNT {}", nros.len()));
    }
    let list = mods
        .iter()
        .map(|m| format!("X({}, {})", m.name, m.name.to_uppercase()))
        .collect::<Vec<_>>()
        .join(" ");
    lines.push(format!("#define MOD_LIST(X) {list}"));
    lines.push(String::new());
    lines.join("\n")
}

/// Write `layout.json` and `layout.h` into `outdir` (only rewriting if changed).
pub fn write(mods: &[ModuleLayout], outdir: &Path) -> Result<()> {
    write_with_nros(mods, &[], outdir)
}

pub fn write_with_nros(mods: &[ModuleLayout], nros: &[NroLayout], outdir: &Path) -> Result<()> {
    fs::create_dir_all(outdir).with_context(|| format!("create {}", outdir.display()))?;
    crate::emit::write_if_changed(
        &outdir.join("layout.json"),
        &format_layout_json_with_nros(mods, nros),
    )?;
    crate::emit::write_if_changed(
        &outdir.join("layout.h"),
        &format_layout_h_with_nros(mods, nros),
    )?;
    Ok(())
}

/// Read `layout.json` back into `Vec<ModuleLayout>`.
pub fn read(outdir: &Path) -> Result<Vec<ModuleLayout>> {
    let p = outdir.join("layout.json");
    let raw = fs::read_to_string(&p).with_context(|| format!("read {}", p.display()))?;
    let entries: Vec<LayoutJsonEntry> =
        serde_json::from_str(&raw).with_context(|| format!("parse {}", p.display()))?;
    let mut out = Vec::with_capacity(entries.len());
    for e in entries {
        if e.dynamic {
            continue;
        }
        let base = u64::from_str_radix(e.base.trim_start_matches("0x"), 16)
            .with_context(|| format!("invalid hex base {}", e.base))?;
        let size = u64::from_str_radix(e.size.trim_start_matches("0x"), 16)
            .with_context(|| format!("invalid hex size {}", e.size))?;
        out.push(ModuleLayout {
            name: e.name,
            base,
            size,
        });
    }
    Ok(out)
}

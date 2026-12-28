//! Unified parallel Switch / Switch 2 RomFS + ExeFS shader scanner and NVN2->Maxwell lowerer.

pub mod nintendo;
pub mod romfs;
pub mod ue5;
pub mod zip_scan;

use crate::containers::nintendo::{NintendoRawShader, decompress_nso, load_zsdic_pack, scan_nintendo_bytes};
use crate::containers::romfs::RomfsSource;
use crate::containers::ue5::{Ue5ShaderHashSet, scan_ue5_iostore, scan_ue5_pak};
use crate::containers::zip_scan::scan_zip_region;
use crate::formats::nvn2::{LoweredShader, Nvn2LowerOptions, Nvn2RawShader, lower_nvn2_to_maxwell};
use crate::formats::totksprg::{GfxStage, ProgramRecord};
use anyhow::{Context, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Options for scanning a RomFS (and optional ExeFS) for Switch / Switch 2 shaders.
#[derive(Debug, Clone)]
pub struct ScanOptions {
    pub romfs: PathBuf,
    /// Optional additional RomFS / AOC / Switch 2 Upgrade Pack directories (e.g. `aoc-1`, `aoc-3`).
    pub extra_romfs: Vec<PathBuf>,
    pub exefs: Option<PathBuf>,
    /// Lowering options for NVN2 Ampere SM86 -> Maxwell SM53.
    pub lower_opts: Nvn2LowerOptions,
    /// When false, skips scanning UE5 IoStore `.ucas` packages (only scans `.pak` GlobalShaderCache).
    pub scan_ue5_iostore: bool,
    /// When true, scans every non-media Nintendo RomFS file (not just known shader dirs).
    pub scan_all_nintendo_files: bool,
}

impl ScanOptions {
    pub fn for_romfs(romfs: impl Into<PathBuf>) -> Self {
        Self {
            romfs: romfs.into(),
            extra_romfs: Vec::new(),
            exefs: None,
            lower_opts: Nvn2LowerOptions::default(),
            scan_ue5_iostore: true,
            scan_all_nintendo_files: false,
        }
    }
}

/// Per-stage counts of unique shaders (`GFX_STAGE_*`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StageCounts {
    pub vs: usize,
    pub tcs: usize,
    pub tes: usize,
    pub gs: usize,
    pub fs: usize,
    pub cs: usize,
}

impl StageCounts {
    pub fn inc(&mut self, stage: GfxStage) {
        match stage {
            GfxStage::Vs => self.vs += 1,
            GfxStage::Tcs => self.tcs += 1,
            GfxStage::Tes => self.tes += 1,
            GfxStage::Gs => self.gs += 1,
            GfxStage::Fs => self.fs += 1,
            GfxStage::Cs => self.cs += 1,
        }
    }

    pub fn total(&self) -> usize {
        self.vs + self.tcs + self.tes + self.gs + self.fs + self.cs
    }
}

/// Summary statistics produced by `scan_shaders`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScanStats {
    pub raw_nvn2_extracted: usize,
    pub raw_nvn2_unique: usize,
    pub nvn2_lowered_ok: usize,
    pub nvn2_lower_failed: usize,
    pub nvn1_direct: usize,
    pub unique_programs: usize,
    pub stages: StageCounts,
    pub containers_scanned: Vec<String>,
    pub lower_failure_groups: BTreeMap<String, usize>,
    pub extract_ms: u64,
    pub lower_ms: u64,
    pub total_ms: u64,
}

/// Output of `scan_shaders`: deduplicated runtime-ready shaders + detailed statistics.
pub struct ScanResult {
    pub shaders: Vec<LoweredShader>,
    pub stats: ScanStats,
}

const NINTENDO_SHADER_DIRS: &[&str] = &[
    "Shader/",
    "Effect/",
    "Layout/",
    "System/",
    "Lib/agl/",
    "Lib/Terrain/",
    "Lib/gsys/",
    "UI/LayoutArchive/",
    "Pack/Bootup",
    "Pack/Title",
    "Pack/Remains",
    "Pack/Dungeon",
    "Pack/Aoc",
    "Lib/NintendoSDK/",
];

fn scan_romfs_source(
    source: &RomfsSource,
    tag: &str,
    opts: &ScanOptions,
    ue5_seen: &Ue5ShaderHashSet,
    raw_nvn2: &mut Vec<Nvn2RawShader>,
    direct_nvn1: &mut Vec<(ProgramRecord, String, &'static str)>,
    containers_scanned: &mut Vec<String>,
) -> Result<()> {
    let file_list = source.file_list();

    // 1. Detect UE5 .pak archives and .utoc/.ucas pairs
    let pak_paths: Vec<String> = file_list
        .iter()
        .filter(|(p, _)| p.to_ascii_lowercase().ends_with(".pak"))
        .map(|(p, _)| p.clone())
        .collect();
    let utoc_paths: Vec<String> = file_list
        .iter()
        .filter(|(p, _)| p.to_ascii_lowercase().ends_with(".utoc"))
        .map(|(p, _)| p.clone())
        .collect();
    let zip_paths: Vec<String> = file_list
        .iter()
        .filter(|(p, _)| p.to_ascii_lowercase().ends_with(".zip"))
        .map(|(p, _)| p.clone())
        .collect();

    for pak in &pak_paths {
        let out = source.with_region(pak, |reg| scan_ue5_pak(&reg, pak, ue5_seen))?;
        containers_scanned.push(format!(
            "ue5-pak:{tag}{pak} (maps={}, entries={}/{} uniq, nvn2={})",
            out.shader_maps_found,
            out.shader_entries_unique,
            out.shader_entries_total,
            out.nvn2_shaders.len()
        ));
        raw_nvn2.extend(out.nvn2_shaders);
    }

    if opts.scan_ue5_iostore {
        for utoc in &utoc_paths {
            let ucas = format!("{}.ucas", &utoc[..utoc.len() - 5]);
            if source.find_entry(&ucas).is_none() {
                continue;
            }
            let utoc_bytes = source.read_file(utoc)?;
            let out = source.with_region(&ucas, |reg| {
                scan_ue5_iostore(&utoc_bytes, &reg, utoc, ue5_seen)
            })?;
            containers_scanned.push(format!(
                "ue5-iostore:{tag}{utoc} (checked={}, matched={}, maps={}, entries={}/{} uniq, nvn2={})",
                out.packages_checked,
                out.packages_matched,
                out.shader_maps_found,
                out.shader_entries_unique,
                out.shader_entries_total,
                out.nvn2_shaders.len()
            ));
            raw_nvn2.extend(out.nvn2_shaders);
        }
    }

    // 2. Scan ZIP / ZIP64 containers (e.g., Star Fox 15.6 GB data.zip)
    for zp in &zip_paths {
        let out = source.with_region(zp, |reg| scan_zip_region(&reg, zp))?;
        containers_scanned.push(format!(
            "zip:{tag}{zp} (entries={}, viper={}, nvn2={}, nintendo={})",
            out.entries_scanned,
            out.viper_entries,
            out.nvn2_shaders.len(),
            out.nintendo_shaders.len()
        ));
        raw_nvn2.extend(out.nvn2_shaders);
        for ni in out.nintendo_shaders {
            match ni {
                NintendoRawShader::Nvn2(n2) => raw_nvn2.push(n2),
                NintendoRawShader::Nvn1 {
                    program,
                    source,
                    origin,
                } => direct_nvn1.push((program, source, origin)),
            }
        }
    }

    // 3. Scan Nintendo native containers (.bfsha, .sbfsha, .bnsh, .sharcb, .shdr, .zs, Yaz0, SARC)
    let zsdic = if source.find_entry("Pack/ZsDic.pack.zs").is_some() {
        source
            .read_file("Pack/ZsDic.pack.zs")
            .ok()
            .and_then(|b| load_zsdic_pack(&b).ok())
    } else {
        None
    };

    let nintendo_candidates: Vec<String> = file_list
        .iter()
        .filter(|(p, sz)| {
            if *sz < 16 || *sz > 256 * 1024 * 1024 {
                return false;
            }
            let low = p.to_ascii_lowercase();
            if low.ends_with(".pak")
                || low.ends_with(".utoc")
                || low.ends_with(".ucas")
                || low.ends_with(".zip")
                || low.ends_with(".png")
                || low.ends_with(".jpg")
                || low.ends_with(".mp4")
                || low.ends_with(".webm")
                || low.ends_with(".wav")
                || low.ends_with(".bfstm")
                || low.ends_with(".bnk")
                || low.ends_with(".wem")
            {
                return false;
            }
            if opts.scan_all_nintendo_files {
                return true;
            }
            low.ends_with(".bnsh")
                || low.ends_with(".bfsha")
                || low.ends_with(".sbfsha")
                || low.ends_with(".sharcb")
                || low.ends_with(".ssarc")
                || low.ends_with(".sblarc")
                || low.ends_with(".sesetlist")
                || low.ends_with(".shdr")
                || low.ends_with(".bfsha.zs")
                || low.ends_with(".bnsh.zs")
                || low.ends_with(".sharcb.zs")
                || NINTENDO_SHADER_DIRS.iter().any(|d| p.starts_with(d))
        })
        .map(|(p, _)| p.clone())
        .collect();

    if !nintendo_candidates.is_empty() {
        let found: Vec<NintendoRawShader> = nintendo_candidates
            .par_iter()
            .flat_map(|rel| {
                let Ok(bytes) = source.read_file(rel) else {
                    return Vec::new();
                };
                let label = if tag.is_empty() {
                    rel.clone()
                } else {
                    format!("{tag}{rel}")
                };
                scan_nintendo_bytes(&bytes, &label, zsdic.as_ref())
            })
            .collect();
        let n_found = found.len();
        if n_found > 0 {
            containers_scanned.push(format!(
                "nintendo-romfs:{tag} (files={}, shaders={n_found})",
                nintendo_candidates.len()
            ));
        }
        for ni in found {
            match ni {
                NintendoRawShader::Nvn2(n2) => raw_nvn2.push(n2),
                NintendoRawShader::Nvn1 {
                    program,
                    source,
                    origin,
                } => direct_nvn1.push((program, source, origin)),
            }
        }
    }
    Ok(())
}

/// Scans a RomFS (packed or loose), optional extra RomFS/AOC mounts, and optional ExeFS in parallel,
/// extracts all Switch / Switch 2 shaders, deduplicates raw NVN2 payloads, lowers NVN2 Ampere SM86
/// -> Maxwell SM53 in parallel, and returns deduplicated runtime-ready `ProgramRecord`s.
pub fn scan_shaders(opts: &ScanOptions) -> Result<ScanResult> {
    let t_total = Instant::now();
    let source = RomfsSource::open(&opts.romfs)
        .with_context(|| format!("open RomFS at {}", opts.romfs.display()))?;

    let mut raw_nvn2: Vec<Nvn2RawShader> = Vec::new();
    let mut direct_nvn1: Vec<(ProgramRecord, String, &'static str)> = Vec::new();
    let mut containers_scanned: Vec<String> = Vec::new();
    let ue5_seen = Ue5ShaderHashSet::new();

    scan_romfs_source(
        &source,
        "",
        opts,
        &ue5_seen,
        &mut raw_nvn2,
        &mut direct_nvn1,
        &mut containers_scanned,
    )?;

    for extra_path in &opts.extra_romfs {
        let extra_src = RomfsSource::open(extra_path)
            .with_context(|| format!("open extra RomFS/AOC at {}", extra_path.display()))?;
        let name = extra_path
            .file_name()
            .map(|n| format!("{}:", n.to_string_lossy()))
            .unwrap_or_else(|| "extra:".to_string());
        scan_romfs_source(
            &extra_src,
            &name,
            opts,
            &ue5_seen,
            &mut raw_nvn2,
            &mut direct_nvn1,
            &mut containers_scanned,
        )?;
    }

    // 4. Optional ExeFS NSO0 module scan
    if let Some(exefs_dir) = &opts.exefs
        && exefs_dir.is_dir()
    {
        let mut exefs_found = 0usize;
        if let Ok(rd) = fs::read_dir(exefs_dir) {
            let mut mods: Vec<PathBuf> = rd
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    p.is_file()
                        && p.file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|n| {
                                n == "main"
                                    || n == "sdk"
                                    || n == "rtld"
                                    || n.starts_with("subsdk")
                            })
                })
                .collect();
            mods.sort();
            for m in mods {
                if let Ok(raw) = fs::read(&m)
                    && let Ok(img) = decompress_nso(&raw)
                {
                    let label = format!(
                        "exefs:{}",
                        m.file_name().unwrap_or_default().to_string_lossy()
                    );
                    for ni in scan_nintendo_bytes(&img, &label, None) {
                        exefs_found += 1;
                        match ni {
                            NintendoRawShader::Nvn2(n2) => raw_nvn2.push(n2),
                            NintendoRawShader::Nvn1 {
                                program,
                                source,
                                origin,
                            } => direct_nvn1.push((program, source, origin)),
                        }
                    }
                }
            }
        }
        if exefs_found > 0 {
            containers_scanned.push(format!("exefs (shaders={exefs_found})"));
        }
    }

    let extract_ms = t_total.elapsed().as_millis() as u64;
    let t_lower = Instant::now();

    // 5. Deduplicate raw NVN2 shaders by SHA-256(control || code) BEFORE lowering!
    let raw_nvn2_extracted = raw_nvn2.len();
    let mut unique_raw_map: HashMap<[u8; 32], Nvn2RawShader> =
        HashMap::with_capacity(raw_nvn2.len());
    for sh in raw_nvn2 {
        let mut h = Sha256::new();
        h.update((sh.control.len() as u32).to_le_bytes());
        h.update(&sh.control);
        h.update((sh.code.len() as u32).to_le_bytes());
        h.update(&sh.code);
        let key: [u8; 32] = h.finalize().into();
        unique_raw_map.entry(key).or_insert(sh);
    }
    let unique_raw: Vec<Nvn2RawShader> = unique_raw_map.into_values().collect();
    let raw_nvn2_unique = unique_raw.len();

    // 6. Parallel Ampere SM86 -> Maxwell SM53 lowering via Eglantine bridge!
    let lower_opts = opts.lower_opts;
    let lowered_results: Vec<Result<LoweredShader>> = unique_raw
        .par_iter()
        .map(|raw| lower_nvn2_to_maxwell(raw, lower_opts))
        .collect();

    let mut by_code_hash: HashMap<[u8; 32], LoweredShader> =
        HashMap::with_capacity(raw_nvn2_unique + direct_nvn1.len());
    let mut nvn2_lowered_ok = 0usize;
    let mut nvn2_lower_failed = 0usize;
    let mut lower_failure_groups: BTreeMap<String, usize> = BTreeMap::new();

    for res in lowered_results {
        match res {
            Ok(low) => {
                nvn2_lowered_ok += 1;
                by_code_hash.entry(low.program.code_hash).or_insert(low);
            }
            Err(e) => {
                nvn2_lower_failed += 1;
                let msg = e.to_string();
                let group = msg
                    .split(": ")
                    .last()
                    .unwrap_or(&msg)
                    .chars()
                    .take(80)
                    .collect::<String>();
                *lower_failure_groups.entry(group).or_insert(0) += 1;
            }
        }
    }

    let nvn1_direct = direct_nvn1.len();
    for (prog, src, orig) in direct_nvn1 {
        let gs_in = if prog.stage == GfxStage::Gs { 4 } else { 0 };
        by_code_hash.entry(prog.code_hash).or_insert(LoweredShader {
            program: prog,
            is_passthrough_gs: false,
            geometry_input: gs_in,
            source: src,
            origin: orig,
        });
    }

    let mut shaders: Vec<LoweredShader> = by_code_hash.into_values().collect();
    shaders.sort_by(|a, b| a.program.code_hash.cmp(&b.program.code_hash));

    let mut stages = StageCounts::default();
    for s in &shaders {
        stages.inc(s.program.stage);
    }

    let lower_ms = t_lower.elapsed().as_millis() as u64;
    let total_ms = t_total.elapsed().as_millis() as u64;

    let stats = ScanStats {
        raw_nvn2_extracted,
        raw_nvn2_unique,
        nvn2_lowered_ok,
        nvn2_lower_failed,
        nvn1_direct,
        unique_programs: shaders.len(),
        stages,
        containers_scanned,
        lower_failure_groups,
        extract_ms,
        lower_ms,
        total_ms,
    };

    Ok(ScanResult { shaders, stats })
}

/// Computes exact `code_hash` overlap between a `ScanResult` and an existing runtime-captured
/// `shader-programs.bin` (`TOTKSPRG`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OverlapReport {
    pub reference_total: usize,
    pub matched_total: usize,
    pub overlap_pct: f64,
    pub reference_by_stage: StageCounts,
    pub matched_by_stage: StageCounts,
    pub missing_sample_hashes: Vec<String>,
}

pub fn compute_overlap(scanned: &[LoweredShader], reference_path: &Path) -> Result<OverlapReport> {
    let ref_progs = crate::formats::totksprg::read_programs_file(reference_path)?;
    let scanned_set: std::collections::HashSet<[u8; 32]> =
        scanned.iter().map(|s| s.program.code_hash).collect();

    let mut ref_stages = StageCounts::default();
    let mut matched_stages = StageCounts::default();
    let mut matched = 0usize;
    let mut missing_sample = Vec::new();

    for rp in &ref_progs {
        ref_stages.inc(rp.stage);
        if scanned_set.contains(&rp.code_hash) {
            matched += 1;
            matched_stages.inc(rp.stage);
        } else if missing_sample.len() < 10 {
            missing_sample.push(format!(
                "{}:{}",
                rp.stage.short_name(),
                hex::encode(&rp.code_hash[..8])
            ));
        }
    }

    let pct = if ref_progs.is_empty() {
        100.0
    } else {
        (matched as f64) * 100.0 / (ref_progs.len() as f64)
    };

    Ok(OverlapReport {
        reference_total: ref_progs.len(),
        matched_total: matched,
        overlap_pct: pct,
        reference_by_stage: ref_stages,
        matched_by_stage: matched_stages,
        missing_sample_hashes: missing_sample,
    })
}

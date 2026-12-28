use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const SUPER_SIZE: usize = 0x80;
pub const TOC_HEADER_SIZE: usize = 0x30;
pub const PACKAGE_SIZE: usize = 0x40;
pub const DIR_SIZE: usize = 0x18;
pub const FILE_SIZE: usize = 0x50;
pub const SUPER_MAGIC: &[u8; 4] = b"NUP\x01";
pub const TOC_MAGIC: u32 = 0x0143_4F54;
pub const NO_DIR: u32 = 0xFFFF_FFFF;
pub const CODEC_RAW: u8 = 0;
pub const CODEC_ZSTD: u8 = 1;
pub const BASE_TITLE_ID_MASK: u64 = 0xFFFF_FFFF_FFFF_E000;
/// Masks off the platform prefix (0x01 Switch 1 vs 0x04 Switch 2) and low update/program bits
/// so Switch 2 Edition upgrades (e.g. `04007ef00011e001`) pair cleanly with their Switch 1 base (`01007ef00011e000`).
pub const LOWER_TITLE_FAMILY_MASK: u64 = 0x00FF_FFFF_FFFF_E000;

pub const META_NPDM: u16 = 1;
pub const META_DISPLAY_VERSION: u16 = 4;
pub const META_TITLE_NAME: u16 = 5;

const CHUNK_SIZE: usize = 4 << 20;
const ZSTD_BUF_SIZE: usize = 1 << 20;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Application title family for a base / update / AOC title ID.
pub fn base_title_id(title_id: u64) -> u64 {
    title_id & BASE_TITLE_ID_MASK
}

/// Platform-agnostic title family (ignores 0x01 vs 0x04 top byte so Switch 2 Editions match their Switch 1 base).
pub fn lower_title_family(title_id: u64) -> u64 {
    title_id & LOWER_TITLE_FAMILY_MASK
}

/// Returns `true` when two title IDs belong to the same application family (`...000` vs `...800`).
pub fn same_title_family(a: u64, b: u64) -> bool {
    base_title_id(a) == base_title_id(b)
}

/// Returns `true` when `addon_tid` is an add-on content package (DLC / Switch 2 Upgrade Pack) for `app_tid`.
pub fn addon_matches_title(addon_tid: u64, app_tid: u64) -> bool {
    let base_lo = lower_title_family(app_tid);
    let addon_lo = addon_tid & 0x00FF_FFFF_FFFF_F000;
    addon_lo == base_lo || addon_lo == base_lo.wrapping_add(0x1000)
}

/// Validates a single path component from a NUP container against traversal or unsafe characters.
pub fn safe_name(name: &str) -> Result<&str> {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.chars().any(|c| matches!(c, '/' | '\\' | ':' | '\0'))
    {
        bail!("unsafe name in the container: {name:?}");
    }
    Ok(name)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PackageKind {
    Base = 0,
    Update = 1,
    Addon = 2,
}

impl PackageKind {
    pub fn from_u8(val: u8) -> Result<Self> {
        match val {
            0 => Ok(Self::Base),
            1 => Ok(Self::Update),
            2 => Ok(Self::Addon),
            other => bail!("invalid NUP package kind {other}"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Base => "base",
            Self::Update => "update",
            Self::Addon => "addon",
        }
    }
}

#[derive(Debug, Clone)]
pub struct NupPackageRecord {
    pub index: usize,
    pub title_id: u64,
    pub root_dir: u32,
    pub exefs_dir: u32,
    pub romfs_dir: u32,
    pub version: u32,
    pub kind: PackageKind,
    pub flags: u8,
    pub meta_offset: u64,
    pub meta_size: u32,
    pub title_name: String,
    pub display_version: String,
}

#[derive(Debug, Clone)]
pub struct NupDirRecord {
    pub name: String,
    pub first_child: u32,
    pub child_count: u32,
}

#[derive(Debug, Clone)]
pub struct NupFileRecord {
    pub name: String,
    pub size: u64,
    pub extent_offset: u64,
    pub extent_size: u64,
    pub sha256: [u8; 32],
    pub codec: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TreeKind {
    ExeFs,
    RomFs,
}

impl TreeKind {
    pub fn dir_name(self) -> &'static str {
        match self {
            Self::ExeFs => "exefs",
            Self::RomFs => "romfs",
        }
    }
}

/// Parsed NUP v1 container metadata (superblock, verified TOC, and package meta TLVs).
#[derive(Debug, Clone)]
pub struct Nup {
    pub path: PathBuf,
    pub toc_offset: u64,
    pub toc_size: u64,
    pub toc_sha256: [u8; 32],
    pub blob_offset: u64,
    pub file_size: u64,
    pub packages: Vec<NupPackageRecord>,
    pub dirs: Vec<NupDirRecord>,
    pub files: Vec<NupFileRecord>,
    pub children: Vec<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NupPackageInfo {
    pub index: usize,
    pub title_id: u64,
    pub version: u32,
    pub kind: PackageKind,
    pub flags: u8,
    pub standalone_update: bool,
    pub display_version: String,
    pub title_name: String,
    pub exefs_file_count: usize,
    pub exefs_total_bytes: u64,
    pub romfs_file_count: usize,
    pub romfs_total_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NupInfo {
    pub path: PathBuf,
    pub file_size: u64,
    pub total_files: usize,
    pub packages: Vec<NupPackageInfo>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtractOnly {
    All,
    ExeFs,
    RomFs,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackageSelect {
    Base,
    Update,
    Index(usize),
}

#[derive(Debug, Clone)]
pub struct ExtractOptions {
    pub package: PackageSelect,
    pub overlay_update: bool,
    pub only: ExtractOnly,
    pub verify_sha256: bool,
    /// Optional target title ID (e.g. `0x04007ef00011e001` for BotW Switch 2 Edition) so multi-package
    /// Switch 2 Edition `.nup` containers overlay the Switch 1 base RomFS with the Switch 2 Edition ExeFS & overlay.
    pub target_title_id: Option<u64>,
    /// Optional root folder into which matching `PackageKind::Addon` packages are directly packed as
    /// `aoc-<index>/romfs.bin` + `aoc-<index>/aoc-index.bin` (Switch 2 Upgrade Pack / DLC).
    pub extract_aoc_to: Option<PathBuf>,
}

impl Default for ExtractOptions {
    fn default() -> Self {
        Self {
            package: PackageSelect::Base,
            overlay_update: false,
            only: ExtractOnly::All,
            verify_sha256: true,
            target_title_id: None,
            extract_aoc_to: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AocPackStats {
    pub aoc_index: u32,
    pub title_id: u64,
    pub file_count: usize,
    pub total_bytes: u64,
    pub skipped: bool,
    pub elapsed_ms: u128,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TreeExtractStats {
    pub file_count: usize,
    pub total_bytes: u64,
    pub skipped_files: usize,
    pub extracted_files: usize,
    pub elapsed_ms: u128,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtractReport {
    pub mode: Option<String>,
    pub selected_packages: Vec<usize>,
    pub exefs: Option<TreeExtractStats>,
    pub romfs: Option<TreeExtractStats>,
    pub aoc: Vec<AocPackStats>,
    pub elapsed_ms: u128,
}

fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

impl Nup {
    /// Opens a NUP container, verifies its superblock and TOC SHA-256, and parses all tables + meta TLVs.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let mut f = File::open(&path)
            .with_context(|| format!("failed to open NUP container {}", path.display()))?;
        let actual_size = f
            .metadata()
            .with_context(|| format!("failed to stat NUP container {}", path.display()))?
            .len();

        let mut sb = [0u8; SUPER_SIZE];
        if actual_size < SUPER_SIZE as u64 {
            bail!("not a NUP container (missing \"NUP\\x01\" magic)");
        }
        f.read_exact(&mut sb)
            .context("failed to read NUP superblock")?;
        if &sb[0..4] != SUPER_MAGIC {
            bail!("not a NUP container (missing \"NUP\\x01\" magic)");
        }

        // Superblock layout at offset 4: <HHQQ32sQQII
        let header_size = read_u16_le(&sb, 4);
        let _version = read_u16_le(&sb, 6);
        let toc_offset = read_u64_le(&sb, 8);
        let toc_size = read_u64_le(&sb, 16);
        let mut toc_sha = [0u8; 32];
        toc_sha.copy_from_slice(&sb[24..56]);
        let blob_offset = read_u64_le(&sb, 56);
        let file_size = read_u64_le(&sb, 64);
        let package_count = read_u32_le(&sb, 72);
        let flags = read_u32_le(&sb, 76);

        if (header_size as usize) < SUPER_SIZE || flags != 0 {
            bail!("unsupported NUP superblock");
        }
        let toc_end = toc_offset
            .checked_add(toc_size)
            .ok_or_else(|| anyhow!("NUP superblock TOC range overflow"))?;
        if file_size != actual_size
            || toc_size < TOC_HEADER_SIZE as u64
            || toc_offset < SUPER_SIZE as u64
            || toc_end > file_size
            || blob_offset < SUPER_SIZE as u64
            || blob_offset > file_size
            || (blob_offset >= toc_offset && blob_offset < toc_end)
        {
            bail!("the NUP superblock disagrees with the file (truncated or modified?)");
        }

        let toc_len = usize::try_from(toc_size)
            .map_err(|_| anyhow!("NUP TOC size exceeds addressable memory"))?;
        let mut toc = vec![0u8; toc_len];
        f.seek(SeekFrom::Start(toc_offset))
            .context("failed to seek to NUP TOC")?;
        f.read_exact(&mut toc)
            .context("failed to read NUP TOC")?;

        let actual_toc_sha = Sha256::digest(&toc);
        if actual_toc_sha.as_slice() != toc_sha {
            bail!("NUP table of contents SHA-256 mismatch: the file is corrupt or was modified");
        }

        let (mut packages, dirs, files, children) = parse_toc(
            &toc,
            package_count,
            toc_offset,
            toc_end,
            blob_offset,
            file_size,
        )?;

        for pkg in &mut packages {
            parse_meta(&mut f, pkg)?;
        }

        Ok(Self {
            path,
            toc_offset,
            toc_size,
            toc_sha256: toc_sha,
            blob_offset,
            file_size,
            packages,
            dirs,
            files,
            children,
        })
    }

    /// Walks all files under `dir_index`, validating every path component with `safe_name`.
    pub fn walk(&self, dir_index: u32) -> Result<Vec<(Vec<String>, usize)>> {
        let mut out = Vec::new();
        let mut prefix = Vec::new();
        let mut visiting = HashSet::new();
        self.walk_inner(dir_index as usize, &mut prefix, &mut visiting, &mut out)?;
        Ok(out)
    }

    /// Reads and decompresses (if zstd) a single file record into memory.
    pub fn read_file_bytes(&self, file_idx: usize) -> Result<Vec<u8>> {
        let rec = self
            .files
            .get(file_idx)
            .ok_or_else(|| anyhow!("NUP file index {file_idx} out of bounds"))?;
        if rec.size == 0 {
            return Ok(Vec::new());
        }
        let mut f = File::open(&self.path)?;
        f.seek(SeekFrom::Start(rec.extent_offset))?;
        let mut raw = vec![0u8; rec.extent_size as usize];
        f.read_exact(&mut raw)?;
        if rec.codec == CODEC_ZSTD {
            Ok(zstd::stream::decode_all(&raw[..])?)
        } else {
            Ok(raw)
        }
    }

    fn walk_inner(
        &self,
        dir_index: usize,
        prefix: &mut Vec<String>,
        visiting: &mut HashSet<usize>,
        out: &mut Vec<(Vec<String>, usize)>,
    ) -> Result<()> {
        if !visiting.insert(dir_index) {
            bail!("cycle detected in NUP directory tree at dir {dir_index}");
        }
        let dir = self
            .dirs
            .get(dir_index)
            .ok_or_else(|| anyhow!("NUP directory index {dir_index} out of bounds"))?;
        let start = dir.first_child as usize;
        let end = start + dir.child_count as usize;
        for &child in &self.children[start..end] {
            let child_idx = child as usize;
            if child_idx >= self.dirs.len() {
                let file_idx = child_idx - self.dirs.len();
                let name = safe_name(&self.files[file_idx].name)?;
                let mut parts = prefix.clone();
                parts.push(name.to_string());
                out.push((parts, file_idx));
            } else {
                let name = safe_name(&self.dirs[child_idx].name)?;
                prefix.push(name.to_string());
                self.walk_inner(child_idx, prefix, visiting, out)?;
                prefix.pop();
            }
        }
        visiting.remove(&dir_index);
        Ok(())
    }

    /// Returns all `(relative_path_parts, file_index)` entries in a package's ExeFS or RomFS tree.
    pub fn package_files(
        &self,
        pkg: &NupPackageRecord,
        tree: TreeKind,
    ) -> Result<Vec<(Vec<String>, usize)>> {
        let dir_index = match tree {
            TreeKind::ExeFs => pkg.exefs_dir,
            TreeKind::RomFs => pkg.romfs_dir,
        };
        if dir_index == NO_DIR {
            Ok(Vec::new())
        } else {
            self.walk(dir_index)
        }
    }

    /// Produces a structured summary of all packages in this NUP container.
    pub fn info(&self) -> Result<NupInfo> {
        let mut pkgs = Vec::with_capacity(self.packages.len());
        for pkg in &self.packages {
            let exe = self.package_files(pkg, TreeKind::ExeFs)?;
            let rom = self.package_files(pkg, TreeKind::RomFs)?;
            let exefs_total_bytes: u64 = exe.iter().map(|(_, idx)| self.files[*idx].size).sum();
            let romfs_total_bytes: u64 = rom.iter().map(|(_, idx)| self.files[*idx].size).sum();
            pkgs.push(NupPackageInfo {
                index: pkg.index,
                title_id: pkg.title_id,
                version: pkg.version,
                kind: pkg.kind,
                flags: pkg.flags,
                standalone_update: (pkg.flags & 1) != 0,
                display_version: pkg.display_version.clone(),
                title_name: pkg.title_name.clone(),
                exefs_file_count: exe.len(),
                exefs_total_bytes,
                romfs_file_count: rom.len(),
                romfs_total_bytes,
            });
        }
        Ok(NupInfo {
            path: self.path.clone(),
            file_size: self.file_size,
            total_files: self.files.len(),
            packages: pkgs,
        })
    }

    /// Selects a package by `PackageSelect`, optionally restricted to a title family.
    pub fn pick(
        &self,
        select: PackageSelect,
        title_id: Option<u64>,
    ) -> Result<&NupPackageRecord> {
        match select {
            PackageSelect::Base => self
                .packages
                .iter()
                .find(|p| {
                    p.kind == PackageKind::Base
                        && title_id.is_none_or(|tid| same_title_family(p.title_id, tid))
                })
                .ok_or_else(|| anyhow!("no base package in the container")),
            PackageSelect::Update => self
                .packages
                .iter()
                .filter(|p| {
                    p.kind == PackageKind::Update
                        && title_id.is_none_or(|tid| same_title_family(p.title_id, tid))
                })
                .max_by_key(|p| p.version)
                .ok_or_else(|| anyhow!("no update package in the container")),
            PackageSelect::Index(i) => self
                .packages
                .get(i)
                .ok_or_else(|| anyhow!("package index {i} out of range (0..{})", self.packages.len())),
        }
    }

    /// Resolves the package sequence to extract (base+update overlay and Switch 2 Edition companion base overlay).
    pub fn packages_for_extract(
        &self,
        select: PackageSelect,
        overlay_update: bool,
    ) -> Result<(Vec<&NupPackageRecord>, Option<String>)> {
        self.packages_for_extract_with_title(select, overlay_update, None)
    }

    /// Resolves the package sequence to extract, optionally anchored to a target `title_id`
    /// (handles Switch 2 Edition containers where `[0]` is the Switch 1 `0100...` base RomFS
    /// and `[1]` is the Switch 2 Edition `0400...` upgrade ExeFS + RomFS overlay).
    pub fn packages_for_extract_with_title(
        &self,
        select: PackageSelect,
        overlay_update: bool,
        target_title_id: Option<u64>,
    ) -> Result<(Vec<&NupPackageRecord>, Option<String>)> {
        if let PackageSelect::Index(i) = select {
            return Ok((vec![self.pick(PackageSelect::Index(i), None)?], None));
        }

        if let Some(tid) = target_title_id {
            // Look for exact title_id or same-family base/update first.
            let target_base = self
                .packages
                .iter()
                .find(|p| p.kind == PackageKind::Base && p.title_id == tid)
                .or_else(|| {
                    self.packages
                        .iter()
                        .find(|p| p.kind == PackageKind::Base && same_title_family(p.title_id, tid))
                });
            let target_upd = self
                .packages
                .iter()
                .filter(|p| p.kind == PackageKind::Update && same_title_family(p.title_id, tid))
                .max_by_key(|p| p.version);

            // Switch 2 Edition upgrade (0x04...) may pair with a Switch 1 (0x01...) base holding the main RomFS.
            let sw1_companion = if (tid >> 56) == 0x04 {
                let lo = lower_title_family(tid);
                let s1_base = self.packages.iter().find(|p| {
                    p.kind == PackageKind::Base
                        && (p.title_id >> 56) == 0x01
                        && lower_title_family(p.title_id) == lo
                });
                let s1_upd = self
                    .packages
                    .iter()
                    .filter(|p| {
                        p.kind == PackageKind::Update
                            && (p.title_id >> 56) == 0x01
                            && lower_title_family(p.title_id) == lo
                    })
                    .max_by_key(|p| p.version);
                (s1_base, s1_upd)
            } else {
                (None, None)
            };

            let mut chain: Vec<&NupPackageRecord> = Vec::new();
            if let Some(b1) = sw1_companion.0 {
                chain.push(b1);
            }
            if let Some(u1) = sw1_companion.1 {
                chain.push(u1);
            }
            if let Some(bt) = target_base {
                chain.push(bt);
            }
            if overlay_update
                && let Some(ut) = target_upd
            {
                chain.push(ut);
            }
            if !chain.is_empty() {
                let mode = if sw1_companion.0.is_some() && target_base.is_some() {
                    Some(format!(
                        "Switch 2 Edition overlay (base + NS2 {tid:016x})"
                    ))
                } else if chain.len() > 1 {
                    Some(format!(
                        "base+update overlay (title family {:016x})",
                        base_title_id(tid)
                    ))
                } else {
                    Some(format!("target title {tid:016x}"))
                };
                return Ok((chain, mode));
            }
        }

        if overlay_update {
            if let Ok(update) = self.pick(PackageSelect::Update, None) {
                match self.pick(PackageSelect::Base, Some(update.title_id)) {
                    Ok(base) => {
                        let family = base_title_id(update.title_id);
                        return Ok((
                            vec![base, update],
                            Some(format!("base+update overlay (title family {family:016x})")),
                        ));
                    }
                    Err(_) => {
                        return Ok((
                            vec![update],
                            Some("update-only (no matching base package in this .nup)".to_string()),
                        ));
                    }
                }
            }
            // No PackageKind::Update present: check for a Switch 1 (0100...) + Switch 2 Edition (0400...) base pair.
            if let Some(ns2) = self
                .packages
                .iter()
                .find(|p| p.kind == PackageKind::Base && (p.title_id >> 56) == 0x04)
                && let Some(sw1) = self.packages.iter().find(|p| {
                    p.kind == PackageKind::Base
                        && (p.title_id >> 56) == 0x01
                        && lower_title_family(p.title_id) == lower_title_family(ns2.title_id)
                })
            {
                return Ok((
                    vec![sw1, ns2],
                    Some(format!(
                        "Switch 2 Edition overlay (base {:016x} + NS2 {:016x})",
                        sw1.title_id, ns2.title_id
                    )),
                ));
            }
            // Single-package base container with --overlay-update: fall back cleanly to base.
            return Ok((
                vec![self.pick(PackageSelect::Base, None)?],
                Some("base-only (no update package in this .nup)".to_string()),
            ));
        }
        Ok((vec![self.pick(select, None)?], None))
    }
}

type ParsedToc = (
    Vec<NupPackageRecord>,
    Vec<NupDirRecord>,
    Vec<NupFileRecord>,
    Vec<u32>,
);

fn parse_toc(
    toc: &[u8],
    package_count: u32,
    toc_offset: u64,
    toc_end: u64,
    blob_offset: u64,
    file_size: u64,
) -> Result<ParsedToc> {
    if toc.len() < TOC_HEADER_SIZE {
        bail!("NUP table of contents too short");
    }

    // TOC header: <IIQQQQQ
    let magic = read_u32_le(toc, 0);
    let count = read_u32_le(toc, 4);
    let dir_count = read_u64_le(toc, 8);
    let file_count = read_u64_le(toc, 16);
    let pool_off = read_u64_le(toc, 24);
    let pool_size = read_u64_le(toc, 32);

    if magic != TOC_MAGIC || count == 0 || count != package_count {
        bail!("bad NUP table of contents header");
    }

    let pkg_bytes = (count as u64)
        .checked_mul(PACKAGE_SIZE as u64)
        .ok_or_else(|| anyhow!("bad NUP table of contents layout"))?;
    let dir_bytes = dir_count
        .checked_mul(DIR_SIZE as u64)
        .ok_or_else(|| anyhow!("bad NUP table of contents layout"))?;
    let file_bytes = file_count
        .checked_mul(FILE_SIZE as u64)
        .ok_or_else(|| anyhow!("bad NUP table of contents layout"))?;
    let needed = (TOC_HEADER_SIZE as u64)
        .checked_add(pkg_bytes)
        .and_then(|v| v.checked_add(dir_bytes))
        .and_then(|v| v.checked_add(file_bytes))
        .ok_or_else(|| anyhow!("bad NUP table of contents layout"))?;

    let pool_end = pool_off
        .checked_add(pool_size)
        .ok_or_else(|| anyhow!("bad NUP table of contents layout"))?;

    if pool_off < needed || pool_end > toc.len() as u64 || !(pool_off - needed).is_multiple_of(4) {
        bail!("bad NUP table of contents layout");
    }

    let pool = &toc[pool_off as usize..pool_end as usize];
    let name_at = |off: u32, len: u32| -> Result<String> {
        let start = off as u64;
        let end = start
            .checked_add(len as u64)
            .ok_or_else(|| anyhow!("NUP name outside the string pool"))?;
        if end > pool_size {
            bail!("NUP name outside the string pool");
        }
        let s = std::str::from_utf8(&pool[start as usize..end as usize])
            .context("invalid UTF-8 in NUP string pool")?;
        Ok(s.to_string())
    };

    let mut pos = TOC_HEADER_SIZE;
    let mut packages = Vec::with_capacity(count as usize);
    for i in 0..(count as usize) {
        // Package record: <QIIIIBBHIQI (44 bytes used, 64-byte stride)
        let title_id = read_u64_le(toc, pos);
        let root_dir = read_u32_le(toc, pos + 8);
        let exefs_dir = read_u32_le(toc, pos + 12);
        let romfs_dir = read_u32_le(toc, pos + 16);
        let version = read_u32_le(toc, pos + 20);
        let kind_raw = toc[pos + 24];
        let flags = toc[pos + 25];
        let mut meta_offset = read_u64_le(toc, pos + 32);
        let mut meta_size = read_u32_le(toc, pos + 40);
        pos += PACKAGE_SIZE;

        if kind_raw > 2
            || (flags & !1) != 0
            || (root_dir as u64) >= dir_count
            || (exefs_dir != NO_DIR && (exefs_dir as u64) >= dir_count)
            || (romfs_dir != NO_DIR && (romfs_dir as u64) >= dir_count)
        {
            bail!("bad NUP package record {i}");
        }
        let meta_valid = meta_size != 0
            && meta_offset != 0
            && meta_offset
                .checked_add(meta_size as u64)
                .is_some_and(|end| end <= file_size);
        if !meta_valid {
            meta_offset = 0;
            meta_size = 0;
        }

        packages.push(NupPackageRecord {
            index: i,
            title_id,
            root_dir,
            exefs_dir,
            romfs_dir,
            version,
            kind: PackageKind::from_u8(kind_raw)?,
            flags,
            meta_offset,
            meta_size,
            title_name: String::new(),
            display_version: String::new(),
        });
    }

    let children_count = (pool_off - needed) / 4;
    let mut dirs = Vec::with_capacity(dir_count as usize);
    for i in 0..(dir_count as usize) {
        // Dir record: <IIIIQ (24 bytes)
        let name_off = read_u32_le(toc, pos);
        let name_len = read_u32_le(toc, pos + 4);
        let first_child = read_u32_le(toc, pos + 8);
        let child_count = read_u32_le(toc, pos + 12);
        pos += DIR_SIZE;

        let child_end = (first_child as u64)
            .checked_add(child_count as u64)
            .ok_or_else(|| anyhow!("bad NUP directory record {i}"))?;
        if child_end > children_count {
            bail!("bad NUP directory record {i}");
        }
        dirs.push(NupDirRecord {
            name: name_at(name_off, name_len)?,
            first_child,
            child_count,
        });
    }

    let mut files = Vec::with_capacity(file_count as usize);
    for i in 0..(file_count as usize) {
        // File record: <IIQQQ32sBBH12s (80 bytes)
        let name_off = read_u32_le(toc, pos);
        let name_len = read_u32_le(toc, pos + 4);
        let size = read_u64_le(toc, pos + 8);
        let extent_offset = read_u64_le(toc, pos + 16);
        let extent_size = read_u64_le(toc, pos + 24);
        let mut sha256 = [0u8; 32];
        sha256.copy_from_slice(&toc[pos + 32..pos + 64]);
        let codec = toc[pos + 64];
        let codec_flags = toc[pos + 65];
        pos += FILE_SIZE;

        let bad_zero = size == 0 && (extent_offset != 0 || extent_size != 0);
        let bad_nonzero = size != 0
            && (extent_size == 0
                || extent_offset < blob_offset
                || extent_offset
                    .checked_add(extent_size)
                    .is_none_or(|end| {
                        end > file_size || (extent_offset < toc_end && end > toc_offset)
                    }));
        if codec > CODEC_ZSTD || codec_flags != 0 || bad_zero || bad_nonzero {
            bail!("bad NUP file record {i}");
        }
        files.push(NupFileRecord {
            name: name_at(name_off, name_len)?,
            size,
            extent_offset,
            extent_size,
            sha256,
            codec,
        });
    }

    let max_child = dir_count
        .checked_add(file_count)
        .ok_or_else(|| anyhow!("bad NUP child index space"))?;
    let mut children = Vec::with_capacity(children_count as usize);
    let mut cpos = needed as usize;
    for _ in 0..(children_count as usize) {
        let c = read_u32_le(toc, cpos);
        cpos += 4;
        if (c as u64) >= max_child {
            bail!("bad NUP child index");
        }
        children.push(c);
    }

    Ok((packages, dirs, files, children))
}

fn parse_meta(f: &mut File, pkg: &mut NupPackageRecord) -> Result<()> {
    if pkg.meta_offset == 0 || pkg.meta_size == 0 {
        return Ok(());
    }
    f.seek(SeekFrom::Start(pkg.meta_offset))
        .context("failed to seek to NUP meta block")?;
    let mut block = vec![0u8; pkg.meta_size as usize];
    f.read_exact(&mut block)
        .context("failed to read NUP meta block")?;

    let mut pos = 0usize;
    while pos + 8 <= block.len() {
        let typ = read_u16_le(&block, pos);
        let size = read_u32_le(&block, pos + 4) as usize;
        pos += 8;
        let end = pos
            .checked_add(size)
            .ok_or_else(|| anyhow!("bad NUP meta block"))?;
        if end > block.len() {
            bail!("bad NUP meta block");
        }
        let payload = &block[pos..end];
        pos = end;
        match typ {
            META_TITLE_NAME => {
                pkg.title_name = String::from_utf8_lossy(payload).into_owned();
            }
            META_DISPLAY_VERSION => {
                pkg.display_version = String::from_utf8_lossy(payload).into_owned();
            }
            _ => {}
        }
    }
    Ok(())
}

/// Inspects a NUP container without extracting any file data.
pub fn inspect_nup(path: impl AsRef<Path>) -> Result<NupInfo> {
    let nup = Nup::open(path)?;
    nup.info()
}

/// Extracts ExeFS and/or RomFS trees from a NUP container into `out_dir/exefs` and `out_dir/romfs`,
/// and optionally streams matching `PackageKind::Addon` packs into `aoc-<index>/romfs.bin` + `aoc-index.bin`.
pub fn extract_nup(
    path: impl AsRef<Path>,
    out_dir: impl AsRef<Path>,
    opts: &ExtractOptions,
) -> Result<ExtractReport> {
    let total_start = Instant::now();
    let nup = Nup::open(path)?;
    let (packages, mode) =
        nup.packages_for_extract_with_title(opts.package, opts.overlay_update, opts.target_title_id)?;
    let selected_packages: Vec<usize> = packages.iter().map(|p| p.index).collect();
    if let Some(ref m) = mode {
        eprintln!("[extract-nup] selected packages {:?}: {m}", selected_packages);
    }

    let trees: &[TreeKind] = match opts.only {
        ExtractOnly::All => &[TreeKind::ExeFs, TreeKind::RomFs],
        ExtractOnly::ExeFs => &[TreeKind::ExeFs],
        ExtractOnly::RomFs => &[TreeKind::RomFs],
    };

    let mut exefs_stats = None;
    let mut romfs_stats = None;

    for &tree in trees {
        // Merge in memory so base blobs superseded by an update or NS2 overlay are only extracted once.
        let mut merged: BTreeMap<Vec<String>, usize> = BTreeMap::new();
        for pkg in &packages {
            for (parts, file_idx) in nup.package_files(pkg, tree)? {
                merged.insert(parts, file_idx);
            }
        }
        let entries: Vec<(Vec<String>, usize)> = merged.into_iter().collect();
        let tree_out = out_dir.as_ref().join(tree.dir_name());
        let stats = extract_entries(&nup, &entries, &tree_out, opts.verify_sha256)?;
        match tree {
            TreeKind::ExeFs => exefs_stats = Some(stats),
            TreeKind::RomFs => romfs_stats = Some(stats),
        }
    }

    let mut aoc_stats = Vec::new();
    if opts.only != ExtractOnly::ExeFs
        && let Some(ref aoc_root) = opts.extract_aoc_to
    {
        let anchor_tid = opts
            .target_title_id
            .or_else(|| packages.last().map(|p| p.title_id));
        aoc_stats = extract_aoc_packages(&nup, aoc_root, anchor_tid, opts.verify_sha256)?;
    }

    Ok(ExtractReport {
        mode,
        selected_packages,
        exefs: exefs_stats,
        romfs: romfs_stats,
        aoc: aoc_stats,
        elapsed_ms: total_start.elapsed().as_millis(),
    })
}

/// Streams matching `PackageKind::Addon` RomFS trees directly from `nup` into
/// `<aoc_root>/aoc-<index>/romfs.bin` (16-byte aligned) + `<aoc_root>/aoc-<index>/aoc-index.bin` (TOTKRFS1).
fn extract_aoc_packages(
    nup: &Nup,
    aoc_root: &Path,
    anchor_tid: Option<u64>,
    verify: bool,
) -> Result<Vec<AocPackStats>> {
    use crate::index::{RomfsFileEntry, RomfsManifest, build_romfs_index_bytes};

    let mut out = Vec::new();
    let mut addons: Vec<&NupPackageRecord> = nup
        .packages
        .iter()
        .filter(|p| {
            p.kind == PackageKind::Addon
                && p.romfs_dir != NO_DIR
                && anchor_tid.is_none_or(|t| addon_matches_title(p.title_id, t))
        })
        .collect();
    addons.sort_by_key(|p| p.title_id & 0xFFF);

    let mut src = File::open(&nup.path)
        .with_context(|| format!("failed to open NUP container {} for AOC pack", nup.path.display()))?;
    let mut zbuf = vec![0u8; ZSTD_BUF_SIZE];
    let zeros = [0u8; 16];

    for pkg in addons {
        let aoc_index = (pkg.title_id & 0xFFF) as u32;
        if aoc_index == 0 {
            continue;
        }
        let entries = nup.package_files(pkg, TreeKind::RomFs)?;
        if entries.is_empty() {
            continue;
        }
        let t0 = Instant::now();
        let dir = aoc_root.join(format!("aoc-{aoc_index}"));
        let img_path = dir.join("romfs.bin");
        let idx_path = dir.join("aoc-index.bin");

        // Sort deterministically by UTF-8 POSIX path to match pack_romfs / TOTKRFS1 order.
        let mut sorted: Vec<(String, usize)> = entries
            .into_iter()
            .map(|(parts, fi)| (parts.join("/"), fi))
            .collect();
        sorted.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));

        let mut expected_img_size: u64 = 0;
        for (i, (_, fi)) in sorted.iter().enumerate() {
            if i > 0 {
                let rem = expected_img_size % 16;
                if rem != 0 {
                    expected_img_size += 16 - rem;
                }
            }
            expected_img_size += nup.files[*fi].size;
        }

        if let (Ok(im), Ok(xm)) = (fs::metadata(&img_path), fs::metadata(&idx_path))
            && im.is_file()
            && xm.is_file()
            && im.len() == expected_img_size
            && xm.len() >= 24
        {
            eprintln!(
                "[extract-nup] aoc-{aoc_index} ({:016x}): already packed ({} files, {:.1} MiB) — skipping",
                pkg.title_id,
                sorted.len(),
                expected_img_size as f64 / (1024.0 * 1024.0)
            );
            out.push(AocPackStats {
                aoc_index,
                title_id: pkg.title_id,
                file_count: sorted.len(),
                total_bytes: expected_img_size,
                skipped: true,
                elapsed_ms: t0.elapsed().as_millis(),
            });
            continue;
        }

        fs::create_dir_all(&dir)
            .with_context(|| format!("failed to create AOC folder {}", dir.display()))?;
        let (tmp_file, tmp_path) = create_unique_part_file(&dir)?;
        let mut guard = TempPartGuard::new(tmp_path.clone());

        eprintln!(
            "[extract-nup] Packing aoc-{aoc_index} ({:016x}): {} files ({:.1} MiB)...",
            pkg.title_id,
            sorted.len(),
            expected_img_size as f64 / (1024.0 * 1024.0)
        );

        let mut manifest_entries = Vec::with_capacity(sorted.len());
        let mut offset: u64 = 0;
        let mut last_report = Instant::now();

        {
            let mut writer = BufWriter::with_capacity(4 << 20, tmp_file);
            for (i, (rel_path, fi)) in sorted.iter().enumerate() {
                if i > 0 {
                    let rem = (offset % 16) as usize;
                    if rem != 0 {
                        let pad = 16 - rem;
                        writer.write_all(&zeros[..pad])?;
                        offset += pad as u64;
                    }
                }
                let rec = &nup.files[*fi];
                let entry_off = offset;
                let mut file_hasher = Sha256::new();
                let mut written: u64 = 0;

                if rec.size > 0 {
                    src.seek(SeekFrom::Start(rec.extent_offset))?;
                    if rec.codec == CODEC_RAW {
                        let mut left = rec.size;
                        while left > 0 {
                            let want = (zbuf.len() as u64).min(left) as usize;
                            let n = src.read(&mut zbuf[..want])?;
                            if n == 0 {
                                bail!("aoc-{aoc_index}/{rel_path}: unexpected EOF in NUP");
                            }
                            left -= n as u64;
                            if verify {
                                file_hasher.update(&zbuf[..n]);
                            }
                            writer.write_all(&zbuf[..n])?;
                            written += n as u64;
                        }
                    } else {
                        let limited = (&mut src).take(rec.extent_size);
                        let mut decoder = zstd::stream::read::Decoder::new(limited)
                            .with_context(|| format!("aoc-{aoc_index}/{rel_path}: zstd init failed"))?;
                        loop {
                            let n = decoder.read(&mut zbuf)?;
                            if n == 0 {
                                break;
                            }
                            if verify {
                                file_hasher.update(&zbuf[..n]);
                            }
                            writer.write_all(&zbuf[..n])?;
                            written += n as u64;
                        }
                    }
                }

                if written != rec.size {
                    bail!(
                        "aoc-{aoc_index}/{rel_path}: expected {} bytes, got {written}",
                        rec.size
                    );
                }
                if verify {
                    let actual: [u8; 32] = file_hasher.finalize().into();
                    if actual != rec.sha256 {
                        bail!("aoc-{aoc_index}/{rel_path}: SHA-256 mismatch (corrupt container)");
                    }
                }

                offset += written;
                manifest_entries.push(RomfsFileEntry {
                    path: rel_path.clone(),
                    offset: entry_off,
                    size: rec.size,
                });

                if last_report.elapsed() >= Duration::from_secs(3) {
                    let pct = (offset as f64 * 100.0 / expected_img_size.max(1) as f64).min(100.0);
                    eprintln!(
                        "[extract-nup] aoc-{aoc_index}: {}/{} files ({:.1} / {:.1} MiB, {:.1}%)",
                        i + 1,
                        sorted.len(),
                        offset as f64 / (1024.0 * 1024.0),
                        expected_img_size as f64 / (1024.0 * 1024.0),
                        pct
                    );
                    last_report = Instant::now();
                }
            }
            writer.flush()?;
            let inner = writer
                .into_inner()
                .map_err(|e| anyhow!("aoc-{aoc_index} flush failed: {}", e.error()))?;
            inner.sync_all()?;
        }

        atomic_replace(&tmp_path, &img_path)?;
        guard.disarm();

        let manifest = RomfsManifest {
            status: "pass".to_owned(),
            source: Some(format!("nup aoc-{aoc_index} ({:016x})", pkg.title_id)),
            romfs_sha256: String::new(),
            romfs_size: offset,
            files: manifest_entries,
        };
        let idx_bytes = build_romfs_index_bytes(&manifest)?;
        fs::write(&idx_path, &idx_bytes)
            .with_context(|| format!("failed to write {}", idx_path.display()))?;

        eprintln!(
            "[extract-nup] Packed aoc-{aoc_index}: {} files ({:.1} MiB) in {} ms",
            sorted.len(),
            offset as f64 / (1024.0 * 1024.0),
            t0.elapsed().as_millis()
        );
        out.push(AocPackStats {
            aoc_index,
            title_id: pkg.title_id,
            file_count: sorted.len(),
            total_bytes: offset,
            skipped: false,
            elapsed_ms: t0.elapsed().as_millis(),
        });
    }

    Ok(out)
}

fn extract_entries(
    nup: &Nup,
    entries: &[(Vec<String>, usize)],
    tree_out: &Path,
    verify: bool,
) -> Result<TreeExtractStats> {
    let t0 = Instant::now();
    if entries.is_empty() {
        return Ok(TreeExtractStats {
            file_count: 0,
            total_bytes: 0,
            skipped_files: 0,
            extracted_files: 0,
            elapsed_ms: t0.elapsed().as_millis(),
        });
    }

    fs::create_dir_all(tree_out)
        .with_context(|| format!("failed to create output folder {}", tree_out.display()))?;
    let canon_root = fs::canonicalize(tree_out)
        .with_context(|| format!("failed to canonicalize {}", tree_out.display()))?;

    // Validate paths and pre-create all parent directories sequentially before parallel extraction.
    let mut jobs: Vec<(PathBuf, usize)> = Vec::with_capacity(entries.len());
    let mut verified_parents: HashSet<PathBuf> = HashSet::new();
    verified_parents.insert(tree_out.to_path_buf());

    for (parts, file_idx) in entries {
        if parts.is_empty() {
            bail!("empty relative path in NUP container");
        }
        let mut dest = tree_out.to_path_buf();
        for part in parts {
            safe_name(part)?;
            dest.push(part);
        }
        let parent = dest
            .parent()
            .ok_or_else(|| anyhow!("missing parent directory for {}", dest.display()))?;
        if verified_parents.insert(parent.to_path_buf()) {
            fs::create_dir_all(parent)
                .with_context(|| format!("failed to create directory {}", parent.display()))?;
            let canon_parent = fs::canonicalize(parent)
                .with_context(|| format!("failed to canonicalize {}", parent.display()))?;
            if !canon_parent.starts_with(&canon_root) {
                bail!(
                    "refusing to write outside the output folder: {}",
                    parts.join("/")
                );
            }
        }
        jobs.push((dest, *file_idx));
    }

    let total_bytes: u64 = jobs.iter().map(|(_, idx)| nup.files[*idx].size).sum();

    // Extract in parallel; each rayon worker opens its own NUP File handle for lock-free seeks.
    let nup_path = &nup.path;
    let results: Vec<Result<bool>> = jobs
        .par_iter()
        .map_init(
            || File::open(nup_path),
            |file_res, (dest, file_idx)| {
                let rec = &nup.files[*file_idx];
                if already_valid(dest, rec, verify)? {
                    return Ok(true); // skipped
                }
                let src = match file_res {
                    Ok(f) => f,
                    Err(e) => {
                        return Err(anyhow!(
                            "failed to open NUP container {} for reading: {e}",
                            nup_path.display()
                        ));
                    }
                };
                extract_one_file(src, rec, dest, verify)?;
                Ok(false)
            },
        )
        .collect();

    let mut skipped_files = 0usize;
    let mut extracted_files = 0usize;
    for res in results {
        if res? {
            skipped_files += 1;
        } else {
            extracted_files += 1;
        }
    }

    Ok(TreeExtractStats {
        file_count: entries.len(),
        total_bytes,
        skipped_files,
        extracted_files,
        elapsed_ms: t0.elapsed().as_millis(),
    })
}

fn already_valid(dest: &Path, rec: &NupFileRecord, verify: bool) -> Result<bool> {
    let meta = match fs::metadata(dest) {
        Ok(m) if m.is_file() => m,
        _ => return Ok(false),
    };
    if meta.len() != rec.size {
        return Ok(false);
    }
    if !verify || rec.size == 0 {
        return Ok(true);
    }
    let actual = sha256_file(dest)?;
    Ok(actual == rec.sha256)
}

fn sha256_file(path: &Path) -> Result<[u8; 32]> {
    let mut f = File::open(path)
        .with_context(|| format!("failed to open {} for SHA-256 check", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; CHUNK_SIZE];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize().into())
}

struct TempPartGuard {
    path: Option<PathBuf>,
}

impl TempPartGuard {
    fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for TempPartGuard {
    fn drop(&mut self) {
        if let Some(p) = &self.path {
            let _ = fs::remove_file(p);
        }
    }
}

fn create_unique_part_file(parent: &Path) -> Result<(File, PathBuf)> {
    let pid = std::process::id();
    for _ in 0..1024 {
        let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp_path = parent.join(format!(".nup-{pid}-{seq}.part"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(f) => return Ok((f, tmp_path)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(e).with_context(|| {
                    format!("failed to create temp file {}", tmp_path.display())
                });
            }
        }
    }
    bail!(
        "failed to allocate unique temp .part file in {}",
        parent.display()
    )
}

fn extract_one_file(
    src: &mut File,
    rec: &NupFileRecord,
    dest: &Path,
    verify: bool,
) -> Result<u64> {
    let parent = dest
        .parent()
        .ok_or_else(|| anyhow!("destination {} has no parent directory", dest.display()))?;
    let (tmp_file, tmp_path) = create_unique_part_file(parent)?;
    let mut guard = TempPartGuard::new(tmp_path.clone());

    let mut hasher = Sha256::new();
    let mut written: u64 = 0;
    const NUP_PROGRESS_BYTES: u64 = 256 << 20;
    const NUP_PROGRESS_INTERVAL: Duration = Duration::from_secs(3);
    let report_large = rec.size >= (64 << 20);
    let mut last_report_bytes: u64 = 0;
    let mut last_report_time = Instant::now();

    {
        let mut writer = BufWriter::with_capacity(ZSTD_BUF_SIZE, tmp_file);
        if rec.size > 0 {
            src.seek(SeekFrom::Start(rec.extent_offset))
                .with_context(|| format!("{}: failed to seek to extent", rec.name))?;
            if rec.codec == CODEC_RAW {
                if rec.extent_size < rec.size {
                    bail!("{}: raw extent smaller than file size", rec.name);
                }
                let mut left = rec.size;
                let mut buf = vec![0u8; CHUNK_SIZE.min(rec.size as usize)];
                while left > 0 {
                    let want = (buf.len() as u64).min(left) as usize;
                    let n = src.read(&mut buf[..want])?;
                    if n == 0 {
                        bail!("{}: the container ends inside the file", rec.name);
                    }
                    left -= n as u64;
                    hasher.update(&buf[..n]);
                    writer.write_all(&buf[..n])?;
                    written += n as u64;
                    if report_large
                        && (written - last_report_bytes >= NUP_PROGRESS_BYTES
                            || last_report_time.elapsed() >= NUP_PROGRESS_INTERVAL)
                    {
                        let pct = (written as f64 * 100.0 / rec.size.max(1) as f64).min(100.0);
                        eprintln!(
                            "[extract-nup] {}: {:.1} / {:.1} MiB ({:.1}%)",
                            rec.name,
                            written as f64 / (1024.0 * 1024.0),
                            rec.size as f64 / (1024.0 * 1024.0),
                            pct
                        );
                        last_report_bytes = written;
                        last_report_time = Instant::now();
                    }
                }
            } else {
                let limited = src.take(rec.extent_size);
                let mut decoder = zstd::stream::read::Decoder::new(limited)
                    .with_context(|| format!("{}: zstd decoder init failed", rec.name))?;
                let mut buf = vec![0u8; ZSTD_BUF_SIZE];
                loop {
                    let n = decoder
                        .read(&mut buf)
                        .with_context(|| format!("{}: zstd decompression failed", rec.name))?;
                    if n == 0 {
                        break;
                    }
                    hasher.update(&buf[..n]);
                    writer.write_all(&buf[..n])?;
                    written += n as u64;
                    if written > rec.size {
                        bail!(
                            "{}: decompressed size exceeds expected {} bytes",
                            rec.name,
                            rec.size
                        );
                    }
                    if report_large
                        && (written - last_report_bytes >= NUP_PROGRESS_BYTES
                            || last_report_time.elapsed() >= NUP_PROGRESS_INTERVAL)
                    {
                        let pct = (written as f64 * 100.0 / rec.size.max(1) as f64).min(100.0);
                        eprintln!(
                            "[extract-nup] {}: {:.1} / {:.1} MiB ({:.1}%)",
                            rec.name,
                            written as f64 / (1024.0 * 1024.0),
                            rec.size as f64 / (1024.0 * 1024.0),
                            pct
                        );
                        last_report_bytes = written;
                        last_report_time = Instant::now();
                    }
                }
            }
        }
        writer.flush()?;
        let inner = writer
            .into_inner()
            .map_err(|e| anyhow!("{}: flush failed: {}", rec.name, e.error()))?;
        inner.sync_all()?;
        // inner is dropped here so Windows AV/indexer can finish scanning before rename
    }

    if written != rec.size {
        bail!("{}: expected {} bytes, got {written}", rec.name, rec.size);
    }
    if verify {
        let actual: [u8; 32] = hasher.finalize().into();
        if actual != rec.sha256 {
            bail!(
                "{}: SHA-256 differs from the container record (corrupt container)",
                rec.name
            );
        }
    }

    atomic_replace(&tmp_path, dest).with_context(|| {
        format!(
            "{}: could not finalize extracted file (close other programs using that folder and retry)",
            rec.name
        )
    })?;
    guard.disarm();
    Ok(written)
}

fn is_retryable_replace_error(err: &io::Error) -> bool {
    if err.kind() == io::ErrorKind::PermissionDenied {
        return true;
    }
    #[cfg(windows)]
    {
        if matches!(err.raw_os_error(), Some(5 | 32)) {
            return true;
        }
    }
    #[cfg(unix)]
    {
        if matches!(err.raw_os_error(), Some(1 | 13 | 16)) {
            return true;
        }
    }
    false
}

/// Atomically moves `src` onto `dest`, retrying transient Windows AV/indexer locks before falling
/// back to copy + unlink.
pub fn atomic_replace(src: &Path, dest: &Path) -> io::Result<()> {
    let mut delay = Duration::from_millis(50);
    let mut last_err: Option<io::Error> = None;

    for _ in 0..10 {
        match fs::rename(src, dest) {
            Ok(()) => return Ok(()),
            Err(err) => {
                if !is_retryable_replace_error(&err) {
                    return Err(err);
                }
                last_err = Some(err);
                thread::sleep(delay);
                delay = (delay * 2).min(Duration::from_secs(1));
            }
        }
    }

    // Fallback when rename stays denied: unlink dest (with retries), copy over, then remove temp.
    if dest.exists() {
        for _ in 0..5 {
            match fs::remove_file(dest) {
                Ok(()) => break,
                Err(_) => thread::sleep(Duration::from_millis(100)),
            }
        }
    }
    match fs::copy(src, dest) {
        Ok(_) => {
            let _ = fs::remove_file(src);
            Ok(())
        }
        Err(copy_err) => Err(last_err.unwrap_or(copy_err)),
    }
}

use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::index::{RomfsFileEntry, RomfsManifest};

pub const ROMFS_ALIGN: u64 = 16;
const COPY_CHUNK: usize = 8 << 20;
const PROGRESS_BYTES: u64 = 256 << 20;
const PROGRESS_INTERVAL: Duration = Duration::from_secs(3);
const ZEROS: [u8; 16] = [0u8; 16];

pub const PACKED_SOURCE_DESC: &str = "packed from a loose RomFS folder; no NCA hash tree checked";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PackRomfsReport {
    pub file_count: usize,
    pub total_bytes: u64,
    pub romfs_sha256: String,
    pub image_path: PathBuf,
    pub index_path: PathBuf,
    pub elapsed_ms: u128,
}

fn walk_loose_romfs(
    dir: &Path,
    rel_prefix: &str,
    out: &mut Vec<(String, PathBuf)>,
) -> Result<()> {
    let mut subdirs: Vec<(String, PathBuf)> = Vec::new();
    let mut files: Vec<(String, PathBuf)> = Vec::new();

    for entry_res in
        fs::read_dir(dir).with_context(|| format!("failed to read directory {}", dir.display()))?
    {
        let entry = entry_res?;
        let file_name = entry.file_name();
        let name = file_name
            .to_str()
            .ok_or_else(|| anyhow!("non-UTF-8 path inside RomFS: {:?}", entry.path()))?;
        let path = entry.path();
        let ft = entry.file_type()?;

        let is_dir = ft.is_dir();
        let is_file = if ft.is_file() {
            true
        } else if ft.is_symlink() {
            fs::metadata(&path).map(|m| m.is_file()).unwrap_or(false)
        } else {
            false
        };

        let rel = if rel_prefix.is_empty() {
            name.to_string()
        } else {
            format!("{rel_prefix}/{name}")
        };

        if is_dir {
            subdirs.push((rel, path));
        } else if is_file && !name.starts_with('.') {
            files.push((rel, path));
        }
    }

    subdirs.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
    out.extend(files);
    for (sub_rel, sub_path) in subdirs {
        walk_loose_romfs(&sub_path, &sub_rel, out)?;
    }
    Ok(())
}

/// Packs a loose RomFS directory into `out_dir/romfs.bin` (16-byte aligned entries in UTF-8 POSIX
/// path byte order) and `out_dir/index.json` matching `tools/pack_romfs.py` byte-for-byte.
pub fn pack_romfs(
    src_dir: impl AsRef<Path>,
    out_dir: impl AsRef<Path>,
) -> Result<PackRomfsReport> {
    let t0 = Instant::now();
    let src_dir = src_dir.as_ref();
    let out_dir = out_dir.as_ref();

    if !src_dir.is_dir() {
        bail!("RomFS source directory does not exist: {}", src_dir.display());
    }

    let mut files: Vec<(String, PathBuf)> = Vec::new();
    walk_loose_romfs(src_dir, "", &mut files)?;
    files.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));

    // Guard against accidentally wrapping an already-packed romfs.bin (missing index.json) or an unextracted archive (#18).
    if files.is_empty() {
        bail!(
            "RomFS source directory is empty: {}. Select your original .nup dump or an extracted loose romfs/ folder.",
            src_dir.display()
        );
    }
    if files.len() == 1 {
        let only = files[0].0.to_ascii_lowercase();
        if only == "romfs.bin"
            || only.ends_with(".nup")
            || only.ends_with(".nsp")
            || only.ends_with(".xci")
            || only.ends_with(".zip")
        {
            bail!(
                "RomFS folder {} contains only `{}` instead of extracted game files. \
                 If you have a .nup package, pick the .nup file directly; if you have a pre-packed romfs.bin, \
                 ensure index.json (or romfs-index.bin) is beside it or re-extract loose romfs/ files.",
                src_dir.display(),
                files[0].0
            );
        }
    }
    if src_dir.join("romfs.bin").is_file() && !src_dir.join("index.json").is_file() && files.len() <= 3 {
        bail!(
            "RomFS folder {} contains a pre-packed romfs.bin without index.json ({} files found). \
             Provide the original .nup file or loose extracted romfs/ files instead.",
            src_dir.display(),
            files.len()
        );
    }

    let total_files = files.len();
    let total_src_bytes: u64 = files
        .iter()
        .map(|(_, p)| fs::metadata(p).map(|m| m.len()).unwrap_or(0))
        .sum();
    if total_src_bytes >= (64 << 20) {
        eprintln!(
            "[pack-romfs] Packing {} files ({:.1} MiB) into {}...",
            total_files,
            total_src_bytes as f64 / (1024.0 * 1024.0),
            out_dir.display()
        );
    }

    fs::create_dir_all(out_dir)
        .with_context(|| format!("failed to create output directory {}", out_dir.display()))?;

    let image_path = out_dir.join("romfs.bin");
    let dst_file = File::create(&image_path)
        .with_context(|| format!("failed to create {}", image_path.display()))?;
    let mut dst = BufWriter::with_capacity(COPY_CHUNK, dst_file);

    let mut sha = Sha256::new();
    let mut entries: Vec<RomfsFileEntry> = Vec::with_capacity(files.len());
    let mut off: u64 = 0;
    let mut copied_total: u64 = 0;
    let mut last_report_bytes: u64 = 0;
    let mut last_report_time = Instant::now();
    let mut buf = vec![0u8; COPY_CHUNK];

    for (idx, (rel, full_path)) in files.into_iter().enumerate() {
        let pad = (ROMFS_ALIGN - (off % ROMFS_ALIGN)) % ROMFS_ALIGN;
        if pad > 0 {
            let pad_slice = &ZEROS[..pad as usize];
            dst.write_all(pad_slice)?;
            sha.update(pad_slice);
            off += pad;
        }

        let mut src = File::open(&full_path)
            .with_context(|| format!("failed to open {}", full_path.display()))?;
        let mut size: u64 = 0;
        loop {
            let n = src.read(&mut buf)?;
            if n == 0 {
                break;
            }
            dst.write_all(&buf[..n])?;
            sha.update(&buf[..n]);
            size += n as u64;
            copied_total += n as u64;
            if total_src_bytes >= (64 << 20)
                && (copied_total - last_report_bytes >= PROGRESS_BYTES
                    || last_report_time.elapsed() >= PROGRESS_INTERVAL)
            {
                let pct = (copied_total as f64 * 100.0 / total_src_bytes.max(1) as f64).min(100.0);
                eprintln!(
                    "[pack-romfs] {:.1} / {:.1} MiB ({:.1}%) — file {}/{} ({})",
                    copied_total as f64 / (1024.0 * 1024.0),
                    total_src_bytes as f64 / (1024.0 * 1024.0),
                    pct,
                    idx + 1,
                    total_files,
                    rel
                );
                last_report_bytes = copied_total;
                last_report_time = Instant::now();
            }
        }

        entries.push(RomfsFileEntry {
            path: rel,
            offset: off,
            size,
        });
        off += size;
    }

    dst.flush()
        .with_context(|| format!("failed to flush {}", image_path.display()))?;
    drop(dst);

    let total_bytes = off;
    let romfs_sha256 = hex::encode(sha.finalize());
    let file_count = entries.len();

    let manifest = RomfsManifest {
        status: "pass".to_string(),
        source: Some(PACKED_SOURCE_DESC.to_string()),
        romfs_sha256: romfs_sha256.clone(),
        romfs_size: total_bytes,
        files: entries,
    };

    let index_path = out_dir.join("index.json");
    let mut json = serde_json::to_string_pretty(&manifest)
        .context("failed to serialize RomFS index.json")?;
    json.push('\n');
    fs::write(&index_path, json.as_bytes())
        .with_context(|| format!("failed to write {}", index_path.display()))?;

    Ok(PackRomfsReport {
        file_count,
        total_bytes,
        romfs_sha256,
        image_path,
        index_path,
        elapsed_ms: t0.elapsed().as_millis(),
    })
}

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const HASH_CHUNK: usize = 4 << 20;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpectedManifest {
    #[serde(rename = "_comment", default)]
    pub comment: Option<String>,
    #[serde(default)]
    pub short_name: Option<String>,
    #[serde(default)]
    pub display_name: Option<String>,
    #[serde(default)]
    pub port_version: Option<String>,
    #[serde(default)]
    pub display_version: Option<String>,
    #[serde(default)]
    pub title_id: Option<String>,
    #[serde(default)]
    pub wraps: Vec<String>,
    pub exefs_sha256: BTreeMap<String, String>,
}

impl ExpectedManifest {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = fs::read_to_string(path)
            .with_context(|| format!("failed to read manifest {}", path.display()))?;
        Self::from_json_str(&text)
            .with_context(|| format!("failed to parse manifest {}", path.display()))
    }

    pub fn from_json_str(json: &str) -> Result<Self> {
        serde_json::from_str(json).context("invalid expected-*.json manifest")
    }

    /// Returns static NSO module names from `exefs_sha256` (all keys except `rtld` and `main.npdm`).
    pub fn static_modules(&self) -> Vec<&str> {
        self.exefs_sha256
            .keys()
            .map(String::as_str)
            .filter(|k| *k != "rtld" && *k != "main.npdm")
            .collect()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FileVerifyStatus {
    Ok,
    Missing,
    Mismatch,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileVerifyEntry {
    pub name: String,
    pub expected_sha256: String,
    pub actual_sha256: Option<String>,
    pub size: Option<u64>,
    pub status: FileVerifyStatus,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExefsVerifyReport {
    pub passed: bool,
    pub total_bytes: u64,
    pub entries: Vec<FileVerifyEntry>,
    pub elapsed_ms: u128,
}

impl ExefsVerifyReport {
    pub fn is_ok(&self) -> bool {
        self.passed
    }

    pub fn failures(&self) -> impl Iterator<Item = &FileVerifyEntry> {
        self.entries
            .iter()
            .filter(|e| e.status != FileVerifyStatus::Ok)
    }
}

fn hash_file(path: &Path) -> Result<(String, u64)> {
    let mut f = File::open(path)
        .with_context(|| format!("failed to open {} for hashing", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; HASH_CHUNK];
    let mut total: u64 = 0;
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    Ok((hex::encode(hasher.finalize()), total))
}

/// Verifies every file listed in `manifest.exefs_sha256` inside `exefs_dir` in parallel via rayon.
pub fn verify_exefs(
    exefs_dir: impl AsRef<Path>,
    manifest: &ExpectedManifest,
) -> Result<ExefsVerifyReport> {
    let t0 = Instant::now();
    let exefs_dir = exefs_dir.as_ref();
    if !exefs_dir.is_dir() {
        bail!("ExeFS directory does not exist: {}", exefs_dir.display());
    }

    let items: Vec<(&String, &String)> = manifest.exefs_sha256.iter().collect();

    let entries: Vec<FileVerifyEntry> = items
        .par_iter()
        .map(|(name, expected)| -> Result<FileVerifyEntry> {
            let file_path = exefs_dir.join(name.as_str());
            if !file_path.is_file() {
                return Ok(FileVerifyEntry {
                    name: (*name).clone(),
                    expected_sha256: expected.to_ascii_lowercase(),
                    actual_sha256: None,
                    size: None,
                    status: FileVerifyStatus::Missing,
                });
            }
            let (actual, size) = hash_file(&file_path)?;
            let expected_lower = expected.to_ascii_lowercase();
            let status = if actual == expected_lower {
                FileVerifyStatus::Ok
            } else {
                FileVerifyStatus::Mismatch
            };
            Ok(FileVerifyEntry {
                name: (*name).clone(),
                expected_sha256: expected_lower,
                actual_sha256: Some(actual),
                size: Some(size),
                status,
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let total_bytes: u64 = entries.iter().filter_map(|e| e.size).sum();
    let passed = entries.iter().all(|e| e.status == FileVerifyStatus::Ok);

    Ok(ExefsVerifyReport {
        passed,
        total_bytes,
        entries,
        elapsed_ms: t0.elapsed().as_millis(),
    })
}

/// Converts an uncompressed Nintendo Switch `NRO0` module image (captured at runtime via
/// `NS2_DUMP_NRO`) into a standard uncompressed `NSO0` binary suitable for static lifting and
/// runtime loading (e.g. Camelot's `basic.nrs` -> `exefs/subsdk0` in Mario Tennis Fever).
///
/// Mirrors `tools/universal_ns2_to_pc.py:nro_to_nso`: evaluates the standard uncompressed header
/// variants (`flags` `0x00`/`0x38`, with/without section SHA-256 digests) and selects the exact
/// variant matching `want_sha256` when supplied.
pub fn nro_to_nso(nro: &[u8], want_sha256: Option<&str>) -> Result<Vec<u8>> {
    if nro.len() < 0x80 || &nro[0x10..0x14] != b"NRO0" {
        bail!("input buffer does not carry a valid NRO0 header at +0x10");
    }
    let read_u32 = |off: usize| -> u32 {
        u32::from_le_bytes(nro[off..off + 4].try_into().unwrap())
    };
    let t_off = read_u32(0x20) as usize;
    let t_sz = read_u32(0x24) as usize;
    let r_off = read_u32(0x28) as usize;
    let r_sz = read_u32(0x2C) as usize;
    let d_off = read_u32(0x30) as usize;
    let d_sz = read_u32(0x34) as usize;
    let bss_sz = read_u32(0x38);
    let build_id = &nro[0x40..0x60];

    let check_range = |name: &str, off: usize, sz: usize| -> Result<&[u8]> {
        let end = off
            .checked_add(sz)
            .ok_or_else(|| anyhow::anyhow!("NRO0 {name} segment range overflow"))?;
        if end > nro.len() {
            bail!(
                "NRO0 {name} segment [{off:#x}..{end:#x}] exceeds NRO buffer length ({:#x})",
                nro.len()
            );
        }
        Ok(&nro[off..end])
    };
    let seg_t = check_range(".text", t_off, t_sz)?;
    let seg_r = check_range(".rodata", r_off, r_sz)?;
    let seg_d = check_range(".data", d_off, d_sz)?;

    let mut shas = [0u8; 96];
    shas[0..32].copy_from_slice(&Sha256::digest(seg_t));
    shas[32..64].copy_from_slice(&Sha256::digest(seg_r));
    shas[64..96].copy_from_slice(&Sha256::digest(seg_d));

    let mut candidates: Vec<Vec<u8>> = Vec::with_capacity(4);
    for flags_hash in [0x00u32, 0x38u32] {
        for with_shas in [false, true] {
            let mut out = Vec::with_capacity(0x100 + t_sz + r_sz + d_sz);
            let mut hdr = [0u8; 0x100];
            hdr[0x00..0x04].copy_from_slice(b"NSO0");
            let flags = if with_shas { flags_hash } else { 0 };
            hdr[0x0C..0x10].copy_from_slice(&flags.to_le_bytes());

            let put_u32 = |buf: &mut [u8], off: usize, v: u32| {
                buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
            };
            put_u32(&mut hdr, 0x10, 0x100);
            put_u32(&mut hdr, 0x14, t_off as u32);
            put_u32(&mut hdr, 0x18, t_sz as u32);
            put_u32(&mut hdr, 0x1C, 0);

            put_u32(&mut hdr, 0x20, (0x100 + t_sz) as u32);
            put_u32(&mut hdr, 0x24, r_off as u32);
            put_u32(&mut hdr, 0x28, r_sz as u32);
            put_u32(&mut hdr, 0x2C, 0);

            put_u32(&mut hdr, 0x30, (0x100 + t_sz + r_sz) as u32);
            put_u32(&mut hdr, 0x34, d_off as u32);
            put_u32(&mut hdr, 0x38, d_sz as u32);
            put_u32(&mut hdr, 0x3C, bss_sz);

            hdr[0x40..0x60].copy_from_slice(build_id);
            put_u32(&mut hdr, 0x60, t_sz as u32);
            put_u32(&mut hdr, 0x64, r_sz as u32);
            put_u32(&mut hdr, 0x68, d_sz as u32);
            if with_shas {
                hdr[0xA0..0x100].copy_from_slice(&shas);
            }
            out.extend_from_slice(&hdr);
            out.extend_from_slice(seg_t);
            out.extend_from_slice(seg_r);
            out.extend_from_slice(seg_d);
            candidates.push(out);
        }
    }

    if let Some(want) = want_sha256 {
        let want_lower = want.trim().to_ascii_lowercase();
        for cand in &candidates {
            let got = hex::encode(Sha256::digest(cand));
            if got == want_lower {
                return Ok(cand.clone());
            }
        }
    }
    Ok(candidates.swap_remove(1))
}

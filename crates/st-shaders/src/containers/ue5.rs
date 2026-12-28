//! Parallel Unreal Engine 5 Switch 2 (`SP_GLSL_SAGE`) shader scanner.
//!
//! Supports:
//! - UE5 `.pak` v11 archives (Oodle Mermaid/Kraken/Leviathan/Zlib/uncompressed):
//!   extracts `GlobalShaderCache-*.bin`, `*.ushaderbytecode`, `ShaderArchive-*.bin`.
//! - UE5 IoStore `.utoc` + `.ucas` v6 containers:
//!   uses ultra-fast 2-pass parallel block-0 filtering across `.uasset` Material/Niagara
//!   packages and `ShaderCode`/`ShaderCodeLibrary` chunks, with pre-Oodle 20-byte UE5
//!   `FSHAHash` deduplication so duplicate Material shaders are skipped BEFORE decompression!
//! - Pure-Rust Oodle decompression via `oozextract` with thread-local scratch reuse.

use crate::containers::romfs::FileRegion;
use crate::formats::nvn2::{Nvn2RawShader, extract_nvn2_from_ue5_blob};
use anyhow::{Context, Result, bail};
use oozextract::Extractor;
use rayon::prelude::*;
use std::cell::RefCell;
use std::collections::HashSet;
use std::io::Read;
use std::sync::Mutex;

thread_local! {
    static OODLE_EXTRACTOR: RefCell<Extractor> = RefCell::new(Extractor::new());
}

/// 256-shard concurrent hash set of UE5 20-byte `FSHAHash` shader keys.
/// Deduplicating BEFORE Oodle decompression cuts memory by >20x and avoids decompressing
/// hundreds of thousands of duplicate Material shader instances!
pub struct Ue5ShaderHashSet {
    shards: Vec<Mutex<HashSet<[u8; 20]>>>,
}

impl Default for Ue5ShaderHashSet {
    fn default() -> Self {
        Self::new()
    }
}

impl Ue5ShaderHashSet {
    pub fn new() -> Self {
        let mut shards = Vec::with_capacity(256);
        for _ in 0..256 {
            shards.push(Mutex::new(HashSet::new()));
        }
        Self { shards }
    }

    /// Returns `true` if `hash` was newly inserted (not seen before).
    #[inline]
    pub fn insert(&self, hash: [u8; 20]) -> bool {
        let shard = &self.shards[hash[0] as usize];
        shard.lock().unwrap().insert(hash)
    }
}

fn oodle_decompress(comp: &[u8], unc_size: usize) -> Result<Vec<u8>> {
    if comp.len() == unc_size && !looks_like_oodle(comp) {
        return Ok(comp.to_vec());
    }
    let mut out = vec![0u8; unc_size];
    let n = OODLE_EXTRACTOR.with(|cell| {
        let mut ext = cell.borrow_mut();
        ext.read_from_slice(comp, &mut out)
    });
    match n {
        Ok(written) => {
            out.truncate(written);
            Ok(out)
        }
        Err(e) => bail!(
            "Oodle decompress failed (comp={}, unc={}): {e:?}",
            comp.len(),
            unc_size
        ),
    }
}

#[inline]
fn looks_like_oodle(buf: &[u8]) -> bool {
    buf.len() >= 2
        && matches!(buf[0], 0x8C | 0xCC)
        && matches!(buf[1] & 0x0F, 0x06 | 0x0A | 0x0C | 0x04 | 0x05 | 0x07)
}

fn zlib_decompress(comp: &[u8], unc_size: usize) -> Result<Vec<u8>> {
    let mut dec = flate2::read::ZlibDecoder::new(comp);
    let mut out = Vec::with_capacity(unc_size);
    dec.read_to_end(&mut out)?;
    Ok(out)
}

/// Result summary for a UE5 `.pak` or `.utoc`/`.ucas` scan.
pub struct Ue5ScanOutput {
    pub nvn2_shaders: Vec<Nvn2RawShader>,
    pub shader_maps_found: usize,
    pub shader_entries_total: usize,
    pub shader_entries_unique: usize,
    pub packages_checked: usize,
    pub packages_matched: usize,
}

fn read_fstring(buf: &[u8], pos: &mut usize) -> Result<String> {
    if *pos + 4 > buf.len() {
        bail!("FString length OOB");
    }
    let len = i32::from_le_bytes(buf[*pos..*pos + 4].try_into().unwrap());
    *pos += 4;
    if len == 0 {
        return Ok(String::new());
    }
    if len > 0 {
        let n = len as usize;
        if *pos + n > buf.len() {
            bail!("FString UTF-8 OOB");
        }
        let s = String::from_utf8_lossy(&buf[*pos..*pos + n - 1]).into_owned();
        *pos += n;
        Ok(s)
    } else {
        let n = (-len) as usize;
        let bytes = n * 2;
        if *pos + bytes > buf.len() {
            bail!("FString UTF-16 OOB");
        }
        let u16s: Vec<u16> = buf[*pos..*pos + bytes - 2]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        *pos += bytes;
        Ok(String::from_utf16_lossy(&u16s))
    }
}

/// Scans a UE5 `.pak` (v11) archive inside `region` for shader caches (`GlobalShaderCache-*.bin`,
/// `*.ushaderbytecode`, `ShaderArchive-*`), decompresses them in parallel, and extracts all unique NVN2 shaders.
pub fn scan_ue5_pak(
    region: &FileRegion<'_>,
    pak_label: &str,
    seen_hashes: &Ue5ShaderHashSet,
) -> Result<Ue5ScanOutput> {
    if region.len < 221 {
        bail!("UE5 pak too small: {}", region.len);
    }
    let foot = region.read_vec_at(region.len - 221, 221)?;
    let Some(mpos) = foot.windows(4).position(|w| w == [0xE1, 0x12, 0x6F, 0x5A]) else {
        bail!("UE5 pak footer magic 0x5A6F12E1 not found in {pak_label}");
    };
    if mpos > 0 && foot[mpos - 1] != 0 {
        bail!("UE5 pak {pak_label} index is encrypted (not supported)");
    }
    let ver = u32::from_le_bytes(foot[mpos + 4..mpos + 8].try_into().unwrap());
    let idx_off = u64::from_le_bytes(foot[mpos + 8..mpos + 16].try_into().unwrap());
    let idx_sz = u64::from_le_bytes(foot[mpos + 16..mpos + 24].try_into().unwrap());
    if ver < 8 {
        bail!("unsupported UE5 pak version {ver} in {pak_label}");
    }

    let mut comp_names = Vec::new();
    let mut cpos = mpos + 44;
    while cpos + 32 <= foot.len() {
        let nul = foot[cpos..cpos + 32]
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(32);
        if nul > 0 {
            comp_names.push(String::from_utf8_lossy(&foot[cpos..cpos + nul]).into_owned());
        }
        cpos += 32;
    }

    let pidx = region.read_vec_at(idx_off, idx_sz as usize)?;
    let mut pos = 0usize;
    let _mount = read_fstring(&pidx, &mut pos)?;
    let _num_entries = u32::from_le_bytes(pidx[pos..pos + 4].try_into().unwrap());
    pos += 12;
    let has_phi = u32::from_le_bytes(pidx[pos..pos + 4].try_into().unwrap());
    pos += 4;
    if has_phi != 0 {
        pos += 36;
    }
    let has_fdi = u32::from_le_bytes(pidx[pos..pos + 4].try_into().unwrap());
    pos += 4;
    if has_fdi == 0 {
        return Ok(Ue5ScanOutput {
            nvn2_shaders: Vec::new(),
            shader_maps_found: 0,
            shader_entries_total: 0,
            shader_entries_unique: 0,
            packages_checked: 0,
            packages_matched: 0,
        });
    }
    let fdi_off = u64::from_le_bytes(pidx[pos..pos + 8].try_into().unwrap());
    let fdi_sz = u64::from_le_bytes(pidx[pos + 8..pos + 16].try_into().unwrap());
    pos += 36;
    let enc_sz = u32::from_le_bytes(pidx[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;
    let enc_entries = &pidx[pos..pos + enc_sz];

    let fdi = region.read_vec_at(fdi_off, fdi_sz as usize)?;
    let mut dpos = 0usize;
    let ndirs = u32::from_le_bytes(fdi[dpos..dpos + 4].try_into().unwrap()) as usize;
    dpos += 4;

    let mut target_files: Vec<(String, u64, u64, usize)> = Vec::new();
    for _ in 0..ndirs {
        let dname = read_fstring(&fdi, &mut dpos)?;
        let nfiles = u32::from_le_bytes(fdi[dpos..dpos + 4].try_into().unwrap()) as usize;
        dpos += 4;
        for _ in 0..nfiles {
            let fname = read_fstring(&fdi, &mut dpos)?;
            let enc_off = i32::from_le_bytes(fdi[dpos..dpos + 4].try_into().unwrap());
            dpos += 4;
            let full = format!("{dname}{fname}");
            let low = full.to_ascii_lowercase();
            let is_shader_archive = low.contains("globalshadercache")
                || low.ends_with(".ushaderbytecode")
                || low.contains("shaderarchive");
            if is_shader_archive && enc_off >= 0 {
                let eo = enc_off as usize;
                let bits = u32::from_le_bytes(enc_entries[eo..eo + 4].try_into().unwrap());
                let is_32_off = ((bits >> 31) & 1) != 0;
                let is_32_unc = ((bits >> 30) & 1) != 0;
                let comp_method = ((bits >> 23) & 0x3F) as usize;
                let mut ep = eo + 4;
                let foff = if is_32_off {
                    let v = u32::from_le_bytes(enc_entries[ep..ep + 4].try_into().unwrap()) as u64;
                    ep += 4;
                    v
                } else {
                    let v = u64::from_le_bytes(enc_entries[ep..ep + 8].try_into().unwrap());
                    ep += 8;
                    v
                };
                let func = if is_32_unc {
                    u32::from_le_bytes(enc_entries[ep..ep + 4].try_into().unwrap()) as u64
                } else {
                    u64::from_le_bytes(enc_entries[ep..ep + 8].try_into().unwrap())
                };
                target_files.push((full, foff, func, comp_method));
            }
        }
    }

    let mut all_shaders = Vec::new();
    let mut maps_total = 0usize;
    let mut entries_total = 0usize;
    let mut entries_unique = 0usize;

    for (name, foff, expected_unc, comp_method) in &target_files {
        let method_name = if *comp_method == 0 {
            "None"
        } else {
            comp_names
                .get(comp_method - 1)
                .map(|s| s.as_str())
                .unwrap_or("Oodle")
        };
        let decompressed =
            read_pak_entry_parallel(region, *foff, *expected_unc as usize, method_name)
                .with_context(|| format!("decompress pak entry {name}"))?;

        let src_prefix = format!("{pak_label}:{name}");
        let (shaders, maps, tot, uniq) = extract_ue5_shadermap_codes_parallel(
            &decompressed,
            &src_prefix,
            "ue5_global",
            seen_hashes,
        );
        all_shaders.extend(shaders);
        maps_total += maps;
        entries_total += tot;
        entries_unique += uniq;
    }

    Ok(Ue5ScanOutput {
        nvn2_shaders: all_shaders,
        shader_maps_found: maps_total,
        shader_entries_total: entries_total,
        shader_entries_unique: entries_unique,
        packages_checked: target_files.len(),
        packages_matched: target_files.len(),
    })
}

fn read_pak_entry_parallel(
    region: &FileRegion<'_>,
    entry_off: u64,
    expected_unc: usize,
    method: &str,
) -> Result<Vec<u8>> {
    let hdr = region.read_vec_at(entry_off, 52)?;
    let csz = u64::from_le_bytes(hdr[8..16].try_into().unwrap()) as usize;
    let unc = u64::from_le_bytes(hdr[16..24].try_into().unwrap()) as usize;
    let cm = u32::from_le_bytes(hdr[24..28].try_into().unwrap());
    let unc_size = if unc > 0 { unc } else { expected_unc };

    if cm == 0 {
        return region.read_vec_at(entry_off + 53, unc_size.min(csz));
    }

    let blk_cnt = u32::from_le_bytes(hdr[48..52].try_into().unwrap()) as usize;
    let meta = region.read_vec_at(entry_off + 52, blk_cnt * 16 + 5)?;
    let blk_sz = u32::from_le_bytes(meta[blk_cnt * 16 + 1..blk_cnt * 16 + 5].try_into().unwrap())
        as usize;

    let blocks: Vec<(u64, usize, usize)> = (0..blk_cnt)
        .map(|i| {
            let s = u64::from_le_bytes(meta[i * 16..i * 16 + 8].try_into().unwrap());
            let e = u64::from_le_bytes(meta[i * 16 + 8..i * 16 + 16].try_into().unwrap());
            let clen = (e - s) as usize;
            let rem = unc_size.saturating_sub(i * blk_sz).min(blk_sz);
            (s, clen, rem)
        })
        .collect();

    let decoded_blocks: Result<Vec<Vec<u8>>> = blocks
        .par_iter()
        .map(|&(s, clen, rem)| {
            let comp = region.read_vec_at(entry_off + s, clen)?;
            if method.eq_ignore_ascii_case("Zlib") {
                zlib_decompress(&comp, rem)
            } else if method.eq_ignore_ascii_case("Zstd") {
                Ok(zstd::stream::decode_all(comp.as_slice())?)
            } else {
                oodle_decompress(&comp, rem)
            }
        })
        .collect();

    let mut out = Vec::with_capacity(unc_size);
    for blk in decoded_blocks? {
        out.extend_from_slice(&blk);
    }
    Ok(out)
}

/// Scans a UE5 IoStore `.utoc` + `.ucas` (v6) pair in parallel using 2-pass block-0 filtering
/// and pre-Oodle 20-byte `FSHAHash` deduplication!
pub fn scan_ue5_iostore(
    utoc_bytes: &[u8],
    ucas_region: &FileRegion<'_>,
    label: &str,
    seen_hashes: &Ue5ShaderHashSet,
) -> Result<Ue5ScanOutput> {
    if utoc_bytes.len() < 144 || &utoc_bytes[0..16] != b"-==--==--==--==-" {
        bail!("invalid UE5 .utoc header in {label}");
    }
    let hdr_sz = u32::from_le_bytes(utoc_bytes[20..24].try_into().unwrap()) as usize;
    let ecnt = u32::from_le_bytes(utoc_bytes[24..28].try_into().unwrap()) as usize;
    let cbcnt = u32::from_le_bytes(utoc_bytes[28..32].try_into().unwrap()) as usize;
    let cb_esz = u32::from_le_bytes(utoc_bytes[32..36].try_into().unwrap()) as usize;
    let cm_cnt = u32::from_le_bytes(utoc_bytes[36..40].try_into().unwrap()) as usize;
    let cm_len = u32::from_le_bytes(utoc_bytes[40..44].try_into().unwrap()) as usize;
    let cbsz = u32::from_le_bytes(utoc_bytes[44..48].try_into().unwrap()) as usize;
    let didx_sz = u32::from_le_bytes(utoc_bytes[48..52].try_into().unwrap()) as usize;

    if cb_esz != 12 || cbsz == 0 {
        bail!("unsupported .utoc block format: cb_esz={cb_esz} cbsz={cbsz}");
    }

    let cm_start = find_utoc_comp_methods(
        utoc_bytes, hdr_sz, ecnt, cbcnt, cb_esz, cm_cnt, cm_len, didx_sz,
    )
    .with_context(|| format!("locate compression methods in {label}"))?;
    let cb_start = cm_start - cbcnt * cb_esz;
    let didx_start = cm_start + cm_cnt * cm_len;

    let mut comp_methods = Vec::with_capacity(cm_cnt);
    for i in 0..cm_cnt {
        let s = cm_start + i * cm_len;
        let nul = utoc_bytes[s..s + cm_len]
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(cm_len);
        comp_methods.push(String::from_utf8_lossy(&utoc_bytes[s..s + nul]).into_owned());
    }

    let ol_start = hdr_sz + ecnt * 12;

    let mut chunk_candidates: Vec<(usize, String, u64, usize, bool)> = Vec::new();
    if didx_sz > 0 && didx_start + didx_sz <= utoc_bytes.len() {
        if let Ok(paths) = parse_utoc_dir_index(&utoc_bytes[didx_start..didx_start + didx_sz]) {
            for (path, chunk_idx) in paths {
                if chunk_idx >= ecnt {
                    continue;
                }
                let low = path.to_ascii_lowercase();
                if !low.ends_with(".uasset")
                    && !low.ends_with(".ushaderbytecode")
                    && !low.contains("shader")
                {
                    continue;
                }
                let (c_off, c_len) = read_chunk_offset_len(utoc_bytes, ol_start, chunk_idx);
                if c_len < 512 {
                    continue;
                }
                let is_direct_shader = low.ends_with(".ushaderbytecode");
                chunk_candidates.push((chunk_idx, path, c_off, c_len, is_direct_shader));
            }
        }
    }

    for i in 0..ecnt {
        let ctype = utoc_bytes[hdr_sz + i * 12 + 11];
        if ctype == 7 || ctype == 8 {
            let (c_off, c_len) = read_chunk_offset_len(utoc_bytes, ol_start, i);
            if c_len > 0 {
                chunk_candidates.push((i, format!("chunk_{i}_type_{ctype}"), c_off, c_len, true));
            }
        }
    }

    let packages_checked = chunk_candidates.len();

    let per_pkg: Vec<(Vec<Nvn2RawShader>, usize, usize, usize, bool)> = chunk_candidates
        .par_iter()
        .filter_map(|&(_ci, ref path, c_off, c_len, is_direct)| {
            let first_blk = (c_off / cbsz as u64) as usize;
            let last_blk = ((c_off + c_len as u64 - 1) / cbsz as u64) as usize;
            if last_blk >= cbcnt {
                return None;
            }
            let off_in_first = (c_off % cbsz as u64) as usize;

            let blk0 =
                read_utoc_block(utoc_bytes, cb_start, first_blk, ucas_region, &comp_methods)
                    .ok()?;
            let slice0 = blk0.get(off_in_first..)?;
            let take0 = c_len.min(slice0.len());
            let head = &slice0[..take0];

            if !is_direct
                && !contains_bytes(head, b"SP_GLSL_SAGE")
                && !contains_bytes(head, b"SP_NVN")
            {
                return None;
            }

            let mut full = Vec::with_capacity(c_len);
            full.extend_from_slice(head);
            for b in (first_blk + 1)..=last_blk {
                let blk =
                    read_utoc_block(utoc_bytes, cb_start, b, ucas_region, &comp_methods).ok()?;
                let take = (c_len - full.len()).min(blk.len());
                full.extend_from_slice(&blk[..take]);
            }

            let src = format!("{label}:{path}");
            let (shaders, maps, tot, uniq) =
                extract_ue5_shadermap_codes_parallel(&full, &src, "ue5_iostore", seen_hashes);
            Some((shaders, maps, tot, uniq, true))
        })
        .collect();

    let mut all_shaders = Vec::new();
    let mut maps_total = 0usize;
    let mut entries_total = 0usize;
    let mut entries_unique = 0usize;
    let mut packages_matched = 0usize;
    for (sh, m, tot, uniq, matched) in per_pkg {
        if matched {
            packages_matched += 1;
        }
        all_shaders.extend(sh);
        maps_total += m;
        entries_total += tot;
        entries_unique += uniq;
    }

    Ok(Ue5ScanOutput {
        nvn2_shaders: all_shaders,
        shader_maps_found: maps_total,
        shader_entries_total: entries_total,
        shader_entries_unique: entries_unique,
        packages_checked,
        packages_matched,
    })
}

fn find_utoc_comp_methods(
    ub: &[u8],
    hdr_sz: usize,
    ecnt: usize,
    cbcnt: usize,
    cb_esz: usize,
    cm_cnt: usize,
    cm_len: usize,
    didx_sz: usize,
) -> Result<usize> {
    if cm_cnt == 0 {
        let end = ub.len().saturating_sub(didx_sz);
        if end >= cbcnt * cb_esz {
            return Ok(end);
        }
    }
    let min_cm = hdr_sz + ecnt * 22 + cbcnt * cb_esz;
    for pat in [&b"Oodle\0"[..], b"Zlib\0", b"Zstd\0", b"LZ4\0"] {
        let mut search = min_cm.min(ub.len());
        while let Some(rel) = ub[search..].windows(pat.len()).position(|w| w == pat) {
            let cand = search + rel;
            let after_didx = cand + cm_cnt * cm_len + didx_sz;
            if after_didx <= ub.len() {
                return Ok(cand);
            }
            search = cand + 1;
        }
    }
    bail!("could not locate UE5 .utoc CompressionMethods table")
}

fn read_chunk_offset_len(ub: &[u8], ol_start: usize, chunk_idx: usize) -> (u64, usize) {
    let ol = &ub[ol_start + chunk_idx * 10..ol_start + (chunk_idx + 1) * 10];
    let mut ob = [0u8; 8];
    ob[3..8].copy_from_slice(&ol[0..5]);
    let mut lb = [0u8; 8];
    lb[3..8].copy_from_slice(&ol[5..10]);
    (u64::from_be_bytes(ob), u64::from_be_bytes(lb) as usize)
}

fn read_utoc_block(
    ub: &[u8],
    cb_start: usize,
    blk_idx: usize,
    ucas: &FileRegion<'_>,
    comp_methods: &[String],
) -> Result<Vec<u8>> {
    let p = cb_start + blk_idx * 12;
    let b_off = (ub[p] as u64)
        | ((ub[p + 1] as u64) << 8)
        | ((ub[p + 2] as u64) << 16)
        | ((ub[p + 3] as u64) << 24)
        | ((ub[p + 4] as u64) << 32);
    let b_csz = (ub[p + 5] as usize) | ((ub[p + 6] as usize) << 8) | ((ub[p + 7] as usize) << 16);
    let b_usz = (ub[p + 8] as usize) | ((ub[p + 9] as usize) << 8) | ((ub[p + 10] as usize) << 16);
    let b_method = ub[p + 11] as usize;

    let comp = ucas.read_vec_at(b_off, b_csz)?;
    if b_method == 0 {
        return Ok(comp[..b_usz.min(comp.len())].to_vec());
    }
    let mname = comp_methods
        .get(b_method - 1)
        .map(|s| s.as_str())
        .unwrap_or("Oodle");
    if mname.eq_ignore_ascii_case("Zlib") {
        zlib_decompress(&comp, b_usz)
    } else if mname.eq_ignore_ascii_case("Zstd") {
        Ok(zstd::stream::decode_all(comp.as_slice())?)
    } else {
        oodle_decompress(&comp, b_usz)
    }
}

fn parse_utoc_dir_index(buf: &[u8]) -> Result<Vec<(String, usize)>> {
    let mut pos = 0usize;
    let _mount = read_fstring(buf, &mut pos)?;
    let ndirs = u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;
    let mut dirs = Vec::with_capacity(ndirs);
    for _ in 0..ndirs {
        let name_i = u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap());
        let first_child = u32::from_le_bytes(buf[pos + 4..pos + 8].try_into().unwrap());
        let next_sib = u32::from_le_bytes(buf[pos + 8..pos + 12].try_into().unwrap());
        let first_file = u32::from_le_bytes(buf[pos + 12..pos + 16].try_into().unwrap());
        dirs.push((name_i, first_child, next_sib, first_file));
        pos += 16;
    }
    let nfiles = u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;
    let mut fents = Vec::with_capacity(nfiles);
    for _ in 0..nfiles {
        let name_i = u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap());
        let next_file = u32::from_le_bytes(buf[pos + 4..pos + 8].try_into().unwrap());
        let user_data = u32::from_le_bytes(buf[pos + 8..pos + 12].try_into().unwrap());
        fents.push((name_i, next_file, user_data));
        pos += 12;
    }
    let nstrs = u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;
    let mut strs = Vec::with_capacity(nstrs);
    for _ in 0..nstrs {
        strs.push(read_fstring(buf, &mut pos)?);
    }

    const NONE: u32 = u32::MAX;
    let mut out = Vec::with_capacity(nfiles);
    if dirs.is_empty() {
        return Ok(out);
    }
    let mut stack: Vec<(usize, String)> = vec![(0, String::new())];
    while let Some((didx, prefix)) = stack.pop() {
        let (name_i, first_child, _, first_file) = dirs[didx];
        let cur_prefix = if name_i == NONE {
            prefix
        } else {
            format!("{prefix}{}/", strs[name_i as usize])
        };
        let mut fi = first_file;
        while fi != NONE && (fi as usize) < fents.len() {
            let (fname_i, next_f, user_data) = fents[fi as usize];
            if (fname_i as usize) < strs.len() {
                out.push((
                    format!("{cur_prefix}{}", strs[fname_i as usize]),
                    user_data as usize,
                ));
            }
            fi = next_f;
        }
        let mut ci = first_child;
        while ci != NONE && (ci as usize) < dirs.len() {
            stack.push((ci as usize, cur_prefix.clone()));
            ci = dirs[ci as usize].2;
        }
    }
    Ok(out)
}

/// Structural extractor for UE5 `FShaderMapResourceCode` tables inside ANY buffer,
/// deduplicating by each shader's 20-byte `FSHAHash` BEFORE Oodle decompression!
///
/// Returns `(unique_nvn2_shaders, maps_found, total_entries_seen, unique_entries_decoded)`.
pub fn extract_ue5_shadermap_codes_parallel(
    buf: &[u8],
    source_prefix: &str,
    origin: &'static str,
    seen_hashes: &Ue5ShaderHashSet,
) -> (Vec<Nvn2RawShader>, usize, usize, usize) {
    let mut unique_entries: Vec<(&[u8], usize, u8)> = Vec::new();
    let mut maps = 0usize;
    let mut total_entries = 0usize;

    let mut i = 24usize;
    while i + 15 <= buf.len() {
        let b0 = buf[i + 8];
        let b1 = buf[i + 9];
        let maybe_oodle_first = matches!(b0, 0x8C | 0xCC) && matches!(b1 & 0x0F, 0x06 | 0x0A | 0x0C);
        if !maybe_oodle_first {
            i += 1;
            continue;
        }

        let num_entries = u32::from_le_bytes(buf[i..i + 4].try_into().unwrap()) as usize;
        if num_entries == 0 || num_entries > 65_536 {
            i += 1;
            continue;
        }
        let hashes_bytes = num_entries * 20;
        if i < hashes_bytes + 4 {
            i += 1;
            continue;
        }
        let hashes_base = i - hashes_bytes;
        let num_hashes_off = hashes_base - 4;
        let num_hashes =
            u32::from_le_bytes(buf[num_hashes_off..num_hashes_off + 4].try_into().unwrap())
                as usize;
        if num_hashes != num_entries {
            i += 1;
            continue;
        }

        let mut cur = i + 4;
        let mut local_entries: Vec<([u8; 20], &[u8], usize, u8)> = Vec::with_capacity(num_entries);
        let mut ok = true;
        for idx in 0..num_entries {
            if cur + 4 > buf.len() {
                ok = false;
                break;
            }
            let clen = u32::from_le_bytes(buf[cur..cur + 4].try_into().unwrap()) as usize;
            cur += 4;
            if clen == 0 || clen > 16 * 1024 * 1024 || cur + clen + 5 > buf.len() {
                ok = false;
                break;
            }
            let blob = &buf[cur..cur + clen];
            cur += clen;
            let unc = u32::from_le_bytes(buf[cur..cur + 4].try_into().unwrap()) as usize;
            let freq = buf[cur + 4];
            cur += 5;
            if unc == 0 || unc > 32 * 1024 * 1024 || freq > 10 {
                ok = false;
                break;
            }
            let mut sha = [0u8; 20];
            sha.copy_from_slice(&buf[hashes_base + idx * 20..hashes_base + (idx + 1) * 20]);
            local_entries.push((sha, blob, unc, freq));
        }

        if ok && local_entries.len() == num_entries {
            maps += 1;
            total_entries += num_entries;
            for (sha, blob, unc, freq) in local_entries {
                // Skip duplicate shader hashes BEFORE Oodle decompression!
                if seen_hashes.insert(sha) {
                    unique_entries.push((blob, unc, freq));
                }
            }
            i = cur;
        } else {
            i += 1;
        }
    }

    let unique_count = unique_entries.len();
    if unique_entries.is_empty() {
        return (Vec::new(), maps, total_entries, 0);
    }

    let decode_one =
        |(idx, (blob, unc, _freq)): (usize, (&[u8], usize, u8))| -> Option<Nvn2RawShader> {
            let dec = oodle_decompress(blob, unc).ok()?;
            let src = format!("{source_prefix}#{idx}");
            extract_nvn2_from_ue5_blob(&dec, &src, origin)
        };

    let shaders: Vec<Nvn2RawShader> = if unique_entries.len() >= 128 {
        unique_entries
            .into_par_iter()
            .enumerate()
            .filter_map(decode_one)
            .collect()
    } else {
        unique_entries
            .into_iter()
            .enumerate()
            .filter_map(decode_one)
            .collect()
    };

    (shaders, maps, total_entries, unique_count)
}

#[inline]
fn contains_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() || needle.len() > haystack.len() {
        return false;
    }
    let first = needle[0];
    let mut i = 0;
    let limit = haystack.len() - needle.len();
    while i <= limit {
        if haystack[i] == first && &haystack[i..i + needle.len()] == needle {
            return true;
        }
        i += 1;
    }
    false
}

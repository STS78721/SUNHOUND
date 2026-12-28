//! Nintendo Switch / Switch 2 native shader container parsers:
//! - `BNSH` / `BFSHA` (supports both NVN1 `0x880` Maxwell AND NVN2 `0xC9` Ampere!)
//! - `SARC` archives (recursive, with embedded Zstd `.zs` + `ZsDic.pack.zs` dictionaries)
//! - `BAHS` (`.sharcb` agl shader packages)
//! - `SHN!` (`SHDROUNC` Shin'en shader containers)
//! - `NSO0` ExeFS module LZ4 decompression & embedded `BNSH` scan

use crate::formats::nvn2::{Nvn2RawShader, is_nvn2_control, parse_nvn2_control, validate_sm86_code};
use crate::formats::totksprg::{CONTROL_SIZE, GfxStage, ProgramRecord};
use anyhow::{Result, bail};
use std::collections::{HashMap, HashSet};

pub const ZSTD_MAGIC: [u8; 4] = [0x28, 0xB5, 0x2F, 0xFD];
pub const YAZ0_MAGIC: [u8; 4] = *b"Yaz0";
pub const NVN_CONTROL_MAGIC_BYTES: [u8; 4] = [0x34, 0x12, 0x76, 0x98];

/// Decompresses a Nintendo `Yaz0` compressed buffer (used by BotW `.sbfsha`, `.ssarc`, `.sblarc`, `.sesetlist`).
pub fn decompress_yaz0(raw: &[u8]) -> Result<Vec<u8>> {
    if raw.len() < 16 || raw[..4] != YAZ0_MAGIC {
        bail!("not a Yaz0 stream");
    }
    let uncomp_len = u32::from_be_bytes(raw[4..8].try_into().unwrap()) as usize;
    if uncomp_len > 512 * 1024 * 1024 {
        bail!("Yaz0 uncompressed size too large: {uncomp_len}");
    }
    let mut out = Vec::with_capacity(uncomp_len);
    let mut src = 16usize;
    let mut mask = 0u8;
    let mut header = 0u8;
    while out.len() < uncomp_len && src < raw.len() {
        if mask == 0 {
            header = raw[src];
            src += 1;
            mask = 0x80;
            if src >= raw.len() {
                break;
            }
        }
        if (header & mask) != 0 {
            out.push(raw[src]);
            src += 1;
        } else {
            if src + 1 >= raw.len() {
                break;
            }
            let b1 = raw[src] as usize;
            let b2 = raw[src + 1] as usize;
            src += 2;
            let dist = ((b1 & 0x0F) << 8) | b2;
            let count = if (b1 >> 4) == 0 {
                if src >= raw.len() {
                    break;
                }
                let n = (raw[src] as usize) + 0x12;
                src += 1;
                n
            } else {
                (b1 >> 4) + 2
            };
            let copy_dist = dist + 1;
            if copy_dist > out.len() {
                bail!("Yaz0 back-reference out of bounds: dist={copy_dist} > len={}", out.len());
            }
            let max_copy = count.min(uncomp_len - out.len());
            for _ in 0..max_copy {
                let b = out[out.len() - copy_dist];
                out.push(b);
            }
        }
        mask >>= 1;
    }
    if out.len() != uncomp_len {
        bail!("Yaz0 truncated output: got {} of {uncomp_len} bytes", out.len());
    }
    Ok(out)
}

/// A shader extracted from Nintendo native containers: either already Maxwell/NVN1 (`0x880`)
/// or raw Switch 2 NVN2 (`0xC9`) awaiting Ampere->Maxwell lowering.
#[derive(Debug, Clone)]
pub enum NintendoRawShader {
    Nvn1 {
        program: ProgramRecord,
        source: String,
        origin: &'static str,
    },
    Nvn2(Nvn2RawShader),
}

/// Optional Zstd dictionary map loaded from `Pack/ZsDic.pack.zs` (`dict_id -> raw dict bytes`).
pub type ZstdDictMap = HashMap<u32, Vec<u8>>;

/// Decompresses a Zstd frame (optionally using a dictionary from `Pack/ZsDic.pack.zs`).
pub fn decompress_zstd(raw: &[u8], dicts: Option<&ZstdDictMap>) -> Result<Vec<u8>> {
    if raw.len() < 4 || raw[..4] != ZSTD_MAGIC {
        return Ok(raw.to_vec());
    }
    let dict_id = zstd_safe::get_dict_id_from_frame(raw).map(|v| v.get()).unwrap_or(0);
    if dict_id != 0 {
        if let Some(map) = dicts
            && let Some(dict_bytes) = map.get(&dict_id)
        {
            let mut dec = zstd::bulk::Decompressor::with_dictionary(dict_bytes)?;
            let cap = zstd_safe::get_frame_content_size(raw)
                .ok()
                .flatten()
                .unwrap_or(16 * 1024 * 1024)
                .min(512 * 1024 * 1024) as usize;
            return Ok(dec.decompress(raw, cap)?);
        }
        bail!("missing Zstd dictionary id {dict_id}");
    }
    Ok(zstd::stream::decode_all(raw)?)
}

/// Parses a `Pack/ZsDic.pack.zs` archive into a `dict_id -> dict_bytes` table.
pub fn load_zsdic_pack(raw_zs: &[u8]) -> Result<ZstdDictMap> {
    let sarc_bytes = decompress_zstd(raw_zs, None)?;
    let members = parse_sarc(&sarc_bytes)?;
    let mut map = HashMap::new();
    for (_, data) in members {
        if let Some(id) = zstd_safe::get_dict_id_from_dict(data) {
            map.insert(id.get(), data.to_vec());
        }
    }
    Ok(map)
}

/// Parses a `SARC` archive (little- or big-endian) into `(member_name, slice)` pairs.
pub fn parse_sarc(data: &[u8]) -> Result<Vec<(String, &[u8])>> {
    if data.len() < 20 || &data[0..4] != b"SARC" {
        bail!("not a SARC archive");
    }
    let le = &data[6..8] == b"\xff\xfe";
    let read_u16 = |o: usize| -> u16 {
        if le {
            u16::from_le_bytes(data[o..o + 2].try_into().unwrap())
        } else {
            u16::from_be_bytes(data[o..o + 2].try_into().unwrap())
        }
    };
    let read_u32 = |o: usize| -> u32 {
        if le {
            u32::from_le_bytes(data[o..o + 4].try_into().unwrap())
        } else {
            u32::from_be_bytes(data[o..o + 4].try_into().unwrap())
        }
    };
    let header_len = read_u16(4) as usize;
    let file_size = read_u32(8) as usize;
    let data_start = read_u32(12) as usize;
    if file_size > data.len()
        || header_len < 20
        || header_len + 12 > data.len()
        || &data[header_len..header_len + 4] != b"SFAT"
    {
        bail!("invalid SARC/SFAT header");
    }
    let count = read_u16(header_len + 6) as usize;
    let sfnt = header_len + 12 + count * 16;
    if sfnt + 8 > data.len() || &data[sfnt..sfnt + 4] != b"SFNT" {
        bail!("invalid SARC/SFNT header");
    }
    let names_base = sfnt + 8;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let ent = header_len + 12 + i * 16;
        let attr = read_u32(ent + 4);
        let lo = read_u32(ent + 8) as usize;
        let hi = read_u32(ent + 12) as usize;
        if (attr >> 24) != 1 || hi < lo {
            continue;
        }
        let name_off = names_base + ((attr & 0x00FF_FFFF) as usize) * 4;
        if name_off >= data_start || data_start + hi > data.len() {
            continue;
        }
        let nul = data[name_off..data_start]
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(0);
        let name = String::from_utf8_lossy(&data[name_off..name_off + nul]).into_owned();
        out.push((name, &data[data_start + lo..data_start + hi]));
    }
    Ok(out)
}

/// Decompresses the text, rodata, and data segments of a Switch `NSO0` ExeFS module.
pub fn decompress_nso(raw: &[u8]) -> Result<Vec<u8>> {
    if raw.len() < 0x100 || &raw[0..4] != b"NSO0" {
        bail!("not an NSO0 binary");
    }
    let flags = u32::from_le_bytes(raw[0x0C..0x10].try_into().unwrap());
    let mut out = Vec::new();
    for i in 0..3usize {
        let seg_off = 0x10 + i * 0x10;
        let file_off = u32::from_le_bytes(raw[seg_off..seg_off + 4].try_into().unwrap()) as usize;
        let dec_size =
            u32::from_le_bytes(raw[seg_off + 8..seg_off + 12].try_into().unwrap()) as usize;
        let comp_size =
            u32::from_le_bytes(raw[0x60 + i * 4..0x64 + i * 4].try_into().unwrap()) as usize;
        if file_off + comp_size > raw.len() {
            bail!("NSO0 segment {i} out of bounds");
        }
        let slice = &raw[file_off..file_off + comp_size];
        if (flags & (1 << i)) != 0 {
            let dec = lz4_flex::block::decompress(slice, dec_size)
                .map_err(|e| anyhow::anyhow!("NSO0 LZ4 segment {i}: {e}"))?;
            out.extend_from_slice(&dec);
        } else {
            out.extend_from_slice(slice);
        }
    }
    Ok(out)
}

/// Extracts shaders from a `BNSH` binary block (supports both NVN1 `0x880` and NVN2 `0xC9`).
pub fn extract_bnsh_shaders(
    data: &[u8],
    source: &str,
    origin: &'static str,
) -> Vec<NintendoRawShader> {
    let mut out = Vec::new();
    if data.len() < 136 || &data[0..4] != b"BNSH" || &data[12..14] != b"\xff\xfe" || &data[96..100] != b"grsc" {
        return out;
    }
    let size = u32::from_le_bytes(data[28..32].try_into().unwrap()) as usize;
    let Some(data) = data.get(..size) else {
        return out;
    };
    let count = u32::from_le_bytes(data[124..128].try_into().unwrap()) as usize;
    let variations = u64::from_le_bytes(data[128..136].try_into().unwrap()) as usize;
    if variations
        .checked_add(count.saturating_mul(64))
        .is_none_or(|end| end > data.len())
    {
        return out;
    }

    // Offsets inside bnsh program table: VS=8, TCS=16, TES=24, GS=32, FS=40, CS=48
    let stage_slots: [(GfxStage, usize); 6] = [
        (GfxStage::Vs, 8),
        (GfxStage::Tcs, 16),
        (GfxStage::Tes, 24),
        (GfxStage::Gs, 32),
        (GfxStage::Fs, 40),
        (GfxStage::Cs, 48),
    ];

    for i in 0..count {
        let var_at = variations + i * 64 + 16;
        let program = u64::from_le_bytes(data[var_at..var_at + 8].try_into().unwrap()) as usize;
        if program + 56 > data.len() {
            continue;
        }
        for &(stage, rel) in &stage_slots {
            let offset =
                u64::from_le_bytes(data[program + rel..program + rel + 8].try_into().unwrap())
                    as usize;
            if offset == 0 || offset + 32 > data.len() {
                continue;
            }
            let control_off =
                u64::from_le_bytes(data[offset + 8..offset + 16].try_into().unwrap()) as usize;
            let code_off =
                u64::from_le_bytes(data[offset + 16..offset + 24].try_into().unwrap()) as usize;
            let code_size =
                u32::from_le_bytes(data[offset + 24..offset + 28].try_into().unwrap()) as usize;
            let control_size =
                u32::from_le_bytes(data[offset + 28..offset + 32].try_into().unwrap()) as usize;
            let (Some(ctl_slice), Some(code_slice)) = (
                data.get(control_off..control_off.saturating_add(control_size)),
                data.get(code_off..code_off.saturating_add(code_size)),
            ) else {
                continue;
            };

            // Switch 2 NVN2 inside BNSH (e.g., Donkey Kong Bananza, Mario Kart World, etc.)
            if is_nvn2_control(ctl_slice) {
                if let Some(info) = parse_nvn2_control(ctl_slice, Some(code_slice))
                    && validate_sm86_code(&info, code_slice)
                {
                    out.push(NintendoRawShader::Nvn2(Nvn2RawShader {
                        control: ctl_slice.to_vec(),
                        code: code_slice.to_vec(),
                        source: source.to_string(),
                        origin,
                    }));
                }
                continue;
            }

            // Switch 1 NVN1 Maxwell inside BNSH (0x880 control header)
            if ctl_slice.len() < CONTROL_SIZE || ctl_slice[..4] != NVN_CONTROL_MAGIC_BYTES {
                continue;
            }
            let mut control = [0u8; CONTROL_SIZE];
            control.copy_from_slice(&ctl_slice[..CONTROL_SIZE]);
            let c1_off = u32::from_le_bytes(control[0x700..0x704].try_into().unwrap()) as usize;
            let length = u32::from_le_bytes(control[0x704..0x708].try_into().unwrap()) as usize;
            let actual_nvn = u32::from_le_bytes(control[0x714..0x718].try_into().unwrap());
            if GfxStage::from_nvn_stage(actual_nvn) != Some(stage)
                || length == 0
                || length > code_slice.len()
                || c1_off > length
            {
                continue;
            }
            let code = code_slice[..length].to_vec();
            let c1 = code_slice[c1_off..length].to_vec();
            let gs_in = if stage == GfxStage::Gs { 4 } else { 0 };
            out.push(NintendoRawShader::Nvn1 {
                program: ProgramRecord::new(stage, control, code, c1, gs_in),
                source: source.to_string(),
                origin,
            });
        }
    }
    out
}

/// Extracts both NVN1 (Switch 1 Maxwell `0x880`/`0x88c`) and NVN2 (Switch 2 Ampere `0xC9`)
/// shaders from an agl `.sharcb` (`BAHS`) package.
pub fn extract_sharcb_shaders(data: &[u8], source: &str) -> Vec<NintendoRawShader> {
    let mut out = Vec::new();
    if data.len() < 32 || &data[0..4] != b"BAHS" {
        return out;
    }
    let start = u32::from_le_bytes(data[20..24].try_into().unwrap()) as usize;
    let pool_size = u32::from_le_bytes(data[24..28].try_into().unwrap()) as usize;
    let pool = u32::from_le_bytes(data[28..32].try_into().unwrap()) as usize;
    if start < 32 || start > pool || pool.saturating_add(pool_size) > data.len() {
        return out;
    }
    // 1. Switch 1 NVN1 Maxwell records (`ctl_size == 0x880 | 0x88c`)
    for size_pat in [[0x80u8, 0x08, 0x00, 0x00], [0x8Cu8, 0x08, 0x00, 0x00]] {
        let mut at = start;
        while let Some(rel) = data[at..pool].windows(4).position(|w| w == size_pat) {
            let hit = at + rel;
            at = hit + 4;
            if hit < start + 8 || (hit - 8) % 4 != 0 {
                continue;
            }
            let rec = hit - 8;
            let code_off = u64::from_le_bytes(data[rec..rec + 8].try_into().unwrap()) as usize;
            let rel_ctl = i32::from_le_bytes(data[rec + 12..rec + 16].try_into().unwrap()) as isize;
            let ctl_at = match (rec as isize).checked_add(rel_ctl) {
                Some(v) if v >= start as isize => v as usize,
                _ => continue,
            };
            if ctl_at + CONTROL_SIZE > pool || code_off >= pool_size {
                continue;
            }
            let ctl_slice = &data[ctl_at..ctl_at + CONTROL_SIZE];
            if ctl_slice[..4] != NVN_CONTROL_MAGIC_BYTES || is_nvn2_control(ctl_slice) {
                continue;
            }
            let mut control = [0u8; CONTROL_SIZE];
            control.copy_from_slice(ctl_slice);
            let c1_off = u32::from_le_bytes(control[0x700..0x704].try_into().unwrap()) as usize;
            let length = u32::from_le_bytes(control[0x704..0x708].try_into().unwrap()) as usize;
            let actual_nvn = u32::from_le_bytes(control[0x714..0x718].try_into().unwrap());
            let Some(stage) = GfxStage::from_nvn_stage(actual_nvn) else {
                continue;
            };
            if length == 0 || length > pool_size - code_off || c1_off > length {
                continue;
            }
            let code = data[pool + code_off..pool + code_off + length].to_vec();
            let c1 = code[c1_off..length].to_vec();
            let gs_in = if stage == GfxStage::Gs { 4 } else { 0 };
            out.push(NintendoRawShader::Nvn1 {
                program: ProgramRecord::new(stage, control, code, c1, gs_in),
                source: source.to_string(),
                origin: "sharcb",
            });
        }
    }

    // 2. Switch 2 NVN2 Ampere records (`<u64 code_off, u32 ctl_size, i32 rel_ctl>` pointing to 0xC9 header)
    let mut seen_nvn2: HashSet<(usize, usize, usize)> = HashSet::new();
    let rec_end = pool.saturating_sub(16);
    let mut rec = (start + 3) & !3;
    while rec <= rec_end {
        let ctl_size = u32::from_le_bytes(data[rec + 8..rec + 12].try_into().unwrap()) as usize;
        if (0x68..=0x10000).contains(&ctl_size) {
            let rel_ctl =
                i32::from_le_bytes(data[rec + 12..rec + 16].try_into().unwrap()) as isize;
            if let Some(ctl_at) = (rec as isize)
                .checked_add(rel_ctl)
                .and_then(|v| (v >= start as isize).then_some(v as usize))
                && ctl_at.checked_add(ctl_size).is_some_and(|e| e <= pool)
            {
                let ctl_slice = &data[ctl_at..ctl_at + ctl_size];
                if is_nvn2_control(ctl_slice) {
                    let code_off =
                        u64::from_le_bytes(data[rec..rec + 8].try_into().unwrap()) as usize;
                    if code_off < pool_size {
                        let avail = &data[pool + code_off..pool + pool_size];
                        if let Some(info) = parse_nvn2_control(ctl_slice, Some(avail)) {
                            let blob_len = info.total_code_blob_bytes as usize;
                            if blob_len > 0
                                && blob_len <= avail.len()
                                && validate_sm86_code(&info, &avail[..blob_len])
                                && seen_nvn2.insert((ctl_at, code_off, blob_len))
                            {
                                out.push(NintendoRawShader::Nvn2(Nvn2RawShader {
                                    control: ctl_slice.to_vec(),
                                    code: avail[..blob_len].to_vec(),
                                    source: source.to_string(),
                                    origin: "sharcb",
                                }));
                            }
                        }
                    }
                }
            }
        }
        rec += 4;
    }
    out
}

/// Extracts Shin'en `SHN!` (`SHDROUNC`) shaders (e.g. Fast Fusion).
pub fn extract_shdr_shaders(data: &[u8], source: &str) -> Vec<NintendoRawShader> {
    let mut out = Vec::new();
    if data.len() < 68
        || &data[0..4] != b"SHN!"
        || !data[..data.len().min(256)]
            .windows(8)
            .any(|w| w == b"SHDROUNC")
    {
        return out;
    }
    let code_off = u32::from_le_bytes(data[36..40].try_into().unwrap()) as usize + 1;
    let raw_len = u32::from_le_bytes(data[40..44].try_into().unwrap()) as usize;
    if code_off >= data.len() {
        return out;
    }
    let code_len = if raw_len > 1 && code_off + raw_len - 1 <= data.len() {
        raw_len - 1
    } else {
        data.len() - code_off
    };
    let code = &data[code_off..code_off + code_len];
    if code.len() < 4 {
        return out;
    }
    let w0 = u32::from_le_bytes(code[0..4].try_into().unwrap());
    let gfx = ((w0 & 31) == 1 || (w0 & 31) == 2) && ((w0 >> 5) & 31) == 4;
    let (stage, nvn_stage) = if gfx {
        match (w0 >> 10) & 15 {
            0 | 1 => (GfxStage::Vs, 0u32),
            4 => (GfxStage::Gs, 2u32),
            _ => (GfxStage::Fs, 1u32),
        }
    } else {
        (GfxStage::Cs, 5u32)
    };
    let mut control = [0u8; CONTROL_SIZE];
    control[0x700..0x704].copy_from_slice(&(code.len() as u32).to_le_bytes());
    control[0x704..0x708].copy_from_slice(&(code.len() as u32).to_le_bytes());
    control[0x714..0x718].copy_from_slice(&nvn_stage.to_le_bytes());
    if stage == GfxStage::Cs {
        control[0x748..0x74C].copy_from_slice(&1u32.to_le_bytes());
        control[0x74C..0x750].copy_from_slice(&1u32.to_le_bytes());
        control[0x750..0x754].copy_from_slice(&1u32.to_le_bytes());
    }
    let gs_in = if stage == GfxStage::Gs { 4 } else { 0 };
    out.push(NintendoRawShader::Nvn1 {
        program: ProgramRecord::new(stage, control, code.to_vec(), Vec::new(), gs_in),
        source: source.to_string(),
        origin: "shdr",
    });
    out
}

/// Recursively scans an in-memory Nintendo asset buffer (`Zstd`, `SARC`, `BAHS`, `SHN!`, `BNSH`/`BFSHA`).
pub fn scan_nintendo_bytes(
    data: &[u8],
    source: &str,
    dicts: Option<&ZstdDictMap>,
) -> Vec<NintendoRawShader> {
    let mut out = Vec::new();
    visit_nintendo(data, source, dicts, 0, &mut out);
    out
}

fn visit_nintendo(
    data: &[u8],
    source: &str,
    dicts: Option<&ZstdDictMap>,
    depth: u8,
    out: &mut Vec<NintendoRawShader>,
) {
    if data.len() < 8 || depth > 5 {
        return;
    }
    if data[..4] == ZSTD_MAGIC {
        if let Ok(dec) = decompress_zstd(data, dicts) {
            visit_nintendo(&dec, source, dicts, depth + 1, out);
        }
        return;
    }
    if data[..4] == YAZ0_MAGIC {
        if let Ok(dec) = decompress_yaz0(data) {
            visit_nintendo(&dec, source, dicts, depth + 1, out);
        }
        return;
    }
    if &data[..4] == b"SHN!" {
        out.extend(extract_shdr_shaders(data, source));
        return;
    }
    if &data[..4] == b"BAHS" {
        out.extend(extract_sharcb_shaders(data, source));
        return;
    }
    if &data[..4] == b"SARC" {
        if let Ok(members) = parse_sarc(data) {
            for (name, slice) in members {
                let child = format!("{source}/{name}");
                visit_nintendo(slice, &child, dicts, depth + 1, out);
            }
        }
        return;
    }

    // Scan for embedded BNSH\0\0\0\0 blocks (BFSHA, standalone BNSH, effect/layout packs, NSOs)
    let mut pos = 0usize;
    while let Some(rel) = data[pos..].windows(8).position(|w| w == b"BNSH\0\0\0\0") {
        let at = pos + rel;
        if at + 32 > data.len() {
            break;
        }
        let sz = u32::from_le_bytes(data[at + 28..at + 32].try_into().unwrap()) as usize;
        if sz >= 136 && at + sz <= data.len() {
            let found = extract_bnsh_shaders(&data[at..at + sz], source, "bnsh");
            if !found.is_empty() {
                out.extend(found);
                pos = at + sz;
                continue;
            }
        }
        pos = at + 8;
    }
}

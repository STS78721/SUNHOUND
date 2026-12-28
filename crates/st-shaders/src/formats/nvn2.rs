//! NVN2 (`0x98761234`, version `0xC9`) Ampere SM86 shader validation, parsing,
//! and lowering into the synthetic `0x880` NVN1/Maxwell format expected by
//! `runtime/gfx_shader.c` and `ns2_xlate`.

use crate::formats::totksprg::{GfxStage, ProgramRecord};
use anyhow::Result;

pub const NVN_CONTROL_MAGIC: u32 = 0x9876_1234;
pub const NVN2_CONTROL_VERSION: u32 = 0xC9;
pub const NVN2_MAGIC_BYTES: [u8; 8] = [0x34, 0x12, 0x76, 0x98, 0xC9, 0x00, 0x00, 0x00];

/// Parsed metadata from an NVN2 control header (`magic == 0x98761234 && version == 0xC9`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Nvn2ControlInfo {
    pub control_size: u32,
    pub code_size: u32,
    pub c1_size: u32,
    pub c1_off: u32,
    pub c1_end: u32,
    pub total_code_blob_bytes: u32,
    pub nvn_stage: u8,
    pub gfx_stage: GfxStage,
    pub local_size: [u32; 3],
    pub shared_bytes: u32,
}

/// Raw extracted Switch 2 NVN2 shader stage before Ampere->Maxwell lowering.
#[derive(Debug, Clone)]
pub struct Nvn2RawShader {
    pub control: Vec<u8>,
    pub code: Vec<u8>,
    pub source: String,
    pub origin: &'static str,
}

/// Options controlling NVN2 -> Maxwell lowering.
#[derive(Debug, Clone, Copy, Default)]
pub struct Nvn2LowerOptions {
    /// When true, copies `control[0xb4..0xb5]` (separate textures/samplers) into
    /// `DKC1+20..21` (Star Fox / newer runtimes). False for YATMB v0.1.2.
    pub include_separate_samplers: bool,
}

/// Result of lowering an NVN2 Ampere SM86 shader (or wrapping an NVN1 Maxwell shader)
/// into the runtime `ProgramRecord` shape.
#[derive(Debug, Clone)]
pub struct LoweredShader {
    pub program: ProgramRecord,
    pub is_passthrough_gs: bool,
    pub geometry_input: u8,
    pub source: String,
    pub origin: &'static str,
}

/// Returns true if `buf` starts with an NVN2 control header (`0x98761234`, version `0xC9`).
#[inline]
pub fn is_nvn2_control(buf: &[u8]) -> bool {
    buf.len() >= 8 && buf[..8] == NVN2_MAGIC_BYTES
}

/// Validates and parses an NVN2 control header (matching `nvn2_sizes` / `nvn2_program_blob_bytes`
/// in `runtime/gfx_shader.c`).
pub fn parse_nvn2_control(control: &[u8], code: Option<&[u8]>) -> Option<Nvn2ControlInfo> {
    if control.len() < 0x68 || !is_nvn2_control(control) {
        return None;
    }
    let mut ctl_size = u32::from_le_bytes(control[0x30..0x34].try_into().unwrap());
    if ctl_size == 0 {
        ctl_size = 0xD8;
    }
    let code_size = u32::from_le_bytes(control[0x38..0x3C].try_into().unwrap());
    let c1_size = u32::from_le_bytes(control[0x3C..0x40].try_into().unwrap());
    let c1_off = u32::from_le_bytes(control[0x40..0x44].try_into().unwrap());
    let c1_end = u32::from_le_bytes(control[0x44..0x48].try_into().unwrap());

    if !(0x40..=0x400000).contains(&ctl_size) || code_size == 0 || code_size > 0x400000 {
        return None;
    }

    let mut total_blob = code_size;
    if c1_end > total_blob && c1_end - total_blob <= 0x10000 {
        total_blob = c1_end;
    }
    if c1_size != 0 && c1_size <= 0x10000 {
        if let Some(end2) = c1_off.checked_add(c1_size)
            && end2 > total_blob
            && end2 - total_blob <= 0x10000
        {
            total_blob = end2;
        }
    }

    let nvn_stage = control[0x56];
    let gfx_stage = if nvn_stage <= 5 {
        GfxStage::from_nvn_stage(nvn_stage as u32)?
    } else if let Some(cd) = code
        && cd.len() >= 4
    {
        let w0 = u32::from_le_bytes(cd[0..4].try_into().unwrap());
        let kind = w0 & 31;
        let ver = (w0 >> 5) & 31;
        if (kind == 1 || kind == 2) && ver == 4 {
            GfxStage::from_sph_type((w0 >> 10) & 15)?
        } else {
            return None;
        }
    } else {
        return None;
    };

    let local_size = [
        u32::from_le_bytes(control[0x58..0x5C].try_into().unwrap()),
        u32::from_le_bytes(control[0x5C..0x60].try_into().unwrap()),
        u32::from_le_bytes(control[0x60..0x64].try_into().unwrap()),
    ];
    let shared_bytes = u32::from_le_bytes(control[0x64..0x68].try_into().unwrap());

    Some(Nvn2ControlInfo {
        control_size: ctl_size,
        code_size,
        c1_size,
        c1_off,
        c1_end,
        total_code_blob_bytes: total_blob,
        nvn_stage,
        gfx_stage,
        local_size,
        shared_bytes,
    })
}

/// Checks if `code` has a plausible SM86 graphics SPH v4 header or compute instruction stream.
pub fn validate_sm86_code(info: &Nvn2ControlInfo, code: &[u8]) -> bool {
    if code.len() < 16 || (code.len() as u32) < info.code_size {
        return false;
    }
    let w0 = u32::from_le_bytes(code[0..4].try_into().unwrap());
    let is_sph_v4 = ((w0 & 31) == 1 || (w0 & 31) == 2) && ((w0 >> 5) & 31) == 4;
    if info.gfx_stage == GfxStage::Cs {
        // Compute shaders have no SPH header; code_size is a multiple of 16 bytes.
        !is_sph_v4 && info.code_size >= 16 && info.code_size % 16 == 0
    } else {
        // Graphics shaders start with a 0x80-byte SPH v4 header followed by 16-byte SM86 instructions.
        is_sph_v4 && info.code_size > 0x80
    }
}

/// Extracts `(code, control)` from a decompressed UE5 `SP_GLSL_SAGE` shader entry blob.
///
/// Layout inside UE5 Switch 2 shader code entries:
/// `[UE5 header/reflection...][u32 code_len][code[code_len]][u32 ctl_len][control[ctl_len]][tail]`
/// where `control` starts with `NVN2_MAGIC_BYTES` (`0x98761234, 0x000000C9`).
pub fn extract_nvn2_from_ue5_blob(
    blob: &[u8],
    source: &str,
    origin: &'static str,
) -> Option<Nvn2RawShader> {
    let mut search_from = 0usize;
    while let Some(rel) = blob[search_from..]
        .windows(8)
        .position(|w| w == NVN2_MAGIC_BYTES)
    {
        let ctl_at = search_from + rel;
        search_from = ctl_at + 8;

        if ctl_at < 8 || ctl_at + 0x68 > blob.len() {
            continue;
        }
        let declared_ctl_len =
            u32::from_le_bytes(blob[ctl_at - 4..ctl_at].try_into().unwrap()) as usize;
        if declared_ctl_len < 0x68
            || declared_ctl_len > 0x400000
            || ctl_at + declared_ctl_len > blob.len()
        {
            continue;
        }
        let ctl = &blob[ctl_at..ctl_at + declared_ctl_len];
        let Some(info) = parse_nvn2_control(ctl, None) else {
            continue;
        };

        // Back up by the exact code blob size right before the u32 ctl_len:
        // First try total_code_blob_bytes, then try reading backwards from known sizes.
        let code_end = ctl_at - 4;
        let mut candidate_lens = [
            info.total_code_blob_bytes as usize,
            info.c1_end as usize,
            info.code_size as usize,
            (info.total_code_blob_bytes as usize).next_multiple_of(0x100),
            (info.code_size as usize).next_multiple_of(0x100),
        ];
        // Also scan for an exact TArray<uint8> length prefix in [0..code_end] if padded.
        let mut found_code: Option<&[u8]> = None;
        for &clen in &candidate_lens {
            if clen >= 16 && clen + 4 <= code_end {
                let len_at = code_end - clen - 4;
                let pref = u32::from_le_bytes(blob[len_at..len_at + 4].try_into().unwrap()) as usize;
                if pref == clen {
                    let cd = &blob[len_at + 4..code_end];
                    if validate_sm86_code(&info, cd) {
                        found_code = Some(cd);
                        break;
                    }
                }
            }
        }
        if found_code.is_none() {
            // Fallback: scan up to 4 KiB before code_end - total_blob for the TArray length prefix.
            let min_len = info.total_code_blob_bytes.max(info.code_size) as usize;
            let max_len = (min_len + 0x2000).min(code_end.saturating_sub(4));
            for clen in (min_len..=max_len).step_by(16) {
                let len_at = code_end - clen - 4;
                let pref = u32::from_le_bytes(blob[len_at..len_at + 4].try_into().unwrap()) as usize;
                if pref == clen {
                    let cd = &blob[len_at + 4..code_end];
                    if validate_sm86_code(&info, cd) {
                        found_code = Some(cd);
                        break;
                    }
                }
            }
        }
        let _ = &mut candidate_lens;

        if let Some(cd) = found_code {
            return Some(Nvn2RawShader {
                control: ctl.to_vec(),
                code: cd.to_vec(),
                source: source.to_string(),
                origin,
            });
        }
    }
    None
}

/// Generic heuristic scanner for raw contiguous NVN2 `(control + code)` or `(code + control)`
/// pairs inside an arbitrary byte slice.
pub fn scan_raw_nvn2_in_slice(
    data: &[u8],
    source: &str,
    origin: &'static str,
) -> Vec<Nvn2RawShader> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while let Some(rel) = data[pos..].windows(8).position(|w| w == NVN2_MAGIC_BYTES) {
        let at = pos + rel;
        pos = at + 8;
        let Some(info) = parse_nvn2_control(&data[at..], None) else {
            continue;
        };
        let ctl_sz = info.control_size as usize;
        let blob_sz = info.total_code_blob_bytes as usize;
        if at + ctl_sz > data.len() {
            continue;
        }
        let ctl = &data[at..at + ctl_sz];

        // Case 1: code immediately follows control (or aligned to 0x100 after control)
        for code_start in [at + ctl_sz, (at + ctl_sz).next_multiple_of(0x100)] {
            if code_start + blob_sz <= data.len() {
                let cd = &data[code_start..code_start + blob_sz];
                if validate_sm86_code(&info, cd) {
                    out.push(Nvn2RawShader {
                        control: ctl.to_vec(),
                        code: cd.to_vec(),
                        source: source.to_string(),
                        origin,
                    });
                    pos = (code_start + blob_sz).max(pos);
                    break;
                }
            }
        }
    }
    out
}

/// Lowers a raw Switch 2 NVN2 Ampere SM86 shader into a runtime-ready Maxwell `LoweredShader`
/// using the pure-Rust `st-sm86` lowerer (100% byte-identical to `runtime/nvn2_lower.cpp`).
pub fn lower_nvn2_to_maxwell(
    raw: &Nvn2RawShader,
    opts: Nvn2LowerOptions,
) -> Result<LoweredShader> {
    let cfg = st_sm86::Nvn2LowerConfig {
        include_separate_samplers: opts.include_separate_samplers,
        native_redux: false,
    };
    let lowered = st_sm86::lower_nvn2_shader(&raw.control, &raw.code, cfg)
        .map_err(|e| anyhow::anyhow!("nvn2_lower failed for {}: {e}", raw.source))?;
    let stage = GfxStage::from_u32(lowered.stage as u32)
        .ok_or_else(|| anyhow::anyhow!("invalid lowered stage {:?}", lowered.stage))?;

    Ok(LoweredShader {
        program: ProgramRecord {
            stage,
            code_hash: lowered.code_hash,
            control: lowered.control,
            code: lowered.code,
            c1: lowered.c1,
        },
        is_passthrough_gs: lowered.is_passthrough_gs,
        geometry_input: lowered.geometry_input,
        source: raw.source.clone(),
        origin: raw.origin,
    })
}

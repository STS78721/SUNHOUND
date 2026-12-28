//! Exact binary codecs for the Switch 2 recompilation runtime shader files
//! (`runtime/gfx_shader.c`):
//! - `TOTKSPRG` v1 (`seed-programs.bin` / `shader-programs.bin`)
//! - `TOTKSANS` v1 & v2 (`seed-answers.bin` / `shader-answers.bin`)
//! - `TOTKSPRP` v1 (`shader-prepared.bin`)

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::Write;
use std::path::Path;

pub const CONTROL_SIZE: usize = 0x880;
pub const PRG_MAGIC: &[u8; 8] = b"TOTKSPRG";
pub const PRG_VERSION: u32 = 1;
pub const PRG_HEAD: usize = 12 + 32 + CONTROL_SIZE;

pub const ANS_MAGIC: &[u8; 8] = b"TOTKSANS";
pub const ANS_VERSION_V1: u32 = 1;
pub const ANS_VERSION_V2: u32 = 2;
pub const ANS_PACKED_V1: usize = 147;
pub const ANS_PACKED_V2: usize = 148;
pub const ANS_REC_V1: usize = 4 + 32 + 32 + ANS_PACKED_V1 + 1; // 216
pub const ANS_REC_V2: usize = 4 + 32 + 32 + ANS_PACKED_V2 + 1; // 217

pub const PRP_MAGIC: &[u8; 8] = b"TOTKSPRP";
pub const PRP_VERSION: u32 = 1;
pub const PRP_REC: usize = 36;

pub const GFX_GEOMETRY_POINTS: u8 = 1;
pub const GFX_GEOMETRY_TRIANGLES: u8 = 4;
pub const GFX_GEOMETRY_VERSION: u32 = 1;
pub const GFX_GEOMETRY_PASSTHROUGH_VERSION: u32 = 2;
pub const NVN_GEOMETRY_CONTROL_OFFSET: usize = 0x800;

/// Runtime `GFX_STAGE_*` enum (`runtime/gfx.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[repr(u32)]
pub enum GfxStage {
    Vs = 0,
    Tcs = 1,
    Tes = 2,
    Gs = 3,
    Fs = 4,
    Cs = 5,
}

impl GfxStage {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Vs),
            1 => Some(Self::Tcs),
            2 => Some(Self::Tes),
            3 => Some(Self::Gs),
            4 => Some(Self::Fs),
            5 => Some(Self::Cs),
            _ => None,
        }
    }

    pub fn short_name(self) -> &'static str {
        match self {
            Self::Vs => "vs",
            Self::Tcs => "tcs",
            Self::Tes => "tes",
            Self::Gs => "gs",
            Self::Fs => "fs",
            Self::Cs => "cs",
        }
    }

    /// Maps NVN stage ID (as stored at `control+0x714` or NVN2 `control+0x56`)
    /// to `GFX_STAGE_*`.
    /// Note: NVN stage encoding is `0=VS, 1=FS, 2=GS, 3=TCS, 4=TES, 5=CS`.
    pub fn from_nvn_stage(nvn: u32) -> Option<Self> {
        match nvn {
            0 => Some(Self::Vs),
            1 => Some(Self::Fs),
            2 => Some(Self::Gs),
            3 => Some(Self::Tcs),
            4 => Some(Self::Tes),
            5 => Some(Self::Cs),
            _ => None,
        }
    }

    /// Maps Ampere/Maxwell SPH shader type (`(w0 >> 10) & 0xF`) to `GFX_STAGE_*`.
    pub fn from_sph_type(sph_type: u32) -> Option<Self> {
        match sph_type {
            1 => Some(Self::Vs),
            2 => Some(Self::Tcs),
            3 => Some(Self::Tes),
            4 => Some(Self::Gs),
            5 => Some(Self::Fs),
            _ => None,
        }
    }
}

/// Unpacked `GfxShaderAnswers` matching `pack_geometry_answers` in `runtime/gfx_shader.c`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct GfxShaderAnswers {
    pub tex_type: [u8; 32],
    pub img_type: [u8; 32],
    pub img_format: [u8; 32],
    pub attr_type: [u8; 32],
    pub frag_out_type: [u8; 8],
    pub local: [u16; 3],
    pub shared_bytes: u32,
    pub depth_minus_w: u8,
    pub geometry_input: u8,
}

impl Default for GfxShaderAnswers {
    fn default() -> Self {
        Self {
            tex_type: [0u8; 32],
            img_type: [0u8; 32],
            img_format: [0u8; 32],
            attr_type: [0u8; 32],
            frag_out_type: [0u8; 8],
            local: [0u16; 3],
            shared_bytes: 0,
            depth_minus_w: 0,
            geometry_input: 0,
        }
    }
}

impl GfxShaderAnswers {
    /// Builds default seed answers for a shader stage and `0x880` control block,
    /// matching `tools/prepare_shaders.py` (`tex[*]=2d`, CS `local` from `control+0x748`).
    pub fn default_for_stage(stage: GfxStage, control: &[u8; CONTROL_SIZE], geometry_input: u8) -> Self {
        let mut a = Self {
            tex_type: [4u8; 32], // 4 == Texture2D (unused slots are masked out by runtime)
            ..Self::default()
        };
        if stage == GfxStage::Cs {
            for i in 0..3 {
                let off = 0x748 + i * 4;
                let v = u32::from_le_bytes(control[off..off + 4].try_into().unwrap());
                a.local[i] = if v == 0 { 1 } else { v.min(u16::MAX as u32) as u16 };
            }
        }
        if stage == GfxStage::Gs {
            a.geometry_input = if geometry_input == 0 {
                GFX_GEOMETRY_TRIANGLES
            } else {
                geometry_input
            };
        }
        a
    }

    pub fn pack_v1(&self) -> [u8; ANS_PACKED_V1] {
        let mut out = [0u8; ANS_PACKED_V1];
        out[0..32].copy_from_slice(&self.tex_type);
        out[32..64].copy_from_slice(&self.img_type);
        out[64..96].copy_from_slice(&self.img_format);
        out[96..128].copy_from_slice(&self.attr_type);
        out[128..136].copy_from_slice(&self.frag_out_type);
        for i in 0..3 {
            out[136 + i * 2..138 + i * 2].copy_from_slice(&self.local[i].to_le_bytes());
        }
        out[142..146].copy_from_slice(&self.shared_bytes.to_le_bytes());
        out[146] = self.depth_minus_w;
        out
    }

    pub fn pack_v2(&self) -> [u8; ANS_PACKED_V2] {
        let mut out = [0u8; ANS_PACKED_V2];
        out[..ANS_PACKED_V1].copy_from_slice(&self.pack_v1());
        out[ANS_PACKED_V1] = self.geometry_input;
        out
    }

    pub fn unpack_v1(buf: &[u8]) -> Result<Self> {
        if buf.len() < ANS_PACKED_V1 {
            bail!("answers v1 slice too short: {}", buf.len());
        }
        let mut a = Self::default();
        a.tex_type.copy_from_slice(&buf[0..32]);
        a.img_type.copy_from_slice(&buf[32..64]);
        a.img_format.copy_from_slice(&buf[64..96]);
        a.attr_type.copy_from_slice(&buf[96..128]);
        a.frag_out_type.copy_from_slice(&buf[128..136]);
        for i in 0..3 {
            a.local[i] = u16::from_le_bytes(buf[136 + i * 2..138 + i * 2].try_into().unwrap());
        }
        a.shared_bytes = u32::from_le_bytes(buf[142..146].try_into().unwrap());
        a.depth_minus_w = buf[146];
        Ok(a)
    }

    pub fn unpack_v2(buf: &[u8]) -> Result<Self> {
        if buf.len() < ANS_PACKED_V2 {
            bail!("answers v2 slice too short: {}", buf.len());
        }
        let mut a = Self::unpack_v1(&buf[..ANS_PACKED_V1])?;
        a.geometry_input = buf[ANS_PACKED_V1];
        Ok(a)
    }
}

/// Computes the exact runtime `code_hash` matching `build_code_hash` in `runtime/gfx_shader.c`.
pub fn build_code_hash(
    stage: GfxStage,
    control: &[u8; CONTROL_SIZE],
    code: &[u8],
    c1: &[u8],
    geometry_input: u8,
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update((stage as u32).to_le_bytes());
    h.update(control);
    h.update((code.len() as u64).to_le_bytes());
    h.update(code);
    h.update((c1.len() as u32).to_le_bytes());
    h.update(c1);
    if stage == GfxStage::Gs {
        h.update(b"TKGS");
        let is_passthrough =
            &control[NVN_GEOMETRY_CONTROL_OFFSET..NVN_GEOMETRY_CONTROL_OFFSET + 8] == b"TKGSMETA";
        let ver = if is_passthrough {
            GFX_GEOMETRY_PASSTHROUGH_VERSION
        } else {
            GFX_GEOMETRY_VERSION
        };
        h.update(ver.to_le_bytes());
        h.update((geometry_input as u32).to_le_bytes());
    }
    h.finalize().into()
}

/// One record in `TOTKSPRG` (`seed-programs.bin` / `shader-programs.bin`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProgramRecord {
    pub stage: GfxStage,
    pub code_hash: [u8; 32],
    pub control: [u8; CONTROL_SIZE],
    pub code: Vec<u8>,
    pub c1: Vec<u8>,
}

impl ProgramRecord {
    /// Constructs a `ProgramRecord` and computes its exact runtime `code_hash`.
    /// For geometry shaders, pass non-zero `geometry_input` (e.g. `GFX_GEOMETRY_TRIANGLES`).
    pub fn new(
        stage: GfxStage,
        control: [u8; CONTROL_SIZE],
        code: Vec<u8>,
        c1: Vec<u8>,
        geometry_input: u8,
    ) -> Self {
        let code_hash = build_code_hash(stage, &control, &code, &c1, geometry_input);
        Self {
            stage,
            code_hash,
            control,
            code,
            c1,
        }
    }

    pub fn encoded_len(&self) -> usize {
        PRG_HEAD + self.code.len() + self.c1.len()
    }

    pub fn encode_into(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&(self.stage as u32).to_le_bytes());
        out.extend_from_slice(&(self.code.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.c1.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.code_hash);
        out.extend_from_slice(&self.control);
        out.extend_from_slice(&self.code);
        out.extend_from_slice(&self.c1);
    }
}

/// One record in `TOTKSANS` (`seed-answers.bin` / `shader-answers.bin`), normalized to v2.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeedAnswerRecord {
    pub stage: GfxStage,
    pub code_hash: [u8; 32],
    pub input_id: [u8; 32],
    pub answers: GfxShaderAnswers,
    pub priority: u8,
}

impl SeedAnswerRecord {
    pub fn encode_v2_into(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&(self.stage as u32).to_le_bytes());
        out.extend_from_slice(&self.code_hash);
        out.extend_from_slice(&self.input_id);
        out.extend_from_slice(&self.answers.pack_v2());
        out.push(self.priority);
    }
}

/// One record in `TOTKSPRP` (`shader-prepared.bin`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedRecord {
    pub stage: u8,
    pub priority: u8,
    pub input_id: [u8; 32],
}

/// Reads all complete records from a `TOTKSPRG` file (`shader-programs.bin` or `seed-programs.bin`).
pub fn read_programs_file(path: &Path) -> Result<Vec<ProgramRecord>> {
    let data = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    parse_programs_bytes(&data)
}

pub fn parse_programs_bytes(data: &[u8]) -> Result<Vec<ProgramRecord>> {
    if data.len() < 16 {
        bail!("TOTKSPRG file too short ({} bytes)", data.len());
    }
    if &data[0..8] != PRG_MAGIC {
        bail!("invalid TOTKSPRG magic: {:?}", &data[0..8]);
    }
    let version = u32::from_le_bytes(data[8..12].try_into().unwrap());
    let rec_size = u32::from_le_bytes(data[12..16].try_into().unwrap());
    if version != PRG_VERSION || rec_size != 0 {
        bail!("unsupported TOTKSPRG header: version={version} rec_size={rec_size}");
    }

    let mut records = Vec::new();
    let mut off = 16usize;
    while data.len() - off >= PRG_HEAD {
        let stage_raw = u32::from_le_bytes(data[off..off + 4].try_into().unwrap());
        let len = u32::from_le_bytes(data[off + 4..off + 8].try_into().unwrap()) as usize;
        let c1_len = u32::from_le_bytes(data[off + 8..off + 12].try_into().unwrap()) as usize;
        if len > (64 << 20) || c1_len > len {
            break;
        }
        let rec_total = match PRG_HEAD.checked_add(len).and_then(|v| v.checked_add(c1_len)) {
            Some(v) if v <= data.len() - off => v,
            _ => break,
        };
        let stage = GfxStage::from_u32(stage_raw)
            .with_context(|| format!("unknown GFX stage {stage_raw} at offset {off}"))?;
        let mut code_hash = [0u8; 32];
        code_hash.copy_from_slice(&data[off + 12..off + 44]);
        let mut control = [0u8; CONTROL_SIZE];
        control.copy_from_slice(&data[off + 44..off + 44 + CONTROL_SIZE]);
        let code_start = off + PRG_HEAD;
        let code = data[code_start..code_start + len].to_vec();
        let c1 = data[code_start + len..code_start + len + c1_len].to_vec();
        records.push(ProgramRecord {
            stage,
            code_hash,
            control,
            code,
            c1,
        });
        off += rec_total;
    }
    Ok(records)
}

/// Writes `TOTKSPRG` v1 atomically (write to `.tmp` then rename).
pub fn write_programs_file(path: &Path, records: &[ProgramRecord]) -> Result<usize> {
    let total_bytes: usize = 16 + records.iter().map(|r| r.encoded_len()).sum::<usize>();
    let mut buf = Vec::with_capacity(total_bytes);
    buf.extend_from_slice(PRG_MAGIC);
    buf.extend_from_slice(&PRG_VERSION.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    for rec in records {
        rec.encode_into(&mut buf);
    }
    write_atomic(path, &buf)?;
    Ok(buf.len())
}

/// Reads all complete records from a `TOTKSANS` v1 or v2 file, normalizing to v2.
pub fn read_answers_file(path: &Path) -> Result<Vec<SeedAnswerRecord>> {
    let data = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    parse_answers_bytes(&data)
}

pub fn parse_answers_bytes(data: &[u8]) -> Result<Vec<SeedAnswerRecord>> {
    if data.len() < 16 {
        bail!("TOTKSANS file too short ({} bytes)", data.len());
    }
    if &data[0..8] != ANS_MAGIC {
        bail!("invalid TOTKSANS magic: {:?}", &data[0..8]);
    }
    let version = u32::from_le_bytes(data[8..12].try_into().unwrap());
    let rec_size = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
    let is_v1 = version == ANS_VERSION_V1 && rec_size == ANS_REC_V1;
    let is_v2 = version == ANS_VERSION_V2 && rec_size == ANS_REC_V2;
    if !is_v1 && !is_v2 {
        bail!("unsupported TOTKSANS header: version={version} rec_size={rec_size}");
    }

    let count = (data.len() - 16) / rec_size;
    let mut records = Vec::with_capacity(count);
    for i in 0..count {
        let base = 16 + i * rec_size;
        let rec = &data[base..base + rec_size];
        let stage_raw = u32::from_le_bytes(rec[0..4].try_into().unwrap());
        let stage = GfxStage::from_u32(stage_raw)
            .with_context(|| format!("unknown GFX stage {stage_raw} at answer record {i}"))?;
        let mut code_hash = [0u8; 32];
        code_hash.copy_from_slice(&rec[4..36]);
        let mut input_id = [0u8; 32];
        input_id.copy_from_slice(&rec[36..68]);
        let answers = if is_v1 {
            GfxShaderAnswers::unpack_v1(&rec[68..68 + ANS_PACKED_V1])?
        } else {
            GfxShaderAnswers::unpack_v2(&rec[68..68 + ANS_PACKED_V2])?
        };
        let priority = rec[rec_size - 1];
        records.push(SeedAnswerRecord {
            stage,
            code_hash,
            input_id,
            answers,
            priority,
        });
    }
    Ok(records)
}

/// Writes `TOTKSANS` v2 (217-byte records) atomically.
pub fn write_answers_file(path: &Path, records: &[SeedAnswerRecord]) -> Result<usize> {
    let mut buf = Vec::with_capacity(16 + records.len() * ANS_REC_V2);
    buf.extend_from_slice(ANS_MAGIC);
    buf.extend_from_slice(&ANS_VERSION_V2.to_le_bytes());
    buf.extend_from_slice(&(ANS_REC_V2 as u32).to_le_bytes());
    for rec in records {
        rec.encode_v2_into(&mut buf);
    }
    write_atomic(path, &buf)?;
    Ok(buf.len())
}

/// Reads `TOTKSPRP` (`shader-prepared.bin`).
pub fn read_prepared_file(path: &Path) -> Result<Vec<PreparedRecord>> {
    let data = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    if data.len() < 16 {
        bail!("TOTKSPRP file too short ({} bytes)", data.len());
    }
    if &data[0..8] != PRP_MAGIC {
        bail!("invalid TOTKSPRP magic: {:?}", &data[0..8]);
    }
    let version = u32::from_le_bytes(data[8..12].try_into().unwrap());
    let rec_size = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
    if version != PRP_VERSION || rec_size != PRP_REC {
        bail!("unsupported TOTKSPRP header: version={version} rec_size={rec_size}");
    }
    let count = (data.len() - 16) / PRP_REC;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let base = 16 + i * PRP_REC;
        let mut input_id = [0u8; 32];
        input_id.copy_from_slice(&data[base + 4..base + 36]);
        out.push(PreparedRecord {
            stage: data[base],
            priority: data[base + 1],
            input_id,
        });
    }
    Ok(out)
}

/// Writes `TOTKSPRP` v1 (`shader-prepared.bin`) atomically.
pub fn write_prepared_file(path: &Path, records: &[PreparedRecord]) -> Result<usize> {
    let mut buf = Vec::with_capacity(16 + records.len() * PRP_REC);
    buf.extend_from_slice(PRP_MAGIC);
    buf.extend_from_slice(&PRP_VERSION.to_le_bytes());
    buf.extend_from_slice(&(PRP_REC as u32).to_le_bytes());
    for rec in records {
        buf.push(rec.stage);
        buf.push(rec.priority);
        buf.extend_from_slice(&[0u8; 2]);
        buf.extend_from_slice(&rec.input_id);
    }
    write_atomic(path, &buf)?;
    Ok(buf.len())
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    {
        let mut f = fs::File::create(&tmp).with_context(|| format!("create {}", tmp.display()))?;
        f.write_all(bytes)?;
        f.flush()?;
    }
    let _ = fs::remove_file(path);
    fs::rename(&tmp, path).with_context(|| format!("rename {} -> {}", tmp.display(), path.display()))?;
    Ok(())
}

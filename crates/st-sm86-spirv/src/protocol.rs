//! Exact `ns2_xlate.exe --serve` JSON protocol, NVN2 c0 layout accessor, and `.res.json` schema.

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};

pub const COMB_BASE: i32 = 0x20;
pub const IMG_BASE: i32 = 0x120;
pub const TEX_BASE: i32 = 0x168;
pub const SAMP_BASE: i32 = 0x568;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Stage {
    Vertex,
    Geometry,
    Fragment,
    Compute,
    Task,
    Mesh,
}

impl Stage {
    pub fn from_str(s: &str) -> Result<Self> {
        match s {
            "vs" => Ok(Self::Vertex),
            "gs" => Ok(Self::Geometry),
            "ps" => Ok(Self::Fragment),
            "cs" => Ok(Self::Compute),
            "task" => Ok(Self::Task),
            "mesh" => Ok(Self::Mesh),
            _ => bail!("unsupported stage: {s}"),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Vertex => "vs",
            Self::Geometry => "gs",
            Self::Fragment => "ps",
            Self::Compute => "cs",
            Self::Task => "task",
            Self::Mesh => "mesh",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AttrType {
    Float,
    Sint,
    Uint,
}

impl AttrType {
    pub fn from_str(s: &str) -> Self {
        match s {
            "sint" => Self::Sint,
            "uint" => Self::Uint,
            _ => Self::Float,
        }
    }
}

/// Bit-compatible with Ryujinx `SamplerType` enum.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SamplerType(pub u32);

impl SamplerType {
    pub const NONE: u32 = 0;
    pub const TEXTURE_1D: u32 = 1;
    pub const TEXTURE_BUFFER: u32 = 2;
    pub const TEXTURE_2D: u32 = 3;
    pub const TEXTURE_3D: u32 = 4;
    pub const TEXTURE_CUBE: u32 = 5;
    pub const MASK: u32 = 0xff;
    pub const ARRAY: u32 = 1 << 8;
    pub const MULTISAMPLE: u32 = 1 << 9;
    pub const SHADOW: u32 = 1 << 10;

    pub fn base(&self) -> u32 {
        self.0 & Self::MASK
    }
    pub fn is_array(&self) -> bool {
        (self.0 & Self::ARRAY) != 0
    }
    pub fn is_multisample(&self) -> bool {
        (self.0 & Self::MULTISAMPLE) != 0
    }
    pub fn is_shadow(&self) -> bool {
        (self.0 & Self::SHADOW) != 0
    }
    pub fn dims(&self) -> usize {
        match self.base() {
            Self::TEXTURE_1D | Self::TEXTURE_BUFFER => 1,
            Self::TEXTURE_2D => 2,
            Self::TEXTURE_3D | Self::TEXTURE_CUBE => 3,
            _ => 2,
        }
    }
}

/// Matches Ryujinx `TextureFormat` enum names exactly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TextureFormat {
    Unknown,
    R8Unorm,
    R8Snorm,
    R8Uint,
    R8Sint,
    R16Float,
    R16Unorm,
    R16Snorm,
    R16Uint,
    R16Sint,
    R32Float,
    R32Uint,
    R32Sint,
    R8G8Unorm,
    R8G8Snorm,
    R8G8Uint,
    R8G8Sint,
    R16G16Float,
    R16G16Unorm,
    R16G16Snorm,
    R16G16Uint,
    R16G16Sint,
    R32G32Float,
    R32G32Uint,
    R32G32Sint,
    R8G8B8A8Unorm,
    R8G8B8A8Snorm,
    R8G8B8A8Uint,
    R8G8B8A8Sint,
    R16G16B16A16Float,
    R16G16B16A16Unorm,
    R16G16B16A16Snorm,
    R16G16B16A16Uint,
    R16G16B16A16Sint,
    R32G32B32A32Float,
    R32G32B32A32Uint,
    R32G32B32A32Sint,
    R10G10B10A2Unorm,
    R10G10B10A2Uint,
    R11G11B10Float,
}

impl TextureFormat {
    pub fn from_name(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "r8unorm" => Self::R8Unorm,
            "r8snorm" => Self::R8Snorm,
            "r8uint" => Self::R8Uint,
            "r8sint" => Self::R8Sint,
            "r16float" => Self::R16Float,
            "r16unorm" => Self::R16Unorm,
            "r16snorm" => Self::R16Snorm,
            "r16uint" => Self::R16Uint,
            "r16sint" => Self::R16Sint,
            "r32float" => Self::R32Float,
            "r32uint" => Self::R32Uint,
            "r32sint" => Self::R32Sint,
            "r8g8unorm" => Self::R8G8Unorm,
            "r8g8snorm" => Self::R8G8Snorm,
            "r8g8uint" => Self::R8G8Uint,
            "r8g8sint" => Self::R8G8Sint,
            "r16g16float" => Self::R16G16Float,
            "r16g16unorm" => Self::R16G16Unorm,
            "r16g16snorm" => Self::R16G16Snorm,
            "r16g16uint" => Self::R16G16Uint,
            "r16g16sint" => Self::R16G16Sint,
            "r32g32float" => Self::R32G32Float,
            "r32g32uint" => Self::R32G32Uint,
            "r32g32sint" => Self::R32G32Sint,
            "r8g8b8a8unorm" => Self::R8G8B8A8Unorm,
            "r8g8b8a8snorm" => Self::R8G8B8A8Snorm,
            "r8g8b8a8uint" => Self::R8G8B8A8Uint,
            "r8g8b8a8sint" => Self::R8G8B8A8Sint,
            "r16g16b16a16float" => Self::R16G16B16A16Float,
            "r16g16b16a16unorm" => Self::R16G16B16A16Unorm,
            "r16g16b16a16snorm" => Self::R16G16B16A16Snorm,
            "r16g16b16a16uint" => Self::R16G16B16A16Uint,
            "r16g16b16a16sint" => Self::R16G16B16A16Sint,
            "r32g32b32a32float" => Self::R32G32B32A32Float,
            "r32g32b32a32uint" => Self::R32G32B32A32Uint,
            "r32g32b32a32sint" => Self::R32G32B32A32Sint,
            "r10g10b10a2unorm" => Self::R10G10B10A2Unorm,
            "r10g10b10a2uint" => Self::R10G10B10A2Uint,
            "r11g11b10float" => Self::R11G11B10Float,
            "unknown" => Self::Unknown,
            _ => Self::R8G8B8A8Unorm,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Unknown => "Unknown",
            Self::R8Unorm => "R8Unorm",
            Self::R8Snorm => "R8Snorm",
            Self::R8Uint => "R8Uint",
            Self::R8Sint => "R8Sint",
            Self::R16Float => "R16Float",
            Self::R16Unorm => "R16Unorm",
            Self::R16Snorm => "R16Snorm",
            Self::R16Uint => "R16Uint",
            Self::R16Sint => "R16Sint",
            Self::R32Float => "R32Float",
            Self::R32Uint => "R32Uint",
            Self::R32Sint => "R32Sint",
            Self::R8G8Unorm => "R8G8Unorm",
            Self::R8G8Snorm => "R8G8Snorm",
            Self::R8G8Uint => "R8G8Uint",
            Self::R8G8Sint => "R8G8Sint",
            Self::R16G16Float => "R16G16Float",
            Self::R16G16Unorm => "R16G16Unorm",
            Self::R16G16Snorm => "R16G16Snorm",
            Self::R16G16Uint => "R16G16Uint",
            Self::R16G16Sint => "R16G16Sint",
            Self::R32G32Float => "R32G32Float",
            Self::R32G32Uint => "R32G32Uint",
            Self::R32G32Sint => "R32G32Sint",
            Self::R8G8B8A8Unorm => "R8G8B8A8Unorm",
            Self::R8G8B8A8Snorm => "R8G8B8A8Snorm",
            Self::R8G8B8A8Uint => "R8G8B8A8Uint",
            Self::R8G8B8A8Sint => "R8G8B8A8Sint",
            Self::R16G16B16A16Float => "R16G16B16A16Float",
            Self::R16G16B16A16Unorm => "R16G16B16A16Unorm",
            Self::R16G16B16A16Snorm => "R16G16B16A16Snorm",
            Self::R16G16B16A16Uint => "R16G16B16A16Uint",
            Self::R16G16B16A16Sint => "R16G16B16A16Sint",
            Self::R32G32B32A32Float => "R32G32B32A32Float",
            Self::R32G32B32A32Uint => "R32G32B32A32Uint",
            Self::R32G32B32A32Sint => "R32G32B32A32Sint",
            Self::R10G10B10A2Unorm => "R10G10B10A2Unorm",
            Self::R10G10B10A2Uint => "R10G10B10A2Uint",
            Self::R11G11B10Float => "R11G11B10Float",
        }
    }

    pub fn spv_image_format(&self) -> u32 {
        // SPIR-V ImageFormat operands
        match self {
            Self::Unknown => 0,
            Self::R32G32B32A32Float => 1,
            Self::R16G16B16A16Float => 2,
            Self::R32Float => 3,
            Self::R8G8B8A8Unorm => 4,
            Self::R8G8B8A8Snorm => 5,
            Self::R32G32Float => 6,
            Self::R16G16Float => 7,
            Self::R11G11B10Float => 8,
            Self::R16Float => 9,
            Self::R16G16B16A16Unorm => 10,
            Self::R10G10B10A2Unorm => 11,
            Self::R16G16Unorm => 12,
            Self::R8G8Unorm => 13,
            Self::R16Unorm => 14,
            Self::R8Unorm => 15,
            Self::R16G16B16A16Snorm => 16,
            Self::R16G16Snorm => 17,
            Self::R8G8Snorm => 18,
            Self::R16Snorm => 19,
            Self::R8Snorm => 20,
            Self::R32G32B32A32Sint => 21,
            Self::R16G16B16A16Sint => 22,
            Self::R8G8B8A8Sint => 23,
            Self::R32Sint => 24,
            Self::R32G32Sint => 25,
            Self::R16G16Sint => 26,
            Self::R8G8Sint => 27,
            Self::R16Sint => 28,
            Self::R8Sint => 29,
            Self::R32G32B32A32Uint => 30,
            Self::R16G16B16A16Uint => 31,
            Self::R8G8B8A8Uint => 32,
            Self::R32Uint => 33,
            Self::R10G10B10A2Uint => 34,
            Self::R32G32Uint => 35,
            Self::R16G16Uint => 36,
            Self::R8G8Uint => 37,
            Self::R16Uint => 38,
            Self::R8Uint => 39,
        }
    }

    pub fn component_kind(&self) -> AttrType {
        match self {
            Self::R8Uint
            | Self::R16Uint
            | Self::R32Uint
            | Self::R8G8Uint
            | Self::R16G16Uint
            | Self::R32G32Uint
            | Self::R8G8B8A8Uint
            | Self::R16G16B16A16Uint
            | Self::R32G32B32A32Uint
            | Self::R10G10B10A2Uint => AttrType::Uint,
            Self::R8Sint
            | Self::R16Sint
            | Self::R32Sint
            | Self::R8G8Sint
            | Self::R16G16Sint
            | Self::R32G32Sint
            | Self::R8G8B8A8Sint
            | Self::R16G16B16A16Sint
            | Self::R32G32B32A32Sint => AttrType::Sint,
            _ => AttrType::Float,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Nvn2C0 {
    pub counts: [u32; 4], // [images, ubo, ssbo, textures]
    pub roots: [u32; 8],
    pub root_bytes: i32,
}

#[derive(Debug, Clone)]
pub struct GsConfig {
    pub version: u32,
    pub input_name: String,
    pub input_vertices: u32,
    pub output_name: String,
    pub invocations: u32,
    pub max_output_vertices: u32,
    pub passthrough_skip: Option<[u32; 8]>,
    pub passthrough_attributes: u32,
}

#[derive(Debug, Clone)]
pub struct JobConfig {
    pub key: String,
    pub stage: Stage,
    pub code_path: String,
    pub c1: Vec<u8>,
    pub tex: BTreeMap<i32, (String, bool)>, // slot -> (raw_type, unnormalized)
    pub img: BTreeMap<i32, (String, String)>, // slot -> (type, fmt)
    pub attr: [AttrType; 32],
    pub fout: [AttrType; 8],
    pub local: [u32; 3],
    pub shared_bytes: u32,
    pub early_fragment_tests: bool,
    pub softfloat64: bool,
    pub reduced: bool,
    pub sbuf_align: Option<u32>,
    pub subgroup: u32,
    pub gather_bias: u32,
    pub storage_candidates_version: u32,
    pub c0: Option<Nvn2C0>,
    pub gs: Option<GsConfig>,
    pub mkw_mode: bool,
    pub mesh_as_compute: bool,
    pub brx_remap: Vec<(u32, u32)>,
}

impl JobConfig {
    pub fn parse(job: &Map<String, Value>, code: &[u8]) -> Result<Self> {
        let key = job
            .get("key")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let stage_str = job
            .get("stage")
            .and_then(|v| v.as_str())
            .unwrap_or("vs");
        let stage = Stage::from_str(stage_str)?;
        let code_path = job
            .get("code")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let c1 = match job.get("c1").and_then(|v| v.as_str()) {
            Some(h) if !h.is_empty() => hex::decode(h)?,
            _ => Vec::new(),
        };

        let storage_candidates_version = match job.get("storage_candidates_version") {
            None => 0,
            Some(v) => {
                let n = v
                    .as_i64()
                    .ok_or_else(|| anyhow::anyhow!("unsupported storage_candidates_version; expected integer 0 or 1"))?;
                if n != 0 && n != 1 {
                    bail!("unsupported storage_candidates_version; expected integer 0 or 1");
                }
                n as u32
            }
        };

        let has_c0_arr = job.get("c0").map(|v| v.is_array()).unwrap_or(false);
        if storage_candidates_version == 1 && (stage != Stage::Compute || !has_c0_arr) {
            bail!("storage candidates v1 requires NVN 2 compute root layout version 2");
        }

        // Validate c0 layout
        let c0 = if let Some(c0_val) = job.get("c0") {
            if c0_val.is_null() {
                None
            } else {
                let ver = job.get("c0_version").and_then(|v| v.as_i64());
                let counts_arr = c0_val.as_array();
                let roots_arr = job.get("c0_roots").and_then(|v| v.as_array());
                if ver != Some(2)
                    || counts_arr.map(|a| a.len()) != Some(4)
                    || roots_arr.map(|a| a.len()) != Some(8)
                {
                    bail!("NVN 2 compute requires root layout version 2; regenerate shader inputs");
                }
                let mut counts = [0u32; 4];
                for (i, v) in counts_arr.unwrap().iter().enumerate() {
                    let n = v.as_i64().unwrap_or(-1);
                    if n < 0 {
                        bail!("NVN 2 compute parameter block exceeds the host layout");
                    }
                    counts[i] = n as u32;
                }
                let mut roots = [0u32; 8];
                let mut root_bytes: i32 = 0;
                for (i, v) in roots_arr.unwrap().iter().enumerate() {
                    let words = v.as_i64().unwrap_or(-1);
                    if words < 0 || words > 64 {
                        bail!("NVN 2 root table exceeds 64 words");
                    }
                    roots[i] = words as u32;
                    root_bytes += (((words as i32) + 3) & !3) * 4;
                }
                if counts[0] > 32
                    || counts[1] > 16
                    || counts[2] > 16
                    || counts[3] > 128
                    || 16
                        + root_bytes
                        + 16 * (counts[1] as i32 + counts[2] as i32)
                        + 8 * (counts[0] as i32 + counts[3] as i32)
                        > 0x800
                {
                    bail!("NVN 2 compute parameter block exceeds the host layout");
                }
                Some(Nvn2C0 {
                    counts,
                    roots,
                    root_bytes,
                })
            }
        } else {
            None
        };

        // Geometry stage validation matching Program.cs
        let gs = if stage == Stage::Geometry {
            let gv = job
                .get("geometry_version")
                .and_then(|v| v.as_i64())
                .filter(|&v| v == 1 || v == 2)
                .ok_or_else(|| anyhow::anyhow!("GS requires geometry_version integer 1 or 2"))?
                as u32;
            let gs_input = job
                .get("gs_input")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow::anyhow!("GS requires a supported gs_input topology"))?;
            let input_vertices = match gs_input {
                "points" => 1,
                "lines" => 2,
                "lines_adjacency" => 4,
                "triangles" => 3,
                "triangles_adjacency" => 6,
                _ => bail!("Unsupported GS input topology: {gs_input}"),
            };
            if code.len() < 0x60 || code.len() % 8 != 0 {
                bail!("GS requires a complete 0x50-byte SPH and instructions");
            }
            let word0 = u32::from_le_bytes([code[0], code[1], code[2], code[3]]);
            if ((word0 >> 10) & 15) != 4 {
                bail!("GS request requires a geometry SPH stage");
            }
            let passthrough = (word0 & (1 << 24)) != 0;
            if gv == 1 && passthrough {
                bail!("Passthrough GS requires explicit downstream varying linkage");
            }
            if gv == 1 && job.contains_key("gs_passthrough_skip") {
                bail!("Passthrough skip words require geometry_version 2");
            }
            if gv == 2 && !passthrough {
                bail!("geometry_version 2 requires a passthrough GS SPH");
            }
            let word2 = u32::from_le_bytes([code[8], code[9], code[10], code[11]]);
            let word3 = u32::from_le_bytes([code[12], code[13], code[14], code[15]]);
            let word4 = u32::from_le_bytes([code[16], code[17], code[18], code[19]]);
            let invocations = word2 >> 24;
            let max_output_vertices = word4 & 0xfff;
            if invocations == 0 || max_output_vertices == 0 {
                bail!("GS requires nonzero invocation and output vertex counts");
            }
            let output_name = match (word3 >> 24) & 15 {
                1 => "points",
                6 => "line_strip",
                7 => "triangle_strip",
                _ => bail!("Unsupported GS output topology"),
            }
            .to_string();

            let mut passthrough_skip = None;
            let mut passthrough_attributes = 0u32;
            if gv == 2 {
                if (word0 & 31) != 1 || ((word0 >> 5) & 31) != 3 {
                    bail!("Portable passthrough requires a Maxwell kind-1 version-3 SPH");
                }
                if gs_input != "triangles"
                    || output_name != "triangle_strip"
                    || invocations != 1
                    || max_output_vertices != 1
                {
                    bail!("Portable passthrough requires triangles, triangle strip, one invocation and raw maximum vertex count 1");
                }
                if job.contains_key("c0") || job.contains_key("c0_version") || job.contains_key("c0_roots") {
                    bail!("Portable passthrough does not accept a compute driver layout");
                }
                let skip_arr = job
                    .get("gs_passthrough_skip")
                    .and_then(|v| v.as_array())
                    .filter(|a| a.len() == 8)
                    .ok_or_else(|| anyhow::anyhow!("Portable passthrough requires exactly eight uint32 skip words"))?;
                let mut skip = [0u32; 8];
                for (i, v) in skip_arr.iter().enumerate() {
                    let n = v
                        .as_u64()
                        .filter(|&x| x <= u32::MAX as u64)
                        .ok_or_else(|| anyhow::anyhow!("Passthrough skip words must be uint32 integers"))?;
                    skip[i] = n as u32;
                }
                if skip[0] != 0x0fff_ffff || skip[5] != u32::MAX || skip[6] != u32::MAX || skip[7] != u32::MAX {
                    bail!("Portable passthrough requires full Position and no other builtin components");
                }
                for loc in 0..32usize {
                    let comps = (skip[1 + loc / 8] >> ((loc % 8) * 4)) & 15;
                    if comps != 0 && comps != 15 {
                        bail!("Portable passthrough requires whole user vec4 attributes");
                    }
                    if comps == 0 {
                        passthrough_attributes |= 1u32 << loc;
                    }
                }
                passthrough_skip = Some(skip);
            }
            Some(GsConfig {
                version: gv,
                input_name: gs_input.to_string(),
                input_vertices,
                output_name,
                invocations,
                max_output_vertices: if gv == 2 { 3 } else { max_output_vertices },
                passthrough_skip,
                passthrough_attributes,
            })
        } else {
            if job.contains_key("geometry_version")
                || job.contains_key("gs_input")
                || job.contains_key("gs_passthrough_skip")
            {
                bail!("Geometry fields require the GS stage");
            }
            if stage != Stage::Compute && code.len() >= 0x50 {
                let word0 = u32::from_le_bytes([code[0], code[1], code[2], code[3]]);
                if ((word0 >> 10) & 15) == 4 {
                    bail!("Geometry SPH requires the GS request contract");
                }
            }
            None
        };

        let mut tex = BTreeMap::new();
        if let Some(obj) = job.get("tex").and_then(|v| v.as_object()) {
            for (k, v) in obj {
                if let Ok(slot) = k.parse::<i32>() {
                    if let Some(s) = v.as_str() {
                        tex.insert(slot, (s.to_string(), false));
                    } else if let Some(o) = v.as_object() {
                        let t = o.get("type").and_then(|x| x.as_str()).unwrap_or("2d").to_string();
                        let un = o.get("unnormalized").and_then(|x| x.as_bool()).unwrap_or(false);
                        tex.insert(slot, (t, un));
                    }
                }
            }
        }

        let mut img = BTreeMap::new();
        if let Some(obj) = job.get("img").and_then(|v| v.as_object()) {
            for (k, v) in obj {
                if let Ok(slot) = k.parse::<i32>() {
                    if let Some(o) = v.as_object() {
                        let t = o.get("type").and_then(|x| x.as_str()).unwrap_or("2d").to_string();
                        let f = o.get("fmt").and_then(|x| x.as_str()).unwrap_or("R8G8B8A8Unorm").to_string();
                        img.insert(slot, (t, f));
                    } else if let Some(s) = v.as_str() {
                        img.insert(slot, (s.to_string(), "R8G8B8A8Unorm".to_string()));
                    }
                }
            }
        }

        let mut attr = [AttrType::Float; 32];
        if let Some(obj) = job.get("attr").and_then(|v| v.as_object()) {
            for (k, v) in obj {
                if let (Ok(loc), Some(s)) = (k.parse::<usize>(), v.as_str()) {
                    if loc < 32 {
                        attr[loc] = AttrType::from_str(s);
                    }
                }
            }
        }

        let mut fout = [AttrType::Float; 8];
        if let Some(obj) = job.get("fout").and_then(|v| v.as_object()) {
            for (k, v) in obj {
                if let (Ok(loc), Some(s)) = (k.parse::<usize>(), v.as_str()) {
                    if loc < 8 {
                        fout[loc] = AttrType::from_str(s);
                    }
                }
            }
        }

        let mut local = [1u32; 3];
        if let Some(arr) = job.get("local").and_then(|v| v.as_array()) {
            for i in 0..3 {
                if let Some(n) = arr.get(i).and_then(|v| v.as_u64()) {
                    local[i] = (n as u32).max(1);
                }
            }
        }

        let shared_bytes = job.get("shared").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
        let early_fragment_tests = job.get("early_fragment_tests").and_then(|v| v.as_bool()).unwrap_or(false);
        let softfloat64 = job.get("softfloat64").and_then(|v| v.as_bool()).unwrap_or(false);
        let reduced = job.get("reduced").and_then(|v| v.as_bool()).unwrap_or(false);
        let sbuf_align = job.get("sbuf_align").and_then(|v| v.as_u64()).map(|v| v as u32);
        let subgroup = job.get("subgroup").and_then(|v| v.as_u64()).unwrap_or(32) as u32;
        let gather_bias = job.get("gather_bias").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
        let mkw_mode = job.get("mkw_mode").and_then(|v| v.as_bool()).unwrap_or(false);
        let mesh_as_compute = job.get("mesh_as_compute").and_then(|v| v.as_bool()).unwrap_or(false);

        Ok(Self {
            key,
            stage,
            code_path,
            c1,
            tex,
            img,
            attr,
            fout,
            local,
            shared_bytes,
            early_fragment_tests,
            softfloat64,
            reduced,
            sbuf_align,
            subgroup,
            gather_bias,
            storage_candidates_version,
            c0,
            gs,
            mkw_mode,
            mesh_as_compute,
            brx_remap: Vec::new(),
        })
    }

    pub fn c1_read_u32(&self, offset: usize) -> Option<u32> {
        if offset + 4 <= self.c1.len() {
            Some(u32::from_le_bytes([
                self.c1[offset],
                self.c1[offset + 1],
                self.c1[offset + 2],
                self.c1[offset + 3],
            ]))
        } else {
            None
        }
    }

    pub fn tex_slot(&self, handle: i32, cbuf_slot: i32) -> i32 {
        let off0 = handle & 0x3fff;
        let bytes = off0 * 4;
        if let Some(c0) = &self.c0 {
            let tex = 0x10 + c0.root_bytes + 16 * (c0.counts[1] as i32 + c0.counts[2] as i32);
            let img = tex + 8 * c0.counts[3] as i32;
            if bytes >= tex && bytes < img && (bytes - tex) % 8 == 0 {
                return (bytes - tex) / 8;
            }
            if bytes >= img && bytes < img + 8 * c0.counts[0] as i32 && (bytes - img) % 8 == 0 {
                return (bytes - img) / 8;
            }
            return -1;
        }
        if cbuf_slot >= 0 && (cbuf_slot & 0xffff) != 2 {
            return -1;
        }
        if bytes >= COMB_BASE && bytes < IMG_BASE && (bytes - COMB_BASE) % 8 == 0 {
            return (bytes - COMB_BASE) / 8;
        }
        if bytes >= TEX_BASE && bytes < SAMP_BASE && (bytes - TEX_BASE) % 8 == 0 {
            return (bytes - TEX_BASE) / 8;
        }
        -1
    }

    fn strip_sampler_suffix(s: &str) -> &str {
        if let Some(p) = s.strip_suffix("_depth") {
            p
        } else if let Some(p) = s.strip_suffix("_uint") {
            p
        } else if let Some(p) = s.strip_suffix("_sint") {
            p
        } else {
            s
        }
    }

    pub fn try_query_sampler_type(
        &self,
        handle: i32,
        cbuf_slot: i32,
        tex_queried: &mut BTreeSet<i32>,
    ) -> Option<SamplerType> {
        let slot = self.tex_slot(handle, cbuf_slot);
        if slot >= 0 {
            tex_queried.insert(slot);
        }
        let raw = if slot >= 0 {
            self.tex
                .get(&slot)
                .map(|(t, _)| t.as_str())
                .or_else(|| self.img.get(&slot).map(|(t, _)| t.as_str()))
        } else {
            None
        }?;
        Some(match Self::strip_sampler_suffix(raw) {
            "1d" => SamplerType(SamplerType::TEXTURE_1D),
            "1darray" => SamplerType(SamplerType::TEXTURE_1D | SamplerType::ARRAY),
            "buffer" => SamplerType(SamplerType::TEXTURE_BUFFER),
            "2d" => SamplerType(SamplerType::TEXTURE_2D),
            "2darray" => SamplerType(SamplerType::TEXTURE_2D | SamplerType::ARRAY),
            "2dms" => SamplerType(SamplerType::TEXTURE_2D | SamplerType::MULTISAMPLE),
            "2dmsarray" => SamplerType(SamplerType::TEXTURE_2D | SamplerType::MULTISAMPLE | SamplerType::ARRAY),
            "3d" => SamplerType(SamplerType::TEXTURE_3D),
            "cube" => SamplerType(SamplerType::TEXTURE_CUBE),
            "cubearray" => SamplerType(SamplerType::TEXTURE_CUBE | SamplerType::ARRAY),
            _ => SamplerType(SamplerType::TEXTURE_2D),
        })
    }

    pub fn query_sampler_type(
        &self,
        handle: i32,
        cbuf_slot: i32,
        tex_queried: &mut BTreeSet<i32>,
        notes: &mut Vec<String>,
    ) -> SamplerType {
        if let Some(st) = self.try_query_sampler_type(handle, cbuf_slot, tex_queried) {
            return st;
        }
        let slot = self.tex_slot(handle, cbuf_slot);
        notes.push(format!("tex handle {handle:X} (cbuf {cbuf_slot}, slot {slot}) missing PC type, defaulting to 2D"));
        SamplerType(SamplerType::TEXTURE_2D)
    }

    pub fn query_sampler_format(
        &self,
        handle: i32,
        cbuf_slot: i32,
        tex_queried: &mut BTreeSet<i32>,
    ) -> TextureFormat {
        let slot = self.tex_slot(handle, cbuf_slot);
        if slot >= 0 {
            tex_queried.insert(slot);
        }
        let raw = if slot >= 0 {
            self.tex
                .get(&slot)
                .map(|(t, _)| t.as_str())
                .or_else(|| self.img.get(&slot).map(|(t, _)| t.as_str()))
        } else {
            None
        };
        match raw {
            Some(r) if r.ends_with("_uint") => TextureFormat::R32Uint,
            Some(r) if r.ends_with("_sint") => TextureFormat::R32Sint,
            _ => TextureFormat::Unknown,
        }
    }

    pub fn query_texture_coord_normalized(&self, handle: i32, cbuf_slot: i32) -> bool {
        let slot = self.tex_slot(handle, cbuf_slot);
        if slot >= 0 {
            if let Some((_, unnorm)) = self.tex.get(&slot) {
                if *unnorm {
                    return false;
                }
            }
        }
        true
    }

    pub fn query_texture_format(
        &self,
        handle: i32,
        cbuf_slot: i32,
        img_queried: &mut BTreeSet<i32>,
        notes: &mut Vec<String>,
    ) -> TextureFormat {
        let slot = if self.c0.is_some() {
            self.tex_slot(handle, cbuf_slot)
        } else {
            let bytes = (handle & 0x3fff) * 4;
            if (cbuf_slot < 0 || (cbuf_slot & 0xffff) == 2)
                && bytes >= IMG_BASE
                && bytes < TEX_BASE
                && (bytes - IMG_BASE) % 8 == 0
            {
                (bytes - IMG_BASE) / 8
            } else {
                -1
            }
        };
        if slot >= 0 {
            img_queried.insert(slot);
        }
        if let Some((_, fmt)) = self.img.get(&slot) {
            TextureFormat::from_name(fmt)
        } else {
            notes.push(format!("img handle {handle:X} slot {slot} missing PC format, defaulting to R8G8B8A8Unorm"));
            TextureFormat::R8G8B8A8Unorm
        }
    }
}

fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}

/// Exact `.res.json` output structures matching `Program.cs`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CbufDesc {
    pub binding: u32,
    pub slot: u32,
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub flags: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SbufDesc {
    pub binding: u32,
    pub slot: u32,
    pub cb_slot: i32,
    pub cb_offset: u32,
    pub flags: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TexDesc {
    pub binding: u32,
    #[serde(rename = "type")]
    pub ty: u32,
    pub format: String,
    pub cbuf_slot: i32,
    pub handle: i32,
    pub array: u32,
    pub separate: bool,
    pub flags: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeometryMeta {
    pub input_vertices: u32,
    pub output_topology: String,
    pub invocations: u32,
    pub max_output_vertices: u32,
    pub passthrough: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_passthrough: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResJson {
    pub key: String,
    pub stage: String,
    pub notes: Vec<String>,
    pub cbufs: Vec<CbufDesc>,
    pub sbufs: Vec<SbufDesc>,
    pub textures: Vec<TexDesc>,
    pub images: Vec<TexDesc>,
    pub uses_frag_coord: bool,
    pub frag_out_map: i32,
    pub storage_candidates_version: u32,
    pub tex_queried: Vec<i32>,
    pub img_queried: Vec<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub geometry_version: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gs_input: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub geometry: Option<GeometryMeta>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gs_passthrough_skip: Option<[u32; 8]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub c0: Option<[u32; 4]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub c0_version: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub c0_roots: Option<[u32; 8]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spec: Option<Vec<[u32; 2]>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first_store: Option<u32>,
}

/// Exact equivalent of `Program.cs` `ProbeNvn2C0()`.
pub fn probe_nvn2_c0() -> Result<usize> {
    let mut job: Map<String, Value> = serde_json::from_str(
        r#"{"c0_version":2,"c0":[7,1,2,3],"c0_roots":[3,0,5,0,0,0,0,0],
            "tex":{"0":"3d","1":"cube"},"img":{"0":{"type":"2d","fmt":"R32Uint"}}}"#,
    )?;
    let mut checks = 0usize;
    let mut check = |cond: bool| -> Result<()> {
        checks += 1;
        if !cond {
            bail!("NVN 2 layout probe failed at check {checks}");
        }
        Ok(())
    };

    let cfg = JobConfig::parse(&job, &[])?;
    let mut tq = BTreeSet::new();
    let mut iq = BTreeSet::new();
    let mut notes = Vec::new();
    check(cfg.query_sampler_type(0x70 / 4, 0, &mut tq, &mut notes) == SamplerType(SamplerType::TEXTURE_3D))?;
    check(cfg.query_sampler_type(0x78 / 4, 0, &mut tq, &mut notes) == SamplerType(SamplerType::TEXTURE_CUBE))?;
    check(cfg.query_texture_format(0x88 / 4, 0, &mut iq, &mut notes) == TextureFormat::R32Uint)?;

    job.get_mut("c0").unwrap().as_array_mut().unwrap()[0] = Value::from(1);
    let cfg2 = JobConfig::parse(&job, &[])?;
    check(cfg2.query_sampler_type(0x70 / 4, 0, &mut tq, &mut notes) == SamplerType(SamplerType::TEXTURE_3D))?;

    job.insert("c0_roots".into(), serde_json::json!([0, 0, 0, 0, 0, 0, 0, 0]));
    let cfg3 = JobConfig::parse(&job, &[])?;
    check(cfg3.query_sampler_type(0x40 / 4, 0, &mut tq, &mut notes) == SamplerType(SamplerType::TEXTURE_3D))?;

    job.remove("c0_version");
    let rejected = JobConfig::parse(&job, &[]).is_err();
    check(rejected)?;

    Ok(checks)
}

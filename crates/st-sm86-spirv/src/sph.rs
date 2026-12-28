//! 0x50-byte Maxwell Shader Program Header (SPH) parser.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelImap {
    Unused = 0,
    Constant = 1,
    Perspective = 2,
    ScreenLinear = 3,
}

impl PixelImap {
    pub fn from_bits(v: u8) -> Self {
        match v & 3 {
            0 => Self::Unused,
            1 => Self::Constant,
            2 => Self::Perspective,
            _ => Self::ScreenLinear,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ImapPixelType {
    pub x: u8,
    pub y: u8,
    pub z: u8,
    pub w: u8,
}

impl ImapPixelType {
    pub fn first_used(&self) -> PixelImap {
        if self.x != 0 {
            PixelImap::from_bits(self.x)
        } else if self.y != 0 {
            PixelImap::from_bits(self.y)
        } else if self.z != 0 {
            PixelImap::from_bits(self.z)
        } else {
            PixelImap::from_bits(self.w)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SphStage {
    Compute = 0,
    Vertex = 1,
    TessControl = 2,
    TessEvaluation = 3,
    Geometry = 4,
    Fragment = 5,
}

#[derive(Debug, Clone)]
pub struct ShaderHeader {
    pub sph_type: u32,
    pub version: u32,
    pub stage: SphStage,
    pub mrt_enable: bool,
    pub kills_pixels: bool,
    pub does_global_store: bool,
    pub sass_version: u32,
    pub gp_passthrough: bool,
    pub does_load_or_store: bool,
    pub does_fp64: bool,
    pub stream_out_mask: u32,
    pub local_memory_low_size: u32,
    pub per_patch_attribute_count: u32,
    pub local_memory_high_size: u32,
    pub threads_per_input_primitive: u32,
    pub local_memory_crs_size: u32,
    pub output_topology_raw: u32,
    pub max_output_vertex_count: u32,
    pub store_req_start: u32,
    pub store_req_end: u32,
    pub imap_types: [ImapPixelType; 32],
    pub omap_targets: u32,
    pub omap_sample_mask: bool,
    pub omap_depth: bool,
}

impl Default for ShaderHeader {
    fn default() -> Self {
        Self {
            sph_type: 0,
            version: 0,
            stage: SphStage::Compute,
            mrt_enable: false,
            kills_pixels: false,
            does_global_store: false,
            sass_version: 0,
            gp_passthrough: false,
            does_load_or_store: false,
            does_fp64: false,
            stream_out_mask: 0,
            local_memory_low_size: 0,
            per_patch_attribute_count: 0,
            local_memory_high_size: 0,
            threads_per_input_primitive: 1,
            local_memory_crs_size: 0,
            output_topology_raw: 0,
            max_output_vertex_count: 0,
            store_req_start: 0,
            store_req_end: 0,
            imap_types: [ImapPixelType::default(); 32],
            omap_targets: 0,
            omap_sample_mask: false,
            omap_depth: false,
        }
    }
}

impl ShaderHeader {
    pub fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 0x50 {
            return None;
        }
        let w = |i: usize| -> u32 {
            u32::from_le_bytes([
                bytes[i * 4],
                bytes[i * 4 + 1],
                bytes[i * 4 + 2],
                bytes[i * 4 + 3],
            ])
        };
        let w0 = w(0);
        let w1 = w(1);
        let w2 = w(2);
        let w3 = w(3);
        let w4 = w(4);

        let stage = match (w0 >> 10) & 0xf {
            1 => SphStage::Vertex,
            2 => SphStage::TessControl,
            3 => SphStage::TessEvaluation,
            4 => SphStage::Geometry,
            5 => SphStage::Fragment,
            _ => SphStage::Vertex,
        };

        let mut imap_types = [ImapPixelType::default(); 32];
        for i in 0..32 {
            let word = w(6 + (i >> 2));
            let b = ((word >> ((i & 3) * 8)) & 0xff) as u8;
            imap_types[i] = ImapPixelType {
                x: b & 3,
                y: (b >> 2) & 3,
                z: (b >> 4) & 3,
                w: (b >> 6) & 3,
            };
        }

        let w18 = w(18);
        let w19 = w(19);

        Some(Self {
            sph_type: w0 & 0x1f,
            version: (w0 >> 5) & 0x1f,
            stage,
            mrt_enable: ((w0 >> 14) & 1) != 0,
            kills_pixels: ((w0 >> 15) & 1) != 0,
            does_global_store: ((w0 >> 16) & 1) != 0,
            sass_version: (w0 >> 17) & 0xf,
            gp_passthrough: ((w0 >> 24) & 1) != 0,
            does_load_or_store: ((w0 >> 26) & 1) != 0,
            does_fp64: ((w0 >> 27) & 1) != 0,
            stream_out_mask: (w0 >> 28) & 0xf,
            local_memory_low_size: w1 & 0x00ff_ffff,
            per_patch_attribute_count: (w1 >> 24) & 0xff,
            local_memory_high_size: w2 & 0x00ff_ffff,
            threads_per_input_primitive: (w2 >> 24) & 0xff,
            local_memory_crs_size: w3 & 0x00ff_ffff,
            output_topology_raw: (w3 >> 24) & 0xf,
            max_output_vertex_count: w4 & 0xfff,
            store_req_start: (w4 >> 12) & 0xff,
            store_req_end: (w4 >> 24) & 0xff,
            imap_types,
            omap_targets: w18,
            omap_sample_mask: (w19 & 1) != 0,
            omap_depth: ((w19 >> 1) & 1) != 0,
        })
    }

    pub fn local_memory_bytes(&self) -> u32 {
        self.local_memory_low_size
            .saturating_add(self.local_memory_high_size)
    }

    pub fn depth_register(&self) -> u32 {
        // Each active (non-zero) render target in omap_targets occupies a 4-register
        // block (matching emit_epilogue_outputs / resources.rs reg_base += 4), followed
        // by one slot reserved for omap_sample_mask and then omap_depth at reg_base + 1.
        // Verified on Switch 2 SM86 SPH v4 binaries:
        //   omap=0x00000000 -> R1, 0x00000007 -> R5, 0x0000000f -> R5, 0x1000f0f0 -> R13.
        let mut active_rts = 0u32;
        for rt in 0..8u32 {
            if (self.omap_targets & (0xf << (rt * 4))) != 0 {
                active_rts += 1;
            }
        }
        active_rts * 4 + 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn depth_register_uses_four_regs_per_active_rt() {
        let mut h = ShaderHeader::default();
        h.omap_targets = 0x0000_0000;
        assert_eq!(h.depth_register(), 1);
        h.omap_targets = 0x0000_0007;
        assert_eq!(h.depth_register(), 5);
        h.omap_targets = 0x0000_000f;
        assert_eq!(h.depth_register(), 5);
        h.omap_targets = 0x1000_f0f0;
        assert_eq!(h.depth_register(), 13);
    }
}

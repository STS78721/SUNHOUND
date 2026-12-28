//! Resource discovery, bindless handle resolution, global->storage buffer candidate tracking,
//! and Vulkan set-0 binding allocation matching `ns2_xlate.exe` / `Program.cs`.

use crate::cfg::Cfg;
use crate::decode::{DecodedInst, OpKind, RZ};
use crate::protocol::{
    CbufDesc, GeometryMeta, JobConfig, ResJson, SamplerType, SbufDesc, Stage, TexDesc,
    TextureFormat,
};
use crate::sph::{PixelImap, ShaderHeader};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

pub const SSBO_FLAG_WRITE: u32 = 1 << 0;
pub const SSBO_FLAG_GUARDED: u32 = 1 << 7;

pub const TEX_FLAG_RES_SCALE_UNSUPPORTED: u32 = 1 << 0;
pub const TEX_FLAG_NEEDS_SCALE_VALUE: u32 = 1 << 1;
pub const TEX_FLAG_IMAGE_STORE: u32 = 1 << 2;
pub const TEX_FLAG_IMAGE_COHERENT: u32 = 1 << 3;

#[derive(Debug, Clone, PartialEq, Eq, Default)]
enum RegVal {
    #[default]
    Unknown,
    Const(u32),
    /// Direct load from constant buffer `c[slot][word_off]`.
    Cbuf { slot: u32, word_off: u32 },
    /// Shifted sampler ID `c[slot][word_off] << 20`.
    CbufShl20 { slot: u32, word_off: u32 },
    /// Combined texture + sampler handle from `c[slot0][off0] | c[slot1][off1]`.
    CbufPair {
        slot0: u32,
        off0: u32,
        slot1: u32,
        off1: u32,
        kind: u32, // 1 = SeparateSamplerHandle, 2 = SeparateSamplerId
    },
    /// Derived from one or more `(cb_slot, cb_word_off)` base addresses (for global->storage).
    Derived(Vec<(u32, u32)>),
}

impl RegVal {
    fn add_base(bases: &mut Vec<(u32, u32)>, b: (u32, u32)) {
        if bases.len() < 64 && !bases.contains(&b) {
            bases.push(b);
        }
    }

    fn collect_bases(&self, out: &mut Vec<(u32, u32)>) {
        match self {
            RegVal::Cbuf { slot, word_off } | RegVal::CbufShl20 { slot, word_off } => {
                Self::add_base(out, (*slot, *word_off))
            }
            RegVal::CbufPair {
                slot0,
                off0,
                slot1,
                off1,
                ..
            } => {
                Self::add_base(out, (*slot0, *off0));
                Self::add_base(out, (*slot1, *off1));
            }
            RegVal::Derived(v) => {
                for &b in v {
                    Self::add_base(out, b);
                }
            }
            _ => {}
        }
    }

    fn join(&mut self, other: &RegVal) -> bool {
        if *other == RegVal::Unknown || *self == *other {
            return false;
        }
        if *self == RegVal::Unknown {
            *self = other.clone();
            return true;
        }
        // Preserve CbufPair when joining with a scalar Cbuf or Const (e.g. predicated bindless handle construction)
        match (&*self, other) {
            (RegVal::CbufPair { .. }, RegVal::Cbuf { .. } | RegVal::Const(_)) => {
                return false;
            }
            (RegVal::Cbuf { .. } | RegVal::Const(_), RegVal::CbufPair { .. }) => {
                *self = other.clone();
                return true;
            }
            _ => {}
        }
        let mut bases = Vec::new();
        self.collect_bases(&mut bases);
        other.collect_bases(&mut bases);
        if bases.is_empty() {
            return false;
        }
        let next = RegVal::Derived(bases);
        if *self != next {
            *self = next;
            true
        } else {
            false
        }
    }
}

#[derive(Debug, Clone)]
pub struct ResolvedTex {
    pub binding: u32,
    pub sampler_type: SamplerType,
    pub format: TextureFormat,
    pub cbuf_slot: i32,
    pub handle: i32,
    pub separate: bool,
    pub flags: u32,
    pub unnormalized: bool,
}

#[derive(Debug, Clone)]
pub struct ResolvedImg {
    pub binding: u32,
    pub sampler_type: SamplerType,
    pub format: TextureFormat,
    pub cbuf_slot: i32,
    pub handle: i32,
    pub flags: u32,
    pub read: bool,
    pub write: bool,
    pub atomic: bool,
}

#[derive(Debug, Clone)]
pub struct ResolvedSbuf {
    pub binding: u32,
    pub slot: u32,
    pub cb_slot: u32,
    pub cb_offset: u32,
    pub flags: u32,
}

#[derive(Debug, Clone)]
pub struct ResourceMap {
    pub cbufs: Vec<CbufDesc>,
    pub cbuf_slot_to_binding: BTreeMap<u32, u32>,
    pub sbufs: Vec<ResolvedSbuf>,
    pub textures: Vec<ResolvedTex>,
    pub images: Vec<ResolvedImg>,
    pub inst_tex: HashMap<u32, usize>,
    pub inst_img: HashMap<u32, usize>,
    pub inst_sbufs: HashMap<u32, Vec<usize>>,
    pub inst_aoffi: HashMap<u32, u32>,
    pub inst_unnorm_tex: HashSet<u32>,
    pub tex_queried: BTreeSet<i32>,
    pub img_queried: BTreeSet<i32>,
    pub notes: Vec<String>,
    // Register & feature usage
    pub used_gprs: [bool; 256],
    pub used_preds: [bool; 7],
    pub uses_cc: bool,
    pub uses_local_mem: bool,
    pub uses_shared_mem: bool,
    pub uses_frag_coord: bool,
    pub uses_point_coord: bool,
    pub uses_front_facing: bool,
    pub uses_vertex_id: bool,
    pub uses_instance_id: bool,
    pub uses_base_vertex: bool,
    pub uses_base_instance: bool,
    pub uses_draw_index: bool,
    pub uses_primitive_id: bool,
    pub uses_layer_in: bool,
    pub uses_layer_out: bool,
    pub uses_viewport_index_out: bool,
    pub uses_gs_viewport_mask: bool,
    pub gs_mask_may_multicast: bool,
    pub uses_point_size_out: bool,
    pub uses_clip_distance_mask: u8,
    pub uses_position_in: bool,
    pub uses_position_out: bool,
    pub uses_subgroup_ballot: bool,
    pub uses_subgroup_vote: bool,
    pub uses_subgroup_arithmetic: bool,
    pub uses_subgroup_shuffle: bool,
    pub uses_hmma: bool,
    pub uses_lane_id: bool,
    pub uses_lane_mask_bits: u8,
    pub uses_workgroup_id: bool,
    pub uses_local_inv_id: bool,
    pub uses_invocation_id: bool,
    pub uses_float64: bool,
    pub uses_image_query: bool,
    pub uses_sampled_buffer: bool,
    pub uses_image_buffer: bool,
    pub uses_gather_extended: bool,
    pub uses_storage_read_no_fmt: bool,
    pub uses_storage_write_no_fmt: bool,
    pub uses_kil: bool,
    pub in_user_attrs: u32,
    pub out_user_attrs: u32,
    pub frag_out_map: u32,
    pub max_local_offset: u32,
    pub max_shared_offset: u32,
    pub first_store_form: Option<u32>,
    pub first_store_addrs: BTreeSet<u32>,
    pub first_store_last_addr: Option<u32>,
}

impl ResourceMap {
    pub fn to_res_json(&self, job: &JobConfig, sph: Option<&ShaderHeader>) -> ResJson {
        let cbufs: Vec<CbufDesc> = self
            .cbufs
            .iter()
            .map(|c| CbufDesc {
                binding: c.binding,
                // st-sm86 maps Ampere c[24] -> Maxwell slot 17 (Maxwell only has 18 slots);
                // MKW's runtime binds NVN2 c24 on slot 24 (vk_exec_bind.c:369).
                slot: if job.mkw_mode && c.slot == 17 { 24 } else { c.slot },
                flags: c.flags,
            })
            .collect();
        let mut sbufs = Vec::with_capacity(self.sbufs.len());
        for sb in &self.sbufs {
            sbufs.push(SbufDesc {
                binding: sb.binding,
                slot: sb.slot,
                cb_slot: sb.cb_slot as i32,
                cb_offset: sb.cb_offset,
                flags: if job.mkw_mode { sb.flags & 1 } else { sb.flags },
            });
        }
        let default_cbuf_slot = if job.stage == Stage::Compute { 0 } else { 2 };
        let mut textures = Vec::with_capacity(self.textures.len());
        for t in &self.textures {
            textures.push(TexDesc {
                binding: t.binding,
                ty: t.sampler_type.0,
                format: t.format.as_str().to_string(),
                cbuf_slot: if job.mkw_mode && t.cbuf_slot < 0 { default_cbuf_slot } else { t.cbuf_slot },
                handle: t.handle,
                array: 1,
                separate: t.separate,
                flags: if job.mkw_mode { 0 } else { t.flags },
            });
        }
        let mut images = Vec::with_capacity(self.images.len());
        for im in &self.images {
            images.push(TexDesc {
                binding: im.binding,
                ty: im.sampler_type.0,
                format: im.format.as_str().to_string(),
                cbuf_slot: if job.mkw_mode && im.cbuf_slot < 0 { default_cbuf_slot } else { im.cbuf_slot },
                handle: im.handle,
                array: 1,
                separate: false,
                flags: if job.mkw_mode { TEX_FLAG_IMAGE_STORE } else { im.flags },
            });
        }

        let (geometry_version, gs_input, geometry, gs_passthrough_skip) = if let Some(gs) = &job.gs {
            let inv = if gs.version == 2 && self.gs_mask_may_multicast {
                16
            } else {
                sph.map(|h| h.threads_per_input_primitive.max(1)).unwrap_or(gs.invocations)
            };
            let max_v = if gs.version == 2 {
                3
            } else {
                sph.map(|h| h.max_output_vertex_count.max(1)).unwrap_or(gs.max_output_vertices)
            };
            (
                Some(gs.version),
                Some(gs.input_name.clone()),
                Some(GeometryMeta {
                    input_vertices: gs.input_vertices,
                    output_topology: gs.output_name.clone(),
                    invocations: inv,
                    max_output_vertices: max_v,
                    passthrough: false,
                    source_passthrough: if gs.version == 2 { Some(true) } else { None },
                }),
                gs.passthrough_skip,
            )
        } else {
            (None, None, None, None)
        };

        let (c0, c0_version, c0_roots) = if let Some(c) = &job.c0 {
            (Some(c.counts), Some(2), Some(c.roots))
        } else {
            (None, None, None)
        };

        ResJson {
            key: job.key.clone(),
            stage: job.stage.as_str().to_string(),
            notes: self.notes.clone(),
            cbufs,
            sbufs,
            textures,
            images,
            uses_frag_coord: self.uses_frag_coord,
            frag_out_map: self.frag_out_map as i32,
            storage_candidates_version: job.storage_candidates_version,
            tex_queried: self.tex_queried.iter().copied().collect(),
            img_queried: self.img_queried.iter().copied().collect(),
            geometry_version,
            gs_input,
            geometry,
            gs_passthrough_skip,
            c0,
            c0_version,
            c0_roots,
            spec: if job.mkw_mode { Some(Vec::new()) } else { None },
            first_store: self.first_store_form,
        }
    }
}

pub fn tex_dim_to_sampler_type(dim: u32) -> SamplerType {
    match dim & 7 {
        0 => SamplerType(SamplerType::TEXTURE_1D),
        1 => SamplerType(SamplerType::TEXTURE_1D | SamplerType::ARRAY),
        2 => SamplerType(SamplerType::TEXTURE_2D),
        3 => SamplerType(SamplerType::TEXTURE_2D | SamplerType::ARRAY),
        4 => SamplerType(SamplerType::TEXTURE_3D),
        5 => SamplerType(SamplerType::TEXTURE_3D | SamplerType::ARRAY),
        6 => SamplerType(SamplerType::TEXTURE_CUBE),
        _ => SamplerType(SamplerType::TEXTURE_CUBE | SamplerType::ARRAY),
    }
}

pub fn su_dim_to_sampler_type(dim: u32) -> SamplerType {
    match dim & 7 {
        0 => SamplerType(SamplerType::TEXTURE_1D),
        1 => SamplerType(SamplerType::TEXTURE_BUFFER),
        2 => SamplerType(SamplerType::TEXTURE_1D | SamplerType::ARRAY),
        3 => SamplerType(SamplerType::TEXTURE_2D),
        4 => SamplerType(SamplerType::TEXTURE_2D | SamplerType::ARRAY),
        5 => SamplerType(SamplerType::TEXTURE_3D),
        _ => SamplerType(SamplerType::TEXTURE_2D),
    }
}

pub fn texs_target_to_sampler_type(target: u32) -> SamplerType {
    match target & 0xf {
        0 => SamplerType(SamplerType::TEXTURE_1D),
        1..=3 => SamplerType(SamplerType::TEXTURE_2D),
        4..=6 => SamplerType(SamplerType::TEXTURE_2D | SamplerType::SHADOW),
        7..=8 => SamplerType(SamplerType::TEXTURE_2D | SamplerType::ARRAY),
        9 => SamplerType(SamplerType::TEXTURE_2D | SamplerType::ARRAY | SamplerType::SHADOW),
        10..=11 => SamplerType(SamplerType::TEXTURE_3D),
        12..=13 => SamplerType(SamplerType::TEXTURE_CUBE),
        _ => SamplerType(SamplerType::TEXTURE_2D),
    }
}

pub fn tlds_target_to_sampler_type(target: u32) -> SamplerType {
    match target & 0xf {
        0 | 1 => SamplerType(SamplerType::TEXTURE_1D),
        2 | 4 | 5 | 0xc => SamplerType(SamplerType::TEXTURE_2D),
        6 => SamplerType(SamplerType::TEXTURE_2D | SamplerType::MULTISAMPLE),
        7 => SamplerType(SamplerType::TEXTURE_3D),
        8 => SamplerType(SamplerType::TEXTURE_2D | SamplerType::ARRAY),
        _ => SamplerType(SamplerType::TEXTURE_2D),
    }
}

pub fn cbuf_operand(inst: &DecodedInst) -> Option<(u32, u32)> {
    match inst.kind {
        OpKind::Ldc => {
            let slot = ((inst.raw >> 36) & 0x1f) as u32;
            let byte_off = ((inst.raw >> 20) & 0xffff) as u32;
            Some((slot, byte_off >> 2))
        }
        OpKind::MovC
        | OpKind::SelC
        | OpKind::FaddC
        | OpKind::FmulC
        | OpKind::FfmaC
        | OpKind::FfmaRc
        | OpKind::FmnmxC
        | OpKind::FsetC
        | OpKind::FsetpC
        | OpKind::RroC
        | OpKind::Hadd2C
        | OpKind::Hmul2C
        | OpKind::Hfma2C
        | OpKind::Hfma2Rc
        | OpKind::Hset2C
        | OpKind::Hsetp2C
        | OpKind::DaddC
        | OpKind::DmulC
        | OpKind::DfmaC
        | OpKind::DfmaRc
        | OpKind::DmnmxC
        | OpKind::DsetpC
        | OpKind::F2fC
        | OpKind::F2iC
        | OpKind::I2fC
        | OpKind::I2iC
        | OpKind::IaddC
        | OpKind::Iadd3C
        | OpKind::IscaddC
        | OpKind::ImadC
        | OpKind::ImadRc
        | OpKind::ImulC
        | OpKind::XmadC
        | OpKind::XmadRc
        | OpKind::ImnmxC
        | OpKind::IsetC
        | OpKind::IsetpC
        | OpKind::IcmpC
        | OpKind::IcmpRc
        | OpKind::LeaC
        | OpKind::LeaHiC
        | OpKind::LopC
        | OpKind::Lop3C
        | OpKind::ShlC
        | OpKind::ShrC
        | OpKind::BfeC
        | OpKind::BfiC
        | OpKind::BfiRc
        | OpKind::PopcC
        | OpKind::FloC
        | OpKind::PrmtC
        | OpKind::PrmtRc
        | OpKind::P2rC
        | OpKind::R2pC => Some((inst.cb_slot(), inst.cb_word_off())),
        _ => None,
    }
}

pub fn analyze_resources(cfg: &Cfg, job: &JobConfig, sph: Option<&ShaderHeader>) -> ResourceMap {
    let mut map = ResourceMap {
        cbufs: Vec::new(),
        cbuf_slot_to_binding: BTreeMap::new(),
        sbufs: Vec::new(),
        textures: Vec::new(),
        images: Vec::new(),
        inst_tex: HashMap::new(),
        inst_img: HashMap::new(),
        inst_sbufs: HashMap::new(),
        inst_aoffi: HashMap::new(),
        inst_unnorm_tex: HashSet::new(),
        tex_queried: BTreeSet::new(),
        img_queried: BTreeSet::new(),
        notes: Vec::new(),
        used_gprs: [false; 256],
        used_preds: [false; 7],
        uses_cc: false,
        uses_local_mem: false,
        uses_shared_mem: false,
        uses_frag_coord: false,
        uses_point_coord: false,
        uses_front_facing: false,
        uses_vertex_id: false,
        uses_instance_id: false,
        uses_base_vertex: false,
        uses_base_instance: false,
        uses_draw_index: false,
        uses_primitive_id: false,
        uses_layer_in: false,
        uses_layer_out: false,
        uses_viewport_index_out: false,
        uses_gs_viewport_mask: false,
        gs_mask_may_multicast: false,
        uses_point_size_out: false,
        uses_clip_distance_mask: 0,
        uses_position_in: false,
        uses_position_out: false,
        uses_subgroup_ballot: false,
        uses_subgroup_vote: false,
        uses_subgroup_arithmetic: false,
        uses_subgroup_shuffle: false,
        uses_hmma: false,
        uses_lane_id: false,
        uses_lane_mask_bits: 0,
        uses_workgroup_id: false,
        uses_local_inv_id: false,
        uses_invocation_id: false,
        uses_float64: false,
        uses_image_query: false,
        uses_sampled_buffer: false,
        uses_image_buffer: false,
        uses_gather_extended: false,
        uses_storage_read_no_fmt: false,
        uses_storage_write_no_fmt: false,
        uses_kil: false,
        in_user_attrs: 0,
        out_user_attrs: 0,
        frag_out_map: 0,
        max_local_offset: 0,
        max_shared_offset: 0,
        first_store_form: None,
        first_store_addrs: BTreeSet::new(),
        first_store_last_addr: None,
    };

    // Frag output map from SPH (matches Ryujinx: SPH header[18] on VS/FS, 0 on CS/GS)
    if let Some(h) = sph {
        if job.stage == Stage::Fragment || job.stage == Stage::Vertex {
            map.frag_out_map = h.omap_targets;
        }
        if job.stage == Stage::Fragment {
            // Mark fragment output GPRs as live
            let mut reg_base = 0usize;
            for rt in 0..8 {
                if (h.omap_targets & (0xf << (rt * 4))) != 0 {
                    for c in 0..4 {
                        if (h.omap_targets & (1 << (rt * 4 + c))) != 0 && reg_base + c < 255 {
                            map.used_gprs[reg_base + c] = true;
                        }
                    }
                    reg_base += 4;
                }
            }
            if h.omap_depth {
                let dreg = h.depth_register() as usize;
                if dreg < 255 {
                    map.used_gprs[dreg] = true;
                }
            }
        }
    }

    if let Some(gs) = &job.gs {
        if gs.version == 2 {
            map.uses_position_in = true;
            map.uses_position_out = true;
            map.in_user_attrs |= gs.passthrough_attributes;
            map.out_user_attrs |= gs.passthrough_attributes;
        }
    }

    // 1. Proper per-block forward dataflow pass (up to 32 iterations to fixed point).
    // Within each block, unconditional writes OVERWRITE `regs[r]`; predicated writes JOIN.
    // Across blocks, `blk_in[succ]` JOINS `blk_out[pred]`.
    // Also tracks transitive cbuf bases (`blk_in_sb`) across ALL ALU/conversion/shuffle/
    // local-spill (`STL`->`LDL`)/shared-spill (`STS`->`LDS`)/`CAL`->`RET` paths for SSBO discovery.
    let n_blks = cfg.blocks.len();
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n_blks];
    let mut cal_return_blks: Vec<usize> = Vec::new();
    for (bi, blk) in cfg.blocks.iter().enumerate() {
        if let Some(ft) = blk.fallthrough {
            if let Some(&ti) = cfg.addr_to_block.get(&ft) {
                succs[bi].push(ti);
            }
        }
        if let Some(last) = blk.insts.last() {
            if !last.is_always_false() {
                match last.kind {
                    OpKind::Bra | OpKind::Cal => {
                        let t = last.branch_target();
                        if let Some(&ti) = cfg.addr_to_block.get(&t) {
                            if !succs[bi].contains(&ti) {
                                succs[bi].push(ti);
                            }
                        }
                        if last.kind == OpKind::Cal {
                            if let Some(ft) = blk.fallthrough {
                                if let Some(&ri) = cfg.addr_to_block.get(&ft) {
                                    if !cal_return_blks.contains(&ri) {
                                        cal_return_blks.push(ri);
                                    }
                                }
                            }
                        }
                    }
                    OpKind::Brx => {
                        // Conservatively allow flow to all other blocks after BRX
                        for ti in 0..n_blks {
                            if ti != bi && !succs[bi].contains(&ti) {
                                succs[bi].push(ti);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    if !cal_return_blks.is_empty() {
        for (bi, blk) in cfg.blocks.iter().enumerate() {
            if let Some(last) = blk.insts.last() {
                if !last.is_always_false() && last.kind == OpKind::Ret {
                    for &ri in &cal_return_blks {
                        if !succs[bi].contains(&ri) {
                            succs[bi].push(ri);
                        }
                    }
                }
            }
        }
    }

    let mut blk_in: Vec<Vec<RegVal>> = vec![vec![RegVal::Unknown; 256]; n_blks];
    let mut blk_in_sb: Vec<Vec<Vec<(u32, u32)>>> = vec![vec![Vec::new(); 256]; n_blks];
    let mut blk_in_fc: Vec<[bool; 256]> = vec![[false; 256]; n_blks];
    let mut local_sb: HashMap<i32, Vec<(u32, u32)>> = HashMap::new();
    let mut shared_sb: HashMap<i32, Vec<(u32, u32)>> = HashMap::new();
    let mut inst_origins: HashMap<u32, (RegVal, RegVal, RegVal)> = HashMap::new();
    let mut inst_sb_origins: HashMap<u32, (Vec<(u32, u32)>, Vec<(u32, u32)>)> = HashMap::new();
    let mut inst_aoffi: HashMap<u32, u32> = HashMap::new();
    let mut inst_frag_coord_tex: HashSet<u32> = HashSet::new();

    let sb_merge = |dst: &mut Vec<(u32, u32)>, src: &[(u32, u32)]| -> bool {
        let mut ch = false;
        for &b in src {
            if dst.len() < 128 && !dst.contains(&b) {
                dst.push(b);
                ch = true;
            }
        }
        ch
    };

    for _iter in 0..32 {
        let mut changed = false;
        inst_frag_coord_tex.clear();
        for (bi, blk) in cfg.blocks.iter().enumerate() {
            let mut regs = blk_in[bi].clone();
            let mut sb_regs = blk_in_sb[bi].clone();
            let mut fc_regs = blk_in_fc[bi];
            // Track predicate-scoped writes inside the block so `@P0 MOV R, c[3][a]; @P0 LOP.OR R, R, c[3][b]`
            // preserves exact CbufPair origins instead of collapsing to Derived on join.
            let mut pred_regs: Vec<Option<(u8, bool, RegVal)>> = vec![None; 256];
            for inst in &blk.insts {
                if inst.is_always_false() {
                    continue;
                }
                let cur_pred = if inst.is_unconditional() {
                    None
                } else {
                    Some((inst.pred, inst.pred_inv))
                };
                let read_reg = |r: u8, regs: &[RegVal], pred_regs: &[Option<(u8, bool, RegVal)>]| -> RegVal {
                    if r >= RZ {
                        return RegVal::Const(0);
                    }
                    if let Some((cp, cinv)) = cur_pred {
                        if let Some((pp, pinv, ref pv)) = pred_regs[r as usize] {
                            if pp == cp && pinv == cinv {
                                return pv.clone();
                            }
                        }
                    }
                    regs[r as usize].clone()
                };
                let ra_val = read_reg(inst.ra(), &regs, &pred_regs);
                let rb_val = read_reg(inst.rb(), &regs, &pred_regs);
                let rc_val = read_reg(inst.rc(), &regs, &pred_regs);
                let ra_sb = if inst.ra() < RZ { sb_regs[inst.ra() as usize].clone() } else { Vec::new() };
                let rb_sb = if inst.rb() < RZ { sb_regs[inst.rb() as usize].clone() } else { Vec::new() };
                let rc_sb = if inst.rc() < RZ { sb_regs[inst.rc() as usize].clone() } else { Vec::new() };

                // Patch 0027: Detect unnormalized texture samples driven directly by gl_FragCoord.x/y
                if job.stage == Stage::Fragment {
                    let coord0_reg: Option<u8> = match inst.kind {
                        OpKind::Texs | OpKind::TexsF16 => {
                            let target = ((inst.raw >> 53) & 0xf) as u32;
                            Some(if matches!(target, 7 | 8 | 9) {
                                inst.ra().saturating_add(1)
                            } else {
                                inst.ra()
                            })
                        }
                        OpKind::Tld4s | OpKind::Tld4sF16 | OpKind::Txd => Some(inst.ra()),
                        OpKind::TxdB => Some(inst.ra().saturating_add(1)),
                        OpKind::Tex
                        | OpKind::TexB
                        | OpKind::Tld4
                        | OpKind::Tld4B
                        | OpKind::Tmml
                        | OpKind::TmmlB => {
                            let dim = ((inst.raw >> 28) & 7) as u32;
                            let is_arr = matches!(dim, 1 | 3 | 6);
                            Some(if is_arr {
                                inst.ra().saturating_add(1)
                            } else {
                                inst.ra()
                            })
                        }
                        _ => None,
                    };
                    if let Some(c0) = coord0_reg {
                        if c0 < RZ && fc_regs[c0 as usize] {
                            inst_frag_coord_tex.insert(inst.addr);
                        }
                    }
                }

                // Snapshot constant aoffi offset values for texture ops
                let aoffi_reg: Option<u8> = match inst.kind {
                    OpKind::Tex | OpKind::TexB => {
                        let is_b = inst.kind == OpKind::TexB;
                        let aoffi = if is_b { ((inst.raw >> 36) & 1) != 0 } else { ((inst.raw >> 54) & 1) != 0 };
                        if aoffi {
                            let lod_mode = if is_b { ((inst.raw >> 37) & 7) as u32 } else { ((inst.raw >> 55) & 7) as u32 };
                            let mut off = 0u8;
                            if is_b { off += 1; }
                            if lod_mode > 1 { off += 1; }
                            Some(inst.rb().saturating_add(off))
                        } else {
                            None
                        }
                    }
                    OpKind::Tld | OpKind::TldB => {
                        let is_b = inst.kind == OpKind::TldB;
                        let toff = ((inst.raw >> 35) & 1) != 0;
                        if toff {
                            let has_lod = ((inst.raw >> 55) & 1) != 0;
                            let mut off = 0u8;
                            if is_b { off += 1; }
                            if has_lod { off += 1; }
                            Some(inst.rb().saturating_add(off))
                        } else {
                            None
                        }
                    }
                    OpKind::Tld4 | OpKind::Tld4B => {
                        let is_b = inst.kind == OpKind::Tld4B;
                        let toff = if is_b { ((inst.raw >> 36) & 3) as u32 } else { ((inst.raw >> 54) & 3) as u32 };
                        if toff == 1 {
                            let off = if is_b { 1u8 } else { 0u8 };
                            Some(inst.rb().saturating_add(off))
                        } else {
                            None
                        }
                    }
                    OpKind::Tld4s | OpKind::Tld4sF16 => {
                        let aoffi = ((inst.raw >> 51) & 1) != 0;
                        if aoffi { Some(inst.rb()) } else { None }
                    }
                    _ => None,
                };
                if let Some(ar) = aoffi_reg {
                    if let RegVal::Const(v) = read_reg(ar, &regs, &pred_regs) {
                        inst_aoffi.insert(inst.addr, v);
                    }
                }

                // Snapshot operand origins for instructions that consume handles or global addresses
                if matches!(
                    inst.kind,
                    OpKind::TexB
                        | OpKind::TldB
                        | OpKind::Tld4B
                        | OpKind::TxdB
                        | OpKind::TxqB
                        | OpKind::TmmlB
                        | OpKind::SuldB
                        | OpKind::SuldDB
                        | OpKind::SustB
                        | OpKind::SustDB
                        | OpKind::SuatomB
                        | OpKind::SuatomB2
                        | OpKind::SuatomCasB
                        | OpKind::SuredB
                        | OpKind::Ldg
                        | OpKind::Stg
                        | OpKind::Atom
                        | OpKind::AtomCas
                        | OpKind::Red
                ) {
                    let ra1_val = if inst.ra() < 254 {
                        read_reg(inst.ra() + 1, &regs, &pred_regs)
                    } else {
                        RegVal::Const(0)
                    };
                    if matches!(inst.kind, OpKind::Ldg | OpKind::Stg | OpKind::Atom | OpKind::AtomCas | OpKind::Red) {
                        inst_origins.insert(inst.addr, (ra_val.clone(), ra1_val, rc_val.clone()));
                        let ra1_sb = if inst.ra() < 254 { sb_regs[(inst.ra() + 1) as usize].clone() } else { Vec::new() };
                        let entry = inst_sb_origins.entry(inst.addr).or_insert_with(|| (Vec::new(), Vec::new()));
                        sb_merge(&mut entry.0, &ra_sb);
                        sb_merge(&mut entry.1, &ra1_sb);
                    } else {
                        inst_origins.insert(inst.addr, (ra_val.clone(), rb_val.clone(), rc_val.clone()));
                    }
                }

                // Update destination register(s): unconditional write ALWAYS overwrites!
                let rd = inst.rd();
                let uncond = inst.is_unconditional();
                let mut write_reg = |r: u8, val: RegVal| {
                    if r < RZ {
                        if uncond {
                            regs[r as usize] = val;
                            pred_regs[r as usize] = None;
                        } else {
                            pred_regs[r as usize] = Some((inst.pred, inst.pred_inv, val.clone()));
                            regs[r as usize].join(&val);
                        }
                    }
                };

                match inst.kind {
                    OpKind::MovC => {
                        write_reg(rd, RegVal::Cbuf { slot: inst.cb_slot(), word_off: inst.cb_word_off() });
                    }
                    OpKind::Ldc => {
                        let slot = ((inst.raw >> 36) & 0x1f) as u32;
                        let byte_off = ((inst.raw >> 20) & 0xffff) as u32;
                        let ls_size = ((inst.raw >> 48) & 7) as u32;
                        let count = match ls_size {
                            5 => 2,
                            6 => 4,
                            _ => 1,
                        };
                        let ra_const = if inst.ra() == RZ {
                            Some(0u32)
                        } else if let RegVal::Const(c) = ra_val {
                            Some(c)
                        } else {
                            None
                        };
                        if let Some(base_b) = ra_const {
                            let w0 = base_b.wrapping_add(byte_off) >> 2;
                            for i in 0..count {
                                if (rd as u32) + i < 255 {
                                    write_reg(rd + i as u8, RegVal::Cbuf { slot, word_off: w0 + i });
                                }
                            }
                        } else {
                            let w0 = byte_off >> 2;
                            for i in 0..count {
                                if (rd as u32) + i < 255 {
                                    write_reg(rd + i as u8, RegVal::Derived(vec![(slot, w0 + i)]));
                                }
                            }
                        }
                    }
                    OpKind::MovR => {
                        write_reg(rd, rb_val);
                    }
                    OpKind::MovI => {
                        write_reg(rd, RegVal::Const(inst.imm20_signed() as u32));
                    }
                    OpKind::Mov32i => {
                        write_reg(rd, RegVal::Const(inst.imm32()));
                    }
                    OpKind::ShlI => {
                        let sh = inst.imm20_raw() & 31;
                        if sh == 20 {
                            if let RegVal::Cbuf { slot, word_off } = ra_val {
                                write_reg(rd, RegVal::CbufShl20 { slot, word_off });
                            } else {
                                let mut bases = Vec::new();
                                ra_val.collect_bases(&mut bases);
                                if !bases.is_empty() {
                                    write_reg(rd, RegVal::Derived(bases));
                                } else {
                                    write_reg(rd, RegVal::Unknown);
                                }
                            }
                        } else {
                            let mut bases = Vec::new();
                            ra_val.collect_bases(&mut bases);
                            if !bases.is_empty() {
                                write_reg(rd, RegVal::Derived(bases));
                            } else {
                                write_reg(rd, RegVal::Unknown);
                            }
                        }
                    }
                    OpKind::BfiI => {
                        // BFI Rd, Ra, (pos=20, len=12), Rc inserts sampler ID into bits 20..31 of Rc!
                        let imm = inst.imm20_raw();
                        let pos = imm & 0xff;
                        if pos == 20 {
                            if let (RegVal::Cbuf { slot: s1, word_off: o1 }, RegVal::Cbuf { slot: s0, word_off: o0 }) = (&ra_val, &rc_val) {
                                write_reg(rd, RegVal::CbufPair { slot0: *s0, off0: *o0, slot1: *s1, off1: *o1, kind: 2 });
                            } else {
                                let mut bases = Vec::new();
                                ra_val.collect_bases(&mut bases);
                                rc_val.collect_bases(&mut bases);
                                if !bases.is_empty() {
                                    write_reg(rd, RegVal::Derived(bases));
                                } else {
                                    write_reg(rd, RegVal::Unknown);
                                }
                            }
                        } else {
                            let mut bases = Vec::new();
                            ra_val.collect_bases(&mut bases);
                            rc_val.collect_bases(&mut bases);
                            if !bases.is_empty() {
                                write_reg(rd, RegVal::Derived(bases));
                            } else {
                                write_reg(rd, RegVal::Unknown);
                            }
                        }
                    }
                    OpKind::LopR | OpKind::LopC | OpKind::Lop3R | OpKind::Lop32i => {
                        let is_or = match inst.kind {
                            OpKind::LopR | OpKind::LopC => ((inst.raw >> 41) & 3) == 1,
                            OpKind::Lop32i => ((inst.raw >> 53) & 3) == 1,
                            OpKind::Lop3R => matches!(((inst.raw >> 28) & 0xff) as u8, 0xfc | 0xfa | 0xee | 0xfe),
                            _ => false,
                        };
                        let rhs = if inst.kind == OpKind::LopC {
                            RegVal::Cbuf { slot: inst.cb_slot(), word_off: inst.cb_word_off() }
                        } else if inst.kind == OpKind::Lop32i {
                            RegVal::Const(inst.imm32())
                        } else {
                            rb_val.clone()
                        };
                        let combine_pair = |x: &RegVal, y: &RegVal| -> Option<RegVal> {
                            match (x, y) {
                                (RegVal::Cbuf { slot: s0, word_off: o0 }, RegVal::Cbuf { slot: s1, word_off: o1 }) => {
                                    Some(RegVal::CbufPair { slot0: *s0, off0: *o0, slot1: *s1, off1: *o1, kind: 1 })
                                }
                                (RegVal::Cbuf { slot: s0, word_off: o0 }, RegVal::CbufShl20 { slot: s1, word_off: o1 }) => {
                                    Some(RegVal::CbufPair { slot0: *s0, off0: *o0, slot1: *s1, off1: *o1, kind: 2 })
                                }
                                (RegVal::CbufShl20 { slot: s1, word_off: o1 }, RegVal::Cbuf { slot: s0, word_off: o0 }) => {
                                    Some(RegVal::CbufPair { slot0: *s0, off0: *o0, slot1: *s1, off1: *o1, kind: 2 })
                                }
                                _ => None,
                            }
                        };
                        if is_or {
                            let paired = combine_pair(&ra_val, &rhs)
                                .or_else(|| if inst.kind == OpKind::Lop3R { combine_pair(&ra_val, &rc_val) } else { None })
                                .or_else(|| if inst.kind == OpKind::Lop3R { combine_pair(&rhs, &rc_val) } else { None });
                            if let Some(p) = paired {
                                write_reg(rd, p);
                            } else {
                                let mut bases = Vec::new();
                                ra_val.collect_bases(&mut bases);
                                rhs.collect_bases(&mut bases);
                                if inst.kind == OpKind::Lop3R {
                                    rc_val.collect_bases(&mut bases);
                                }
                                if !bases.is_empty() {
                                    write_reg(rd, RegVal::Derived(bases));
                                } else {
                                    write_reg(rd, RegVal::Unknown);
                                }
                            }
                        } else if inst.kind == OpKind::Lop3R && matches!((inst.raw >> 28) & 0xff, 0xf0 | 0xcc | 0xaa) {
                            let lut = (inst.raw >> 28) & 0xff;
                            let pass = if lut == 0xf0 { ra_val.clone() } else if lut == 0xcc { rb_val } else { rc_val };
                            write_reg(rd, pass);
                        } else if inst.kind == OpKind::Lop32i && ((inst.raw >> 53) & 3) == 0 && (inst.imm32() == 0x000f_ffff || inst.imm32() == 0xfff0_0000) {
                            // Masking texture ID (& 0xfffff) or sampler handle (& 0xfff00000) preserves Cbuf handle!
                            write_reg(rd, ra_val.clone());
                        } else {
                            let mut bases = Vec::new();
                            ra_val.collect_bases(&mut bases);
                            rhs.collect_bases(&mut bases);
                            if inst.kind == OpKind::Lop3R {
                                rc_val.collect_bases(&mut bases);
                            }
                            if !bases.is_empty() {
                                write_reg(rd, RegVal::Derived(bases));
                            } else {
                                write_reg(rd, RegVal::Unknown);
                            }
                        }
                    }
                    OpKind::IaddR
                    | OpKind::IaddI
                    | OpKind::IaddC
                    | OpKind::Iadd32i
                    | OpKind::Iadd3R
                    | OpKind::Iadd3I
                    | OpKind::Iadd3C
                    | OpKind::IscaddR
                    | OpKind::IscaddI
                    | OpKind::IscaddC
                    | OpKind::Iscadd32i
                    | OpKind::ImadR
                    | OpKind::ImadI
                    | OpKind::ImadC
                    | OpKind::ImadRc
                    | OpKind::Imad32i
                    | OpKind::ImulR
                    | OpKind::ImulI
                    | OpKind::ImulC
                    | OpKind::Imul32i
                    | OpKind::XmadR
                    | OpKind::XmadI
                    | OpKind::XmadC
                    | OpKind::XmadRc
                    | OpKind::ImnmxR
                    | OpKind::ImnmxI
                    | OpKind::ImnmxC
                    | OpKind::IcmpR
                    | OpKind::IcmpI
                    | OpKind::IcmpC
                    | OpKind::IcmpRc
                    | OpKind::SelR
                    | OpKind::SelI
                    | OpKind::SelC
                    | OpKind::LeaR
                    | OpKind::LeaI
                    | OpKind::LeaC
                    | OpKind::LeaHiR
                    | OpKind::LeaHiC
                    | OpKind::ShlR
                    | OpKind::ShlC
                    | OpKind::ShrR
                    | OpKind::ShrI
                    | OpKind::ShrC
                    | OpKind::ShfLR
                    | OpKind::ShfLI
                    | OpKind::ShfRR
                    | OpKind::ShfRI
                    | OpKind::BfeR
                    | OpKind::BfeI
                    | OpKind::BfeC
                    | OpKind::BfiR
                    | OpKind::BfiC
                    | OpKind::BfiRc
                    | OpKind::PrmtR
                    | OpKind::PrmtI
                    | OpKind::PrmtC
                    | OpKind::PrmtRc
                    | OpKind::LopI
                    | OpKind::Lop3I
                    | OpKind::Lop3C => {
                        let mut bases = Vec::new();
                        ra_val.collect_bases(&mut bases);
                        if matches!(
                            inst.kind,
                            OpKind::IaddR
                                | OpKind::Iadd3R
                                | OpKind::IscaddR
                                | OpKind::ImadR
                                | OpKind::ImulR
                                | OpKind::XmadR
                                | OpKind::ImnmxR
                                | OpKind::IcmpR
                                | OpKind::SelR
                                | OpKind::LeaR
                                | OpKind::LeaHiR
                                | OpKind::ShlR
                                | OpKind::ShrR
                                | OpKind::ShfLR
                                | OpKind::ShfRR
                                | OpKind::BfeR
                                | OpKind::BfiR
                                | OpKind::PrmtR
                        ) {
                            rb_val.collect_bases(&mut bases);
                        }
                        if matches!(
                            inst.kind,
                            OpKind::Iadd3R
                                | OpKind::Iadd3I
                                | OpKind::Iadd3C
                                | OpKind::ImadR
                                | OpKind::ImadI
                                | OpKind::ImadC
                                | OpKind::ImadRc
                                | OpKind::XmadR
                                | OpKind::XmadI
                                | OpKind::XmadC
                                | OpKind::XmadRc
                                | OpKind::IcmpR
                                | OpKind::IcmpI
                                | OpKind::IcmpC
                                | OpKind::IcmpRc
                                | OpKind::LeaHiR
                                | OpKind::LeaHiC
                                | OpKind::ShfLR
                                | OpKind::ShfLI
                                | OpKind::ShfRR
                                | OpKind::ShfRI
                                | OpKind::BfiR
                                | OpKind::BfiC
                                | OpKind::BfiRc
                                | OpKind::PrmtR
                                | OpKind::PrmtI
                                | OpKind::PrmtC
                                | OpKind::PrmtRc
                                | OpKind::Lop3I
                                | OpKind::Lop3C
                        ) {
                            rc_val.collect_bases(&mut bases);
                        }
                        if let Some((slot, off)) = cbuf_operand(inst) {
                            RegVal::add_base(&mut bases, (slot, off));
                        }
                        if !bases.is_empty() {
                            write_reg(rd, RegVal::Derived(bases));
                        } else {
                            write_reg(rd, RegVal::Unknown);
                        }
                    }
                    OpKind::Ldg | OpKind::Lds | OpKind::Ldl | OpKind::Ld | OpKind::Ald => {
                        let count = match inst.kind {
                            OpKind::Ald => (((inst.raw >> 47) & 3) + 1) as u8,
                            _ => match (inst.raw >> 48) & 7 {
                                5 => 2,
                                6 | 7 => 4,
                                _ => 1,
                            },
                        };
                        for i in 0..count {
                            if rd.saturating_add(i) < RZ {
                                write_reg(rd + i, RegVal::Unknown);
                            }
                        }
                    }
                    OpKind::Tex | OpKind::TexB | OpKind::Tld | OpKind::TldB | OpKind::Tld4 | OpKind::Tld4B | OpKind::Txd | OpKind::TxdB | OpKind::Txq | OpKind::TxqB | OpKind::Suld | OpKind::SuldB | OpKind::SuldD | OpKind::SuldDB => {
                        for i in 0..4u8 {
                            if rd.saturating_add(i) < RZ {
                                write_reg(rd + i, RegVal::Unknown);
                            }
                        }
                    }
                    OpKind::Texs | OpKind::Tlds | OpKind::Tld4s | OpKind::TexsF16 | OpKind::TldsF16 | OpKind::Tld4sF16 => {
                        let rd2 = ((inst.raw >> 28) & 0xff) as u8;
                        for r in [rd, rd.saturating_add(1), rd2, rd2.saturating_add(1)] {
                            if r < RZ {
                                write_reg(r, RegVal::Unknown);
                            }
                        }
                    }
                    OpKind::Shfl => {
                        // BindlessElimination.cs:176: textureGrad may pass bindless handle through SHFL
                        write_reg(rd, ra_val.clone());
                    }
                    OpKind::Bra | OpKind::Brx | OpKind::Cal | OpKind::Ret | OpKind::Exit | OpKind::Kil | OpKind::Nop | OpKind::Bar | OpKind::Membar | OpKind::Depbar | OpKind::Stg | OpKind::Sts | OpKind::Stl | OpKind::St | OpKind::Ast | OpKind::OutR | OpKind::OutI | OpKind::OutC | OpKind::Sust | OpKind::SustB | OpKind::SustD | OpKind::SustDB | OpKind::Sured | OpKind::SuredB | OpKind::Red | OpKind::R2pR | OpKind::R2pI | OpKind::R2pC | OpKind::FsetpR | OpKind::FsetpI | OpKind::FsetpC | OpKind::IsetpR | OpKind::IsetpI | OpKind::IsetpC | OpKind::Hsetp2R | OpKind::Hsetp2I | OpKind::Hsetp2C | OpKind::DsetpR | OpKind::DsetpI | OpKind::DsetpC | OpKind::Psetp | OpKind::Csetp => {}
                    _ => {
                        write_reg(rd, RegVal::Unknown);
                    }
                }

                // Parallel transitive cbuf-base propagation for SSBO candidate discovery (Patch 0015)
                let mut write_sb = |r: u8, val: Vec<(u32, u32)>| {
                    if r < RZ {
                        if uncond {
                            sb_regs[r as usize] = val;
                        } else {
                            sb_merge(&mut sb_regs[r as usize], &val);
                        }
                    }
                };
                match inst.kind {
                    OpKind::MovC => {
                        write_sb(rd, vec![(inst.cb_slot(), inst.cb_word_off())]);
                    }
                    OpKind::Ldc => {
                        let slot = ((inst.raw >> 36) & 0x1f) as u32;
                        let byte_off = ((inst.raw >> 20) & 0xffff) as u32;
                        let count = match (inst.raw >> 48) & 7 { 5 => 2u32, 6 => 4u32, _ => 1u32 };
                        let static_base = if inst.ra() == RZ {
                            Some(0u32)
                        } else if let RegVal::Const(c) = ra_val {
                            Some(c)
                        } else {
                            None
                        };
                        if let Some(base_b) = static_base {
                            let w0 = base_b.wrapping_add(byte_off) >> 2;
                            for i in 0..count {
                                if (rd as u32) + i < 255 {
                                    let mut v = ra_sb.clone();
                                    sb_merge(&mut v, &[(slot, w0 + i)]);
                                    write_sb(rd + i as u8, v);
                                }
                            }
                        } else {
                            for i in 0..count {
                                if (rd as u32) + i < 255 {
                                    write_sb(rd + i as u8, ra_sb.clone());
                                }
                            }
                        }
                    }
                    OpKind::MovR => {
                        write_sb(rd, rb_sb);
                    }
                    OpKind::MovI | OpKind::Mov32i | OpKind::S2r | OpKind::Cs2r => {
                        write_sb(rd, Vec::new());
                    }
                    OpKind::Stl => {
                        let cnt = match (inst.raw >> 48) & 7 { 5 => 2u32, 6 => 4u32, _ => 1u32 };
                        let imm = (((inst.raw >> 20) as i32) << 8) >> 8;
                        for i in 0..cnt {
                            let sr = rd.saturating_add(i as u8);
                            if sr < RZ && !sb_regs[sr as usize].is_empty() {
                                let key = if inst.ra() == RZ { imm.wrapping_add((i * 4) as i32) } else { i32::MIN };
                                let entry = local_sb.entry(key).or_default();
                                if sb_merge(entry, &sb_regs[sr as usize]) {
                                    changed = true;
                                }
                            }
                        }
                    }
                    OpKind::Ldl => {
                        let cnt = match (inst.raw >> 48) & 7 { 5 => 2u32, 6 => 4u32, _ => 1u32 };
                        let imm = (((inst.raw >> 20) as i32) << 8) >> 8;
                        for i in 0..cnt {
                            let dr = rd.saturating_add(i as u8);
                            if dr < RZ {
                                let mut v = Vec::new();
                                if inst.ra() == RZ {
                                    if let Some(s) = local_sb.get(&imm.wrapping_add((i * 4) as i32)) {
                                        sb_merge(&mut v, s);
                                    }
                                }
                                if let Some(s) = local_sb.get(&i32::MIN) {
                                    sb_merge(&mut v, s);
                                }
                                write_sb(dr, v);
                            }
                        }
                    }
                    OpKind::Sts => {
                        let cnt = match (inst.raw >> 48) & 7 { 5 => 2u32, 6 => 4u32, _ => 1u32 };
                        let imm = (((inst.raw >> 20) as i32) << 8) >> 8;
                        for i in 0..cnt {
                            let sr = rd.saturating_add(i as u8);
                            if sr < RZ && !sb_regs[sr as usize].is_empty() {
                                let key = imm.wrapping_add((i * 4) as i32);
                                let entry = shared_sb.entry(key).or_default();
                                if sb_merge(entry, &sb_regs[sr as usize]) {
                                    changed = true;
                                }
                            }
                        }
                    }
                    OpKind::Lds => {
                        let cnt = match (inst.raw >> 48) & 7 { 5 => 2u32, 6 => 4u32, _ => 1u32 };
                        let imm = (((inst.raw >> 20) as i32) << 8) >> 8;
                        for i in 0..cnt {
                            let dr = rd.saturating_add(i as u8);
                            if dr < RZ {
                                let mut v = Vec::new();
                                if let Some(s) = shared_sb.get(&imm.wrapping_add((i * 4) as i32)) {
                                    sb_merge(&mut v, s);
                                }
                                write_sb(dr, v);
                            }
                        }
                    }
                    OpKind::Ldg => {
                        let cnt = match (inst.raw >> 48) & 7 { 5 => 2u32, 6 | 7 => 4u32, _ => 1u32 };
                        for i in 0..cnt {
                            write_sb(rd.saturating_add(i as u8), Vec::new());
                        }
                    }
                    OpKind::Ld | OpKind::Ald => {
                        let cnt = if inst.kind == OpKind::Ald {
                            (((inst.raw >> 47) & 3) + 1) as u32
                        } else {
                            match (inst.raw >> 48) & 7 { 5 => 2u32, 6 | 7 => 4u32, _ => 1u32 }
                        };
                        for i in 0..cnt {
                            write_sb(rd.saturating_add(i as u8), Vec::new());
                        }
                    }
                    OpKind::Tex | OpKind::TexB | OpKind::Tld | OpKind::TldB | OpKind::Tld4 | OpKind::Tld4B | OpKind::Txd | OpKind::TxdB | OpKind::Txq | OpKind::TxqB | OpKind::Suld | OpKind::SuldB | OpKind::SuldD | OpKind::SuldDB => {
                        for i in 0..4u8 {
                            write_sb(rd.saturating_add(i), Vec::new());
                        }
                    }
                    OpKind::Texs | OpKind::Tlds | OpKind::Tld4s | OpKind::TexsF16 | OpKind::TldsF16 | OpKind::Tld4sF16 => {
                        let rd2 = ((inst.raw >> 28) & 0xff) as u8;
                        for r in [rd, rd.saturating_add(1), rd2, rd2.saturating_add(1)] {
                            write_sb(r, Vec::new());
                        }
                    }
                    OpKind::Bra | OpKind::Brx | OpKind::Cal | OpKind::Ret | OpKind::Exit | OpKind::Kil | OpKind::Nop | OpKind::Bar | OpKind::Membar | OpKind::Depbar | OpKind::Stg | OpKind::St | OpKind::Ast | OpKind::OutR | OpKind::OutI | OpKind::OutC | OpKind::Sust | OpKind::SustB | OpKind::SustD | OpKind::SustDB | OpKind::Sured | OpKind::SuredB | OpKind::Red | OpKind::R2pR | OpKind::R2pI | OpKind::R2pC | OpKind::FsetpR | OpKind::FsetpI | OpKind::FsetpC | OpKind::IsetpR | OpKind::IsetpI | OpKind::IsetpC | OpKind::Hsetp2R | OpKind::Hsetp2I | OpKind::Hsetp2C | OpKind::DsetpR | OpKind::DsetpI | OpKind::DsetpC | OpKind::Psetp | OpKind::Csetp | OpKind::Ssy | OpKind::Sync | OpKind::Pbk | OpKind::Brk | OpKind::Pcnt | OpKind::Cont | OpKind::Pret => {}
                    _ => {
                        // Transitive propagation across all ALU, conversion, shuffle, and 3-src ops
                        let mut v = Vec::new();
                        let reads_ra = !matches!(
                            inst.kind,
                            OpKind::F2fR | OpKind::F2fI | OpKind::F2fC
                                | OpKind::F2iR | OpKind::F2iI | OpKind::F2iC
                                | OpKind::I2fR | OpKind::I2fI | OpKind::I2fC
                                | OpKind::I2iR | OpKind::I2iI | OpKind::I2iC
                                | OpKind::PopcR | OpKind::PopcI | OpKind::PopcC
                                | OpKind::FloR | OpKind::FloI | OpKind::FloC
                                | OpKind::RroR | OpKind::RroI | OpKind::RroC
                                | OpKind::Vote | OpKind::Pset | OpKind::Cset
                        );
                        let reads_rb = matches!(
                            inst.kind,
                            OpKind::FaddR | OpKind::FmulR | OpKind::FmnmxR | OpKind::FsetR | OpKind::Fswzadd
                                | OpKind::Hadd2R | OpKind::Hmul2R | OpKind::Hset2R | OpKind::Hfma2R
                                | OpKind::FfmaR | OpKind::DaddR | OpKind::DmulR | OpKind::DmnmxR | OpKind::DfmaR
                                | OpKind::F2fR | OpKind::F2iR | OpKind::I2fR | OpKind::I2iR
                                | OpKind::PopcR | OpKind::FloR | OpKind::RroR
                                | OpKind::IaddR | OpKind::Iadd3R | OpKind::IscaddR | OpKind::ImadR | OpKind::ImulR
                                | OpKind::XmadR | OpKind::ImnmxR | OpKind::IsetR | OpKind::IcmpR | OpKind::SelR
                                | OpKind::LeaR | OpKind::LeaHiR | OpKind::LopR | OpKind::Lop3R
                                | OpKind::ShlR | OpKind::ShrR | OpKind::ShfLR | OpKind::ShfRR
                                | OpKind::BfeR | OpKind::BfiR | OpKind::PrmtR | OpKind::P2rR
                        );
                        let reads_rc = matches!(
                            inst.kind,
                            OpKind::FfmaR | OpKind::FfmaI | OpKind::FfmaC | OpKind::FfmaRc
                                | OpKind::Hfma2R | OpKind::Hfma2I | OpKind::Hfma2C | OpKind::Hfma2Rc
                                | OpKind::DfmaR | OpKind::DfmaI | OpKind::DfmaC | OpKind::DfmaRc
                                | OpKind::Iadd3R | OpKind::Iadd3I | OpKind::Iadd3C
                                | OpKind::ImadR | OpKind::ImadI | OpKind::ImadC | OpKind::ImadRc
                                | OpKind::XmadR | OpKind::XmadI | OpKind::XmadC | OpKind::XmadRc
                                | OpKind::IcmpR | OpKind::IcmpI | OpKind::IcmpC | OpKind::IcmpRc
                                | OpKind::LeaHiR | OpKind::LeaHiC
                                | OpKind::Lop3R | OpKind::Lop3I | OpKind::Lop3C
                                | OpKind::ShfLR | OpKind::ShfLI | OpKind::ShfRR | OpKind::ShfRI
                                | OpKind::BfiR | OpKind::BfiI | OpKind::BfiC | OpKind::BfiRc
                                | OpKind::PrmtR | OpKind::PrmtI | OpKind::PrmtC | OpKind::PrmtRc
                        );
                        if reads_ra { sb_merge(&mut v, &ra_sb); }
                        if reads_rb { sb_merge(&mut v, &rb_sb); }
                        if reads_rc { sb_merge(&mut v, &rc_sb); }
                        if let Some((slot, off)) = cbuf_operand(inst) {
                            sb_merge(&mut v, &[(slot, off)]);
                        }
                        write_sb(rd, v);
                    }
                }

                // Parallel FragmentCoord origin tracking (Patch 0027)
                if job.stage == Stage::Fragment {
                    let rb_fc = if inst.rb() < RZ { fc_regs[inst.rb() as usize] } else { false };
                    let mut write_fc = |r: u8, val: bool| {
                        if r < RZ {
                            if uncond {
                                fc_regs[r as usize] = val;
                            } else if val {
                                fc_regs[r as usize] = true;
                            }
                        }
                    };
                    match inst.kind {
                        OpKind::Ipa => {
                            let idx_flag = ((inst.raw >> 38) & 1) != 0;
                            let imm = ((inst.raw >> 28) & 0x3ff) as u32;
                            let ipa_op = ((inst.raw >> 52) & 3) as u32;
                            let is_fc = !idx_flag && ipa_op != 1 && (imm == 0x70 || imm == 0x74);
                            write_fc(rd, is_fc);
                        }
                        OpKind::Ald => {
                            let is_patch = ((inst.raw >> 31) & 1) != 0;
                            let is_phys = ((inst.raw >> 32) & 1) != 0;
                            let cnt = (((inst.raw >> 47) & 3) + 1) as u8;
                            let imm = ((inst.raw >> 20) & 0x7ff) as u32;
                            for i in 0..cnt {
                                let off = imm + (i as u32) * 4;
                                write_fc(
                                    rd.saturating_add(i),
                                    !is_patch && !is_phys && (off == 0x70 || off == 0x74),
                                );
                            }
                        }
                        OpKind::MovR => {
                            write_fc(rd, rb_fc);
                        }
                        OpKind::Ldg | OpKind::Lds | OpKind::Ldl | OpKind::Ld => {
                            let count = match (inst.raw >> 48) & 7 {
                                5 => 2u8,
                                6 | 7 => 4u8,
                                _ => 1u8,
                            };
                            for i in 0..count {
                                write_fc(rd.saturating_add(i), false);
                            }
                        }
                        OpKind::Tex
                        | OpKind::TexB
                        | OpKind::Tld
                        | OpKind::TldB
                        | OpKind::Tld4
                        | OpKind::Tld4B
                        | OpKind::Txd
                        | OpKind::TxdB
                        | OpKind::Txq
                        | OpKind::TxqB
                        | OpKind::Suld
                        | OpKind::SuldB
                        | OpKind::SuldD
                        | OpKind::SuldDB => {
                            for i in 0..4u8 {
                                write_fc(rd.saturating_add(i), false);
                            }
                        }
                        OpKind::Texs
                        | OpKind::Tlds
                        | OpKind::Tld4s
                        | OpKind::TexsF16
                        | OpKind::TldsF16
                        | OpKind::Tld4sF16 => {
                            let rd2 = ((inst.raw >> 28) & 0xff) as u8;
                            for r in [rd, rd.saturating_add(1), rd2, rd2.saturating_add(1)] {
                                write_fc(r, false);
                            }
                        }
                        OpKind::Bra
                        | OpKind::Brx
                        | OpKind::Cal
                        | OpKind::Ret
                        | OpKind::Exit
                        | OpKind::Kil
                        | OpKind::Nop
                        | OpKind::Bar
                        | OpKind::Membar
                        | OpKind::Depbar
                        | OpKind::Stg
                        | OpKind::Sts
                        | OpKind::Stl
                        | OpKind::St
                        | OpKind::Ast
                        | OpKind::OutR
                        | OpKind::OutI
                        | OpKind::OutC
                        | OpKind::Sust
                        | OpKind::SustB
                        | OpKind::SustD
                        | OpKind::SustDB
                        | OpKind::Sured
                        | OpKind::SuredB
                        | OpKind::Red
                        | OpKind::R2pR
                        | OpKind::R2pI
                        | OpKind::R2pC
                        | OpKind::FsetpR
                        | OpKind::FsetpI
                        | OpKind::FsetpC
                        | OpKind::IsetpR
                        | OpKind::IsetpI
                        | OpKind::IsetpC
                        | OpKind::Hsetp2R
                        | OpKind::Hsetp2I
                        | OpKind::Hsetp2C
                        | OpKind::DsetpR
                        | OpKind::DsetpI
                        | OpKind::DsetpC
                        | OpKind::Psetp
                        | OpKind::Csetp => {}
                        _ => {
                            write_fc(rd, false);
                        }
                    }
                }
            }
            for &succ in &succs[bi] {
                for r in 0..255usize {
                    if blk_in[succ][r].join(&regs[r]) {
                        changed = true;
                    }
                    if sb_merge(&mut blk_in_sb[succ][r], &sb_regs[r]) {
                        changed = true;
                    }
                    if fc_regs[r] && !blk_in_fc[succ][r] {
                        blk_in_fc[succ][r] = true;
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    map.inst_aoffi = inst_aoffi;

    // 2. Collect all resources, registers, attributes, and capabilities across all reachable blocks.
    let mut next_binding = 1u32;
    let mut cbuf_slots: BTreeSet<u32> = BTreeSet::new();
    let mut cbuf_dyn_slots: BTreeSet<u32> = BTreeSet::new();
    let mut tex_dedup: HashMap<(i32, i32, u32, u32), usize> = HashMap::new();
    let mut img_dedup: HashMap<(i32, i32, u32, u32), usize> = HashMap::new();
    let mut sbuf_dedup: HashMap<(u32, u32, bool), usize> = HashMap::new();

    let mut used_gprs = map.used_gprs;
    let mut used_preds = map.used_preds;
    let mut mark_gpr = |r: u8| {
        if r < RZ {
            used_gprs[r as usize] = true;
        }
    };
    let mut mark_pred = |p: u8| {
        if p < 7 {
            used_preds[p as usize] = true;
        }
    };

    // Helper: unpack handle from RegVal for bindless texture/image
    let unpack_bindless_handle = |val: &RegVal, is_image: bool| -> (i32, i32) {
        match val {
            RegVal::Cbuf { slot, word_off } | RegVal::CbufShl20 { slot, word_off } => (*slot as i32, *word_off as i32),
            RegVal::CbufPair { slot0, off0, slot1, off1, kind } => {
                if is_image {
                    (*slot0 as i32, *off0 as i32)
                } else {
                    let packed_slots = (*slot0 as i32) | (((*slot1 as i32) + 1) << 16);
                    let packed_handle = ((*off0 as i32) & 0x3fff) | (((*off1 as i32) & 0x3fff) << 14) | ((*kind as i32) << 28);
                    (packed_slots, packed_handle)
                }
            }
            RegVal::Derived(v) if !v.is_empty() => {
                let (s, o) = v[0];
                (s as i32, o as i32)
            }
            _ => (-1, 0),
        }
    };

    // Pre-pass: record explicit hardware dimensionality per (cbuf_slot, handle) from all
    // non-TXQ texture & surface ops so TXQ/TXQ.B (and TMML in MKW offline mode) inherit 3D/Array/Cube/Shadow/Buffer
    // types without creating duplicate 2D bindings.
    let canon_tex_slot = |cb_slot: i32| -> i32 {
        if job.mkw_mode && cb_slot < 0 {
            if job.stage == Stage::Compute { 0 } else { 2 }
        } else {
            cb_slot
        }
    };
    let mut handle_hint_types: HashMap<(i32, i32), SamplerType> = HashMap::new();
    let update_hint = |hints: &mut HashMap<(i32, i32), SamplerType>, key: (i32, i32), s: SamplerType| {
        hints
            .entry(key)
            .and_modify(|cur| {
                // Prefer higher-specificity types (Array / Shadow / 3D / Cube / MS) over plain 2D
                let cur_score = (cur.0 != SamplerType::TEXTURE_2D) as u8
                    + (cur.is_array() as u8) * 2
                    + (cur.is_shadow() as u8) * 2;
                let new_score = (s.0 != SamplerType::TEXTURE_2D) as u8
                    + (s.is_array() as u8) * 2
                    + (s.is_shadow() as u8) * 2;
                if new_score > cur_score {
                    *cur = s;
                }
            })
            .or_insert(s);
    };
    for blk in &cfg.blocks {
        for inst in &blk.insts {
            if inst.is_always_false() {
                continue;
            }
            match inst.kind {
                OpKind::Tex | OpKind::TexB | OpKind::Tld | OpKind::TldB | OpKind::Tld4 | OpKind::Tld4B | OpKind::Txd | OpKind::TxdB | OpKind::Tmml | OpKind::TmmlB => {
                    if job.mkw_mode && matches!(inst.kind, OpKind::Tmml | OpKind::TmmlB) {
                        continue;
                    }
                    let is_bindless = matches!(inst.kind, OpKind::TexB | OpKind::TldB | OpKind::Tld4B | OpKind::TxdB | OpKind::TmmlB);
                    let (cb_slot, h) = if is_bindless {
                        let orig = inst_origins.get(&inst.addr);
                        let hval = if inst.kind == OpKind::TxdB { orig.map(|o| &o.0) } else { orig.map(|o| &o.1) };
                        hval.map(|v| unpack_bindless_handle(v, false)).unwrap_or((-1, 0))
                    } else {
                        (-1, ((inst.raw >> 36) & 0x1fff) as i32)
                    };
                    let mut s = tex_dim_to_sampler_type(((inst.raw >> 28) & 7) as u32);
                    if matches!(inst.kind, OpKind::Tex | OpKind::TexB | OpKind::Tld4 | OpKind::Tld4B) && ((inst.raw >> 50) & 1) != 0 {
                        s.0 |= SamplerType::SHADOW;
                    }
                    if matches!(inst.kind, OpKind::Tld | OpKind::TldB) {
                        let ms = ((inst.raw >> 50) & 1) != 0;
                        let lod = ((inst.raw >> 55) & 1) != 0;
                        let toff = ((inst.raw >> 35) & 1) != 0;
                        if ms { s.0 |= SamplerType::MULTISAMPLE; }
                        if s.0 == SamplerType::TEXTURE_1D && !lod && !toff && !ms && is_bindless {
                            s = SamplerType(SamplerType::TEXTURE_BUFFER);
                        }
                    }
                    if s.base() == SamplerType::TEXTURE_1D {
                        s = SamplerType(SamplerType::TEXTURE_2D | (s.0 & !SamplerType::MASK));
                    }
                    update_hint(&mut handle_hint_types, (canon_tex_slot(cb_slot), h), s);
                }
                OpKind::Texs | OpKind::TexsF16 | OpKind::Tlds | OpKind::TldsF16 => {
                    let h = ((inst.raw >> 36) & 0x1fff) as i32;
                    let target = ((inst.raw >> 53) & 0xf) as u32;
                    let mut s = if matches!(inst.kind, OpKind::Texs | OpKind::TexsF16) {
                        texs_target_to_sampler_type(target)
                    } else {
                        tlds_target_to_sampler_type(target)
                    };
                    if s.base() == SamplerType::TEXTURE_1D {
                        s = SamplerType(SamplerType::TEXTURE_2D | (s.0 & !SamplerType::MASK));
                    }
                    update_hint(&mut handle_hint_types, (canon_tex_slot(-1), h), s);
                }
                OpKind::Suld | OpKind::SuldB | OpKind::SuldD | OpKind::SuldDB | OpKind::Sust | OpKind::SustB | OpKind::SustD | OpKind::SustDB | OpKind::Suatom | OpKind::SuatomB | OpKind::SuatomB2 | OpKind::SuatomCas | OpKind::SuatomCasB | OpKind::Sured | OpKind::SuredB => {
                    let is_bindless = matches!(inst.kind, OpKind::SuldB | OpKind::SuldDB | OpKind::SustB | OpKind::SustDB | OpKind::SuatomB | OpKind::SuatomB2 | OpKind::SuatomCasB | OpKind::SuredB);
                    let (cb_slot, h) = if is_bindless {
                        inst_origins
                            .get(&inst.addr)
                            .map(|o| unpack_bindless_handle(&o.2, true))
                            .unwrap_or((-1, 0))
                    } else {
                        (-1, ((inst.raw >> 36) & 0x1fff) as i32)
                    };
                    let dim = ((inst.raw >> 33) & 7) as u32;
                    let mut s = su_dim_to_sampler_type(dim);
                    if !job.mkw_mode && s.base() == SamplerType::TEXTURE_1D {
                        s = SamplerType(SamplerType::TEXTURE_2D | (s.0 & !SamplerType::MASK));
                    }
                    update_hint(&mut handle_hint_types, (canon_tex_slot(cb_slot), h), s);
                }
                _ => {}
            }
        }
    }

    // Pass A: collect textures, images, sbufs, cbufs, registers, attributes
    for blk in &cfg.blocks {
        for (index, inst) in blk.insts.iter().enumerate() {
            if inst.is_always_false() {
                continue;
            }
            mark_pred(inst.pred);

            // Cbuf usage (skip pure handle-only c[2] loads? Keep all non-handle cbufs, plus check later)
            if let Some((slot, off)) = cbuf_operand(inst) {
                if slot < 18 {
                    cbuf_slots.insert(slot);
                }
                if job.stage == Stage::Vertex && slot == 0 {
                    let cnt = if inst.kind == OpKind::Ldc && inst.ra() == RZ {
                        match (inst.raw >> 48) & 7 {
                            5 => 2u32,
                            6 => 4u32,
                            _ => 1u32,
                        }
                    } else {
                        1u32
                    };
                    for i in 0..cnt {
                        match off.wrapping_add(i) {
                            0x190 => map.uses_base_vertex = true,
                            0x191 => map.uses_base_instance = true,
                            0x192 => map.uses_draw_index = true,
                            _ => {}
                        }
                    }
                }
            }

            // Record GPR / Pred / CC / Feature usage
            match inst.kind {
                OpKind::Nop | OpKind::Depbar | OpKind::Membar | OpKind::Exit | OpKind::Kil | OpKind::Ret | OpKind::Bra | OpKind::Cal | OpKind::Ssy | OpKind::Sync | OpKind::Pbk | OpKind::Brk | OpKind::Pcnt | OpKind::Cont | OpKind::Pret => {
                    if inst.kind == OpKind::Kil && job.stage == Stage::Fragment {
                        map.uses_kil = true;
                    }
                    if matches!(inst.kind, OpKind::Bra | OpKind::Exit | OpKind::Ret | OpKind::Kil | OpKind::Sync | OpKind::Brk | OpKind::Cont) && inst.ccc() != 15 {
                        map.uses_cc = true;
                    }
                }
                OpKind::Brx => {
                    mark_gpr(inst.ra());
                    if inst.ccc() != 15 {
                        map.uses_cc = true;
                    }
                }
                OpKind::MovR => {
                    mark_gpr(inst.rd());
                    mark_gpr(inst.rb());
                }
                OpKind::MovI | OpKind::MovC | OpKind::Mov32i => {
                    mark_gpr(inst.rd());
                }
                OpKind::SelR => {
                    mark_gpr(inst.rd());
                    mark_gpr(inst.ra());
                    mark_gpr(inst.rb());
                    mark_pred(((inst.raw >> 39) & 7) as u8);
                }
                OpKind::SelI | OpKind::SelC => {
                    mark_gpr(inst.rd());
                    mark_gpr(inst.ra());
                    mark_pred(((inst.raw >> 39) & 7) as u8);
                }
                OpKind::FaddR | OpKind::FmulR | OpKind::FmnmxR | OpKind::FsetR | OpKind::IaddR | OpKind::IscaddR | OpKind::ImulR | OpKind::ImnmxR | OpKind::IsetR | OpKind::LopR | OpKind::ShlR | OpKind::ShrR | OpKind::BfeR | OpKind::Fswzadd | OpKind::Hadd2R | OpKind::Hmul2R | OpKind::Hset2R | OpKind::LeaR => {
                    mark_gpr(inst.rd());
                    mark_gpr(inst.ra());
                    mark_gpr(inst.rb());
                    if matches!(inst.kind, OpKind::FmnmxR | OpKind::FsetR | OpKind::ImnmxR | OpKind::IsetR | OpKind::Hset2R) {
                        mark_pred(((inst.raw >> 39) & 7) as u8);
                    }
                    if matches!(inst.kind, OpKind::LopR | OpKind::LeaR) {
                        mark_pred(((inst.raw >> 48) & 7) as u8);
                    }
                    if matches!(inst.kind, OpKind::Fswzadd) {
                        map.uses_subgroup_shuffle = true;
                    }
                    if ((inst.raw >> 47) & 1) != 0 && !matches!(inst.kind, OpKind::Hadd2R | OpKind::Hmul2R | OpKind::Hset2R | OpKind::LeaR) {
                        map.uses_cc = true;
                    }
                    if matches!(inst.kind, OpKind::IaddR) && ((inst.raw >> 43) & 1) != 0 {
                        map.uses_cc = true;
                    }
                }
                OpKind::FaddI | OpKind::FaddC | OpKind::Fadd32i | OpKind::FmulI | OpKind::FmulC | OpKind::Fmul32i | OpKind::FmnmxI | OpKind::FmnmxC | OpKind::FsetI | OpKind::FsetC | OpKind::IaddI | OpKind::IaddC | OpKind::Iadd32i | OpKind::IscaddI | OpKind::IscaddC | OpKind::Iscadd32i | OpKind::ImulI | OpKind::ImulC | OpKind::Imul32i | OpKind::ImnmxI | OpKind::ImnmxC | OpKind::IsetI | OpKind::IsetC | OpKind::LopI | OpKind::LopC | OpKind::Lop32i | OpKind::ShlI | OpKind::ShlC | OpKind::ShrI | OpKind::ShrC | OpKind::BfeI | OpKind::BfeC | OpKind::Hadd2I | OpKind::Hadd2C | OpKind::Hadd232i | OpKind::Hmul2I | OpKind::Hmul2C | OpKind::Hmul232i | OpKind::Hset2I | OpKind::Hset2C | OpKind::LeaI | OpKind::LeaC | OpKind::Mufu => {
                    mark_gpr(inst.rd());
                    mark_gpr(inst.ra());
                    if matches!(inst.kind, OpKind::FmnmxI | OpKind::FmnmxC | OpKind::FsetI | OpKind::FsetC | OpKind::ImnmxI | OpKind::ImnmxC | OpKind::IsetI | OpKind::IsetC | OpKind::Hset2I | OpKind::Hset2C) {
                        mark_pred(((inst.raw >> 39) & 7) as u8);
                    }
                    if matches!(inst.kind, OpKind::LopI | OpKind::LopC | OpKind::LeaI | OpKind::LeaC) {
                        mark_pred(((inst.raw >> 48) & 7) as u8);
                    }
                    if matches!(inst.kind, OpKind::Iadd32i | OpKind::Fadd32i | OpKind::Fmul32i | OpKind::Lop32i | OpKind::Iscadd32i) {
                        if ((inst.raw >> 52) & 1) != 0 {
                            map.uses_cc = true;
                        }
                        if inst.kind == OpKind::Iadd32i && ((inst.raw >> 53) & 1) != 0 {
                            map.uses_cc = true;
                        }
                    } else if ((inst.raw >> 47) & 1) != 0 && !matches!(inst.kind, OpKind::Mufu | OpKind::Hadd2I | OpKind::Hadd2C | OpKind::Hadd232i | OpKind::Hmul2I | OpKind::Hmul2C | OpKind::Hmul232i | OpKind::Hset2I | OpKind::Hset2C | OpKind::LeaI | OpKind::LeaC) {
                        map.uses_cc = true;
                    }
                }
                OpKind::FfmaR | OpKind::Hfma2R | OpKind::Iadd3R | OpKind::ImadR | OpKind::XmadR | OpKind::IcmpR | OpKind::Lop3R | OpKind::ShfLR | OpKind::ShfRR | OpKind::BfiR | OpKind::PrmtR | OpKind::LeaHiR => {
                    mark_gpr(inst.rd());
                    mark_gpr(inst.ra());
                    mark_gpr(inst.rb());
                    mark_gpr(inst.rc());
                    if matches!(inst.kind, OpKind::Lop3R | OpKind::LeaHiR) {
                        mark_pred(((inst.raw >> 48) & 7) as u8);
                    }
                    if matches!(inst.kind, OpKind::XmadR) && (((inst.raw >> 47) & 1) != 0 || ((inst.raw >> 38) & 1) != 0) {
                        map.uses_cc = true;
                    }
                    if matches!(inst.kind, OpKind::Iadd3R) && (((inst.raw >> 47) & 1) != 0 || ((inst.raw >> 48) & 1) != 0) {
                        map.uses_cc = true;
                    }
                }
                OpKind::FfmaI | OpKind::FfmaC | OpKind::FfmaRc | OpKind::Ffma32i | OpKind::Hfma2I | OpKind::Hfma2C | OpKind::Hfma2Rc | OpKind::Hfma232i | OpKind::Iadd3I | OpKind::Iadd3C | OpKind::ImadI | OpKind::ImadC | OpKind::ImadRc | OpKind::Imad32i | OpKind::XmadI | OpKind::XmadC | OpKind::XmadRc | OpKind::IcmpI | OpKind::IcmpC | OpKind::IcmpRc | OpKind::Lop3I | OpKind::Lop3C | OpKind::ShfLI | OpKind::ShfRI | OpKind::BfiI | OpKind::BfiC | OpKind::BfiRc | OpKind::PrmtI | OpKind::PrmtC | OpKind::PrmtRc | OpKind::LeaHiC => {
                    mark_gpr(inst.rd());
                    mark_gpr(inst.ra());
                    if !matches!(inst.kind, OpKind::Ffma32i | OpKind::Hfma232i | OpKind::Imad32i) {
                        mark_gpr(inst.rc());
                    }
                    if matches!(inst.kind, OpKind::XmadI) && (((inst.raw >> 47) & 1) != 0 || ((inst.raw >> 38) & 1) != 0) {
                        map.uses_cc = true;
                    }
                    if matches!(inst.kind, OpKind::XmadC | OpKind::XmadRc) && (((inst.raw >> 47) & 1) != 0 || ((inst.raw >> 54) & 1) != 0) {
                        map.uses_cc = true;
                    }
                    if matches!(inst.kind, OpKind::Iadd3I | OpKind::Iadd3C) && (((inst.raw >> 47) & 1) != 0 || ((inst.raw >> 48) & 1) != 0) {
                        map.uses_cc = true;
                    }
                }
                OpKind::F2fR | OpKind::F2iR | OpKind::I2fR | OpKind::I2iR | OpKind::PopcR | OpKind::FloR | OpKind::RroR => {
                    mark_gpr(inst.rd());
                    mark_gpr(inst.rb());
                    if matches!(inst.kind, OpKind::F2fR) {
                        let dst_fmt = (inst.raw >> 8) & 3;
                        let src_fmt = (inst.raw >> 10) & 3;
                        if dst_fmt == 3 || src_fmt == 3 {
                            if !job.softfloat64 { map.uses_float64 = true; }
                            mark_gpr(inst.rd().saturating_add(1));
                            mark_gpr(inst.rb().saturating_add(1));
                        }
                    }
                }
                OpKind::F2fI | OpKind::F2fC | OpKind::F2iI | OpKind::F2iC | OpKind::I2fI | OpKind::I2fC | OpKind::I2iI | OpKind::I2iC | OpKind::PopcI | OpKind::PopcC | OpKind::FloI | OpKind::FloC | OpKind::RroI | OpKind::RroC => {
                    mark_gpr(inst.rd());
                    if matches!(inst.kind, OpKind::F2fI | OpKind::F2fC) {
                        let dst_fmt = (inst.raw >> 8) & 3;
                        let src_fmt = (inst.raw >> 10) & 3;
                        if dst_fmt == 3 || src_fmt == 3 {
                            if !job.softfloat64 { map.uses_float64 = true; }
                            mark_gpr(inst.rd().saturating_add(1));
                        }
                    }
                }
                OpKind::DaddR | OpKind::DmulR | OpKind::DmnmxR | OpKind::DaddI | OpKind::DaddC | OpKind::DmulI | OpKind::DmulC | OpKind::DmnmxI | OpKind::DmnmxC | OpKind::DfmaR | OpKind::DfmaI | OpKind::DfmaC | OpKind::DfmaRc | OpKind::DsetpR | OpKind::DsetpI | OpKind::DsetpC => {
                    if !job.softfloat64 {
                        map.uses_float64 = true;
                    }
                    mark_gpr(inst.rd());
                    mark_gpr(inst.rd().saturating_add(1));
                    mark_gpr(inst.ra());
                    mark_gpr(inst.ra().saturating_add(1));
                    if matches!(inst.kind, OpKind::DaddR | OpKind::DmulR | OpKind::DmnmxR | OpKind::DfmaR | OpKind::DsetpR) {
                        mark_gpr(inst.rb());
                        mark_gpr(inst.rb().saturating_add(1));
                    }
                    if matches!(inst.kind, OpKind::DfmaR | OpKind::DfmaI | OpKind::DfmaC | OpKind::DfmaRc) {
                        mark_gpr(inst.rc());
                        mark_gpr(inst.rc().saturating_add(1));
                    }
                    if matches!(inst.kind, OpKind::DsetpR | OpKind::DsetpI | OpKind::DsetpC) {
                        mark_pred(((inst.raw >> 3) & 7) as u8);
                        mark_pred((inst.raw & 7) as u8);
                        mark_pred(((inst.raw >> 39) & 7) as u8);
                    }
                }
                OpKind::FsetpR | OpKind::IsetpR | OpKind::Hsetp2R => {
                    mark_gpr(inst.ra());
                    mark_gpr(inst.rb());
                    mark_pred(((inst.raw >> 3) & 7) as u8);
                    mark_pred((inst.raw & 7) as u8);
                    mark_pred(((inst.raw >> 39) & 7) as u8);
                    if inst.kind == OpKind::IsetpR && ((inst.raw >> 43) & 1) != 0 {
                        map.uses_cc = true;
                    }
                }
                OpKind::FsetpI | OpKind::FsetpC | OpKind::IsetpI | OpKind::IsetpC | OpKind::Hsetp2I | OpKind::Hsetp2C => {
                    mark_gpr(inst.ra());
                    mark_pred(((inst.raw >> 3) & 7) as u8);
                    mark_pred((inst.raw & 7) as u8);
                    mark_pred(((inst.raw >> 39) & 7) as u8);
                    if matches!(inst.kind, OpKind::IsetpI | OpKind::IsetpC) && ((inst.raw >> 43) & 1) != 0 {
                        map.uses_cc = true;
                    }
                }
                OpKind::Psetp => {
                    mark_pred(((inst.raw >> 3) & 7) as u8);
                    mark_pred((inst.raw & 7) as u8);
                    mark_pred(((inst.raw >> 12) & 7) as u8);
                    mark_pred(((inst.raw >> 29) & 7) as u8);
                    mark_pred(((inst.raw >> 39) & 7) as u8);
                }
                OpKind::Pset | OpKind::Cset => {
                    mark_gpr(inst.rd());
                    mark_pred(((inst.raw >> 39) & 7) as u8);
                    if inst.kind == OpKind::Cset { map.uses_cc = true; }
                }
                OpKind::Csetp => {
                    mark_pred(((inst.raw >> 3) & 7) as u8);
                    mark_pred((inst.raw & 7) as u8);
                    mark_pred(((inst.raw >> 39) & 7) as u8);
                    map.uses_cc = true;
                }
                OpKind::P2rR | OpKind::P2rI | OpKind::P2rC => {
                    mark_gpr(inst.rd());
                    mark_gpr(inst.ra());
                    if inst.kind == OpKind::P2rR { mark_gpr(inst.rb()); }
                    for p in 0..7u8 { mark_pred(p); }
                    if ((inst.raw >> 40) & 1) != 0 { map.uses_cc = true; }
                }
                OpKind::R2pR | OpKind::R2pI | OpKind::R2pC => {
                    mark_gpr(inst.ra());
                    if inst.kind == OpKind::R2pR { mark_gpr(inst.rb()); }
                    for p in 0..7u8 { mark_pred(p); }
                    if ((inst.raw >> 40) & 1) != 0 { map.uses_cc = true; }
                }
                OpKind::S2r | OpKind::Cs2r => {
                    mark_gpr(inst.rd());
                    let sreg = ((inst.raw >> 20) & 0xff) as u32;
                    match sreg {
                        0 => { map.uses_lane_id = true; map.uses_subgroup_ballot = true; }
                        17 => { map.uses_invocation_id = true; }
                        32 | 33 | 34 | 35 => { map.uses_local_inv_id = true; }
                        37 | 38 | 39 => { map.uses_workgroup_id = true; }
                        56..=60 => {
                            map.uses_lane_mask_bits |= 1u8 << (sreg - 56);
                            map.uses_subgroup_ballot = true;
                        }
                        _ => {}
                    }
                }
                OpKind::Vote => {
                    mark_gpr(inst.rd());
                    mark_pred(((inst.raw >> 39) & 7) as u8);
                    mark_pred(((inst.raw >> 45) & 7) as u8);
                    map.uses_subgroup_vote = true;
                    map.uses_subgroup_ballot = true;
                }
                OpKind::Redux => {
                    mark_gpr(inst.rd());
                    mark_gpr(inst.ra());
                    map.uses_subgroup_arithmetic = true;
                }
                OpKind::Hmma => {
                    let depth_is_8 = ((inst.raw >> 48) & 1) != 0;
                    let rd = inst.rd();
                    let ra = inst.ra();
                    let rb = inst.rb();
                    let rc = inst.rc();
                    mark_gpr(rd);
                    mark_gpr(rd.saturating_add(1));
                    let a_cnt = if depth_is_8 { 2u8 } else { 4u8 };
                    let b_cnt = if depth_is_8 { 1u8 } else { 2u8 };
                    for i in 0..a_cnt {
                        mark_gpr(ra.saturating_add(i));
                    }
                    for i in 0..b_cnt {
                        mark_gpr(rb.saturating_add(i));
                    }
                    if rc != RZ {
                        mark_gpr(rc);
                        mark_gpr(rc.saturating_add(1));
                    }
                    map.uses_hmma = true;
                    map.uses_subgroup_shuffle = true;
                    map.uses_lane_id = true;
                    map.uses_subgroup_ballot = true;
                }
                OpKind::Shfl => {
                    mark_gpr(inst.rd());
                    mark_gpr(inst.ra());
                    if ((inst.raw >> 28) & 1) == 0 { mark_gpr(inst.rb()); }
                    if ((inst.raw >> 29) & 1) == 0 { mark_gpr(inst.rc()); }
                    mark_pred(((inst.raw >> 48) & 7) as u8);
                    map.uses_subgroup_shuffle = true;
                    map.uses_lane_id = true;
                    map.uses_subgroup_ballot = true;
                }
                OpKind::Bar => {
                    mark_pred(((inst.raw >> 39) & 7) as u8);
                }
                OpKind::Ldc => {
                    mark_gpr(inst.ra());
                    if job.mkw_mode && inst.ra() != RZ {
                        let slot = ((inst.raw >> 36) & 0x1f) as u32;
                        if slot < 18 && slot != 17 {
                            cbuf_dyn_slots.insert(slot);
                        }
                    }
                    let cnt = match (inst.raw >> 48) & 7 { 5 => 2, 6 => 4, _ => 1 };
                    for i in 0..cnt { mark_gpr(inst.rd().saturating_add(i)); }
                }
                OpKind::Ldl | OpKind::Stl => {
                    map.uses_local_mem = true;
                    mark_gpr(inst.ra());
                    let cnt = match (inst.raw >> 48) & 7 { 5 => 2, 6 => 4, _ => 1 };
                    for i in 0..cnt { mark_gpr(inst.rd().saturating_add(i)); }
                    let imm = (((inst.raw >> 20) as i32) << 8) >> 8;
                    if imm >= 0 {
                        map.max_local_offset = map.max_local_offset.max(imm as u32 + cnt as u32 * 4);
                    }
                }
                OpKind::Lds | OpKind::Sts => {
                    map.uses_shared_mem = true;
                    mark_gpr(inst.ra());
                    let cnt = match (inst.raw >> 48) & 7 { 5 => 2, 6 => 4, _ => 1 };
                    for i in 0..cnt { mark_gpr(inst.rd().saturating_add(i)); }
                    let imm = (((inst.raw >> 20) as i32) << 8) >> 8;
                    if imm >= 0 {
                        map.max_shared_offset = map.max_shared_offset.max(imm as u32 + cnt as u32 * 4);
                    }
                }
                OpKind::Atoms | OpKind::AtomsCas => {
                    map.uses_shared_mem = true;
                    mark_gpr(inst.rd());
                    mark_gpr(inst.ra());
                    mark_gpr(inst.rb());
                    if inst.kind == OpKind::AtomsCas {
                        mark_gpr(inst.rb().saturating_add(1));
                    } else {
                        let imm_words = (((inst.raw >> 30) as i32) << 10) >> 10;
                        if imm_words >= 0 {
                            map.max_shared_offset = map.max_shared_offset.max(((imm_words as u32) + 1).saturating_mul(4));
                        }
                    }
                }
                OpKind::Ldg | OpKind::Stg | OpKind::Atom | OpKind::AtomCas | OpKind::Red => {
                    let is_write = !matches!(inst.kind, OpKind::Ldg);
                    mark_gpr(inst.ra());
                    let ext = match inst.kind {
                        OpKind::Ldg | OpKind::Stg => ((inst.raw >> 45) & 1) != 0,
                        OpKind::Atom | OpKind::Red | OpKind::AtomCas => ((inst.raw >> 48) & 1) != 0,
                        _ => false,
                    };
                    if ext && inst.ra() < 254 {
                        mark_gpr(inst.ra() + 1);
                    }
                    match inst.kind {
                        OpKind::Ldg | OpKind::Stg => {
                            let cnt = match (inst.raw >> 48) & 7 { 5 => 2, 6 | 7 => 4, _ => 1 };
                            for i in 0..cnt { mark_gpr(inst.rd().saturating_add(i)); }
                        }
                        OpKind::Atom | OpKind::AtomCas => {
                            mark_gpr(inst.rd());
                            mark_gpr(inst.rb());
                            if inst.kind == OpKind::AtomCas {
                                mark_gpr(inst.rb().saturating_add(1));
                            }
                        }
                        OpKind::Red => {
                            mark_gpr(inst.rd()); // SrcB is in bits 0..8 for Red!
                        }
                        _ => {}
                    }

                    // Resolve global address -> storage buffer candidate(s)
                    let mut cands: Vec<(u32, u32)> = Vec::new();
                    let guarded = job.storage_candidates_version == 1;
                    if let Some((lo_bases, hi_bases)) = inst_sb_origins.get(&inst.addr) {
                        if ext {
                            let hi_pairs: Vec<(u32, u32)> = hi_bases
                                .iter()
                                .filter(|&&(s, o)| s < 18 && (o & 1) == 1 && (o - 1) < 0x3fff)
                                .map(|&(s, o)| (s, o - 1))
                                .collect();
                            if guarded {
                                // Patch 0015 (storage_candidates_version == 1): collect ALL transitive
                                // even-offset cbuf candidates feeding addr_lo (matching GlobalToStorage.cs).
                                // Prefer exact 64-bit lo/hi pairs first, then remaining even addr_lo bases.
                                for &(s, o) in lo_bases {
                                    if s < 18 && (o & 1) == 0 && o < 0x3fff && hi_pairs.contains(&(s, o)) && !cands.contains(&(s, o)) {
                                        cands.push((s, o));
                                    }
                                }
                                for &(s, o) in lo_bases {
                                    if s < 18 && (o & 1) == 0 && o < 0x3fff && !cands.contains(&(s, o)) {
                                        cands.push((s, o));
                                    }
                                }
                                // Fallback: only consult hi_pairs if addr_lo produced no even candidates.
                                if cands.is_empty() {
                                    for &(s, even_o) in &hi_pairs {
                                        if !cands.contains(&(s, even_o)) {
                                            cands.push((s, even_o));
                                        }
                                    }
                                }
                            } else {
                                // Exact 64-bit pair match: Ra holds even base_lo (slot, even_o) and Ra+1 holds base_hi (slot, even_o + 1).
                                for &(s, o) in lo_bases {
                                    if s < 18 && (o & 1) == 0 && o < 0x3fff && hi_pairs.contains(&(s, o)) && !cands.contains(&(s, o)) {
                                        cands.push((s, o));
                                    }
                                }
                                // Fallback 1: any valid high-word pair (slot, odd_o - 1) from Ra+1
                                if cands.is_empty() {
                                    for &(s, even_o) in &hi_pairs {
                                        if !cands.contains(&(s, even_o)) {
                                            cands.push((s, even_o));
                                        }
                                    }
                                }
                                // Fallback 2: any even-aligned base from Ra
                                if cands.is_empty() {
                                    for &(s, o) in lo_bases {
                                        if s < 18 && (o & 1) == 0 && o < 0x3fff && !cands.contains(&(s, o)) {
                                            cands.push((s, o));
                                        }
                                    }
                                }
                            }
                        } else {
                            for &(s, o) in lo_bases {
                                let even_o = o & !1;
                                if s < 18 && even_o < 0x3fff && !cands.contains(&(s, even_o)) {
                                    cands.push((s, even_o));
                                }
                            }
                        }
                    }

                    // In MKW offline NVN2 compute mode, storage buffer addresses live exclusively in c[0]'s
                    // resource table (ub .. tb, 16-byte stride). Drop unrelated user cbuf slots (e.g. c[3]/c[4]).
                    if job.mkw_mode {
                        if let Some(c0) = &job.c0 {
                            let ub = (0x10 + c0.root_bytes) as u32;
                            let tb = ub + 16 * (c0.counts[1] + c0.counts[2]);
                            cands.retain(|&(s, o)| {
                                let byte = o * 4;
                                s == 0 && byte >= ub && byte < tb && (byte - ub) % 16 == 0
                            });
                        }
                    }

                    // Fallback: if no candidate found on NVN2 compute with c0, check c0 storage buffer table
                    if cands.is_empty() {
                        if let Some(c0) = &job.c0 {
                            let sb_base = (0x10 + c0.root_bytes + 16 * c0.counts[1] as i32) as u32;
                            for k in 0..c0.counts[2] {
                                let woff = (sb_base + 16 * k) / 4;
                                if !cands.contains(&(0, woff)) {
                                    cands.push((0, woff));
                                }
                            }
                        }
                    }

                    let mut sb_indices = Vec::new();
                    for (cb_slot, cb_offset) in cands {
                        // Guarded ops also read c[cb_slot][cb_offset..+1] to check address range!
                        cbuf_slots.insert(cb_slot);
                        let key = (cb_slot, cb_offset, guarded);
                        let idx = if let Some(&existing) = sbuf_dedup.get(&key) {
                            if is_write {
                                map.sbufs[existing].flags |= SSBO_FLAG_WRITE;
                            }
                            existing
                        } else {
                            let idx = map.sbufs.len();
                            let binding = next_binding;
                            next_binding += 1;
                            let mut flags = if is_write { SSBO_FLAG_WRITE } else { 0 };
                            if guarded {
                                flags |= SSBO_FLAG_GUARDED;
                            }
                            map.sbufs.push(ResolvedSbuf {
                                binding,
                                slot: idx as u32,
                                cb_slot,
                                cb_offset,
                                flags,
                            });
                            sbuf_dedup.insert(key, idx);
                            idx
                        };
                        sb_indices.push(idx);
                    }
                    map.inst_sbufs.insert(inst.addr, sb_indices);
                }
                OpKind::Ld | OpKind::St => {
                    mark_gpr(inst.rd());
                    mark_gpr(inst.ra());
                }
                OpKind::Al2p | OpKind::Isberd => {
                    mark_gpr(inst.rd());
                    mark_gpr(inst.ra());
                }
                OpKind::Ald => {
                    if matches!(job.stage, Stage::Task | Stage::Mesh) {
                        mark_gpr(inst.rd());
                        mark_gpr(inst.ra());
                        if ((inst.raw >> 32) & 1) == 0 {
                            map.uses_workgroup_id = true;
                        }
                    } else {
                        let cnt = (((inst.raw >> 47) & 3) + 1) as u8;
                        for i in 0..cnt { mark_gpr(inst.rd().saturating_add(i)); }
                        mark_gpr(inst.ra());
                        mark_gpr(inst.rc()); // SrcB is bits 39..47 in Ald!
                        let imm = ((inst.raw >> 20) & 0x7ff) as u32;
                        let is_out = ((inst.raw >> 32) & 1) != 0;
                        for i in 0..(cnt as u32) {
                            let off = imm + i * 4;
                            record_attr(&mut map, off, is_out, job.stage);
                        }
                    }
                }
                OpKind::Ast => {
                    if matches!(job.stage, Stage::Task | Stage::Mesh) {
                        mark_gpr(inst.rd());
                        mark_gpr(inst.ra());
                    } else {
                        let cnt = (((inst.raw >> 47) & 3) + 1) as u8;
                        for i in 0..cnt { mark_gpr(inst.rd().saturating_add(i)); } // SrcB is bits 0..8
                        mark_gpr(inst.ra());
                        mark_gpr(inst.rc());
                        let imm = ((inst.raw >> 20) & 0x7ff) as u32;
                        for i in 0..(cnt as u32) {
                            let off = imm + i * 4;
                            record_attr(&mut map, off, true, job.stage);
                            if off == 0x3a0 && job.stage == Stage::Geometry {
                                let reg = inst.rd().saturating_add(i as u8);
                                map.gs_mask_may_multicast |= !viewport_zero_or_cull(&blk.insts[..index], reg);
                            }
                        }
                    }
                }
                OpKind::Ipa => {
                    mark_gpr(inst.rd());
                    mark_gpr(inst.ra());
                    mark_gpr(inst.rb());
                    mark_gpr(inst.rc());
                    let idx_flag = ((inst.raw >> 38) & 1) != 0;
                    let imm = ((inst.raw >> 28) & 0x3ff) as u32;
                    if idx_flag {
                        map.uses_frag_coord = true;
                        map.in_user_attrs = 0xffff_ffff;
                    } else {
                        record_attr(&mut map, imm, false, job.stage);
                        if (0x80..0x280).contains(&imm) {
                            let loc = ((imm - 0x80) >> 4) as usize;
                            if let Some(h) = sph {
                                if h.imap_types[loc].first_used() == PixelImap::Perspective {
                                    map.uses_frag_coord = true;
                                }
                            }
                        }
                    }
                }
                OpKind::OutR | OpKind::OutI | OpKind::OutC => {
                    mark_gpr(inst.rd());
                    mark_gpr(inst.ra());
                    if inst.kind == OpKind::OutR { mark_gpr(inst.rb()); }
                }
                OpKind::Tex | OpKind::TexB | OpKind::Tld | OpKind::TldB | OpKind::Tld4 | OpKind::Tld4B | OpKind::Txd | OpKind::TxdB | OpKind::Txq | OpKind::TxqB | OpKind::Texs | OpKind::Tlds | OpKind::Tld4s | OpKind::TexsF16 | OpKind::TldsF16 | OpKind::Tld4sF16 | OpKind::Tmml | OpKind::TmmlB => {
                    // Mark source/dest GPRs conservatively (up to 4 contiguous regs for Ra/Rb/Rd)
                    for i in 0..4u8 {
                        mark_gpr(inst.rd().saturating_add(i));
                        mark_gpr(inst.ra().saturating_add(i));
                        if !matches!(inst.kind, OpKind::Txq | OpKind::TxqB) {
                            mark_gpr(inst.rb().saturating_add(i));
                        }
                    }
                    if matches!(inst.kind, OpKind::Texs | OpKind::Tlds | OpKind::Tld4s | OpKind::TexsF16 | OpKind::TldsF16 | OpKind::Tld4sF16) {
                        let rd2 = ((inst.raw >> 28) & 0xff) as u8;
                        mark_gpr(rd2);
                        mark_gpr(rd2.saturating_add(1));
                    }

                    let is_bindless = matches!(inst.kind, OpKind::TexB | OpKind::TldB | OpKind::Tld4B | OpKind::TxdB | OpKind::TxqB | OpKind::TmmlB);
                    let (cbuf_slot, handle) = if is_bindless {
                        let orig = inst_origins.get(&inst.addr);
                        let hval = match inst.kind {
                            OpKind::TxdB | OpKind::TxqB => orig.map(|o| &o.0),
                            _ => orig.map(|o| &o.1),
                        };
                        hval.map(|v| unpack_bindless_handle(v, false)).unwrap_or((-1, 0))
                    } else {
                        (-1, ((inst.raw >> 36) & 0x1fff) as i32)
                    };

                    let mut stype = match inst.kind {
                        OpKind::Tex | OpKind::TexB => {
                            let mut s = tex_dim_to_sampler_type(((inst.raw >> 28) & 7) as u32);
                            if ((inst.raw >> 50) & 1) != 0 { s.0 |= SamplerType::SHADOW; }
                            if s.base() == SamplerType::TEXTURE_1D {
                                s = SamplerType(SamplerType::TEXTURE_2D | (s.0 & !SamplerType::MASK));
                            }
                            s
                        }
                        OpKind::Tld | OpKind::TldB => {
                            let mut s = tex_dim_to_sampler_type(((inst.raw >> 28) & 7) as u32);
                            let ms = ((inst.raw >> 50) & 1) != 0;
                            let lod = ((inst.raw >> 55) & 1) != 0;
                            let toff = ((inst.raw >> 35) & 1) != 0;
                            if ms { s.0 |= SamplerType::MULTISAMPLE; }
                            if s.0 == SamplerType::TEXTURE_1D && !lod && !toff && !ms {
                                let is_buf = is_bindless || job.query_sampler_type(handle, cbuf_slot, &mut map.tex_queried, &mut map.notes).0 == SamplerType::TEXTURE_BUFFER;
                                if is_buf {
                                    s = SamplerType(SamplerType::TEXTURE_BUFFER);
                                }
                            }
                            if s.base() == SamplerType::TEXTURE_1D {
                                s = SamplerType(SamplerType::TEXTURE_2D | (s.0 & !SamplerType::MASK));
                            }
                            s
                        }
                        OpKind::Tld4 | OpKind::Tld4B => {
                            let mut s = tex_dim_to_sampler_type(((inst.raw >> 28) & 7) as u32);
                            if ((inst.raw >> 50) & 1) != 0 { s.0 |= SamplerType::SHADOW; }
                            if s.base() == SamplerType::TEXTURE_1D {
                                s = SamplerType(SamplerType::TEXTURE_2D | (s.0 & !SamplerType::MASK));
                            }
                            map.uses_gather_extended = true;
                            s
                        }
                        OpKind::Txd | OpKind::TxdB | OpKind::Tmml | OpKind::TmmlB => {
                            if matches!(inst.kind, OpKind::Tmml | OpKind::TmmlB) {
                                map.uses_image_query = true;
                                if job.mkw_mode {
                                    if let Some(&hint) = handle_hint_types.get(&(canon_tex_slot(cbuf_slot), handle)) {
                                        hint
                                    } else {
                                        let mut s = tex_dim_to_sampler_type(((inst.raw >> 28) & 7) as u32);
                                        if s.base() == SamplerType::TEXTURE_1D {
                                            s = SamplerType(SamplerType::TEXTURE_2D | (s.0 & !SamplerType::MASK));
                                        }
                                        s
                                    }
                                } else {
                                    let mut s = tex_dim_to_sampler_type(((inst.raw >> 28) & 7) as u32);
                                    if s.base() == SamplerType::TEXTURE_1D {
                                        s = SamplerType(SamplerType::TEXTURE_2D | (s.0 & !SamplerType::MASK));
                                    }
                                    s
                                }
                            } else {
                                let mut s = tex_dim_to_sampler_type(((inst.raw >> 28) & 7) as u32);
                                if s.base() == SamplerType::TEXTURE_1D {
                                    s = SamplerType(SamplerType::TEXTURE_2D | (s.0 & !SamplerType::MASK));
                                }
                                s
                            }
                        }
                        OpKind::Texs | OpKind::TexsF16 => {
                            let mut s = texs_target_to_sampler_type(((inst.raw >> 53) & 0xf) as u32);
                            if s.base() == SamplerType::TEXTURE_1D {
                                s = SamplerType(SamplerType::TEXTURE_2D | (s.0 & !SamplerType::MASK));
                            }
                            s
                        }
                        OpKind::Tlds | OpKind::TldsF16 => {
                            let target = ((inst.raw >> 53) & 0xf) as u32;
                            let mut s = tlds_target_to_sampler_type(target);
                            if target == 0 && job.query_sampler_type(handle, cbuf_slot, &mut map.tex_queried, &mut map.notes).0 == SamplerType::TEXTURE_BUFFER {
                                s = SamplerType(SamplerType::TEXTURE_BUFFER);
                            }
                            if s.base() == SamplerType::TEXTURE_1D {
                                s = SamplerType(SamplerType::TEXTURE_2D | (s.0 & !SamplerType::MASK));
                            }
                            s
                        }
                        OpKind::Tld4s | OpKind::Tld4sF16 => {
                            let mut s = SamplerType(SamplerType::TEXTURE_2D);
                            if ((inst.raw >> 50) & 1) != 0 { s.0 |= SamplerType::SHADOW; }
                            map.uses_gather_extended = true;
                            s
                        }
                        OpKind::Txq | OpKind::TxqB => {
                            map.uses_image_query = true;
                            let queried = job
                                .try_query_sampler_type(handle, cbuf_slot, &mut map.tex_queried)
                                .or_else(|| handle_hint_types.get(&(canon_tex_slot(cbuf_slot), handle)).copied())
                                .unwrap_or_else(|| {
                                    job.query_sampler_type(handle, cbuf_slot, &mut map.tex_queried, &mut map.notes)
                                });
                            if queried.base() == SamplerType::TEXTURE_1D {
                                SamplerType(SamplerType::TEXTURE_2D | (queried.0 & !SamplerType::MASK))
                            } else {
                                queried
                            }
                        }
                        _ => SamplerType(SamplerType::TEXTURE_2D),
                    };

                    // Query sampler format & type (records tex_queried just like Ryujinx!)
                    let fmt = job.query_sampler_format(handle, cbuf_slot, &mut map.tex_queried);
                    if stype.base() == SamplerType::TEXTURE_BUFFER {
                        map.uses_sampled_buffer = true;
                    }
                    let int_coords = matches!(
                        inst.kind,
                        OpKind::Tld | OpKind::TldB | OpKind::Tlds | OpKind::TldsF16 | OpKind::Txq | OpKind::TxqB
                    );
                    // Also check unnormalized coord query + Patch 0027 (gl_FragCoord-driven texture sample)
                    let tex_unnorm = !job.query_texture_coord_normalized(handle, cbuf_slot);
                    let inst_unnorm = !int_coords && (tex_unnorm || inst_frag_coord_tex.contains(&inst.addr));
                    if inst_unnorm {
                        map.uses_image_query = true;
                        map.inst_unnorm_tex.insert(inst.addr);
                    }
                    let _ = &mut stype;

                    let mut tex_flags = 0u32;
                    if int_coords || inst_unnorm {
                        tex_flags |= TEX_FLAG_NEEDS_SCALE_VALUE;
                        let can_scale = matches!(job.stage, Stage::Vertex | Stage::Fragment | Stage::Compute)
                            && stype.base() == SamplerType::TEXTURE_2D;
                        if !can_scale {
                            tex_flags |= TEX_FLAG_RES_SCALE_UNSUPPORTED;
                        }
                    }

                    let dedup_cbuf = canon_tex_slot(cbuf_slot);
                    let dedup_key = (dedup_cbuf, handle, stype.0, fmt as u32);
                    let tidx = if let Some(&existing) = tex_dedup.get(&dedup_key) {
                        map.textures[existing].flags |= tex_flags;
                        map.textures[existing].unnormalized |= tex_unnorm;
                        existing
                    } else {
                        let idx = map.textures.len();
                        let binding = next_binding;
                        next_binding += 1;
                        map.textures.push(ResolvedTex {
                            binding,
                            sampler_type: stype,
                            format: fmt,
                            cbuf_slot,
                            handle,
                            separate: false,
                            flags: tex_flags,
                            unnormalized: tex_unnorm,
                        });
                        tex_dedup.insert(dedup_key, idx);
                        idx
                    };
                    map.inst_tex.insert(inst.addr, tidx);
                }
                OpKind::Suld | OpKind::SuldB | OpKind::SuldD | OpKind::SuldDB | OpKind::Sust | OpKind::SustB | OpKind::SustD | OpKind::SustDB | OpKind::Suatom | OpKind::SuatomB | OpKind::SuatomB2 | OpKind::SuatomCas | OpKind::SuatomCasB | OpKind::Sured | OpKind::SuredB => {
                    for i in 0..4u8 {
                        mark_gpr(inst.rd().saturating_add(i));
                        mark_gpr(inst.ra().saturating_add(i));
                    }
                    if matches!(inst.kind, OpKind::Suatom | OpKind::SuatomB | OpKind::SuatomB2 | OpKind::SuatomCas | OpKind::SuatomCasB) {
                        mark_gpr(inst.rb());
                        mark_gpr(inst.rb().saturating_add(1));
                    }
                    let is_bindless = matches!(inst.kind, OpKind::SuldB | OpKind::SuldDB | OpKind::SustB | OpKind::SustDB | OpKind::SuatomB | OpKind::SuatomB2 | OpKind::SuatomCasB | OpKind::SuredB);
                    if is_bindless {
                        mark_gpr(inst.rc());
                    }

                    let (cbuf_slot, handle) = if is_bindless {
                        inst_origins
                            .get(&inst.addr)
                            .map(|o| unpack_bindless_handle(&o.2, true))
                            .unwrap_or((-1, 0))
                    } else {
                        (-1, ((inst.raw >> 36) & 0x1fff) as i32)
                    };

                    let dim = ((inst.raw >> 33) & 7) as u32;
                    let mut stype = su_dim_to_sampler_type(dim);
                    if !job.mkw_mode && stype.base() == SamplerType::TEXTURE_1D {
                        stype = SamplerType(SamplerType::TEXTURE_2D | (stype.0 & !SamplerType::MASK));
                    }
                    if stype.base() == SamplerType::TEXTURE_BUFFER {
                        map.uses_image_buffer = true;
                    }

                    let is_atomic = matches!(inst.kind, OpKind::Suatom | OpKind::SuatomB | OpKind::SuatomB2 | OpKind::SuatomCas | OpKind::SuatomCasB | OpKind::Sured | OpKind::SuredB);
                    let is_write = matches!(inst.kind, OpKind::Sust | OpKind::SustB | OpKind::SustD | OpKind::SustDB) || is_atomic;
                    let is_read = matches!(inst.kind, OpKind::Suld | OpKind::SuldB | OpKind::SuldD | OpKind::SuldDB) || is_atomic;

                    let fmt = if is_atomic {
                        let size_bits = match inst.kind {
                            OpKind::Suatom => ((inst.raw >> 51) & 7) as u32,
                            OpKind::SuatomB | OpKind::SuatomB2 => ((inst.raw >> 36) & 7) as u32,
                            OpKind::Sured | OpKind::SuredB => ((inst.raw >> 20) & 7) as u32,
                            _ => 0,
                        };
                        match size_bits {
                            0 => TextureFormat::R32Uint,
                            1 => TextureFormat::R32Sint,
                            3 => TextureFormat::R32Float,
                            6 => job.query_texture_format(handle, cbuf_slot, &mut map.img_queried, &mut map.notes),
                            _ => TextureFormat::R32Uint,
                        }
                    } else {
                        // Patch 0005 & 0020: storage images without atomics use Format::Unknown
                        // with StorageImageReadWithoutFormat / StorageImageWriteWithoutFormat!
                        if is_read { map.uses_storage_read_no_fmt = true; }
                        if is_write { map.uses_storage_write_no_fmt = true; }
                        TextureFormat::Unknown
                    };

                    // Query img slot if non-bindless or c0 (for img_queried)
                    if !is_atomic {
                        let slot = if job.c0.is_some() {
                            job.tex_slot(handle, cbuf_slot)
                        } else {
                            let bytes = (handle & 0x3fff) * 4;
                            if (cbuf_slot < 0 || (cbuf_slot & 0xffff) == 2)
                                && bytes >= crate::protocol::IMG_BASE
                                && bytes < crate::protocol::TEX_BASE
                                && (bytes - crate::protocol::IMG_BASE) % 8 == 0
                            {
                                (bytes - crate::protocol::IMG_BASE) / 8
                            } else {
                                -1
                            }
                        };
                        if slot >= 0 {
                            map.img_queried.insert(slot);
                        }
                    }

                    let cache_op = ((inst.raw >> 24) & 3) as u32;
                    let is_coherent = matches!(
                        inst.kind,
                        OpKind::Suld
                            | OpKind::SuldB
                            | OpKind::SuldD
                            | OpKind::SuldDB
                            | OpKind::Sust
                            | OpKind::SustB
                            | OpKind::SustD
                            | OpKind::SustDB
                    ) && (cache_op == 1 || cache_op == 3);
                    let mut img_flags = TEX_FLAG_NEEDS_SCALE_VALUE;
                    let can_scale = matches!(job.stage, Stage::Vertex | Stage::Fragment | Stage::Compute)
                        && !is_write
                        && stype.base() == SamplerType::TEXTURE_2D;
                    if !can_scale {
                        img_flags |= TEX_FLAG_RES_SCALE_UNSUPPORTED;
                    }
                    if is_write {
                        img_flags |= TEX_FLAG_IMAGE_STORE;
                    }
                    if is_coherent {
                        img_flags |= TEX_FLAG_IMAGE_COHERENT;
                    }

                    let dedup_cbuf = canon_tex_slot(cbuf_slot);
                    let dedup_key = (dedup_cbuf, handle, stype.0, fmt as u32);
                    let iidx = if let Some(&existing) = img_dedup.get(&dedup_key) {
                        let entry = &mut map.images[existing];
                        entry.read |= is_read;
                        entry.write |= is_write;
                        entry.atomic |= is_atomic;
                        entry.flags |= img_flags;
                        if fmt != TextureFormat::Unknown {
                            entry.format = fmt;
                        }
                        existing
                    } else {
                        let idx = map.images.len();
                        let binding = next_binding;
                        next_binding += 1;
                        map.images.push(ResolvedImg {
                            binding,
                            sampler_type: stype,
                            format: fmt,
                            cbuf_slot,
                            handle,
                            flags: img_flags,
                            read: is_read,
                            write: is_write,
                            atomic: is_atomic,
                        });
                        img_dedup.insert(dedup_key, idx);
                        idx
                    };
                    map.inst_img.insert(inst.addr, iidx);
                }
                OpKind::Unknown => {}
            }
        }
    }

    map.used_gprs = used_gprs;
    map.used_preds = used_preds;

    // Assign bindings to constant buffers (after textures/images/sbufs, or deterministic sorted order).
    // Dynamic cbuf reads index directly into the std140 uvec4[4096] UBO via branchless masking + OpSelect,
    // avoiding separate flags:2 CB{n}W readonly SSBO views (which trigger NVIDIA Blackwell 621.xx IP-invalid
    // device faults and 64 KiB per-miss scratch churn).
    let _ = cbuf_dyn_slots;
    for slot in cbuf_slots {
        let binding = next_binding;
        next_binding += 1;
        map.cbuf_slot_to_binding.insert(slot, binding);
        map.cbufs.push(CbufDesc { binding, slot, flags: 0 });
    }

    // Ensure local/shared memory sizes respect SPH/job hints
    if let Some(h) = sph {
        let lbytes = h.local_memory_bytes();
        if lbytes > map.max_local_offset {
            map.max_local_offset = lbytes;
        }
    }
    if job.shared_bytes > map.max_shared_offset {
        map.max_shared_offset = job.shared_bytes;
    }

    if job.mkw_mode && job.stage == Stage::Compute {
        detect_first_store(cfg, job, &mut map);
    }

    map
}

/// Detects compute shader preamble stores executed only by the dispatch's first invocation
/// (`if (global_x == 0) sb[k] = const;` or `if ((global_x | global_y) == 0) sb[k] = const;`)
/// so the runtime can run them in a separate single-workgroup pass before the main dispatch
/// via `SpecId 0x7ff0` (`FIRST_STORE`: 0 = default, 1 = store-only + return, 2 = skip stores).
fn detect_first_store(cfg: &Cfg, job: &JobConfig, map: &mut ResourceMap) {
    let Some(entry) = cfg.blocks.first() else {
        return;
    };
    let [lx, ly, lz] = job.local;
    if lz != 1 {
        return;
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum FsVal {
        Unknown,
        Const,
        Cta(u8),
        Tid(u8),
        ShlCta(u8, u32),
        XmadLo(u8, u32),
        XmadHi(u8, u32),
        Global(u8, u32),
    }

    let mut rv = [FsVal::Unknown; 256];
    rv[RZ as usize] = FsVal::Const;
    let mut pred_first: [Option<u8>; 7] = [None; 7];
    let mut stores: Vec<u32> = Vec::new();
    let mut form: u8 = 0;

    for inst in &entry.insts {
        if inst.is_always_false() {
            continue;
        }
        let is_mem_or_ctrl = matches!(
            inst.kind,
            OpKind::Bra
                | OpKind::Brx
                | OpKind::Cal
                | OpKind::Ret
                | OpKind::Exit
                | OpKind::Kil
                | OpKind::Bar
                | OpKind::Membar
                | OpKind::Sts
                | OpKind::Stl
                | OpKind::St
                | OpKind::Sust
                | OpKind::SustB
                | OpKind::SustD
                | OpKind::SustDB
                | OpKind::Sured
                | OpKind::SuredB
                | OpKind::Atom
                | OpKind::AtomCas
                | OpKind::Atoms
                | OpKind::AtomsCas
                | OpKind::Red
                | OpKind::Suatom
                | OpKind::SuatomB
                | OpKind::SuatomCas
                | OpKind::SuatomCasB
        );
        if is_mem_or_ctrl {
            break;
        }

        if inst.kind == OpKind::Stg {
            if !inst.is_unconditional()
                && inst.pred_inv
                && (inst.pred as usize) < 7
                && map.inst_sbufs.get(&inst.addr).is_some_and(|v| !v.is_empty())
            {
                let p = inst.pred as usize;
                let ls_size = ((inst.raw >> 48) & 7) as u32;
                let val_is_const = ls_size <= 4 && (inst.rd() == RZ || rv[inst.rd() as usize] == FsVal::Const);
                if let Some(f) = pred_first[p] {
                    if val_is_const && (form == 0 || form == f) {
                        stores.push(inst.addr);
                        form = f;
                        continue;
                    }
                }
            }
            break;
        }

        if !inst.is_unconditional() {
            let rd = inst.rd() as usize;
            if rd < 255 {
                rv[rd] = FsVal::Unknown;
            }
            match inst.kind {
                OpKind::IsetpR | OpKind::IsetpI | OpKind::IsetpC
                | OpKind::FsetpR | OpKind::FsetpI | OpKind::FsetpC
                | OpKind::Hsetp2R | OpKind::Hsetp2I | OpKind::Hsetp2C
                | OpKind::DsetpR | OpKind::DsetpI | OpKind::DsetpC
                | OpKind::Psetp | OpKind::Csetp => {
                    let p0 = ((inst.raw >> 3) & 7) as usize;
                    let p1 = (inst.raw & 7) as usize;
                    if p0 < 7 { pred_first[p0] = None; }
                    if p1 < 7 { pred_first[p1] = None; }
                }
                OpKind::LopR | OpKind::LopI | OpKind::LopC | OpKind::Lop3R => {
                    let dp = ((inst.raw >> 48) & 7) as usize;
                    if dp < 7 { pred_first[dp] = None; }
                }
                _ => {}
            }
            continue;
        }

        let rd = inst.rd() as usize;
        let ra = inst.ra() as usize;
        let rb = inst.rb() as usize;
        let rc = inst.rc() as usize;

        match inst.kind {
            OpKind::Nop | OpKind::Depbar | OpKind::Ssy | OpKind::Sync | OpKind::Pbk | OpKind::Pcnt | OpKind::Pret => {}
            OpKind::S2r => {
                if rd < 255 {
                    let sreg = ((inst.raw >> 20) & 0xff) as u32;
                    rv[rd] = match sreg {
                        37 => FsVal::Cta(0),
                        38 => FsVal::Cta(1),
                        33 => FsVal::Tid(0),
                        34 => FsVal::Tid(1),
                        _ => FsVal::Unknown,
                    };
                }
            }
            OpKind::Mov32i | OpKind::MovI => {
                if rd < 255 {
                    rv[rd] = FsVal::Const;
                }
            }
            OpKind::MovR => {
                if rd < 255 {
                    rv[rd] = rv[rb];
                }
            }
            OpKind::ShlI => {
                if rd < 255 {
                    let sh = inst.imm20_raw() & 31;
                    rv[rd] = match rv[ra] {
                        FsVal::Cta(ax) => FsVal::ShlCta(ax, 1u32.wrapping_shl(sh)),
                        _ => FsVal::Unknown,
                    };
                }
            }
            OpKind::IaddR => {
                if rd < 255 {
                    rv[rd] = match (rv[ra], rv[rb]) {
                        (FsVal::ShlCta(ax, k), FsVal::Tid(ax2)) | (FsVal::Tid(ax2), FsVal::ShlCta(ax, k))
                            if ax == ax2 => FsVal::Global(ax, k),
                        _ => FsVal::Unknown,
                    };
                }
            }
            OpKind::IscaddR => {
                if rd < 255 {
                    let sh = ((inst.raw >> 39) & 0x1f) as u32;
                    let avg_mode = ((inst.raw >> 48) & 3) as u32;
                    if avg_mode == 0 {
                        rv[rd] = match (rv[ra], rv[rb]) {
                            (FsVal::Cta(ax), FsVal::Tid(ax2)) if ax == ax2 && sh < 32 => {
                                FsVal::Global(ax, 1u32 << sh)
                            }
                            (FsVal::XmadHi(ax, k), FsVal::XmadLo(ax2, k2)) if ax == ax2 && k == k2 && sh == 16 => {
                                FsVal::Global(ax, k)
                            }
                            _ => FsVal::Unknown,
                        };
                    } else {
                        rv[rd] = FsVal::Unknown;
                    }
                }
            }
            OpKind::XmadI => {
                if rd < 255 {
                    let imm = ((inst.raw >> 20) & 0xffff) as u32;
                    let hi_a = ((inst.raw >> 53) & 1) != 0;
                    let psl = ((inst.raw >> 36) & 1) != 0;
                    let mode = ((inst.raw >> 50) & 3) as u32;
                    rv[rd] = if !hi_a && !psl && mode == 0 {
                        match (rv[ra], rv[rc]) {
                            (FsVal::Cta(ax), FsVal::Tid(ax2)) if ax == ax2 => FsVal::XmadLo(ax, imm),
                            (FsVal::Cta(ax), FsVal::XmadHi(ax2, k)) if ax == ax2 && imm == 0 => FsVal::XmadHi(ax, k),
                            _ => FsVal::Unknown,
                        }
                    } else if hi_a && !psl && mode == 0 && inst.rc() == RZ {
                        match rv[ra] {
                            FsVal::Cta(ax) => FsVal::XmadHi(ax, imm),
                            _ => FsVal::Unknown,
                        }
                    } else if psl {
                        match (rv[ra], rv[rc]) {
                            (FsVal::Cta(ax), FsVal::XmadLo(ax2, k)) if ax == ax2 => FsVal::Global(ax, k),
                            _ => FsVal::Unknown,
                        }
                    } else {
                        FsVal::Unknown
                    };
                }
            }
            OpKind::IsetpR | OpKind::IsetpI => {
                let p0 = ((inst.raw >> 3) & 7) as usize;
                let p1 = (inst.raw & 7) as usize;
                if p0 < 7 { pred_first[p0] = None; }
                if p1 < 7 { pred_first[p1] = None; }
                let icomp = ((inst.raw >> 49) & 7) as u32;
                let extended = ((inst.raw >> 43) & 1) != 0;
                let sp = ((inst.raw >> 39) & 7) as u32;
                let sp_inv = ((inst.raw >> 42) & 1) != 0;
                let bop = ((inst.raw >> 45) & 3) as u32;
                let rhs_zero = match inst.kind {
                    OpKind::IsetpR => inst.rb() == RZ,
                    OpKind::IsetpI => inst.imm20_signed() == 0,
                    _ => false,
                };
                if icomp == 5 && !extended && sp == 7 && !sp_inv && bop == 0 && rhs_zero {
                    if ly == 1 && rv[ra] == FsVal::Global(0, lx) && p0 < 7 {
                        pred_first[p0] = Some(1);
                    }
                }
            }
            OpKind::Lop3R => {
                if rd < 255 { rv[rd] = FsVal::Unknown; }
                let dp = ((inst.raw >> 48) & 7) as usize;
                if dp < 7 {
                    pred_first[dp] = None;
                    let lut = ((inst.raw >> 28) & 0xff) as u8;
                    let pred_op = ((inst.raw >> 36) & 3) as u32;
                    if pred_op == 3 {
                        let pair = match lut {
                            0xfc => Some((rv[ra], rv[rb])),
                            0xfa => Some((rv[ra], rv[rc])),
                            0xee => Some((rv[rb], rv[rc])),
                            _ => None,
                        };
                        if let Some((v1, v2)) = pair {
                            let is_xy = (v1 == FsVal::Global(0, lx) && v2 == FsVal::Global(1, ly))
                                || (v1 == FsVal::Global(1, ly) && v2 == FsVal::Global(0, lx));
                            if is_xy {
                                pred_first[dp] = Some(2);
                            }
                        }
                    }
                }
            }
            OpKind::LopR => {
                if rd < 255 { rv[rd] = FsVal::Unknown; }
                let dp = ((inst.raw >> 48) & 7) as usize;
                if dp < 7 {
                    pred_first[dp] = None;
                    let lop = ((inst.raw >> 41) & 3) as u32;
                    let neg_a = ((inst.raw >> 39) & 1) != 0;
                    let neg_b = ((inst.raw >> 40) & 1) != 0;
                    let pred_op = ((inst.raw >> 44) & 3) as u32;
                    if lop == 1 && !neg_a && !neg_b && pred_op == 3 {
                        let is_xy = (rv[ra] == FsVal::Global(0, lx) && rv[rb] == FsVal::Global(1, ly))
                            || (rv[ra] == FsVal::Global(1, ly) && rv[rb] == FsVal::Global(0, lx));
                        if is_xy {
                            pred_first[dp] = Some(2);
                        }
                    }
                }
            }
            OpKind::Ldg | OpKind::Lds | OpKind::Ldl | OpKind::Ld | OpKind::Ldc => {
                let cnt = match (inst.raw >> 48) & 7 { 5 => 2usize, 6 | 7 => 4usize, _ => 1usize };
                for i in 0..cnt {
                    if rd + i < 255 { rv[rd + i] = FsVal::Unknown; }
                }
            }
            OpKind::Tex | OpKind::TexB | OpKind::Tld | OpKind::TldB | OpKind::Tld4 | OpKind::Tld4B
            | OpKind::Txd | OpKind::TxdB | OpKind::Txq | OpKind::TxqB
            | OpKind::Suld | OpKind::SuldB | OpKind::SuldD | OpKind::SuldDB => {
                for i in 0..4usize {
                    if rd + i < 255 { rv[rd + i] = FsVal::Unknown; }
                }
            }
            OpKind::Texs | OpKind::Tlds | OpKind::Tld4s | OpKind::TexsF16 | OpKind::TldsF16 | OpKind::Tld4sF16 => {
                let rd2 = ((inst.raw >> 28) & 0xff) as usize;
                for r in [rd, rd + 1, rd2, rd2 + 1] {
                    if r < 255 { rv[r] = FsVal::Unknown; }
                }
            }
            OpKind::FsetpR | OpKind::FsetpI | OpKind::FsetpC
            | OpKind::Hsetp2R | OpKind::Hsetp2I | OpKind::Hsetp2C
            | OpKind::DsetpR | OpKind::DsetpI | OpKind::DsetpC
            | OpKind::Psetp | OpKind::Csetp | OpKind::IsetpC => {
                let p0 = ((inst.raw >> 3) & 7) as usize;
                let p1 = (inst.raw & 7) as usize;
                if p0 < 7 { pred_first[p0] = None; }
                if p1 < 7 { pred_first[p1] = None; }
            }
            _ => {
                if rd < 255 {
                    rv[rd] = FsVal::Unknown;
                }
            }
        }
    }

    if !stores.is_empty() && form != 0 {
        map.first_store_form = Some(form as u32);
        map.first_store_last_addr = stores.last().copied();
        for addr in stores {
            map.first_store_addrs.insert(addr);
        }
    }
}

// Replaying a passthrough GS for inactive viewports repeats its atomics before
// clipping. Prove masks 0/1 locally, retaining multicast on any unknown writer,
// conditional definition or incoming value. The epilogue still applies bit 0.
fn viewport_zero_or_cull(before: &[DecodedInst], reg: u8) -> bool {
    if reg == RZ {
        return true;
    }
    for inst in before.iter().rev() {
        match inst.kind {
            OpKind::Mov32i if inst.rd() == reg => return inst.is_unconditional() && inst.imm32() <= 1,
            OpKind::Mov32i | OpKind::IaddR | OpKind::Iadd32i if inst.rd() != reg => {}
            OpKind::Stg | OpKind::Nop | OpKind::Ast => {}
            _ => return false,
        }
    }
    false
}

fn record_attr(map: &mut ResourceMap, offset: u32, is_output: bool, stage: Stage) {
    match offset {
        0x060 => map.uses_primitive_id = true,
        0x064 => {
            if is_output { map.uses_layer_out = true; } else { map.uses_layer_in = true; }
        }
        0x068 => {
            if is_output { map.uses_viewport_index_out = true; }
        }
        0x06c => {
            if is_output { map.uses_point_size_out = true; }
        }
        0x070..=0x07f => {
            if stage == Stage::Fragment && !is_output {
                map.uses_frag_coord = true;
            } else if is_output {
                map.uses_position_out = true;
            } else {
                map.uses_position_in = true;
            }
        }
        0x080..=0x27f => {
            let loc = (offset - 0x080) >> 4;
            if loc < 32 {
                if is_output {
                    map.out_user_attrs |= 1u32 << loc;
                } else {
                    map.in_user_attrs |= 1u32 << loc;
                }
            }
        }
        0x2c0..=0x2df => {
            let idx = (offset - 0x2c0) >> 2;
            if idx < 8 {
                map.uses_clip_distance_mask |= 1u8 << idx;
            }
        }
        0x2e0..=0x2e7 => {
            if stage == Stage::Fragment && !is_output {
                map.uses_point_coord = true;
            }
        }
        0x2f8 => map.uses_instance_id = true,
        0x2fc => map.uses_vertex_id = true,
        0x3a0 => {
            if stage == Stage::Geometry && is_output {
                map.uses_gs_viewport_mask = true;
            }
        }
        0x3fc => map.uses_front_facing = true,
        _ => {}
    }
}

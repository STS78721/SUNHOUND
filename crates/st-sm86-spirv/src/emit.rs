//! Direct Maxwell -> Vulkan 1.3 SPIR-V instruction emitter.

use crate::cfg::{BasicBlock, Cfg, Region, SubCfg};
use crate::decode::{DecodedInst, OpKind, PT, RZ};
use crate::protocol::{AttrType, JobConfig, SamplerType, Stage};
use crate::resources::{ResourceMap, TEX_FLAG_IMAGE_COHERENT};
use crate::sph::{PixelImap, ShaderHeader};
use crate::spirv_writer::*;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Default)]
struct GprSsa {
    u32_id: Option<u32>,
    f32_id: Option<u32>,
    i32_id: Option<u32>,
}

struct Emitter<'a> {
    b: SpirvBuilder,
    job: &'a JobConfig,
    sph: Option<&'a ShaderHeader>,
    res: &'a ResourceMap,
    cfg: &'a Cfg,

    // Cached common types
    t_bool: u32,
    t_u32: u32,
    t_i32: u32,
    t_f32: u32,
    t_v2f: u32,
    t_v3f: u32,
    t_v4f: u32,
    t_v2i: u32,
    t_v3i: u32,
    t_v4i: u32,
    t_v3u: u32,
    t_v4u: u32,
    p_fn_u32: u32,
    p_fn_bool: u32,

    // Globals
    interfaces: Vec<u32>,
    support_buf_var: u32,
    cbuf_vars: BTreeMap<u32, u32>,   // slot -> UBO var_id
    cbuf_w_vars: BTreeMap<u32, u32>, // slot -> read-only 64 KiB SSBO view var_id (MKW flags: 2)
    sbuf_vars: Vec<u32>,           // idx in res.sbufs -> var_id
    tex_vars: Vec<(u32, u32, u32)>, // idx in res.textures -> (var_id, img_ty, sampled_img_ty)
    img_vars: Vec<(u32, u32, u32)>, // idx in res.images -> (var_id, img_ty, elem_ty)
    local_mem_var: Option<(u32, u32)>,  // (var_id, len_words)
    shared_mem_var: Option<(u32, u32)>, // (var_id, len_words)
    first_store_const: Option<u32>,     // OpSpecConstant SpecId 0x7ff0 for MKW first_store

    // Stage IO globals
    in_user_vars: [Option<(u32, AttrType)>; 32],
    out_user_vars: [Option<(u32, AttrType)>; 32],
    frag_out_vars: [Option<(u32, AttrType)>; 8],
    per_vertex_in: Option<u32>,
    per_vertex_out: Option<u32>,
    has_clip_in_pv: bool,
    var_frag_coord: Option<u32>,
    var_point_coord: Option<u32>,
    var_front_facing: Option<u32>,
    var_frag_depth: Option<u32>,
    var_vertex_index: Option<u32>,
    var_instance_index: Option<u32>,
    var_base_vertex: Option<u32>,
    var_base_instance: Option<u32>,
    var_draw_index: Option<u32>,
    var_primitive_id: Option<u32>,
    var_invocation_id: Option<u32>,
    var_layer_in: Option<u32>,
    var_layer_out: Option<u32>,
    var_viewport_out: Option<u32>,
    var_workgroup_id: Option<u32>,
    var_local_inv_id: Option<u32>,
    var_local_inv_index: Option<u32>,
    var_task_payload: Option<u32>,
    var_task_count: Option<u32>,
    var_mesh_mv: Option<u32>,
    var_mesh_mib: Option<u32>,
    var_mesh_mprims: Option<u32>,
    var_mesh_verts: Option<u32>,
    var_mesh_tris: Option<u32>,
    var_mesh_attrs: [Option<u32>; 16],
    var_mesh_pc: Option<u32>,
    var_mesh_wg_index: Option<u32>,
    ty_psb_u32s: u32,
    ty_psb_u32: u32,
    var_lane_id: Option<u32>,
    var_eq_mask: Option<u32>,
    var_lt_mask: Option<u32>,
    var_le_mask: Option<u32>,
    var_gt_mask: Option<u32>,
    var_ge_mask: Option<u32>,

    // Function-scoped state
    gpr_vars: [Option<u32>; 256],
    pred_vars: [Option<u32>; 7],
    cc_z: Option<u32>,
    cc_s: Option<u32>,
    cc_c: Option<u32>,
    cc_o: Option<u32>,
    gs_viewport_mask_var: Option<u32>,
    gs_layer_var: Option<u32>,
    gs_viewport_var: Option<u32>,

    // Multi-block dispatch loop state
    pc_var: u32,
    running_var: u32,
    ret_stack_var: Option<u32>,
    ret_sp_var: Option<u32>,
    ssy_stack_var: Option<u32>,
    ssy_sp_var: Option<u32>,
    pbk_stack_var: Option<u32>,
    pbk_sp_var: Option<u32>,
    pcnt_stack_var: Option<u32>,
    pcnt_sp_var: Option<u32>,
    loop_cont_lbl: u32,
    loop_merge_lbl: u32,
    in_dispatch_loop: bool,
    // Fragment quad-derivative peephole: dst_gpr -> (src_gpr, bfly_delta: 1=dFdx, 2=dFdy)
    quad_shfl_src: [Option<(u8, u32)>; 256],
    // Per-basic-block SSA register & predicate forwarding cache (eliminates redundant OpLoad/OpStore/OpBitcast)
    ssa_cache_on: bool,
    gpr_ssa: [GprSsa; 256],
    gpr_dirty: [bool; 256],
    pred_ssa: [Option<u32>; 7],
    pred_dirty: [bool; 7],
    hmma_fn_id: Option<u32>,
}

pub fn emit_spirv(cfg: &Cfg, res: &ResourceMap, job: &JobConfig, sph: Option<&ShaderHeader>) -> Vec<u8> {
    let mut b = SpirvBuilder::new();
    let t_bool = b.ty_bool();
    let t_u32 = b.ty_u32();
    let t_i32 = b.ty_i32();
    let t_f32 = b.ty_f32();
    let t_v2f = b.ty_vec(t_f32, 2);
    let t_v3f = b.ty_vec(t_f32, 3);
    let t_v4f = b.ty_vec(t_f32, 4);
    let t_v2i = b.ty_vec(t_i32, 2);
    let t_v3i = b.ty_vec(t_i32, 3);
    let t_v4i = b.ty_vec(t_i32, 4);
    let t_v3u = b.ty_vec(t_u32, 3);
    let t_v4u = b.ty_vec(t_u32, 4);
    let p_fn_u32 = b.ty_ptr(SC_FUNCTION, t_u32);
    let p_fn_bool = b.ty_ptr(SC_FUNCTION, t_bool);

    let mut em = Emitter {
        b,
        job,
        sph,
        res,
        cfg,
        t_bool,
        t_u32,
        t_i32,
        t_f32,
        t_v2f,
        t_v3f,
        t_v4f,
        t_v2i,
        t_v3i,
        t_v4i,
        t_v3u,
        t_v4u,
        p_fn_u32,
        p_fn_bool,
        interfaces: Vec::new(),
        support_buf_var: 0,
        cbuf_vars: BTreeMap::new(),
        cbuf_w_vars: BTreeMap::new(),
        sbuf_vars: Vec::new(),
        tex_vars: Vec::new(),
        img_vars: Vec::new(),
        local_mem_var: None,
        shared_mem_var: None,
        first_store_const: None,
        in_user_vars: [None; 32],
        out_user_vars: [None; 32],
        frag_out_vars: [None; 8],
        per_vertex_in: None,
        per_vertex_out: None,
        has_clip_in_pv: false,
        var_frag_coord: None,
        var_point_coord: None,
        var_front_facing: None,
        var_frag_depth: None,
        var_vertex_index: None,
        var_instance_index: None,
        var_base_vertex: None,
        var_base_instance: None,
        var_draw_index: None,
        var_primitive_id: None,
        var_invocation_id: None,
        var_layer_in: None,
        var_layer_out: None,
        var_viewport_out: None,
        var_workgroup_id: None,
        var_local_inv_id: None,
        var_local_inv_index: None,
        var_task_payload: None,
        var_task_count: None,
        var_mesh_mv: None,
        var_mesh_mib: None,
        var_mesh_mprims: None,
        var_mesh_verts: None,
        var_mesh_tris: None,
        var_mesh_attrs: [None; 16],
        var_mesh_pc: None,
        var_mesh_wg_index: None,
        ty_psb_u32s: 0,
        ty_psb_u32: 0,
        var_lane_id: None,
        var_eq_mask: None,
        var_lt_mask: None,
        var_le_mask: None,
        var_gt_mask: None,
        var_ge_mask: None,
        gpr_vars: [None; 256],
        pred_vars: [None; 7],
        cc_z: None,
        cc_s: None,
        cc_c: None,
        cc_o: None,
        gs_viewport_mask_var: None,
        gs_layer_var: None,
        gs_viewport_var: None,
        pc_var: 0,
        running_var: 0,
        ret_stack_var: None,
        ret_sp_var: None,
        ssy_stack_var: None,
        ssy_sp_var: None,
        pbk_stack_var: None,
        pbk_sp_var: None,
        pcnt_stack_var: None,
        pcnt_sp_var: None,
        loop_cont_lbl: 0,
        loop_merge_lbl: 0,
        in_dispatch_loop: false,
        quad_shfl_src: [None; 256],
        ssa_cache_on: false,
        gpr_ssa: [GprSsa::default(); 256],
        gpr_dirty: [false; 256],
        pred_ssa: [None; 7],
        pred_dirty: [false; 7],
        hmma_fn_id: None,
    };

    em.declare_capabilities();
    em.declare_globals();
    if em.res.uses_hmma {
        em.hmma_fn_id = Some(em.emit_hmma_helper());
    }
    if matches!(job.stage, Stage::Task | Stage::Mesh) {
        let (sm_id, _) = em.b.begin_func("sm_main");
        em.declare_locals();
        em.emit_prologue();
        em.emit_cfg();
        em.b.finish_current_func();

        let (main_id, _) = em.b.begin_main();
        em.declare_entry_and_modes(main_id);
        em.emit_task_or_mesh_wrapper(sm_id);
        em.b.end_main();
    } else {
        let (main_id, _) = em.b.begin_main();
        em.declare_entry_and_modes(main_id);
        em.declare_locals();
        em.emit_prologue();
        em.emit_cfg();
        em.b.end_main();
    }
    em.b.finish()
}

/// Emits the fixed vertex shader (`MESH_CS_VS`) used by the mesh-as-compute fallback path:
/// reads 17 `vec4` attributes (loc 0..16), writes `gl_Position = v0` and `out_attr0..15 = v1..v16`.
pub fn emit_mesh_cs_vs_spirv() -> Vec<u8> {
    let mut b = SpirvBuilder::new();
    let t_f32 = b.ty_f32();
    let t_v4f = b.ty_vec(t_f32, 4);
    let _t_i32 = b.ty_i32();
    let c0 = b.const_i32(0);

    let pv_struct = b.ty_struct(&[t_v4f]);
    b.decorate(pv_struct, DEC_BLOCK, &[]);
    b.member_decorate(pv_struct, 0, DEC_BUILTIN, &[BUILTIN_POSITION]);
    let pv_ptr = b.ty_ptr(SC_OUTPUT, pv_struct);
    let pv_var = b.global_var(pv_ptr, SC_OUTPUT);

    let p_in_v4 = b.ty_ptr(SC_INPUT, t_v4f);
    let p_out_v4 = b.ty_ptr(SC_OUTPUT, t_v4f);
    let mut ifaces = vec![pv_var];
    let mut in_vars = [0u32; 17];
    for i in 0..17usize {
        let v = b.global_var(p_in_v4, SC_INPUT);
        b.decorate(v, DEC_LOCATION, &[i as u32]);
        ifaces.push(v);
        in_vars[i] = v;
    }
    let mut out_vars = [0u32; 16];
    for g in 0..16usize {
        let v = b.global_var(p_out_v4, SC_OUTPUT);
        b.decorate(v, DEC_LOCATION, &[g as u32]);
        ifaces.push(v);
        out_vars[g] = v;
    }

    let (main_id, _) = b.begin_main();
    b.entry_point(EXEC_MODEL_VERTEX, main_id, "main", &ifaces);
    let v0 = b.load(t_v4f, in_vars[0]);
    let p_pos = b.access_chain(p_out_v4, pv_var, &[c0]);
    b.store(p_pos, v0);
    for g in 0..16usize {
        let vg = b.load(t_v4f, in_vars[g + 1]);
        b.store(out_vars[g], vg);
    }
    b.emit(OP_RETURN, &[]);
    b.end_main();
    b.finish()
}

impl<'a> Emitter<'a> {
    fn declare_capabilities(&mut self) {
        if self.job.mkw_mode && self.job.stage == Stage::Fragment && self.res.uses_kil {
            self.b.ext("SPV_EXT_demote_to_helper_invocation");
            self.b.cap(CAP_DEMOTE_TO_HELPER_INVOCATION);
        }
        if matches!(self.job.stage, Stage::Task | Stage::Mesh) {
            if self.job.mesh_as_compute {
                self.b.set_version(SPIRV_VERSION_1_5);
                self.b.set_addressing_model(ADDR_MODEL_PHYSICAL_STORAGE_BUFFER_64);
                self.b.cap(CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES);
            } else {
                self.b.set_version(SPIRV_VERSION_1_4);
                self.b.ext("SPV_EXT_mesh_shader");
                self.b.cap(CAP_MESH_SHADING_EXT);
            }
        }
        if self.job.stage == Stage::Geometry {
            self.b.cap(CAP_GEOMETRY);
        }
        if matches!(self.job.stage, Stage::Vertex | Stage::Geometry) {
            self.b.cap(CAP_CLIP_DISTANCE);
            self.b.cap(CAP_CULL_DISTANCE);
        }
        if self.job.stage == Stage::Vertex
            && (self.res.uses_instance_id
                || self.res.uses_base_vertex
                || self.res.uses_base_instance
                || self.res.uses_draw_index)
        {
            self.b.cap(CAP_DRAW_PARAMETERS);
        }
        if self.res.uses_float64 && !self.job.softfloat64 {
            self.b.cap(CAP_FLOAT64);
        }
        if self.res.uses_image_query {
            self.b.cap(CAP_IMAGE_QUERY);
        }
        if self.res.uses_sampled_buffer {
            self.b.cap(CAP_SAMPLED_BUFFER);
        }
        if self.res.uses_image_buffer {
            self.b.cap(CAP_IMAGE_BUFFER);
        }
        if self.res.uses_gather_extended {
            self.b.cap(CAP_IMAGE_GATHER_EXTENDED);
        }
        if self.res.uses_storage_read_no_fmt {
            self.b.cap(CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT);
        }
        if self.res.uses_storage_write_no_fmt {
            self.b.cap(CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT);
        }
        if self.res.uses_subgroup_ballot || self.res.uses_lane_id || self.res.uses_lane_mask_bits != 0 {
            self.b.cap(CAP_GROUP_NON_UNIFORM);
            self.b.cap(CAP_GROUP_NON_UNIFORM_BALLOT);
        }
        if self.res.uses_subgroup_vote {
            self.b.cap(CAP_GROUP_NON_UNIFORM);
            if self.job.subgroup > 32 {
                self.b.cap(CAP_GROUP_NON_UNIFORM_BALLOT);
            } else {
                self.b.cap(CAP_GROUP_NON_UNIFORM_VOTE);
            }
        }
        if self.res.uses_subgroup_arithmetic {
            self.b.cap(CAP_GROUP_NON_UNIFORM);
            if self.job.subgroup > 32 {
                self.b.cap(CAP_GROUP_NON_UNIFORM_CLUSTERED);
            } else {
                self.b.cap(CAP_GROUP_NON_UNIFORM_ARITHMETIC);
            }
        }
        if self.res.uses_subgroup_shuffle {
            self.b.cap(CAP_GROUP_NON_UNIFORM);
            self.b.cap(CAP_GROUP_NON_UNIFORM_SHUFFLE);
            self.b.cap(CAP_GROUP_NON_UNIFORM_SHUFFLE_RELATIVE);
        }
        let gs_multicast = self.is_gs_viewport_mask_multicast();
        if self.res.uses_viewport_index_out || gs_multicast {
            self.b.cap(CAP_MULTI_VIEWPORT);
        }
        if self.job.stage == Stage::Vertex && (self.res.uses_layer_out || self.res.uses_viewport_index_out) {
            self.b.ext("SPV_EXT_shader_viewport_index_layer");
            self.b.cap(CAP_SHADER_VIEWPORT_INDEX_LAYER_EXT);
        }
        if self.job.stage == Stage::Geometry && self.res.uses_point_size_out {
            self.b.cap(CAP_GEOMETRY_POINT_SIZE);
        }
        // Check cube array textures/images
        for t in &self.res.textures {
            if t.sampler_type.base() == SamplerType::TEXTURE_CUBE && t.sampler_type.is_array() {
                self.b.cap(CAP_SAMPLED_CUBE_ARRAY);
            }
        }
        for im in &self.res.images {
            if im.sampler_type.base() == SamplerType::TEXTURE_CUBE && im.sampler_type.is_array() {
                self.b.cap(CAP_SAMPLED_CUBE_ARRAY);
            }
            if im.sampler_type.base() == SamplerType::TEXTURE_1D {
                self.b.cap(CAP_IMAGE_1D);
            }
        }
    }

    fn declare_globals(&mut self) {
        // 1. Support buffer (DescriptorSet 0, Binding 0) matching Ryujinx SupportBuffer layout
        let c8 = self.b.const_u32(8);
        let arr_u8 = self.b.ty_array_strided(self.t_u32, c8, 16);
        let c73 = self.b.const_u32(73);
        let arr_f73 = self.b.ty_array_strided(self.t_f32, c73, 16);
        let sb_struct = self.b.ty_struct(&[
            self.t_u32, arr_u8, self.t_v4f, self.t_v4f, self.t_i32, arr_f73, self.t_v4i,
            self.t_i32, self.t_f32,
        ]);
        self.b.decorate(sb_struct, DEC_BLOCK, &[]);
        let sb_offsets = [0, 16, 144, 160, 176, 192, 1360, 1376, 1392];
        for (i, &off) in sb_offsets.iter().enumerate() {
            self.b.member_decorate(sb_struct, i as u32, DEC_OFFSET, &[off]);
        }
        let sb_ptr = self.b.ty_ptr(SC_UNIFORM, sb_struct);
        let sb_var = self.b.global_var(sb_ptr, SC_UNIFORM);
        self.b.name(sb_var, "support_buffer");
        self.b.decorate(sb_var, DEC_DESCRIPTOR_SET, &[0]);
        self.b.decorate(sb_var, DEC_BINDING, &[0]);
        self.support_buf_var = sb_var;

        // 2. Constant buffers (std140 uvec4[4096] UBO — bit-exact for both uint/jump-table and float loads)
        if self.res.cbufs.iter().any(|c| (c.flags & 2) == 0) {
            let c4096 = self.b.const_u32(4096);
            let arr_v4 = self.b.ty_array_strided(self.t_v4u, c4096, 16);
            let cb_struct = self.b.ty_struct(&[arr_v4]);
            self.b.decorate(cb_struct, DEC_BLOCK, &[]);
            self.b.member_decorate(cb_struct, 0, DEC_OFFSET, &[0]);
            let cb_ptr = self.b.ty_ptr(SC_UNIFORM, cb_struct);
            for cb in &self.res.cbufs {
                if (cb.flags & 2) != 0 {
                    continue;
                }
                let var = self.b.global_var(cb_ptr, SC_UNIFORM);
                self.b.name(var, &format!("c{}", cb.slot));
                self.b.decorate(var, DEC_DESCRIPTOR_SET, &[0]);
                self.b.decorate(var, DEC_BINDING, &[cb.binding]);
                self.cbuf_vars.insert(cb.slot, var);
            }
        }
        if self.res.cbufs.iter().any(|c| (c.flags & 2) != 0) {
            let ssbo_sc = self.ssbo_storage_class();
            let ssbo_dec = if ssbo_sc == SC_STORAGE_BUFFER { DEC_BLOCK } else { DEC_BUFFER_BLOCK };
            let c16384 = self.b.const_u32(16384);
            let arr_u16384 = self.b.ty_array_strided(self.t_u32, c16384, 4);
            let cbw_struct = self.b.ty_struct(&[arr_u16384]);
            self.b.decorate(cbw_struct, ssbo_dec, &[]);
            self.b.member_decorate(cbw_struct, 0, DEC_NON_WRITABLE, &[]);
            self.b.member_decorate(cbw_struct, 0, DEC_OFFSET, &[0]);
            let cbw_ptr = self.b.ty_ptr(ssbo_sc, cbw_struct);
            for cb in &self.res.cbufs {
                if (cb.flags & 2) == 0 {
                    continue;
                }
                let var = self.b.global_var(cbw_ptr, ssbo_sc);
                self.b.name(var, &format!("c{}w", cb.slot));
                self.b.decorate(var, DEC_NON_WRITABLE, &[]);
                self.b.decorate(var, DEC_DESCRIPTOR_SET, &[0]);
                self.b.decorate(var, DEC_BINDING, &[cb.binding]);
                self.cbuf_w_vars.insert(cb.slot, var);
            }
        }

        // 3. Storage buffers (StorageBuffer + Block for SPIR-V 1.4 Task/Mesh; BufferBlock + Uniform for SPIR-V 1.3)
        if !self.res.sbufs.is_empty() {
            let ssbo_sc = self.ssbo_storage_class();
            let ssbo_dec = if ssbo_sc == SC_STORAGE_BUFFER { DEC_BLOCK } else { DEC_BUFFER_BLOCK };
            let rt_u32 = self.b.ty_runtime_array(self.t_u32);
            self.b.decorate_array_stride_once(rt_u32, 4);
            let ssbo_struct = self.b.ty_struct(&[rt_u32]);
            self.b.decorate(ssbo_struct, ssbo_dec, &[]);
            self.b.member_decorate(ssbo_struct, 0, DEC_OFFSET, &[0]);
            let ssbo_ptr = self.b.ty_ptr(ssbo_sc, ssbo_struct);
            for sb in &self.res.sbufs {
                let var = self.b.global_var(ssbo_ptr, ssbo_sc);
                self.b.name(var, &format!("s{}", sb.slot));
                self.b.decorate(var, DEC_DESCRIPTOR_SET, &[0]);
                self.b.decorate(var, DEC_BINDING, &[sb.binding]);
                self.sbuf_vars.push(var);
            }
        }

        // 4. Textures (Combined Image Sampler)
        for t in &self.res.textures {
            let sampled_ty = match t.format.component_kind() {
                AttrType::Uint => self.t_u32,
                AttrType::Sint => self.t_i32,
                AttrType::Float => self.t_f32,
            };
            let dim = sampler_dim(t.sampler_type);
            let depth = if t.sampler_type.is_shadow() { 1 } else { 0 };
            let arrayed = if t.sampler_type.is_array() { 1 } else { 0 };
            let ms = if t.sampler_type.is_multisample() { 1 } else { 0 };
            let img_ty = self.b.ty_image(sampled_ty, dim, depth, arrayed, ms, 1, 0);
            let si_ty = self.b.ty_sampled_image(img_ty);
            let var_ty = if t.sampler_type.base() == SamplerType::TEXTURE_BUFFER {
                // Buffer textures (VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER) in Vulkan SPIR-V use OpTypeImage(Sampled=1), NOT OpTypeSampledImage!
                img_ty
            } else {
                si_ty
            };
            let ptr_ty = self.b.ty_ptr(SC_UNIFORM_CONSTANT, var_ty);
            let var = self.b.global_var(ptr_ty, SC_UNIFORM_CONSTANT);
            self.b.decorate(var, DEC_DESCRIPTOR_SET, &[0]);
            self.b.decorate(var, DEC_BINDING, &[t.binding]);
            self.tex_vars.push((var, img_ty, var_ty));
        }

        // 5. Storage Images
        for im in &self.res.images {
            let elem_ty = match im.format.component_kind() {
                AttrType::Uint => self.t_u32,
                AttrType::Sint => self.t_i32,
                AttrType::Float => self.t_f32,
            };
            let dim = sampler_dim(im.sampler_type);
            let arrayed = if im.sampler_type.is_array() { 1 } else { 0 };
            let ms = if im.sampler_type.is_multisample() { 1 } else { 0 };
            let spv_fmt = im.format.spv_image_format();
            let img_ty = self.b.ty_image(elem_ty, dim, 0, arrayed, ms, 2, spv_fmt);
            let ptr_ty = self.b.ty_ptr(SC_UNIFORM_CONSTANT, img_ty);
            let var = self.b.global_var(ptr_ty, SC_UNIFORM_CONSTANT);
            self.b.decorate(var, DEC_DESCRIPTOR_SET, &[0]);
            self.b.decorate(var, DEC_BINDING, &[im.binding]);
            if im.atomic || (im.flags & TEX_FLAG_IMAGE_COHERENT) != 0 {
                self.b.decorate(var, DEC_COHERENT, &[]);
            }
            self.img_vars.push((var, img_ty, elem_ty));
        }

        // 6. Local & Shared memory arrays
        if self.res.uses_local_mem {
            let words = ((self.res.max_local_offset + 15) / 4).max(64).min(16384);
            let c_len = self.b.const_u32(words);
            let arr_ty = self.b.ty_array(self.t_u32, c_len);
            let ptr_ty = self.b.ty_ptr(SC_PRIVATE, arr_ty);
            let var = self.b.global_var(ptr_ty, SC_PRIVATE);
            self.local_mem_var = Some((var, words));
        }
        if self.res.uses_shared_mem {
            let min_words = if self.job.shared_bytes > 0 { 1 } else { 256 };
            let words = ((self.res.max_shared_offset + 3) / 4).max(min_words).min(12288);
            let c_len = self.b.const_u32(words);
            let arr_ty = self.b.ty_array(self.t_u32, c_len);
            let ptr_ty = self.b.ty_ptr(SC_WORKGROUP, arr_ty);
            let var = self.b.global_var(ptr_ty, SC_WORKGROUP);
            self.shared_mem_var = Some((var, words));
        }

        if self.res.first_store_form.is_some() {
            let fs_id = self.b.spec_const_u32(0, 0x7ff0);
            self.b.name(fs_id, "FIRST_STORE");
            self.first_store_const = Some(fs_id);
        }

        // 7. Stage-specific Inputs/Outputs & Built-ins
        // Always include ClipDistance[8] + CullDistance[1] + Invariant Position in gl_PerVertex
        // on both VS and GS so VS->GS built-in block linkage matches Vulkan VUID-08746 & vk_pipeline.c!
        self.has_clip_in_pv = true;

        match self.job.stage {
            Stage::Vertex => {
                // Output gl_PerVertex
                let pv_ty = self.make_per_vertex_struct();
                let ptr_ty = self.b.ty_ptr(SC_OUTPUT, pv_ty);
                let var = self.b.global_var(ptr_ty, SC_OUTPUT);
                self.interfaces.push(var);
                self.per_vertex_out = Some(var);

                if self.res.uses_vertex_id {
                    let v = self.decl_builtin_var(SC_INPUT, self.t_i32, BUILTIN_VERTEX_INDEX);
                    self.var_vertex_index = Some(v);
                }
                if self.res.uses_instance_id {
                    let v = self.decl_builtin_var(SC_INPUT, self.t_i32, BUILTIN_INSTANCE_INDEX);
                    self.var_instance_index = Some(v);
                }
                if self.res.uses_base_vertex {
                    let v = self.decl_builtin_var(SC_INPUT, self.t_i32, BUILTIN_BASE_VERTEX);
                    self.var_base_vertex = Some(v);
                }
                if self.res.uses_instance_id || self.res.uses_base_instance {
                    let vb = self.decl_builtin_var(SC_INPUT, self.t_i32, BUILTIN_BASE_INSTANCE);
                    self.var_base_instance = Some(vb);
                }
                if self.res.uses_draw_index {
                    let v = self.decl_builtin_var(SC_INPUT, self.t_i32, BUILTIN_DRAW_INDEX);
                    self.var_draw_index = Some(v);
                }
                if self.res.uses_layer_out {
                    let v = self.decl_builtin_var(SC_OUTPUT, self.t_i32, BUILTIN_LAYER);
                    self.var_layer_out = Some(v);
                }
                if self.res.uses_viewport_index_out {
                    let v = self.decl_builtin_var(SC_OUTPUT, self.t_i32, BUILTIN_VIEWPORT_INDEX);
                    self.var_viewport_out = Some(v);
                }

                // User inputs (Locations 0..31)
                for loc in 0..32usize {
                    if (self.res.in_user_attrs & (1u32 << loc)) != 0 {
                        let at = self.job.attr[loc];
                        let vty = self.attr_vec4_ty(at);
                        let ptr = self.b.ty_ptr(SC_INPUT, vty);
                        let var = self.b.global_var(ptr, SC_INPUT);
                        self.b.decorate(var, DEC_LOCATION, &[loc as u32]);
                        self.interfaces.push(var);
                        self.in_user_vars[loc] = Some((var, at));
                    }
                }
                // User outputs (Locations 0..31)
                for loc in 0..32usize {
                    if (self.res.out_user_attrs & (1u32 << loc)) != 0 {
                        let ptr = self.b.ty_ptr(SC_OUTPUT, self.t_v4f);
                        let var = self.b.global_var(ptr, SC_OUTPUT);
                        self.b.decorate(var, DEC_LOCATION, &[loc as u32]);
                        self.interfaces.push(var);
                        self.out_user_vars[loc] = Some((var, AttrType::Float));
                    }
                }
            }
            Stage::Geometry => {
                let in_verts = self.job.gs.as_ref().map(|g| g.input_vertices).unwrap_or(3);
                let c_iv = self.b.const_u32(in_verts);

                // Input gl_in[in_verts]
                let pv_in_ty = self.make_per_vertex_struct();
                let arr_pv_in = self.b.ty_array(pv_in_ty, c_iv);
                let ptr_in = self.b.ty_ptr(SC_INPUT, arr_pv_in);
                let var_in = self.b.global_var(ptr_in, SC_INPUT);
                self.interfaces.push(var_in);
                self.per_vertex_in = Some(var_in);

                // Output gl_PerVertex
                let pv_out_ty = self.make_per_vertex_struct();
                let ptr_out = self.b.ty_ptr(SC_OUTPUT, pv_out_ty);
                let var_out = self.b.global_var(ptr_out, SC_OUTPUT);
                self.interfaces.push(var_out);
                self.per_vertex_out = Some(var_out);

                let gs_multicast = self.is_gs_viewport_mask_multicast();
                if self.res.uses_primitive_id {
                    self.var_primitive_id = Some(self.decl_builtin_var(SC_INPUT, self.t_i32, BUILTIN_PRIMITIVE_ID));
                }
                if self.res.uses_invocation_id || gs_multicast {
                    self.var_invocation_id = Some(self.decl_builtin_var(SC_INPUT, self.t_i32, BUILTIN_INVOCATION_ID));
                }
                if self.res.uses_layer_out || gs_multicast {
                    self.var_layer_out = Some(self.decl_builtin_var(SC_OUTPUT, self.t_i32, BUILTIN_LAYER));
                }
                if self.res.uses_viewport_index_out || gs_multicast {
                    self.var_viewport_out = Some(self.decl_builtin_var(SC_OUTPUT, self.t_i32, BUILTIN_VIEWPORT_INDEX));
                }

                // GS user inputs: vec4[in_verts]
                let arr_v4 = self.b.ty_array(self.t_v4f, c_iv);
                let ptr_arr_v4 = self.b.ty_ptr(SC_INPUT, arr_v4);
                for loc in 0..32usize {
                    if (self.res.in_user_attrs & (1u32 << loc)) != 0 {
                        let var = self.b.global_var(ptr_arr_v4, SC_INPUT);
                        self.b.decorate(var, DEC_LOCATION, &[loc as u32]);
                        self.interfaces.push(var);
                        self.in_user_vars[loc] = Some((var, AttrType::Float));
                    }
                }
                // GS user outputs: vec4
                let ptr_v4_out = self.b.ty_ptr(SC_OUTPUT, self.t_v4f);
                for loc in 0..32usize {
                    if (self.res.out_user_attrs & (1u32 << loc)) != 0 {
                        let var = self.b.global_var(ptr_v4_out, SC_OUTPUT);
                        self.b.decorate(var, DEC_LOCATION, &[loc as u32]);
                        self.interfaces.push(var);
                        self.out_user_vars[loc] = Some((var, AttrType::Float));
                    }
                }
            }
            Stage::Fragment => {
                if self.res.uses_frag_coord {
                    self.var_frag_coord = Some(self.decl_builtin_var(SC_INPUT, self.t_v4f, BUILTIN_FRAG_COORD));
                }
                if self.res.uses_point_coord {
                    self.var_point_coord = Some(self.decl_builtin_var(SC_INPUT, self.t_v2f, BUILTIN_POINT_COORD));
                }
                if self.res.uses_front_facing {
                    self.var_front_facing = Some(self.decl_builtin_var(SC_INPUT, self.t_bool, BUILTIN_FRONT_FACING));
                }
                if self.res.uses_primitive_id {
                    self.b.cap(CAP_GEOMETRY);
                    self.var_primitive_id = Some(self.decl_builtin_var(SC_INPUT, self.t_i32, BUILTIN_PRIMITIVE_ID));
                }
                if self.res.uses_layer_in {
                    self.b.cap(CAP_GEOMETRY);
                    self.var_layer_in = Some(self.decl_builtin_var(SC_INPUT, self.t_i32, BUILTIN_LAYER));
                }
                if self.sph.map(|h| h.omap_depth).unwrap_or(false) {
                    self.var_frag_depth = Some(self.decl_builtin_var(SC_OUTPUT, self.t_f32, BUILTIN_FRAG_DEPTH));
                }

                // Fragment user inputs (Locations 0..31)
                for loc in 0..32usize {
                    if (self.res.in_user_attrs & (1u32 << loc)) != 0 {
                        let ptr = self.b.ty_ptr(SC_INPUT, self.t_v4f);
                        let var = self.b.global_var(ptr, SC_INPUT);
                        self.b.decorate(var, DEC_LOCATION, &[loc as u32]);
                        if let Some(h) = self.sph {
                            match h.imap_types[loc].first_used() {
                                PixelImap::Constant => self.b.decorate(var, DEC_FLAT, &[]),
                                PixelImap::ScreenLinear => self.b.decorate(var, DEC_NOPERSPECTIVE, &[]),
                                _ => {}
                            }
                        }
                        self.interfaces.push(var);
                        self.in_user_vars[loc] = Some((var, AttrType::Float));
                    }
                }

                // Fragment color outputs (Locations 0..7)
                let omap = self.res.frag_out_map;
                for rt in 0..8usize {
                    if (omap & (0xf << (rt * 4))) != 0 {
                        let ft = self.job.fout[rt];
                        let vty = self.attr_vec4_ty(ft);
                        let ptr = self.b.ty_ptr(SC_OUTPUT, vty);
                        let var = self.b.global_var(ptr, SC_OUTPUT);
                        self.b.decorate(var, DEC_LOCATION, &[rt as u32]);
                        self.interfaces.push(var);
                        self.frag_out_vars[rt] = Some((var, ft));
                    }
                }
            }
            Stage::Compute => {
                if self.res.uses_workgroup_id {
                    self.var_workgroup_id = Some(self.decl_builtin_var(SC_INPUT, self.t_v3u, BUILTIN_WORKGROUP_ID));
                }
                if self.res.uses_local_inv_id {
                    self.var_local_inv_id = Some(self.decl_builtin_var(SC_INPUT, self.t_v3u, BUILTIN_LOCAL_INVOCATION_ID));
                }
            }
            Stage::Task => {
                if self.res.uses_workgroup_id || self.job.mesh_as_compute {
                    self.var_workgroup_id = Some(self.decl_builtin_var(SC_INPUT, self.t_v3u, BUILTIN_WORKGROUP_ID));
                }
                if self.res.uses_local_inv_id {
                    self.var_local_inv_id = Some(self.decl_builtin_var(SC_INPUT, self.t_v3u, BUILTIN_LOCAL_INVOCATION_ID));
                }
                self.var_local_inv_index = Some(self.decl_builtin_var(SC_INPUT, self.t_u32, BUILTIN_LOCAL_INVOCATION_INDEX));
                let tp_sc = if self.job.mesh_as_compute { SC_WORKGROUP } else { SC_TASK_PAYLOAD_WORKGROUP_EXT };
                let c1024 = self.b.const_u32(1024);
                let arr_tp = self.b.ty_array(self.t_u32, c1024);
                let ptr_tp = self.b.ty_ptr(tp_sc, arr_tp);
                let tp_var = self.b.global_var(ptr_tp, tp_sc);
                self.b.name(tp_var, "tp");
                self.var_task_payload = Some(tp_var);
                let ptr_wg_u = self.b.ty_ptr(SC_WORKGROUP, self.t_u32);
                let tc_var = self.b.global_var(ptr_wg_u, SC_WORKGROUP);
                self.b.name(tc_var, "task_count");
                self.var_task_count = Some(tc_var);
                if self.job.mesh_as_compute {
                    self.decl_mesh_cs_push_constants();
                }
            }
            Stage::Mesh => {
                if self.res.uses_workgroup_id || self.job.mesh_as_compute {
                    self.var_workgroup_id = Some(self.decl_builtin_var(SC_INPUT, self.t_v3u, BUILTIN_WORKGROUP_ID));
                }
                if self.res.uses_local_inv_id {
                    self.var_local_inv_id = Some(self.decl_builtin_var(SC_INPUT, self.t_v3u, BUILTIN_LOCAL_INVOCATION_ID));
                }
                self.var_local_inv_index = Some(self.decl_builtin_var(SC_INPUT, self.t_u32, BUILTIN_LOCAL_INVOCATION_INDEX));
                // Check if mesh shader actually reads task payload (Ald with subop == 1); mesh-as-compute always needs tp[]
                let reads_tp = self.job.mesh_as_compute
                    || self.cfg.blocks.iter().any(|blk| {
                        blk.insts.iter().any(|i| i.kind == OpKind::Ald && ((i.raw >> 32) & 1) == 1)
                    });
                if reads_tp {
                    let tp_sc = if self.job.mesh_as_compute { SC_WORKGROUP } else { SC_TASK_PAYLOAD_WORKGROUP_EXT };
                    let c1024 = self.b.const_u32(1024);
                    let arr_tp = self.b.ty_array(self.t_u32, c1024);
                    let ptr_tp = self.b.ty_ptr(tp_sc, arr_tp);
                    let tp_var = self.b.global_var(ptr_tp, tp_sc);
                    self.b.name(tp_var, "tp");
                    self.var_task_payload = Some(tp_var);
                }
                let c2176 = self.b.const_u32(2176);
                let arr_mv = self.b.ty_array(self.t_u32, c2176);
                let ptr_mv = self.b.ty_ptr(SC_WORKGROUP, arr_mv);
                let mv_var = self.b.global_var(ptr_mv, SC_WORKGROUP);
                self.b.name(mv_var, "mv");
                self.var_mesh_mv = Some(mv_var);

                let c192 = self.b.const_u32(192);
                let arr_mib = self.b.ty_array(self.t_u32, c192);
                let ptr_mib = self.b.ty_ptr(SC_WORKGROUP, arr_mib);
                let mib_var = self.b.global_var(ptr_mib, SC_WORKGROUP);
                self.b.name(mib_var, "mib");
                self.var_mesh_mib = Some(mib_var);

                let ptr_wg_u = self.b.ty_ptr(SC_WORKGROUP, self.t_u32);
                let mp_var = self.b.global_var(ptr_wg_u, SC_WORKGROUP);
                self.b.name(mp_var, "mprims");
                self.var_mesh_mprims = Some(mp_var);

                if self.job.mesh_as_compute {
                    self.decl_mesh_cs_push_constants();
                    let ptr_priv_u = self.b.ty_ptr(SC_PRIVATE, self.t_u32);
                    let wg_var = self.b.global_var(ptr_priv_u, SC_PRIVATE);
                    self.b.name(wg_var, "wg_index");
                    self.var_mesh_wg_index = Some(wg_var);
                } else {
                    // Output gl_MeshVerticesEXT[32] (struct { vec4 Position })
                    let c32 = self.b.const_u32(32);
                    let mv_struct = self.b.ty_struct(&[self.t_v4f]);
                    self.b.decorate(mv_struct, DEC_BLOCK, &[]);
                    self.b.member_decorate(mv_struct, 0, DEC_BUILTIN, &[BUILTIN_POSITION]);
                    let arr_verts = self.b.ty_array(mv_struct, c32);
                    let ptr_verts = self.b.ty_ptr(SC_OUTPUT, arr_verts);
                    let verts_var = self.b.global_var(ptr_verts, SC_OUTPUT);
                    self.interfaces.push(verts_var);
                    self.var_mesh_verts = Some(verts_var);

                    // Output gl_PrimitiveTriangleIndicesEXT[64] (uvec3[64])
                    let c64 = self.b.const_u32(64);
                    let arr_tris = self.b.ty_array(self.t_v3u, c64);
                    let ptr_tris = self.b.ty_ptr(SC_OUTPUT, arr_tris);
                    let tris_var = self.b.global_var(ptr_tris, SC_OUTPUT);
                    self.b.decorate(tris_var, DEC_BUILTIN, &[BUILTIN_PRIMITIVE_TRIANGLE_INDICES_EXT]);
                    self.interfaces.push(tris_var);
                    self.var_mesh_tris = Some(tris_var);

                    // Output generic attributes out_attr0..15[32]
                    let arr_attr = self.b.ty_array(self.t_v4f, c32);
                    let ptr_attr = self.b.ty_ptr(SC_OUTPUT, arr_attr);
                    for g in 0..16usize {
                        let av = self.b.global_var(ptr_attr, SC_OUTPUT);
                        self.b.decorate(av, DEC_LOCATION, &[g as u32]);
                        self.interfaces.push(av);
                        self.var_mesh_attrs[g] = Some(av);
                    }
                }
            }
        }

        // Subgroup built-ins (any stage). On Wave64+ hosts, lane masks and VOTE need SubgroupLocalInvocationId
        // to select the 32-lane half-warp word (.x for lanes 0..31, .y for lanes 32..63).
        let needs_lane_id = self.res.uses_lane_id
            || (self.job.subgroup > 32
                && (self.res.uses_lane_mask_bits != 0 || self.res.uses_subgroup_vote));
        if needs_lane_id {
            self.var_lane_id = Some(self.decl_builtin_var(SC_INPUT, self.t_u32, BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID));
        }
        if (self.res.uses_lane_mask_bits & (1 << 0)) != 0 {
            self.var_eq_mask = Some(self.decl_builtin_var(SC_INPUT, self.t_v4u, BUILTIN_SUBGROUP_EQ_MASK));
        }
        if (self.res.uses_lane_mask_bits & (1 << 1)) != 0 {
            self.var_lt_mask = Some(self.decl_builtin_var(SC_INPUT, self.t_v4u, BUILTIN_SUBGROUP_LT_MASK));
        }
        if (self.res.uses_lane_mask_bits & (1 << 2)) != 0 {
            self.var_le_mask = Some(self.decl_builtin_var(SC_INPUT, self.t_v4u, BUILTIN_SUBGROUP_LE_MASK));
        }
        if (self.res.uses_lane_mask_bits & (1 << 3)) != 0 {
            self.var_gt_mask = Some(self.decl_builtin_var(SC_INPUT, self.t_v4u, BUILTIN_SUBGROUP_GT_MASK));
        }
        if (self.res.uses_lane_mask_bits & (1 << 4)) != 0 {
            self.var_ge_mask = Some(self.decl_builtin_var(SC_INPUT, self.t_v4u, BUILTIN_SUBGROUP_GE_MASK));
        }

        // SPIR-V 1.4 requires OpEntryPoint to list ALL statically referenced global OpVariables
        // (including Uniform, UniformConstant, Workgroup, Private, TaskPayloadWorkgroupEXT).
        if matches!(self.job.stage, Stage::Task | Stage::Mesh) {
            let mut add_iface = |id: u32| {
                if id != 0 && !self.interfaces.contains(&id) {
                    self.interfaces.push(id);
                }
            };
            add_iface(self.support_buf_var);
            let cb_ids: Vec<u32> = self.cbuf_vars.values().copied().collect();
            for v in cb_ids { add_iface(v); }
            let cbw_ids: Vec<u32> = self.cbuf_w_vars.values().copied().collect();
            for v in cbw_ids { add_iface(v); }
            let sb_ids: Vec<u32> = self.sbuf_vars.clone();
            for v in sb_ids { add_iface(v); }
            let tx_ids: Vec<u32> = self.tex_vars.iter().map(|t| t.0).collect();
            for v in tx_ids { add_iface(v); }
            let im_ids: Vec<u32> = self.img_vars.iter().map(|t| t.0).collect();
            for v in im_ids { add_iface(v); }
            if let Some((v, _)) = self.local_mem_var { add_iface(v); }
            if let Some((v, _)) = self.shared_mem_var { add_iface(v); }
            if let Some(v) = self.var_task_payload { add_iface(v); }
            if let Some(v) = self.var_task_count { add_iface(v); }
            if let Some(v) = self.var_mesh_mv { add_iface(v); }
            if let Some(v) = self.var_mesh_mib { add_iface(v); }
            if let Some(v) = self.var_mesh_mprims { add_iface(v); }
            if let Some(v) = self.var_mesh_pc { add_iface(v); }
            if let Some(v) = self.var_mesh_wg_index { add_iface(v); }
        }
    }

    fn decl_mesh_cs_push_constants(&mut self) {
        // layout(buffer_reference, std430, buffer_reference_align = 4) buffer U32s { uint d[]; };
        // layout(push_constant) uniform MeshPass { U32s trec, mvo, mto, map; uint has_task; } mp;
        let rt_u32 = self.b.ty_runtime_array(self.t_u32);
        self.b.decorate_array_stride_once(rt_u32, 4);
        let u32s_struct = self.b.ty_struct(&[rt_u32]);
        self.b.decorate(u32s_struct, DEC_BLOCK, &[]);
        self.b.member_decorate(u32s_struct, 0, DEC_OFFSET, &[0]);
        let ptr_psb_u32s = self.b.ty_ptr(SC_PHYSICAL_STORAGE_BUFFER, u32s_struct);
        let ptr_psb_u32 = self.b.ty_ptr(SC_PHYSICAL_STORAGE_BUFFER, self.t_u32);
        self.ty_psb_u32s = ptr_psb_u32s;
        self.ty_psb_u32 = ptr_psb_u32;

        let pc_struct = self.b.ty_struct(&[
            ptr_psb_u32s,
            ptr_psb_u32s,
            ptr_psb_u32s,
            ptr_psb_u32s,
            self.t_u32,
        ]);
        self.b.decorate(pc_struct, DEC_BLOCK, &[]);
        self.b.member_decorate(pc_struct, 0, DEC_OFFSET, &[0]);
        self.b.member_decorate(pc_struct, 1, DEC_OFFSET, &[8]);
        self.b.member_decorate(pc_struct, 2, DEC_OFFSET, &[16]);
        self.b.member_decorate(pc_struct, 3, DEC_OFFSET, &[24]);
        self.b.member_decorate(pc_struct, 4, DEC_OFFSET, &[32]);
        let ptr_pc = self.b.ty_ptr(SC_PUSH_CONSTANT, pc_struct);
        let pc_var = self.b.global_var(ptr_pc, SC_PUSH_CONSTANT);
        self.b.name(pc_var, "mp");
        self.var_mesh_pc = Some(pc_var);
    }

    fn make_per_vertex_struct(&mut self) -> u32 {
        let c8 = self.b.const_u32(8);
        let c1 = self.b.const_u32(1);
        let arr_f8 = self.b.ty_array(self.t_f32, c8);
        let arr_f1 = self.b.ty_array(self.t_f32, c1);
        let members = [self.t_v4f, self.t_f32, arr_f8, arr_f1];
        let st = self.b.ty_struct(&members);
        self.b.decorate(st, DEC_BLOCK, &[]);
        self.b.member_decorate(st, 0, DEC_BUILTIN, &[BUILTIN_POSITION]);
        self.b.member_decorate(st, 0, DEC_INVARIANT, &[]);
        self.b.member_decorate(st, 1, DEC_BUILTIN, &[BUILTIN_POINT_SIZE]);
        self.b.member_decorate(st, 2, DEC_BUILTIN, &[BUILTIN_CLIP_DISTANCE]);
        self.b.member_decorate(st, 3, DEC_BUILTIN, &[BUILTIN_CULL_DISTANCE]);
        st
    }

    fn is_gs_viewport_mask_multicast(&self) -> bool {
        self.job.stage == Stage::Geometry
            && self.job.gs.as_ref().is_some_and(|g| g.version == 2)
            && self.res.uses_gs_viewport_mask
    }

    fn decl_builtin_var(&mut self, sc: u32, ty: u32, builtin: u32) -> u32 {
        let ptr = self.b.ty_ptr(sc, ty);
        let var = self.b.global_var(ptr, sc);
        self.b.decorate(var, DEC_BUILTIN, &[builtin]);
        if sc == SC_INPUT
            && self.job.stage == Stage::Fragment
            && (ty == self.t_i32 || ty == self.t_u32 || ty == self.t_v4u || ty == self.t_v4i)
        {
            self.b.decorate(var, DEC_FLAT, &[]);
        }
        self.interfaces.push(var);
        var
    }

    fn ssbo_storage_class(&self) -> u32 {
        if self.job.mkw_mode || matches!(self.job.stage, Stage::Task | Stage::Mesh) {
            SC_STORAGE_BUFFER
        } else {
            SC_UNIFORM
        }
    }

    fn attr_vec4_ty(&self, at: AttrType) -> u32 {
        match at {
            AttrType::Float => self.t_v4f,
            AttrType::Sint => self.t_v4i,
            AttrType::Uint => self.t_v4u,
        }
    }

    fn declare_entry_and_modes(&mut self, main_id: u32) {
        let model = match self.job.stage {
            Stage::Vertex => EXEC_MODEL_VERTEX,
            Stage::Geometry => EXEC_MODEL_GEOMETRY,
            Stage::Fragment => EXEC_MODEL_FRAGMENT,
            Stage::Compute => EXEC_MODEL_GL_COMPUTE,
            Stage::Task => {
                if self.job.mesh_as_compute { EXEC_MODEL_GL_COMPUTE } else { EXEC_MODEL_TASK_EXT }
            }
            Stage::Mesh => {
                if self.job.mesh_as_compute { EXEC_MODEL_GL_COMPUTE } else { EXEC_MODEL_MESH_EXT }
            }
        };
        let ifaces = self.interfaces.clone();
        self.b.entry_point(model, main_id, "main", &ifaces);

        match self.job.stage {
            Stage::Fragment => {
                self.b.exec_mode(main_id, EXEC_MODE_ORIGIN_UPPER_LEFT, &[]);
                if self.job.early_fragment_tests {
                    self.b.exec_mode(main_id, EXEC_MODE_EARLY_FRAGMENT_TESTS, &[]);
                }
                if self.sph.map(|h| h.omap_depth).unwrap_or(false) {
                    self.b.exec_mode(main_id, EXEC_MODE_DEPTH_REPLACING, &[]);
                }
            }
            Stage::Compute => {
                self.b.exec_mode(
                    main_id,
                    EXEC_MODE_LOCAL_SIZE,
                    &[self.job.local[0], self.job.local[1], self.job.local[2]],
                );
            }
            Stage::Task => {
                self.b.exec_mode(main_id, EXEC_MODE_LOCAL_SIZE, &[32, 1, 1]);
            }
            Stage::Mesh => {
                self.b.exec_mode(main_id, EXEC_MODE_LOCAL_SIZE, &[32, 1, 1]);
                if !self.job.mesh_as_compute {
                    self.b.exec_mode(main_id, EXEC_MODE_OUTPUT_VERTICES, &[32]);
                    self.b.exec_mode(main_id, EXEC_MODE_OUTPUT_PRIMITIVES_EXT, &[64]);
                    self.b.exec_mode(main_id, EXEC_MODE_OUTPUT_TRIANGLES_EXT, &[]);
                }
            }
            Stage::Geometry => {
                if let Some(gs) = &self.job.gs {
                    let in_mode = match gs.input_name.as_str() {
                        "points" => EXEC_MODE_INPUT_POINTS,
                        "lines" => EXEC_MODE_INPUT_LINES,
                        "lines_adjacency" => EXEC_MODE_INPUT_LINES_ADJACENCY,
                        "triangles_adjacency" => EXEC_MODE_INPUT_TRIANGLES_ADJACENCY,
                        _ => EXEC_MODE_TRIANGLES,
                    };
                    let out_mode = match gs.output_name.as_str() {
                        "points" => EXEC_MODE_OUTPUT_POINTS,
                        "line_strip" => EXEC_MODE_OUTPUT_LINE_STRIP,
                        _ => EXEC_MODE_OUTPUT_TRIANGLE_STRIP,
                    };
                    let inv = if gs.version == 2 && self.res.gs_mask_may_multicast {
                        16
                    } else {
                        self.sph.map(|h| h.threads_per_input_primitive.max(1)).unwrap_or(gs.invocations)
                    };
                    let max_v = if gs.version == 2 {
                        3
                    } else {
                        self.sph.map(|h| h.max_output_vertex_count.max(1)).unwrap_or(gs.max_output_vertices)
                    };
                    self.b.exec_mode(main_id, in_mode, &[]);
                    self.b.exec_mode(main_id, EXEC_MODE_INVOCATIONS, &[inv]);
                    self.b.exec_mode(main_id, out_mode, &[]);
                    self.b.exec_mode(main_id, EXEC_MODE_OUTPUT_VERTICES, &[max_v]);
                }
            }
            Stage::Vertex => {}
        }
    }

    fn declare_locals(&mut self) {
        let zero_u = self.b.const_u32(0);
        let false_b = self.b.const_bool(false);
        for r in 0..255usize {
            if self.res.used_gprs[r] {
                self.gpr_vars[r] = Some(self.b.local_var(self.p_fn_u32, Some(zero_u)));
            }
        }
        for p in 0..7usize {
            if self.res.used_preds[p] {
                self.pred_vars[p] = Some(self.b.local_var(self.p_fn_bool, Some(false_b)));
            }
        }
        if self.res.uses_cc {
            self.cc_z = Some(self.b.local_var(self.p_fn_bool, Some(false_b)));
            self.cc_s = Some(self.b.local_var(self.p_fn_bool, Some(false_b)));
            self.cc_c = Some(self.b.local_var(self.p_fn_bool, Some(false_b)));
            self.cc_o = Some(self.b.local_var(self.p_fn_bool, Some(false_b)));
        }
        if self.res.uses_gs_viewport_mask {
            let one_u = self.b.const_u32(1);
            self.gs_viewport_mask_var = Some(self.b.local_var(self.p_fn_u32, Some(one_u)));
        }
        let is_gs_pt = self.job.stage == Stage::Geometry
            && self.job.gs.as_ref().map(|g| g.version == 2).unwrap_or(false);
        if is_gs_pt && self.res.uses_layer_out {
            let p_fn_i32 = self.b.ty_ptr(SC_FUNCTION, self.t_i32);
            let zero_i = self.b.const_i32(0);
            self.gs_layer_var = Some(self.b.local_var(p_fn_i32, Some(zero_i)));
        }
        if is_gs_pt && self.res.uses_viewport_index_out && !self.is_gs_viewport_mask_multicast() {
            let p_fn_i32 = self.b.ty_ptr(SC_FUNCTION, self.t_i32);
            let zero_i = self.b.const_i32(0);
            self.gs_viewport_var = Some(self.b.local_var(p_fn_i32, Some(zero_i)));
        }

        if !self.cfg.is_single_block {
            let entry_c = self.b.const_u32(self.cfg.entry_addr);
            let true_b = self.b.const_bool(true);
            self.pc_var = self.b.local_var(self.p_fn_u32, Some(entry_c));
            self.running_var = self.b.local_var(self.p_fn_bool, Some(true_b));
            if self.cfg.has_calls {
                let c16 = self.b.const_u32(16);
                let arr_ty = self.b.ty_array(self.t_u32, c16);
                let ptr_arr = self.b.ty_ptr(SC_FUNCTION, arr_ty);
                self.ret_stack_var = Some(self.b.local_var(ptr_arr, None));
                self.ret_sp_var = Some(self.b.local_var(self.p_fn_u32, Some(zero_u)));
            }
            if self.cfg.has_ssy {
                let c8 = self.b.const_u32(8);
                let arr_ty = self.b.ty_array(self.t_u32, c8);
                let ptr_arr = self.b.ty_ptr(SC_FUNCTION, arr_ty);
                self.ssy_stack_var = Some(self.b.local_var(ptr_arr, None));
                self.ssy_sp_var = Some(self.b.local_var(self.p_fn_u32, Some(zero_u)));
                self.pbk_stack_var = Some(self.b.local_var(ptr_arr, None));
                self.pbk_sp_var = Some(self.b.local_var(self.p_fn_u32, Some(zero_u)));
                self.pcnt_stack_var = Some(self.b.local_var(ptr_arr, None));
                self.pcnt_sp_var = Some(self.b.local_var(self.p_fn_u32, Some(zero_u)));
            }
        }
    }

    fn emit_prologue(&mut self) {
        // Patch 0006: initialize VS outputs to (0, 0, 0, 1) and gl_Position to (0, 0, 0, 1)
        if self.job.stage == Stage::Vertex {
            let f0 = self.b.const_f32(0.0);
            let f1 = self.b.const_f32(1.0);
            let def_v4 = self.b.const_composite(self.t_v4f, &[f0, f0, f0, f1]);
            if let Some(pv) = self.per_vertex_out {
                let c0 = self.b.const_i32(0);
                let ptr_v4 = self.b.ty_ptr(SC_OUTPUT, self.t_v4f);
                let p_pos = self.b.access_chain(ptr_v4, pv, &[c0]);
                self.b.store(p_pos, def_v4);
                // Patch 0008: initialize PointSize from support_buffer member 8
                let c1 = self.b.const_i32(1);
                let c8 = self.b.const_i32(8);
                let ptr_u_f = self.b.ty_ptr(SC_UNIFORM, self.t_f32);
                let p_ps_in = self.b.access_chain(ptr_u_f, self.support_buf_var, &[c8]);
                let ps_val = self.b.load(self.t_f32, p_ps_in);
                let ptr_o_f = self.b.ty_ptr(SC_OUTPUT, self.t_f32);
                let p_ps_out = self.b.access_chain(ptr_o_f, pv, &[c1]);
                self.b.store(p_ps_out, ps_val);
                // Initialize all 8 ClipDistance outputs to 0.0 when the VS writes any clip distance
                // (prevents uninitialized ClipDistance[1..7] from clipping geometry on NVIDIA).
                if self.res.uses_clip_distance_mask != 0 {
                    let c2 = self.b.const_i32(2);
                    for i in 0..8i32 {
                        let ci = self.b.const_i32(i);
                        let p_cd = self.b.access_chain(ptr_o_f, pv, &[c2, ci]);
                        self.b.store(p_cd, f0);
                    }
                }
            }
            for loc in 0..32usize {
                if let Some((var, _)) = self.out_user_vars[loc] {
                    self.b.store(var, def_v4);
                }
            }
        }
    }

    fn emit_epilogue_outputs(&mut self) {
        if self.job.stage == Stage::Fragment {
            let omap = self.res.frag_out_map;
            let mut reg_base = 0u8;
            for rt in 0..8usize {
                if (omap & (0xf << (rt * 4))) != 0 {
                    if let Some((var, ft)) = self.frag_out_vars[rt] {
                        let mut comps = [0u32; 4];
                        for c in 0..4usize {
                            let val_u = if (omap & (1 << (rt * 4 + c))) != 0 {
                                self.read_gpr_u32(reg_base.saturating_add(c as u8))
                            } else {
                                self.b.const_u32(0)
                            };
                            comps[c] = match ft {
                                AttrType::Float => self.b.bitcast(self.t_f32, val_u),
                                AttrType::Sint => self.b.bitcast(self.t_i32, val_u),
                                AttrType::Uint => val_u,
                            };
                        }
                        let vty = self.attr_vec4_ty(ft);
                        let vec_val = self.b.emit_res(OP_COMPOSITE_CONSTRUCT, vty, &comps);
                        self.b.store(var, vec_val);
                    }
                    reg_base = reg_base.saturating_add(4);
                }
            }
            if let Some(dvar) = self.var_frag_depth {
                if let Some(h) = self.sph {
                    let dreg = h.depth_register() as u8;
                    let df = self.read_gpr_f32(dreg);
                    self.b.store(dvar, df);
                }
            }
        } else if self.job.stage == Stage::Geometry {
            if let Some(gs) = &self.job.gs {
                if gs.version == 2 {
                    // Portable passthrough GS: copy input triangle vertices and emit.
                    // When ViewportMask (0x3a0) can select higher bits, expand to 16 invocations
                    // so bit `gl_InvocationID` routes each primitive to viewport & array layer
                    // `gl_InvocationID` (cascaded shadow maps in MTF, etc.). Invocations whose mask
                    // bit is 0 move the primitive outside the clip volume (vec4(2, 2, 2, 1)) and
                    // write ViewportIndex=0 / Layer=0 so they rasterize zero fragments.
                    let c0 = self.b.const_i32(0);
                    let ptr_in_v4 = self.b.ty_ptr(SC_INPUT, self.t_v4f);
                    let ptr_out_v4 = self.b.ty_ptr(SC_OUTPUT, self.t_v4f);
                    let multicast_opt = match (self.gs_viewport_mask_var, self.var_invocation_id) {
                        (Some(vm), Some(inv_var)) => {
                            let inv_i = self.b.load(self.t_i32, inv_var);
                            let inv_u = self.b.bitcast(self.t_u32, inv_i);
                            let mask = self.b.load(self.t_u32, vm);
                            let shifted = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[mask, inv_u]);
                            let u1 = self.b.const_u32(1);
                            let u0 = self.b.const_u32(0);
                            let bit = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[shifted, u1]);
                            let culled = self.b.emit_res(OP_I_EQUAL, self.t_bool, &[bit, u0]);
                            let target_vp = self.b.select(self.t_i32, culled, c0, inv_i);
                            Some((culled, target_vp))
                        }
                        _ => None,
                    };
                    let explicit_layer = self.gs_layer_var.map(|lv| self.b.load(self.t_i32, lv));
                    let explicit_vp = self.gs_viewport_var.map(|vv| self.b.load(self.t_i32, vv));
                    let f2 = self.b.const_f32(2.0);
                    let f1 = self.b.const_f32(1.0);
                    for v in 0..3i32 {
                        let cv = self.b.const_i32(v);
                        if let (Some(pvi), Some(pvo)) = (self.per_vertex_in, self.per_vertex_out) {
                            let pin = self.b.access_chain(ptr_in_v4, pvi, &[cv, c0]);
                            let mut pos = self.b.load(self.t_v4f, pin);
                            if let Some((culled, _)) = multicast_opt {
                                // Per-component OpSelect for SPIR-V 1.3 compatibility (scalar bool + scalar float).
                                let px = self.b.emit_res(OP_COMPOSITE_EXTRACT, self.t_f32, &[pos, 0]);
                                let py = self.b.emit_res(OP_COMPOSITE_EXTRACT, self.t_f32, &[pos, 1]);
                                let pz = self.b.emit_res(OP_COMPOSITE_EXTRACT, self.t_f32, &[pos, 2]);
                                let pw = self.b.emit_res(OP_COMPOSITE_EXTRACT, self.t_f32, &[pos, 3]);
                                let sx = self.b.select(self.t_f32, culled, f2, px);
                                let sy = self.b.select(self.t_f32, culled, f2, py);
                                let sz = self.b.select(self.t_f32, culled, f2, pz);
                                let sw = self.b.select(self.t_f32, culled, f1, pw);
                                pos = self.b.emit_res(OP_COMPOSITE_CONSTRUCT, self.t_v4f, &[sx, sy, sz, sw]);
                            }
                            let pout = self.b.access_chain(ptr_out_v4, pvo, &[c0]);
                            self.b.store(pout, pos);
                        }
                        for loc in 0..32usize {
                            if (gs.passthrough_attributes & (1u32 << loc)) != 0 {
                                if let (Some((iv, _)), Some((ov, _))) =
                                    (self.in_user_vars[loc], self.out_user_vars[loc])
                                {
                                    let pin = self.b.access_chain(ptr_in_v4, iv, &[cv]);
                                    let val = self.b.load(self.t_v4f, pin);
                                    self.b.store(ov, val);
                                }
                            }
                        }
                        if let Some((_, target_vp)) = multicast_opt {
                            if let Some(vp_out) = self.var_viewport_out {
                                self.b.store(vp_out, target_vp);
                            }
                            if let Some(ly_out) = self.var_layer_out {
                                self.b.store(ly_out, explicit_layer.unwrap_or(target_vp));
                            }
                        } else {
                            if let (Some(vp_out), Some(evp)) = (self.var_viewport_out, explicit_vp) {
                                self.b.store(vp_out, evp);
                            }
                            if let (Some(ly_out), Some(ely)) = (self.var_layer_out, explicit_layer) {
                                self.b.store(ly_out, ely);
                            }
                        }
                        self.b.emit(OP_EMIT_VERTEX, &[]);
                    }
                    self.b.emit(OP_END_PRIMITIVE, &[]);
                }
            }
        }
    }

    fn emit_cfg(&mut self) {
        if self.cfg.blocks.is_empty() {
            self.emit_epilogue_outputs();
            self.b.emit(OP_RETURN, &[]);
            return;
        }

        if self.cfg.is_single_block {
            self.in_dispatch_loop = false;
            self.clear_ssa_no_flush();
            self.ssa_cache_on = true;
            let blk = self.cfg.blocks[0].clone();
            let mut terminated = false;
            for inst in &blk.insts {
                if inst.is_always_false() {
                    continue;
                }
                if inst.kind == OpKind::Exit {
                    if inst.is_unconditional() && inst.ccc() == 15 {
                        self.emit_epilogue_outputs();
                        self.clear_ssa_no_flush();
                        self.ssa_cache_on = false;
                        self.b.emit(OP_RETURN, &[]);
                        terminated = true;
                        break;
                    } else {
                        let cond = self.eval_guard_and_cc(inst);
                        self.flush_and_clear_ssa();
                        self.ssa_cache_on = false;
                        let then_lbl = self.b.alloc_id();
                        let merge_lbl = self.b.alloc_id();
                        self.b.selection_merge(merge_lbl);
                        self.b.branch_cond(cond, then_lbl, merge_lbl);
                        self.b.label(then_lbl);
                        self.emit_epilogue_outputs();
                        self.b.emit(OP_RETURN, &[]);
                        self.b.label(merge_lbl);
                        self.ssa_cache_on = true;
                    }
                } else {
                    self.emit_inst(inst);
                }
            }
            if !terminated {
                self.emit_epilogue_outputs();
                self.clear_ssa_no_flush();
                self.ssa_cache_on = false;
                self.b.emit(OP_RETURN, &[]);
            }
            return;
        }

        // Interval-tree structured region emission (supports BRA, BRX, and acyclic CAL/RET):
        // Acyclic DAGs emit ZERO loops and ZERO OpSwitch; loop shaders emit exact nested
        // OpLoopMerge regions with full thread/warp/quad convergence at every block boundary.
        if let Some(prog) = self.cfg.structured_program().cloned() {
            self.in_dispatch_loop = false;
            let main_pc = self.pc_var;
            let exit_pcs = vec![main_pc];
            let terminated = self.emit_structured_subcfg(&prog.main, &prog.callees, main_pc, &exit_pcs, false);
            if !terminated {
                self.emit_epilogue_outputs();
                self.b.emit(OP_RETURN, &[]);
            }
            return;
        }

        // Multi-block structured dispatch loop (fallback ONLY for CAL / BRX / SSY):
        //   loop_head: OpLoopMerge %loop_merge %loop_cont
        //              cond = load %running_var
        //              OpBranchConditional %cond %switch_blk %loop_merge
        //   switch_blk: pc = load %pc_var
        //              OpSelectionMerge %loop_cont
        //              OpSwitch %pc %default_stop [addr %bb_lbl ...]
        //   bb_i:      ... instructions ...
        //              OpBranch %loop_cont
        //   default_stop: store %running_var false; OpBranch %loop_cont
        //   loop_cont: OpBranch %loop_head
        //   loop_merge: epilogue; OpReturn
        self.in_dispatch_loop = true;
        let loop_head = self.b.alloc_id();
        let switch_blk = self.b.alloc_id();
        let default_stop = self.b.alloc_id();
        let switch_merge = self.b.alloc_id();
        let loop_cont = self.b.alloc_id();
        let loop_merge = self.b.alloc_id();
        self.loop_cont_lbl = switch_merge;
        self.loop_merge_lbl = loop_merge;

        let bb_labels: Vec<u32> = self.cfg.blocks.iter().map(|_| self.b.alloc_id()).collect();

        let loop_cap = if self.job.mkw_mode { 4096u32 } else { 16384u32 };
        let c0 = self.b.const_u32(0);
        let trip_var = self.b.local_var(self.p_fn_u32, Some(c0));
        self.b.store(trip_var, c0);

        self.b.branch(loop_head);

        self.b.label(loop_head);
        let running = self.b.load(self.t_bool, self.running_var);
        let trip = self.b.load(self.t_u32, trip_var);
        let c_cap = self.b.const_u32(loop_cap);
        let trip_ok = self.b.emit_res(OP_U_LESS_THAN, self.t_bool, &[trip, c_cap]);
        let keep_going = self.b.emit_res(OP_LOGICAL_AND, self.t_bool, &[running, trip_ok]);
        self.b.loop_merge(loop_merge, loop_cont);
        self.b.branch_cond(keep_going, switch_blk, loop_merge);

        self.b.label(switch_blk);
        let cur_pc = self.b.load(self.t_u32, self.pc_var);
        self.b.selection_merge(switch_merge);
        let mut sw_words = Vec::with_capacity(2 + self.cfg.blocks.len() * 2);
        sw_words.push(cur_pc);
        sw_words.push(default_stop);
        for (i, blk) in self.cfg.blocks.iter().enumerate() {
            sw_words.push(blk.start_addr);
            sw_words.push(bb_labels[i]);
        }
        self.b.emit(OP_SWITCH, &sw_words);

        let blocks: Vec<BasicBlock> = self.cfg.blocks.clone();
        for (i, blk) in blocks.iter().enumerate() {
            self.b.label(bb_labels[i]);
            self.clear_ssa_no_flush();
            self.ssa_cache_on = true;
            let mut ended = false;
            for inst in &blk.insts {
                if inst.is_always_false() {
                    continue;
                }
                if matches!(
                    inst.kind,
                    OpKind::Bra
                        | OpKind::Brx
                        | OpKind::Cal
                        | OpKind::Ret
                        | OpKind::Exit
                        | OpKind::Ssy
                        | OpKind::Sync
                        | OpKind::Pbk
                        | OpKind::Brk
                        | OpKind::Pcnt
                        | OpKind::Cont
                        | OpKind::Pret
                ) {
                    self.flush_and_clear_ssa();
                    self.ssa_cache_on = false;
                    if self.emit_control_flow_in_loop(inst, blk.fallthrough) {
                        ended = true;
                        break;
                    }
                    self.ssa_cache_on = true;
                } else {
                    self.emit_inst(inst);
                }
            }
            if !ended {
                self.flush_and_clear_ssa();
                self.ssa_cache_on = false;
                if let Some(ft) = blk.fallthrough {
                    let cft = self.b.const_u32(ft);
                    self.b.store(self.pc_var, cft);
                } else {
                    let cf = self.b.const_bool(false);
                    self.b.store(self.running_var, cf);
                }
                self.b.branch(switch_merge);
            }
        }

        self.b.label(default_stop);
        let cf = self.b.const_bool(false);
        self.b.store(self.running_var, cf);
        self.b.branch(switch_merge);

        self.b.label(switch_merge);
        self.b.branch(loop_cont);

        self.b.label(loop_cont);
        let trip_cur = self.b.load(self.t_u32, trip_var);
        let c1 = self.b.const_u32(1);
        let trip_next = self.b.emit_res(OP_I_ADD, self.t_u32, &[trip_cur, c1]);
        self.b.store(trip_var, trip_next);
        self.b.branch(loop_head);

        self.b.label(loop_merge);
        self.emit_epilogue_outputs();
        self.b.emit(OP_RETURN, &[]);
    }

    fn block_out_targets(blk: &BasicBlock, exit_pc: u32) -> Option<std::collections::BTreeSet<u32>> {
        let mut outs = std::collections::BTreeSet::new();
        let mut ended = false;
        for inst in &blk.insts {
            if inst.is_always_false() {
                continue;
            }
            match inst.kind {
                OpKind::Bra => {
                    outs.insert(inst.branch_target());
                    if !(inst.is_unconditional() && inst.ccc() == 15) {
                        outs.insert(blk.fallthrough.unwrap_or(exit_pc));
                    }
                    ended = true;
                    break;
                }
                OpKind::Brx => {
                    return None;
                }
                OpKind::Cal => {
                    outs.insert(blk.fallthrough.unwrap_or(exit_pc));
                    ended = true;
                    break;
                }
                OpKind::Ret => {
                    outs.insert(exit_pc);
                    if !(inst.is_unconditional() && inst.ccc() == 15) {
                        outs.insert(blk.fallthrough.unwrap_or(exit_pc));
                    }
                    ended = true;
                    break;
                }
                OpKind::Exit => {
                    // Direct OpReturn: unconditional EXIT never falls through;
                    // conditional EXIT continues only when guard is false.
                    if !(inst.is_unconditional() && inst.ccc() == 15) {
                        outs.insert(blk.fallthrough.unwrap_or(exit_pc));
                    }
                    ended = true;
                    break;
                }
                _ => {}
            }
        }
        if !ended {
            outs.insert(blk.fallthrough.unwrap_or(exit_pc));
        }
        Some(outs)
    }

    fn collect_loop_exits(
        sub: &SubCfg,
        regions: &[Region],
        start_addr: u32,
        end_addr: u32,
        exit_pc: u32,
        outs: &mut std::collections::BTreeSet<u32>,
    ) -> bool {
        for r in regions {
            match r {
                Region::Block(bi) => {
                    let Some(t) = Self::block_out_targets(&sub.blocks[*bi], exit_pc) else {
                        return false;
                    };
                    for a in t {
                        if a < start_addr || a > end_addr {
                            outs.insert(a);
                        }
                    }
                }
                Region::Loop { body, .. } => {
                    if !Self::collect_loop_exits(sub, body, start_addr, end_addr, exit_pc, outs) {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn emit_structured_subcfg(
        &mut self,
        sub: &SubCfg,
        callees: &BTreeMap<u32, SubCfg>,
        cur_pc_var: u32,
        exit_pc_vars: &[u32],
        is_callee: bool,
    ) -> bool {
        let mut live_pcs = Some(std::collections::BTreeSet::from([sub.entry_addr]));
        self.emit_structured_regions_for(
            sub,
            &sub.regions,
            callees,
            cur_pc_var,
            exit_pc_vars,
            is_callee,
            false,
            &mut live_pcs,
        )
    }

    fn emit_structured_regions_for(
        &mut self,
        sub: &SubCfg,
        regions: &[Region],
        callees: &BTreeMap<u32, SubCfg>,
        cur_pc_var: u32,
        exit_pc_vars: &[u32],
        is_callee: bool,
        in_loop: bool,
        live_pcs: &mut Option<std::collections::BTreeSet<u32>>,
    ) -> bool {
        const EXIT_PC: u32 = 0xffff_ffff;
        for region in regions {
            match region {
                Region::Block(bi) => {
                    let blk = sub.blocks[*bi].clone();
                    let addr = blk.start_addr;
                    if let Some(ref set) = live_pcs {
                        if !set.contains(&addr) {
                            continue;
                        }
                    }
                    let out_targets = Self::block_out_targets(&blk, EXIT_PC);
                    let guaranteed = !in_loop
                        && live_pcs
                            .as_ref()
                            .map(|s| s.len() == 1 && s.contains(&addr))
                            .unwrap_or(false);
                    self.quad_shfl_src = [None; 256];
                    if guaranteed {
                        let terminated = self.emit_block_structured(
                            &blk,
                            callees,
                            cur_pc_var,
                            exit_pc_vars,
                            is_callee,
                            EXIT_PC,
                        );
                        self.quad_shfl_src = [None; 256];
                        if terminated {
                            *live_pcs = Some(std::collections::BTreeSet::new());
                            return true;
                        }
                        *live_pcs = out_targets;
                    } else {
                        let cur_pc = self.b.load(self.t_u32, cur_pc_var);
                        let c_addr = self.b.const_u32(addr);
                        let eq = self.b.emit_res(OP_I_EQUAL, self.t_bool, &[cur_pc, c_addr]);
                        let body_l = self.b.alloc_id();
                        let merge_l = self.b.alloc_id();
                        self.b.selection_merge(merge_l);
                        self.b.branch_cond(eq, body_l, merge_l);
                        self.b.label(body_l);
                        let terminated = self.emit_block_structured(
                            &blk,
                            callees,
                            cur_pc_var,
                            exit_pc_vars,
                            is_callee,
                            EXIT_PC,
                        );
                        if !terminated {
                            self.b.branch(merge_l);
                        }
                        self.b.label(merge_l);
                        self.quad_shfl_src = [None; 256];
                        if let Some(ref mut set) = live_pcs {
                            set.remove(&addr);
                            if let Some(outs) = out_targets {
                                set.extend(outs);
                            } else {
                                *live_pcs = None;
                            }
                        }
                    }
                }
                Region::Loop { start, end, body } => {
                    let start_addr = sub.blocks[*start].start_addr;
                    let end_addr = sub.blocks[*end].start_addr;
                    if let Some(ref set) = live_pcs {
                        if !set.iter().any(|&a| a >= start_addr && a <= end_addr) {
                            continue;
                        }
                    }
                    let hdr_l = self.b.alloc_id();
                    let body_l = self.b.alloc_id();
                    let cont_l = self.b.alloc_id();
                    let merge_l = self.b.alloc_id();

                    let loop_cap = if self.job.mkw_mode { 4096u32 } else { 16384u32 };
                    let c0 = self.b.const_u32(0);
                    let trip_var = self.b.local_var(self.p_fn_u32, Some(c0));
                    self.b.store(trip_var, c0);

                    self.b.branch(hdr_l);
                    self.b.label(hdr_l);
                    let cur_pc = self.b.load(self.t_u32, cur_pc_var);
                    let in_bounds = if start_addr == end_addr {
                        let ca = self.b.const_u32(start_addr);
                        self.b.emit_res(OP_I_EQUAL, self.t_bool, &[cur_pc, ca])
                    } else {
                        let cs = self.b.const_u32(start_addr);
                        let ce = self.b.const_u32(end_addr);
                        let ge = self.b.emit_res(OP_U_GREATER_THAN_EQUAL, self.t_bool, &[cur_pc, cs]);
                        let le = self.b.emit_res(OP_U_LESS_THAN_EQUAL, self.t_bool, &[cur_pc, ce]);
                        self.b.emit_res(OP_LOGICAL_AND, self.t_bool, &[ge, le])
                    };
                    let trip = self.b.load(self.t_u32, trip_var);
                    let c_cap = self.b.const_u32(loop_cap);
                    let trip_ok = self.b.emit_res(OP_U_LESS_THAN, self.t_bool, &[trip, c_cap]);
                    let loop_cond = self.b.emit_res(OP_LOGICAL_AND, self.t_bool, &[in_bounds, trip_ok]);
                    self.b.loop_merge(merge_l, cont_l);
                    self.b.branch_cond(loop_cond, body_l, merge_l);

                    self.b.label(body_l);
                    let mut body_live = None;
                    let body_term = self.emit_structured_regions_for(
                        sub,
                        body,
                        callees,
                        cur_pc_var,
                        exit_pc_vars,
                        is_callee,
                        true,
                        &mut body_live,
                    );
                    if !body_term {
                        self.b.branch(cont_l);
                    }

                    self.b.label(cont_l);
                    let trip_cur = self.b.load(self.t_u32, trip_var);
                    let c1 = self.b.const_u32(1);
                    let trip_next = self.b.emit_res(OP_I_ADD, self.t_u32, &[trip_cur, c1]);
                    self.b.store(trip_var, trip_next);
                    self.b.branch(hdr_l);

                    self.b.label(merge_l);

                    if let Some(ref set) = live_pcs {
                        let mut post = std::collections::BTreeSet::new();
                        for &a in set {
                            if a < start_addr || a > end_addr {
                                post.insert(a);
                            }
                        }
                        if Self::collect_loop_exits(sub, body, start_addr, end_addr, EXIT_PC, &mut post) {
                            *live_pcs = Some(post);
                        } else {
                            *live_pcs = None;
                        }
                    }
                }
            }
        }
        false
    }

    fn emit_block_structured(
        &mut self,
        blk: &BasicBlock,
        callees: &BTreeMap<u32, SubCfg>,
        cur_pc_var: u32,
        exit_pc_vars: &[u32],
        _is_callee: bool,
        exit_pc: u32,
    ) -> bool {
        self.clear_ssa_no_flush();
        self.ssa_cache_on = true;
        let mut ended = false;
        for inst in &blk.insts {
            if inst.is_always_false() {
                continue;
            }
            match inst.kind {
                OpKind::Bra => {
                    let c_tgt = self.b.const_u32(inst.branch_target());
                    if inst.is_unconditional() && inst.ccc() == 15 {
                        self.b.store(cur_pc_var, c_tgt);
                    } else {
                        let cond = self.eval_guard_and_cc(inst);
                        let c_ft = self.b.const_u32(blk.fallthrough.unwrap_or(exit_pc));
                        let next = self.b.select(self.t_u32, cond, c_tgt, c_ft);
                        self.b.store(cur_pc_var, next);
                    }
                    self.flush_and_clear_ssa();
                    self.ssa_cache_on = false;
                    ended = true;
                    break;
                }
                OpKind::Brx => {
                    let ra = self.read_gpr_u32(inst.ra());
                    let dyn_tgt = self.resolve_brx_dyn_target(inst, ra, exit_pc);
                    if inst.is_unconditional() && inst.ccc() == 15 {
                        self.b.store(cur_pc_var, dyn_tgt);
                    } else {
                        let cond = self.eval_guard_and_cc(inst);
                        let c_ft = self.b.const_u32(blk.fallthrough.unwrap_or(exit_pc));
                        let next = self.b.select(self.t_u32, cond, dyn_tgt, c_ft);
                        self.b.store(cur_pc_var, next);
                    }
                    self.flush_and_clear_ssa();
                    self.ssa_cache_on = false;
                    ended = true;
                    break;
                }
                OpKind::Cal => {
                    self.flush_and_clear_ssa();
                    self.ssa_cache_on = false;
                    let target = inst.branch_target();
                    let c_ft = self.b.const_u32(blk.fallthrough.unwrap_or(exit_pc));
                    self.b.store(cur_pc_var, c_ft);
                    if let Some(callee) = callees.get(&target) {
                        let c_entry = self.b.const_u32(callee.entry_addr);
                        let callee_pc_var = self.b.local_var(self.p_fn_u32, Some(c_entry));
                        self.b.store(callee_pc_var, c_entry);
                        let mut next_exit_pcs = exit_pc_vars.to_vec();
                        next_exit_pcs.push(callee_pc_var);
                        self.quad_shfl_src = [None; 256];
                        let term = self.emit_structured_subcfg(callee, callees, callee_pc_var, &next_exit_pcs, true);
                        self.quad_shfl_src = [None; 256];
                        if term {
                            return true;
                        }
                    }
                    ended = true;
                    break;
                }
                OpKind::Ret => {
                    let c_exit = self.b.const_u32(exit_pc);
                    if inst.is_unconditional() && inst.ccc() == 15 {
                        self.b.store(cur_pc_var, c_exit);
                    } else {
                        let cond = self.eval_guard_and_cc(inst);
                        let c_ft = self.b.const_u32(blk.fallthrough.unwrap_or(exit_pc));
                        let next = self.b.select(self.t_u32, cond, c_exit, c_ft);
                        self.b.store(cur_pc_var, next);
                    }
                    self.flush_and_clear_ssa();
                    self.ssa_cache_on = false;
                    ended = true;
                    break;
                }
                OpKind::Exit => {
                    if inst.is_unconditional() && inst.ccc() == 15 {
                        self.emit_epilogue_outputs();
                        self.clear_ssa_no_flush();
                        self.ssa_cache_on = false;
                        self.b.emit(OP_RETURN, &[]);
                        return true;
                    } else {
                        let cond = self.eval_guard_and_cc(inst);
                        self.flush_and_clear_ssa();
                        self.ssa_cache_on = false;
                        let exit_l = self.b.alloc_id();
                        let cont_l = self.b.alloc_id();
                        self.b.selection_merge(cont_l);
                        self.b.branch_cond(cond, exit_l, cont_l);
                        self.b.label(exit_l);
                        self.emit_epilogue_outputs();
                        self.b.emit(OP_RETURN, &[]);
                        self.b.label(cont_l);
                        let c_ft = self.b.const_u32(blk.fallthrough.unwrap_or(exit_pc));
                        self.b.store(cur_pc_var, c_ft);
                    }
                    ended = true;
                    break;
                }
                _ => {
                    self.emit_inst(inst);
                }
            }
        }
        if !ended {
            self.flush_and_clear_ssa();
            self.ssa_cache_on = false;
            let c_next = self.b.const_u32(blk.fallthrough.unwrap_or(exit_pc));
            self.b.store(cur_pc_var, c_next);
        }
        false
    }

    fn resolve_brx_dyn_target(&mut self, inst: &DecodedInst, ra: u32, fallback_pc: u32) -> u32 {
        let base_u32 = inst.branch_target();
        if !self.job.brx_remap.is_empty() {
            // Host runtime (e.g. MKW) binds the original NVN2 Ampere c[1] jump table directly,
            // so `ra` contains an Ampere byte offset at runtime. Remap it to the exact lowered
            // Maxwell block address (with safe fallback_pc so an OOB slot never spins forever).
            let mut mapped = self.b.const_u32(fallback_pc);
            let pairs = self.job.brx_remap.clone();
            for (amp_w, maxw_w) in pairs {
                if amp_w == 0 {
                    continue;
                }
                let c_amp = self.b.const_u32(amp_w);
                let c_tgt = self.b.const_u32(maxw_w.wrapping_add(base_u32));
                let is_match = self.b.emit_res(OP_I_EQUAL, self.t_bool, &[ra, c_amp]);
                mapped = self.b.select(self.t_u32, is_match, c_tgt, mapped);
            }
            mapped
        } else {
            let base = self.b.const_u32(base_u32);
            self.b.emit_res(OP_I_ADD, self.t_u32, &[ra, base])
        }
    }

    /// Handles control-flow instructions inside the structured dispatch loop.
    /// Returns true if the current block was terminated (branched to `loop_cont`).
    fn emit_control_flow_in_loop(&mut self, inst: &DecodedInst, fallthrough: Option<u32>) -> bool {
        let cont = self.loop_cont_lbl;
        match inst.kind {
            OpKind::Bra => {
                let target = inst.branch_target();
                let c_tgt = self.b.const_u32(target);
                if inst.is_unconditional() && inst.ccc() == 15 {
                    self.b.store(self.pc_var, c_tgt);
                } else {
                    let cond = self.eval_guard_and_cc(inst);
                    if let Some(ft) = fallthrough {
                        let c_ft = self.b.const_u32(ft);
                        let next_pc = self.b.select(self.t_u32, cond, c_tgt, c_ft);
                        self.b.store(self.pc_var, next_pc);
                    } else {
                        let then_l = self.b.alloc_id();
                        let else_l = self.b.alloc_id();
                        let merge_l = self.b.alloc_id();
                        self.b.selection_merge(merge_l);
                        self.b.branch_cond(cond, then_l, else_l);
                        self.b.label(then_l);
                        self.b.store(self.pc_var, c_tgt);
                        self.b.branch(merge_l);
                        self.b.label(else_l);
                        let cf = self.b.const_bool(false);
                        self.b.store(self.running_var, cf);
                        self.b.branch(merge_l);
                        self.b.label(merge_l);
                    }
                }
                self.b.branch(cont);
                true
            }
            OpKind::Brx => {
                let ra = self.read_gpr_u32(inst.ra());
                let dyn_tgt = self.resolve_brx_dyn_target(inst, ra, 0xffff_ffff);
                if inst.is_unconditional() && inst.ccc() == 15 {
                    self.b.store(self.pc_var, dyn_tgt);
                } else {
                    let cond = self.eval_guard_and_cc(inst);
                    let ft = fallthrough.unwrap_or(0);
                    let c_ft = self.b.const_u32(ft);
                    let next_pc = self.b.select(self.t_u32, cond, dyn_tgt, c_ft);
                    self.b.store(self.pc_var, next_pc);
                }
                self.b.branch(cont);
                true
            }
            OpKind::Cal => {
                let target = inst.branch_target();
                let c_tgt = self.b.const_u32(target);
                if let (Some(stk), Some(sp_var)) = (self.ret_stack_var, self.ret_sp_var) {
                    let sp = self.b.load(self.t_u32, sp_var);
                    let mask15 = self.b.const_u32(15);
                    let idx = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[sp, mask15]);
                    let elem_ptr = self.b.access_chain(self.p_fn_u32, stk, &[idx]);
                    let ret_addr = self.b.const_u32(fallthrough.unwrap_or(0));
                    self.b.store(elem_ptr, ret_addr);
                    let c1 = self.b.const_u32(1);
                    let sp1 = self.b.emit_res(OP_I_ADD, self.t_u32, &[sp, c1]);
                    self.b.store(sp_var, sp1);
                }
                self.b.store(self.pc_var, c_tgt);
                self.b.branch(cont);
                true
            }
            OpKind::Ret => {
                let do_ret = |em: &mut Self| {
                    if let (Some(stk), Some(sp_var)) = (em.ret_stack_var, em.ret_sp_var) {
                        let sp = em.b.load(em.t_u32, sp_var);
                        let c0 = em.b.const_u32(0);
                        let has = em.b.emit_res(OP_U_GREATER_THAN, em.t_bool, &[sp, c0]);
                        let then_l = em.b.alloc_id();
                        let else_l = em.b.alloc_id();
                        let merge_l = em.b.alloc_id();
                        em.b.selection_merge(merge_l);
                        em.b.branch_cond(has, then_l, else_l);
                        em.b.label(then_l);
                        let c1 = em.b.const_u32(1);
                        let spm1 = em.b.emit_res(OP_I_SUB, em.t_u32, &[sp, c1]);
                        em.b.store(sp_var, spm1);
                        let mask15 = em.b.const_u32(15);
                        let idx = em.b.emit_res(OP_BITWISE_AND, em.t_u32, &[spm1, mask15]);
                        let elem_ptr = em.b.access_chain(em.p_fn_u32, stk, &[idx]);
                        let ra = em.b.load(em.t_u32, elem_ptr);
                        em.b.store(em.pc_var, ra);
                        em.b.branch(merge_l);
                        em.b.label(else_l);
                        let cf = em.b.const_bool(false);
                        em.b.store(em.running_var, cf);
                        em.b.branch(merge_l);
                        em.b.label(merge_l);
                    } else {
                        let cf = em.b.const_bool(false);
                        em.b.store(em.running_var, cf);
                    }
                };
                if inst.is_unconditional() && inst.ccc() == 15 {
                    do_ret(self);
                } else {
                    let cond = self.eval_guard_and_cc(inst);
                    let then_l = self.b.alloc_id();
                    let else_l = self.b.alloc_id();
                    let merge_l = self.b.alloc_id();
                    self.b.selection_merge(merge_l);
                    self.b.branch_cond(cond, then_l, else_l);
                    self.b.label(then_l);
                    do_ret(self);
                    self.b.branch(merge_l);
                    self.b.label(else_l);
                    if let Some(ft) = fallthrough {
                        let c_ft = self.b.const_u32(ft);
                        self.b.store(self.pc_var, c_ft);
                    } else {
                        let cf = self.b.const_bool(false);
                        self.b.store(self.running_var, cf);
                    }
                    self.b.branch(merge_l);
                    self.b.label(merge_l);
                }
                self.b.branch(cont);
                true
            }
            OpKind::Exit => {
                if inst.is_unconditional() && inst.ccc() == 15 {
                    let cf = self.b.const_bool(false);
                    self.b.store(self.running_var, cf);
                } else {
                    let cond = self.eval_guard_and_cc(inst);
                    let cf = self.b.const_bool(false);
                    let ct = self.b.const_bool(true);
                    let keep = self.b.select(self.t_bool, cond, cf, ct);
                    self.b.store(self.running_var, keep);
                    if let Some(ft) = fallthrough {
                        let c_ft = self.b.const_u32(ft);
                        self.b.store(self.pc_var, c_ft);
                    }
                }
                self.b.branch(cont);
                true
            }
            OpKind::Ssy | OpKind::Pbk | OpKind::Pcnt | OpKind::Pret => {
                let (stk_opt, sp_opt, mask) = match inst.kind {
                    OpKind::Ssy => (self.ssy_stack_var, self.ssy_sp_var, 7u32),
                    OpKind::Pbk => (self.pbk_stack_var, self.pbk_sp_var, 7u32),
                    OpKind::Pcnt => (self.pcnt_stack_var, self.pcnt_sp_var, 7u32),
                    _ => (self.ret_stack_var, self.ret_sp_var, 15u32),
                };
                if let (Some(stk), Some(sp_var)) = (stk_opt, sp_opt) {
                    let c_tgt = self.b.const_u32(inst.branch_target());
                    let sp = self.b.load(self.t_u32, sp_var);
                    let cmask = self.b.const_u32(mask);
                    let idx = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[sp, cmask]);
                    let elem_ptr = self.b.access_chain(self.p_fn_u32, stk, &[idx]);
                    self.b.store(elem_ptr, c_tgt);
                    let c1 = self.b.const_u32(1);
                    let sp1 = self.b.emit_res(OP_I_ADD, self.t_u32, &[sp, c1]);
                    self.b.store(sp_var, sp1);
                }
                false
            }
            OpKind::Sync | OpKind::Brk | OpKind::Cont => {
                let (stk_opt, sp_opt) = match inst.kind {
                    OpKind::Sync => (self.ssy_stack_var, self.ssy_sp_var),
                    OpKind::Brk => (self.pbk_stack_var, self.pbk_sp_var),
                    _ => (self.pcnt_stack_var, self.pcnt_sp_var),
                };
                let do_pop = |em: &mut Self| {
                    if let (Some(stk), Some(sp_var)) = (stk_opt, sp_opt) {
                        let sp = em.b.load(em.t_u32, sp_var);
                        let c1 = em.b.const_u32(1);
                        let c0 = em.b.const_u32(0);
                        let has = em.b.emit_res(OP_U_GREATER_THAN, em.t_bool, &[sp, c0]);
                        let spm1 = em.b.emit_res(OP_I_SUB, em.t_u32, &[sp, c1]);
                        let new_sp = em.b.select(em.t_u32, has, spm1, c0);
                        em.b.store(sp_var, new_sp);
                        let mask7 = em.b.const_u32(7);
                        let idx = em.b.emit_res(OP_BITWISE_AND, em.t_u32, &[new_sp, mask7]);
                        let elem_ptr = em.b.access_chain(em.p_fn_u32, stk, &[idx]);
                        let tgt = em.b.load(em.t_u32, elem_ptr);
                        let ft_c = em.b.const_u32(fallthrough.unwrap_or(0));
                        let pc = em.b.select(em.t_u32, has, tgt, ft_c);
                        em.b.store(em.pc_var, pc);
                    } else {
                        let ft_c = em.b.const_u32(fallthrough.unwrap_or(0));
                        em.b.store(em.pc_var, ft_c);
                    }
                };
                if inst.is_unconditional() && inst.ccc() == 15 {
                    do_pop(self);
                } else {
                    let cond = self.eval_guard_and_cc(inst);
                    let then_l = self.b.alloc_id();
                    let else_l = self.b.alloc_id();
                    let merge_l = self.b.alloc_id();
                    self.b.selection_merge(merge_l);
                    self.b.branch_cond(cond, then_l, else_l);
                    self.b.label(then_l);
                    do_pop(self);
                    self.b.branch(merge_l);
                    self.b.label(else_l);
                    let c_ft = self.b.const_u32(fallthrough.unwrap_or(0));
                    self.b.store(self.pc_var, c_ft);
                    self.b.branch(merge_l);
                    self.b.label(merge_l);
                }
                self.b.branch(cont);
                true
            }
            _ => false,
        }
    }

    // ---- Register & Predicate helpers ----

    fn next_reg_u32(&mut self, r: &mut u8) -> u32 {
        let v = self.read_gpr_u32(*r);
        if *r < RZ {
            *r = r.saturating_add(1);
        }
        v
    }

    fn next_reg_f32(&mut self, r: &mut u8) -> u32 {
        let u = self.next_reg_u32(r);
        self.b.bitcast(self.t_f32, u)
    }

    fn next_reg_i32(&mut self, r: &mut u8) -> u32 {
        let u = self.next_reg_u32(r);
        self.b.bitcast(self.t_i32, u)
    }

    fn flush_ssa(&mut self) {
        for r in 0..256 {
            if self.gpr_dirty[r] {
                if let Some(var) = self.gpr_vars[r] {
                    let val = if let Some(u) = self.gpr_ssa[r].u32_id {
                        u
                    } else if let Some(f) = self.gpr_ssa[r].f32_id {
                        let u = self.b.bitcast(self.t_u32, f);
                        self.gpr_ssa[r].u32_id = Some(u);
                        u
                    } else if let Some(i) = self.gpr_ssa[r].i32_id {
                        let u = self.b.bitcast(self.t_u32, i);
                        self.gpr_ssa[r].u32_id = Some(u);
                        u
                    } else {
                        self.gpr_dirty[r] = false;
                        continue;
                    };
                    self.b.store(var, val);
                }
                self.gpr_dirty[r] = false;
            }
        }
        for p in 0..7 {
            if self.pred_dirty[p] {
                if let (Some(var), Some(val)) = (self.pred_vars[p], self.pred_ssa[p]) {
                    self.b.store(var, val);
                }
                self.pred_dirty[p] = false;
            }
        }
    }

    fn clear_ssa_no_flush(&mut self) {
        self.gpr_ssa = [GprSsa::default(); 256];
        self.gpr_dirty = [false; 256];
        self.pred_ssa = [None; 7];
        self.pred_dirty = [false; 7];
    }

    fn flush_and_clear_ssa(&mut self) {
        self.flush_ssa();
        self.clear_ssa_no_flush();
    }

    fn read_gpr_u32(&mut self, r: u8) -> u32 {
        if r == RZ {
            return self.b.const_u32(0);
        }
        if self.ssa_cache_on {
            let entry = self.gpr_ssa[r as usize];
            if let Some(u) = entry.u32_id {
                return u;
            }
            if let Some(f) = entry.f32_id {
                let u = self.b.bitcast(self.t_u32, f);
                self.gpr_ssa[r as usize].u32_id = Some(u);
                return u;
            }
            if let Some(i) = entry.i32_id {
                let u = self.b.bitcast(self.t_u32, i);
                self.gpr_ssa[r as usize].u32_id = Some(u);
                return u;
            }
            if let Some(v) = self.gpr_vars[r as usize] {
                let val = self.b.load(self.t_u32, v);
                self.gpr_ssa[r as usize].u32_id = Some(val);
                return val;
            }
            return self.b.const_u32(0);
        }
        if let Some(v) = self.gpr_vars[r as usize] {
            self.b.load(self.t_u32, v)
        } else {
            self.b.const_u32(0)
        }
    }

    fn read_gpr_i32(&mut self, r: u8) -> u32 {
        if r == RZ {
            return self.b.const_i32(0);
        }
        if self.ssa_cache_on {
            if let Some(i) = self.gpr_ssa[r as usize].i32_id {
                return i;
            }
            let u = self.read_gpr_u32(r);
            let i = self.b.bitcast(self.t_i32, u);
            self.gpr_ssa[r as usize].i32_id = Some(i);
            return i;
        }
        let u = self.read_gpr_u32(r);
        self.b.bitcast(self.t_i32, u)
    }

    fn read_gpr_f32(&mut self, r: u8) -> u32 {
        if r == RZ {
            return self.b.const_f32(0.0);
        }
        if self.ssa_cache_on {
            if let Some(f) = self.gpr_ssa[r as usize].f32_id {
                return f;
            }
            let u = self.read_gpr_u32(r);
            let f = self.b.bitcast(self.t_f32, u);
            self.gpr_ssa[r as usize].f32_id = Some(f);
            return f;
        }
        let u = self.read_gpr_u32(r);
        self.b.bitcast(self.t_f32, u)
    }

    fn invalidate_quad_shfl(&mut self, r: u8) {
        if self.job.stage == Stage::Fragment && (r as usize) < 256 {
            self.quad_shfl_src[r as usize] = None;
            for entry in self.quad_shfl_src.iter_mut() {
                if let Some((src, _)) = *entry {
                    if src == r {
                        *entry = None;
                    }
                }
            }
        }
    }

    fn write_gpr_u32(&mut self, inst: &DecodedInst, r: u8, val: u32) {
        if r == RZ {
            return;
        }
        self.invalidate_quad_shfl(r);
        let Some(var) = self.gpr_vars[r as usize] else {
            return;
        };
        if self.ssa_cache_on {
            let final_val = if inst.is_unconditional() {
                val
            } else {
                let guard = self.read_pred(inst.pred, inst.pred_inv);
                let old = self.read_gpr_u32(r);
                self.b.select(self.t_u32, guard, val, old)
            };
            self.gpr_ssa[r as usize] = GprSsa {
                u32_id: Some(final_val),
                f32_id: None,
                i32_id: None,
            };
            self.gpr_dirty[r as usize] = true;
        } else if inst.is_unconditional() {
            self.b.store(var, val);
        } else {
            let guard = self.read_pred(inst.pred, inst.pred_inv);
            let old = self.b.load(self.t_u32, var);
            let sel = self.b.select(self.t_u32, guard, val, old);
            self.b.store(var, sel);
        }
    }

    fn write_gpr_u32_uncond(&mut self, r: u8, val: u32) {
        if r == RZ {
            return;
        }
        self.invalidate_quad_shfl(r);
        if let Some(var) = self.gpr_vars[r as usize] {
            if self.ssa_cache_on {
                self.gpr_ssa[r as usize] = GprSsa {
                    u32_id: Some(val),
                    f32_id: None,
                    i32_id: None,
                };
                self.gpr_dirty[r as usize] = true;
            } else {
                self.b.store(var, val);
            }
        }
    }

    fn write_gpr_f32(&mut self, inst: &DecodedInst, r: u8, val_f: u32) {
        if r == RZ {
            return;
        }
        self.invalidate_quad_shfl(r);
        let Some(var) = self.gpr_vars[r as usize] else {
            return;
        };
        if self.ssa_cache_on {
            let final_f = if inst.is_unconditional() {
                val_f
            } else {
                let guard = self.read_pred(inst.pred, inst.pred_inv);
                let old_f = self.read_gpr_f32(r);
                self.b.select(self.t_f32, guard, val_f, old_f)
            };
            self.gpr_ssa[r as usize] = GprSsa {
                u32_id: None,
                f32_id: Some(final_f),
                i32_id: None,
            };
            self.gpr_dirty[r as usize] = true;
        } else {
            let u = self.b.bitcast(self.t_u32, val_f);
            if inst.is_unconditional() {
                self.b.store(var, u);
            } else {
                let guard = self.read_pred(inst.pred, inst.pred_inv);
                let old = self.b.load(self.t_u32, var);
                let sel = self.b.select(self.t_u32, guard, u, old);
                self.b.store(var, sel);
            }
        }
    }

    fn read_pred(&mut self, p: u8, inv: bool) -> u32 {
        let base = if p >= PT {
            self.b.const_bool(true)
        } else if self.ssa_cache_on {
            if let Some(cached) = self.pred_ssa[p as usize] {
                cached
            } else if let Some(var) = self.pred_vars[p as usize] {
                let v = self.b.load(self.t_bool, var);
                self.pred_ssa[p as usize] = Some(v);
                v
            } else {
                self.b.const_bool(false)
            }
        } else if let Some(var) = self.pred_vars[p as usize] {
            self.b.load(self.t_bool, var)
        } else {
            self.b.const_bool(false)
        };
        if inv {
            self.b.emit_res(OP_LOGICAL_NOT, self.t_bool, &[base])
        } else {
            base
        }
    }

    fn write_pred(&mut self, inst: &DecodedInst, p: u8, val: u32) {
        if p >= PT {
            return;
        }
        let Some(var) = self.pred_vars[p as usize] else {
            return;
        };
        if self.ssa_cache_on {
            let final_val = if inst.is_unconditional() {
                val
            } else {
                let guard = self.read_pred(inst.pred, inst.pred_inv);
                let old = self.read_pred(p, false);
                self.b.select(self.t_bool, guard, val, old)
            };
            self.pred_ssa[p as usize] = Some(final_val);
            self.pred_dirty[p as usize] = true;
        } else if inst.is_unconditional() {
            self.b.store(var, val);
        } else {
            let guard = self.read_pred(inst.pred, inst.pred_inv);
            let old = self.b.load(self.t_bool, var);
            let sel = self.b.select(self.t_bool, guard, val, old);
            self.b.store(var, sel);
        }
    }

    fn eval_guard_and_cc(&mut self, inst: &DecodedInst) -> u32 {
        let g = self.read_pred(inst.pred, inst.pred_inv);
        let ccc = inst.ccc();
        if ccc == 15 {
            return g;
        }
        let cc_cond = self.eval_ccc(ccc);
        if inst.is_unconditional() {
            cc_cond
        } else {
            self.b.emit_res(OP_LOGICAL_AND, self.t_bool, &[g, cc_cond])
        }
    }

    fn eval_ccc(&mut self, ccc: u32) -> u32 {
        let z = self.cc_z.map(|v| self.b.load(self.t_bool, v)).unwrap_or_else(|| self.b.const_bool(false));
        let s = self.cc_s.map(|v| self.b.load(self.t_bool, v)).unwrap_or_else(|| self.b.const_bool(false));
        let c = self.cc_c.map(|v| self.b.load(self.t_bool, v)).unwrap_or_else(|| self.b.const_bool(false));
        let o = self.cc_o.map(|v| self.b.load(self.t_bool, v)).unwrap_or_else(|| self.b.const_bool(false));
        let not_z = self.b.emit_res(OP_LOGICAL_NOT, self.t_bool, &[z]);
        let no = self.b.emit_res(OP_LOGICAL_NOT, self.t_bool, &[o]);
        let s_and_no = self.b.emit_res(OP_LOGICAL_AND, self.t_bool, &[s, no]);
        let ns = self.b.emit_res(OP_LOGICAL_NOT, self.t_bool, &[s]);
        let ns_and_o = self.b.emit_res(OP_LOGICAL_AND, self.t_bool, &[ns, o]);
        let s_ne_o = self.b.emit_res(OP_LOGICAL_OR, self.t_bool, &[s_and_no, ns_and_o]);
        let s_eq_o = self.b.emit_res(OP_LOGICAL_NOT, self.t_bool, &[s_ne_o]);
        match ccc {
            0 => self.b.const_bool(false),
            1 => s_ne_o, // LT
            2 => z,      // EQ
            3 => self.b.emit_res(OP_LOGICAL_OR, self.t_bool, &[z, s_ne_o]), // LE
            4 => self.b.emit_res(OP_LOGICAL_AND, self.t_bool, &[not_z, s_eq_o]), // GT
            5 => not_z,  // NE
            6 => s_eq_o, // GE
            15 => self.b.const_bool(true),
            17 => self.b.emit_res(OP_LOGICAL_NOT, self.t_bool, &[c]), // LO
            22 => c, // HS
            _ => self.b.const_bool(true),
        }
    }

    fn load_cbuf_draw_param_i32(&mut self, slot: u32, word_off: u32) -> Option<u32> {
        if self.job.stage == Stage::Vertex && slot == 0 {
            let var = match word_off {
                0x190 => self.var_base_vertex,
                0x191 => self.var_base_instance,
                0x192 => self.var_draw_index,
                _ => None,
            };
            if let Some(v) = var {
                return Some(self.b.load(self.t_i32, v));
            }
        }
        None
    }

    fn load_cbuf_f32(&mut self, slot: u32, word_off: u32) -> u32 {
        let u = self.load_cbuf_u32(slot, word_off);
        self.b.bitcast(self.t_f32, u)
    }

    fn load_cbuf_u32(&mut self, slot: u32, word_off: u32) -> u32 {
        if let Some(dp) = self.load_cbuf_draw_param_i32(slot, word_off) {
            return self.b.bitcast(self.t_u32, dp);
        }
        let Some(&var) = self.cbuf_vars.get(&slot) else {
            return self.b.const_u32(0);
        };
        let c0 = self.b.const_i32(0);
        let vec_idx = self.b.const_i32(((word_off >> 2) & 4095) as i32);
        let comp = self.b.const_i32((word_off & 3) as i32);
        let ptr_u = self.b.ty_ptr(SC_UNIFORM, self.t_u32);
        let p = self.b.access_chain(ptr_u, var, &[c0, vec_idx, comp]);
        self.b.load(self.t_u32, p)
    }

    fn load_cbuf_dyn_u32(&mut self, slot: u32, word_idx: u32) -> u32 {
        let Some(&var) = self.cbuf_vars.get(&slot) else {
            return self.b.const_u32(0);
        };
        let c0 = self.b.const_i32(0);
        let c2 = self.b.const_u32(2);
        let c3 = self.b.const_u32(3);
        let c4095 = self.b.const_u32(4095);
        let c4096 = self.b.const_u32(4096);
        let v_raw = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[word_idx, c2]);
        let in_bounds = self.b.emit_res(OP_U_LESS_THAN, self.t_bool, &[v_raw, c4096]);
        let vec_idx = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[v_raw, c4095]);
        let comp = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[word_idx, c3]);
        let ptr_v4 = self.b.ty_ptr(SC_UNIFORM, self.t_v4u);
        let p = self.b.access_chain(ptr_v4, var, &[c0, vec_idx]);
        let v4 = self.b.load(self.t_v4u, p);
        let val = self.b.emit_res(OP_VECTOR_EXTRACT_DYNAMIC, self.t_u32, &[v4, comp]);
        let cz = self.b.const_u32(0);
        self.b.select(self.t_u32, in_bounds, val, cz)
    }

    fn read_gpr_f64(&mut self, r: u8) -> u32 {
        let lo = self.read_gpr_u32(r);
        if self.job.softfloat64 {
            return self.b.bitcast(self.t_f32, lo);
        }
        let hi = if r == RZ || r >= 254 { self.b.const_u32(0) } else { self.read_gpr_u32(r + 1) };
        let t_v2u = self.b.ty_vec(self.t_u32, 2);
        let t_f64 = self.b.ty_f64();
        let pair = self.b.emit_res(OP_COMPOSITE_CONSTRUCT, t_v2u, &[lo, hi]);
        self.b.glsl(t_f64, GLSL_PACK_DOUBLE_2X32, &[pair])
    }

    fn write_gpr_f64(&mut self, inst: &DecodedInst, r: u8, val: u32) {
        if r == RZ {
            return;
        }
        if self.job.softfloat64 {
            self.write_gpr_f32(inst, r, val);
            return;
        }
        let t_v2u = self.b.ty_vec(self.t_u32, 2);
        let pair = self.b.glsl(t_v2u, GLSL_UNPACK_DOUBLE_2X32, &[val]);
        let lo = self.b.emit_res(OP_COMPOSITE_EXTRACT, self.t_u32, &[pair, 0]);
        let hi = self.b.emit_res(OP_COMPOSITE_EXTRACT, self.t_u32, &[pair, 1]);
        self.write_gpr_u32(inst, r, lo);
        if r < 254 {
            self.write_gpr_u32(inst, r + 1, hi);
        }
    }

    fn apply_dmod(&mut self, mut v: u32, abs: bool, neg: bool) -> u32 {
        let ty = if self.job.softfloat64 { self.t_f32 } else { self.b.ty_f64() };
        if abs {
            v = self.b.glsl(ty, GLSL_F_ABS, &[v]);
        }
        if neg {
            v = self.b.emit_res(OP_F_NEGATE, ty, &[v]);
        }
        v
    }

    fn read_double_src_b(&mut self, inst: &DecodedInst) -> u32 {
        match inst.kind {
            OpKind::DaddR | OpKind::DmulR | OpKind::DfmaR | OpKind::DmnmxR | OpKind::DsetpR => {
                self.read_gpr_f64(inst.rb())
            }
            OpKind::DaddC | OpKind::DmulC | OpKind::DfmaC | OpKind::DmnmxC | OpKind::DsetpC | OpKind::DfmaRc => {
                let slot = inst.cb_slot();
                let off = inst.cb_word_off();
                let lo = self.load_cbuf_u32(slot, off);
                if self.job.softfloat64 {
                    self.b.bitcast(self.t_f32, lo)
                } else {
                    let hi = self.load_cbuf_u32(slot, off + 1);
                    let t_v2u = self.b.ty_vec(self.t_u32, 2);
                    let t_f64 = self.b.ty_f64();
                    let pair = self.b.emit_res(OP_COMPOSITE_CONSTRUCT, t_v2u, &[lo, hi]);
                    self.b.glsl(t_f64, GLSL_PACK_DOUBLE_2X32, &[pair])
                }
            }
            _ => {
                // Immediate 20-bit double (high 20 bits of 64-bit IEEE-754 double)
                let hi = self.b.const_u32(inst.imm20_float_bits());
                let lo = self.b.const_u32(0);
                if self.job.softfloat64 {
                    self.b.const_f32(f64::from_bits((inst.imm20_float_bits() as u64) << 32) as f32)
                } else {
                    let t_v2u = self.b.ty_vec(self.t_u32, 2);
                    let t_f64 = self.b.ty_f64();
                    let pair = self.b.emit_res(OP_COMPOSITE_CONSTRUCT, t_v2u, &[lo, hi]);
                    self.b.glsl(t_f64, GLSL_PACK_DOUBLE_2X32, &[pair])
                }
            }
        }
    }

    fn apply_fmod(&mut self, mut v: u32, abs: bool, neg: bool) -> u32 {
        if abs {
            v = self.b.glsl(self.t_f32, GLSL_F_ABS, &[v]);
        }
        if neg {
            v = self.b.emit_res(OP_F_NEGATE, self.t_f32, &[v]);
        }
        v
    }

    fn apply_fsat(&mut self, v: u32, sat: bool) -> u32 {
        if !sat {
            return v;
        }
        let f0 = self.b.const_f32(0.0);
        let f1 = self.b.const_f32(1.0);
        self.b.glsl(self.t_f32, GLSL_N_CLAMP, &[v, f0, f1])
    }

    fn combine_bool_op(&mut self, op: u32, a: u32, b: u32) -> u32 {
        if let Some(bv) = self.b.const_bool_value(b) {
            return match (op & 3, bv) {
                (0, true) => a,
                (0, false) => self.b.const_bool(false),
                (1, true) => self.b.const_bool(true),
                (1, false) => a,
                (2, true) => self.b.emit_res(OP_LOGICAL_NOT, self.t_bool, &[a]),
                (2, false) => a,
                _ => a,
            };
        }
        match op & 3 {
            0 => self.b.emit_res(OP_LOGICAL_AND, self.t_bool, &[a, b]),
            1 => self.b.emit_res(OP_LOGICAL_OR, self.t_bool, &[a, b]),
            2 => self.b.emit_res(OP_LOGICAL_NOT_EQUAL, self.t_bool, &[a, b]),
            _ => a,
        }
    }

    fn eval_fcomp(&mut self, fcomp: u32, a: u32, b: u32) -> u32 {
        match fcomp & 0xf {
            0 => self.b.const_bool(false),
            1 => self.b.emit_res(OP_F_ORD_LESS_THAN, self.t_bool, &[a, b]),
            2 => self.b.emit_res(OP_F_ORD_EQUAL, self.t_bool, &[a, b]),
            3 => self.b.emit_res(OP_F_ORD_LESS_THAN_EQUAL, self.t_bool, &[a, b]),
            4 => self.b.emit_res(OP_F_ORD_GREATER_THAN, self.t_bool, &[a, b]),
            5 => self.b.emit_res(OP_F_ORD_NOT_EQUAL, self.t_bool, &[a, b]),
            6 => self.b.emit_res(OP_F_ORD_GREATER_THAN_EQUAL, self.t_bool, &[a, b]),
            7 => {
                let na = self.b.emit_res(OP_IS_NAN, self.t_bool, &[a]);
                let nb = self.b.emit_res(OP_IS_NAN, self.t_bool, &[b]);
                let any = self.b.emit_res(OP_LOGICAL_OR, self.t_bool, &[na, nb]);
                self.b.emit_res(OP_LOGICAL_NOT, self.t_bool, &[any])
            }
            8 => {
                let na = self.b.emit_res(OP_IS_NAN, self.t_bool, &[a]);
                let nb = self.b.emit_res(OP_IS_NAN, self.t_bool, &[b]);
                self.b.emit_res(OP_LOGICAL_OR, self.t_bool, &[na, nb])
            }
            9 => self.b.emit_res(OP_F_UNORD_LESS_THAN, self.t_bool, &[a, b]),
            10 => self.b.emit_res(OP_F_UNORD_EQUAL, self.t_bool, &[a, b]),
            11 => self.b.emit_res(OP_F_UNORD_LESS_THAN_EQUAL, self.t_bool, &[a, b]),
            12 => self.b.emit_res(OP_F_UNORD_GREATER_THAN, self.t_bool, &[a, b]),
            13 => self.b.emit_res(OP_F_UNORD_NOT_EQUAL, self.t_bool, &[a, b]),
            14 => self.b.emit_res(OP_F_UNORD_GREATER_THAN_EQUAL, self.t_bool, &[a, b]),
            _ => self.b.const_bool(true),
        }
    }

    fn eval_icomp(&mut self, icomp: u32, signed: bool, a: u32, b: u32) -> u32 {
        match icomp & 7 {
            0 => self.b.const_bool(false),
            1 => self.b.emit_res(if signed { OP_S_LESS_THAN } else { OP_U_LESS_THAN }, self.t_bool, &[a, b]),
            2 => self.b.emit_res(OP_I_EQUAL, self.t_bool, &[a, b]),
            3 => self.b.emit_res(if signed { OP_S_LESS_THAN_EQUAL } else { OP_U_LESS_THAN_EQUAL }, self.t_bool, &[a, b]),
            4 => self.b.emit_res(if signed { OP_S_GREATER_THAN } else { OP_U_GREATER_THAN }, self.t_bool, &[a, b]),
            5 => self.b.emit_res(OP_I_NOT_EQUAL, self.t_bool, &[a, b]),
            6 => self.b.emit_res(if signed { OP_S_GREATER_THAN_EQUAL } else { OP_U_GREATER_THAN_EQUAL }, self.t_bool, &[a, b]),
            _ => self.b.const_bool(true),
        }
    }

    fn eval_icomp_ext(&mut self, icomp: u32, signed: bool, extended: bool, a: u32, b: u32) -> u32 {
        let (aa, bb) = if signed {
            (self.b.bitcast(self.t_i32, a), self.b.bitcast(self.t_i32, b))
        } else {
            (a, b)
        };
        if !extended {
            return self.eval_icomp(icomp, signed, aa, bb);
        }
        let zf = self.cc_z.map(|v| self.b.load(self.t_bool, v)).unwrap_or_else(|| self.b.const_bool(false));
        let cf = self.cc_c.map(|v| self.b.load(self.t_bool, v)).unwrap_or_else(|| self.b.const_bool(false));
        let eq = self.b.emit_res(OP_I_EQUAL, self.t_bool, &[a, b]);
        match icomp & 7 {
            0 => self.b.const_bool(false),
            7 => self.b.const_bool(true),
            2 => self.b.emit_res(OP_LOGICAL_AND, self.t_bool, &[eq, zf]),
            5 => {
                let ne = self.b.emit_res(OP_I_NOT_EQUAL, self.t_bool, &[a, b]);
                let nz = self.b.emit_res(OP_LOGICAL_NOT, self.t_bool, &[zf]);
                self.b.emit_res(OP_LOGICAL_OR, self.t_bool, &[ne, nz])
            }
            1 => {
                let not_c = self.b.emit_res(OP_LOGICAL_NOT, self.t_bool, &[cf]);
                let prev = self.b.emit_res(OP_LOGICAL_AND, self.t_bool, &[eq, not_c]);
                let lt = self.b.emit_res(if signed { OP_S_LESS_THAN } else { OP_U_LESS_THAN }, self.t_bool, &[aa, bb]);
                self.b.emit_res(OP_LOGICAL_OR, self.t_bool, &[lt, prev])
            }
            3 => {
                let not_c = self.b.emit_res(OP_LOGICAL_NOT, self.t_bool, &[cf]);
                let z_or_nc = self.b.emit_res(OP_LOGICAL_OR, self.t_bool, &[zf, not_c]);
                let prev = self.b.emit_res(OP_LOGICAL_AND, self.t_bool, &[eq, z_or_nc]);
                let lt = self.b.emit_res(if signed { OP_S_LESS_THAN } else { OP_U_LESS_THAN }, self.t_bool, &[aa, bb]);
                self.b.emit_res(OP_LOGICAL_OR, self.t_bool, &[lt, prev])
            }
            4 => {
                let nz = self.b.emit_res(OP_LOGICAL_NOT, self.t_bool, &[zf]);
                let nz_c = self.b.emit_res(OP_LOGICAL_AND, self.t_bool, &[nz, cf]);
                let prev = self.b.emit_res(OP_LOGICAL_AND, self.t_bool, &[eq, nz_c]);
                let gt = self.b.emit_res(if signed { OP_S_GREATER_THAN } else { OP_U_GREATER_THAN }, self.t_bool, &[aa, bb]);
                self.b.emit_res(OP_LOGICAL_OR, self.t_bool, &[gt, prev])
            }
            6 => {
                let prev = self.b.emit_res(OP_LOGICAL_AND, self.t_bool, &[eq, cf]);
                let gt = self.b.emit_res(if signed { OP_S_GREATER_THAN } else { OP_U_GREATER_THAN }, self.t_bool, &[aa, bb]);
                self.b.emit_res(OP_LOGICAL_OR, self.t_bool, &[gt, prev])
            }
            _ => self.b.const_bool(true),
        }
    }

    fn set_iadd_cc(&mut self, inst: &DecodedInst, res: u32, a: u32, b: u32, write_cc: bool, extended: bool) {
        if !write_cc || !self.res.uses_cc {
            return;
        }
        let carry = if extended {
            let lt = self.b.emit_res(OP_U_LESS_THAN, self.t_bool, &[res, a]);
            let eq = self.b.emit_res(OP_I_EQUAL, self.t_bool, &[res, a]);
            let old_c = self.cc_c.map(|v| self.b.load(self.t_bool, v)).unwrap_or_else(|| self.b.const_bool(false));
            let eq_and_c = self.b.emit_res(OP_LOGICAL_AND, self.t_bool, &[eq, old_c]);
            self.b.emit_res(OP_LOGICAL_OR, self.t_bool, &[lt, eq_and_c])
        } else {
            self.b.emit_res(OP_U_LESS_THAN, self.t_bool, &[res, a])
        };
        let c0 = self.b.const_u32(0);
        let z = self.b.emit_res(OP_I_EQUAL, self.t_bool, &[res, c0]);
        let res_i = self.b.bitcast(self.t_i32, res);
        let i0 = self.b.const_i32(0);
        let s = self.b.emit_res(OP_S_LESS_THAN, self.t_bool, &[res_i, i0]);
        let _ = b;
        self.store_cc_flag(inst, self.cc_c, carry);
        self.store_cc_flag(inst, self.cc_z, z);
        self.store_cc_flag(inst, self.cc_s, s);
    }

    fn store_cc_flag(&mut self, inst: &DecodedInst, var: Option<u32>, val: u32) {
        let Some(v) = var else { return; };
        if inst.is_unconditional() {
            self.b.store(v, val);
        } else {
            let g = self.read_pred(inst.pred, inst.pred_inv);
            let old = self.b.load(self.t_bool, v);
            let sel = self.b.select(self.t_bool, g, val, old);
            self.b.store(v, sel);
        }
    }

    /// Wrap side-effecting instruction with internal branches in a structured `if (guard)` when predicated.
    fn with_guard<F: FnOnce(&mut Self)>(&mut self, inst: &DecodedInst, f: F) {
        if inst.is_unconditional() {
            let was_on = self.ssa_cache_on;
            if was_on {
                self.flush_ssa();
                self.ssa_cache_on = false;
            }
            f(self);
            if was_on {
                self.clear_ssa_no_flush();
                self.ssa_cache_on = true;
            }
        } else {
            let guard = self.read_pred(inst.pred, inst.pred_inv);
            let was_on = self.ssa_cache_on;
            if was_on {
                self.flush_ssa();
                self.ssa_cache_on = false;
            }
            let then_l = self.b.alloc_id();
            let merge_l = self.b.alloc_id();
            self.b.selection_merge(merge_l);
            self.b.branch_cond(guard, then_l, merge_l);
            self.b.label(then_l);
            f(self);
            self.b.branch(merge_l);
            self.b.label(merge_l);
            if was_on {
                self.clear_ssa_no_flush();
                self.ssa_cache_on = true;
            }
        }
    }

    /// Wrap straight-line (branch-free) side-effecting instruction in `if (guard)` only when predicated.
    /// Keeps the per-block SSA cache hot when unconditional.
    fn with_guard_linear<F: FnOnce(&mut Self)>(&mut self, inst: &DecodedInst, f: F) {
        if inst.is_unconditional() {
            f(self);
        } else {
            self.with_guard(inst, f);
        }
    }

    // ---- Instruction Dispatcher ----

    fn emit_inst(&mut self, inst: &DecodedInst) {
        match inst.kind {
            OpKind::Nop | OpKind::Depbar | OpKind::Unknown => {}
            OpKind::Membar => {
                let scope = self.b.const_u32(SCOPE_DEVICE);
                let sem = self.b.const_u32(SEM_ACQ_REL | SEM_UNIFORM | SEM_WORKGROUP | SEM_IMAGE);
                self.b.emit(OP_MEMORY_BARRIER, &[scope, sem]);
            }
            OpKind::Bar => {
                let exec = self.b.const_u32(SCOPE_WORKGROUP);
                let mem = self.b.const_u32(SCOPE_WORKGROUP);
                let sem = self.b.const_u32(SEM_ACQ_REL | SEM_WORKGROUP);
                self.b.emit(OP_CONTROL_BARRIER, &[exec, mem, sem]);
            }
            OpKind::Kil => {
                if self.job.stage == Stage::Fragment {
                    let cond = self.eval_guard_and_cc(inst);
                    self.flush_and_clear_ssa();
                    let then_l = self.b.alloc_id();
                    let merge_l = self.b.alloc_id();
                    self.b.selection_merge(merge_l);
                    self.b.branch_cond(cond, then_l, merge_l);
                    self.b.label(then_l);
                    if self.job.mkw_mode {
                        self.b.emit(OP_DEMOTE_TO_HELPER_INVOCATION, &[]);
                        self.b.branch(merge_l);
                    } else {
                        self.b.emit(OP_KILL, &[]);
                    }
                    self.b.label(merge_l);
                }
            }
            // ---- Move & Select ----
            OpKind::MovR => {
                let v = self.read_gpr_u32(inst.rb());
                self.write_gpr_u32(inst, inst.rd(), v);
            }
            OpKind::MovI => {
                let v = self.b.const_u32(inst.imm20_raw());
                self.write_gpr_u32(inst, inst.rd(), v);
            }
            OpKind::MovC => {
                let v = self.load_cbuf_u32(inst.cb_slot(), inst.cb_word_off());
                self.write_gpr_u32(inst, inst.rd(), v);
            }
            OpKind::Mov32i => {
                let v = self.b.const_u32(inst.imm32());
                self.write_gpr_u32(inst, inst.rd(), v);
            }
            OpKind::SelR | OpKind::SelI | OpKind::SelC => {
                let a = self.read_gpr_u32(inst.ra());
                let b = match inst.kind {
                    OpKind::SelR => self.read_gpr_u32(inst.rb()),
                    OpKind::SelI => self.b.const_u32(inst.imm20_signed() as u32),
                    _ => self.load_cbuf_u32(inst.cb_slot(), inst.cb_word_off()),
                };
                let p = self.read_pred(((inst.raw >> 39) & 7) as u8, ((inst.raw >> 42) & 1) != 0);
                let res = self.b.select(self.t_u32, p, a, b);
                self.write_gpr_u32(inst, inst.rd(), res);
            }

            // ---- Float ALU ----
            OpKind::FaddR | OpKind::FaddI | OpKind::FaddC => {
                let a_raw = self.read_gpr_f32(inst.ra());
                let a = self.apply_fmod(a_raw, ((inst.raw >> 46) & 1) != 0, ((inst.raw >> 48) & 1) != 0);
                let b_raw = match inst.kind {
                    OpKind::FaddR => self.read_gpr_f32(inst.rb()),
                    OpKind::FaddI => self.b.const_f32_bits(inst.imm20_float_bits()),
                    _ => self.load_cbuf_f32(inst.cb_slot(), inst.cb_word_off()),
                };
                let b = self.apply_fmod(b_raw, ((inst.raw >> 49) & 1) != 0, ((inst.raw >> 45) & 1) != 0);
                let sum = self.b.emit_res(OP_F_ADD, self.t_f32, &[a, b]);
                let sat = self.apply_fsat(sum, ((inst.raw >> 50) & 1) != 0);
                self.write_gpr_f32(inst, inst.rd(), sat);
            }
            OpKind::Fadd32i => {
                let a_raw = self.read_gpr_f32(inst.ra());
                let a = self.apply_fmod(a_raw, ((inst.raw >> 54) & 1) != 0, ((inst.raw >> 56) & 1) != 0);
                let b_raw = self.b.const_f32_bits(inst.imm32());
                let b = self.apply_fmod(b_raw, ((inst.raw >> 57) & 1) != 0, ((inst.raw >> 53) & 1) != 0);
                let sum = self.b.emit_res(OP_F_ADD, self.t_f32, &[a, b]);
                self.write_gpr_f32(inst, inst.rd(), sum);
            }
            OpKind::FmulR | OpKind::FmulI | OpKind::FmulC => {
                let a_raw = self.read_gpr_f32(inst.ra());
                let a = self.apply_fmod(a_raw, false, ((inst.raw >> 48) & 1) != 0);
                let b = match inst.kind {
                    OpKind::FmulR => self.read_gpr_f32(inst.rb()),
                    OpKind::FmulI => self.b.const_f32_bits(inst.imm20_float_bits()),
                    _ => self.load_cbuf_f32(inst.cb_slot(), inst.cb_word_off()),
                };
                let mut prod = self.b.emit_res(OP_F_MUL, self.t_f32, &[a, b]);
                let scale = ((inst.raw >> 41) & 7) as u32;
                let sfactor = match scale {
                    1 => Some(0.5f32),
                    2 => Some(0.25f32),
                    3 => Some(0.125f32),
                    4 => Some(8.0f32),
                    5 => Some(4.0f32),
                    6 => Some(2.0f32),
                    _ => None,
                };
                if let Some(sf) = sfactor {
                    let csf = self.b.const_f32(sf);
                    prod = self.b.emit_res(OP_F_MUL, self.t_f32, &[prod, csf]);
                }
                let sat = self.apply_fsat(prod, ((inst.raw >> 50) & 1) != 0);
                self.write_gpr_f32(inst, inst.rd(), sat);
            }
            OpKind::Fmul32i => {
                let a = self.read_gpr_f32(inst.ra());
                let b = self.b.const_f32_bits(inst.imm32());
                let prod = self.b.emit_res(OP_F_MUL, self.t_f32, &[a, b]);
                let sat = self.apply_fsat(prod, ((inst.raw >> 55) & 1) != 0);
                self.write_gpr_f32(inst, inst.rd(), sat);
            }
            OpKind::FfmaR | OpKind::FfmaI | OpKind::FfmaC | OpKind::FfmaRc | OpKind::Ffma32i => {
                let (neg_a, neg_c, sat) = if inst.kind == OpKind::Ffma32i {
                    (((inst.raw >> 56) & 1) != 0, ((inst.raw >> 57) & 1) != 0, ((inst.raw >> 55) & 1) != 0)
                } else {
                    (((inst.raw >> 48) & 1) != 0, ((inst.raw >> 49) & 1) != 0, ((inst.raw >> 50) & 1) != 0)
                };
                let a_raw = self.read_gpr_f32(inst.ra());
                let a = self.apply_fmod(a_raw, false, neg_a);
                let (b, c_raw) = match inst.kind {
                    OpKind::FfmaR => (self.read_gpr_f32(inst.rb()), self.read_gpr_f32(inst.rc())),
                    OpKind::FfmaI => (self.b.const_f32_bits(inst.imm20_float_bits()), self.read_gpr_f32(inst.rc())),
                    OpKind::FfmaC => (self.load_cbuf_f32(inst.cb_slot(), inst.cb_word_off()), self.read_gpr_f32(inst.rc())),
                    OpKind::FfmaRc => (self.read_gpr_f32(inst.rc()), self.load_cbuf_f32(inst.cb_slot(), inst.cb_word_off())),
                    _ => (self.b.const_f32_bits(inst.imm32()), self.read_gpr_f32(inst.rd())),
                };
                let c = self.apply_fmod(c_raw, false, neg_c);
                let fma = self.b.glsl(self.t_f32, GLSL_FMA, &[a, b, c]);
                let res = self.apply_fsat(fma, sat);
                self.write_gpr_f32(inst, inst.rd(), res);
            }
            OpKind::FmnmxR | OpKind::FmnmxI | OpKind::FmnmxC => {
                let a_raw = self.read_gpr_f32(inst.ra());
                let a = self.apply_fmod(a_raw, ((inst.raw >> 46) & 1) != 0, ((inst.raw >> 48) & 1) != 0);
                let b_raw = match inst.kind {
                    OpKind::FmnmxR => self.read_gpr_f32(inst.rb()),
                    OpKind::FmnmxI => self.b.const_f32_bits(inst.imm20_float_bits()),
                    _ => self.load_cbuf_f32(inst.cb_slot(), inst.cb_word_off()),
                };
                let b = self.apply_fmod(b_raw, ((inst.raw >> 49) & 1) != 0, ((inst.raw >> 45) & 1) != 0);
                let p_reg = ((inst.raw >> 39) & 7) as u8;
                let p_inv = ((inst.raw >> 42) & 1) != 0;
                // Maxwell FMNMX: when predicate is TRUE -> MIN, FALSE -> MAX
                let res = if p_reg >= PT {
                    if !p_inv {
                        self.b.glsl(self.t_f32, GLSL_N_MIN, &[a, b])
                    } else {
                        self.b.glsl(self.t_f32, GLSL_N_MAX, &[a, b])
                    }
                } else {
                    let p = self.read_pred(p_reg, p_inv);
                    let vmin = self.b.glsl(self.t_f32, GLSL_N_MIN, &[a, b]);
                    let vmax = self.b.glsl(self.t_f32, GLSL_N_MAX, &[a, b]);
                    self.b.select(self.t_f32, p, vmin, vmax)
                };
                self.write_gpr_f32(inst, inst.rd(), res);
            }
            OpKind::FsetR | OpKind::FsetI | OpKind::FsetC => {
                let a_raw = self.read_gpr_f32(inst.ra());
                let a = self.apply_fmod(a_raw, ((inst.raw >> 54) & 1) != 0, ((inst.raw >> 43) & 1) != 0);
                let b_raw = match inst.kind {
                    OpKind::FsetR => self.read_gpr_f32(inst.rb()),
                    OpKind::FsetI => self.b.const_f32_bits(inst.imm20_float_bits()),
                    _ => self.load_cbuf_f32(inst.cb_slot(), inst.cb_word_off()),
                };
                let b = self.apply_fmod(b_raw, ((inst.raw >> 44) & 1) != 0, ((inst.raw >> 53) & 1) != 0);
                let cmp = self.eval_fcomp(((inst.raw >> 48) & 0xf) as u32, a, b);
                let sp = self.read_pred(((inst.raw >> 39) & 7) as u8, ((inst.raw >> 42) & 1) != 0);
                let cond = self.combine_bool_op(((inst.raw >> 45) & 3) as u32, cmp, sp);
                let bval = ((inst.raw >> 52) & 1) != 0;
                let res = if bval {
                    let t = self.b.const_f32(1.0);
                    let f = self.b.const_f32(0.0);
                    let fv = self.b.select(self.t_f32, cond, t, f);
                    self.b.bitcast(self.t_u32, fv)
                } else {
                    let t = self.b.const_u32(0xffff_ffff);
                    let f = self.b.const_u32(0);
                    self.b.select(self.t_u32, cond, t, f)
                };
                self.write_gpr_u32(inst, inst.rd(), res);
            }
            OpKind::FsetpR | OpKind::FsetpI | OpKind::FsetpC => {
                let a_raw = self.read_gpr_f32(inst.ra());
                let a = self.apply_fmod(a_raw, ((inst.raw >> 7) & 1) != 0, ((inst.raw >> 43) & 1) != 0);
                let b_raw = match inst.kind {
                    OpKind::FsetpR => self.read_gpr_f32(inst.rb()),
                    OpKind::FsetpI => self.b.const_f32_bits(inst.imm20_float_bits()),
                    _ => self.load_cbuf_f32(inst.cb_slot(), inst.cb_word_off()),
                };
                let b = self.apply_fmod(b_raw, ((inst.raw >> 44) & 1) != 0, ((inst.raw >> 6) & 1) != 0);
                let cmp = self.eval_fcomp(((inst.raw >> 48) & 0xf) as u32, a, b);
                let sp = self.read_pred(((inst.raw >> 39) & 7) as u8, ((inst.raw >> 42) & 1) != 0);
                let bop = ((inst.raw >> 45) & 3) as u32;
                let res_t = self.combine_bool_op(bop, cmp, sp);
                let ncmp = self.b.emit_res(OP_LOGICAL_NOT, self.t_bool, &[cmp]);
                let res_f = self.combine_bool_op(bop, ncmp, sp);
                self.write_pred(inst, ((inst.raw >> 3) & 7) as u8, res_t);
                self.write_pred(inst, (inst.raw & 7) as u8, res_f);
            }
            OpKind::Mufu => {
                let a_raw = self.read_gpr_f32(inst.ra());
                let a = self.apply_fmod(a_raw, ((inst.raw >> 46) & 1) != 0, ((inst.raw >> 48) & 1) != 0);
                let op = ((inst.raw >> 20) & 0xf) as u32;
                let f1 = self.b.const_f32(1.0);
                let res = match op {
                    0 => self.b.glsl(self.t_f32, GLSL_COS, &[a]),
                    1 => self.b.glsl(self.t_f32, GLSL_SIN, &[a]),
                    2 => self.b.glsl(self.t_f32, GLSL_EXP2, &[a]),
                    3 => self.b.glsl(self.t_f32, GLSL_LOG2, &[a]),
                    4 | 6 => self.b.emit_res(OP_F_DIV, self.t_f32, &[f1, a]),
                    5 | 7 => self.b.glsl(self.t_f32, GLSL_INV_SQRT, &[a]),
                    8 => self.b.glsl(self.t_f32, GLSL_SQRT, &[a]),
                    _ => a,
                };
                let sat = self.apply_fsat(res, ((inst.raw >> 50) & 1) != 0);
                self.write_gpr_f32(inst, inst.rd(), sat);
            }
            OpKind::RroR | OpKind::RroI | OpKind::RroC => {
                let b = match inst.kind {
                    OpKind::RroR => self.read_gpr_f32(inst.rb()),
                    OpKind::RroI => self.b.const_f32_bits(inst.imm20_float_bits()),
                    _ => self.load_cbuf_f32(inst.cb_slot(), inst.cb_word_off()),
                };
                let v = self.apply_fmod(b, ((inst.raw >> 49) & 1) != 0, ((inst.raw >> 45) & 1) != 0);
                self.write_gpr_f32(inst, inst.rd(), v);
            }
            OpKind::Fswzadd => {
                self.emit_fswzadd(inst);
            }

            // ---- Half-float ALU ----
            OpKind::Hadd2R | OpKind::Hadd2I | OpKind::Hadd2C | OpKind::Hadd232i
            | OpKind::Hmul2R | OpKind::Hmul2I | OpKind::Hmul2C | OpKind::Hmul232i
            | OpKind::Hfma2R | OpKind::Hfma2I | OpKind::Hfma2C | OpKind::Hfma2Rc | OpKind::Hfma232i
            | OpKind::Hset2R | OpKind::Hset2I | OpKind::Hset2C
            | OpKind::Hsetp2R | OpKind::Hsetp2I | OpKind::Hsetp2C => {
                self.emit_half_alu(inst);
            }

            // ---- Double ALU (true FP64 via CAP_FLOAT64, or F32 fallback when softfloat64) ----
            OpKind::DaddR | OpKind::DaddI | OpKind::DaddC => {
                let ty = if self.job.softfloat64 { self.t_f32 } else { self.b.ty_f64() };
                let a_raw = self.read_gpr_f64(inst.ra());
                let a = self.apply_dmod(a_raw, ((inst.raw >> 46) & 1) != 0, ((inst.raw >> 48) & 1) != 0);
                let b_raw = self.read_double_src_b(inst);
                let b = self.apply_dmod(b_raw, ((inst.raw >> 49) & 1) != 0, ((inst.raw >> 45) & 1) != 0);
                let res = self.b.emit_res(OP_F_ADD, ty, &[a, b]);
                self.write_gpr_f64(inst, inst.rd(), res);
            }
            OpKind::DmulR | OpKind::DmulI | OpKind::DmulC => {
                let ty = if self.job.softfloat64 { self.t_f32 } else { self.b.ty_f64() };
                let a_raw = self.read_gpr_f64(inst.ra());
                let a = self.apply_dmod(a_raw, ((inst.raw >> 46) & 1) != 0, ((inst.raw >> 48) & 1) != 0);
                let b_raw = self.read_double_src_b(inst);
                let b = self.apply_dmod(b_raw, ((inst.raw >> 49) & 1) != 0, ((inst.raw >> 45) & 1) != 0);
                let res = self.b.emit_res(OP_F_MUL, ty, &[a, b]);
                self.write_gpr_f64(inst, inst.rd(), res);
            }
            OpKind::DfmaR | OpKind::DfmaI | OpKind::DfmaC | OpKind::DfmaRc => {
                let ty = if self.job.softfloat64 { self.t_f32 } else { self.b.ty_f64() };
                let a = self.read_gpr_f64(inst.ra());
                let (b, c) = if inst.kind == OpKind::DfmaRc {
                    (self.read_gpr_f64(inst.rc()), self.read_double_src_b(inst))
                } else {
                    (self.read_double_src_b(inst), self.read_gpr_f64(inst.rc()))
                };
                let mut prod = self.b.emit_res(OP_F_MUL, ty, &[a, b]);
                if ((inst.raw >> 48) & 1) != 0 {
                    prod = self.b.emit_res(OP_F_NEGATE, ty, &[prod]);
                }
                let mut c_val = c;
                if ((inst.raw >> 49) & 1) != 0 {
                    c_val = self.b.emit_res(OP_F_NEGATE, ty, &[c_val]);
                }
                let res = self.b.emit_res(OP_F_ADD, ty, &[prod, c_val]);
                self.write_gpr_f64(inst, inst.rd(), res);
            }
            OpKind::DmnmxR | OpKind::DmnmxI | OpKind::DmnmxC => {
                let ty = if self.job.softfloat64 { self.t_f32 } else { self.b.ty_f64() };
                let a_raw = self.read_gpr_f64(inst.ra());
                let a = self.apply_dmod(a_raw, ((inst.raw >> 46) & 1) != 0, ((inst.raw >> 48) & 1) != 0);
                let b_raw = self.read_double_src_b(inst);
                let b = self.apply_dmod(b_raw, ((inst.raw >> 49) & 1) != 0, ((inst.raw >> 45) & 1) != 0);
                let p_idx = ((inst.raw >> 39) & 7) as u8;
                let p_inv = ((inst.raw >> 42) & 1) != 0;
                let is_max = self.read_pred(p_idx, p_inv);
                let mn = self.b.glsl(ty, GLSL_N_MIN, &[a, b]);
                let mx = self.b.glsl(ty, GLSL_N_MAX, &[a, b]);
                let res = self.b.select(ty, is_max, mn, mx);
                self.write_gpr_f64(inst, inst.rd(), res);
            }
            OpKind::DsetpR | OpKind::DsetpI | OpKind::DsetpC => {
                let a_raw = self.read_gpr_f64(inst.ra());
                let a = self.apply_dmod(a_raw, ((inst.raw >> 7) & 1) != 0, ((inst.raw >> 43) & 1) != 0);
                let b_raw = self.read_double_src_b(inst);
                let b = self.apply_dmod(b_raw, ((inst.raw >> 44) & 1) != 0, ((inst.raw >> 6) & 1) != 0);
                let cmp = ((inst.raw >> 48) & 0xf) as u32;
                let bop = ((inst.raw >> 45) & 3) as u32;
                let c_idx = ((inst.raw >> 39) & 7) as u8;
                let c_inv = ((inst.raw >> 42) & 1) != 0;
                let pd0 = ((inst.raw >> 3) & 7) as u8;
                let pd1 = (inst.raw & 7) as u8;
                let c_val = self.read_pred(c_idx, c_inv);
                let cond = self.eval_fcomp(cmp, a, b);
                let r0 = self.combine_bool_op(bop, cond, c_val);
                let ncond = self.b.emit_res(OP_LOGICAL_NOT, self.t_bool, &[cond]);
                let r1 = self.combine_bool_op(bop, ncond, c_val);
                self.write_pred(inst, pd0, r0);
                self.write_pred(inst, pd1, r1);
            }

            // ---- Conversions ----
            OpKind::F2fR | OpKind::F2fI | OpKind::F2fC => self.emit_f2f(inst),
            OpKind::F2iR | OpKind::F2iI | OpKind::F2iC => self.emit_f2i(inst),
            OpKind::I2fR | OpKind::I2fI | OpKind::I2fC => self.emit_i2f(inst),
            OpKind::I2iR | OpKind::I2iI | OpKind::I2iC => self.emit_i2i(inst),

            // ---- Integer ALU ----
            OpKind::IaddR | OpKind::IaddI | OpKind::IaddC | OpKind::Iadd32i => {
                let (avg_mode, write_cc, extended) = if inst.kind == OpKind::Iadd32i {
                    (((inst.raw >> 55) & 3) as u32, ((inst.raw >> 52) & 1) != 0, ((inst.raw >> 53) & 1) != 0)
                } else {
                    (((inst.raw >> 48) & 3) as u32, ((inst.raw >> 47) & 1) != 0, ((inst.raw >> 43) & 1) != 0)
                };
                let mut a = self.read_gpr_u32(inst.ra());
                let mut b = match inst.kind {
                    OpKind::IaddR => self.read_gpr_u32(inst.rb()),
                    OpKind::IaddI => self.b.const_u32(inst.imm20_signed() as u32),
                    OpKind::IaddC => self.load_cbuf_u32(inst.cb_slot(), inst.cb_word_off()),
                    _ => self.b.const_u32(inst.imm32()),
                };
                if avg_mode == 2 {
                    a = self.b.emit_res(OP_S_NEGATE, self.t_u32, &[a]);
                } else if avg_mode == 1 {
                    b = self.b.emit_res(OP_S_NEGATE, self.t_u32, &[b]);
                }
                let mut sum = self.b.emit_res(OP_I_ADD, self.t_u32, &[a, b]);
                if extended {
                    let cf = self.cc_c.map(|v| self.b.load(self.t_bool, v)).unwrap_or_else(|| self.b.const_bool(false));
                    let c1 = self.b.const_u32(1);
                    let c0 = self.b.const_u32(0);
                    let ci = self.b.select(self.t_u32, cf, c1, c0);
                    sum = self.b.emit_res(OP_I_ADD, self.t_u32, &[sum, ci]);
                }
                self.set_iadd_cc(inst, sum, a, b, write_cc, extended);
                self.write_gpr_u32(inst, inst.rd(), sum);
            }
            OpKind::Iadd3R | OpKind::Iadd3I | OpKind::Iadd3C => {
                let mut a = self.read_gpr_u32(inst.ra());
                let mut b = match inst.kind {
                    OpKind::Iadd3R => self.read_gpr_u32(inst.rb()),
                    OpKind::Iadd3I => self.b.const_u32(inst.imm20_signed() as u32),
                    _ => self.load_cbuf_u32(inst.cb_slot(), inst.cb_word_off()),
                };
                let mut c = self.read_gpr_u32(inst.rc());
                let lrs = if inst.kind == OpKind::Iadd3R {
                    let ext_half = |em: &mut Self, v: u32, part: u32| -> u32 {
                        match part {
                            1 => {
                                let m = em.b.const_u32(0xffff);
                                em.b.emit_res(OP_BITWISE_AND, em.t_u32, &[v, m])
                            }
                            2 => {
                                let s = em.b.const_u32(16);
                                em.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, em.t_u32, &[v, s])
                            }
                            _ => v,
                        }
                    };
                    a = ext_half(self, a, ((inst.raw >> 35) & 3) as u32);
                    b = ext_half(self, b, ((inst.raw >> 33) & 3) as u32);
                    c = ext_half(self, c, ((inst.raw >> 31) & 3) as u32);
                    ((inst.raw >> 37) & 3) as u32
                } else {
                    0u32
                };
                if ((inst.raw >> 51) & 1) != 0 { a = self.b.emit_res(OP_S_NEGATE, self.t_u32, &[a]); }
                if ((inst.raw >> 50) & 1) != 0 { b = self.b.emit_res(OP_S_NEGATE, self.t_u32, &[b]); }
                if ((inst.raw >> 49) & 1) != 0 { c = self.b.emit_res(OP_S_NEGATE, self.t_u32, &[c]); }
                let mut s1 = self.b.emit_res(OP_I_ADD, self.t_u32, &[a, b]);
                if lrs == 1 {
                    let c16 = self.b.const_u32(16);
                    s1 = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[s1, c16]);
                } else if lrs == 2 {
                    let c16 = self.b.const_u32(16);
                    s1 = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, self.t_u32, &[s1, c16]);
                }
                let s2 = self.b.emit_res(OP_I_ADD, self.t_u32, &[s1, c]);
                self.write_gpr_u32(inst, inst.rd(), s2);
            }
            OpKind::IscaddR | OpKind::IscaddI | OpKind::IscaddC | OpKind::Iscadd32i => {
                let (sh, avg_mode, write_cc) = if inst.kind == OpKind::Iscadd32i {
                    (((inst.raw >> 53) & 0x1f) as u32, 0u32, ((inst.raw >> 52) & 1) != 0)
                } else {
                    (((inst.raw >> 39) & 0x1f) as u32, ((inst.raw >> 48) & 3) as u32, ((inst.raw >> 47) & 1) != 0)
                };
                let mut a = self.read_gpr_u32(inst.ra());
                let mut b = match inst.kind {
                    OpKind::IscaddR => self.read_gpr_u32(inst.rb()),
                    OpKind::IscaddI => self.b.const_u32(inst.imm20_signed() as u32),
                    OpKind::IscaddC => self.load_cbuf_u32(inst.cb_slot(), inst.cb_word_off()),
                    _ => self.b.const_u32(inst.imm32()),
                };
                if sh != 0 {
                    let csh = self.b.const_u32(sh);
                    a = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, self.t_u32, &[a, csh]);
                }
                if avg_mode == 2 { a = self.b.emit_res(OP_S_NEGATE, self.t_u32, &[a]); }
                if avg_mode == 1 { b = self.b.emit_res(OP_S_NEGATE, self.t_u32, &[b]); }
                let sum = self.b.emit_res(OP_I_ADD, self.t_u32, &[a, b]);
                self.set_iadd_cc(inst, sum, a, b, write_cc, false);
                self.write_gpr_u32(inst, inst.rd(), sum);
            }
            OpKind::ImulR | OpKind::ImulI | OpKind::ImulC | OpKind::Imul32i => {
                let a = self.read_gpr_u32(inst.ra());
                let (b, a_signed, b_signed, high) = match inst.kind {
                    OpKind::ImulR => (
                        self.read_gpr_u32(inst.rb()),
                        ((inst.raw >> 40) & 1) != 0,
                        ((inst.raw >> 41) & 1) != 0,
                        ((inst.raw >> 39) & 1) != 0,
                    ),
                    OpKind::ImulI => (
                        self.b.const_u32(inst.imm20_signed() as u32),
                        ((inst.raw >> 40) & 1) != 0,
                        ((inst.raw >> 41) & 1) != 0,
                        ((inst.raw >> 39) & 1) != 0,
                    ),
                    OpKind::ImulC => (
                        self.load_cbuf_u32(inst.cb_slot(), inst.cb_word_off()),
                        ((inst.raw >> 40) & 1) != 0,
                        ((inst.raw >> 41) & 1) != 0,
                        ((inst.raw >> 39) & 1) != 0,
                    ),
                    _ => (
                        self.b.const_u32(inst.imm32()),
                        ((inst.raw >> 54) & 1) != 0,
                        ((inst.raw >> 55) & 1) != 0,
                        ((inst.raw >> 53) & 1) != 0,
                    ),
                };
                let prod = self.emit_imul_32(a, b, a_signed, b_signed, high);
                self.write_gpr_u32(inst, inst.rd(), prod);
            }
            OpKind::ImadR | OpKind::ImadI | OpKind::ImadC | OpKind::ImadRc | OpKind::Imad32i => {
                let a = self.read_gpr_u32(inst.ra());
                let (mut b, mut c, avg_mode, a_signed, b_signed, high) = match inst.kind {
                    OpKind::ImadR => (
                        self.read_gpr_u32(inst.rb()),
                        self.read_gpr_u32(inst.rc()),
                        ((inst.raw >> 51) & 3) as u32,
                        ((inst.raw >> 48) & 1) != 0,
                        ((inst.raw >> 53) & 1) != 0,
                        ((inst.raw >> 54) & 1) != 0,
                    ),
                    OpKind::ImadI => (
                        self.b.const_u32(inst.imm20_signed() as u32),
                        self.read_gpr_u32(inst.rc()),
                        ((inst.raw >> 51) & 3) as u32,
                        ((inst.raw >> 48) & 1) != 0,
                        ((inst.raw >> 53) & 1) != 0,
                        ((inst.raw >> 54) & 1) != 0,
                    ),
                    OpKind::ImadC => (
                        self.load_cbuf_u32(inst.cb_slot(), inst.cb_word_off()),
                        self.read_gpr_u32(inst.rc()),
                        ((inst.raw >> 51) & 3) as u32,
                        ((inst.raw >> 48) & 1) != 0,
                        ((inst.raw >> 53) & 1) != 0,
                        ((inst.raw >> 54) & 1) != 0,
                    ),
                    OpKind::ImadRc => (
                        self.read_gpr_u32(inst.rc()),
                        self.load_cbuf_u32(inst.cb_slot(), inst.cb_word_off()),
                        ((inst.raw >> 51) & 3) as u32,
                        ((inst.raw >> 48) & 1) != 0,
                        ((inst.raw >> 53) & 1) != 0,
                        ((inst.raw >> 54) & 1) != 0,
                    ),
                    _ => (
                        self.b.const_u32(inst.imm32()),
                        self.read_gpr_u32(inst.rd()),
                        ((inst.raw >> 55) & 3) as u32,
                        ((inst.raw >> 54) & 1) != 0,
                        ((inst.raw >> 57) & 1) != 0,
                        ((inst.raw >> 53) & 1) != 0,
                    ),
                };
                if avg_mode == 2 {
                    b = self.b.emit_res(OP_S_NEGATE, self.t_u32, &[b]);
                }
                if avg_mode == 1 {
                    c = self.b.emit_res(OP_S_NEGATE, self.t_u32, &[c]);
                }
                let prod = self.emit_imul_32(a, b, a_signed, b_signed, high);
                let sum = self.b.emit_res(OP_I_ADD, self.t_u32, &[prod, c]);
                self.write_gpr_u32(inst, inst.rd(), sum);
            }
            OpKind::XmadR | OpKind::XmadI | OpKind::XmadC | OpKind::XmadRc => self.emit_xmad(inst),
            OpKind::ImnmxR | OpKind::ImnmxI | OpKind::ImnmxC => {
                let signed = ((inst.raw >> 48) & 1) != 0;
                let a = self.read_gpr_u32(inst.ra());
                let b = match inst.kind {
                    OpKind::ImnmxR => self.read_gpr_u32(inst.rb()),
                    OpKind::ImnmxI => self.b.const_u32(inst.imm20_signed() as u32),
                    _ => self.load_cbuf_u32(inst.cb_slot(), inst.cb_word_off()),
                };
                let p = self.read_pred(((inst.raw >> 39) & 7) as u8, ((inst.raw >> 42) & 1) != 0);
                // Maxwell IMNMX: when predicate is TRUE -> MIN, FALSE -> MAX
                let res = if signed {
                    let ai = self.b.bitcast(self.t_i32, a);
                    let bi = self.b.bitcast(self.t_i32, b);
                    let mn = self.b.glsl(self.t_i32, GLSL_S_MIN, &[ai, bi]);
                    let mx = self.b.glsl(self.t_i32, GLSL_S_MAX, &[ai, bi]);
                    let s = self.b.select(self.t_i32, p, mn, mx);
                    self.b.bitcast(self.t_u32, s)
                } else {
                    let mn = self.b.glsl(self.t_u32, GLSL_U_MIN, &[a, b]);
                    let mx = self.b.glsl(self.t_u32, GLSL_U_MAX, &[a, b]);
                    self.b.select(self.t_u32, p, mn, mx)
                };
                self.write_gpr_u32(inst, inst.rd(), res);
            }
            OpKind::IsetpR | OpKind::IsetpI | OpKind::IsetpC => {
                let signed = ((inst.raw >> 48) & 1) != 0;
                let icomp = ((inst.raw >> 49) & 7) as u32;
                let extended = ((inst.raw >> 43) & 1) != 0;
                let a = self.read_gpr_u32(inst.ra());
                let b = match inst.kind {
                    OpKind::IsetpR => self.read_gpr_u32(inst.rb()),
                    OpKind::IsetpI => self.b.const_u32(inst.imm20_signed() as u32),
                    _ => self.load_cbuf_u32(inst.cb_slot(), inst.cb_word_off()),
                };
                let cmp = self.eval_icomp_ext(icomp, signed, extended, a, b);
                let sp = self.read_pred(((inst.raw >> 39) & 7) as u8, ((inst.raw >> 42) & 1) != 0);
                let bop = ((inst.raw >> 45) & 3) as u32;
                let res_t = self.combine_bool_op(bop, cmp, sp);
                let ncmp = self.b.emit_res(OP_LOGICAL_NOT, self.t_bool, &[cmp]);
                let res_f = self.combine_bool_op(bop, ncmp, sp);
                self.write_pred(inst, ((inst.raw >> 3) & 7) as u8, res_t);
                self.write_pred(inst, (inst.raw & 7) as u8, res_f);
            }
            OpKind::IsetR | OpKind::IsetI | OpKind::IsetC => {
                let signed = ((inst.raw >> 48) & 1) != 0;
                let icomp = ((inst.raw >> 49) & 7) as u32;
                let extended = ((inst.raw >> 43) & 1) != 0;
                let bval = ((inst.raw >> 44) & 1) != 0;
                let a = self.read_gpr_u32(inst.ra());
                let b = match inst.kind {
                    OpKind::IsetR => self.read_gpr_u32(inst.rb()),
                    OpKind::IsetI => self.b.const_u32(inst.imm20_signed() as u32),
                    _ => self.load_cbuf_u32(inst.cb_slot(), inst.cb_word_off()),
                };
                let cmp = self.eval_icomp_ext(icomp, signed, extended, a, b);
                let sp = self.read_pred(((inst.raw >> 39) & 7) as u8, ((inst.raw >> 42) & 1) != 0);
                let cond = self.combine_bool_op(((inst.raw >> 45) & 3) as u32, cmp, sp);
                let res = if bval {
                    let t = self.b.const_f32(1.0);
                    let f = self.b.const_f32(0.0);
                    let fv = self.b.select(self.t_f32, cond, t, f);
                    self.b.bitcast(self.t_u32, fv)
                } else {
                    let t = self.b.const_u32(0xffff_ffff);
                    let f = self.b.const_u32(0);
                    self.b.select(self.t_u32, cond, t, f)
                };
                self.write_gpr_u32(inst, inst.rd(), res);
            }
            OpKind::IcmpR | OpKind::IcmpI | OpKind::IcmpC | OpKind::IcmpRc => {
                let a = self.read_gpr_u32(inst.ra());
                let (b, c) = match inst.kind {
                    OpKind::IcmpR => (self.read_gpr_u32(inst.rb()), self.read_gpr_u32(inst.rc())),
                    OpKind::IcmpI => (self.b.const_u32(inst.imm20_signed() as u32), self.read_gpr_u32(inst.rc())),
                    OpKind::IcmpC => (self.load_cbuf_u32(inst.cb_slot(), inst.cb_word_off()), self.read_gpr_u32(inst.rc())),
                    _ => (self.read_gpr_u32(inst.rc()), self.load_cbuf_u32(inst.cb_slot(), inst.cb_word_off())),
                };
                let signed = ((inst.raw >> 48) & 1) != 0;
                let icomp = ((inst.raw >> 49) & 7) as u32;
                let cond = if signed {
                    let zero = self.b.const_i32(0);
                    let ci = self.b.bitcast(self.t_i32, c);
                    self.eval_icomp(icomp, true, ci, zero)
                } else {
                    let zero = self.b.const_u32(0);
                    self.eval_icomp(icomp, false, c, zero)
                };
                let res = self.b.select(self.t_u32, cond, a, b);
                self.write_gpr_u32(inst, inst.rd(), res);
            }
            OpKind::LeaR | OpKind::LeaI | OpKind::LeaC => {
                let sh = ((inst.raw >> 39) & 0x1f) as u32;
                let neg_a = ((inst.raw >> 45) & 1) != 0;
                let a = self.read_gpr_u32(inst.ra());
                let b = match inst.kind {
                    OpKind::LeaR => self.read_gpr_u32(inst.rb()),
                    OpKind::LeaI => self.b.const_u32(inst.imm20_signed() as u32),
                    _ => self.load_cbuf_u32(inst.cb_slot(), inst.cb_word_off()),
                };
                let mut sa = if sh != 0 {
                    let csh = self.b.const_u32(sh);
                    self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, self.t_u32, &[a, csh])
                } else {
                    a
                };
                if neg_a {
                    sa = self.b.emit_res(OP_S_NEGATE, self.t_u32, &[sa]);
                }
                let sum = self.b.emit_res(OP_I_ADD, self.t_u32, &[sa, b]);
                self.write_gpr_u32(inst, inst.rd(), sum);
            }
            OpKind::LeaHiR | OpKind::LeaHiC => {
                let (sh, neg_a, b) = if inst.kind == OpKind::LeaHiR {
                    (((inst.raw >> 28) & 0x1f) as u32, ((inst.raw >> 37) & 1) != 0, self.read_gpr_u32(inst.rb()))
                } else {
                    (((inst.raw >> 51) & 0x1f) as u32, ((inst.raw >> 56) & 1) != 0, self.load_cbuf_u32(inst.cb_slot(), inst.cb_word_off()))
                };
                let a = self.read_gpr_u32(inst.ra());
                let c = self.read_gpr_u32(inst.rc());
                let csh = self.b.const_u32(sh);
                let mut a_lo = if sh != 0 {
                    self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, self.t_u32, &[a, csh])
                } else {
                    a
                };
                let mut a_hi = if sh != 0 {
                    let c32m = self.b.const_u32(32 - sh);
                    let carry = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[a, c32m]);
                    let c_sh = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, self.t_u32, &[c, csh]);
                    self.b.emit_res(OP_BITWISE_OR, self.t_u32, &[carry, c_sh])
                } else {
                    c
                };
                if neg_a {
                    a_lo = self.b.emit_res(OP_NOT, self.t_u32, &[a_lo]);
                    a_hi = self.b.emit_res(OP_NOT, self.t_u32, &[a_hi]);
                    let c1 = self.b.const_u32(1);
                    let c0 = self.b.const_u32(0);
                    let lo1 = self.b.emit_res(OP_I_ADD, self.t_u32, &[a_lo, c1]);
                    let carry_b = self.b.emit_res(OP_U_LESS_THAN, self.t_bool, &[lo1, a_lo]);
                    let carry_u = self.b.select(self.t_u32, carry_b, c1, c0);
                    a_hi = self.b.emit_res(OP_I_ADD, self.t_u32, &[a_hi, carry_u]);
                }
                let sum = self.b.emit_res(OP_I_ADD, self.t_u32, &[a_hi, b]);
                self.write_gpr_u32(inst, inst.rd(), sum);
            }

            // ---- Logic / Bitfield / Shift ----
            OpKind::LopR | OpKind::LopI | OpKind::LopC | OpKind::Lop32i => {
                let (lop, neg_a, neg_b, dst_p, pred_op) = if inst.kind == OpKind::Lop32i {
                    (((inst.raw >> 53) & 3) as u32, ((inst.raw >> 55) & 1) != 0, ((inst.raw >> 56) & 1) != 0, PT, 0u32)
                } else {
                    (((inst.raw >> 41) & 3) as u32, ((inst.raw >> 39) & 1) != 0, ((inst.raw >> 40) & 1) != 0, ((inst.raw >> 48) & 7) as u8, ((inst.raw >> 44) & 3) as u32)
                };
                let mut a = self.read_gpr_u32(inst.ra());
                let mut b = match inst.kind {
                    OpKind::LopR => self.read_gpr_u32(inst.rb()),
                    OpKind::LopI => self.b.const_u32(inst.imm20_signed() as u32),
                    OpKind::LopC => self.load_cbuf_u32(inst.cb_slot(), inst.cb_word_off()),
                    _ => self.b.const_u32(inst.imm32()),
                };
                if neg_a { a = self.b.emit_res(OP_NOT, self.t_u32, &[a]); }
                if neg_b { b = self.b.emit_res(OP_NOT, self.t_u32, &[b]); }
                let res = match lop {
                    0 => self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[a, b]),
                    1 => self.b.emit_res(OP_BITWISE_OR, self.t_u32, &[a, b]),
                    2 => self.b.emit_res(OP_BITWISE_XOR, self.t_u32, &[a, b]),
                    _ => b,
                };
                self.write_gpr_u32(inst, inst.rd(), res);
                if dst_p < PT {
                    let c0 = self.b.const_u32(0);
                    let pv = match pred_op {
                        0 => self.b.const_bool(false),
                        1 => self.b.const_bool(true),
                        2 => self.b.emit_res(OP_I_EQUAL, self.t_bool, &[res, c0]),
                        _ => self.b.emit_res(OP_I_NOT_EQUAL, self.t_bool, &[res, c0]),
                    };
                    self.write_pred(inst, dst_p, pv);
                }
            }
            OpKind::Lop3R | OpKind::Lop3I | OpKind::Lop3C => {
                let a = self.read_gpr_u32(inst.ra());
                let b = match inst.kind {
                    OpKind::Lop3R => self.read_gpr_u32(inst.rb()),
                    OpKind::Lop3I => self.b.const_u32(inst.imm20_signed() as u32),
                    _ => self.load_cbuf_u32(inst.cb_slot(), inst.cb_word_off()),
                };
                let c = self.read_gpr_u32(inst.rc());
                let lut = match inst.kind {
                    OpKind::Lop3R => ((inst.raw >> 28) & 0xff) as u8,
                    OpKind::Lop3I => ((inst.raw >> 48) & 0xff) as u8,
                    _ => ((inst.raw >> 48) & 0xff) as u8,
                };
                let res = self.emit_lop3(a, b, c, lut);
                self.write_gpr_u32(inst, inst.rd(), res);
                if inst.kind == OpKind::Lop3R {
                    let dst_p = ((inst.raw >> 48) & 7) as u8;
                    if dst_p < PT {
                        let pred_op = ((inst.raw >> 36) & 3) as u32;
                        let c0 = self.b.const_u32(0);
                        let pv = match pred_op {
                            0 => self.b.const_bool(false),
                            1 => self.b.const_bool(true),
                            2 => self.b.emit_res(OP_I_EQUAL, self.t_bool, &[res, c0]),
                            _ => self.b.emit_res(OP_I_NOT_EQUAL, self.t_bool, &[res, c0]),
                        };
                        self.write_pred(inst, dst_p, pv);
                    }
                }
            }
            OpKind::ShlR | OpKind::ShlI | OpKind::ShlC => {
                let a = self.read_gpr_u32(inst.ra());
                let sh_raw = match inst.kind {
                    OpKind::ShlR => self.read_gpr_u32(inst.rb()),
                    OpKind::ShlI => self.b.const_u32(inst.imm20_raw()),
                    _ => self.load_cbuf_u32(inst.cb_slot(), inst.cb_word_off()),
                };
                let wrap = ((inst.raw >> 39) & 1) != 0;
                let c31 = self.b.const_u32(31);
                let sh = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[sh_raw, c31]);
                let shifted = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, self.t_u32, &[a, sh]);
                let res = if wrap {
                    shifted
                } else {
                    let c32 = self.b.const_u32(32);
                    let c0 = self.b.const_u32(0);
                    let ovf = self.b.emit_res(OP_U_GREATER_THAN_EQUAL, self.t_bool, &[sh_raw, c32]);
                    self.b.select(self.t_u32, ovf, c0, shifted)
                };
                self.write_gpr_u32(inst, inst.rd(), res);
            }
            OpKind::ShrR | OpKind::ShrI | OpKind::ShrC => {
                let signed = ((inst.raw >> 48) & 1) != 0;
                let brev = ((inst.raw >> 40) & 1) != 0;
                let wrap = ((inst.raw >> 39) & 1) != 0;
                let mut a = self.read_gpr_u32(inst.ra());
                if brev {
                    a = self.b.emit_res(OP_BIT_REVERSE, self.t_u32, &[a]);
                }
                let sh_raw = match inst.kind {
                    OpKind::ShrR => self.read_gpr_u32(inst.rb()),
                    OpKind::ShrI => self.b.const_u32(inst.imm20_raw()),
                    _ => self.load_cbuf_u32(inst.cb_slot(), inst.cb_word_off()),
                };
                let c31 = self.b.const_u32(31);
                let sh = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[sh_raw, c31]);
                let shifted = if signed {
                    let ai = self.b.bitcast(self.t_i32, a);
                    let r = self.b.emit_res(OP_SHIFT_RIGHT_ARITHMETIC, self.t_i32, &[ai, sh]);
                    self.b.bitcast(self.t_u32, r)
                } else {
                    self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[a, sh])
                };
                let res = if wrap {
                    shifted
                } else {
                    let c32 = self.b.const_u32(32);
                    let ovf = self.b.emit_res(OP_U_GREATER_THAN_EQUAL, self.t_bool, &[sh_raw, c32]);
                    let fill = if signed {
                        let ai = self.b.bitcast(self.t_i32, a);
                        let r = self.b.emit_res(OP_SHIFT_RIGHT_ARITHMETIC, self.t_i32, &[ai, c31]);
                        self.b.bitcast(self.t_u32, r)
                    } else {
                        self.b.const_u32(0)
                    };
                    self.b.select(self.t_u32, ovf, fill, shifted)
                };
                self.write_gpr_u32(inst, inst.rd(), res);
            }
            OpKind::ShfLR | OpKind::ShfLI | OpKind::ShfRR | OpKind::ShfRI => self.emit_shf(inst),
            OpKind::BfeR | OpKind::BfeI | OpKind::BfeC => self.emit_bfe(inst),
            OpKind::BfiR | OpKind::BfiI | OpKind::BfiC | OpKind::BfiRc => self.emit_bfi(inst),
            OpKind::PopcR | OpKind::PopcI | OpKind::PopcC => {
                let mut b = match inst.kind {
                    OpKind::PopcR => self.read_gpr_u32(inst.rb()),
                    OpKind::PopcI => self.b.const_u32(inst.imm20_signed() as u32),
                    _ => self.load_cbuf_u32(inst.cb_slot(), inst.cb_word_off()),
                };
                if ((inst.raw >> 40) & 1) != 0 {
                    b = self.b.emit_res(OP_NOT, self.t_u32, &[b]);
                }
                let res = self.b.emit_res(OP_BIT_COUNT, self.t_u32, &[b]);
                self.write_gpr_u32(inst, inst.rd(), res);
            }
            OpKind::FloR | OpKind::FloI | OpKind::FloC => {
                let signed = ((inst.raw >> 48) & 1) != 0;
                let sh = ((inst.raw >> 41) & 1) != 0;
                let mut b = match inst.kind {
                    OpKind::FloR => self.read_gpr_u32(inst.rb()),
                    OpKind::FloI => self.b.const_u32(inst.imm20_signed() as u32),
                    _ => self.load_cbuf_u32(inst.cb_slot(), inst.cb_word_off()),
                };
                if ((inst.raw >> 40) & 1) != 0 {
                    b = self.b.emit_res(OP_NOT, self.t_u32, &[b]);
                }
                let msb = if signed {
                    let bi = self.b.bitcast(self.t_i32, b);
                    let r = self.b.glsl(self.t_i32, GLSL_FIND_S_MSB, &[bi]);
                    self.b.bitcast(self.t_u32, r)
                } else {
                    self.b.glsl(self.t_u32, GLSL_FIND_U_MSB, &[b])
                };
                let res = if sh {
                    let cm1 = self.b.const_u32(0xffff_ffff);
                    let c31 = self.b.const_u32(31);
                    let is_none = self.b.emit_res(OP_I_EQUAL, self.t_bool, &[msb, cm1]);
                    let sub = self.b.emit_res(OP_I_SUB, self.t_u32, &[c31, msb]);
                    self.b.select(self.t_u32, is_none, cm1, sub)
                } else {
                    msb
                };
                self.write_gpr_u32(inst, inst.rd(), res);
            }
            OpKind::PrmtR | OpKind::PrmtI | OpKind::PrmtC | OpKind::PrmtRc => {
                let a = self.read_gpr_u32(inst.ra());
                let (b, c) = match inst.kind {
                    OpKind::PrmtR => (self.read_gpr_u32(inst.rb()), self.read_gpr_u32(inst.rc())),
                    OpKind::PrmtI => (self.b.const_u32(inst.imm20_raw()), self.read_gpr_u32(inst.rc())),
                    OpKind::PrmtC => (self.load_cbuf_u32(inst.cb_slot(), inst.cb_word_off()), self.read_gpr_u32(inst.rc())),
                    _ => (self.read_gpr_u32(inst.rc()), self.load_cbuf_u32(inst.cb_slot(), inst.cb_word_off())),
                };
                let mut acc = self.b.const_u32(0);
                let c7 = self.b.const_u32(7);
                let c3 = self.b.const_u32(3);
                let c4 = self.b.const_u32(4);
                let c8 = self.b.const_u32(8);
                let cff = self.b.const_u32(0xff);
                let c0 = self.b.const_u32(0);
                let c31 = self.b.const_u32(31);
                for lane in 0..4u32 {
                    let sh = self.b.const_u32(lane * 4);
                    let nib = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[b, sh]);
                    let idx = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[nib, c7]);
                    let sgn_bit = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[nib, c8]);
                    let is_sgn = self.b.emit_res(OP_I_NOT_EQUAL, self.t_bool, &[sgn_bit, c0]);
                    let hi = self.b.emit_res(OP_U_GREATER_THAN_EQUAL, self.t_bool, &[idx, c4]);
                    let src_w = self.b.select(self.t_u32, hi, c, a);
                    let byte_i = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[idx, c3]);
                    let bit_off = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, self.t_u32, &[byte_i, c3]);
                    let shifted = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[src_w, bit_off]);
                    let raw_byte = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[shifted, cff]);
                    let b7_sh = self.b.const_u32(7);
                    let sign_b = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[raw_byte, b7_sh]);
                    let sign_nz = self.b.emit_res(OP_I_NOT_EQUAL, self.t_bool, &[sign_b, c0]);
                    let sign_fill = self.b.select(self.t_u32, sign_nz, cff, c0);
                    let byte_val = self.b.select(self.t_u32, is_sgn, sign_fill, raw_byte);
                    let dst_sh = self.b.const_u32(lane * 8);
                    let placed = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, self.t_u32, &[byte_val, dst_sh]);
                    acc = self.b.emit_res(OP_BITWISE_OR, self.t_u32, &[acc, placed]);
                }
                let _ = c31;
                self.write_gpr_u32(inst, inst.rd(), acc);
            }

            // ---- Predicate / Special ----
            OpKind::Psetp => {
                let p1 = self.read_pred(((inst.raw >> 12) & 7) as u8, ((inst.raw >> 15) & 1) != 0);
                let p2 = self.read_pred(((inst.raw >> 29) & 7) as u8, ((inst.raw >> 32) & 1) != 0);
                let p3 = self.read_pred(((inst.raw >> 39) & 7) as u8, ((inst.raw >> 42) & 1) != 0);
                let ab = self.combine_bool_op(((inst.raw >> 24) & 3) as u32, p1, p2);
                let bop_c = ((inst.raw >> 45) & 3) as u32;
                let res_t = self.combine_bool_op(bop_c, ab, p3);
                let nab = self.b.emit_res(OP_LOGICAL_NOT, self.t_bool, &[ab]);
                let res_f = self.combine_bool_op(bop_c, nab, p3);
                self.write_pred(inst, ((inst.raw >> 3) & 7) as u8, res_t);
                self.write_pred(inst, (inst.raw & 7) as u8, res_f);
            }
            OpKind::Pset | OpKind::Cset => {
                let cond = if inst.kind == OpKind::Cset {
                    self.eval_ccc(((inst.raw >> 20) & 0x1f) as u32)
                } else {
                    self.read_pred(((inst.raw >> 12) & 7) as u8, ((inst.raw >> 15) & 1) != 0)
                };
                let t = self.b.const_u32(0xffff_ffff);
                let f = self.b.const_u32(0);
                let res = self.b.select(self.t_u32, cond, t, f);
                self.write_gpr_u32(inst, inst.rd(), res);
            }
            OpKind::Csetp => {
                let cond = self.eval_ccc(((inst.raw >> 20) & 0x1f) as u32);
                let sp = self.read_pred(((inst.raw >> 39) & 7) as u8, ((inst.raw >> 42) & 1) != 0);
                let bop = ((inst.raw >> 45) & 3) as u32;
                let rt = self.combine_bool_op(bop, cond, sp);
                let nc = self.b.emit_res(OP_LOGICAL_NOT, self.t_bool, &[cond]);
                let rf = self.combine_bool_op(bop, nc, sp);
                self.write_pred(inst, ((inst.raw >> 3) & 7) as u8, rt);
                self.write_pred(inst, (inst.raw & 7) as u8, rf);
            }
            OpKind::P2rR | OpKind::P2rI | OpKind::P2rC => {
                let a = self.read_gpr_u32(inst.ra());
                let ccpr = ((inst.raw >> 40) & 1) != 0;
                let byte_sel = (((inst.raw >> 41) & 3) as u32) * 8;
                let c0 = self.b.const_u32(0);
                if inst.kind == OpKind::P2rI {
                    let mask_imm = inst.imm20_raw() & 0xff;
                    if mask_imm == 0 {
                        self.write_gpr_u32(inst, inst.rd(), a);
                    } else {
                        let mut packed: Option<u32> = None;
                        if ccpr {
                            let cc_vars = [self.cc_z, self.cc_s, self.cc_c, self.cc_o];
                            for (i, vopt) in cc_vars.iter().enumerate() {
                                if (mask_imm & (1u32 << i)) == 0 {
                                    continue;
                                }
                                let pv = vopt
                                    .map(|v| self.b.load(self.t_bool, v))
                                    .unwrap_or_else(|| self.b.const_bool(false));
                                let bit = self.b.const_u32((1u32 << i) << byte_sel);
                                let add = self.b.select(self.t_u32, pv, bit, c0);
                                packed = Some(match packed {
                                    None => add,
                                    Some(prev) => self.b.emit_res(OP_BITWISE_OR, self.t_u32, &[prev, add]),
                                });
                            }
                        } else {
                            for p in 0..7u8 {
                                if (mask_imm & (1u32 << p)) == 0 {
                                    continue;
                                }
                                let pv = self.read_pred(p, false);
                                let bit = self.b.const_u32((1u32 << p) << byte_sel);
                                let add = self.b.select(self.t_u32, pv, bit, c0);
                                packed = Some(match packed {
                                    None => add,
                                    Some(prev) => self.b.emit_res(OP_BITWISE_OR, self.t_u32, &[prev, add]),
                                });
                            }
                        }
                        let clr_imm = !(mask_imm << byte_sel);
                        let res = if inst.ra() == RZ {
                            packed.unwrap_or(c0)
                        } else {
                            let c_clr = self.b.const_u32(clr_imm);
                            let kept = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[a, c_clr]);
                            match packed {
                                Some(pk) => self.b.emit_res(OP_BITWISE_OR, self.t_u32, &[kept, pk]),
                                None => kept,
                            }
                        };
                        self.write_gpr_u32(inst, inst.rd(), res);
                    }
                } else {
                    let mask_raw = match inst.kind {
                        OpKind::P2rR => self.read_gpr_u32(inst.rb()),
                        _ => self.load_cbuf_u32(inst.cb_slot(), inst.cb_word_off()),
                    };
                    let cff = self.b.const_u32(0xff);
                    let mask = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[mask_raw, cff]);
                    let mut packed = c0;
                    if ccpr {
                        let cc_vars = [self.cc_z, self.cc_s, self.cc_c, self.cc_o];
                        for (i, vopt) in cc_vars.iter().enumerate() {
                            let pv = vopt.map(|v| self.b.load(self.t_bool, v)).unwrap_or_else(|| self.b.const_bool(false));
                            let bit = self.b.const_u32(1u32 << i);
                            let add = self.b.select(self.t_u32, pv, bit, c0);
                            packed = self.b.emit_res(OP_BITWISE_OR, self.t_u32, &[packed, add]);
                        }
                    } else {
                        for p in 0..7u8 {
                            let pv = self.read_pred(p, false);
                            let bit = self.b.const_u32(1u32 << p);
                            let add = self.b.select(self.t_u32, pv, bit, c0);
                            packed = self.b.emit_res(OP_BITWISE_OR, self.t_u32, &[packed, add]);
                        }
                    }
                    let csh = self.b.const_u32(byte_sel);
                    let mask_sh = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, self.t_u32, &[mask, csh]);
                    let clr_mask = self.b.emit_res(OP_NOT, self.t_u32, &[mask_sh]);
                    let kept = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[a, clr_mask]);
                    let masked = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[packed, mask]);
                    let shifted = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, self.t_u32, &[masked, csh]);
                    let res = self.b.emit_res(OP_BITWISE_OR, self.t_u32, &[kept, shifted]);
                    self.write_gpr_u32(inst, inst.rd(), res);
                }
            }
            OpKind::R2pR | OpKind::R2pI | OpKind::R2pC => {
                let a = self.read_gpr_u32(inst.ra());
                let ccpr = ((inst.raw >> 40) & 1) != 0;
                let byte_sel = (((inst.raw >> 41) & 3) as u32) * 8;
                let c0 = self.b.const_u32(0);
                if inst.kind == OpKind::R2pI {
                    let mask_imm = inst.imm20_raw() & 0xff;
                    if ccpr {
                        let cc_vars = [self.cc_z, self.cc_s, self.cc_c, self.cc_o];
                        for (i, vopt) in cc_vars.iter().enumerate() {
                            if (mask_imm & (1u32 << i)) == 0 {
                                continue;
                            }
                            if let Some(v) = *vopt {
                                let cbit = self.b.const_u32((1u32 << i) << byte_sel);
                                let b_and = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[a, cbit]);
                                let b_val = self.b.emit_res(OP_I_NOT_EQUAL, self.t_bool, &[b_and, c0]);
                                self.store_cc_flag(inst, Some(v), b_val);
                            }
                        }
                    } else {
                        for p in 0..7u8 {
                            if (mask_imm & (1u32 << p)) == 0 {
                                continue;
                            }
                            if self.pred_vars[p as usize].is_some() {
                                let cbit = self.b.const_u32((1u32 << p) << byte_sel);
                                let b_and = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[a, cbit]);
                                let b_val = self.b.emit_res(OP_I_NOT_EQUAL, self.t_bool, &[b_and, c0]);
                                self.write_pred(inst, p, b_val);
                            }
                        }
                    }
                } else {
                    let mask = match inst.kind {
                        OpKind::R2pR => self.read_gpr_u32(inst.rb()),
                        _ => self.load_cbuf_u32(inst.cb_slot(), inst.cb_word_off()),
                    };
                    let bits = if byte_sel == 0 {
                        a
                    } else {
                        let csh = self.b.const_u32(byte_sel);
                        self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[a, csh])
                    };
                    if ccpr {
                        let cc_vars = [self.cc_z, self.cc_s, self.cc_c, self.cc_o];
                        for (i, vopt) in cc_vars.iter().enumerate() {
                            if let Some(v) = *vopt {
                                let cbit = self.b.const_u32(1u32 << i);
                                let m_and = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[mask, cbit]);
                                let update = self.b.emit_res(OP_I_NOT_EQUAL, self.t_bool, &[m_and, c0]);
                                let b_and = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[bits, cbit]);
                                let b_val = self.b.emit_res(OP_I_NOT_EQUAL, self.t_bool, &[b_and, c0]);
                                let old = self.b.load(self.t_bool, v);
                                let next = self.b.select(self.t_bool, update, b_val, old);
                                self.store_cc_flag(inst, Some(v), next);
                            }
                        }
                    } else {
                        for p in 0..7u8 {
                            if self.pred_vars[p as usize].is_some() {
                                let cbit = self.b.const_u32(1u32 << p);
                                let m_and = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[mask, cbit]);
                                let update = self.b.emit_res(OP_I_NOT_EQUAL, self.t_bool, &[m_and, c0]);
                                let b_and = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[bits, cbit]);
                                let b_val = self.b.emit_res(OP_I_NOT_EQUAL, self.t_bool, &[b_and, c0]);
                                let old = self.read_pred(p, false);
                                let next = self.b.select(self.t_bool, update, b_val, old);
                                self.write_pred(inst, p, next);
                            }
                        }
                    }
                }
            }
            OpKind::S2r | OpKind::Cs2r => self.emit_s2r(inst),

            // ---- Warp ----
            OpKind::Vote => self.emit_vote(inst),
            OpKind::Shfl => self.emit_shfl(inst),
            OpKind::Redux => self.emit_redux(inst),
            OpKind::Hmma => self.emit_hmma(inst),

            // ---- Memory ----
            OpKind::Ldc => self.emit_ldc(inst),
            OpKind::Ldg => self.emit_ldg(inst),
            OpKind::Stg => self.emit_stg(inst),
            OpKind::Lds => self.emit_lds(inst),
            OpKind::Sts => self.emit_sts(inst),
            OpKind::Ldl => self.emit_ldl(inst),
            OpKind::Stl => self.emit_stl(inst),
            OpKind::Atom | OpKind::AtomCas | OpKind::Red => self.emit_global_atomic(inst),
            OpKind::Atoms | OpKind::AtomsCas => self.emit_shared_atomic(inst),
            OpKind::Ld | OpKind::St => {}

            // ---- Attributes & Geometry ----
            OpKind::Al2p => {
                let a = self.read_gpr_u32(inst.ra());
                let imm = self.b.const_u32(((inst.raw >> 20) & 0x7ff) as u32);
                let sum = self.b.emit_res(OP_I_ADD, self.t_u32, &[a, imm]);
                self.write_gpr_u32(inst, inst.rd(), sum);
            }
            OpKind::Isberd => {
                let a = self.read_gpr_u32(inst.ra());
                self.write_gpr_u32(inst, inst.rd(), a);
            }
            OpKind::Ald => self.emit_ald(inst),
            OpKind::Ast => self.emit_ast(inst),
            OpKind::Ipa => self.emit_ipa(inst),
            OpKind::OutR | OpKind::OutI | OpKind::OutC => {
                let out_ty = ((inst.raw >> 39) & 3) as u32;
                self.with_guard_linear(inst, |em| {
                    if (out_ty & 1) != 0 {
                        em.b.emit(OP_EMIT_VERTEX, &[]);
                    }
                    if (out_ty & 2) != 0 {
                        em.b.emit(OP_END_PRIMITIVE, &[]);
                    }
                });
            }

            // ---- Textures & Surfaces ----
            OpKind::Tex | OpKind::TexB | OpKind::Tld | OpKind::TldB | OpKind::Tld4 | OpKind::Tld4B
            | OpKind::Txd | OpKind::TxdB | OpKind::Txq | OpKind::TxqB
            | OpKind::Texs | OpKind::TexsF16 | OpKind::Tlds | OpKind::TldsF16
            | OpKind::Tld4s | OpKind::Tld4sF16 | OpKind::Tmml | OpKind::TmmlB => {
                self.emit_texture(inst);
            }
            OpKind::Suld | OpKind::SuldB | OpKind::SuldD | OpKind::SuldDB
            | OpKind::Sust | OpKind::SustB | OpKind::SustD | OpKind::SustDB
            | OpKind::Suatom | OpKind::SuatomB | OpKind::SuatomB2
            | OpKind::SuatomCas | OpKind::SuatomCasB | OpKind::Sured | OpKind::SuredB => {
                self.emit_surface(inst);
            }

            // Control-flow ops already handled in dispatch loop or single-block
            OpKind::Bra | OpKind::Brx | OpKind::Cal | OpKind::Ret | OpKind::Exit
            | OpKind::Ssy | OpKind::Sync | OpKind::Pbk | OpKind::Brk | OpKind::Pcnt
            | OpKind::Cont | OpKind::Pret => {}
        }
    }

    // ---- Detailed Instruction Emitters ----

    fn emit_lop3(&mut self, a: u32, b: u32, c: u32, lut: u8) -> u32 {
        // Fast paths for common LUTs
        match lut {
            0x00 => return self.b.const_u32(0),
            0xff => return self.b.const_u32(0xffff_ffff),
            0xf0 => return a,
            0xcc => return b,
            0xaa => return c,
            0x0f => return self.b.emit_res(OP_NOT, self.t_u32, &[a]),
            0x33 => return self.b.emit_res(OP_NOT, self.t_u32, &[b]),
            0x55 => return self.b.emit_res(OP_NOT, self.t_u32, &[c]),
            0xc0 => return self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[a, b]),
            0xfc => return self.b.emit_res(OP_BITWISE_OR, self.t_u32, &[a, b]),
            0x3c => return self.b.emit_res(OP_BITWISE_XOR, self.t_u32, &[a, b]),
            0xa0 => return self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[a, c]),
            0xfa => return self.b.emit_res(OP_BITWISE_OR, self.t_u32, &[a, c]),
            0x5a => return self.b.emit_res(OP_BITWISE_XOR, self.t_u32, &[a, c]),
            0x88 => return self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[b, c]),
            0xee => return self.b.emit_res(OP_BITWISE_OR, self.t_u32, &[b, c]),
            0x66 => return self.b.emit_res(OP_BITWISE_XOR, self.t_u32, &[b, c]),
            0xfe => {
                let ab = self.b.emit_res(OP_BITWISE_OR, self.t_u32, &[a, b]);
                return self.b.emit_res(OP_BITWISE_OR, self.t_u32, &[ab, c]);
            }
            0x80 => {
                let ab = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[a, b]);
                return self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[ab, c]);
            }
            0x96 => {
                let ab = self.b.emit_res(OP_BITWISE_XOR, self.t_u32, &[a, b]);
                return self.b.emit_res(OP_BITWISE_XOR, self.t_u32, &[ab, c]);
            }
            _ => {}
        }
        // General sum-of-minterms (at most 8 terms, bitwise!)
        let na = self.b.emit_res(OP_NOT, self.t_u32, &[a]);
        let nb = self.b.emit_res(OP_NOT, self.t_u32, &[b]);
        let nc = self.b.emit_res(OP_NOT, self.t_u32, &[c]);
        let mut acc: Option<u32> = None;
        for m in 0..8u8 {
            if (lut & (1u8 << m)) != 0 {
                let ta = if (m & 4) != 0 { a } else { na };
                let tb = if (m & 2) != 0 { b } else { nb };
                let tc = if (m & 1) != 0 { c } else { nc };
                let t1 = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[ta, tb]);
                let term = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[t1, tc]);
                acc = Some(match acc {
                    None => term,
                    Some(prev) => self.b.emit_res(OP_BITWISE_OR, self.t_u32, &[prev, term]),
                });
            }
        }
        acc.unwrap_or_else(|| self.b.const_u32(0))
    }

    fn emit_xmad(&mut self, inst: &DecodedInst) {
        let mut a = self.read_gpr_u32(inst.ra());
        let (mut b, mut c, mode, hi_a, hi_b, psl, mrg, ext, sa, sb) = match inst.kind {
            OpKind::XmadR => (
                self.read_gpr_u32(inst.rb()),
                self.read_gpr_u32(inst.rc()),
                ((inst.raw >> 50) & 7) as u32,
                ((inst.raw >> 53) & 1) != 0,
                ((inst.raw >> 35) & 1) != 0,
                ((inst.raw >> 36) & 1) != 0,
                ((inst.raw >> 37) & 1) != 0,
                ((inst.raw >> 38) & 1) != 0,
                ((inst.raw >> 48) & 1) != 0,
                ((inst.raw >> 49) & 1) != 0,
            ),
            OpKind::XmadI => (
                self.b.const_u32(((inst.raw >> 20) & 0xffff) as u32),
                self.read_gpr_u32(inst.rc()),
                ((inst.raw >> 50) & 7) as u32,
                ((inst.raw >> 53) & 1) != 0,
                false,
                ((inst.raw >> 36) & 1) != 0,
                ((inst.raw >> 37) & 1) != 0,
                ((inst.raw >> 38) & 1) != 0,
                ((inst.raw >> 48) & 1) != 0,
                ((inst.raw >> 49) & 1) != 0,
            ),
            OpKind::XmadC => (
                self.load_cbuf_u32(inst.cb_slot(), inst.cb_word_off()),
                self.read_gpr_u32(inst.rc()),
                ((inst.raw >> 50) & 3) as u32,
                ((inst.raw >> 53) & 1) != 0,
                ((inst.raw >> 52) & 1) != 0,
                ((inst.raw >> 55) & 1) != 0,
                ((inst.raw >> 56) & 1) != 0,
                ((inst.raw >> 54) & 1) != 0,
                ((inst.raw >> 48) & 1) != 0,
                ((inst.raw >> 49) & 1) != 0,
            ),
            _ => (
                self.read_gpr_u32(inst.rc()),
                self.load_cbuf_u32(inst.cb_slot(), inst.cb_word_off()),
                ((inst.raw >> 50) & 3) as u32,
                ((inst.raw >> 53) & 1) != 0,
                ((inst.raw >> 52) & 1) != 0,
                false,
                false,
                ((inst.raw >> 54) & 1) != 0,
                ((inst.raw >> 48) & 1) != 0,
                ((inst.raw >> 49) & 1) != 0,
            ),
        };
        let b_unmod = b;
        let c16 = self.b.const_u32(16);
        let c0 = self.b.const_u32(0);
        let cmask16 = self.b.const_u32(0xffff);

        let ext16 = |em: &mut Self, v: u32, hi: bool, signed: bool| -> u32 {
            if signed && hi {
                let vi = em.b.bitcast(em.t_i32, v);
                let r = em.b.emit_res(OP_SHIFT_RIGHT_ARITHMETIC, em.t_i32, &[vi, c16]);
                em.b.bitcast(em.t_u32, r)
            } else if signed {
                let vi = em.b.bitcast(em.t_i32, v);
                let r = em.b.emit_res(OP_BITFIELD_S_EXTRACT, em.t_i32, &[vi, c0, c16]);
                em.b.bitcast(em.t_u32, r)
            } else if hi {
                em.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, em.t_u32, &[v, c16])
            } else {
                em.b.emit_res(OP_BITWISE_AND, em.t_u32, &[v, cmask16])
            }
        };

        a = ext16(self, a, hi_a, sa);
        b = ext16(self, b, hi_b, sb);
        let mut prod = self.b.emit_res(OP_I_MUL, self.t_u32, &[a, b]);
        if psl {
            prod = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, self.t_u32, &[prod, c16]);
        }
        match mode {
            1 => c = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[c, cmask16]), // CLO
            2 => c = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[c, c16]), // CHI
            3 => {
                // CSFU
                let c31 = self.b.const_u32(31);
                let sa_adj = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[a, c31]);
                let sa_s = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, self.t_u32, &[sa_adj, c16]);
                let sb_adj = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[b, c31]);
                let sb_s = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, self.t_u32, &[sb_adj, c16]);
                let adj = self.b.emit_res(OP_I_ADD, self.t_u32, &[sa_s, sb_s]);
                c = self.b.emit_res(OP_I_SUB, self.t_u32, &[c, adj]);
            }
            4 => {
                let shb = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, self.t_u32, &[b_unmod, c16]);
                c = self.b.emit_res(OP_I_ADD, self.t_u32, &[c, shb]);
            }
            _ => {}
        }
        let mut res = if ext {
            let cf = self.cc_c.map(|v| self.b.load(self.t_bool, v)).unwrap_or_else(|| self.b.const_bool(false));
            let c1 = self.b.const_u32(1);
            let ci = self.b.select(self.t_u32, cf, c1, c0);
            let s1 = self.b.emit_res(OP_I_ADD, self.t_u32, &[prod, c]);
            self.b.emit_res(OP_I_ADD, self.t_u32, &[s1, ci])
        } else {
            self.b.emit_res(OP_I_ADD, self.t_u32, &[prod, c])
        };
        let write_cc = ((inst.raw >> 47) & 1) != 0;
        self.set_iadd_cc(inst, res, prod, c, write_cc, ext);
        if mrg {
            let lo = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[res, cmask16]);
            let hi = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, self.t_u32, &[b_unmod, c16]);
            res = self.b.emit_res(OP_BITWISE_OR, self.t_u32, &[lo, hi]);
        }
        self.write_gpr_u32(inst, inst.rd(), res);
    }

    fn emit_shf(&mut self, inst: &DecodedInst) {
        let is_left = matches!(inst.kind, OpKind::ShfLR | OpKind::ShfLI);
        let a = self.read_gpr_u32(inst.ra());
        let c = self.read_gpr_u32(inst.rc());
        let sh_raw = match inst.kind {
            OpKind::ShfLI | OpKind::ShfRI => self.b.const_u32(((inst.raw >> 20) & 0x3f) as u32),
            _ => self.read_gpr_u32(inst.rb()),
        };
        let wrap = ((inst.raw >> 50) & 1) != 0;
        let max_shift = ((inst.raw >> 37) & 3) as u32;
        let is_64 = max_shift == 2 || max_shift == 3;
        let is_s64 = max_shift == 3;
        let c0 = self.b.const_u32(0);
        let c31 = self.b.const_u32(31);
        let c32 = self.b.const_u32(32);
        let c63 = self.b.const_u32(63);
        let c64 = self.b.const_u32(64);

        let sh = if wrap {
            let mask = if is_64 { c63 } else { c31 };
            self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[sh_raw, mask])
        } else {
            let lim = if is_64 { c64 } else { c32 };
            self.b.glsl(self.t_u32, GLSL_U_MIN, &[sh_raw, lim])
        };

        let sh_lt32 = self.b.emit_res(OP_U_LESS_THAN, self.t_bool, &[sh, c32]);
        let sh_mod32 = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[sh, c31]);
        let inv_sh = self.b.emit_res(OP_I_SUB, self.t_u32, &[c32, sh_mod32]);
        let is_zero = self.b.emit_res(OP_I_EQUAL, self.t_bool, &[sh, c0]);
        let is_64_ge = self.b.emit_res(OP_U_GREATER_THAN_EQUAL, self.t_bool, &[sh, c64]);

        let res = if is_left {
            // High 32 bits of (c:a) << sh
            let hi = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, self.t_u32, &[c, sh_mod32]);
            let lo = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[a, inv_sh]);
            let comb = self.b.emit_res(OP_BITWISE_OR, self.t_u32, &[hi, lo]);
            let lt32_res = self.b.select(self.t_u32, is_zero, c, comb);
            if is_64 {
                let ge32_raw = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, self.t_u32, &[a, sh_mod32]);
                let ge32_res = self.b.select(self.t_u32, is_64_ge, c0, ge32_raw);
                self.b.select(self.t_u32, sh_lt32, lt32_res, ge32_res)
            } else {
                let is_32 = self.b.emit_res(OP_U_GREATER_THAN_EQUAL, self.t_bool, &[sh, c32]);
                self.b.select(self.t_u32, is_32, a, lt32_res)
            }
        } else {
            // Low 32 bits of (c:a) >> sh
            let hi = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, self.t_u32, &[c, inv_sh]);
            let lo = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[a, sh_mod32]);
            let comb = self.b.emit_res(OP_BITWISE_OR, self.t_u32, &[hi, lo]);
            let lt32_res = self.b.select(self.t_u32, is_zero, a, comb);
            if is_64 {
                let ge32_raw = if is_s64 {
                    let ci = self.b.bitcast(self.t_i32, c);
                    let s = self.b.emit_res(OP_SHIFT_RIGHT_ARITHMETIC, self.t_i32, &[ci, sh_mod32]);
                    self.b.bitcast(self.t_u32, s)
                } else {
                    self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[c, sh_mod32])
                };
                let sat64 = if is_s64 {
                    let ci = self.b.bitcast(self.t_i32, c);
                    let s = self.b.emit_res(OP_SHIFT_RIGHT_ARITHMETIC, self.t_i32, &[ci, c31]);
                    self.b.bitcast(self.t_u32, s)
                } else {
                    c0
                };
                let ge32_res = self.b.select(self.t_u32, is_64_ge, sat64, ge32_raw);
                self.b.select(self.t_u32, sh_lt32, lt32_res, ge32_res)
            } else {
                let is_32 = self.b.emit_res(OP_U_GREATER_THAN_EQUAL, self.t_bool, &[sh, c32]);
                self.b.select(self.t_u32, is_32, c, lt32_res)
            }
        };
        if ((inst.raw >> 47) & 1) != 0 && self.res.uses_cc {
            let z = self.b.emit_res(OP_I_EQUAL, self.t_bool, &[res, c0]);
            let ri = self.b.bitcast(self.t_i32, res);
            let i0 = self.b.const_i32(0);
            let s = self.b.emit_res(OP_S_LESS_THAN, self.t_bool, &[ri, i0]);
            self.store_cc_flag(inst, self.cc_z, z);
            self.store_cc_flag(inst, self.cc_s, s);
        }
        self.write_gpr_u32(inst, inst.rd(), res);
    }

    fn emit_bfe(&mut self, inst: &DecodedInst) {
        let signed = ((inst.raw >> 48) & 1) != 0;
        let brev = ((inst.raw >> 40) & 1) != 0;
        let mut a = self.read_gpr_u32(inst.ra());
        if brev {
            a = self.b.emit_res(OP_BIT_REVERSE, self.t_u32, &[a]);
        }
        let b = match inst.kind {
            OpKind::BfeR => self.read_gpr_u32(inst.rb()),
            OpKind::BfeI => self.b.const_u32(inst.imm20_raw()),
            _ => self.load_cbuf_u32(inst.cb_slot(), inst.cb_word_off()),
        };
        let cff = self.b.const_u32(0xff);
        let c8 = self.b.const_u32(8);
        let c32 = self.b.const_u32(32);
        let c0 = self.b.const_u32(0);
        let off = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[b, cff]);
        let cnt_sh = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[b, c8]);
        let cnt = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[cnt_sh, cff]);
        // Clamp offset and count to safe SPIR-V range (off + cnt <= 32)
        let off_c = self.b.glsl(self.t_u32, GLSL_U_MIN, &[off, c32]);
        let rem = self.b.emit_res(OP_I_SUB, self.t_u32, &[c32, off_c]);
        let cnt_c = self.b.glsl(self.t_u32, GLSL_U_MIN, &[cnt, rem]);
        let off_i = self.b.bitcast(self.t_i32, off_c);
        let cnt_i = self.b.bitcast(self.t_i32, cnt_c);
        let ext = if signed {
            let ai = self.b.bitcast(self.t_i32, a);
            let r = self.b.emit_res(OP_BITFIELD_S_EXTRACT, self.t_i32, &[ai, off_i, cnt_i]);
            self.b.bitcast(self.t_u32, r)
        } else {
            self.b.emit_res(OP_BITFIELD_U_EXTRACT, self.t_u32, &[a, off_i, cnt_i])
        };
        let is_z = self.b.emit_res(OP_I_EQUAL, self.t_bool, &[cnt_c, c0]);
        let res = self.b.select(self.t_u32, is_z, c0, ext);
        self.write_gpr_u32(inst, inst.rd(), res);
    }

    fn emit_bfi(&mut self, inst: &DecodedInst) {
        let a = self.read_gpr_u32(inst.ra());
        let (b, c) = match inst.kind {
            OpKind::BfiR => (self.read_gpr_u32(inst.rb()), self.read_gpr_u32(inst.rc())),
            OpKind::BfiI => (self.b.const_u32(inst.imm20_raw()), self.read_gpr_u32(inst.rc())),
            OpKind::BfiC => (self.load_cbuf_u32(inst.cb_slot(), inst.cb_word_off()), self.read_gpr_u32(inst.rc())),
            _ => (self.read_gpr_u32(inst.rc()), self.load_cbuf_u32(inst.cb_slot(), inst.cb_word_off())),
        };
        let cff = self.b.const_u32(0xff);
        let c8 = self.b.const_u32(8);
        let c32 = self.b.const_u32(32);
        let off = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[b, cff]);
        let cnt_sh = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[b, c8]);
        let cnt = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[cnt_sh, cff]);
        let off_c = self.b.glsl(self.t_u32, GLSL_U_MIN, &[off, c32]);
        let rem = self.b.emit_res(OP_I_SUB, self.t_u32, &[c32, off_c]);
        let cnt_c = self.b.glsl(self.t_u32, GLSL_U_MIN, &[cnt, rem]);
        let off_i = self.b.bitcast(self.t_i32, off_c);
        let cnt_i = self.b.bitcast(self.t_i32, cnt_c);
        let res = self.b.emit_res(OP_BITFIELD_INSERT, self.t_u32, &[c, a, off_i, cnt_i]);
        self.write_gpr_u32(inst, inst.rd(), res);
    }

    fn emit_imul_32(&mut self, a: u32, b: u32, a_signed: bool, b_signed: bool, high: bool) -> u32 {
        if !high {
            return self.b.emit_res(OP_I_MUL, self.t_u32, &[a, b]);
        }
        if a_signed && b_signed {
            let ai = self.b.bitcast(self.t_i32, a);
            let bi = self.b.bitcast(self.t_i32, b);
            let st = self.b.ty_struct(&[self.t_i32, self.t_i32]);
            let ext = self.b.emit_res(OP_S_MUL_EXTENDED, st, &[ai, bi]);
            let hi = self.b.emit_res(OP_COMPOSITE_EXTRACT, self.t_i32, &[ext, 1]);
            self.b.bitcast(self.t_u32, hi)
        } else {
            let st = self.b.ty_struct(&[self.t_u32, self.t_u32]);
            let ext = self.b.emit_res(OP_I_MUL_EXTENDED, st, &[a, b]);
            let mut hi = self.b.emit_res(OP_COMPOSITE_EXTRACT, self.t_u32, &[ext, 1]);
            let c31 = self.b.const_u32(31);
            if a_signed {
                let ai = self.b.bitcast(self.t_i32, a);
                let sgn = self.b.emit_res(OP_SHIFT_RIGHT_ARITHMETIC, self.t_i32, &[ai, c31]);
                let sgn_u = self.b.bitcast(self.t_u32, sgn);
                let adj = self.b.emit_res(OP_I_MUL, self.t_u32, &[b, sgn_u]);
                hi = self.b.emit_res(OP_I_ADD, self.t_u32, &[hi, adj]);
            } else if b_signed {
                let bi = self.b.bitcast(self.t_i32, b);
                let sgn = self.b.emit_res(OP_SHIFT_RIGHT_ARITHMETIC, self.t_i32, &[bi, c31]);
                let sgn_u = self.b.bitcast(self.t_u32, sgn);
                let adj = self.b.emit_res(OP_I_MUL, self.t_u32, &[a, sgn_u]);
                hi = self.b.emit_res(OP_I_ADD, self.t_u32, &[hi, adj]);
            }
            hi
        }
    }

    fn emit_f2f(&mut self, inst: &DecodedInst) {
        let dst_fmt = ((inst.raw >> 8) & 3) as u32;
        let src_fmt = ((inst.raw >> 10) & 3) as u32;
        let rmode = ((((inst.raw >> 40) & 4) | ((inst.raw >> 39) & 3)) & 7) as u32;
        let sh = ((inst.raw >> 41) & 1) != 0;
        let abs_b = ((inst.raw >> 49) & 1) != 0;
        let neg_b = ((inst.raw >> 45) & 1) != 0;
        let sat = ((inst.raw >> 50) & 1) != 0;

        // Handle FP64 conversions cleanly (src_fmt == 3 or dst_fmt == 3)
        if src_fmt == 3 || dst_fmt == 3 {
            let mut f = if src_fmt == 3 {
                let d = match inst.kind {
                    OpKind::F2fR => self.read_gpr_f64(inst.rb()),
                    OpKind::F2fC => {
                        let lo = self.load_cbuf_u32(inst.cb_slot(), inst.cb_word_off());
                        if self.job.softfloat64 {
                            self.b.bitcast(self.t_f32, lo)
                        } else {
                            let hi = self.load_cbuf_u32(inst.cb_slot(), inst.cb_word_off() + 1);
                            let t_v2u = self.b.ty_vec(self.t_u32, 2);
                            let t_f64 = self.b.ty_f64();
                            let pair = self.b.emit_res(OP_COMPOSITE_CONSTRUCT, t_v2u, &[lo, hi]);
                            self.b.glsl(t_f64, GLSL_PACK_DOUBLE_2X32, &[pair])
                        }
                    }
                    _ => {
                        let hi = self.b.const_u32(inst.imm20_float_bits());
                        let lo = self.b.const_u32(0);
                        if self.job.softfloat64 {
                            self.b.const_f32(f64::from_bits((inst.imm20_float_bits() as u64) << 32) as f32)
                        } else {
                            let t_v2u = self.b.ty_vec(self.t_u32, 2);
                            let t_f64 = self.b.ty_f64();
                            let pair = self.b.emit_res(OP_COMPOSITE_CONSTRUCT, t_v2u, &[lo, hi]);
                            self.b.glsl(t_f64, GLSL_PACK_DOUBLE_2X32, &[pair])
                        }
                    }
                };
                let d = self.apply_dmod(d, abs_b, neg_b);
                if dst_fmt == 3 {
                    self.write_gpr_f64(inst, inst.rd(), d);
                    return;
                }
                if self.job.softfloat64 {
                    d
                } else {
                    self.b.emit_res(OP_F_CONVERT, self.t_f32, &[d])
                }
            } else {
                let src_u = match inst.kind {
                    OpKind::F2fR => self.read_gpr_u32(inst.rb()),
                    OpKind::F2fI => self.b.const_u32(inst.imm20_float_bits()),
                    _ => self.load_cbuf_u32(inst.cb_slot(), inst.cb_word_off()),
                };
                let f32v = if src_fmt == 1 {
                    let v2 = self.b.glsl(self.t_v2f, GLSL_UNPACK_HALF_2X16, &[src_u]);
                    self.b.emit_res(OP_COMPOSITE_EXTRACT, self.t_f32, &[v2, if sh { 1 } else { 0 }])
                } else {
                    self.b.bitcast(self.t_f32, src_u)
                };
                let f32v = self.apply_fmod(f32v, abs_b, neg_b);
                let d = if self.job.softfloat64 {
                    f32v
                } else {
                    let t_f64 = self.b.ty_f64();
                    self.b.emit_res(OP_F_CONVERT, t_f64, &[f32v])
                };
                self.write_gpr_f64(inst, inst.rd(), d);
                return;
            };
            f = self.apply_fsat(f, sat);
            if dst_fmt == 1 {
                let f0 = self.b.const_f32(0.0);
                let v2 = self.b.emit_res(OP_COMPOSITE_CONSTRUCT, self.t_v2f, &[f, f0]);
                let packed = self.b.glsl(self.t_u32, GLSL_PACK_HALF_2X16, &[v2]);
                self.write_gpr_u32(inst, inst.rd(), packed);
            } else {
                self.write_gpr_f32(inst, inst.rd(), f);
            }
            return;
        }

        let src_u = match inst.kind {
            OpKind::F2fR => self.read_gpr_u32(inst.rb()),
            OpKind::F2fI => self.b.const_u32(inst.imm20_float_bits()),
            _ => self.load_cbuf_u32(inst.cb_slot(), inst.cb_word_off()),
        };

        let mut f = match src_fmt {
            1 => {
                // F16 -> F32 via UnpackHalf2x16
                let v2 = self.b.glsl(self.t_v2f, GLSL_UNPACK_HALF_2X16, &[src_u]);
                self.b.emit_res(OP_COMPOSITE_EXTRACT, self.t_f32, &[v2, if sh { 1 } else { 0 }])
            }
            _ => self.b.bitcast(self.t_f32, src_u),
        };
        f = self.apply_fmod(f, abs_b, neg_b);
        if src_fmt == dst_fmt {
            f = match rmode {
                4 => self.b.glsl(self.t_f32, GLSL_ROUND_EVEN, &[f]),
                5 => self.b.glsl(self.t_f32, GLSL_FLOOR, &[f]),
                6 => self.b.glsl(self.t_f32, GLSL_CEIL, &[f]),
                7 => self.b.glsl(self.t_f32, GLSL_TRUNC, &[f]),
                _ => f,
            };
        }
        f = self.apply_fsat(f, sat);

        if dst_fmt == 1 {
            // F32 -> F16 packed into low 16 bits
            let f0 = self.b.const_f32(0.0);
            let v2 = self.b.emit_res(OP_COMPOSITE_CONSTRUCT, self.t_v2f, &[f, f0]);
            let packed = self.b.glsl(self.t_u32, GLSL_PACK_HALF_2X16, &[v2]);
            self.write_gpr_u32(inst, inst.rd(), packed);
        } else {
            self.write_gpr_f32(inst, inst.rd(), f);
        }
    }

    fn emit_f2i(&mut self, inst: &DecodedInst) {
        let idst = ((((inst.raw >> 10) & 4) | ((inst.raw >> 8) & 3)) & 7) as u32;
        let src_fmt = ((inst.raw >> 10) & 3) as u32;
        let rmode = ((inst.raw >> 39) & 3) as u32;
        let sh = ((inst.raw >> 41) & 1) != 0;
        let abs_b = ((inst.raw >> 49) & 1) != 0;
        let neg_b = ((inst.raw >> 45) & 1) != 0;

        let src_u = match inst.kind {
            OpKind::F2iR => self.read_gpr_u32(inst.rb()),
            OpKind::F2iI => self.b.const_u32(inst.imm20_float_bits()),
            _ => self.load_cbuf_u32(inst.cb_slot(), inst.cb_word_off()),
        };
        let mut f = if src_fmt == 1 {
            let v2 = self.b.glsl(self.t_v2f, GLSL_UNPACK_HALF_2X16, &[src_u]);
            self.b.emit_res(OP_COMPOSITE_EXTRACT, self.t_f32, &[v2, if sh { 1 } else { 0 }])
        } else {
            self.b.bitcast(self.t_f32, src_u)
        };
        f = self.apply_fmod(f, abs_b, neg_b);
        f = match rmode {
            0 => self.b.glsl(self.t_f32, GLSL_ROUND_EVEN, &[f]),
            1 => self.b.glsl(self.t_f32, GLSL_FLOOR, &[f]),
            2 => self.b.glsl(self.t_f32, GLSL_CEIL, &[f]),
            _ => self.b.glsl(self.t_f32, GLSL_TRUNC, &[f]),
        };
        let is_signed = (idst & 4) != 0;
        let width_code = idst & 3;
        let res = if is_signed {
            let f_clamped = match width_code {
                0 => {
                    let lo = self.b.const_f32(-128.0);
                    let hi = self.b.const_f32(127.0);
                    self.b.glsl(self.t_f32, GLSL_N_CLAMP, &[f, lo, hi])
                }
                1 => {
                    let lo = self.b.const_f32(-32768.0);
                    let hi = self.b.const_f32(32767.0);
                    self.b.glsl(self.t_f32, GLSL_N_CLAMP, &[f, lo, hi])
                }
                _ => f,
            };
            let i = self.b.emit_res(OP_CONVERT_F_TO_S, self.t_i32, &[f_clamped]);
            self.b.bitcast(self.t_u32, i)
        } else {
            let f0 = self.b.const_f32(0.0);
            let f_clamped = match width_code {
                0 => {
                    let hi = self.b.const_f32(255.0);
                    self.b.glsl(self.t_f32, GLSL_N_CLAMP, &[f, f0, hi])
                }
                1 => {
                    let hi = self.b.const_f32(65535.0);
                    self.b.glsl(self.t_f32, GLSL_N_CLAMP, &[f, f0, hi])
                }
                _ => self.b.glsl(self.t_f32, GLSL_N_MAX, &[f, f0]),
            };
            self.b.emit_res(OP_CONVERT_F_TO_U, self.t_u32, &[f_clamped])
        };
        self.write_gpr_u32(inst, inst.rd(), res);
    }

    fn emit_i2f(&mut self, inst: &DecodedInst) {
        let isrc = ((((inst.raw >> 11) & 4) | ((inst.raw >> 10) & 3)) & 7) as u32;
        let dst_fmt = ((inst.raw >> 8) & 3) as u32;
        let byte_sel = ((inst.raw >> 41) & 3) as u32;
        let abs_b = ((inst.raw >> 49) & 1) != 0;
        let neg_b = ((inst.raw >> 45) & 1) != 0;

        let src_u = match inst.kind {
            OpKind::I2fR => self.read_gpr_u32(inst.rb()),
            OpKind::I2fI => self.b.const_u32(inst.imm20_signed() as u32),
            _ => self.load_cbuf_u32(inst.cb_slot(), inst.cb_word_off()),
        };
        let is_signed = (isrc & 4) != 0;
        let width_bits = match isrc & 3 {
            0 => 8u32,
            1 => 16u32,
            _ => 32u32,
        };
        let mut f = if width_bits < 32 {
            let off = self.b.const_i32((byte_sel * 8) as i32);
            let cnt = self.b.const_i32(width_bits as i32);
            if is_signed {
                let si = self.b.bitcast(self.t_i32, src_u);
                let ex = self.b.emit_res(OP_BITFIELD_S_EXTRACT, self.t_i32, &[si, off, cnt]);
                self.b.emit_res(OP_CONVERT_S_TO_F, self.t_f32, &[ex])
            } else {
                let ex = self.b.emit_res(OP_BITFIELD_U_EXTRACT, self.t_u32, &[src_u, off, cnt]);
                self.b.emit_res(OP_CONVERT_U_TO_F, self.t_f32, &[ex])
            }
        } else if is_signed {
            let si = self.b.bitcast(self.t_i32, src_u);
            self.b.emit_res(OP_CONVERT_S_TO_F, self.t_f32, &[si])
        } else {
            self.b.emit_res(OP_CONVERT_U_TO_F, self.t_f32, &[src_u])
        };
        f = self.apply_fmod(f, abs_b, neg_b);
        if dst_fmt == 1 {
            let f0 = self.b.const_f32(0.0);
            let v2 = self.b.emit_res(OP_COMPOSITE_CONSTRUCT, self.t_v2f, &[f, f0]);
            let p = self.b.glsl(self.t_u32, GLSL_PACK_HALF_2X16, &[v2]);
            self.write_gpr_u32(inst, inst.rd(), p);
        } else {
            self.write_gpr_f32(inst, inst.rd(), f);
        }
    }

    fn emit_i2i(&mut self, inst: &DecodedInst) {
        let idst = ((((inst.raw >> 10) & 4) | ((inst.raw >> 8) & 3)) & 7) as u32;
        let isrc = ((((inst.raw >> 11) & 4) | ((inst.raw >> 10) & 3)) & 7) as u32;
        let byte_sel = ((inst.raw >> 41) & 3) as u32;
        let abs_b = ((inst.raw >> 49) & 1) != 0;
        let neg_b = ((inst.raw >> 45) & 1) != 0;
        let sat = ((inst.raw >> 50) & 1) != 0;
        let write_cc = ((inst.raw >> 47) & 1) != 0;
        let src_u = match inst.kind {
            OpKind::I2iR => self.read_gpr_u32(inst.rb()),
            OpKind::I2iI => self.b.const_u32(inst.imm20_signed() as u32),
            _ => self.load_cbuf_u32(inst.cb_slot(), inst.cb_word_off()),
        };
        let is_signed = (isrc & 4) != 0;
        let width_bits = match isrc & 3 { 0 => 8, 1 => 16, _ => 32 };
        let mut val = if width_bits < 32 {
            let off = self.b.const_i32((byte_sel * 8) as i32);
            let cnt = self.b.const_i32(width_bits);
            if is_signed {
                let si = self.b.bitcast(self.t_i32, src_u);
                let ex = self.b.emit_res(OP_BITFIELD_S_EXTRACT, self.t_i32, &[si, off, cnt]);
                self.b.bitcast(self.t_u32, ex)
            } else {
                self.b.emit_res(OP_BITFIELD_U_EXTRACT, self.t_u32, &[src_u, off, cnt])
            }
        } else {
            src_u
        };
        if abs_b {
            // NVIDIA driver bug workaround (610-621, Turing to Blackwell):
            // nvgpucomp64 miscompiles SAbs(x) and SMax(x, -x) into an invalid GPU IP
            // ("instruction pointer invalid", device lost). Multiply-by-sign is bit-exact
            // for all 2^32 integers (including i32::MIN) and avoids the buggy IABS codegen.
            let vi = self.b.bitcast(self.t_i32, val);
            let c31 = self.b.const_u32(31);
            let sgn_i = self.b.emit_res(OP_SHIFT_RIGHT_ARITHMETIC, self.t_i32, &[vi, c31]);
            let sgn_u = self.b.bitcast(self.t_u32, sgn_i);
            let c1 = self.b.const_u32(1);
            let mul_sgn = self.b.emit_res(OP_BITWISE_OR, self.t_u32, &[sgn_u, c1]);
            val = self.b.emit_res(OP_I_MUL, self.t_u32, &[val, mul_sgn]);
        }
        if neg_b {
            val = self.b.emit_res(OP_S_NEGATE, self.t_u32, &[val]);
        }
        if sat {
            let dst_signed = (idst & 4) != 0;
            let dst_w = idst & 3;
            if dst_signed {
                let (lo_v, hi_v) = match dst_w {
                    0 => (-128i32, 127i32),
                    1 => (-32768i32, 32767i32),
                    _ => (i32::MIN, i32::MAX),
                };
                if dst_w < 2 {
                    let vi = self.b.bitcast(self.t_i32, val);
                    let lo = self.b.const_i32(lo_v);
                    let hi = self.b.const_i32(hi_v);
                    let cl = self.b.glsl(self.t_i32, GLSL_S_CLAMP, &[vi, lo, hi]);
                    val = self.b.bitcast(self.t_u32, cl);
                }
            } else if dst_w < 2 {
                let hi_v = if dst_w == 0 { 255u32 } else { 65535u32 };
                let lo = self.b.const_u32(0);
                let hi = self.b.const_u32(hi_v);
                val = self.b.glsl(self.t_u32, GLSL_U_CLAMP, &[val, lo, hi]);
            }
        }
        self.write_gpr_u32(inst, inst.rd(), val);
        if write_cc {
            let c0 = self.b.const_u32(0);
            let ci0 = self.b.const_i32(0);
            let z = self.b.emit_res(OP_I_EQUAL, self.t_bool, &[val, c0]);
            let vi = self.b.bitcast(self.t_i32, val);
            let s = self.b.emit_res(OP_S_LESS_THAN, self.t_bool, &[vi, ci0]);
            self.store_cc_flag(inst, self.cc_z, z);
            self.store_cc_flag(inst, self.cc_s, s);
        }
    }

    fn emit_half_alu(&mut self, inst: &DecodedInst) {
        let unpack_half = |em: &mut Self, raw_u: u32, swz: u32, abs: bool, neg: bool| -> (u32, u32) {
            let (mut x, mut y) = match swz & 3 {
                1 => {
                    // F32 broadcast
                    let f = em.b.bitcast(em.t_f32, raw_u);
                    (f, f)
                }
                2 => {
                    let v2 = em.b.glsl(em.t_v2f, GLSL_UNPACK_HALF_2X16, &[raw_u]);
                    let h0 = em.b.emit_res(OP_COMPOSITE_EXTRACT, em.t_f32, &[v2, 0]);
                    (h0, h0)
                }
                3 => {
                    let v2 = em.b.glsl(em.t_v2f, GLSL_UNPACK_HALF_2X16, &[raw_u]);
                    let h1 = em.b.emit_res(OP_COMPOSITE_EXTRACT, em.t_f32, &[v2, 1]);
                    (h1, h1)
                }
                _ => {
                    let v2 = em.b.glsl(em.t_v2f, GLSL_UNPACK_HALF_2X16, &[raw_u]);
                    let h0 = em.b.emit_res(OP_COMPOSITE_EXTRACT, em.t_f32, &[v2, 0]);
                    let h1 = em.b.emit_res(OP_COMPOSITE_EXTRACT, em.t_f32, &[v2, 1]);
                    (h0, h1)
                }
            };
            x = em.apply_fmod(x, abs, neg);
            y = em.apply_fmod(y, abs, neg);
            (x, y)
        };

        match inst.kind {
            OpKind::Hsetp2R | OpKind::Hsetp2I | OpKind::Hsetp2C => {
                let a_swz = ((inst.raw >> 47) & 3) as u32;
                let au = self.read_gpr_u32(inst.ra());
                let (ax, ay) = unpack_half(self, au, a_swz, ((inst.raw >> 44) & 1) != 0, ((inst.raw >> 43) & 1) != 0);
                let (bx, by, fcomp, hand) = match inst.kind {
                    OpKind::Hsetp2R => {
                        let bu = self.read_gpr_u32(inst.rb());
                        let (bx, by) = unpack_half(self, bu, ((inst.raw >> 28) & 3) as u32, ((inst.raw >> 30) & 1) != 0, ((inst.raw >> 31) & 1) != 0);
                        (bx, by, ((inst.raw >> 35) & 0xf) as u32, ((inst.raw >> 49) & 1) != 0)
                    }
                    OpKind::Hsetp2C => {
                        let bu = self.load_cbuf_u32(inst.cb_slot(), inst.cb_word_off());
                        let (bx, by) = unpack_half(self, bu, 1, ((inst.raw >> 54) & 1) != 0, ((inst.raw >> 56) & 1) != 0);
                        (bx, by, ((inst.raw >> 49) & 0xf) as u32, ((inst.raw >> 53) & 1) != 0)
                    }
                    _ => {
                        let h0 = (((inst.raw >> 20) & 0x3ff) as u32) << 6;
                        let h1 = ((((inst.raw >> 47) & 0x200) | ((inst.raw >> 30) & 0x1ff)) as u32) << 6;
                        let packed = self.b.const_u32(h0 | (h1 << 16));
                        let (bx, by) = unpack_half(self, packed, 0, false, false);
                        (bx, by, ((inst.raw >> 49) & 0xf) as u32, ((inst.raw >> 53) & 1) != 0)
                    }
                };
                let cx = self.eval_fcomp(fcomp, ax, bx);
                let cy = self.eval_fcomp(fcomp, ay, by);
                let sp = self.read_pred(((inst.raw >> 39) & 7) as u8, ((inst.raw >> 42) & 1) != 0);
                let bop = ((inst.raw >> 45) & 3) as u32;
                let (rt, rf) = if hand {
                    let both = self.b.emit_res(OP_LOGICAL_AND, self.t_bool, &[cx, cy]);
                    let nb = self.b.emit_res(OP_LOGICAL_NOT, self.t_bool, &[both]);
                    (self.combine_bool_op(bop, both, sp), self.combine_bool_op(bop, nb, sp))
                } else {
                    (self.combine_bool_op(bop, cx, sp), self.combine_bool_op(bop, cy, sp))
                };
                self.write_pred(inst, ((inst.raw >> 3) & 7) as u8, rt);
                self.write_pred(inst, (inst.raw & 7) as u8, rf);
            }
            OpKind::Hset2R | OpKind::Hset2I | OpKind::Hset2C => {
                let a_swz = ((inst.raw >> 47) & 3) as u32;
                let au = self.read_gpr_u32(inst.ra());
                let (ax, ay) = unpack_half(self, au, a_swz, ((inst.raw >> 44) & 1) != 0, ((inst.raw >> 43) & 1) != 0);
                let (bx, by, fcomp, bval) = match inst.kind {
                    OpKind::Hset2R => {
                        let bu = self.read_gpr_u32(inst.rb());
                        let (bx, by) = unpack_half(self, bu, ((inst.raw >> 28) & 3) as u32, ((inst.raw >> 30) & 1) != 0, ((inst.raw >> 31) & 1) != 0);
                        (bx, by, ((inst.raw >> 35) & 0xf) as u32, ((inst.raw >> 49) & 1) != 0)
                    }
                    OpKind::Hset2C => {
                        let bu = self.load_cbuf_u32(inst.cb_slot(), inst.cb_word_off());
                        // InstHset2C: AbsB is always false (bit 54 is Ftz), NegB is bit 56, Cmp is bits 49..52, Bval is bit 53
                        let (bx, by) = unpack_half(self, bu, 1, false, ((inst.raw >> 56) & 1) != 0);
                        (bx, by, ((inst.raw >> 49) & 0xf) as u32, ((inst.raw >> 53) & 1) != 0)
                    }
                    _ => {
                        let h0 = (((inst.raw >> 20) & 0x3ff) as u32) << 6;
                        let h1 = ((((inst.raw >> 47) & 0x200) | ((inst.raw >> 30) & 0x1ff)) as u32) << 6;
                        let packed = self.b.const_u32(h0 | (h1 << 16));
                        let (bx, by) = unpack_half(self, packed, 0, false, false);
                        (bx, by, ((inst.raw >> 49) & 0xf) as u32, ((inst.raw >> 53) & 1) != 0)
                    }
                };
                let sp = self.read_pred(((inst.raw >> 39) & 7) as u8, ((inst.raw >> 42) & 1) != 0);
                let bop = ((inst.raw >> 45) & 3) as u32;
                let fcx = self.eval_fcomp(fcomp, ax, bx);
                let fcy = self.eval_fcomp(fcomp, ay, by);
                let cx = self.combine_bool_op(bop, fcx, sp);
                let cy = self.combine_bool_op(bop, fcy, sp);
                let res = if bval {
                    let f1 = self.b.const_f32(1.0);
                    let f0 = self.b.const_f32(0.0);
                    let rx = self.b.select(self.t_f32, cx, f1, f0);
                    let ry = self.b.select(self.t_f32, cy, f1, f0);
                    let v2 = self.b.emit_res(OP_COMPOSITE_CONSTRUCT, self.t_v2f, &[rx, ry]);
                    self.b.glsl(self.t_u32, GLSL_PACK_HALF_2X16, &[v2])
                } else {
                    let m0 = self.b.const_u32(0x0000_ffff);
                    let m1 = self.b.const_u32(0xffff_0000);
                    let c0 = self.b.const_u32(0);
                    let lo = self.b.select(self.t_u32, cx, m0, c0);
                    let hi = self.b.select(self.t_u32, cy, m1, c0);
                    self.b.emit_res(OP_BITWISE_OR, self.t_u32, &[lo, hi])
                };
                self.write_gpr_u32(inst, inst.rd(), res);
            }
            OpKind::Hadd2R
            | OpKind::Hadd2I
            | OpKind::Hadd2C
            | OpKind::Hadd232i
            | OpKind::Hmul2R
            | OpKind::Hmul2I
            | OpKind::Hmul2C
            | OpKind::Hmul232i
            | OpKind::Hfma2R
            | OpKind::Hfma2I
            | OpKind::Hfma2C
            | OpKind::Hfma2Rc
            | OpKind::Hfma232i => {
                let unpack_imm10x2 = |em: &mut Self, raw: u64| -> (u32, u32) {
                    let h0 = (((raw >> 20) & 0x3ff) as u32) << 6;
                    let h1 = ((((raw >> 47) & 0x200) | ((raw >> 30) & 0x1ff)) as u32) << 6;
                    let packed = em.b.const_u32(h0 | (h1 << 16));
                    let v2 = em.b.glsl(em.t_v2f, GLSL_UNPACK_HALF_2X16, &[packed]);
                    let x = em.b.emit_res(OP_COMPOSITE_EXTRACT, em.t_f32, &[v2, 0]);
                    let y = em.b.emit_res(OP_COMPOSITE_EXTRACT, em.t_f32, &[v2, 1]);
                    (x, y)
                };
                let unpack_imm32 = |em: &mut Self, raw: u64| -> (u32, u32) {
                    let packed = em.b.const_u32((raw >> 20) as u32);
                    let v2 = em.b.glsl(em.t_v2f, GLSL_UNPACK_HALF_2X16, &[packed]);
                    let x = em.b.emit_res(OP_COMPOSITE_EXTRACT, em.t_f32, &[v2, 0]);
                    let y = em.b.emit_res(OP_COMPOSITE_EXTRACT, em.t_f32, &[v2, 1]);
                    (x, y)
                };
                let (ofmt, sat, rx, ry) = match inst.kind {
                    OpKind::Hadd2R => {
                        let au = self.read_gpr_u32(inst.ra());
                        let bu = self.read_gpr_u32(inst.rb());
                        let (ax, ay) = unpack_half(self, au, ((inst.raw >> 47) & 3) as u32, ((inst.raw >> 44) & 1) != 0, ((inst.raw >> 43) & 1) != 0);
                        let (bx, by) = unpack_half(self, bu, ((inst.raw >> 28) & 3) as u32, ((inst.raw >> 30) & 1) != 0, ((inst.raw >> 31) & 1) != 0);
                        (
                            ((inst.raw >> 49) & 3) as u32,
                            ((inst.raw >> 32) & 1) != 0,
                            self.b.emit_res(OP_F_ADD, self.t_f32, &[ax, bx]),
                            self.b.emit_res(OP_F_ADD, self.t_f32, &[ay, by]),
                        )
                    }
                    OpKind::Hadd2I => {
                        let au = self.read_gpr_u32(inst.ra());
                        let (ax, ay) = unpack_half(self, au, ((inst.raw >> 47) & 3) as u32, ((inst.raw >> 44) & 1) != 0, ((inst.raw >> 43) & 1) != 0);
                        let (bx, by) = unpack_imm10x2(self, inst.raw);
                        (
                            ((inst.raw >> 49) & 3) as u32,
                            ((inst.raw >> 52) & 1) != 0,
                            self.b.emit_res(OP_F_ADD, self.t_f32, &[ax, bx]),
                            self.b.emit_res(OP_F_ADD, self.t_f32, &[ay, by]),
                        )
                    }
                    OpKind::Hadd2C => {
                        let au = self.read_gpr_u32(inst.ra());
                        let bu = self.load_cbuf_u32(inst.cb_slot(), inst.cb_word_off());
                        let (ax, ay) = unpack_half(self, au, ((inst.raw >> 47) & 3) as u32, ((inst.raw >> 44) & 1) != 0, ((inst.raw >> 43) & 1) != 0);
                        let (bx, by) = unpack_half(self, bu, 1, ((inst.raw >> 54) & 1) != 0, ((inst.raw >> 56) & 1) != 0);
                        (
                            ((inst.raw >> 49) & 3) as u32,
                            ((inst.raw >> 52) & 1) != 0,
                            self.b.emit_res(OP_F_ADD, self.t_f32, &[ax, bx]),
                            self.b.emit_res(OP_F_ADD, self.t_f32, &[ay, by]),
                        )
                    }
                    OpKind::Hadd232i => {
                        let au = self.read_gpr_u32(inst.ra());
                        let (ax, ay) = unpack_half(self, au, ((inst.raw >> 53) & 3) as u32, false, ((inst.raw >> 56) & 1) != 0);
                        let (bx, by) = unpack_imm32(self, inst.raw);
                        (
                            0u32,
                            ((inst.raw >> 52) & 1) != 0,
                            self.b.emit_res(OP_F_ADD, self.t_f32, &[ax, bx]),
                            self.b.emit_res(OP_F_ADD, self.t_f32, &[ay, by]),
                        )
                    }
                    OpKind::Hmul2R => {
                        let au = self.read_gpr_u32(inst.ra());
                        let bu = self.read_gpr_u32(inst.rb());
                        let (ax, ay) = unpack_half(self, au, ((inst.raw >> 47) & 3) as u32, ((inst.raw >> 44) & 1) != 0, false);
                        let (bx, by) = unpack_half(self, bu, ((inst.raw >> 28) & 3) as u32, ((inst.raw >> 30) & 1) != 0, ((inst.raw >> 31) & 1) != 0);
                        (
                            ((inst.raw >> 49) & 3) as u32,
                            ((inst.raw >> 32) & 1) != 0,
                            self.b.emit_res(OP_F_MUL, self.t_f32, &[ax, bx]),
                            self.b.emit_res(OP_F_MUL, self.t_f32, &[ay, by]),
                        )
                    }
                    OpKind::Hmul2I => {
                        let au = self.read_gpr_u32(inst.ra());
                        let (ax, ay) = unpack_half(self, au, ((inst.raw >> 47) & 3) as u32, ((inst.raw >> 44) & 1) != 0, ((inst.raw >> 43) & 1) != 0);
                        let (bx, by) = unpack_imm10x2(self, inst.raw);
                        (
                            ((inst.raw >> 49) & 3) as u32,
                            ((inst.raw >> 52) & 1) != 0,
                            self.b.emit_res(OP_F_MUL, self.t_f32, &[ax, bx]),
                            self.b.emit_res(OP_F_MUL, self.t_f32, &[ay, by]),
                        )
                    }
                    OpKind::Hmul2C => {
                        let au = self.read_gpr_u32(inst.ra());
                        let bu = self.load_cbuf_u32(inst.cb_slot(), inst.cb_word_off());
                        let (ax, ay) = unpack_half(self, au, ((inst.raw >> 47) & 3) as u32, ((inst.raw >> 44) & 1) != 0, false);
                        let (bx, by) = unpack_half(self, bu, 1, ((inst.raw >> 54) & 1) != 0, ((inst.raw >> 43) & 1) != 0);
                        (
                            ((inst.raw >> 49) & 3) as u32,
                            ((inst.raw >> 52) & 1) != 0,
                            self.b.emit_res(OP_F_MUL, self.t_f32, &[ax, bx]),
                            self.b.emit_res(OP_F_MUL, self.t_f32, &[ay, by]),
                        )
                    }
                    OpKind::Hmul232i => {
                        let au = self.read_gpr_u32(inst.ra());
                        let (ax, ay) = unpack_half(self, au, ((inst.raw >> 53) & 3) as u32, false, false);
                        let (bx, by) = unpack_imm32(self, inst.raw);
                        (
                            0u32,
                            ((inst.raw >> 52) & 1) != 0,
                            self.b.emit_res(OP_F_MUL, self.t_f32, &[ax, bx]),
                            self.b.emit_res(OP_F_MUL, self.t_f32, &[ay, by]),
                        )
                    }
                    OpKind::Hfma2R => {
                        let au = self.read_gpr_u32(inst.ra());
                        let bu = self.read_gpr_u32(inst.rb());
                        let cu = self.read_gpr_u32(inst.rc());
                        let (ax, ay) = unpack_half(self, au, ((inst.raw >> 47) & 3) as u32, false, false);
                        let (bx, by) = unpack_half(self, bu, ((inst.raw >> 28) & 3) as u32, false, ((inst.raw >> 31) & 1) != 0);
                        let (cx, cy) = unpack_half(self, cu, ((inst.raw >> 35) & 3) as u32, false, ((inst.raw >> 30) & 1) != 0);
                        (
                            ((inst.raw >> 49) & 3) as u32,
                            ((inst.raw >> 32) & 1) != 0,
                            self.b.glsl(self.t_f32, GLSL_FMA, &[ax, bx, cx]),
                            self.b.glsl(self.t_f32, GLSL_FMA, &[ay, by, cy]),
                        )
                    }
                    OpKind::Hfma2I => {
                        let au = self.read_gpr_u32(inst.ra());
                        let cu = self.read_gpr_u32(inst.rc());
                        let (ax, ay) = unpack_half(self, au, ((inst.raw >> 47) & 3) as u32, false, false);
                        let (bx, by) = unpack_imm10x2(self, inst.raw);
                        let (cx, cy) = unpack_half(self, cu, ((inst.raw >> 53) & 3) as u32, false, ((inst.raw >> 51) & 1) != 0);
                        (
                            ((inst.raw >> 49) & 3) as u32,
                            ((inst.raw >> 52) & 1) != 0,
                            self.b.glsl(self.t_f32, GLSL_FMA, &[ax, bx, cx]),
                            self.b.glsl(self.t_f32, GLSL_FMA, &[ay, by, cy]),
                        )
                    }
                    OpKind::Hfma2C => {
                        let au = self.read_gpr_u32(inst.ra());
                        let bu = self.load_cbuf_u32(inst.cb_slot(), inst.cb_word_off());
                        let cu = self.read_gpr_u32(inst.rc());
                        let (ax, ay) = unpack_half(self, au, ((inst.raw >> 47) & 3) as u32, false, false);
                        let (bx, by) = unpack_half(self, bu, 1, false, ((inst.raw >> 56) & 1) != 0);
                        let (cx, cy) = unpack_half(self, cu, ((inst.raw >> 53) & 3) as u32, false, ((inst.raw >> 51) & 1) != 0);
                        (
                            ((inst.raw >> 49) & 3) as u32,
                            ((inst.raw >> 52) & 1) != 0,
                            self.b.glsl(self.t_f32, GLSL_FMA, &[ax, bx, cx]),
                            self.b.glsl(self.t_f32, GLSL_FMA, &[ay, by, cy]),
                        )
                    }
                    OpKind::Hfma2Rc => {
                        let au = self.read_gpr_u32(inst.ra());
                        let bu = self.read_gpr_u32(inst.rc());
                        let cu = self.load_cbuf_u32(inst.cb_slot(), inst.cb_word_off());
                        let (ax, ay) = unpack_half(self, au, ((inst.raw >> 47) & 3) as u32, false, false);
                        let (bx, by) = unpack_half(self, bu, ((inst.raw >> 53) & 3) as u32, false, ((inst.raw >> 56) & 1) != 0);
                        let (cx, cy) = unpack_half(self, cu, 1, false, ((inst.raw >> 51) & 1) != 0);
                        (
                            ((inst.raw >> 49) & 3) as u32,
                            ((inst.raw >> 52) & 1) != 0,
                            self.b.glsl(self.t_f32, GLSL_FMA, &[ax, bx, cx]),
                            self.b.glsl(self.t_f32, GLSL_FMA, &[ay, by, cy]),
                        )
                    }
                    _ => {
                        // Hfma232i
                        let au = self.read_gpr_u32(inst.ra());
                        let cu = self.read_gpr_u32(inst.rd());
                        let (ax, ay) = unpack_half(self, au, ((inst.raw >> 47) & 3) as u32, false, false);
                        let (bx, by) = unpack_imm32(self, inst.raw);
                        let (cx, cy) = unpack_half(self, cu, 0, false, ((inst.raw >> 51) & 1) != 0);
                        (
                            0u32,
                            false,
                            self.b.glsl(self.t_f32, GLSL_FMA, &[ax, bx, cx]),
                            self.b.glsl(self.t_f32, GLSL_FMA, &[ay, by, cy]),
                        )
                    }
                };
                let rx = self.apply_fsat(rx, sat);
                let ry = self.apply_fsat(ry, sat);
                match ofmt {
                    1 => self.write_gpr_f32(inst, inst.rd(), rx), // F32
                    2 => {
                        // MrgH0: keep old high half
                        let old = self.read_gpr_u32(inst.rd());
                        let v2 = self.b.emit_res(OP_COMPOSITE_CONSTRUCT, self.t_v2f, &[rx, ry]);
                        let p = self.b.glsl(self.t_u32, GLSL_PACK_HALF_2X16, &[v2]);
                        let lo = self.b.const_u32(0x0000_ffff);
                        let hi = self.b.const_u32(0xffff_0000);
                        let a = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[p, lo]);
                        let b = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[old, hi]);
                        let m = self.b.emit_res(OP_BITWISE_OR, self.t_u32, &[a, b]);
                        self.write_gpr_u32(inst, inst.rd(), m);
                    }
                    3 => {
                        // MrgH1: keep old low half
                        let old = self.read_gpr_u32(inst.rd());
                        let v2 = self.b.emit_res(OP_COMPOSITE_CONSTRUCT, self.t_v2f, &[rx, ry]);
                        let p = self.b.glsl(self.t_u32, GLSL_PACK_HALF_2X16, &[v2]);
                        let lo = self.b.const_u32(0x0000_ffff);
                        let hi = self.b.const_u32(0xffff_0000);
                        let a = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[old, lo]);
                        let b = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[p, hi]);
                        let m = self.b.emit_res(OP_BITWISE_OR, self.t_u32, &[a, b]);
                        self.write_gpr_u32(inst, inst.rd(), m);
                    }
                    _ => {
                        let v2 = self.b.emit_res(OP_COMPOSITE_CONSTRUCT, self.t_v2f, &[rx, ry]);
                        let p = self.b.glsl(self.t_u32, GLSL_PACK_HALF_2X16, &[v2]);
                        self.write_gpr_u32(inst, inst.rd(), p);
                    }
                }
            }
            _ => {}
        }
    }

    fn emit_fswzadd(&mut self, inst: &DecodedInst) {
        let pn = ((inst.raw >> 28) & 0xff) as u32;
        // Fragment quad-derivative idiom: SHFL.BFLY(x, 1|2, 0x1c03) -> FSWZADD(t, x, 0x99|0xa5)
        // Lower directly to SPIR-V OpDPdx / OpDPdy for 100% vendor-independent quad accuracy!
        if self.job.stage == Stage::Fragment && inst.is_unconditional() {
            if let Some((src_reg, delta)) = self.quad_shfl_src[inst.ra() as usize] {
                if inst.rb() == src_reg {
                    if delta == 1 && pn == 0b1001_1001 {
                        let x = self.read_gpr_f32(src_reg);
                        let dx = self.b.emit_res(OP_DPDX, self.t_f32, &[x]);
                        self.write_gpr_f32(inst, inst.rd(), dx);
                        return;
                    } else if delta == 2 && pn == 0b1010_0101 {
                        let x = self.read_gpr_f32(src_reg);
                        let dy = self.b.emit_res(OP_DPDY, self.t_f32, &[x]);
                        self.write_gpr_f32(inst, inst.rd(), dy);
                        return;
                    }
                }
            }
        }
        let a = self.read_gpr_f32(inst.ra());
        let b = self.read_gpr_f32(inst.rb());
        let lane = if let Some(lv) = self.var_lane_id {
            self.b.load(self.t_u32, lv)
        } else {
            self.b.const_u32(0)
        };
        let c3 = self.b.const_u32(3);
        let qid = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[lane, c3]);
        let c1 = self.b.const_u32(1);
        let csh = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, self.t_u32, &[qid, c1]);
        let cpn = self.b.const_u32(pn);
        let op_sh = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[cpn, csh]);
        let mode = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[op_sh, c3]);
        // Maxwell FSWZADD per-lane 2-bit mode: 0 = a+b, 1 = a-b, 2 = -a+b, 3 = b
        let neg_a = self.b.emit_res(OP_F_NEGATE, self.t_f32, &[a]);
        let neg_b = self.b.emit_res(OP_F_NEGATE, self.t_f32, &[b]);
        let r0 = self.b.emit_res(OP_F_ADD, self.t_f32, &[a, b]);
        let r1 = self.b.emit_res(OP_F_ADD, self.t_f32, &[a, neg_b]);
        let r2 = self.b.emit_res(OP_F_ADD, self.t_f32, &[neg_a, b]);
        let c0 = self.b.const_u32(0);
        let c2 = self.b.const_u32(2);
        let m0 = self.b.emit_res(OP_I_EQUAL, self.t_bool, &[mode, c0]);
        let m1 = self.b.emit_res(OP_I_EQUAL, self.t_bool, &[mode, c1]);
        let m2 = self.b.emit_res(OP_I_EQUAL, self.t_bool, &[mode, c2]);
        let t1 = self.b.select(self.t_f32, m2, r2, b);
        let t2 = self.b.select(self.t_f32, m1, r1, t1);
        let res = self.b.select(self.t_f32, m0, r0, t2);
        self.write_gpr_f32(inst, inst.rd(), res);
    }

    fn emit_s2r(&mut self, inst: &DecodedInst) {
        let sreg = ((inst.raw >> 20) & 0xff) as u32;
        let val = match sreg {
            0 => self.var_lane_id.map(|v| {
                let raw = self.b.load(self.t_u32, v);
                if self.job.subgroup > 32 {
                    let c31 = self.b.const_u32(31);
                    self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[raw, c31])
                } else {
                    raw
                }
            }).unwrap_or_else(|| self.b.const_u32(0)),
            17 => self.var_invocation_id.map(|v| {
                let i = self.b.load(self.t_i32, v);
                self.b.bitcast(self.t_u32, i)
            }).unwrap_or_else(|| self.b.const_u32(0)),
            18 => self.b.const_f32(1.0), // YDirection
            29 => {
                // SR_INVOCATION_INFO: bits [23:16] = input vertex count for Geometry/Tessellation
                match self.job.stage {
                    Stage::Geometry => {
                        let iv = self.job.gs.as_ref().map(|g| g.input_vertices).unwrap_or(3);
                        self.b.const_u32(iv << 16)
                    }
                    Stage::Vertex => self.b.const_u32(1 << 16),
                    _ => self.b.const_u32(0),
                }
            }
            32 => {
                // TId packed (x | y<<16 | z<<26)
                if let Some(v) = self.var_local_inv_id {
                    let lid = self.b.load(self.t_v3u, v);
                    let x = self.b.emit_res(OP_COMPOSITE_EXTRACT, self.t_u32, &[lid, 0]);
                    let y = self.b.emit_res(OP_COMPOSITE_EXTRACT, self.t_u32, &[lid, 1]);
                    let z = self.b.emit_res(OP_COMPOSITE_EXTRACT, self.t_u32, &[lid, 2]);
                    let c16 = self.b.const_u32(16);
                    let c26 = self.b.const_u32(26);
                    let ys = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, self.t_u32, &[y, c16]);
                    let zs = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, self.t_u32, &[z, c26]);
                    let xy = self.b.emit_res(OP_BITWISE_OR, self.t_u32, &[x, ys]);
                    self.b.emit_res(OP_BITWISE_OR, self.t_u32, &[xy, zs])
                } else {
                    self.b.const_u32(0)
                }
            }
            33..=35 => {
                if let Some(v) = self.var_local_inv_id {
                    let lid = self.b.load(self.t_v3u, v);
                    self.b.emit_res(OP_COMPOSITE_EXTRACT, self.t_u32, &[lid, sreg - 33])
                } else {
                    self.b.const_u32(0)
                }
            }
            37..=39 => {
                if sreg == 37 && self.job.stage == Stage::Mesh && self.job.mesh_as_compute {
                    if let Some(v) = self.var_mesh_wg_index {
                        self.b.load(self.t_u32, v)
                    } else {
                        self.b.const_u32(0)
                    }
                } else if let Some(v) = self.var_workgroup_id {
                    let wid = self.b.load(self.t_v3u, v);
                    self.b.emit_res(OP_COMPOSITE_EXTRACT, self.t_u32, &[wid, sreg - 37])
                } else {
                    self.b.const_u32(0)
                }
            }
            56 => self.load_lane_mask_x(self.var_eq_mask),
            57 => self.load_lane_mask_x(self.var_lt_mask),
            58 => self.load_lane_mask_x(self.var_le_mask),
            59 => self.load_lane_mask_x(self.var_gt_mask),
            60 => self.load_lane_mask_x(self.var_ge_mask),
            _ => self.b.const_u32(0),
        };
        let val_u = if sreg == 18 { self.b.bitcast(self.t_u32, val) } else { val };
        self.write_gpr_u32(inst, inst.rd(), val_u);
    }

    fn extract_warp_ballot(&mut self, v4: u32) -> u32 {
        if self.job.subgroup <= 32 {
            self.b.emit_res(OP_COMPOSITE_EXTRACT, self.t_u32, &[v4, 0])
        } else if self.job.subgroup <= 64 {
            let raw_lane = self.var_lane_id.map(|v| self.b.load(self.t_u32, v))
                .unwrap_or_else(|| self.b.const_u32(0));
            let c0 = self.b.const_u32(0);
            let c32 = self.b.const_u32(32);
            let bit = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[raw_lane, c32]);
            let hi = self.b.emit_res(OP_I_NOT_EQUAL, self.t_bool, &[bit, c0]);
            let lo_w = self.b.emit_res(OP_COMPOSITE_EXTRACT, self.t_u32, &[v4, 0]);
            let hi_w = self.b.emit_res(OP_COMPOSITE_EXTRACT, self.t_u32, &[v4, 1]);
            self.b.select(self.t_u32, hi, hi_w, lo_w)
        } else {
            let raw_lane = self.var_lane_id.map(|v| self.b.load(self.t_u32, v))
                .unwrap_or_else(|| self.b.const_u32(0));
            let c5 = self.b.const_u32(5);
            let word_idx = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[raw_lane, c5]);
            self.b.emit_res(OP_VECTOR_EXTRACT_DYNAMIC, self.t_u32, &[v4, word_idx])
        }
    }

    fn load_lane_mask_x(&mut self, var: Option<u32>) -> u32 {
        if let Some(v) = var {
            let v4 = self.b.load(self.t_v4u, v);
            self.extract_warp_ballot(v4)
        } else {
            self.b.const_u32(0)
        }
    }

    fn emit_vote(&mut self, inst: &DecodedInst) {
        let mode = ((inst.raw >> 48) & 3) as u32;
        let vp_dest = ((inst.raw >> 45) & 7) as u8;
        let sp = self.read_pred(((inst.raw >> 39) & 7) as u8, ((inst.raw >> 42) & 1) != 0);
        let scope = self.b.const_u32(SCOPE_SUBGROUP);
        let ballot_v4 = self.b.emit_res(OP_GROUP_NON_UNIFORM_BALLOT, self.t_v4u, &[scope, sp]);
        let ballot_x = self.extract_warp_ballot(ballot_v4);
        let vpred = if self.job.subgroup <= 32 {
            match mode {
                0 => self.b.emit_res(OP_GROUP_NON_UNIFORM_ALL, self.t_bool, &[scope, sp]),
                1 => self.b.emit_res(OP_GROUP_NON_UNIFORM_ANY, self.t_bool, &[scope, sp]),
                2 => self.b.emit_res(OP_GROUP_NON_UNIFORM_ALL_EQUAL, self.t_bool, &[scope, sp]),
                _ => sp,
            }
        } else {
            let c0 = self.b.const_u32(0);
            match mode {
                0 => {
                    let c_true = self.b.const_bool(true);
                    let act_v4 = self.b.emit_res(OP_GROUP_NON_UNIFORM_BALLOT, self.t_v4u, &[scope, c_true]);
                    let act_x = self.extract_warp_ballot(act_v4);
                    self.b.emit_res(OP_I_EQUAL, self.t_bool, &[ballot_x, act_x])
                }
                1 => self.b.emit_res(OP_I_NOT_EQUAL, self.t_bool, &[ballot_x, c0]),
                2 => {
                    let c_true = self.b.const_bool(true);
                    let act_v4 = self.b.emit_res(OP_GROUP_NON_UNIFORM_BALLOT, self.t_v4u, &[scope, c_true]);
                    let act_x = self.extract_warp_ballot(act_v4);
                    let all_false = self.b.emit_res(OP_I_EQUAL, self.t_bool, &[ballot_x, c0]);
                    let all_true = self.b.emit_res(OP_I_EQUAL, self.t_bool, &[ballot_x, act_x]);
                    self.b.emit_res(OP_LOGICAL_OR, self.t_bool, &[all_false, all_true])
                }
                _ => sp,
            }
        };
        self.write_pred(inst, vp_dest, vpred);
        self.write_gpr_u32(inst, inst.rd(), ballot_x);
    }

    fn emit_redux(&mut self, inst: &DecodedInst) {
        let src_u = self.read_gpr_u32(inst.ra());
        let op = ((inst.raw >> 20) & 7) as u32;
        let scope = self.b.const_u32(SCOPE_SUBGROUP);
        let clustered = self.job.subgroup > 32;
        let c32 = if clustered { self.b.const_u32(32) } else { 0 };
        // GroupOperation::Reduce = 0, GroupOperation::ClusteredReduce = 3 (clusterSize = 32 for 32-lane warp)
        let emit_op = |b: &mut SpirvBuilder, opcode: u16, ty: u32, val: u32| -> u32 {
            if clustered {
                b.emit_res(opcode, ty, &[scope, 3, val, c32])
            } else {
                b.emit_res(opcode, ty, &[scope, 0, val])
            }
        };
        let res_u = match op {
            0 => emit_op(&mut self.b, OP_GROUP_NON_UNIFORM_I_ADD, self.t_u32, src_u),
            1 => emit_op(&mut self.b, OP_GROUP_NON_UNIFORM_U_MIN, self.t_u32, src_u),
            2 => {
                let src_i = self.b.bitcast(self.t_i32, src_u);
                let r_i = emit_op(&mut self.b, OP_GROUP_NON_UNIFORM_S_MIN, self.t_i32, src_i);
                self.b.bitcast(self.t_u32, r_i)
            }
            3 => emit_op(&mut self.b, OP_GROUP_NON_UNIFORM_U_MAX, self.t_u32, src_u),
            4 => {
                let src_i = self.b.bitcast(self.t_i32, src_u);
                let r_i = emit_op(&mut self.b, OP_GROUP_NON_UNIFORM_S_MAX, self.t_i32, src_i);
                self.b.bitcast(self.t_u32, r_i)
            }
            5 => emit_op(&mut self.b, OP_GROUP_NON_UNIFORM_BITWISE_OR, self.t_u32, src_u),
            6 => emit_op(&mut self.b, OP_GROUP_NON_UNIFORM_BITWISE_AND, self.t_u32, src_u),
            _ => emit_op(&mut self.b, OP_GROUP_NON_UNIFORM_BITWISE_XOR, self.t_u32, src_u),
        };
        self.write_gpr_u32(inst, inst.rd(), res_u);
    }

    fn emit_hmma_helper(&mut self) -> u32 {
        let t_v2u = self.b.ty_vec(self.t_u32, 2);
        let p_fn_v2f = self.b.ty_ptr(SC_FUNCTION, self.t_v2f);
        let (fn_id, params, _entry) = self.b.begin_typed_func(
            "hmma_16816_f16",
            t_v2u,
            &[self.t_u32; 8],
        );
        let [a0, a1, a2, a3, b0, b1, c0, c1] = [
            params[0], params[1], params[2], params[3], params[4], params[5], params[6], params[7],
        ];
        let s_var = self.b.local_var(self.p_fn_u32, None);
        let lo_var = self.b.local_var(p_fn_v2f, None);
        let hi_var = self.b.local_var(p_fn_v2f, None);

        let u0 = self.b.const_u32(0);
        let u1 = self.b.const_u32(1);
        let u3 = self.b.const_u32(3);
        let u4 = self.b.const_u32(4);
        let u31 = self.b.const_u32(31);
        let u1c = self.b.const_u32(0x1c);
        let u60 = self.b.const_u32(0x60);
        let scope = self.b.const_u32(SCOPE_SUBGROUP);

        let raw_lane = self
            .var_lane_id
            .map(|v| self.b.load(self.t_u32, v))
            .unwrap_or(u0);
        let lane = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[raw_lane, u31]);
        let wave_hi = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[raw_lane, u60]);
        let g4 = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[lane, u1c]);
        let g4_base = self.b.emit_res(OP_BITWISE_OR, self.t_u32, &[wave_hi, g4]);
        let t = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[lane, u3]);
        let t8 = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, self.t_u32, &[t, u3]);
        let t8_base0 = self.b.emit_res(OP_BITWISE_OR, self.t_u32, &[wave_hi, t8]);
        let t8_base1 = self.b.emit_res(OP_BITWISE_OR, self.t_u32, &[t8_base0, u4]);

        let lo_init = self.b.glsl(self.t_v2f, GLSL_UNPACK_HALF_2X16, &[c0]);
        let hi_init = self.b.glsl(self.t_v2f, GLSL_UNPACK_HALF_2X16, &[c1]);
        self.b.store(lo_var, lo_init);
        self.b.store(hi_var, hi_init);
        self.b.store(s_var, u0);

        let hdr_l = self.b.alloc_id();
        let body_l = self.b.alloc_id();
        let cont_l = self.b.alloc_id();
        let merge_l = self.b.alloc_id();

        self.b.branch(hdr_l);
        self.b.label(hdr_l);
        let s = self.b.load(self.t_u32, s_var);
        let cond = self.b.emit_res(OP_U_LESS_THAN, self.t_bool, &[s, u4]);
        self.b.loop_merge(merge_l, cont_l);
        self.b.branch_cond(cond, body_l, merge_l);

        self.b.label(body_l);
        let from = self.b.emit_res(OP_BITWISE_OR, self.t_u32, &[g4_base, s]);
        let sh_a0 = self.b.emit_res(OP_GROUP_NON_UNIFORM_SHUFFLE, self.t_u32, &[scope, a0, from]);
        let sh_a1 = self.b.emit_res(OP_GROUP_NON_UNIFORM_SHUFFLE, self.t_u32, &[scope, a1, from]);
        let sh_a2 = self.b.emit_res(OP_GROUP_NON_UNIFORM_SHUFFLE, self.t_u32, &[scope, a2, from]);
        let sh_a3 = self.b.emit_res(OP_GROUP_NON_UNIFORM_SHUFFLE, self.t_u32, &[scope, a3, from]);
        let ar0 = self.b.glsl(self.t_v2f, GLSL_UNPACK_HALF_2X16, &[sh_a0]);
        let ar1 = self.b.glsl(self.t_v2f, GLSL_UNPACK_HALF_2X16, &[sh_a1]);
        let ar2 = self.b.glsl(self.t_v2f, GLSL_UNPACK_HALF_2X16, &[sh_a2]);
        let ar3 = self.b.glsl(self.t_v2f, GLSL_UNPACK_HALF_2X16, &[sh_a3]);

        let col0 = self.b.emit_res(OP_BITWISE_OR, self.t_u32, &[t8_base0, s]);
        let sh_b0_0 = self.b.emit_res(OP_GROUP_NON_UNIFORM_SHUFFLE, self.t_u32, &[scope, b0, col0]);
        let sh_b1_0 = self.b.emit_res(OP_GROUP_NON_UNIFORM_SHUFFLE, self.t_u32, &[scope, b1, col0]);
        let bk0_0 = self.b.glsl(self.t_v2f, GLSL_UNPACK_HALF_2X16, &[sh_b0_0]);
        let bk1_0 = self.b.glsl(self.t_v2f, GLSL_UNPACK_HALF_2X16, &[sh_b1_0]);

        let col1 = self.b.emit_res(OP_BITWISE_OR, self.t_u32, &[t8_base1, s]);
        let sh_b0_1 = self.b.emit_res(OP_GROUP_NON_UNIFORM_SHUFFLE, self.t_u32, &[scope, b0, col1]);
        let sh_b1_1 = self.b.emit_res(OP_GROUP_NON_UNIFORM_SHUFFLE, self.t_u32, &[scope, b1, col1]);
        let bk0_1 = self.b.glsl(self.t_v2f, GLSL_UNPACK_HALF_2X16, &[sh_b0_1]);
        let bk1_1 = self.b.glsl(self.t_v2f, GLSL_UNPACK_HALF_2X16, &[sh_b1_1]);

        let p00 = self.b.emit_res(OP_DOT, self.t_f32, &[ar0, bk0_0]);
        let p01 = self.b.emit_res(OP_DOT, self.t_f32, &[ar2, bk1_0]);
        let dlx = self.b.emit_res(OP_F_ADD, self.t_f32, &[p00, p01]);
        let p10 = self.b.emit_res(OP_DOT, self.t_f32, &[ar0, bk0_1]);
        let p11 = self.b.emit_res(OP_DOT, self.t_f32, &[ar2, bk1_1]);
        let dly = self.b.emit_res(OP_F_ADD, self.t_f32, &[p10, p11]);
        let dlo = self.b.emit_res(OP_COMPOSITE_CONSTRUCT, self.t_v2f, &[dlx, dly]);
        let lo_cur = self.b.load(self.t_v2f, lo_var);
        let lo_nxt = self.b.emit_res(OP_F_ADD, self.t_v2f, &[lo_cur, dlo]);
        self.b.store(lo_var, lo_nxt);

        let q00 = self.b.emit_res(OP_DOT, self.t_f32, &[ar1, bk0_0]);
        let q01 = self.b.emit_res(OP_DOT, self.t_f32, &[ar3, bk1_0]);
        let dhx = self.b.emit_res(OP_F_ADD, self.t_f32, &[q00, q01]);
        let q10 = self.b.emit_res(OP_DOT, self.t_f32, &[ar1, bk0_1]);
        let q11 = self.b.emit_res(OP_DOT, self.t_f32, &[ar3, bk1_1]);
        let dhy = self.b.emit_res(OP_F_ADD, self.t_f32, &[q10, q11]);
        let dhi = self.b.emit_res(OP_COMPOSITE_CONSTRUCT, self.t_v2f, &[dhx, dhy]);
        let hi_cur = self.b.load(self.t_v2f, hi_var);
        let hi_nxt = self.b.emit_res(OP_F_ADD, self.t_v2f, &[hi_cur, dhi]);
        self.b.store(hi_var, hi_nxt);

        self.b.branch(cont_l);
        self.b.label(cont_l);
        let s_cur = self.b.load(self.t_u32, s_var);
        let s_nxt = self.b.emit_res(OP_I_ADD, self.t_u32, &[s_cur, u1]);
        self.b.store(s_var, s_nxt);
        self.b.branch(hdr_l);

        self.b.label(merge_l);
        let lo_f = self.b.load(self.t_v2f, lo_var);
        let hi_f = self.b.load(self.t_v2f, hi_var);
        let d0 = self.b.glsl(self.t_u32, GLSL_PACK_HALF_2X16, &[lo_f]);
        let d1 = self.b.glsl(self.t_u32, GLSL_PACK_HALF_2X16, &[hi_f]);
        let ret_v = self.b.emit_res(OP_COMPOSITE_CONSTRUCT, t_v2u, &[d0, d1]);
        self.b.emit(OP_RETURN_VALUE, &[ret_v]);
        self.b.finish_current_func();
        fn_id
    }

    fn emit_hmma(&mut self, inst: &DecodedInst) {
        let Some(fn_id) = self.hmma_fn_id else {
            return;
        };
        let depth_is_8 = ((inst.raw >> 48) & 1) != 0;
        let rd = inst.rd();
        let ra = inst.ra();
        let rb = inst.rb();
        let rc = inst.rc();
        let u0 = self.b.const_u32(0);
        let a0 = self.read_gpr_u32(ra);
        let a1 = self.read_gpr_u32(ra.saturating_add(1));
        let (a2, a3) = if depth_is_8 {
            (u0, u0)
        } else {
            (
                self.read_gpr_u32(ra.saturating_add(2)),
                self.read_gpr_u32(ra.saturating_add(3)),
            )
        };
        let b0 = self.read_gpr_u32(rb);
        let b1 = if depth_is_8 {
            u0
        } else {
            self.read_gpr_u32(rb.saturating_add(1))
        };
        let (c0, c1) = if rc == RZ {
            (u0, u0)
        } else {
            (self.read_gpr_u32(rc), self.read_gpr_u32(rc.saturating_add(1)))
        };
        let t_v2u = self.b.ty_vec(self.t_u32, 2);
        let res = self.b.emit_res(
            OP_FUNCTION_CALL,
            t_v2u,
            &[fn_id, a0, a1, a2, a3, b0, b1, c0, c1],
        );
        let d0 = self.b.emit_res(OP_COMPOSITE_EXTRACT, self.t_u32, &[res, 0]);
        let d1 = self.b.emit_res(OP_COMPOSITE_EXTRACT, self.t_u32, &[res, 1]);
        self.write_gpr_u32(inst, rd, d0);
        self.write_gpr_u32(inst, rd.saturating_add(1), d1);
    }

    fn emit_shfl(&mut self, inst: &DecodedInst) {
        // Exact Maxwell SHFL (Idx / Up / Down / Bfly) with clamp, segMask, 64-wide subgroup safety,
        // safe in-bounds shuffle index (preventing undefined/NaN reads on out-of-bounds lanes),
        // constant folding for immediate b/c, and accurate dst_p validity output.
        let mode = ((inst.raw >> 30) & 3) as u32;
        let b_fix = ((inst.raw >> 28) & 1) != 0;
        let c_fix = ((inst.raw >> 29) & 1) != 0;
        let dst_p = ((inst.raw >> 48) & 7) as u8;
        let val = self.read_gpr_u32(inst.ra());
        let c31 = self.b.const_u32(31);
        let c_wave = self.b.const_u32(0x60);

        let delta_imm = if b_fix {
            Some(((inst.raw >> 20) & 0x1f) as u32)
        } else {
            None
        };
        let c_imm = if c_fix {
            Some(((inst.raw >> 34) & 0x1fff) as u32)
        } else {
            None
        };

        let delta = match delta_imm {
            Some(d) => self.b.const_u32(d),
            None => {
                let sb = self.read_gpr_u32(inst.rb());
                self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[sb, c31])
            }
        };

        let raw_lane = self
            .var_lane_id
            .map(|v| self.b.load(self.t_u32, v))
            .unwrap_or_else(|| self.b.const_u32(0));
        let lane = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[raw_lane, c31]);
        let wave_hi = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[raw_lane, c_wave]);

        let (min_tid_opt, inv_seg_opt, max_tid) = match c_imm {
            Some(ci) => {
                let clamp_v = ci & 31;
                let seg_v = (ci >> 8) & 31;
                let inv_v = !seg_v;
                if seg_v == 0 {
                    (None, None, self.b.const_u32(clamp_v))
                } else {
                    let c_seg = self.b.const_u32(seg_v);
                    let mt = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[lane, c_seg]);
                    let cm = clamp_v & inv_v;
                    let max_t = if cm == 0 {
                        mt
                    } else {
                        let c_cm = self.b.const_u32(cm);
                        self.b.emit_res(OP_BITWISE_OR, self.t_u32, &[c_cm, mt])
                    };
                    (Some(mt), Some(self.b.const_u32(inv_v)), max_t)
                }
            }
            None => {
                let src_c = self.read_gpr_u32(inst.rc());
                let c8 = self.b.const_u32(8);
                let clamp = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[src_c, c31]);
                let seg_sh = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[src_c, c8]);
                let seg_mask = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[seg_sh, c31]);
                let inv_seg = self.b.emit_res(OP_NOT, self.t_u32, &[seg_mask]);
                let min_tid = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[lane, seg_mask]);
                let clamp_masked = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[clamp, inv_seg]);
                let max_t = self.b.emit_res(OP_BITWISE_OR, self.t_u32, &[clamp_masked, min_tid]);
                (Some(min_tid), Some(inv_seg), max_t)
            }
        };

        let (src_tid, valid) = match mode {
            0 => {
                // Idx
                let tid = match (min_tid_opt, inv_seg_opt) {
                    (None, None) => delta,
                    (Some(mt), Some(inv_seg)) => {
                        let d_masked = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[delta, inv_seg]);
                        self.b.emit_res(OP_BITWISE_OR, self.t_u32, &[d_masked, mt])
                    }
                    _ => delta,
                };
                let ok = self.b.emit_res(OP_U_LESS_THAN_EQUAL, self.t_bool, &[tid, max_tid]);
                (tid, ok)
            }
            1 => {
                // Up: src_tid = lane - delta; valid = (int)src_tid >= (int)max_tid
                let tid = self.b.emit_res(OP_I_SUB, self.t_u32, &[lane, delta]);
                let tid_i = self.b.bitcast(self.t_i32, tid);
                let min_i = self.b.bitcast(self.t_i32, max_tid);
                let ok = self.b.emit_res(OP_S_GREATER_THAN_EQUAL, self.t_bool, &[tid_i, min_i]);
                (tid, ok)
            }
            2 => {
                // Down: src_tid = lane + delta; valid = src_tid <= max_tid
                let tid = self.b.emit_res(OP_I_ADD, self.t_u32, &[lane, delta]);
                let ok = self.b.emit_res(OP_U_LESS_THAN_EQUAL, self.t_bool, &[tid, max_tid]);
                (tid, ok)
            }
            _ => {
                // Bfly: src_tid = lane ^ delta; valid = src_tid <= max_tid
                let tid = self.b.emit_res(OP_BITWISE_XOR, self.t_u32, &[lane, delta]);
                let ok = self.b.emit_res(OP_U_LESS_THAN_EQUAL, self.t_bool, &[tid, max_tid]);
                (tid, ok)
            }
        };

        let tid_lo = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[src_tid, c31]);
        let tid_full = self.b.emit_res(OP_BITWISE_OR, self.t_u32, &[wave_hi, tid_lo]);
        let safe_idx = self.b.select(self.t_u32, valid, tid_full, raw_lane);
        let scope = self.b.const_u32(SCOPE_SUBGROUP);
        let shfl = self.b.emit_res(OP_GROUP_NON_UNIFORM_SHUFFLE, self.t_u32, &[scope, val, safe_idx]);
        let res = self.b.select(self.t_u32, valid, shfl, val);
        self.write_gpr_u32(inst, inst.rd(), res);
        if self.job.stage == Stage::Fragment
            && inst.is_unconditional()
            && mode == 3
            && b_fix
            && c_fix
            && inst.rd() != RZ
            && inst.ra() != RZ
            && inst.rd() != inst.ra()
        {
            let delta_imm = ((inst.raw >> 20) & 0x1f) as u32;
            let c_imm = ((inst.raw >> 34) & 0x1fff) as u32;
            if (delta_imm == 1 || delta_imm == 2) && c_imm == 0x1c03 {
                self.quad_shfl_src[inst.rd() as usize] = Some((inst.ra(), delta_imm));
            }
        }
        if dst_p < PT {
            self.write_pred(inst, dst_p, valid);
        }
    }

    // ---- Memory Instructions ----

    fn emit_ldc(&mut self, inst: &DecodedInst) {
        let slot = ((inst.raw >> 36) & 0x1f) as u32;
        let byte_off = ((inst.raw >> 20) & 0xffff) as u32;
        let ls_size = ((inst.raw >> 48) & 7) as u32;
        let cnt = match ls_size { 5 => 2u32, 6 => 4u32, _ => 1u32 };
        let base_reg = inst.ra();
        // Read base address register ONCE before writing Rd..Rd+cnt so multi-word
        // LDC.64/LDC.128 with Rd <= Ra < Rd+cnt (e.g. `LDC.64 R12, c[1][R12]`)
        // never clobbers its own address register on word 0.
        let ra = if base_reg != RZ {
            self.read_gpr_u32(base_reg)
        } else {
            0
        };

        for i in 0..cnt {
            let dst = inst.rd().saturating_add(i as u8);
            if dst >= RZ {
                break;
            }
            if base_reg == RZ && ls_size >= 4 {
                let b = byte_off.wrapping_add(i * 4);
                let woff = b >> 2;
                if !(self.job.stage == Stage::Vertex && slot == 0 && (0x190..=0x192).contains(&woff)) {
                    let f = self.load_cbuf_f32(slot, woff);
                    self.write_gpr_f32(inst, dst, f);
                    continue;
                }
            }
            let val = if base_reg == RZ {
                let b = byte_off.wrapping_add(i * 4);
                let w = self.load_cbuf_u32(slot, b >> 2);
                self.extract_subword(w, ls_size, b & 3)
            } else {
                let signed_off = ((byte_off as u16) as i16) as i32 as u32;
                let coff = self.b.const_u32(signed_off.wrapping_add(i * 4));
                let addr = self.b.emit_res(OP_I_ADD, self.t_u32, &[ra, coff]);
                let c2 = self.b.const_u32(2);
                let widx = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[addr, c2]);
                let w = self.load_cbuf_dyn_u32(slot, widx);
                if ls_size < 4 {
                    let c3 = self.b.const_u32(3);
                    let bo = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[addr, c3]);
                    self.extract_subword_dyn(w, ls_size, bo)
                } else {
                    w
                }
            };
            self.write_gpr_u32(inst, dst, val);
        }
    }

    fn extract_subword(&mut self, w: u32, ls_size: u32, byte_in_word: u32) -> u32 {
        match ls_size {
            0 => {
                let o = self.b.const_i32((byte_in_word * 8) as i32);
                let c = self.b.const_i32(8);
                self.b.emit_res(OP_BITFIELD_U_EXTRACT, self.t_u32, &[w, o, c])
            }
            1 => {
                let wi = self.b.bitcast(self.t_i32, w);
                let o = self.b.const_i32((byte_in_word * 8) as i32);
                let c = self.b.const_i32(8);
                let r = self.b.emit_res(OP_BITFIELD_S_EXTRACT, self.t_i32, &[wi, o, c]);
                self.b.bitcast(self.t_u32, r)
            }
            2 => {
                let o = self.b.const_i32(((byte_in_word & 2) * 8) as i32);
                let c = self.b.const_i32(16);
                self.b.emit_res(OP_BITFIELD_U_EXTRACT, self.t_u32, &[w, o, c])
            }
            3 => {
                let wi = self.b.bitcast(self.t_i32, w);
                let o = self.b.const_i32(((byte_in_word & 2) * 8) as i32);
                let c = self.b.const_i32(16);
                let r = self.b.emit_res(OP_BITFIELD_S_EXTRACT, self.t_i32, &[wi, o, c]);
                self.b.bitcast(self.t_u32, r)
            }
            _ => w,
        }
    }

    fn extract_subword_dyn(&mut self, w: u32, ls_size: u32, byte_in_word: u32) -> u32 {
        let c3 = self.b.const_u32(3);
        let bit_off = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, self.t_u32, &[byte_in_word, c3]);
        let bo_i = self.b.bitcast(self.t_i32, bit_off);
        match ls_size {
            0 => {
                let c = self.b.const_i32(8);
                self.b.emit_res(OP_BITFIELD_U_EXTRACT, self.t_u32, &[w, bo_i, c])
            }
            1 => {
                let wi = self.b.bitcast(self.t_i32, w);
                let c = self.b.const_i32(8);
                let r = self.b.emit_res(OP_BITFIELD_S_EXTRACT, self.t_i32, &[wi, bo_i, c]);
                self.b.bitcast(self.t_u32, r)
            }
            2 => {
                let c = self.b.const_i32(16);
                self.b.emit_res(OP_BITFIELD_U_EXTRACT, self.t_u32, &[w, bo_i, c])
            }
            3 => {
                let wi = self.b.bitcast(self.t_i32, w);
                let c = self.b.const_i32(16);
                let r = self.b.emit_res(OP_BITFIELD_S_EXTRACT, self.t_i32, &[wi, bo_i, c]);
                self.b.bitcast(self.t_u32, r)
            }
            _ => w,
        }
    }

    fn compute_global_addr(&mut self, inst: &DecodedInst, ext: bool, imm: i32) -> (u32, u32) {
        let ra = inst.ra();
        let lo0 = self.read_gpr_u32(ra);
        let hi0 = if ext && ra < 254 {
            self.read_gpr_u32(ra + 1)
        } else {
            self.b.const_u32(0)
        };
        if imm == 0 {
            return (lo0, hi0);
        }
        let c_imm = self.b.const_u32(imm as u32);
        let lo = self.b.emit_res(OP_I_ADD, self.t_u32, &[lo0, c_imm]);
        if !ext {
            return (lo, hi0);
        }
        let carry_b = self.b.emit_res(OP_U_LESS_THAN, self.t_bool, &[lo, c_imm]);
        let c1 = self.b.const_u32(1);
        let c0 = self.b.const_u32(0);
        let carry = self.b.select(self.t_u32, carry_b, c1, c0);
        let mut hi = hi0;
        if imm < 0 {
            let cm1 = self.b.const_u32(0xffff_ffff);
            hi = self.b.emit_res(OP_I_ADD, self.t_u32, &[hi, cm1]);
        }
        hi = self.b.emit_res(OP_I_ADD, self.t_u32, &[hi, carry]);
        (lo, hi)
    }

    fn emit_ldg(&mut self, inst: &DecodedInst) {
        let ls_size = ((inst.raw >> 48) & 7) as u32;
        let ext = ((inst.raw >> 45) & 1) != 0;
        let imm = (((inst.raw >> 20) as i32) << 8) >> 8;
        let cnt = match ls_size { 5 => 2u32, 6 | 7 => 4u32, _ => 1u32 };

        let sb_list = self.res.inst_sbufs.get(&inst.addr).cloned().unwrap_or_default();
        if sb_list.is_empty() {
            for i in 0..cnt {
                let c0 = self.b.const_u32(0);
                self.write_gpr_u32(inst, inst.rd().saturating_add(i as u8), c0);
            }
            return;
        }

        if self.job.mkw_mode && sb_list.len() == 1 {
            // Direct single-SSBO fast path (matches legacy sm86/translate/glsl/mem.py):
            // zero OpArrayLength (eliminates NVIDIA RTX 5070 Ti RM-28 illegal encoding when
            // paired with flags:2 cbuf_w SSBOs), zero nested branches, and keeps SSA hot.
            let sb_idx = sb_list[0];
            let sb = self.res.sbufs[sb_idx].clone();
            let sb_var = self.sbuf_vars[sb_idx];
            if ls_size != 2 && ls_size != 3 {
                self.with_guard_linear(inst, |em| {
                    let (addr_lo, _) = em.compute_global_addr(inst, ext, imm);
                    let mut base_lo = em.load_cbuf_u32(sb.cb_slot, sb.cb_offset);
                    if let Some(align) = em.job.sbuf_align {
                        if align >= 4 {
                            let cm = em.b.const_u32(!(align - 1));
                            base_lo = em.b.emit_res(OP_BITWISE_AND, em.t_u32, &[base_lo, cm]);
                        }
                    }
                    let delta_lo = em.b.emit_res(OP_I_SUB, em.t_u32, &[addr_lo, base_lo]);
                    let c2 = em.b.const_u32(2);
                    let word_base = em.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, em.t_u32, &[delta_lo, c2]);
                    let byte_off = if ls_size < 4 {
                        let c3 = em.b.const_u32(3);
                        em.b.emit_res(OP_BITWISE_AND, em.t_u32, &[delta_lo, c3])
                    } else {
                        0
                    };
                    let ssbo_sc = em.ssbo_storage_class();
                    let ptr_u = em.b.ty_ptr(ssbo_sc, em.t_u32);
                    let ci0 = em.b.const_i32(0);
                    let mut loaded = [0u32; 4];
                    for i in 0..cnt {
                        let wi = if i == 0 {
                            word_base
                        } else {
                            let ci = em.b.const_u32(i);
                            em.b.emit_res(OP_I_ADD, em.t_u32, &[word_base, ci])
                        };
                        let p = em.b.access_chain(ptr_u, sb_var, &[ci0, wi]);
                        let w = em.b.load(em.t_u32, p);
                        loaded[i as usize] = if ls_size < 4 {
                            em.extract_subword_dyn(w, ls_size, byte_off)
                        } else {
                            w
                        };
                    }
                    for i in 0..cnt as usize {
                        em.write_gpr_u32_uncond(inst.rd().saturating_add(i as u8), loaded[i]);
                    }
                });
            } else {
                self.with_guard(inst, |em| {
                    let (addr_lo, _) = em.compute_global_addr(inst, ext, imm);
                    let mut base_lo = em.load_cbuf_u32(sb.cb_slot, sb.cb_offset);
                    if let Some(align) = em.job.sbuf_align {
                        if align >= 4 {
                            let cm = em.b.const_u32(!(align - 1));
                            base_lo = em.b.emit_res(OP_BITWISE_AND, em.t_u32, &[base_lo, cm]);
                        }
                    }
                    let delta_lo = em.b.emit_res(OP_I_SUB, em.t_u32, &[addr_lo, base_lo]);
                    let c2 = em.b.const_u32(2);
                    let c3 = em.b.const_u32(3);
                    let wi = em.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, em.t_u32, &[delta_lo, c2]);
                    let byte_off = em.b.emit_res(OP_BITWISE_AND, em.t_u32, &[delta_lo, c3]);
                    let ssbo_sc = em.ssbo_storage_class();
                    let ptr_u = em.b.ty_ptr(ssbo_sc, em.t_u32);
                    let ci0 = em.b.const_i32(0);
                    let p = em.b.access_chain(ptr_u, sb_var, &[ci0, wi]);
                    let crossing = em.b.emit_res(OP_I_EQUAL, em.t_bool, &[byte_off, c3]);
                    let c0_u = em.b.const_u32(0);
                    let res_v = em.b.local_var(em.p_fn_u32, Some(c0_u));
                    let cross_l = em.b.alloc_id();
                    let single_l = em.b.alloc_id();
                    let done_l = em.b.alloc_id();
                    em.b.selection_merge(done_l);
                    em.b.branch_cond(crossing, cross_l, single_l);
                    em.b.label(cross_l);
                    let low_w = em.b.load(em.t_u32, p);
                    let c1 = em.b.const_u32(1);
                    let wi1 = em.b.emit_res(OP_I_ADD, em.t_u32, &[wi, c1]);
                    let p1 = em.b.access_chain(ptr_u, sb_var, &[ci0, wi1]);
                    let next_w = em.b.load(em.t_u32, p1);
                    let c24 = em.b.const_u32(24);
                    let c8 = em.b.const_u32(8);
                    let cff = em.b.const_u32(0xff);
                    let lo_b = em.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, em.t_u32, &[low_w, c24]);
                    let hi_m = em.b.emit_res(OP_BITWISE_AND, em.t_u32, &[next_w, cff]);
                    let hi_b = em.b.emit_res(OP_SHIFT_LEFT_LOGICAL, em.t_u32, &[hi_m, c8]);
                    let mut comb = em.b.emit_res(OP_BITWISE_OR, em.t_u32, &[lo_b, hi_b]);
                    if ls_size == 3 {
                        let ci0_e = em.b.const_i32(0);
                        let ci16_e = em.b.const_i32(16);
                        let comb_i = em.b.bitcast(em.t_i32, comb);
                        let sx = em.b.emit_res(OP_BITFIELD_S_EXTRACT, em.t_i32, &[comb_i, ci0_e, ci16_e]);
                        comb = em.b.bitcast(em.t_u32, sx);
                    }
                    em.b.store(res_v, comb);
                    em.b.branch(done_l);
                    em.b.label(single_l);
                    let sw = em.b.load(em.t_u32, p);
                    let ex = em.extract_subword_dyn(sw, ls_size, byte_off);
                    em.b.store(res_v, ex);
                    em.b.branch(done_l);
                    em.b.label(done_l);
                    let v = em.b.load(em.t_u32, res_v);
                    em.write_gpr_u32_uncond(inst.rd(), v);
                });
            }
            return;
        }

        self.with_guard(inst, |em| {
            let (addr_lo, addr_hi) = em.compute_global_addr(inst, ext, imm);
            let mut dst_temps = [0u32; 4];
            let c0 = em.b.const_u32(0);
            for i in 0..cnt as usize {
                dst_temps[i] = em.b.local_var(em.p_fn_u32, Some(c0));
                em.b.store(dst_temps[i], c0);
            }
            let cf = em.b.const_bool(false);
            let matched = em.b.local_var(em.p_fn_bool, Some(cf));
            em.b.store(matched, cf);

            for &sb_idx in &sb_list {
                let sb = em.res.sbufs[sb_idx].clone();
                let sb_var = em.sbuf_vars[sb_idx];
                let (word_base, in_range, byte_off, arr_len) = em.check_sbuf_bounds(&sb, sb_var, addr_lo, addr_hi, ext, ls_size);
                let not_matched = {
                    let m = em.b.load(em.t_bool, matched);
                    em.b.emit_res(OP_LOGICAL_NOT, em.t_bool, &[m])
                };
                let do_it = em.b.emit_res(OP_LOGICAL_AND, em.t_bool, &[not_matched, in_range]);
                let then_l = em.b.alloc_id();
                let merge_l = em.b.alloc_id();
                em.b.selection_merge(merge_l);
                em.b.branch_cond(do_it, then_l, merge_l);
                em.b.label(then_l);
                let ct = em.b.const_bool(true);
                em.b.store(matched, ct);
                let ssbo_sc = em.ssbo_storage_class();
                let ptr_u = em.b.ty_ptr(ssbo_sc, em.t_u32);
                let ci0 = em.b.const_i32(0);
                for i in 0..cnt {
                    let wi = if i == 0 {
                        word_base
                    } else {
                        let ci = em.b.const_u32(i);
                        em.b.emit_res(OP_I_ADD, em.t_u32, &[word_base, ci])
                    };
                    let ok_i = em.b.emit_res(OP_U_LESS_THAN, em.t_bool, &[wi, arr_len]);
                    let tl2 = em.b.alloc_id();
                    let ml2 = em.b.alloc_id();
                    em.b.selection_merge(ml2);
                    em.b.branch_cond(ok_i, tl2, ml2);
                    em.b.label(tl2);
                    let p = em.b.access_chain(ptr_u, sb_var, &[ci0, wi]);
                    let w = if ls_size == 2 || ls_size == 3 {
                        // Guarded U16/S16 load: if byte_off == 3, combine high byte of wi with low byte of wi+1.
                        let c3 = em.b.const_u32(3);
                        let crossing = em.b.emit_res(OP_I_EQUAL, em.t_bool, &[byte_off, c3]);
                        let c0_u = em.b.const_u32(0);
                        let res_v = em.b.local_var(em.p_fn_u32, Some(c0_u));
                        let cross_l = em.b.alloc_id();
                        let single_l = em.b.alloc_id();
                        let done_l = em.b.alloc_id();
                        em.b.selection_merge(done_l);
                        em.b.branch_cond(crossing, cross_l, single_l);
                        em.b.label(cross_l);
                        let low_w = em.b.load(em.t_u32, p);
                        let c1 = em.b.const_u32(1);
                        let wi1 = em.b.emit_res(OP_I_ADD, em.t_u32, &[wi, c1]);
                        let p1 = em.b.access_chain(ptr_u, sb_var, &[ci0, wi1]);
                        let next_w = em.b.load(em.t_u32, p1);
                        let c24 = em.b.const_u32(24);
                        let c8 = em.b.const_u32(8);
                        let cff = em.b.const_u32(0xff);
                        let lo_b = em.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, em.t_u32, &[low_w, c24]);
                        let hi_m = em.b.emit_res(OP_BITWISE_AND, em.t_u32, &[next_w, cff]);
                        let hi_b = em.b.emit_res(OP_SHIFT_LEFT_LOGICAL, em.t_u32, &[hi_m, c8]);
                        let mut comb = em.b.emit_res(OP_BITWISE_OR, em.t_u32, &[lo_b, hi_b]);
                        if ls_size == 3 {
                            let ci0_e = em.b.const_i32(0);
                            let ci16_e = em.b.const_i32(16);
                            let comb_i = em.b.bitcast(em.t_i32, comb);
                            let sx = em.b.emit_res(OP_BITFIELD_S_EXTRACT, em.t_i32, &[comb_i, ci0_e, ci16_e]);
                            comb = em.b.bitcast(em.t_u32, sx);
                        }
                        em.b.store(res_v, comb);
                        em.b.branch(done_l);
                        em.b.label(single_l);
                        let sw = em.b.load(em.t_u32, p);
                        let ex = em.extract_subword_dyn(sw, ls_size, byte_off);
                        em.b.store(res_v, ex);
                        em.b.branch(done_l);
                        em.b.label(done_l);
                        em.b.load(em.t_u32, res_v)
                    } else if ls_size < 4 {
                        let sw = em.b.load(em.t_u32, p);
                        em.extract_subword_dyn(sw, ls_size, byte_off)
                    } else {
                        em.b.load(em.t_u32, p)
                    };
                    em.b.store(dst_temps[i as usize], w);
                    em.b.branch(ml2);
                    em.b.label(ml2);
                }
                em.b.branch(merge_l);
                em.b.label(merge_l);
            }

            for i in 0..cnt as usize {
                let v = em.b.load(em.t_u32, dst_temps[i]);
                em.write_gpr_u32_uncond(inst.rd().saturating_add(i as u8), v);
            }
        });
    }

    fn emit_stg(&mut self, inst: &DecodedInst) {
        let ls_size = ((inst.raw >> 48) & 7) as u32;
        let ext = ((inst.raw >> 45) & 1) != 0;
        let imm = (((inst.raw >> 20) as i32) << 8) >> 8;
        let cnt = match ls_size { 5 => 2u32, 6 => 4u32, _ => 1u32 };
        let sb_list = self.res.inst_sbufs.get(&inst.addr).cloned().unwrap_or_default();
        if sb_list.is_empty() {
            return;
        }

        let is_first_store = self.first_store_const.is_some()
            && self.res.first_store_addrs.contains(&inst.addr);
        let was_ssa_on = self.ssa_cache_on;
        if was_ssa_on && (is_first_store || Some(inst.addr) == self.res.first_store_last_addr) {
            self.flush_and_clear_ssa();
            self.ssa_cache_on = false;
        }
        let fs_skip_merge = if is_first_store {
            let fs = self.first_store_const.unwrap();
            let c2 = self.b.const_u32(2);
            let run_store = self.b.emit_res(OP_I_NOT_EQUAL, self.t_bool, &[fs, c2]);
            let then_l = self.b.alloc_id();
            let merge_l = self.b.alloc_id();
            self.b.selection_merge(merge_l);
            self.b.branch_cond(run_store, then_l, merge_l);
            self.b.label(then_l);
            Some(merge_l)
        } else {
            None
        };

        if self.job.mkw_mode && sb_list.len() == 1 {
            let sb_idx = sb_list[0];
            let sb = self.res.sbufs[sb_idx].clone();
            let sb_var = self.sbuf_vars[sb_idx];
            if ls_size >= 4 {
                self.with_guard_linear(inst, |em| {
                    let (addr_lo, _) = em.compute_global_addr(inst, ext, imm);
                    let mut vals = [0u32; 4];
                    for i in 0..cnt as usize {
                        vals[i] = em.read_gpr_u32(inst.rd().saturating_add(i as u8));
                    }
                    let mut base_lo = em.load_cbuf_u32(sb.cb_slot, sb.cb_offset);
                    if let Some(align) = em.job.sbuf_align {
                        if align >= 4 {
                            let cm = em.b.const_u32(!(align - 1));
                            base_lo = em.b.emit_res(OP_BITWISE_AND, em.t_u32, &[base_lo, cm]);
                        }
                    }
                    let delta_lo = em.b.emit_res(OP_I_SUB, em.t_u32, &[addr_lo, base_lo]);
                    let c2 = em.b.const_u32(2);
                    let word_base = em.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, em.t_u32, &[delta_lo, c2]);
                    let ssbo_sc = em.ssbo_storage_class();
                    let ptr_u = em.b.ty_ptr(ssbo_sc, em.t_u32);
                    let ci0 = em.b.const_i32(0);
                    for i in 0..cnt {
                        let wi = if i == 0 {
                            word_base
                        } else {
                            let ci = em.b.const_u32(i);
                            em.b.emit_res(OP_I_ADD, em.t_u32, &[word_base, ci])
                        };
                        let p = em.b.access_chain(ptr_u, sb_var, &[ci0, wi]);
                        em.b.store(p, vals[i as usize]);
                    }
                });
            } else {
                self.with_guard(inst, |em| {
                    let (addr_lo, _) = em.compute_global_addr(inst, ext, imm);
                    let v_u = em.read_gpr_u32(inst.rd());
                    let mut base_lo = em.load_cbuf_u32(sb.cb_slot, sb.cb_offset);
                    if let Some(align) = em.job.sbuf_align {
                        if align >= 4 {
                            let cm = em.b.const_u32(!(align - 1));
                            base_lo = em.b.emit_res(OP_BITWISE_AND, em.t_u32, &[base_lo, cm]);
                        }
                    }
                    let delta_lo = em.b.emit_res(OP_I_SUB, em.t_u32, &[addr_lo, base_lo]);
                    let c2 = em.b.const_u32(2);
                    let c3 = em.b.const_u32(3);
                    let wi = em.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, em.t_u32, &[delta_lo, c2]);
                    let byte_off = em.b.emit_res(OP_BITWISE_AND, em.t_u32, &[delta_lo, c3]);
                    let ssbo_sc = em.ssbo_storage_class();
                    let ptr_u = em.b.ty_ptr(ssbo_sc, em.t_u32);
                    let ci0 = em.b.const_i32(0);
                    let p = em.b.access_chain(ptr_u, sb_var, &[ci0, wi]);
                    if ls_size == 2 || ls_size == 3 {
                        let crossing = em.b.emit_res(OP_I_EQUAL, em.t_bool, &[byte_off, c3]);
                        let cross_l = em.b.alloc_id();
                        let single_l = em.b.alloc_id();
                        let done_l = em.b.alloc_id();
                        em.b.selection_merge(done_l);
                        em.b.branch_cond(crossing, cross_l, single_l);
                        em.b.label(cross_l);
                        let _ = em.emit_atomic_cas_loop(p, SCOPE_DEVICE, |em2, mem_v| {
                            let o24 = em2.b.const_i32(24);
                            let c8 = em2.b.const_i32(8);
                            em2.b.emit_res(OP_BITFIELD_INSERT, em2.t_u32, &[mem_v, v_u, o24, c8])
                        });
                        let c1 = em.b.const_u32(1);
                        let wi1 = em.b.emit_res(OP_I_ADD, em.t_u32, &[wi, c1]);
                        let p1 = em.b.access_chain(ptr_u, sb_var, &[ci0, wi1]);
                        let c8_u = em.b.const_u32(8);
                        let hi_byte = em.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, em.t_u32, &[v_u, c8_u]);
                        let _ = em.emit_atomic_cas_loop(p1, SCOPE_DEVICE, |em2, mem_v| {
                            let o0 = em2.b.const_i32(0);
                            let c8 = em2.b.const_i32(8);
                            em2.b.emit_res(OP_BITFIELD_INSERT, em2.t_u32, &[mem_v, hi_byte, o0, c8])
                        });
                        em.b.branch(done_l);
                        em.b.label(single_l);
                        let _ = em.emit_atomic_cas_loop(p, SCOPE_DEVICE, |em2, mem_v| {
                            em2.insert_subword_dyn(mem_v, v_u, ls_size, byte_off)
                        });
                        em.b.branch(done_l);
                        em.b.label(done_l);
                    } else {
                        let _ = em.emit_atomic_cas_loop(p, SCOPE_DEVICE, |em2, mem_v| {
                            em2.insert_subword_dyn(mem_v, v_u, ls_size, byte_off)
                        });
                    }
                });
            }
        } else {
        self.with_guard(inst, |em| {
            let (addr_lo, addr_hi) = em.compute_global_addr(inst, ext, imm);
            let mut vals = [0u32; 4];
            for i in 0..cnt as usize {
                vals[i] = em.read_gpr_u32(inst.rd().saturating_add(i as u8));
            }
            let cf = em.b.const_bool(false);
            let matched = em.b.local_var(em.p_fn_bool, Some(cf));
            em.b.store(matched, cf);

            for &sb_idx in &sb_list {
                let sb = em.res.sbufs[sb_idx].clone();
                let sb_var = em.sbuf_vars[sb_idx];
                let (word_base, in_range, byte_off, arr_len) = em.check_sbuf_bounds(&sb, sb_var, addr_lo, addr_hi, ext, ls_size);
                let not_matched = {
                    let m = em.b.load(em.t_bool, matched);
                    em.b.emit_res(OP_LOGICAL_NOT, em.t_bool, &[m])
                };
                let do_it = em.b.emit_res(OP_LOGICAL_AND, em.t_bool, &[not_matched, in_range]);
                let then_l = em.b.alloc_id();
                let merge_l = em.b.alloc_id();
                em.b.selection_merge(merge_l);
                em.b.branch_cond(do_it, then_l, merge_l);
                em.b.label(then_l);
                let ct = em.b.const_bool(true);
                em.b.store(matched, ct);
                let ssbo_sc = em.ssbo_storage_class();
                let ptr_u = em.b.ty_ptr(ssbo_sc, em.t_u32);
                let ci0 = em.b.const_i32(0);
                for i in 0..cnt {
                    let wi = if i == 0 {
                        word_base
                    } else {
                        let ci = em.b.const_u32(i);
                        em.b.emit_res(OP_I_ADD, em.t_u32, &[word_base, ci])
                    };
                    let ok_i = em.b.emit_res(OP_U_LESS_THAN, em.t_bool, &[wi, arr_len]);
                    let tl2 = em.b.alloc_id();
                    let ml2 = em.b.alloc_id();
                    em.b.selection_merge(ml2);
                    em.b.branch_cond(ok_i, tl2, ml2);
                    em.b.label(tl2);
                    let p = em.b.access_chain(ptr_u, sb_var, &[ci0, wi]);
                    if ls_size == 2 || ls_size == 3 {
                        // Sub-word U16/S16 store via atomic CAS loop (handles byte_off == 3 crossing two words).
                        let v_u = vals[i as usize];
                        let c3 = em.b.const_u32(3);
                        let crossing = em.b.emit_res(OP_I_EQUAL, em.t_bool, &[byte_off, c3]);
                        let cross_l = em.b.alloc_id();
                        let single_l = em.b.alloc_id();
                        let done_l = em.b.alloc_id();
                        em.b.selection_merge(done_l);
                        em.b.branch_cond(crossing, cross_l, single_l);
                        em.b.label(cross_l);
                        let _ = em.emit_atomic_cas_loop(p, SCOPE_DEVICE, |em2, mem_v| {
                            let o24 = em2.b.const_i32(24);
                            let c8 = em2.b.const_i32(8);
                            em2.b.emit_res(OP_BITFIELD_INSERT, em2.t_u32, &[mem_v, v_u, o24, c8])
                        });
                        let c1 = em.b.const_u32(1);
                        let wi1 = em.b.emit_res(OP_I_ADD, em.t_u32, &[wi, c1]);
                        let p1 = em.b.access_chain(ptr_u, sb_var, &[ci0, wi1]);
                        let c8_u = em.b.const_u32(8);
                        let hi_byte = em.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, em.t_u32, &[v_u, c8_u]);
                        let _ = em.emit_atomic_cas_loop(p1, SCOPE_DEVICE, |em2, mem_v| {
                            let o0 = em2.b.const_i32(0);
                            let c8 = em2.b.const_i32(8);
                            em2.b.emit_res(OP_BITFIELD_INSERT, em2.t_u32, &[mem_v, hi_byte, o0, c8])
                        });
                        em.b.branch(done_l);
                        em.b.label(single_l);
                        let _ = em.emit_atomic_cas_loop(p, SCOPE_DEVICE, |em2, mem_v| {
                            em2.insert_subword_dyn(mem_v, v_u, ls_size, byte_off)
                        });
                        em.b.branch(done_l);
                        em.b.label(done_l);
                    } else if ls_size < 4 {
                        // Sub-word U8/S8 store via atomic CAS loop.
                        let v_u = vals[i as usize];
                        let _ = em.emit_atomic_cas_loop(p, SCOPE_DEVICE, |em2, mem_v| {
                            em2.insert_subword_dyn(mem_v, v_u, ls_size, byte_off)
                        });
                    } else {
                        em.b.store(p, vals[i as usize]);
                    }
                    em.b.branch(ml2);
                    em.b.label(ml2);
                }
                em.b.branch(merge_l);
                em.b.label(merge_l);
            }
        });
        }

        if let Some(merge_l) = fs_skip_merge {
            self.b.branch(merge_l);
            self.b.label(merge_l);
        }
        if Some(inst.addr) == self.res.first_store_last_addr {
            if let Some(fs) = self.first_store_const {
                let c1 = self.b.const_u32(1);
                let is_one = self.b.emit_res(OP_I_EQUAL, self.t_bool, &[fs, c1]);
                let ret_l = self.b.alloc_id();
                let merge_l = self.b.alloc_id();
                self.b.selection_merge(merge_l);
                self.b.branch_cond(is_one, ret_l, merge_l);
                self.b.label(ret_l);
                self.b.emit(OP_RETURN, &[]);
                self.b.label(merge_l);
            }
        }
        if was_ssa_on {
            self.ssa_cache_on = true;
        }
    }

    fn insert_subword_dyn(&mut self, old: u32, val: u32, ls_size: u32, byte_off: u32) -> u32 {
        let c3 = self.b.const_u32(3);
        let bit_off = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, self.t_u32, &[byte_off, c3]);
        let bo_i = self.b.bitcast(self.t_i32, bit_off);
        let cnt = self.b.const_i32(if ls_size < 2 { 8 } else { 16 });
        self.b.emit_res(OP_BITFIELD_INSERT, self.t_u32, &[old, val, bo_i, cnt])
    }

    fn check_sbuf_bounds(
        &mut self,
        sb: &crate::resources::ResolvedSbuf,
        sb_var: u32,
        addr_lo: u32,
        addr_hi: u32,
        ext: bool,
        ls_size: u32,
    ) -> (u32, u32, u32, u32) {
        let mut base_lo = self.load_cbuf_u32(sb.cb_slot, sb.cb_offset);
        if let Some(align) = self.job.sbuf_align {
            if align >= 4 {
                let cm = self.b.const_u32(!(align - 1));
                base_lo = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[base_lo, cm]);
            }
        }
        let delta_lo = self.b.emit_res(OP_I_SUB, self.t_u32, &[addr_lo, base_lo]);
        let c2 = self.b.const_u32(2);
        let c3 = self.b.const_u32(3);
        let word = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[delta_lo, c2]);
        let byte_off = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[delta_lo, c3]);
        let arr_len = self.b.emit_res(OP_ARRAY_LENGTH, self.t_u32, &[sb_var, 0]);
        let mut in_range = self.b.emit_res(OP_U_LESS_THAN, self.t_bool, &[word, arr_len]);

        if ext {
            let base_hi = self.load_cbuf_u32(sb.cb_slot, sb.cb_offset + 1);
            let borrow_b = self.b.emit_res(OP_U_LESS_THAN, self.t_bool, &[addr_lo, base_lo]);
            let c1 = self.b.const_u32(1);
            let c0 = self.b.const_u32(0);
            let borrow = self.b.select(self.t_u32, borrow_b, c1, c0);
            let dh1 = self.b.emit_res(OP_I_SUB, self.t_u32, &[addr_hi, base_hi]);
            let delta_hi = self.b.emit_res(OP_I_SUB, self.t_u32, &[dh1, borrow]);
            let hi_ok = self.b.emit_res(OP_I_EQUAL, self.t_bool, &[delta_hi, c0]);
            in_range = self.b.emit_res(OP_LOGICAL_AND, self.t_bool, &[in_range, hi_ok]);
        }
        if ls_size >= 4 && self.job.storage_candidates_version == 1 {
            let c0 = self.b.const_u32(0);
            let aligned = self.b.emit_res(OP_I_EQUAL, self.t_bool, &[byte_off, c0]);
            in_range = self.b.emit_res(OP_LOGICAL_AND, self.t_bool, &[in_range, aligned]);
        } else if ls_size == 2 || ls_size == 3 {
            // A halfword starting at byte 3 crosses into word+1, which must also be in range.
            let c0 = self.b.const_u32(0);
            let c1 = self.b.const_u32(1);
            let c3 = self.b.const_u32(3);
            let is_b3 = self.b.emit_res(OP_I_EQUAL, self.t_bool, &[byte_off, c3]);
            let crosses = self.b.select(self.t_u32, is_b3, c1, c0);
            let end_w = self.b.emit_res(OP_I_ADD, self.t_u32, &[word, crosses]);
            let next_ok = self.b.emit_res(OP_U_LESS_THAN, self.t_bool, &[end_w, arr_len]);
            in_range = self.b.emit_res(OP_LOGICAL_AND, self.t_bool, &[in_range, next_ok]);
        }
        (word, in_range, byte_off, arr_len)
    }

    fn emit_global_atomic(&mut self, inst: &DecodedInst) {
        let is_red = inst.kind == OpKind::Red;
        let is_cas = inst.kind == OpKind::AtomCas;
        let ext = ((inst.raw >> 48) & 1) != 0;
        let imm = (((inst.raw >> 28) as i32) << 12) >> 12;
        let (aop, size) = if is_red {
            (((inst.raw >> 23) & 7) as u32, ((inst.raw >> 20) & 7) as u32)
        } else if is_cas {
            (0u32, ((inst.raw >> 49) & 7) as u32)
        } else {
            (((inst.raw >> 52) & 0xf) as u32, ((inst.raw >> 49) & 7) as u32)
        };
        let sb_list = self.res.inst_sbufs.get(&inst.addr).cloned().unwrap_or_default();
        if sb_list.is_empty() {
            if !is_red {
                let c0 = self.b.const_u32(0);
                self.write_gpr_u32(inst, inst.rd(), c0);
            }
            return;
        }

        if self.job.mkw_mode && sb_list.len() == 1 {
            let sb_idx = sb_list[0];
            let sb = self.res.sbufs[sb_idx].clone();
            let sb_var = self.sbuf_vars[sb_idx];
            self.with_guard(inst, |em| {
                let (addr_lo, _) = em.compute_global_addr(inst, ext, imm);
                let val = if is_red {
                    em.read_gpr_u32(inst.rd())
                } else {
                    em.read_gpr_u32(inst.rb())
                };
                let cmp_v = if is_cas {
                    em.read_gpr_u32(inst.rb().saturating_add(1))
                } else {
                    0
                };
                let mut base_lo = em.load_cbuf_u32(sb.cb_slot, sb.cb_offset);
                if let Some(align) = em.job.sbuf_align {
                    if align >= 4 {
                        let cm = em.b.const_u32(!(align - 1));
                        base_lo = em.b.emit_res(OP_BITWISE_AND, em.t_u32, &[base_lo, cm]);
                    }
                }
                let delta_lo = em.b.emit_res(OP_I_SUB, em.t_u32, &[addr_lo, base_lo]);
                let c2 = em.b.const_u32(2);
                let word = em.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, em.t_u32, &[delta_lo, c2]);
                let ssbo_sc = em.ssbo_storage_class();
                let ptr_u = em.b.ty_ptr(ssbo_sc, em.t_u32);
                let ci0 = em.b.const_i32(0);
                let p = em.b.access_chain(ptr_u, sb_var, &[ci0, word]);
                let old = em.emit_atomic_op(p, SCOPE_DEVICE, is_cas, aop, size, val, cmp_v);
                if !is_red {
                    em.write_gpr_u32_uncond(inst.rd(), old);
                }
            });
            return;
        }

        self.with_guard(inst, |em| {
            let (addr_lo, addr_hi) = em.compute_global_addr(inst, ext, imm);
            let val = if is_red {
                em.read_gpr_u32(inst.rd()) // Red has SrcB in bits 0..8
            } else {
                em.read_gpr_u32(inst.rb())
            };
            let cmp_v = if is_cas {
                em.read_gpr_u32(inst.rb().saturating_add(1))
            } else {
                0
            };
            let c0 = em.b.const_u32(0);
            let res_var = em.b.local_var(em.p_fn_u32, Some(c0));
            em.b.store(res_var, c0);
            let cf = em.b.const_bool(false);
            let matched = em.b.local_var(em.p_fn_bool, Some(cf));
            em.b.store(matched, cf);

            for &sb_idx in &sb_list {
                let sb = em.res.sbufs[sb_idx].clone();
                let sb_var = em.sbuf_vars[sb_idx];
                let (word, in_range, _, _) = em.check_sbuf_bounds(&sb, sb_var, addr_lo, addr_hi, ext, 4);
                let not_matched = {
                    let m = em.b.load(em.t_bool, matched);
                    em.b.emit_res(OP_LOGICAL_NOT, em.t_bool, &[m])
                };
                let do_it = em.b.emit_res(OP_LOGICAL_AND, em.t_bool, &[not_matched, in_range]);
                let then_l = em.b.alloc_id();
                let merge_l = em.b.alloc_id();
                em.b.selection_merge(merge_l);
                em.b.branch_cond(do_it, then_l, merge_l);
                em.b.label(then_l);
                let ct = em.b.const_bool(true);
                em.b.store(matched, ct);
                let ssbo_sc = em.ssbo_storage_class();
                let ptr_u = em.b.ty_ptr(ssbo_sc, em.t_u32);
                let ci0 = em.b.const_i32(0);
                let p = em.b.access_chain(ptr_u, sb_var, &[ci0, word]);
                let old = em.emit_atomic_op(p, SCOPE_DEVICE, is_cas, aop, size, val, cmp_v);
                em.b.store(res_var, old);
                em.b.branch(merge_l);
                em.b.label(merge_l);
            }

            if !is_red {
                let r = em.b.load(em.t_u32, res_var);
                em.write_gpr_u32_uncond(inst.rd(), r);
            }
        });
    }

    fn emit_atomic_cas_loop<F>(&mut self, ptr: u32, scope_val: u32, op: F) -> u32
    where
        F: FnOnce(&mut Self, u32) -> u32,
    {
        let scope = self.b.const_u32(scope_val);
        let sem = self.b.const_u32(SEM_NONE);
        let init = self.b.load(self.t_u32, ptr);
        let cur_var = self.b.local_var(self.p_fn_u32, None);
        self.b.store(cur_var, init);

        let loop_head = self.b.alloc_id();
        let body_l = self.b.alloc_id();
        let cont_l = self.b.alloc_id();
        let merge_l = self.b.alloc_id();

        self.b.branch(loop_head);
        self.b.label(loop_head);
        self.b.loop_merge(merge_l, cont_l);
        self.b.branch(body_l);

        self.b.label(body_l);
        let expected = self.b.load(self.t_u32, cur_var);
        let desired = op(self, expected);
        // SPIR-V OpAtomicCompareExchange: Pointer, Scope, Equal, Unequal, Value, Comparator
        let prev = self.b.emit_res(
            OP_ATOMIC_COMPARE_EXCHANGE,
            self.t_u32,
            &[ptr, scope, sem, sem, desired, expected],
        );
        let done = self.b.emit_res(OP_I_EQUAL, self.t_bool, &[prev, expected]);
        self.b.store(cur_var, prev);
        self.b.branch_cond(done, merge_l, cont_l);

        self.b.label(cont_l);
        self.b.branch(loop_head);

        self.b.label(merge_l);
        self.b.load(self.t_u32, cur_var)
    }

    fn emit_half_to_float_ftz(&mut self, h: u32) -> u32 {
        let c8000 = self.b.const_u32(0x8000);
        let c16 = self.b.const_u32(16);
        let c10 = self.b.const_u32(10);
        let c31 = self.b.const_u32(31);
        let c1023 = self.b.const_u32(1023);
        let c13 = self.b.const_u32(13);
        let c112 = self.b.const_u32(112);
        let c23 = self.b.const_u32(23);
        let c0 = self.b.const_u32(0);
        let c7f80 = self.b.const_u32(0x7f80_0000);

        let s_m = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[h, c8000]);
        let sign = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, self.t_u32, &[s_m, c16]);
        let e_sh = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[h, c10]);
        let exp = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[e_sh, c31]);
        let m_m = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[h, c1023]);
        let mant = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, self.t_u32, &[m_m, c13]);

        let e_bias = self.b.emit_res(OP_I_ADD, self.t_u32, &[exp, c112]);
        let e_f32 = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, self.t_u32, &[e_bias, c23]);
        let em = self.b.emit_res(OP_BITWISE_OR, self.t_u32, &[e_f32, mant]);
        let normal = self.b.emit_res(OP_BITWISE_OR, self.t_u32, &[sign, em]);

        let sp_em = self.b.emit_res(OP_BITWISE_OR, self.t_u32, &[c7f80, mant]);
        let special = self.b.emit_res(OP_BITWISE_OR, self.t_u32, &[sign, sp_em]);

        let is_zero = self.b.emit_res(OP_I_EQUAL, self.t_bool, &[exp, c0]);
        let is_spec = self.b.emit_res(OP_I_EQUAL, self.t_bool, &[exp, c31]);
        let nz = self.b.select(self.t_u32, is_zero, sign, normal);
        self.b.select(self.t_u32, is_spec, special, nz)
    }

    fn emit_float_to_half_ftz_rn(&mut self, s: u32) -> u32 {
        let c16 = self.b.const_u32(16);
        let c8000 = self.b.const_u32(0x8000);
        let c23 = self.b.const_u32(23);
        let c255 = self.b.const_u32(255);
        let c7fffff = self.b.const_u32(0x7f_ffff);
        let c13 = self.b.const_u32(13);
        let c1023 = self.b.const_u32(1023);
        let c1fff = self.b.const_u32(0x1fff);
        let c1000 = self.b.const_u32(0x1000);
        let c1 = self.b.const_u32(1);
        let c0 = self.b.const_u32(0);
        let c10 = self.b.const_u32(10);
        let c112 = self.b.const_u32(112);
        let c31 = self.b.const_u32(31);
        let c7c00 = self.b.const_u32(0x7c00);
        let c7e00 = self.b.const_u32(0x7e00);

        let s_sh = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[s, c16]);
        let sign16 = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[s_sh, c8000]);
        let e_sh = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[s, c23]);
        let exp = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[e_sh, c255]);
        let mant = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[s, c7fffff]);

        let k_sh = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[mant, c13]);
        let keep = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[k_sh, c1023]);
        let rem = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[mant, c1fff]);
        let k_lsb = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[keep, c1]);
        let keep_odd = self.b.emit_res(OP_I_NOT_EQUAL, self.t_bool, &[k_lsb, c0]);
        let rem_gt = self.b.emit_res(OP_U_GREATER_THAN, self.t_bool, &[rem, c1000]);
        let rem_eq = self.b.emit_res(OP_I_EQUAL, self.t_bool, &[rem, c1000]);
        let tie_odd = self.b.emit_res(OP_LOGICAL_AND, self.t_bool, &[rem_eq, keep_odd]);
        let round_up = self.b.emit_res(OP_LOGICAL_OR, self.t_bool, &[rem_gt, tie_odd]);
        let rnd_inc = self.b.select(self.t_u32, round_up, c1, c0);
        let kept = self.b.emit_res(OP_I_ADD, self.t_u32, &[keep, rnd_inc]);
        let carry = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[kept, c10]);
        let m10 = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[kept, c1023]);

        let e_sub = self.b.emit_res(OP_I_SUB, self.t_u32, &[exp, c112]);
        let biased = self.b.emit_res(OP_I_ADD, self.t_u32, &[e_sub, carry]);
        let b_sh = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, self.t_u32, &[biased, c10]);
        let bm = self.b.emit_res(OP_BITWISE_OR, self.t_u32, &[b_sh, m10]);
        let normal = self.b.emit_res(OP_BITWISE_OR, self.t_u32, &[sign16, bm]);
        let inf = self.b.emit_res(OP_BITWISE_OR, self.t_u32, &[sign16, c7c00]);

        let is_spec = self.b.emit_res(OP_I_EQUAL, self.t_bool, &[exp, c255]);
        let is_nan = self.b.emit_res(OP_I_NOT_EQUAL, self.t_bool, &[mant, c0]);
        let spec_val = self.b.select(self.t_u32, is_nan, c7e00, inf);

        let e_lt = self.b.emit_res(OP_U_LESS_THAN, self.t_bool, &[exp, c112]);
        let b_zero = self.b.emit_res(OP_I_EQUAL, self.t_bool, &[biased, c0]);
        let flushed = self.b.emit_res(OP_LOGICAL_OR, self.t_bool, &[e_lt, b_zero]);
        let overflow = self.b.emit_res(OP_U_GREATER_THAN_EQUAL, self.t_bool, &[biased, c31]);

        let fin = self.b.select(self.t_u32, overflow, inf, normal);
        let non_spec = self.b.select(self.t_u32, flushed, sign16, fin);
        self.b.select(self.t_u32, is_spec, spec_val, non_spec)
    }

    fn emit_packed_half_add_ftz_rn(&mut self, word: u32, addend: u32) -> u32 {
        let cffff = self.b.const_u32(0xffff);
        let c16 = self.b.const_u32(16);

        let a_lo = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[word, cffff]);
        let b_lo = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[addend, cffff]);
        let fa_lo = self.emit_half_to_float_ftz(a_lo);
        let fb_lo = self.emit_half_to_float_ftz(b_lo);
        let fa_lo_f = self.b.bitcast(self.t_f32, fa_lo);
        let fb_lo_f = self.b.bitcast(self.t_f32, fb_lo);
        let sum_lo_f = self.b.emit_res(OP_F_ADD, self.t_f32, &[fa_lo_f, fb_lo_f]);
        let sum_lo_u = self.b.bitcast(self.t_u32, sum_lo_f);
        let res_lo = self.emit_float_to_half_ftz_rn(sum_lo_u);

        let a_hi = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[word, c16]);
        let b_hi = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[addend, c16]);
        let fa_hi = self.emit_half_to_float_ftz(a_hi);
        let fb_hi = self.emit_half_to_float_ftz(b_hi);
        let fa_hi_f = self.b.bitcast(self.t_f32, fa_hi);
        let fb_hi_f = self.b.bitcast(self.t_f32, fb_hi);
        let sum_hi_f = self.b.emit_res(OP_F_ADD, self.t_f32, &[fa_hi_f, fb_hi_f]);
        let sum_hi_u = self.b.bitcast(self.t_u32, sum_hi_f);
        let res_hi = self.emit_float_to_half_ftz_rn(sum_hi_u);

        let hi_sh = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, self.t_u32, &[res_hi, c16]);
        self.b.emit_res(OP_BITWISE_OR, self.t_u32, &[res_lo, hi_sh])
    }

    fn emit_atomic_op(&mut self, ptr: u32, scope_val: u32, is_cas: bool, aop: u32, size: u32, val: u32, cmp_v: u32) -> u32 {
        let scope = self.b.const_u32(scope_val);
        let sem = self.b.const_u32(SEM_NONE);
        if is_cas {
            return self.b.emit_res(OP_ATOMIC_COMPARE_EXCHANGE, self.t_u32, &[ptr, scope, sem, sem, cmp_v, val]);
        }
        // Float32 atomic add (size == 3) and packed F16x2.FTZ.RN atomic add (size == 4) via CAS loop.
        if aop == 0 && size == 3 {
            return self.emit_atomic_cas_loop(ptr, scope_val, |em, mem_v| {
                let mf = em.b.bitcast(em.t_f32, mem_v);
                let vf = em.b.bitcast(em.t_f32, val);
                let sf = em.b.emit_res(OP_F_ADD, em.t_f32, &[mf, vf]);
                em.b.bitcast(em.t_u32, sf)
            });
        }
        if aop == 0 && size == 4 {
            return self.emit_atomic_cas_loop(ptr, scope_val, |em, mem_v| {
                em.emit_packed_half_add_ftz_rn(mem_v, val)
            });
        }
        // Maxwell ATOM/RED Inc (3) and Dec (4) wrapping counters via CAS loop.
        if aop == 3 {
            return self.emit_atomic_cas_loop(ptr, scope_val, |em, mem_v| {
                let c0 = em.b.const_u32(0);
                let c1 = em.b.const_u32(1);
                let ge = em.b.emit_res(OP_U_GREATER_THAN_EQUAL, em.t_bool, &[mem_v, val]);
                let inc = em.b.emit_res(OP_I_ADD, em.t_u32, &[mem_v, c1]);
                em.b.select(em.t_u32, ge, c0, inc)
            });
        }
        if aop == 4 {
            return self.emit_atomic_cas_loop(ptr, scope_val, |em, mem_v| {
                let c0 = em.b.const_u32(0);
                let c1 = em.b.const_u32(1);
                let is0 = em.b.emit_res(OP_I_EQUAL, em.t_bool, &[mem_v, c0]);
                let gt = em.b.emit_res(OP_U_GREATER_THAN, em.t_bool, &[mem_v, val]);
                let wrap = em.b.emit_res(OP_LOGICAL_OR, em.t_bool, &[is0, gt]);
                let dec = em.b.emit_res(OP_I_SUB, em.t_u32, &[mem_v, c1]);
                em.b.select(em.t_u32, wrap, val, dec)
            });
        }
        let signed = size == 1;
        let spv_op = match aop {
            0 => OP_ATOMIC_I_ADD,
            1 => if signed { OP_ATOMIC_S_MIN } else { OP_ATOMIC_U_MIN },
            2 => if signed { OP_ATOMIC_S_MAX } else { OP_ATOMIC_U_MAX },
            5 => OP_ATOMIC_AND,
            6 => OP_ATOMIC_OR,
            7 => OP_ATOMIC_XOR,
            8 => OP_ATOMIC_EXCHANGE,
            _ => OP_ATOMIC_I_ADD,
        };
        self.b.emit_res(spv_op, self.t_u32, &[ptr, scope, sem, val])
    }

    fn emit_lds(&mut self, inst: &DecodedInst) {
        let Some((sm_var, len)) = self.shared_mem_var else { return; };
        let ls_size = ((inst.raw >> 48) & 7) as u32;
        let imm = (((inst.raw >> 20) as i32) << 8) >> 8;
        let cnt = match ls_size { 5 => 2u32, 6 => 4u32, _ => 1u32 };
        let ra = self.read_gpr_u32(inst.ra());
        let ptr_u = self.b.ty_ptr(SC_WORKGROUP, self.t_u32);
        let cmax = self.b.const_u32(len - 1);
        let c2 = self.b.const_u32(2);
        let c3 = self.b.const_u32(3);
        for i in 0..cnt {
            let coff = self.b.const_u32((imm as u32).wrapping_add(i * 4));
            let addr = self.b.emit_res(OP_I_ADD, self.t_u32, &[ra, coff]);
            let widx = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[addr, c2]);
            let idx = self.b.glsl(self.t_u32, GLSL_U_MIN, &[widx, cmax]);
            let p = self.b.access_chain(ptr_u, sm_var, &[idx]);
            let mut w = self.b.load(self.t_u32, p);
            if ls_size < 4 {
                let bo = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[addr, c3]);
                w = self.extract_subword_dyn(w, ls_size, bo);
            }
            self.write_gpr_u32(inst, inst.rd().saturating_add(i as u8), w);
        }
    }

    fn emit_sts(&mut self, inst: &DecodedInst) {
        let Some((sm_var, len)) = self.shared_mem_var else { return; };
        let ls_size = ((inst.raw >> 48) & 7) as u32;
        let imm = (((inst.raw >> 20) as i32) << 8) >> 8;
        let cnt = match ls_size { 5 => 2u32, 6 => 4u32, _ => 1u32 };
        self.with_guard_linear(inst, |em| {
            let ra = em.read_gpr_u32(inst.ra());
            let ptr_u = em.b.ty_ptr(SC_WORKGROUP, em.t_u32);
            let cmax = em.b.const_u32(len - 1);
            let c2 = em.b.const_u32(2);
            let c3 = em.b.const_u32(3);
            for i in 0..cnt {
                let val = em.read_gpr_u32(inst.rd().saturating_add(i as u8));
                let coff = em.b.const_u32((imm as u32).wrapping_add(i * 4));
                let addr = em.b.emit_res(OP_I_ADD, em.t_u32, &[ra, coff]);
                let widx = em.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, em.t_u32, &[addr, c2]);
                let idx = em.b.glsl(em.t_u32, GLSL_U_MIN, &[widx, cmax]);
                let p = em.b.access_chain(ptr_u, sm_var, &[idx]);
                if ls_size < 4 {
                    let bo = em.b.emit_res(OP_BITWISE_AND, em.t_u32, &[addr, c3]);
                    let old = em.b.load(em.t_u32, p);
                    let m = em.insert_subword_dyn(old, val, ls_size, bo);
                    em.b.store(p, m);
                } else {
                    em.b.store(p, val);
                }
            }
        });
    }

    fn emit_shared_atomic(&mut self, inst: &DecodedInst) {
        let Some((sm_var, len)) = self.shared_mem_var else { return; };
        let is_cas = inst.kind == OpKind::AtomsCas;
        // Maxwell ATOMS Imm22 is ALREADY a signed 22-bit 32-bit-WORD offset (added to SrcA >> 2), NOT bytes!
        // ATOMS.CAS has no immediate offset.
        let imm_words = if is_cas { 0i32 } else { (((inst.raw >> 30) as i32) << 10) >> 10 };
        let size = ((inst.raw >> 28) & 3) as u32;
        let aop = ((inst.raw >> 52) & 0xf) as u32;
        self.with_guard_linear(inst, |em| {
            let ra = em.read_gpr_u32(inst.ra());
            let c2 = em.b.const_u32(2);
            let ra_words = em.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, em.t_u32, &[ra, c2]);
            let widx = if imm_words != 0 {
                let coff = em.b.const_u32(imm_words as u32);
                em.b.emit_res(OP_I_ADD, em.t_u32, &[ra_words, coff])
            } else {
                ra_words
            };
            let cmax = em.b.const_u32(len - 1);
            let idx = em.b.glsl(em.t_u32, GLSL_U_MIN, &[widx, cmax]);
            let ptr_u = em.b.ty_ptr(SC_WORKGROUP, em.t_u32);
            let p = em.b.access_chain(ptr_u, sm_var, &[idx]);
            let val = em.read_gpr_u32(inst.rb());
            let cmp_v = if is_cas { em.read_gpr_u32(inst.rb().saturating_add(1)) } else { 0 };
            let old = em.emit_atomic_op(p, SCOPE_WORKGROUP, is_cas, aop, size, val, cmp_v);
            em.write_gpr_u32_uncond(inst.rd(), old);
        });
    }

    fn emit_ldl(&mut self, inst: &DecodedInst) {
        let Some((lm_var, len)) = self.local_mem_var else { return; };
        let ls_size = ((inst.raw >> 48) & 7) as u32;
        let imm = (((inst.raw >> 20) as i32) << 8) >> 8;
        let cnt = match ls_size { 5 => 2u32, 6 => 4u32, _ => 1u32 };
        let ra = self.read_gpr_u32(inst.ra());
        let ptr_u = self.b.ty_ptr(SC_PRIVATE, self.t_u32);
        let cmax = self.b.const_u32(len - 1);
        let c2 = self.b.const_u32(2);
        let c3 = self.b.const_u32(3);
        for i in 0..cnt {
            let coff = self.b.const_u32((imm as u32).wrapping_add(i * 4));
            let addr = self.b.emit_res(OP_I_ADD, self.t_u32, &[ra, coff]);
            let widx = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[addr, c2]);
            let idx = self.b.glsl(self.t_u32, GLSL_U_MIN, &[widx, cmax]);
            let p = self.b.access_chain(ptr_u, lm_var, &[idx]);
            let mut w = self.b.load(self.t_u32, p);
            if ls_size < 4 {
                let bo = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[addr, c3]);
                w = self.extract_subword_dyn(w, ls_size, bo);
            }
            self.write_gpr_u32(inst, inst.rd().saturating_add(i as u8), w);
        }
    }

    fn emit_stl(&mut self, inst: &DecodedInst) {
        let Some((lm_var, len)) = self.local_mem_var else { return; };
        let ls_size = ((inst.raw >> 48) & 7) as u32;
        let imm = (((inst.raw >> 20) as i32) << 8) >> 8;
        let cnt = match ls_size { 5 => 2u32, 6 => 4u32, _ => 1u32 };
        self.with_guard_linear(inst, |em| {
            let ra = em.read_gpr_u32(inst.ra());
            let ptr_u = em.b.ty_ptr(SC_PRIVATE, em.t_u32);
            let cmax = em.b.const_u32(len - 1);
            let c2 = em.b.const_u32(2);
            let c3 = em.b.const_u32(3);
            for i in 0..cnt {
                let val = em.read_gpr_u32(inst.rd().saturating_add(i as u8));
                let coff = em.b.const_u32((imm as u32).wrapping_add(i * 4));
                let addr = em.b.emit_res(OP_I_ADD, em.t_u32, &[ra, coff]);
                let widx = em.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, em.t_u32, &[addr, c2]);
                let idx = em.b.glsl(em.t_u32, GLSL_U_MIN, &[widx, cmax]);
                let p = em.b.access_chain(ptr_u, lm_var, &[idx]);
                if ls_size < 4 {
                    let bo = em.b.emit_res(OP_BITWISE_AND, em.t_u32, &[addr, c3]);
                    let old = em.b.load(em.t_u32, p);
                    let m = em.insert_subword_dyn(old, val, ls_size, bo);
                    em.b.store(p, m);
                } else {
                    em.b.store(p, val);
                }
            }
        });
    }

    // ---- Attribute Instructions ----

    fn emit_task_or_mesh_wrapper(&mut self, sm_main_id: u32) {
        if self.job.mesh_as_compute {
            self.emit_task_or_mesh_cs_wrapper(sm_main_id);
            return;
        }
        let c0 = self.b.const_u32(0);
        let c1 = self.b.const_u32(1);
        let c32 = self.b.const_u32(32);
        let scope_wg = self.b.const_u32(SCOPE_WORKGROUP);
        let sem_wg = self.b.const_u32(SEM_ACQ_REL | SEM_WORKGROUP);
        let t_void = self.b.ty_void();
        let v_idx = self.b.load(self.t_u32, self.var_local_inv_index.unwrap());

        if self.job.stage == Stage::Task {
            let tc_var = self.var_task_count.unwrap();
            let tp_var = self.var_task_payload.unwrap();
            let is_zero = self.b.emit_res(OP_I_EQUAL, self.t_bool, &[v_idx, c0]);
            let then_l = self.b.alloc_id();
            let merge_l = self.b.alloc_id();
            self.b.selection_merge(merge_l);
            self.b.branch_cond(is_zero, then_l, merge_l);
            self.b.label(then_l);
            self.b.store(tc_var, c0);
            self.b.branch(merge_l);
            self.b.label(merge_l);

            self.b.emit(OP_CONTROL_BARRIER, &[scope_wg, scope_wg, sem_wg]);
            let _ = self.b.emit_res(OP_FUNCTION_CALL, t_void, &[sm_main_id]);
            self.b.emit(OP_CONTROL_BARRIER, &[scope_wg, scope_wg, sem_wg]);

            let cnt = self.b.load(self.t_u32, tc_var);
            self.b.emit(OP_EMIT_MESH_TASKS_EXT, &[cnt, c1, c1, tp_var]);
            return;
        }

        // Mesh stage wrapper
        let mv_var = self.var_mesh_mv.unwrap();
        let mib_var = self.var_mesh_mib.unwrap();
        let mprims_var = self.var_mesh_mprims.unwrap();
        let verts_var = self.var_mesh_verts.unwrap();
        let tris_var = self.var_mesh_tris.unwrap();
        let ptr_wg_u = self.b.ty_ptr(SC_WORKGROUP, self.t_u32);
        let k_var = self.b.local_var(self.p_fn_u32, Some(c0));

        // if (v == 0u) mprims = 0u;
        let is_zero = self.b.emit_res(OP_I_EQUAL, self.t_bool, &[v_idx, c0]);
        let then_l = self.b.alloc_id();
        let merge_l = self.b.alloc_id();
        self.b.selection_merge(merge_l);
        self.b.branch_cond(is_zero, then_l, merge_l);
        self.b.label(then_l);
        self.b.store(mprims_var, c0);
        self.b.branch(merge_l);
        self.b.label(merge_l);

        // Zero mv[2176] and mib[192]
        for (arr_var, limit) in [(mv_var, 2176u32), (mib_var, 192u32)] {
            let c_lim = self.b.const_u32(limit);
            self.b.store(k_var, v_idx);
            let lh = self.b.alloc_id();
            let lb = self.b.alloc_id();
            let lc = self.b.alloc_id();
            let lm = self.b.alloc_id();
            self.b.branch(lh);
            self.b.label(lh);
            let kv = self.b.load(self.t_u32, k_var);
            let cond = self.b.emit_res(OP_U_LESS_THAN, self.t_bool, &[kv, c_lim]);
            self.b.loop_merge(lm, lc);
            self.b.branch_cond(cond, lb, lm);
            self.b.label(lb);
            let p = self.b.access_chain(ptr_wg_u, arr_var, &[kv]);
            self.b.store(p, c0);
            self.b.branch(lc);
            self.b.label(lc);
            let kn = self.b.emit_res(OP_I_ADD, self.t_u32, &[kv, c32]);
            self.b.store(k_var, kn);
            self.b.branch(lh);
            self.b.label(lm);
        }

        self.b.emit(OP_CONTROL_BARRIER, &[scope_wg, scope_wg, sem_wg]);
        let _ = self.b.emit_res(OP_FUNCTION_CALL, t_void, &[sm_main_id]);
        self.b.emit(OP_CONTROL_BARRIER, &[scope_wg, scope_wg, sem_wg]);

        let raw_np = self.b.load(self.t_u32, mprims_var);
        let c64 = self.b.const_u32(64);
        let np = self.b.glsl(self.t_u32, GLSL_U_MIN, &[raw_np, c64]);
        self.b.emit(OP_SET_MESH_OUTPUTS_EXT, &[c32, np]);

        // Emit gl_MeshVerticesEXT[v].gl_Position
        let load_mv_vec4 = |em: &mut Self, base_words: u32| -> u32 {
            let mut comps = [0u32; 4];
            for comp in 0..4u32 {
                let off_c = em.b.const_u32((base_words + comp) * 32);
                let idx = em.b.emit_res(OP_I_ADD, em.t_u32, &[off_c, v_idx]);
                let p = em.b.access_chain(ptr_wg_u, mv_var, &[idx]);
                comps[comp as usize] = em.b.load(em.t_u32, p);
            }
            let vu = em.b.emit_res(OP_COMPOSITE_CONSTRUCT, em.t_v4u, &comps);
            em.b.bitcast(em.t_v4f, vu)
        };
        let ptr_out_v4 = self.b.ty_ptr(SC_OUTPUT, self.t_v4f);
        let ci0 = self.b.const_i32(0);
        let pos_v4 = load_mv_vec4(self, 0);
        let p_pos = self.b.access_chain(ptr_out_v4, verts_var, &[v_idx, ci0]);
        self.b.store(p_pos, pos_v4);

        for g in 0..16usize {
            let attr_v4 = load_mv_vec4(self, 4 + 4 * (g as u32));
            let av = self.var_mesh_attrs[g].unwrap();
            let p_attr = self.b.access_chain(ptr_out_v4, av, &[v_idx]);
            self.b.store(p_attr, attr_v4);
        }

        // Emit gl_PrimitiveTriangleIndicesEXT[p] for p = v; p < np; p += 32
        let c2 = self.b.const_u32(2);
        let c3 = self.b.const_u32(3);
        let ptr_out_v3u = self.b.ty_ptr(SC_OUTPUT, self.t_v3u);
        self.b.store(k_var, v_idx);
        let lh = self.b.alloc_id();
        let lb = self.b.alloc_id();
        let lc = self.b.alloc_id();
        let lm = self.b.alloc_id();
        self.b.branch(lh);
        self.b.label(lh);
        let pv = self.b.load(self.t_u32, k_var);
        let cond = self.b.emit_res(OP_U_LESS_THAN, self.t_bool, &[pv, np]);
        self.b.loop_merge(lm, lc);
        self.b.branch_cond(cond, lb, lm);
        self.b.label(lb);
        let i0_idx = self.b.emit_res(OP_I_MUL, self.t_u32, &[pv, c3]);
        let i1_idx = self.b.emit_res(OP_I_ADD, self.t_u32, &[i0_idx, c1]);
        let i2_idx = self.b.emit_res(OP_I_ADD, self.t_u32, &[i0_idx, c2]);
        let p0 = self.b.access_chain(ptr_wg_u, mib_var, &[i0_idx]);
        let p1 = self.b.access_chain(ptr_wg_u, mib_var, &[i1_idx]);
        let p2 = self.b.access_chain(ptr_wg_u, mib_var, &[i2_idx]);
        let t0 = self.b.load(self.t_u32, p0);
        let t1 = self.b.load(self.t_u32, p1);
        let t2 = self.b.load(self.t_u32, p2);
        let tri = self.b.emit_res(OP_COMPOSITE_CONSTRUCT, self.t_v3u, &[t0, t1, t2]);
        let p_tri = self.b.access_chain(ptr_out_v3u, tris_var, &[pv]);
        self.b.store(p_tri, tri);
        self.b.branch(lc);
        self.b.label(lc);
        let pn = self.b.emit_res(OP_I_ADD, self.t_u32, &[pv, c32]);
        self.b.store(k_var, pn);
        self.b.branch(lh);
        self.b.label(lm);
        self.b.emit(OP_RETURN, &[]);
    }

    fn emit_task_or_mesh_cs_wrapper(&mut self, sm_main_id: u32) {
        let c0 = self.b.const_u32(0);
        let c1 = self.b.const_u32(1);
        let c2 = self.b.const_u32(2);
        let c3 = self.b.const_u32(3);
        let c5 = self.b.const_u32(5);
        let c31 = self.b.const_u32(31);
        let c32 = self.b.const_u32(32);
        let c64 = self.b.const_u32(64);
        let c68 = self.b.const_u32(68);
        let c1024 = self.b.const_u32(1024);
        let c1025 = self.b.const_u32(1025);
        let ci0 = self.b.const_i32(0);
        let ci1 = self.b.const_i32(1);
        let ci2 = self.b.const_i32(2);
        let ci3 = self.b.const_i32(3);
        let ci4 = self.b.const_i32(4);
        let scope_wg = self.b.const_u32(SCOPE_WORKGROUP);
        let sem_wg = self.b.const_u32(SEM_ACQ_REL | SEM_WORKGROUP);
        let t_void = self.b.ty_void();
        let ptr_wg_u = self.b.ty_ptr(SC_WORKGROUP, self.t_u32);
        let ptr_pc_psb = self.b.ty_ptr(SC_PUSH_CONSTANT, self.ty_psb_u32s);
        let ptr_pc_u32 = self.b.ty_ptr(SC_PUSH_CONSTANT, self.t_u32);
        let pc_var = self.var_mesh_pc.unwrap();
        let v_idx = self.b.load(self.t_u32, self.var_local_inv_index.unwrap());
        let wid = self.b.load(self.t_v3u, self.var_workgroup_id.unwrap());
        let g = self.b.emit_res(OP_COMPOSITE_EXTRACT, self.t_u32, &[wid, 0]);
        let k_var = self.b.local_var(self.p_fn_u32, Some(c0));

        if self.job.stage == Stage::Task {
            let tc_var = self.var_task_count.unwrap();
            let tp_var = self.var_task_payload.unwrap();
            let is_zero = self.b.emit_res(OP_I_EQUAL, self.t_bool, &[v_idx, c0]);
            let then_l = self.b.alloc_id();
            let merge_l = self.b.alloc_id();
            self.b.selection_merge(merge_l);
            self.b.branch_cond(is_zero, then_l, merge_l);
            self.b.label(then_l);
            self.b.store(tc_var, c0);
            self.b.branch(merge_l);
            self.b.label(merge_l);

            self.b.emit(OP_CONTROL_BARRIER, &[scope_wg, scope_wg, sem_wg]);
            let _ = self.b.emit_res(OP_FUNCTION_CALL, t_void, &[sm_main_id]);
            self.b.emit(OP_CONTROL_BARRIER, &[scope_wg, scope_wg, sem_wg]);

            // uint base = g * 1025u;
            let base = self.b.emit_res(OP_I_MUL, self.t_u32, &[g, c1025]);
            let p_trec = self.b.access_chain(ptr_pc_psb, pc_var, &[ci0]);
            let trec = self.b.load(self.ty_psb_u32s, p_trec);

            // for (uint k = v; k < 1024u; k += 32u) trec.d[base + k] = tp[k];
            self.b.store(k_var, v_idx);
            let lh = self.b.alloc_id();
            let lb = self.b.alloc_id();
            let lc = self.b.alloc_id();
            let lm = self.b.alloc_id();
            self.b.branch(lh);
            self.b.label(lh);
            let kv = self.b.load(self.t_u32, k_var);
            let cond = self.b.emit_res(OP_U_LESS_THAN, self.t_bool, &[kv, c1024]);
            self.b.loop_merge(lm, lc);
            self.b.branch_cond(cond, lb, lm);
            self.b.label(lb);
            let p_tp = self.b.access_chain(ptr_wg_u, tp_var, &[kv]);
            let tv = self.b.load(self.t_u32, p_tp);
            let dst_idx = self.b.emit_res(OP_I_ADD, self.t_u32, &[base, kv]);
            let p_dst = self.b.access_chain(self.ty_psb_u32, trec, &[ci0, dst_idx]);
            self.b.store_aligned(p_dst, tv, 4);
            self.b.branch(lc);
            self.b.label(lc);
            let kn = self.b.emit_res(OP_I_ADD, self.t_u32, &[kv, c32]);
            self.b.store(k_var, kn);
            self.b.branch(lh);
            self.b.label(lm);

            // if (v == 0u) trec.d[base + 1024u] = min(task_count, 32u);
            let is_zero2 = self.b.emit_res(OP_I_EQUAL, self.t_bool, &[v_idx, c0]);
            let t2 = self.b.alloc_id();
            let m2 = self.b.alloc_id();
            self.b.selection_merge(m2);
            self.b.branch_cond(is_zero2, t2, m2);
            self.b.label(t2);
            let raw_cnt = self.b.load(self.t_u32, tc_var);
            let cnt = self.b.glsl(self.t_u32, GLSL_U_MIN, &[raw_cnt, c32]);
            let cnt_idx = self.b.emit_res(OP_I_ADD, self.t_u32, &[base, c1024]);
            let p_cnt = self.b.access_chain(self.ty_psb_u32, trec, &[ci0, cnt_idx]);
            self.b.store_aligned(p_cnt, cnt, 4);
            self.b.branch(m2);
            self.b.label(m2);

            self.b.emit(OP_RETURN, &[]);
            return;
        }

        // Mesh stage compute wrapper (matches head.py MESH_MAIN_CS)
        let tp_var = self.var_task_payload.unwrap();
        let mv_var = self.var_mesh_mv.unwrap();
        let mib_var = self.var_mesh_mib.unwrap();
        let mprims_var = self.var_mesh_mprims.unwrap();
        let wg_idx_var = self.var_mesh_wg_index.unwrap();
        let t_var = self.b.local_var(self.p_fn_u32, Some(c0));

        // bool has_task = mp.has_task != 0u;
        let p_ht = self.b.access_chain(ptr_pc_u32, pc_var, &[ci4]);
        let ht_u = self.b.load(self.t_u32, p_ht);
        let has_task = self.b.emit_res(OP_I_NOT_EQUAL, self.t_bool, &[ht_u, c0]);

        // if (has_task) { uint mv = mmap.d[g]; t = mv >> 5; wg_index = mv & 31u; } else { t = 0u; wg_index = g; }
        let ht_then = self.b.alloc_id();
        let ht_else = self.b.alloc_id();
        let ht_merge = self.b.alloc_id();
        self.b.selection_merge(ht_merge);
        self.b.branch_cond(has_task, ht_then, ht_else);
        self.b.label(ht_then);
        let p_map = self.b.access_chain(ptr_pc_psb, pc_var, &[ci3]);
        let mmap = self.b.load(self.ty_psb_u32s, p_map);
        let p_mg = self.b.access_chain(self.ty_psb_u32, mmap, &[ci0, g]);
        let mg = self.b.load_aligned(self.t_u32, p_mg, 4);
        let t_val = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[mg, c5]);
        let wg_val = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[mg, c31]);
        self.b.store(t_var, t_val);
        self.b.store(wg_idx_var, wg_val);
        self.b.branch(ht_merge);
        self.b.label(ht_else);
        self.b.store(t_var, c0);
        self.b.store(wg_idx_var, g);
        self.b.branch(ht_merge);
        self.b.label(ht_merge);

        // if (v == 0u) mprims = 0u;
        let is_zero = self.b.emit_res(OP_I_EQUAL, self.t_bool, &[v_idx, c0]);
        let zt = self.b.alloc_id();
        let zm = self.b.alloc_id();
        self.b.selection_merge(zm);
        self.b.branch_cond(is_zero, zt, zm);
        self.b.label(zt);
        self.b.store(mprims_var, c0);
        self.b.branch(zm);
        self.b.label(zm);

        // Zero mv[2176] and mib[192]
        for (arr_var, limit) in [(mv_var, 2176u32), (mib_var, 192u32)] {
            let c_lim = self.b.const_u32(limit);
            self.b.store(k_var, v_idx);
            let lh = self.b.alloc_id();
            let lb = self.b.alloc_id();
            let lc = self.b.alloc_id();
            let lm = self.b.alloc_id();
            self.b.branch(lh);
            self.b.label(lh);
            let kv = self.b.load(self.t_u32, k_var);
            let cond = self.b.emit_res(OP_U_LESS_THAN, self.t_bool, &[kv, c_lim]);
            self.b.loop_merge(lm, lc);
            self.b.branch_cond(cond, lb, lm);
            self.b.label(lb);
            let p = self.b.access_chain(ptr_wg_u, arr_var, &[kv]);
            self.b.store(p, c0);
            self.b.branch(lc);
            self.b.label(lc);
            let kn = self.b.emit_res(OP_I_ADD, self.t_u32, &[kv, c32]);
            self.b.store(k_var, kn);
            self.b.branch(lh);
            self.b.label(lm);
        }

        // if (has_task) for (uint k = v; k < 1024u; k += 32u) tp[k] = trec.d[t * 1025u + k];
        let tp_then = self.b.alloc_id();
        let tp_merge = self.b.alloc_id();
        self.b.selection_merge(tp_merge);
        self.b.branch_cond(has_task, tp_then, tp_merge);
        self.b.label(tp_then);
        let tv_id = self.b.load(self.t_u32, t_var);
        let t_base = self.b.emit_res(OP_I_MUL, self.t_u32, &[tv_id, c1025]);
        let p_trec = self.b.access_chain(ptr_pc_psb, pc_var, &[ci0]);
        let trec = self.b.load(self.ty_psb_u32s, p_trec);
        self.b.store(k_var, v_idx);
        let lh = self.b.alloc_id();
        let lb = self.b.alloc_id();
        let lc = self.b.alloc_id();
        let lm = self.b.alloc_id();
        self.b.branch(lh);
        self.b.label(lh);
        let kv = self.b.load(self.t_u32, k_var);
        let cond = self.b.emit_res(OP_U_LESS_THAN, self.t_bool, &[kv, c1024]);
        self.b.loop_merge(lm, lc);
        self.b.branch_cond(cond, lb, lm);
        self.b.label(lb);
        let src_idx = self.b.emit_res(OP_I_ADD, self.t_u32, &[t_base, kv]);
        let p_src = self.b.access_chain(self.ty_psb_u32, trec, &[ci0, src_idx]);
        let val = self.b.load_aligned(self.t_u32, p_src, 4);
        let p_tp = self.b.access_chain(ptr_wg_u, tp_var, &[kv]);
        self.b.store(p_tp, val);
        self.b.branch(lc);
        self.b.label(lc);
        let kn = self.b.emit_res(OP_I_ADD, self.t_u32, &[kv, c32]);
        self.b.store(k_var, kn);
        self.b.branch(lh);
        self.b.label(lm);
        self.b.branch(tp_merge);
        self.b.label(tp_merge);

        self.b.emit(OP_CONTROL_BARRIER, &[scope_wg, scope_wg, sem_wg]);
        let _ = self.b.emit_res(OP_FUNCTION_CALL, t_void, &[sm_main_id]);
        self.b.emit(OP_CONTROL_BARRIER, &[scope_wg, scope_wg, sem_wg]);

        // uint np = min(mprims, 64u);
        let raw_np = self.b.load(self.t_u32, mprims_var);
        let np = self.b.glsl(self.t_u32, GLSL_U_MIN, &[raw_np, c64]);

        // uint vb = (g * 32u + v) * 68u;
        // for (uint k = 0u; k < 68u; k++) mvo.d[vb + k] = mv[k * 32u + v];
        let g32 = self.b.emit_res(OP_I_MUL, self.t_u32, &[g, c32]);
        let gv = self.b.emit_res(OP_I_ADD, self.t_u32, &[g32, v_idx]);
        let vb = self.b.emit_res(OP_I_MUL, self.t_u32, &[gv, c68]);
        let p_mvo = self.b.access_chain(ptr_pc_psb, pc_var, &[ci1]);
        let mvo = self.b.load(self.ty_psb_u32s, p_mvo);
        self.b.store(k_var, c0);
        let vlh = self.b.alloc_id();
        let vlb = self.b.alloc_id();
        let vlc = self.b.alloc_id();
        let vlm = self.b.alloc_id();
        self.b.branch(vlh);
        self.b.label(vlh);
        let vk = self.b.load(self.t_u32, k_var);
        let vcond = self.b.emit_res(OP_U_LESS_THAN, self.t_bool, &[vk, c68]);
        self.b.loop_merge(vlm, vlc);
        self.b.branch_cond(vcond, vlb, vlm);
        self.b.label(vlb);
        let k32 = self.b.emit_res(OP_I_MUL, self.t_u32, &[vk, c32]);
        let mv_idx = self.b.emit_res(OP_I_ADD, self.t_u32, &[k32, v_idx]);
        let p_mv = self.b.access_chain(ptr_wg_u, mv_var, &[mv_idx]);
        let word = self.b.load(self.t_u32, p_mv);
        let vo_idx = self.b.emit_res(OP_I_ADD, self.t_u32, &[vb, vk]);
        let p_vo = self.b.access_chain(self.ty_psb_u32, mvo, &[ci0, vo_idx]);
        self.b.store_aligned(p_vo, word, 4);
        self.b.branch(vlc);
        self.b.label(vlc);
        let vkn = self.b.emit_res(OP_I_ADD, self.t_u32, &[vk, c1]);
        self.b.store(k_var, vkn);
        self.b.branch(vlh);
        self.b.label(vlm);

        // for (uint p = v; p < 64u; p += 32u)
        //   for (uint k = 0u; k < 3u; k++)
        //     mto.d[(g * 64u + p) * 3u + k] = g * 32u + (p < np ? mib[3u * p + k] : 0u);
        let g64 = self.b.emit_res(OP_I_MUL, self.t_u32, &[g, c64]);
        let p_mto = self.b.access_chain(ptr_pc_psb, pc_var, &[ci2]);
        let mto = self.b.load(self.ty_psb_u32s, p_mto);
        self.b.store(k_var, v_idx);
        let plh = self.b.alloc_id();
        let plb = self.b.alloc_id();
        let plc = self.b.alloc_id();
        let plm = self.b.alloc_id();
        self.b.branch(plh);
        self.b.label(plh);
        let pv = self.b.load(self.t_u32, k_var);
        let pcond = self.b.emit_res(OP_U_LESS_THAN, self.t_bool, &[pv, c64]);
        self.b.loop_merge(plm, plc);
        self.b.branch_cond(pcond, plb, plm);
        self.b.label(plb);
        let p_live = self.b.emit_res(OP_U_LESS_THAN, self.t_bool, &[pv, np]);
        let gp = self.b.emit_res(OP_I_ADD, self.t_u32, &[g64, pv]);
        let dst_base = self.b.emit_res(OP_I_MUL, self.t_u32, &[gp, c3]);
        let src_base = self.b.emit_res(OP_I_MUL, self.t_u32, &[pv, c3]);
        for comp in [c0, c1, c2] {
            let s_idx = self.b.emit_res(OP_I_ADD, self.t_u32, &[src_base, comp]);
            let p_mib = self.b.access_chain(ptr_wg_u, mib_var, &[s_idx]);
            let raw_v = self.b.load(self.t_u32, p_mib);
            let sel_v = self.b.select(self.t_u32, p_live, raw_v, c0);
            let abs_v = self.b.emit_res(OP_I_ADD, self.t_u32, &[g32, sel_v]);
            let d_idx = self.b.emit_res(OP_I_ADD, self.t_u32, &[dst_base, comp]);
            let p_to = self.b.access_chain(self.ty_psb_u32, mto, &[ci0, d_idx]);
            self.b.store_aligned(p_to, abs_v, 4);
        }
        self.b.branch(plc);
        self.b.label(plc);
        let pn = self.b.emit_res(OP_I_ADD, self.t_u32, &[pv, c32]);
        self.b.store(k_var, pn);
        self.b.branch(plh);
        self.b.label(plm);
        self.b.emit(OP_RETURN, &[]);
    }

    fn emit_ald(&mut self, inst: &DecodedInst) {
        if matches!(self.job.stage, Stage::Task | Stage::Mesh) {
            let subop = ((inst.raw >> 32) & 1) as u32;
            let imm = ((inst.raw >> 20) & 0x7ff) as u32;
            let val = if subop == 0 {
                // WG_INDEX = gl_WorkGroupID.x (or unpacked task-mesh index in mesh-as-compute)
                if self.job.stage == Stage::Mesh && self.job.mesh_as_compute {
                    if let Some(v) = self.var_mesh_wg_index {
                        self.b.load(self.t_u32, v)
                    } else {
                        self.b.const_u32(0)
                    }
                } else if let Some(v) = self.var_workgroup_id {
                    let wid = self.b.load(self.t_v3u, v);
                    self.b.emit_res(OP_COMPOSITE_EXTRACT, self.t_u32, &[wid, 0])
                } else {
                    self.b.const_u32(0)
                }
            } else if let Some(tp_var) = self.var_task_payload {
                // tp[min((Ra + imm - 0x10) >> 2, 1023)]
                let ra_val = self.read_gpr_u32(inst.ra());
                let c_imm = self.b.const_u32(imm);
                let addr = if inst.ra() == RZ {
                    c_imm
                } else {
                    self.b.emit_res(OP_I_ADD, self.t_u32, &[ra_val, c_imm])
                };
                let c10 = self.b.const_u32(0x10);
                let c2 = self.b.const_u32(2);
                let c1023 = self.b.const_u32(1023);
                let sub = self.b.emit_res(OP_I_SUB, self.t_u32, &[addr, c10]);
                let sh = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, self.t_u32, &[sub, c2]);
                let idx = self.b.glsl(self.t_u32, GLSL_U_MIN, &[sh, c1023]);
                let tp_sc = if self.job.mesh_as_compute { SC_WORKGROUP } else { SC_TASK_PAYLOAD_WORKGROUP_EXT };
                let ptr_tp = self.b.ty_ptr(tp_sc, self.t_u32);
                let p = self.b.access_chain(ptr_tp, tp_var, &[idx]);
                self.b.load(self.t_u32, p)
            } else {
                self.b.const_u32(0)
            };
            self.write_gpr_u32(inst, inst.rd(), val);
            return;
        }
        let cnt = (((inst.raw >> 47) & 3) + 1) as u32;
        let imm = ((inst.raw >> 20) & 0x7ff) as u32;
        let is_out = ((inst.raw >> 32) & 1) != 0;
        let vtx_idx = if self.job.stage == Stage::Geometry && !is_out {
            let r = self.read_gpr_u32(inst.rc());
            let in_v = self.job.gs.as_ref().map(|g| g.input_vertices).unwrap_or(3);
            let cm = self.b.const_u32(in_v - 1);
            Some(self.b.glsl(self.t_u32, GLSL_U_MIN, &[r, cm]))
        } else {
            None
        };

        for i in 0..cnt {
            let off = imm + i * 4;
            let val = self.load_attr_u32(off, is_out, vtx_idx);
            self.write_gpr_u32(inst, inst.rd().saturating_add(i as u8), val);
        }
    }

    fn emit_ast(&mut self, inst: &DecodedInst) {
        if matches!(self.job.stage, Stage::Task | Stage::Mesh) {
            let subop = ((inst.raw >> 32) & 7) as u32;
            let imm = ((inst.raw >> 20) & 0x7ff) as u32;
            self.with_guard(inst, |em| {
                let val_u = em.read_gpr_u32(inst.rd());
                let c_imm = em.b.const_u32(imm);
                let addr = if inst.ra() == RZ {
                    c_imm
                } else {
                    let ra_val = em.read_gpr_u32(inst.ra());
                    em.b.emit_res(OP_I_ADD, em.t_u32, &[ra_val, c_imm])
                };
                match subop {
                    0 => {
                        if let Some(tc) = em.var_task_count {
                            em.b.store(tc, val_u);
                        }
                    }
                    1 => {
                        if let Some(tp_var) = em.var_task_payload {
                            let c10 = em.b.const_u32(0x10);
                            let c2 = em.b.const_u32(2);
                            let c1023 = em.b.const_u32(1023);
                            let sub = em.b.emit_res(OP_I_SUB, em.t_u32, &[addr, c10]);
                            let sh = em.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, em.t_u32, &[sub, c2]);
                            let idx = em.b.glsl(em.t_u32, GLSL_U_MIN, &[sh, c1023]);
                            let tp_sc = if em.job.mesh_as_compute { SC_WORKGROUP } else { SC_TASK_PAYLOAD_WORKGROUP_EXT };
                            let ptr_tp = em.b.ty_ptr(tp_sc, em.t_u32);
                            let p = em.b.access_chain(ptr_tp, tp_var, &[idx]);
                            em.b.store(p, val_u);
                        }
                    }
                    2 => {
                        if let Some(mv_var) = em.var_mesh_mv {
                            let c2 = em.b.const_u32(2);
                            let c2176 = em.b.const_u32(2176);
                            let w = em.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, em.t_u32, &[addr, c2]);
                            let ok = em.b.emit_res(OP_U_LESS_THAN, em.t_bool, &[w, c2176]);
                            let then_l = em.b.alloc_id();
                            let merge_l = em.b.alloc_id();
                            em.b.selection_merge(merge_l);
                            em.b.branch_cond(ok, then_l, merge_l);
                            em.b.label(then_l);
                            let ptr_wg = em.b.ty_ptr(SC_WORKGROUP, em.t_u32);
                            let p = em.b.access_chain(ptr_wg, mv_var, &[w]);
                            em.b.store(p, val_u);
                            em.b.branch(merge_l);
                            em.b.label(merge_l);
                        }
                    }
                    3 => {
                        if let Some(mp) = em.var_mesh_mprims {
                            em.b.store(mp, val_u);
                        }
                    }
                    4 => {
                        if let Some(mib_var) = em.var_mesh_mib {
                            let c4 = em.b.const_u32(4);
                            let c192 = em.b.const_u32(192);
                            let cff = em.b.const_u32(0xff);
                            let ib = em.b.emit_res(OP_I_SUB, em.t_u32, &[addr, c4]);
                            let ok = em.b.emit_res(OP_U_LESS_THAN, em.t_bool, &[ib, c192]);
                            let then_l = em.b.alloc_id();
                            let merge_l = em.b.alloc_id();
                            em.b.selection_merge(merge_l);
                            em.b.branch_cond(ok, then_l, merge_l);
                            em.b.label(then_l);
                            let byte_v = em.b.emit_res(OP_BITWISE_AND, em.t_u32, &[val_u, cff]);
                            let ptr_wg = em.b.ty_ptr(SC_WORKGROUP, em.t_u32);
                            let p = em.b.access_chain(ptr_wg, mib_var, &[ib]);
                            em.b.store(p, byte_v);
                            em.b.branch(merge_l);
                            em.b.label(merge_l);
                        }
                    }
                    _ => {}
                }
            });
            return;
        }
        let cnt = (((inst.raw >> 47) & 3) + 1) as u32;
        let imm = ((inst.raw >> 20) & 0x7ff) as u32;
        self.with_guard_linear(inst, |em| {
            for i in 0..cnt {
                let off = imm + i * 4;
                let val_u = em.read_gpr_u32(inst.rd().saturating_add(i as u8)); // SrcB is bits 0..8
                em.store_attr_u32(off, val_u);
            }
        });
    }

    fn emit_ipa(&mut self, inst: &DecodedInst) {
        let imm = ((inst.raw >> 28) & 0x3ff) as u32;
        let ipa_op = ((inst.raw >> 54) & 3) as u32;
        let sat = ((inst.raw >> 51) & 1) != 0;

        let mut val_f = if imm == 0x3fc {
            // FrontFacing: returns -1 (0xFFFFFFFF) if front, 0 if back
            let ff = self.var_front_facing.map(|v| self.b.load(self.t_bool, v)).unwrap_or_else(|| self.b.const_bool(true));
            let ct = self.b.const_u32(0xffff_ffff);
            let cf = self.b.const_u32(0);
            let u = self.b.select(self.t_u32, ff, ct, cf);
            self.write_gpr_u32(inst, inst.rd(), u);
            return;
        } else {
            let u = self.load_attr_u32(imm, false, None);
            self.b.bitcast(self.t_f32, u)
        };

        // Perspective varying: multiply by gl_FragCoord.w (1/w), matching Maxwell & InstEmitAttribute.cs!
        if (0x80..0x280).contains(&imm) {
            let loc = ((imm - 0x80) >> 4) as usize;
            let is_persp = self
                .sph
                .map(|h| h.imap_types[loc].first_used() == PixelImap::Perspective)
                .unwrap_or(false);
            if is_persp {
                if let Some(fc) = self.var_frag_coord {
                    let c3 = self.b.const_i32(3);
                    let ptr_f = self.b.ty_ptr(SC_INPUT, self.t_f32);
                    let pw = self.b.access_chain(ptr_f, fc, &[c3]);
                    let w = self.b.load(self.t_f32, pw);
                    val_f = self.b.emit_res(OP_F_MUL, self.t_f32, &[val_f, w]);
                }
            }
        } else if imm == 0x70 || imm == 0x74 {
            // Divide FragCoord X/Y by support_buffer.render_scale[0]
            let c5 = self.b.const_i32(5);
            let c0 = self.b.const_i32(0);
            let ptr_u_f = self.b.ty_ptr(SC_UNIFORM, self.t_f32);
            let psc = self.b.access_chain(ptr_u_f, self.support_buf_var, &[c5, c0]);
            let sc = self.b.load(self.t_f32, psc);
            val_f = self.b.emit_res(OP_F_DIV, self.t_f32, &[val_f, sc]);
        }

        if ipa_op == 1 {
            let src_b = self.read_gpr_f32(inst.rb());
            val_f = self.b.emit_res(OP_F_MUL, self.t_f32, &[val_f, src_b]);
        }
        val_f = self.apply_fsat(val_f, sat);
        self.write_gpr_f32(inst, inst.rd(), val_f);
    }

    fn load_attr_u32(&mut self, off: u32, is_out: bool, vtx_idx: Option<u32>) -> u32 {
        match off {
            0x060 => self.var_primitive_id.map(|v| { let i = self.b.load(self.t_i32, v); self.b.bitcast(self.t_u32, i) }).unwrap_or_else(|| self.b.const_u32(0)),
            0x064 => self.var_layer_in.map(|v| { let i = self.b.load(self.t_i32, v); self.b.bitcast(self.t_u32, i) }).unwrap_or_else(|| self.b.const_u32(0)),
            0x070..=0x07f => {
                let comp = self.b.const_i32(((off - 0x070) >> 2) as i32);
                if self.job.stage == Stage::Fragment && !is_out {
                    if let Some(fc) = self.var_frag_coord {
                        let ptr = self.b.ty_ptr(SC_INPUT, self.t_f32);
                        let p = self.b.access_chain(ptr, fc, &[comp]);
                        let f = self.b.load(self.t_f32, p);
                        return self.b.bitcast(self.t_u32, f);
                    }
                } else if is_out {
                    if let Some(pv) = self.per_vertex_out {
                        let c0 = self.b.const_i32(0);
                        let ptr = self.b.ty_ptr(SC_OUTPUT, self.t_f32);
                        let p = self.b.access_chain(ptr, pv, &[c0, comp]);
                        let f = self.b.load(self.t_f32, p);
                        return self.b.bitcast(self.t_u32, f);
                    }
                } else if let (Some(pv), Some(vi)) = (self.per_vertex_in, vtx_idx) {
                    let c0 = self.b.const_i32(0);
                    let ptr = self.b.ty_ptr(SC_INPUT, self.t_f32);
                    let p = self.b.access_chain(ptr, pv, &[vi, c0, comp]);
                    let f = self.b.load(self.t_f32, p);
                    return self.b.bitcast(self.t_u32, f);
                }
                self.b.const_u32(0)
            }
            0x080..=0x27f => {
                let loc = ((off - 0x080) >> 4) as usize;
                let comp = self.b.const_i32(((off >> 2) & 3) as i32);
                let arr = if is_out { &self.out_user_vars } else { &self.in_user_vars };
                if let Some((var, at)) = arr[loc] {
                    let sc = if is_out { SC_OUTPUT } else { SC_INPUT };
                    let ety = match at {
                        AttrType::Float => self.t_f32,
                        AttrType::Sint => self.t_i32,
                        AttrType::Uint => self.t_u32,
                    };
                    let ptr = self.b.ty_ptr(sc, ety);
                    let p = if let Some(vi) = vtx_idx {
                        self.b.access_chain(ptr, var, &[vi, comp])
                    } else {
                        self.b.access_chain(ptr, var, &[comp])
                    };
                    let v = self.b.load(ety, p);
                    if ety == self.t_u32 { v } else { self.b.bitcast(self.t_u32, v) }
                } else {
                    self.b.const_u32(0)
                }
            }
            0x2e0..=0x2e7 => {
                if self.job.stage == Stage::Fragment && !is_out {
                    if let Some(pc) = self.var_point_coord {
                        let comp = self.b.const_i32(((off - 0x2e0) >> 2) as i32);
                        let ptr = self.b.ty_ptr(SC_INPUT, self.t_f32);
                        let p = self.b.access_chain(ptr, pc, &[comp]);
                        let f = self.b.load(self.t_f32, p);
                        return self.b.bitcast(self.t_u32, f);
                    }
                }
                self.b.const_u32(0)
            }
            0x2f8 => {
                // Maxwell InstanceId is 0-based: gl_InstanceIndex - gl_BaseInstance!
                if let Some(vi) = self.var_instance_index {
                    let inst_idx = self.b.load(self.t_i32, vi);
                    let val_i = if let Some(vb) = self.var_base_instance {
                        let base = self.b.load(self.t_i32, vb);
                        self.b.emit_res(OP_I_SUB, self.t_i32, &[inst_idx, base])
                    } else {
                        inst_idx
                    };
                    self.b.bitcast(self.t_u32, val_i)
                } else {
                    self.b.const_u32(0)
                }
            }
            0x2fc => self.var_vertex_index.map(|v| { let i = self.b.load(self.t_i32, v); self.b.bitcast(self.t_u32, i) }).unwrap_or_else(|| self.b.const_u32(0)),
            _ => self.b.const_u32(0),
        }
    }

    fn store_attr_u32(&mut self, off: u32, val_u: u32) {
        match off {
            0x064 => {
                if let Some(lv) = self.gs_layer_var {
                    let i = self.b.bitcast(self.t_i32, val_u);
                    self.b.store(lv, i);
                } else if let Some(v) = self.var_layer_out {
                    let i = self.b.bitcast(self.t_i32, val_u);
                    self.b.store(v, i);
                }
            }
            0x068 => {
                if let Some(vv) = self.gs_viewport_var {
                    let i = self.b.bitcast(self.t_i32, val_u);
                    self.b.store(vv, i);
                } else if let Some(v) = self.var_viewport_out {
                    let i = self.b.bitcast(self.t_i32, val_u);
                    self.b.store(v, i);
                }
            }
            0x06c => {
                if let Some(pv) = self.per_vertex_out {
                    let c1 = self.b.const_i32(1);
                    let ptr = self.b.ty_ptr(SC_OUTPUT, self.t_f32);
                    let p = self.b.access_chain(ptr, pv, &[c1]);
                    let f = self.b.bitcast(self.t_f32, val_u);
                    self.b.store(p, f);
                }
            }
            0x070..=0x07f => {
                if let Some(pv) = self.per_vertex_out {
                    let c0 = self.b.const_i32(0);
                    let comp = self.b.const_i32(((off - 0x070) >> 2) as i32);
                    let ptr = self.b.ty_ptr(SC_OUTPUT, self.t_f32);
                    let p = self.b.access_chain(ptr, pv, &[c0, comp]);
                    let f = self.b.bitcast(self.t_f32, val_u);
                    self.b.store(p, f);
                }
            }
            0x080..=0x27f => {
                let loc = ((off - 0x080) >> 4) as usize;
                let comp = self.b.const_i32(((off >> 2) & 3) as i32);
                if let Some((var, _)) = self.out_user_vars[loc] {
                    let ptr = self.b.ty_ptr(SC_OUTPUT, self.t_f32);
                    let p = self.b.access_chain(ptr, var, &[comp]);
                    let f = self.b.bitcast(self.t_f32, val_u);
                    self.b.store(p, f);
                }
            }
            0x2c0..=0x2df => {
                if self.has_clip_in_pv {
                    if let Some(pv) = self.per_vertex_out {
                        let idx = ((off - 0x2c0) >> 2) as i32;
                        let c2 = self.b.const_i32(2);
                        let ci = self.b.const_i32(idx);
                        let ptr = self.b.ty_ptr(SC_OUTPUT, self.t_f32);
                        let p = self.b.access_chain(ptr, pv, &[c2, ci]);
                        let f = self.b.bitcast(self.t_f32, val_u);
                        self.b.store(p, f);
                    }
                }
            }
            0x3a0 => {
                if let Some(v) = self.gs_viewport_mask_var {
                    self.b.store(v, val_u);
                }
            }
            _ => {}
        }
    }

    // ---- Texture & Surface Instructions ----

    fn emit_texture(&mut self, inst: &DecodedInst) {
        let Some(&tidx) = self.res.inst_tex.get(&inst.addr) else {
            return;
        };
        let tdesc = self.res.textures[tidx].clone();
        let (tvar, img_ty, var_ty) = self.tex_vars[tidx];
        let stype = tdesc.sampler_type;
        let sample_elem_ty = match tdesc.format.component_kind() {
            AttrType::Uint => self.t_u32,
            AttrType::Sint => self.t_i32,
            AttrType::Float => self.t_f32,
        };
        let sample_v4_ty = match tdesc.format.component_kind() {
            AttrType::Uint => self.t_v4u,
            AttrType::Sint => self.t_v4i,
            AttrType::Float => self.t_v4f,
        };

        let is_bindless = matches!(
            inst.kind,
            OpKind::TexB | OpKind::TldB | OpKind::Tld4B | OpKind::TxdB | OpKind::TxqB | OpKind::TmmlB
        );
        let can_implicit_lod = self.job.stage == Stage::Fragment;

        // Handle TXQ / TXQB separately
        if matches!(inst.kind, OpKind::Txq | OpKind::TxqB) {
            let wmask = ((inst.raw >> 31) & 0xf) as u32;
            let query = ((inst.raw >> 22) & 0x3f) as u32;
            let lod_reg = if is_bindless { inst.ra().saturating_add(1) } else { inst.ra() };
            let lod_i = self.read_gpr_i32(lod_reg);
            let loaded = self.b.load(var_ty, tvar);
            let img = if var_ty == img_ty {
                loaded
            } else {
                self.b.emit_res(OP_IMAGE, img_ty, &[loaded])
            };
            let comps = self.emit_txq_values(img, stype, query, lod_i);
            let mut dst = inst.rd();
            for c in 0..4usize {
                if (wmask & (1 << c)) != 0 {
                    self.write_gpr_u32(inst, dst, comps[c]);
                    dst = dst.saturating_add(1);
                }
            }
            return;
        }

        let is_unnorm = tdesc.unnormalized || self.res.inst_unnorm_tex.contains(&inst.addr);

        // Handle TEXS / TLDS / TLD4S
        if matches!(
            inst.kind,
            OpKind::Texs | OpKind::TexsF16 | OpKind::Tlds | OpKind::TldsF16 | OpKind::Tld4s | OpKind::Tld4sF16
        ) {
            self.emit_texs(inst, tvar, img_ty, var_ty, stype, sample_elem_ty, sample_v4_ty, can_implicit_lod, is_unnorm);
            return;
        }

        // Standard TEX / TEXB / TLD / TLDB / TLD4 / TLD4B / TXD / TXDB / TMML / TMMLB
        let wmask = ((inst.raw >> 31) & 0xf) as u32;
        if inst.rd() == RZ || wmask == 0 {
            return;
        }

        let mut ra = inst.ra();
        let mut rb = inst.rb();
        let is_fetch = matches!(inst.kind, OpKind::Tld | OpKind::TldB);
        let is_gather = matches!(inst.kind, OpKind::Tld4 | OpKind::Tld4B);
        let is_grad = matches!(inst.kind, OpKind::Txd | OpKind::TxdB);
        let is_tmml = matches!(inst.kind, OpKind::Tmml | OpKind::TmmlB);
        let is_array = stype.is_array();
        let is_shadow = stype.is_shadow();
        let is_ms = stype.is_multisample();
        let is_buf = stype.base() == SamplerType::TEXTURE_BUFFER;
        let orig_dim = ((inst.raw >> 28) & 7) as u32;
        let was_1d = orig_dim == 0 || orig_dim == 1;
        let coord_dims = if is_buf { 1 } else if was_1d { 1 } else { stype.dims() };

        // Consume bindless handle register (TxdB uses Ra, others use Rb)
        if is_bindless {
            if is_grad {
                let _ = self.next_reg_u32(&mut ra);
            } else {
                let _ = self.next_reg_u32(&mut rb);
            }
        }

        // Array index comes first in Ra for Tex/Tld/Tld4; for Txd it's in packedParams after coords
        let array_idx_u = if is_array && !is_grad {
            Some(self.next_reg_u32(&mut ra))
        } else {
            None
        };

        let mut raw_coords = Vec::with_capacity(4);
        for _ in 0..coord_dims {
            raw_coords.push(self.next_reg_u32(&mut ra));
        }
        if was_1d && !is_buf {
            raw_coords.push(self.b.const_u32(0)); // 1D -> 2D padding
        }
        let array_idx_u = if is_array && is_grad {
            let packed = self.next_reg_u32(&mut ra);
            let mask16 = self.b.const_u32(0xffff);
            Some(self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[packed, mask16]))
        } else {
            array_idx_u
        };

        let loaded = self.b.load(var_ty, tvar);
        let offset_dims = if is_buf { 1 } else if was_1d { 2 } else { coord_dims };
        let const_aoffi = self.res.inst_aoffi.get(&inst.addr).copied();

        let result_v4_u = if is_tmml {
            let coord_id = self.build_float_tex_coord_norm(&raw_coords, None, is_unnorm, loaded, var_ty, img_ty, stype);
            let v2 = self.b.emit_res(OP_IMAGE_QUERY_LOD, self.t_v2f, &[loaded, coord_id]);
            // NVIDIA TMML returns signed 8.8 fixed-point integers with components reversed
            // relative to GLSL/SPIR-V OpImageQueryLod (which returns (mipmap, lambda)):
            //   comp 0 = uint(int(lod.y * 256.0))  (unclamped lambda)
            //   comp 1 = uint(int(lod.x * 256.0))  (clamped mipmap level)
            let x = self.b.emit_res(OP_COMPOSITE_EXTRACT, self.t_f32, &[v2, 0]);
            let y = self.b.emit_res(OP_COMPOSITE_EXTRACT, self.t_f32, &[v2, 1]);
            let c256 = self.b.const_f32(256.0);
            let xs = self.b.emit_res(OP_F_MUL, self.t_f32, &[x, c256]);
            let ys = self.b.emit_res(OP_F_MUL, self.t_f32, &[y, c256]);
            let xi = self.b.emit_res(OP_CONVERT_F_TO_S, self.t_i32, &[xs]);
            let yi = self.b.emit_res(OP_CONVERT_F_TO_S, self.t_i32, &[ys]);
            let xu = self.b.bitcast(self.t_u32, xi);
            let yu = self.b.bitcast(self.t_u32, yi);
            let c0 = self.b.const_u32(0);
            [yu, xu, c0, c0]
        } else if is_fetch {
            // OpImageFetch on Image
            let img = if var_ty == img_ty {
                loaded
            } else {
                self.b.emit_res(OP_IMAGE, img_ty, &[loaded])
            };
            let has_lod = ((inst.raw >> 55) & 1) != 0;
            let lod_u = if has_lod { self.next_reg_u32(&mut rb) } else { self.b.const_u32(0) };
            let toff = ((inst.raw >> 35) & 1) != 0;
            if toff { let _ = self.next_reg_u32(&mut rb); }
            let ms_sample = if is_ms { self.next_reg_u32(&mut rb) } else { self.b.const_u32(0) };

            let mut icoords: Vec<u32> = raw_coords.iter().map(|&u| self.b.bitcast(self.t_i32, u)).collect();
            if let Some(ai) = array_idx_u {
                icoords.push(self.b.bitcast(self.t_i32, ai));
            }
            let coord_id = self.pack_ivec(&icoords);
            let off_const = if toff && !is_buf {
                const_aoffi.map(|v| self.build_const_aoffi(v, offset_dims, was_1d, false))
            } else {
                None
            };
            let v4 = if is_buf {
                self.b.emit_res(OP_IMAGE_FETCH, sample_v4_ty, &[img, coord_id])
            } else if is_ms {
                let s_i = self.b.bitcast(self.t_i32, ms_sample);
                if let Some(oc) = off_const {
                    self.b.emit_res(OP_IMAGE_FETCH, sample_v4_ty, &[img, coord_id, IMG_OP_CONST_OFFSET | IMG_OP_SAMPLE, oc, s_i])
                } else {
                    self.b.emit_res(OP_IMAGE_FETCH, sample_v4_ty, &[img, coord_id, IMG_OP_SAMPLE, s_i])
                }
            } else {
                let l_i = self.b.bitcast(self.t_i32, lod_u);
                if let Some(oc) = off_const {
                    self.b.emit_res(OP_IMAGE_FETCH, sample_v4_ty, &[img, coord_id, IMG_OP_LOD | IMG_OP_CONST_OFFSET, l_i, oc])
                } else {
                    self.b.emit_res(OP_IMAGE_FETCH, sample_v4_ty, &[img, coord_id, IMG_OP_LOD, l_i])
                }
            };
            self.extract_v4_to_u32s(v4, sample_elem_ty)
        } else if is_gather {
            let toff = if is_bindless { ((inst.raw >> 36) & 3) as u32 } else { ((inst.raw >> 54) & 3) as u32 };
            let comp = if is_bindless { ((inst.raw >> 38) & 3) as u32 } else { ((inst.raw >> 56) & 3) as u32 };
            let off_reg = if toff == 1 {
                Some(self.next_reg_u32(&mut rb))
            } else if toff == 2 {
                let r0 = self.next_reg_u32(&mut rb);
                let _ = self.next_reg_u32(&mut rb);
                Some(r0)
            } else {
                None
            };
            let dref = if is_shadow { Some(self.next_reg_f32(&mut rb)) } else { None };
            let coord_id = self.build_float_tex_coord_norm(&raw_coords, array_idx_u, is_unnorm, loaded, var_ty, img_ty, stype);
            let (off_mask, off_val) = if toff == 1 && stype.base() != SamplerType::TEXTURE_CUBE {
                if let Some(v) = const_aoffi {
                    (IMG_OP_CONST_OFFSET, Some(self.build_const_aoffi(v, offset_dims, was_1d, true)))
                } else if let Some(or) = off_reg {
                    (IMG_OP_OFFSET, Some(self.build_dyn_gather_offset(or, offset_dims, was_1d)))
                } else {
                    (0, None)
                }
            } else {
                (0, None)
            };
            let v4 = if let Some(dr) = dref {
                if let Some(ov) = off_val {
                    self.b.emit_res(OP_IMAGE_DREF_GATHER, self.t_v4f, &[loaded, coord_id, dr, off_mask, ov])
                } else {
                    self.b.emit_res(OP_IMAGE_DREF_GATHER, self.t_v4f, &[loaded, coord_id, dr])
                }
            } else {
                let cc = self.b.const_i32(comp as i32);
                if let Some(ov) = off_val {
                    self.b.emit_res(OP_IMAGE_GATHER, sample_v4_ty, &[loaded, coord_id, cc, off_mask, ov])
                } else {
                    self.b.emit_res(OP_IMAGE_GATHER, sample_v4_ty, &[loaded, coord_id, cc])
                }
            };
            self.extract_v4_to_u32s(v4, if dref.is_some() { self.t_f32 } else { sample_elem_ty })
        } else if is_grad {
            // SM86 TXD / TXD.B packs explicit derivatives interleaved per coordinate:
            // (du/dx, du/dy[, dv/dx, dv/dy[, dw/dx, dw/dy]]).
            let mut ddx = Vec::new();
            let mut ddy = Vec::new();
            for _ in 0..coord_dims {
                ddx.push(self.next_reg_f32(&mut rb));
                ddy.push(self.next_reg_f32(&mut rb));
                if was_1d {
                    ddx.push(self.b.const_f32(0.0));
                    ddy.push(self.b.const_f32(0.0));
                }
            }
            let coord_id = self.build_float_tex_coord_norm(&raw_coords, array_idx_u, is_unnorm, loaded, var_ty, img_ty, stype);
            if is_unnorm {
                self.normalize_unnorm_f32_slice(loaded, var_ty, img_ty, stype, &mut ddx);
                self.normalize_unnorm_f32_slice(loaded, var_ty, img_ty, stype, &mut ddy);
            }
            let dx_id = self.pack_fvec(&ddx);
            let dy_id = self.pack_fvec(&ddy);
            let v4 = self.b.emit_res(
                OP_IMAGE_SAMPLE_EXPLICIT_LOD,
                sample_v4_ty,
                &[loaded, coord_id, IMG_OP_GRAD, dx_id, dy_id],
            );
            self.extract_v4_to_u32s(v4, sample_elem_ty)
        } else {
            // TEX / TEXB
            let lod_mode = if is_bindless { ((inst.raw >> 37) & 7) as u32 } else { ((inst.raw >> 55) & 7) as u32 };
            let aoffi = if is_bindless { ((inst.raw >> 36) & 1) != 0 } else { ((inst.raw >> 54) & 1) != 0 };
            let has_lod_reg = lod_mode > 1;
            let lod_f = if has_lod_reg {
                self.next_reg_f32(&mut rb)
            } else {
                self.b.const_f32(0.0)
            };
            if aoffi { let _ = self.next_reg_u32(&mut rb); }
            let dref = if is_shadow { Some(self.next_reg_f32(&mut rb)) } else { None };
            let coord_id = self.build_float_tex_coord_norm(&raw_coords, array_idx_u, is_unnorm, loaded, var_ty, img_ty, stype);
            let off_const = if aoffi && stype.base() != SamplerType::TEXTURE_CUBE {
                const_aoffi.map(|v| self.build_const_aoffi(v, offset_dims, was_1d, false))
            } else {
                None
            };

            let is_explicit = matches!(lod_mode, 1 | 3 | 7) || !can_implicit_lod;
            let is_bias = matches!(lod_mode, 2 | 6) && can_implicit_lod;

            if let Some(dr) = dref {
                let s = if is_explicit {
                    if let Some(oc) = off_const {
                        self.b.emit_res(OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD, self.t_f32, &[loaded, coord_id, dr, IMG_OP_LOD | IMG_OP_CONST_OFFSET, lod_f, oc])
                    } else {
                        self.b.emit_res(OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD, self.t_f32, &[loaded, coord_id, dr, IMG_OP_LOD, lod_f])
                    }
                } else if is_bias {
                    if let Some(oc) = off_const {
                        self.b.emit_res(OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD, self.t_f32, &[loaded, coord_id, dr, IMG_OP_BIAS | IMG_OP_CONST_OFFSET, lod_f, oc])
                    } else {
                        self.b.emit_res(OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD, self.t_f32, &[loaded, coord_id, dr, IMG_OP_BIAS, lod_f])
                    }
                } else if let Some(oc) = off_const {
                    self.b.emit_res(OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD, self.t_f32, &[loaded, coord_id, dr, IMG_OP_CONST_OFFSET, oc])
                } else {
                    self.b.emit_res(OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD, self.t_f32, &[loaded, coord_id, dr])
                };
                let su = self.b.bitcast(self.t_u32, s);
                [su, su, su, su]
            } else {
                let v4 = if is_explicit {
                    if let Some(oc) = off_const {
                        self.b.emit_res(OP_IMAGE_SAMPLE_EXPLICIT_LOD, sample_v4_ty, &[loaded, coord_id, IMG_OP_LOD | IMG_OP_CONST_OFFSET, lod_f, oc])
                    } else {
                        self.b.emit_res(OP_IMAGE_SAMPLE_EXPLICIT_LOD, sample_v4_ty, &[loaded, coord_id, IMG_OP_LOD, lod_f])
                    }
                } else if is_bias {
                    if let Some(oc) = off_const {
                        self.b.emit_res(OP_IMAGE_SAMPLE_IMPLICIT_LOD, sample_v4_ty, &[loaded, coord_id, IMG_OP_BIAS | IMG_OP_CONST_OFFSET, lod_f, oc])
                    } else {
                        self.b.emit_res(OP_IMAGE_SAMPLE_IMPLICIT_LOD, sample_v4_ty, &[loaded, coord_id, IMG_OP_BIAS, lod_f])
                    }
                } else if let Some(oc) = off_const {
                    self.b.emit_res(OP_IMAGE_SAMPLE_IMPLICIT_LOD, sample_v4_ty, &[loaded, coord_id, IMG_OP_CONST_OFFSET, oc])
                } else {
                    self.b.emit_res(OP_IMAGE_SAMPLE_IMPLICIT_LOD, sample_v4_ty, &[loaded, coord_id])
                };
                self.extract_v4_to_u32s(v4, sample_elem_ty)
            }
        };

        let mut dst = inst.rd();
        for c in 0..4usize {
            if (wmask & (1 << c)) != 0 {
                self.write_gpr_u32(inst, dst, result_v4_u[c]);
                dst = dst.saturating_add(1);
            }
        }
    }

    fn emit_texs(
        &mut self,
        inst: &DecodedInst,
        tvar: u32,
        img_ty: u32,
        var_ty: u32,
        stype: SamplerType,
        sample_elem_ty: u32,
        sample_v4_ty: u32,
        can_implicit_lod: bool,
        is_unnorm: bool,
    ) {
        let mask_lut: [[u32; 8]; 2] = [
            [0b0001, 0b0010, 0b0100, 0b1000, 0b0011, 0b1001, 0b1010, 0b1100],
            [0b0111, 0b1011, 0b1101, 0b1110, 0b1111, 0b0000, 0b0000, 0b0000],
        ];
        let rd0 = inst.rd();
        let rd2 = ((inst.raw >> 28) & 0xff) as u8;
        if rd0 == RZ && rd2 == RZ {
            return;
        }
        let widx = ((inst.raw >> 50) & 7) as usize;
        let is_f16 = matches!(inst.kind, OpKind::TexsF16 | OpKind::TldsF16 | OpKind::Tld4sF16);
        let wmask = if matches!(inst.kind, OpKind::Tld4s | OpKind::Tld4sF16) {
            0b1111
        } else {
            mask_lut[if rd2 == RZ { 0 } else { 1 }][widx]
        };
        let mut ra = inst.ra();
        let mut rb = inst.rb();
        let loaded = self.b.load(var_ty, tvar);

        let res_u = if matches!(inst.kind, OpKind::Texs | OpKind::TexsF16) {
            let target = ((inst.raw >> 53) & 0xf) as u32;
            let f0 = self.b.const_f32(0.0);
            let (coords, arr, dref, explicit_lod) = match target {
                0 => { let x = self.next_reg_u32(&mut ra); let z = self.b.const_u32(0); (vec![x, z], None, None, Some(f0)) }
                1 => { let x = self.next_reg_u32(&mut ra); let y = self.next_reg_u32(&mut rb); (vec![x, y], None, None, None) }
                2 => { let x = self.next_reg_u32(&mut ra); let y = self.next_reg_u32(&mut rb); (vec![x, y], None, None, Some(f0)) }
                3 => {
                    let x = self.next_reg_u32(&mut ra); let y = self.next_reg_u32(&mut ra); let l = self.next_reg_f32(&mut rb);
                    (vec![x, y], None, None, Some(l))
                }
                4 => {
                    let x = self.next_reg_u32(&mut ra); let y = self.next_reg_u32(&mut ra); let d = self.next_reg_f32(&mut rb);
                    (vec![x, y], None, Some(d), None)
                }
                5 => {
                    let x = self.next_reg_u32(&mut ra); let y = self.next_reg_u32(&mut ra); let d = self.next_reg_f32(&mut rb); let l = self.next_reg_f32(&mut rb);
                    (vec![x, y], None, Some(d), Some(l))
                }
                6 => {
                    let x = self.next_reg_u32(&mut ra); let y = self.next_reg_u32(&mut ra); let d = self.next_reg_f32(&mut rb);
                    (vec![x, y], None, Some(d), Some(f0))
                }
                7 => {
                    let ai = self.next_reg_u32(&mut ra); let x = self.next_reg_u32(&mut ra); let y = self.next_reg_u32(&mut rb);
                    (vec![x, y], Some(ai), None, None)
                }
                8 => {
                    let ai = self.next_reg_u32(&mut ra); let x = self.next_reg_u32(&mut ra); let y = self.next_reg_u32(&mut rb);
                    (vec![x, y], Some(ai), None, Some(f0))
                }
                9 => {
                    let ai = self.next_reg_u32(&mut ra); let x = self.next_reg_u32(&mut ra); let y = self.next_reg_u32(&mut rb); let d = self.next_reg_f32(&mut rb);
                    (vec![x, y], Some(ai), Some(d), Some(f0))
                }
                10 | 12 => {
                    let x = self.next_reg_u32(&mut ra); let y = self.next_reg_u32(&mut ra); let z = self.next_reg_u32(&mut rb);
                    (vec![x, y, z], None, None, None)
                }
                11 => {
                    let x = self.next_reg_u32(&mut ra); let y = self.next_reg_u32(&mut ra); let z = self.next_reg_u32(&mut rb);
                    (vec![x, y, z], None, None, Some(f0))
                }
                13 => {
                    let x = self.next_reg_u32(&mut ra); let y = self.next_reg_u32(&mut ra); let z = self.next_reg_u32(&mut rb); let l = self.next_reg_f32(&mut rb);
                    (vec![x, y, z], None, None, Some(l))
                }
                _ => { let x = self.next_reg_u32(&mut ra); let y = self.next_reg_u32(&mut rb); (vec![x, y], None, None, None) }
            };
            let coord_id = self.build_float_tex_coord_norm(&coords, arr, is_unnorm, loaded, var_ty, img_ty, stype);
            let use_lod = explicit_lod.or_else(|| if !can_implicit_lod { Some(f0) } else { None });
            if let Some(dr) = dref {
                let s = if let Some(l) = use_lod {
                    self.b.emit_res(OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD, self.t_f32, &[loaded, coord_id, dr, IMG_OP_LOD, l])
                } else {
                    self.b.emit_res(OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD, self.t_f32, &[loaded, coord_id, dr])
                };
                let su = self.b.bitcast(self.t_u32, s);
                [su, su, su, su]
            } else {
                let v4 = if let Some(l) = use_lod {
                    self.b.emit_res(OP_IMAGE_SAMPLE_EXPLICIT_LOD, sample_v4_ty, &[loaded, coord_id, IMG_OP_LOD, l])
                } else {
                    self.b.emit_res(OP_IMAGE_SAMPLE_IMPLICIT_LOD, sample_v4_ty, &[loaded, coord_id])
                };
                self.extract_v4_to_u32s(v4, sample_elem_ty)
            }
        } else if matches!(inst.kind, OpKind::Tlds | OpKind::TldsF16) {
            let img = if var_ty == img_ty { loaded } else { self.b.emit_res(OP_IMAGE, img_ty, &[loaded]) };
            let target = ((inst.raw >> 53) & 0xf) as u32;
            let i0 = self.b.const_i32(0);
            let is_buf = stype.base() == SamplerType::TEXTURE_BUFFER;
            let (icoords, lod_or_samp, is_ms) = match target {
                0 => {
                    let x = self.next_reg_i32(&mut ra);
                    if is_buf { (vec![x], i0, false) } else { (vec![x, i0], i0, false) }
                }
                1 => {
                    let x = self.next_reg_i32(&mut ra);
                    let l = self.next_reg_i32(&mut rb);
                    (vec![x, i0], l, false)
                }
                2 => {
                    let x = self.next_reg_i32(&mut ra);
                    let y = self.next_reg_i32(&mut rb);
                    (vec![x, y], i0, false)
                }
                4 => {
                    let x = self.next_reg_i32(&mut ra);
                    let y = self.next_reg_i32(&mut ra);
                    (vec![x, y], i0, false)
                }
                5 | 0xc => {
                    let x = self.next_reg_i32(&mut ra);
                    let y = self.next_reg_i32(&mut ra);
                    let l = self.next_reg_i32(&mut rb);
                    (vec![x, y], l, false)
                }
                6 => {
                    let x = self.next_reg_i32(&mut ra);
                    let y = self.next_reg_i32(&mut ra);
                    let s = self.next_reg_i32(&mut rb);
                    (vec![x, y], s, true)
                }
                7 => {
                    let x = self.next_reg_i32(&mut ra);
                    let y = self.next_reg_i32(&mut ra);
                    let z = self.next_reg_i32(&mut rb);
                    (vec![x, y, z], i0, false)
                }
                8 => {
                    let ai = self.next_reg_i32(&mut ra);
                    let x = self.next_reg_i32(&mut rb);
                    let y = self.next_reg_i32(&mut rb);
                    (vec![x, y, ai], i0, false)
                }
                _ => {
                    let x = self.next_reg_i32(&mut ra);
                    let y = self.next_reg_i32(&mut rb);
                    (vec![x, y], i0, false)
                }
            };
            let coord_id = self.pack_ivec(&icoords);
            let v4 = if is_buf {
                self.b.emit_res(OP_IMAGE_FETCH, sample_v4_ty, &[img, coord_id])
            } else if is_ms {
                self.b.emit_res(OP_IMAGE_FETCH, sample_v4_ty, &[img, coord_id, IMG_OP_SAMPLE, lod_or_samp])
            } else {
                self.b.emit_res(OP_IMAGE_FETCH, sample_v4_ty, &[img, coord_id, IMG_OP_LOD, lod_or_samp])
            };
            self.extract_v4_to_u32s(v4, sample_elem_ty)
        } else {
            // TLD4S (per InstDecoders.cs: dc = bit 50, aoffi = bit 51, comp = bits 52..53)
            let dc = ((inst.raw >> 50) & 1) != 0;
            let aoffi = ((inst.raw >> 51) & 1) != 0;
            let comp = ((inst.raw >> 52) & 3) as i32;
            let (x, y) = if !(dc || aoffi) {
                (self.next_reg_u32(&mut ra), self.next_reg_u32(&mut rb))
            } else {
                (self.next_reg_u32(&mut ra), self.next_reg_u32(&mut ra))
            };
            let off_reg = if aoffi { Some(self.next_reg_u32(&mut rb)) } else { None };
            let coord_id = self.build_float_tex_coord_norm(&[x, y], None, is_unnorm, loaded, var_ty, img_ty, stype);
            let const_aoffi = self.res.inst_aoffi.get(&inst.addr).copied();
            let (off_mask, off_val) = if aoffi {
                if let Some(v) = const_aoffi {
                    (IMG_OP_CONST_OFFSET, Some(self.build_const_aoffi(v, 2, false, true)))
                } else if let Some(or) = off_reg {
                    (IMG_OP_OFFSET, Some(self.build_dyn_gather_offset(or, 2, false)))
                } else {
                    (0, None)
                }
            } else {
                (0, None)
            };
            let v4 = if dc {
                let dr = self.next_reg_f32(&mut rb);
                if let Some(ov) = off_val {
                    self.b.emit_res(OP_IMAGE_DREF_GATHER, self.t_v4f, &[loaded, coord_id, dr, off_mask, ov])
                } else {
                    self.b.emit_res(OP_IMAGE_DREF_GATHER, self.t_v4f, &[loaded, coord_id, dr])
                }
            } else {
                let cc = self.b.const_i32(comp);
                if let Some(ov) = off_val {
                    self.b.emit_res(OP_IMAGE_GATHER, sample_v4_ty, &[loaded, coord_id, cc, off_mask, ov])
                } else {
                    self.b.emit_res(OP_IMAGE_GATHER, sample_v4_ty, &[loaded, coord_id, cc])
                }
            };
            self.extract_v4_to_u32s(v4, if dc { self.t_f32 } else { sample_elem_ty })
        };

        let mut picked = Vec::new();
        for c in 0..4usize {
            if (wmask & (1 << c)) != 0 {
                picked.push(res_u[c]);
            }
        }
        if is_f16 {
            let f0 = self.b.const_f32(0.0);
            let mut fs = [f0; 4];
            for (i, &u) in picked.iter().enumerate().take(4) {
                fs[i] = self.b.bitcast(self.t_f32, u);
            }
            let v0 = self.b.emit_res(OP_COMPOSITE_CONSTRUCT, self.t_v2f, &[fs[0], fs[1]]);
            let p0 = self.b.glsl(self.t_u32, GLSL_PACK_HALF_2X16, &[v0]);
            self.write_gpr_u32(inst, rd0, p0);
            let v1 = self.b.emit_res(OP_COMPOSITE_CONSTRUCT, self.t_v2f, &[fs[2], fs[3]]);
            let p1 = self.b.glsl(self.t_u32, GLSL_PACK_HALF_2X16, &[v1]);
            self.write_gpr_u32(inst, rd2, p1);
        } else {
            for (i, &u) in picked.iter().enumerate() {
                let dst = if i < 2 {
                    if rd0 < RZ { rd0.saturating_add(i as u8) } else { RZ }
                } else if rd2 < RZ {
                    rd2.saturating_add((i - 2) as u8)
                } else {
                    RZ
                };
                self.write_gpr_u32(inst, dst, u);
            }
        }
    }

    fn emit_txq_values(&mut self, img: u32, stype: SamplerType, query: u32, lod_i: u32) -> [u32; 4] {
        let c0 = self.b.const_u32(0);
        if query == 2 {
            // TexHeaderTextureType -> samples in z (index 2)
            let samples = if stype.is_multisample() {
                let s = self.b.emit_res(OP_IMAGE_QUERY_SAMPLES, self.t_i32, &[img]);
                self.b.bitcast(self.t_u32, s)
            } else {
                self.b.const_u32(1)
            };
            return [c0, c0, samples, c0];
        }
        // TexHeaderDimension (1): x, y, z/layers, mip_levels
        let is_ms = stype.is_multisample();
        let is_buf = stype.base() == SamplerType::TEXTURE_BUFFER;
        let dim_comps = stype.dims() + if stype.is_array() { 1 } else { 0 };
        let res_ty = match dim_comps {
            1 => self.t_i32,
            2 => self.t_v2i,
            _ => self.t_v3i,
        };
        let sz = if is_ms || is_buf {
            self.b.emit_res(OP_IMAGE_QUERY_SIZE, res_ty, &[img])
        } else {
            self.b.emit_res(OP_IMAGE_QUERY_SIZE_LOD, res_ty, &[img, lod_i])
        };
        let mut out = [c0; 4];
        if dim_comps == 1 {
            out[0] = self.b.bitcast(self.t_u32, sz);
        } else {
            for i in 0..dim_comps.min(3) {
                let e = self.b.emit_res(OP_COMPOSITE_EXTRACT, self.t_i32, &[sz, i as u32]);
                out[i] = self.b.bitcast(self.t_u32, e);
            }
        }
        out[3] = if is_ms || is_buf {
            self.b.const_u32(1)
        } else {
            let lv = self.b.emit_res(OP_IMAGE_QUERY_LEVELS, self.t_i32, &[img]);
            self.b.bitcast(self.t_u32, lv)
        };
        out
    }

    fn build_const_aoffi(&mut self, packed: u32, dims: usize, was_1d: bool, is_gather: bool) -> u32 {
        let mut comps = Vec::with_capacity(dims);
        let real_dims = if was_1d { 1 } else { dims };
        for i in 0..real_dims {
            let v = if is_gather {
                let raw = ((packed >> (i * 8)) & 0x3f) as i32;
                (raw << 26) >> 26
            } else {
                let raw = ((packed >> (i * 4)) & 0xf) as i32;
                (raw << 28) >> 28
            };
            comps.push(self.b.const_i32(v));
        }
        if was_1d {
            comps.push(self.b.const_i32(0));
        }
        match comps.len() {
            1 => comps[0],
            2 => self.b.const_composite(self.t_v2i, &comps),
            _ => self.b.const_composite(self.t_v3i, &comps[..3]),
        }
    }

    fn build_dyn_gather_offset(&mut self, packed_u: u32, dims: usize, was_1d: bool) -> u32 {
        let packed_i = self.b.bitcast(self.t_i32, packed_u);
        let c6 = self.b.const_i32(6);
        let mut comps = Vec::with_capacity(dims);
        let real_dims = if was_1d { 1 } else { dims };
        for i in 0..real_dims {
            let off = self.b.const_i32((i * 8) as i32);
            let ex = self.b.emit_res(OP_BITFIELD_S_EXTRACT, self.t_i32, &[packed_i, off, c6]);
            comps.push(ex);
        }
        if was_1d {
            comps.push(self.b.const_i32(0));
        }
        self.pack_ivec(&comps)
    }

    fn normalize_unnorm_f32_slice(
        &mut self,
        loaded: u32,
        var_ty: u32,
        img_ty: u32,
        stype: SamplerType,
        vals: &mut [u32],
    ) {
        if stype.base() == SamplerType::TEXTURE_CUBE
            || stype.base() == SamplerType::TEXTURE_BUFFER
            || stype.is_multisample()
        {
            return;
        }
        let spatial = stype.dims();
        if spatial == 0 || vals.is_empty() {
            return;
        }
        let img = if var_ty == img_ty {
            loaded
        } else {
            self.b.emit_res(OP_IMAGE, img_ty, &[loaded])
        };
        let dim_comps = spatial + if stype.is_array() { 1 } else { 0 };
        let res_ty = match dim_comps {
            1 => self.t_i32,
            2 => self.t_v2i,
            _ => self.t_v3i,
        };
        let lod0 = self.b.const_i32(0);
        let sz = self.b.emit_res(OP_IMAGE_QUERY_SIZE_LOD, res_ty, &[img, lod0]);
        let c1 = self.b.const_i32(1);
        for i in 0..spatial.min(vals.len()) {
            let si = if dim_comps == 1 {
                sz
            } else {
                self.b.emit_res(OP_COMPOSITE_EXTRACT, self.t_i32, &[sz, i as u32])
            };
            let clamped = self.b.glsl(self.t_i32, GLSL_S_MAX, &[si, c1]);
            let sf = self.b.emit_res(OP_CONVERT_S_TO_F, self.t_f32, &[clamped]);
            let div = self.b.emit_res(OP_F_DIV, self.t_f32, &[vals[i], sf]);
            self.b.decorate(div, DEC_NO_CONTRACTION, &[]);
            vals[i] = div;
        }
    }

    fn build_float_tex_coord_norm(
        &mut self,
        raw_coords: &[u32],
        array_idx_u: Option<u32>,
        is_unnorm: bool,
        loaded: u32,
        var_ty: u32,
        img_ty: u32,
        stype: SamplerType,
    ) -> u32 {
        let mut fcoords: Vec<u32> = raw_coords
            .iter()
            .map(|&u| self.b.bitcast(self.t_f32, u))
            .collect();
        if is_unnorm {
            self.normalize_unnorm_f32_slice(loaded, var_ty, img_ty, stype, &mut fcoords);
        }
        if !self.job.mkw_mode {
            let f0 = self.b.const_f32(0.0);
            for f in &mut fcoords {
                let is_nan = self.b.emit_res(OP_IS_NAN, self.t_bool, &[*f]);
                *f = self.b.select(self.t_f32, is_nan, f0, *f);
            }
        }
        if let Some(ai) = array_idx_u {
            let ai_i = self.b.bitcast(self.t_i32, ai);
            let ai_f = self.b.emit_res(OP_CONVERT_S_TO_F, self.t_f32, &[ai_i]);
            fcoords.push(ai_f);
        }
        self.pack_fvec(&fcoords)
    }

    #[allow(dead_code)]
    fn build_float_tex_coord(&mut self, raw_coords: &[u32], array_idx_u: Option<u32>) -> u32 {
        let mut fcoords: Vec<u32> = if self.job.mkw_mode {
            raw_coords
                .iter()
                .map(|&u| self.b.bitcast(self.t_f32, u))
                .collect()
        } else {
            let f0 = self.b.const_f32(0.0);
            raw_coords
                .iter()
                .map(|&u| {
                    let f = self.b.bitcast(self.t_f32, u);
                    let is_nan = self.b.emit_res(OP_IS_NAN, self.t_bool, &[f]);
                    self.b.select(self.t_f32, is_nan, f0, f)
                })
                .collect()
        };
        if let Some(ai) = array_idx_u {
            let ai_i = self.b.bitcast(self.t_i32, ai);
            let ai_f = self.b.emit_res(OP_CONVERT_S_TO_F, self.t_f32, &[ai_i]);
            fcoords.push(ai_f);
        }
        self.pack_fvec(&fcoords)
    }

    fn pack_fvec(&mut self, vals: &[u32]) -> u32 {
        match vals.len() {
            1 => vals[0],
            2 => self.b.emit_res(OP_COMPOSITE_CONSTRUCT, self.t_v2f, vals),
            3 => self.b.emit_res(OP_COMPOSITE_CONSTRUCT, self.t_v3f, vals),
            _ => self.b.emit_res(OP_COMPOSITE_CONSTRUCT, self.t_v4f, &vals[..4]),
        }
    }

    fn pack_ivec(&mut self, vals: &[u32]) -> u32 {
        match vals.len() {
            1 => vals[0],
            2 => self.b.emit_res(OP_COMPOSITE_CONSTRUCT, self.t_v2i, vals),
            3 => self.b.emit_res(OP_COMPOSITE_CONSTRUCT, self.t_v3i, vals),
            _ => self.b.emit_res(OP_COMPOSITE_CONSTRUCT, self.t_v4i, &vals[..4]),
        }
    }

    fn extract_v4_to_u32s(&mut self, v4: u32, elem_ty: u32) -> [u32; 4] {
        let mut out = [0u32; 4];
        for i in 0..4u32 {
            let e = self.b.emit_res(OP_COMPOSITE_EXTRACT, elem_ty, &[v4, i]);
            out[i as usize] = if elem_ty == self.t_u32 { e } else { self.b.bitcast(self.t_u32, e) };
        }
        out
    }

    fn emit_surface(&mut self, inst: &DecodedInst) {
        let Some(&iidx) = self.res.inst_img.get(&inst.addr) else {
            return;
        };
        let idesc = self.res.images[iidx].clone();
        let (ivar, img_ty, elem_ty) = self.img_vars[iidx];
        let stype = idesc.sampler_type;
        let orig_dim = ((inst.raw >> 33) & 7) as u32;
        let was_1d = orig_dim == 0 || orig_dim == 2;
        let is_array = stype.is_array();
        let raw_dims = match orig_dim {
            0 | 1 | 2 => 1,
            3 | 4 => 2,
            5 => 3,
            _ => 2,
        };

        let mut ra = inst.ra();
        let mut icoords = Vec::with_capacity(4);
        for d in 0..raw_dims {
            let u = self.read_gpr_u32(ra);
            if ra < RZ { ra = ra.saturating_add(1); }
            let mut c = self.b.bitcast(self.t_i32, u);
            // Byte-addressed surface load/store (SuldD/SuldDB/SustD/SustDB) shifts X right by log2(texel_bytes).
            // Per InstSuldD/InstSustD: Ba is bit 23 (0x800000), Size is SuSize (0=U8,1=S8,2=U16,3=S16,4=B32,5=B64,6=B128,7=UB128).
            if d == 0 && matches!(inst.kind, OpKind::SuldD | OpKind::SuldDB | OpKind::SustD | OpKind::SustDB) {
                let ba = ((inst.raw >> 23) & 1) != 0;
                if ba {
                    let size_bits = ((inst.raw >> 20) & 7) as u32;
                    let shift = match size_bits {
                        0 | 1 => 0, // U8, S8
                        2 | 3 => 1, // U16, S16
                        4 => 2,     // B32
                        5 => 3,     // B64
                        _ => 4,     // B128, UB128
                    };
                    if shift > 0 {
                        let cs = self.b.const_u32(shift);
                        c = self.b.emit_res(OP_SHIFT_RIGHT_ARITHMETIC, self.t_i32, &[c, cs]);
                    }
                }
            }
            icoords.push(c);
        }
        if was_1d && stype.base() != SamplerType::TEXTURE_1D {
            icoords.push(self.b.const_i32(0));
        }
        if is_array {
            let u = self.read_gpr_u32(ra);
            icoords.push(self.b.bitcast(self.t_i32, u));
        }
        let coord_id = self.pack_ivec(&icoords);
        let v4_ty = if elem_ty == self.t_u32 {
            self.t_v4u
        } else if elem_ty == self.t_i32 {
            self.t_v4i
        } else {
            self.t_v4f
        };

        let su_size_mask = |raw: u64| -> (u32, u32) {
            let sz = ((raw >> 20) & 7) as u32;
            let comps = match sz {
                5 => 2u32,     // B64
                6 | 7 => 4u32, // B128, UB128
                _ => 1u32,     // U8, S8, U16, S16, B32
            };
            ((1u32 << comps) - 1, sz)
        };

        match inst.kind {
            OpKind::Suld | OpKind::SuldB | OpKind::SuldD | OpKind::SuldDB => {
                let is_raw = matches!(inst.kind, OpKind::SuldD | OpKind::SuldDB);
                let (mask, sz) = if is_raw {
                    su_size_mask(inst.raw)
                } else {
                    (((inst.raw >> 20) & 0xf) as u32, 4u32)
                };
                let img = self.b.load(img_ty, ivar);
                let v4 = self.b.emit_res(OP_IMAGE_READ, v4_ty, &[img, coord_id]);
                let us = self.extract_v4_to_u32s(v4, elem_ty);
                let mut dst = inst.rd();
                for c in 0..4usize {
                    if (mask & (1 << c)) != 0 {
                        let mut val = us[c];
                        if is_raw && c == 0 {
                            match sz {
                                0 => {
                                    let m = self.b.const_u32(0xff);
                                    val = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[val, m]);
                                }
                                1 => {
                                    let vi = self.b.bitcast(self.t_i32, val);
                                    let o = self.b.const_i32(0);
                                    let w = self.b.const_i32(8);
                                    let ex = self.b.emit_res(OP_BITFIELD_S_EXTRACT, self.t_i32, &[vi, o, w]);
                                    val = self.b.bitcast(self.t_u32, ex);
                                }
                                2 => {
                                    let m = self.b.const_u32(0xffff);
                                    val = self.b.emit_res(OP_BITWISE_AND, self.t_u32, &[val, m]);
                                }
                                3 => {
                                    let vi = self.b.bitcast(self.t_i32, val);
                                    let o = self.b.const_i32(0);
                                    let w = self.b.const_i32(16);
                                    let ex = self.b.emit_res(OP_BITFIELD_S_EXTRACT, self.t_i32, &[vi, o, w]);
                                    val = self.b.bitcast(self.t_u32, ex);
                                }
                                _ => {}
                            }
                        }
                        self.write_gpr_u32(inst, dst, val);
                        dst = dst.saturating_add(1);
                    }
                }
            }
            OpKind::Sust | OpKind::SustB | OpKind::SustD | OpKind::SustDB => {
                let mask = if matches!(inst.kind, OpKind::Sust | OpKind::SustB) {
                    ((inst.raw >> 20) & 0xf) as u32
                } else {
                    su_size_mask(inst.raw).0
                };
                self.with_guard_linear(inst, |em| {
                    let mut comps = [0u32; 4];
                    let mut src = inst.rd();
                    let zero_e = if elem_ty == em.t_u32 {
                        em.b.const_u32(0)
                    } else if elem_ty == em.t_i32 {
                        em.b.const_i32(0)
                    } else {
                        em.b.const_f32(0.0)
                    };
                    for c in 0..4usize {
                        if (mask & (1 << c)) != 0 {
                            let u = em.read_gpr_u32(src);
                            if src < RZ { src = src.saturating_add(1); }
                            comps[c] = if elem_ty == em.t_u32 { u } else { em.b.bitcast(elem_ty, u) };
                        } else {
                            comps[c] = zero_e;
                        }
                    }
                    let data = em.b.emit_res(OP_COMPOSITE_CONSTRUCT, v4_ty, &comps);
                    let img = em.b.load(img_ty, ivar);
                    em.b.emit(OP_IMAGE_WRITE, &[img, coord_id, data]);
                });
            }
            OpKind::Suatom | OpKind::SuatomB | OpKind::SuatomB2 | OpKind::SuatomCas | OpKind::SuatomCasB | OpKind::Sured | OpKind::SuredB => {
                let is_red = matches!(inst.kind, OpKind::Sured | OpKind::SuredB);
                let is_cas = matches!(inst.kind, OpKind::SuatomCas | OpKind::SuatomCasB);
                let aop = if is_red {
                    ((inst.raw >> 24) & 7) as u32
                } else if is_cas {
                    0u32
                } else {
                    ((inst.raw >> 29) & 0xf) as u32
                };
                self.with_guard_linear(inst, |em| {
                    let i0 = em.b.const_i32(0);
                    let ptr_img_elem = em.b.ty_ptr(SC_IMAGE, elem_ty);
                    let tptr = em.b.emit_res(OP_IMAGE_TEXEL_POINTER, ptr_img_elem, &[ivar, coord_id, i0]);
                    let val_u = if is_red { em.read_gpr_u32(inst.rd()) } else { em.read_gpr_u32(inst.rb()) };
                    let cmp_u = if is_cas { em.read_gpr_u32(inst.rb().saturating_add(1)) } else { 0 };
                    let scope = em.b.const_u32(SCOPE_DEVICE);
                    let sem = em.b.const_u32(SEM_NONE);
                    let old_u = if elem_ty == em.t_u32 || elem_ty == em.t_i32 {
                        let val_t = if elem_ty == em.t_u32 { val_u } else { em.b.bitcast(em.t_i32, val_u) };
                        let cmp_t = if elem_ty == em.t_u32 { cmp_u } else { em.b.bitcast(em.t_i32, cmp_u) };
                        let r = if is_cas {
                            em.b.emit_res(OP_ATOMIC_COMPARE_EXCHANGE, elem_ty, &[tptr, scope, sem, sem, cmp_t, val_t])
                        } else {
                            let spv_op = match aop {
                                0 => OP_ATOMIC_I_ADD,
                                1 => if elem_ty == em.t_i32 { OP_ATOMIC_S_MIN } else { OP_ATOMIC_U_MIN },
                                2 => if elem_ty == em.t_i32 { OP_ATOMIC_S_MAX } else { OP_ATOMIC_U_MAX },
                                5 => OP_ATOMIC_AND,
                                6 => OP_ATOMIC_OR,
                                7 => OP_ATOMIC_XOR,
                                8 => OP_ATOMIC_EXCHANGE,
                                _ => OP_ATOMIC_I_ADD,
                            };
                            em.b.emit_res(spv_op, elem_ty, &[tptr, scope, sem, val_t])
                        };
                        if elem_ty == em.t_u32 { r } else { em.b.bitcast(em.t_u32, r) }
                    } else {
                        // Float image atomic fallback: exchange/read
                        em.b.const_u32(0)
                    };
                    if !is_red {
                        em.write_gpr_u32_uncond(inst.rd(), old_u);
                    }
                });
            }
            _ => {}
        }
    }
}

fn sampler_dim(s: SamplerType) -> u32 {
    match s.base() {
        SamplerType::TEXTURE_1D => DIM_1D,
        SamplerType::TEXTURE_BUFFER => DIM_BUFFER,
        SamplerType::TEXTURE_2D => DIM_2D,
        SamplerType::TEXTURE_3D => DIM_3D,
        SamplerType::TEXTURE_CUBE => DIM_CUBE,
        _ => DIM_2D,
    }
}

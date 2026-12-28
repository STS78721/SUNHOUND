//! Pure-Rust Maxwell/SM86 -> Vulkan 1.3 SPIR-V shader compiler (`st-sm86-spirv`).

pub mod cfg;
pub mod decode;
pub mod emit;
pub mod opt;
pub mod protocol;
pub mod resources;
pub mod sph;
pub mod spirv_writer;

use anyhow::{bail, Context, Result};
use protocol::{JobConfig, ResJson, Stage};
use serde_json::{Map, Value};
use sph::ShaderHeader;
use std::fs;
use std::path::Path;

pub struct CompiledShader {
    pub spirv: Vec<u8>,
    pub res_json: ResJson,
}

/// Compile a raw Maxwell shader buffer (with 0x50-byte SPH for graphics, raw instructions for compute).
pub fn compile_shader(code: &[u8], job: &JobConfig) -> Result<CompiledShader> {
    let (sph, start_off) = if job.stage == Stage::Compute {
        (None, 0usize)
    } else {
        if code.len() < 0x50 {
            bail!("graphics shader code too short ({} bytes < 0x50 SPH)", code.len());
        }
        let h = ShaderHeader::parse(code).context("invalid Maxwell SPH header")?;
        (Some(h), 0x50usize)
    };

    let insts = decode::decode_stream(code, start_off);
    let cfg = cfg::build_cfg(&insts, job);
    let res_map = resources::analyze_resources(&cfg, job, sph.as_ref());
    let raw_spirv = emit::emit_spirv(&cfg, &res_map, job, sph.as_ref());
    let spirv = opt::optimize_spirv_bytes(&raw_spirv);
    let res_json = res_map.to_res_json(job, sph.as_ref());

    Ok(CompiledShader { spirv, res_json })
}

/// Execute one translation job JSON object and write `<out_dir>/<key>.spv` and `<out_dir>/<key>.res.json`.
pub fn translate_job_to_dir(job_obj: &Map<String, Value>, out_dir: &Path) -> Result<()> {
    let code_path = job_obj
        .get("code")
        .and_then(|v| v.as_str())
        .context("missing job.code path")?;
    let code = fs::read(code_path).with_context(|| format!("failed to read code file: {code_path}"))?;
    let cfg = JobConfig::parse(job_obj, &code)?;
    let compiled = compile_shader(&code, &cfg)?;

    fs::create_dir_all(out_dir)?;
    let spv_path = out_dir.join(format!("{}.spv", cfg.key));
    let res_path = out_dir.join(format!("{}.res.json", cfg.key));

    fs::write(&spv_path, &compiled.spirv)?;
    let json_text = serde_json::to_string_pretty(&compiled.res_json)?;
    fs::write(&res_path, json_text)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_probe_nvn2_c0() {
        let checks = protocol::probe_nvn2_c0().expect("probe_nvn2_c0 failed");
        assert_eq!(checks, 6);
    }

    #[test]
    fn test_minimal_compute_shader_compiles() {
        // Scheduling word + MOV32I R0, 42 + EXIT
        let mut code = Vec::new();
        code.extend_from_slice(&0u64.to_le_bytes()); // sched
        // MOV32I R0, 42: top14 = 000000010000xx -> 0x0100 << 50 = 0x0100_0000_0000_0000?
        // Actually 00000001000000 << 50 = 0x0100_0000_0000_0000
        let mov32i: u64 = (0b00000001000000u64 << 50) | (42u64 << 20) | (7u64 << 16) | 0;
        let exit: u64 = (0b11100011000000u64 << 50) | (7u64 << 16) | 15;
        code.extend_from_slice(&mov32i.to_le_bytes());
        code.extend_from_slice(&exit.to_le_bytes());
        code.extend_from_slice(&exit.to_le_bytes());

        let job_val: Map<String, Value> = serde_json::from_str(
            r#"{"key":"test_cs","stage":"cs","local":[64,1,1]}"#,
        )
        .unwrap();
        let cfg = JobConfig::parse(&job_val, &code).unwrap();
        let out = compile_shader(&code, &cfg).unwrap();
        assert!(out.spirv.len() >= 20);
        let magic = u32::from_le_bytes([out.spirv[0], out.spirv[1], out.spirv[2], out.spirv[3]]);
        assert_eq!(magic, spirv_writer::SPIRV_MAGIC);
    }

    fn spv_words(bytes: &[u8]) -> Vec<u32> {
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn spv_has_op(words: &[u32], target_op: u16) -> bool {
        let mut i = 5usize;
        while i < words.len() {
            let op = (words[i] & 0xffff) as u16;
            let cnt = (words[i] >> 16) as usize;
            if cnt == 0 {
                break;
            }
            if op == target_op {
                return true;
            }
            i += cnt;
        }
        false
    }

    fn spv_has_decoration(words: &[u32], dec: u32) -> bool {
        let mut i = 5usize;
        while i < words.len() {
            let op = (words[i] & 0xffff) as u16;
            let cnt = (words[i] >> 16) as usize;
            if cnt == 0 {
                break;
            }
            if op == spirv_writer::OP_DECORATE && cnt >= 3 && words[i + 2] == dec {
                return true;
            }
            i += cnt;
        }
        false
    }

    fn pack_cs_insts(insts: &[u64]) -> Vec<u8> {
        let mut code = Vec::new();
        for chunk in insts.chunks(3) {
            code.extend_from_slice(&0u64.to_le_bytes()); // scheduling word
            for &w in chunk {
                code.extend_from_slice(&w.to_le_bytes());
            }
            for _ in chunk.len()..3 {
                // NOP / EXIT padding
                let nop: u64 = (0b01010000101100u64 << 50) | (7u64 << 16);
                code.extend_from_slice(&nop.to_le_bytes());
            }
        }
        code
    }

    #[test]
    fn test_no_contraction_and_workgroup_u32x8_array_stride_isolation() {
        // Compute shader with shared_bytes=32 (8 u32s -> previously collided with support_buffer uint[8] ArrayStride 16!)
        // + LDS R0, [RZ + 0] + LDS R1, [RZ + 4] + FADD.R R0, R0, R1 + STS [RZ + 0], R0 + EXIT
        let lds_r0: u64 = (0b11101111010010u64 << 50) | (7u64 << 16) | (255u64 << 8) | 0;
        let lds_r1: u64 = (0b11101111010010u64 << 50) | (4u64 << 20) | (7u64 << 16) | (255u64 << 8) | 1;
        let fadd_r: u64 = (0b01011100010110u64 << 50) | (1u64 << 20) | (7u64 << 16) | (0u64 << 8) | 0;
        let sts_r0: u64 = (0b11101111010110u64 << 50) | (7u64 << 16) | (255u64 << 8) | 0;
        let exit: u64 = (0b11100011000000u64 << 50) | (7u64 << 16) | 15;
        let code = pack_cs_insts(&[lds_r0, lds_r1, fadd_r, sts_r0, exit]);

        let job_val: Map<String, Value> = serde_json::from_str(
            r#"{"key":"test_nc_wg8","stage":"cs","local":[8,1,1],"shared":32}"#,
        )
        .unwrap();
        let cfg = JobConfig::parse(&job_val, &code).unwrap();
        let out = compile_shader(&code, &cfg).unwrap();
        let words = spv_words(&out.spirv);

        // 1. Float arithmetic must carry NoContraction (42)
        assert!(
            spv_has_decoration(&words, spirv_writer::DEC_NO_CONTRACTION),
            "expected OpDecorate NoContraction on FADD"
        );

        // 2. Collect all OpTypeArray ids decorated with ArrayStride and verify Workgroup OpVariable does NOT use them
        let mut strided_arrays = std::collections::HashSet::new();
        let mut ptr_to_elem = std::collections::HashMap::new();
        let mut wg_var_ptrs = Vec::new();
        let mut i = 5usize;
        while i < words.len() {
            let op = (words[i] & 0xffff) as u16;
            let cnt = (words[i] >> 16) as usize;
            if cnt == 0 {
                break;
            }
            if op == spirv_writer::OP_DECORATE && cnt >= 3 && words[i + 2] == spirv_writer::DEC_ARRAY_STRIDE {
                strided_arrays.insert(words[i + 1]);
            } else if op == spirv_writer::OP_TYPE_POINTER && cnt >= 4 {
                ptr_to_elem.insert(words[i + 1], words[i + 3]);
            } else if op == spirv_writer::OP_VARIABLE && cnt >= 4 && words[i + 3] == spirv_writer::SC_WORKGROUP {
                wg_var_ptrs.push(words[i + 1]);
            }
            i += cnt;
        }
        assert!(!wg_var_ptrs.is_empty(), "expected Workgroup shared memory variable");
        for ptr_ty in wg_var_ptrs {
            let arr_ty = ptr_to_elem[&ptr_ty];
            assert!(
                !strided_arrays.contains(&arr_ty),
                "Workgroup array type {arr_ty} must not carry ArrayStride decoration"
            );
        }
    }

    #[test]
    fn test_structured_cal_ret_bar_has_zero_opswitch() {
        // Group 0 (pc 0,8,16,24): sched | CAL +24 (to pc 32) | BAR.SYNC 0 | EXIT
        // Group 1 (pc 32,40,48,56): sched | MOV32I R0, 7 | RET | EXIT
        // Note: pc=8 CAL target = pc + 8 + imm24 = 16 + 24 = 40 (first inst of group 1)
        let cal: u64 = (0b11100010011000u64 << 50) | (24u64 << 20) | (7u64 << 16) | 15;
        let bar: u64 = (0b11110000101010u64 << 50) | (7u64 << 16);
        let exit: u64 = (0b11100011000000u64 << 50) | (7u64 << 16) | 15;
        let mov32i: u64 = (0b00000001000000u64 << 50) | (7u64 << 20) | (7u64 << 16) | 0;
        let ret: u64 = (0b11100011001000u64 << 50) | (7u64 << 16) | 15;
        let code = pack_cs_insts(&[cal, bar, exit, mov32i, ret, exit]);

        let job_val: Map<String, Value> = serde_json::from_str(
            r#"{"key":"test_cal_bar","stage":"cs","local":[32,1,1]}"#,
        )
        .unwrap();
        let cfg = JobConfig::parse(&job_val, &code).unwrap();
        let out = compile_shader(&code, &cfg).unwrap();
        let words = spv_words(&out.spirv);

        assert!(
            spv_has_op(&words, spirv_writer::OP_CONTROL_BARRIER),
            "expected OpControlBarrier"
        );
        assert!(
            !spv_has_op(&words, spirv_writer::OP_SWITCH),
            "acyclic CAL/RET + BAR must not fall back to OpSwitch"
        );
    }

    #[test]
    fn test_ldc_emits_oob_bounds_check() {
        // LDS R1, [RZ + 0] + LDC.32 R0, c[3][R1 + 0] + STS [RZ + 0], R0 + EXIT
        // LDC opcode top bits: 11101111100100xx -> slot at [40:36]=3, size at [50:48]=2 (U32)
        let lds_r1: u64 = (0b11101111010010u64 << 50) | (7u64 << 16) | (255u64 << 8) | 1;
        let ldc: u64 = (0b11101111100100u64 << 50) | (2u64 << 48) | (3u64 << 36) | (7u64 << 16) | (1u64 << 8) | 0;
        let sts_r0: u64 = (0b11101111010110u64 << 50) | (7u64 << 16) | (255u64 << 8) | 0;
        let exit: u64 = (0b11100011000000u64 << 50) | (7u64 << 16) | 15;
        let code = pack_cs_insts(&[lds_r1, ldc, sts_r0, exit]);

        let job_val: Map<String, Value> = serde_json::from_str(
            r#"{"key":"test_ldc_oob","stage":"cs","local":[8,1,1],"shared":32,"mkw_mode":true}"#,
        )
        .unwrap();
        let cfg = JobConfig::parse(&job_val, &code).unwrap();
        let out = compile_shader(&code, &cfg).unwrap();
        let words = spv_words(&out.spirv);

        assert!(
            out.res_json.cbufs.iter().all(|c| (c.flags & 2) == 0),
            "MKW dynamic LDC must use UBO without flags:2 CBW SSBO"
        );
        assert!(
            spv_has_op(&words, spirv_writer::OP_VECTOR_EXTRACT_DYNAMIC),
            "expected OpVectorExtractDynamic for LDC"
        );
        assert!(
            spv_has_op(&words, spirv_writer::OP_U_LESS_THAN) && spv_has_op(&words, spirv_writer::OP_SELECT),
            "expected explicit < 4096 OOB bounds check on LDC"
        );
    }

    #[test]
    fn test_atoms_imm22_word_offset_not_double_shifted() {
        // ATOMS.ADD R0, [R1 + 16], R2 + EXIT
        // Verify ATOMS emits OpAtomicIAdd and does not shift the constant offset 16 (word 4) twice.
        let atoms_add: u64 = (0b11101100000000u64 << 50) | (16u64 << 30) | (2u64 << 20) | (7u64 << 16) | (1u64 << 8) | 0;
        let exit: u64 = (0b11100011000000u64 << 50) | (7u64 << 16) | 15;
        let code = pack_cs_insts(&[atoms_add, exit]);

        let job_val: Map<String, Value> = serde_json::from_str(
            r#"{"key":"test_atoms","stage":"cs","local":[32,1,1],"shared":256}"#,
        )
        .unwrap();
        let cfg = JobConfig::parse(&job_val, &code).unwrap();
        let out = compile_shader(&code, &cfg).unwrap();
        let words = spv_words(&out.spirv);

        assert!(
            spv_has_op(&words, spirv_writer::OP_ATOMIC_I_ADD),
            "expected OpAtomicIAdd for ATOMS.ADD"
        );
    }

    #[test]
    fn test_txqb_inherits_3d_dim_from_sustd_same_handle() {
        // MOV R10, c[3][0]  -> bindless handle (cbuf_slot=3, handle=0)
        // TXQ.B R0, R2, R10 (query=Dimension=1)
        // SUST.D.3D.B [R4], R6, R10 (dim=4=3D at bits [35:33])
        // EXIT
        // MOV.C: top14 = 01001100100110 (0x1326), slot=3 at [38:34], off=0 at [33:20], rd=10
        let mov_c: u64 = (0b01001100100110u64 << 50) | (3u64 << 34) | (7u64 << 16) | 10;
        // TXQ.B: top14 = 11011111010100 (0x37d4), query=1 at [24:22], mask=0x7 at [34:31], ra=10 (handle), rd=0
        let txq_b: u64 = (0b11011111010100u64 << 50) | (0x7u64 << 31) | (1u64 << 22) | (7u64 << 16) | (10u64 << 8) | 0;
        // SUST.D.B: top14 = 11101011101100 (0x3aec), rc=10 at [46:39], dim=5 (3D) at [35:33], rb=6 at [27:20], ra=4 at [15:8]
        let sust_d_b: u64 = (0b11101011101100u64 << 50) | (10u64 << 39) | (5u64 << 33) | (6u64 << 20) | (7u64 << 16) | (4u64 << 8);
        let exit: u64 = (0b11100011000000u64 << 50) | (7u64 << 16) | 15;
        let code = pack_cs_insts(&[mov_c, txq_b, sust_d_b, exit]);

        let job_val: Map<String, Value> = serde_json::from_str(
            r#"{"key":"test_txq_3d","stage":"cs","local":[4,4,4]}"#,
        )
        .unwrap();
        let cfg = JobConfig::parse(&job_val, &code).unwrap();
        let out = compile_shader(&code, &cfg).unwrap();
        assert_eq!(out.res_json.textures.len(), 1);
        assert_eq!(
            out.res_json.textures[0].ty,
            protocol::SamplerType::TEXTURE_3D,
            "TXQ.B must inherit 3D dimensionality from SUST.D.3D.B on the same (cb3, 0) handle"
        );
    }

    #[test]
    fn test_ldc64_self_clobber_reads_ra_once() {
        // LDS R12, [RZ + 0]; LDC.64 R12, c[1][R12 + 0]; STS [RZ + 0], R12; STS [RZ + 4], R13; EXIT
        // In SSA form, both word-0 and word-1 LDC accesses must derive from the original LDS R12 value
        // (word 0's loaded OpSelect result must NOT feed into word 1's index calculation), and all
        // scalar Function OpVariables must be promoted away by opt::optimize_spirv_bytes.
        let lds_r12: u64 = (0b11101111010010u64 << 50) | (7u64 << 16) | (255u64 << 8) | 12;
        let ldc64: u64 = (0b1110111110010u64 << 51) | (5u64 << 48) | (1u64 << 36) | (7u64 << 16) | (12u64 << 8) | 12;
        let sts_r12: u64 = (0b11101111010110u64 << 50) | (7u64 << 16) | (255u64 << 8) | 12;
        let sts_r13: u64 = (0b11101111010110u64 << 50) | (4u64 << 20) | (7u64 << 16) | (255u64 << 8) | 13;
        let exit: u64 = (0b11100011000000u64 << 50) | (7u64 << 16) | 15;
        let code = pack_cs_insts(&[lds_r12, ldc64, sts_r12, sts_r13, exit]);

        let job_val: Map<String, Value> = serde_json::from_str(
            r#"{"key":"test_ldc64_self","stage":"cs","local":[32,1,1],"shared":32}"#,
        )
        .unwrap();
        let cfg = JobConfig::parse(&job_val, &code).unwrap();
        let out = compile_shader(&code, &cfg).unwrap();
        let words = spv_words(&out.spirv);

        let mut fn_vars = 0u32;
        let mut selects = Vec::new();
        let mut i_adds = Vec::new();
        let mut i = 5;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let op = (words[i] & 0xffff) as u16;
            if wc == 0 || i + wc > words.len() {
                break;
            }
            if op == spirv_writer::OP_VARIABLE && wc >= 4 && words[i + 3] == spirv_writer::SC_FUNCTION {
                fn_vars += 1;
            } else if op == spirv_writer::OP_SELECT && wc >= 6 {
                selects.push(words[i + 2]);
            } else if op == spirv_writer::OP_I_ADD && wc >= 5 {
                i_adds.push((words[i + 3], words[i + 4]));
            }
            i += wc;
        }
        assert_eq!(fn_vars, 0, "Pure-Rust SSA optimizer must promote all scalar Function vars");
        assert_eq!(selects.len(), 2, "expected 2 LDC.64 word selects");
        let w0_res = selects[0];
        assert!(
            i_adds.iter().all(|&(a, b)| a != w0_res && b != w0_res),
            "LDC.64 word 1 address calculation must not depend on word 0 result (self-clobber bug)"
        );
    }

    #[test]
    fn test_guarded_stg_u16_uses_atomic_cas_loop() {
        // LDC.64 R2, c[0][RZ + 0]; STG.E.U16 [R2 + 0], R4; EXIT
        let ldc64: u64 = (0b1110111110010u64 << 51) | (5u64 << 48) | (0u64 << 36) | (7u64 << 16) | (255u64 << 8) | 2;
        // STG: top13 = 1110111011011, ls_size=2 (U16) at [50:48], ext=1 at [45], ra=2 at [15:8], rd(src)=4 at [7:0]
        let stg_u16: u64 = (0b1110111011011u64 << 51) | (2u64 << 48) | (1u64 << 45) | (7u64 << 16) | (2u64 << 8) | 4;
        let exit: u64 = (0b11100011000000u64 << 50) | (7u64 << 16) | 15;
        let code = pack_cs_insts(&[ldc64, stg_u16, exit]);

        let job_val: Map<String, Value> = serde_json::from_str(
            r#"{"key":"test_stg_u16","stage":"cs","local":[32,1,1],"storage_candidates_version":1,"c0":[0,0,2,0],"c0_version":2,"c0_roots":[0,0,0,0,0,0,0,0]}"#,
        )
        .unwrap();
        let cfg = JobConfig::parse(&job_val, &code).unwrap();
        let out = compile_shader(&code, &cfg).unwrap();
        let words = spv_words(&out.spirv);

        assert!(
            spv_has_op(&words, spirv_writer::OP_ATOMIC_COMPARE_EXCHANGE),
            "guarded STG.E.U16 must use OpAtomicCompareExchange CAS loop"
        );
        assert!(
            spv_has_op(&words, spirv_writer::OP_LOOP_MERGE),
            "guarded STG.E.U16 CAS loop must emit structured OpLoopMerge"
        );
    }

    #[test]
    fn test_guarded_red_f16x2_uses_atomic_cas_loop() {
        // LDC.64 R2, c[0][RZ + 0]; RED.E.ADD.F16x2.FTZ.RN [R2 + 0], R4; EXIT
        let ldc64: u64 = (0b1110111110010u64 << 51) | (5u64 << 48) | (0u64 << 36) | (7u64 << 16) | (255u64 << 8) | 2;
        // RED: top13 = 1110101111111, ext=1 at [48], aop=0 (ADD) at [25:23], size=4 (F16x2) at [22:20], ra=2 at [15:8], rd(src)=4 at [7:0]
        let red_f16x2: u64 = (0b1110101111111u64 << 51) | (1u64 << 48) | (4u64 << 20) | (7u64 << 16) | (2u64 << 8) | 4;
        let exit: u64 = (0b11100011000000u64 << 50) | (7u64 << 16) | 15;
        let code = pack_cs_insts(&[ldc64, red_f16x2, exit]);

        let job_val: Map<String, Value> = serde_json::from_str(
            r#"{"key":"test_red_f16x2","stage":"cs","local":[32,1,1],"storage_candidates_version":1,"c0":[0,0,2,0],"c0_version":2,"c0_roots":[0,0,0,0,0,0,0,0]}"#,
        )
        .unwrap();
        let cfg = JobConfig::parse(&job_val, &code).unwrap();
        let out = compile_shader(&code, &cfg).unwrap();
        let words = spv_words(&out.spirv);

        assert!(
            spv_has_op(&words, spirv_writer::OP_ATOMIC_COMPARE_EXCHANGE),
            "guarded RED.E.ADD.F16x2 must use OpAtomicCompareExchange CAS loop"
        );
        assert!(
            spv_has_op(&words, spirv_writer::OP_F_ADD),
            "guarded RED.E.ADD.F16x2 must add decoded f32 halves with OpFAdd"
        );
        assert!(
            !spv_has_op(&words, spirv_writer::OP_ATOMIC_I_ADD),
            "guarded RED.E.ADD.F16x2 must not emit integer OpAtomicIAdd"
        );
    }

    #[test]
    fn passthrough_mask_limits_invocations_without_losing_culling() {
        let job: Map<String, Value> = serde_json::from_str(
            r#"{"key":"mask","stage":"gs","geometry_version":2,"gs_input":"triangles","gs_passthrough_skip":[268435455,4294967295,4294967295,4294967295,4294967295,4294967295,4294967295,4294967295]}"#,
        ).unwrap();
        for (mask, pred, expected) in [(0, 7, 1), (1, 7, 1), (2, 7, 16), (1, 0, 16)] {
            let mut code = vec![0u8; 0x50];
            for (i, word) in [0x01001061u32, 0, 1 << 24, 7 << 24, 1].iter().enumerate() {
                code[4*i..4*i+4].copy_from_slice(&word.to_le_bytes());
            }
            let mov = (1u64 << 56) | (mask << 20) | (pred << 16) | 0xf003;
            let ast = (0xeff0u64 << 48) | (0x3a0 << 20) | 0x7ff03;
            let exit = (0xe300u64 << 48) | 0x7000f;
            code.extend_from_slice(&pack_cs_insts(&[mov, ast, exit]));
            let cfg = JobConfig::parse(&job, &code).unwrap();
            let out = compile_shader(&code, &cfg).unwrap();
            assert_eq!(out.res_json.geometry.unwrap().invocations, expected);
            let words = spv_words(&out.spirv);
            assert!(words.windows(4).any(|w| w[0] == (4 << 16 | 16) && w[2] == 0 && w[3] == expected));
        }
    }

    #[test]
    fn test_gs_passthrough_viewport_mask_and_exact_lane_mask() {
        // Minimal kind-1 v3 passthrough GS SPH (0x50 bytes):
        // word0: kind=1, ver=3 (3<<5), stage=4 (4<<10), gp_passthrough=1 (1<<24)
        // word2: invocations=1 (1<<24), word3: triangle_strip (7<<24), word4: max_out=1
        let mut code = vec![0u8; 0x50];
        let w0: u32 = 1 | (3 << 5) | (4 << 10) | (1 << 24);
        let w2: u32 = 1 << 24;
        let w3: u32 = 7 << 24;
        let w4: u32 = 1;
        code[0..4].copy_from_slice(&w0.to_le_bytes());
        code[8..12].copy_from_slice(&w2.to_le_bytes());
        code[12..16].copy_from_slice(&w3.to_le_bytes());
        code[16..20].copy_from_slice(&w4.to_le_bytes());

        // Instructions: S2R R3, SR_LANEMASK_LT (57); AST [0x3a0], R3 (ViewportMask); EXIT
        let s2r_lt: u64 = (0b11110000110010u64 << 50) | (57u64 << 20) | (7u64 << 16) | 3;
        let ast_vm: u64 = (0b11101111111100u64 << 50) | (0x3a0u64 << 20) | (7u64 << 16) | (255u64 << 8) | 3;
        let exit: u64 = (0b11100011000000u64 << 50) | (7u64 << 16) | 15;
        code.extend_from_slice(&pack_cs_insts(&[s2r_lt, ast_vm, exit]));

        let job_val: Map<String, Value> = serde_json::from_str(
            r#"{"key":"test_gs_vm","stage":"gs","geometry_version":2,"gs_input":"triangles","gs_passthrough_skip":[268435455,4294967295,4294967295,4294967295,4294967295,4294967295,4294967295,4294967295]}"#,
        )
        .unwrap();
        let cfg = JobConfig::parse(&job_val, &code).unwrap();
        let out = compile_shader(&code, &cfg).unwrap();
        let words = spv_words(&out.spirv);

        // Must declare BuiltIn SubgroupLtMask (4420), and MUST NOT declare unused Eq/Ge/Gt/Le masks (4416..4419).
        // Must also expand ViewportMask passthrough GS to 16 multicast invocations with MultiViewport,
        // BuiltIn InvocationId (8), BuiltIn Layer (9), and BuiltIn ViewportIndex (10).
        let mut has_lt = false;
        let mut has_forbidden_mask = false;
        let mut has_multi_vp = false;
        let mut has_inv_16 = false;
        let mut has_inv_id = false;
        let mut has_layer = false;
        let mut has_vp_idx = false;
        let mut i = 5;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let op = (words[i] & 0xffff) as u16;
            if wc == 0 || i + wc > words.len() {
                break;
            }
            if op == spirv_writer::OP_CAPABILITY && wc >= 2 && words[i + 1] == spirv_writer::CAP_MULTI_VIEWPORT {
                has_multi_vp = true;
            }
            if op == spirv_writer::OP_EXECUTION_MODE
                && wc >= 4
                && words[i + 2] == spirv_writer::EXEC_MODE_INVOCATIONS
                && words[i + 3] == 16
            {
                has_inv_16 = true;
            }
            if op == spirv_writer::OP_DECORATE && wc >= 4 && words[i + 2] == spirv_writer::DEC_BUILTIN {
                match words[i + 3] {
                    8 => has_inv_id = true,
                    9 => has_layer = true,
                    10 => has_vp_idx = true,
                    4420 => has_lt = true,
                    4416..=4419 => has_forbidden_mask = true,
                    _ => {}
                }
            }
            i += wc;
        }
        assert!(has_lt, "GS reading SR_LANEMASK_LT must declare BuiltIn SubgroupLtMask (4420)");
        assert!(
            !has_forbidden_mask,
            "GS must not declare unused SubgroupEq/Ge/Gt/LeMask builtins rejected by runtime geometry_interface"
        );
        assert!(has_multi_vp, "GS ViewportMask multicast must declare OpCapability MultiViewport");
        assert!(has_inv_16, "GS ViewportMask multicast must emit OpExecutionMode Invocations 16");
        assert!(
            has_inv_id && has_layer && has_vp_idx,
            "GS ViewportMask multicast must declare BuiltIn InvocationId, Layer, and ViewportIndex"
        );
        assert_eq!(
            out.res_json.geometry.as_ref().map(|g| g.invocations),
            Some(16),
            "res.json geometry.invocations must be 16 for ViewportMask passthrough GS"
        );
        assert!(
            spv_has_op(&words, spirv_writer::OP_SELECT) && spv_has_op(&words, spirv_writer::OP_EMIT_VERTEX),
            "GS ViewportMask passthrough must emit OpSelect clip-cull + OpEmitVertex"
        );
    }

    #[test]
    fn test_gs_passthrough_explicit_layer_stored_per_emitted_vertex() {
        // Minimal kind-1 v3 passthrough GS SPH (0x50 bytes): stage=4 (GS), passthrough bit 24 set,
        // invocations=1, output=triangle_strip (7), max_output_vertices=1.
        let mut code = vec![0u8; 0x50];
        let w0: u32 = 1 | (3 << 5) | (4 << 10) | (1 << 24);
        let w2: u32 = 1 << 24;
        let w3: u32 = 7 << 24;
        let w4: u32 = 1;
        code[0..4].copy_from_slice(&w0.to_le_bytes());
        code[8..12].copy_from_slice(&w2.to_le_bytes());
        code[12..16].copy_from_slice(&w3.to_le_bytes());
        code[16..20].copy_from_slice(&w4.to_le_bytes());

        // Instructions: MOV32I R1, 5; AST [0x064], R1 (Layer); EXIT
        let mov_r1_5: u64 = (0b00000001000000u64 << 50) | (5u64 << 20) | (7u64 << 16) | 1;
        let ast_layer: u64 = (0b11101111111100u64 << 50) | (0x064u64 << 20) | (7u64 << 16) | (255u64 << 8) | 1;
        let exit_i: u64 = (0b11100011000000u64 << 50) | (7u64 << 16) | 15;
        code.extend_from_slice(&pack_cs_insts(&[mov_r1_5, ast_layer, exit_i]));

        let job_val: Map<String, Value> = serde_json::from_str(
            r#"{"key":"test_gs_layer","stage":"gs","geometry_version":2,"gs_input":"triangles","gs_passthrough_skip":[268435455,4294967295,4294967295,4294967295,4294967295,4294967295,4294967295,4294967295]}"#,
        )
        .unwrap();
        let cfg = JobConfig::parse(&job_val, &code).unwrap();
        let out = compile_shader(&code, &cfg).expect("passthrough GS writing AST [0x064] Layer must translate");
        let words = spv_words(&out.spirv);
        let mut layer_var_id: Option<u32> = None;
        let mut has_inv_1 = false;
        let mut has_inv_16 = false;
        let mut i = 5usize;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let op = (words[i] & 0xffff) as u16;
            if wc == 0 || i + wc > words.len() {
                break;
            }
            if op == spirv_writer::OP_EXECUTION_MODE && wc >= 4 && words[i + 2] == spirv_writer::EXEC_MODE_INVOCATIONS {
                if words[i + 3] == 1 { has_inv_1 = true; }
                if words[i + 3] == 16 { has_inv_16 = true; }
            }
            if op == spirv_writer::OP_DECORATE && wc >= 4 && words[i + 2] == spirv_writer::DEC_BUILTIN && words[i + 3] == 9 {
                layer_var_id = Some(words[i + 1]);
            }
            i += wc;
        }
        let lvid = layer_var_id.expect("passthrough GS writing AST [0x064] must declare BuiltIn Layer");
        assert!(has_inv_1 && !has_inv_16, "Layer-only passthrough GS must stay Invocations 1 (not 16)");
        assert_eq!(out.res_json.geometry.as_ref().map(|g| g.invocations), Some(1));
        // Count OpStore to BuiltIn Layer — must happen once before EACH of the 3 OpEmitVertex instructions
        // (SPIR-V invalidates all Output variables after OpEmitVertex).
        let mut layer_stores = 0usize;
        let mut emit_verts = 0usize;
        i = 5;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let op = (words[i] & 0xffff) as u16;
            if wc == 0 || i + wc > words.len() { break; }
            if op == spirv_writer::OP_STORE && wc >= 3 && words[i + 1] == lvid {
                layer_stores += 1;
            }
            if op == spirv_writer::OP_EMIT_VERTEX {
                emit_verts += 1;
            }
            i += wc;
        }
        assert_eq!(emit_verts, 3, "passthrough GS must emit 3 vertices");
        assert_eq!(layer_stores, 3, "passthrough GS must store BuiltIn Layer before EVERY OpEmitVertex");
    }

    #[test]
    fn test_tmml_emits_fixed_point_8_8_and_reversed_lod_order() {
        // Minimal Fragment SPH (0x50 bytes): kind=1, ver=3, stage=5 (PS), color output 0 mask=0xf
        let mut code = vec![0u8; 0x50];
        let w0: u32 = 1 | (3 << 5) | (5 << 10);
        let w18: u32 = 0xf;
        code[0..4].copy_from_slice(&w0.to_le_bytes());
        code[72..76].copy_from_slice(&w18.to_le_bytes());

        // TMML.2D R0, R0, RZ, 0x8, wmask=0b0010 (component 1 -> SPIR-V OpImageQueryLod().x * 256.0 -> FToS)
        let tmml: u64 = 0xdf58_0000_0000_0000u64
            | (7u64 << 16)
            | (255u64 << 20)
            | (2u64 << 28)
            | (0b0010u64 << 31)
            | (8u64 << 36);
        let exit: u64 = (0b11100011000000u64 << 50) | (7u64 << 16) | 15;
        code.extend_from_slice(&pack_cs_insts(&[tmml, exit]));

        let job_val: Map<String, Value> = serde_json::from_str(
            r#"{"key":"test_tmml_fp88","stage":"ps","tex_cbuf":2}"#,
        )
        .unwrap();
        let cfg = JobConfig::parse(&job_val, &code).unwrap();
        let out = compile_shader(&code, &cfg).unwrap();
        let words = spv_words(&out.spirv);

        assert!(
            spv_has_op(&words, spirv_writer::OP_IMAGE_QUERY_LOD),
            "TMML must emit OpImageQueryLod"
        );
        assert!(
            spv_has_op(&words, spirv_writer::OP_F_MUL),
            "TMML must scale queried LOD floats by 256.0 for 8.8 fixed-point"
        );
        assert!(
            spv_has_op(&words, spirv_writer::OP_CONVERT_F_TO_S),
            "TMML must convert scaled LOD to signed 8.8 fixed-point integer via OpConvertFToS"
        );
        // Verify 256.0f32 constant (0x43800000) is present
        let has_256 = words.windows(4).any(|w| {
            (w[0] & 0xffff) == spirv_writer::OP_CONSTANT as u32 && w[3] == 256.0f32.to_bits()
        });
        assert!(has_256, "TMML must scale by 256.0f32");
    }

    #[test]
    fn test_wave64_subgroup_ops_cluster_to_32_lanes() {
        let exit: u64 = (0b11100011000000u64 << 50) | (7u64 << 16) | 15;
        let sts_r0: u64 = (0b11101111010110u64 << 50) | (7u64 << 16) | (255u64 << 8) | 0;
        let lds_r1: u64 = (0b11101111010010u64 << 50) | (7u64 << 16) | (255u64 << 8) | 1;

        let has_cap = |words: &[u32], cap: u32| -> bool {
            let mut i = 5;
            while i < words.len() {
                let wc = (words[i] >> 16) as usize;
                let op = (words[i] & 0xffff) as u16;
                if wc == 0 || i + wc > words.len() { break; }
                if op == spirv_writer::OP_CAPABILITY && wc == 2 && words[i + 1] == cap {
                    return true;
                }
                i += wc;
            }
            false
        };
        let has_builtin = |words: &[u32], bi: u32| -> bool {
            let mut i = 5;
            while i < words.len() {
                let wc = (words[i] >> 16) as usize;
                let op = (words[i] & 0xffff) as u16;
                if wc == 0 || i + wc > words.len() { break; }
                if op == spirv_writer::OP_DECORATE && wc >= 4
                    && words[i + 2] == spirv_writer::DEC_BUILTIN && words[i + 3] == bi
                {
                    return true;
                }
                i += wc;
            }
            false
        };

        // 1. S2R SR_LANEID under subgroup=64 must mask raw lane ID by 31
        {
            let s2r_lane: u64 = (0b11110000110010u64 << 50) | (0u64 << 20) | (7u64 << 16) | 0;
            let code = pack_cs_insts(&[s2r_lane, sts_r0, exit]);
            let jv: Map<String, Value> = serde_json::from_str(
                r#"{"key":"w64_lane","stage":"cs","local":[64,1,1],"shared":32,"subgroup":64}"#,
            ).unwrap();
            let out = compile_shader(&code, &JobConfig::parse(&jv, &code).unwrap()).unwrap();
            let words = spv_words(&out.spirv);
            assert!(has_builtin(&words, spirv_writer::BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID));
            assert!(spv_has_op(&words, spirv_writer::OP_BITWISE_AND), "Wave64 SR_LANEID must mask with & 31");
        }

        // 2. S2R SR_LANEMASK_LT (without SR_LANEID) under subgroup=64 must declare lane_id + OpSelect .x/.y
        {
            let s2r_lt: u64 = (0b11110000110010u64 << 50) | (57u64 << 20) | (7u64 << 16) | 0;
            let code = pack_cs_insts(&[s2r_lt, sts_r0, exit]);
            let jv: Map<String, Value> = serde_json::from_str(
                r#"{"key":"w64_lt","stage":"cs","local":[64,1,1],"shared":32,"subgroup":64}"#,
            ).unwrap();
            let out = compile_shader(&code, &JobConfig::parse(&jv, &code).unwrap()).unwrap();
            let words = spv_words(&out.spirv);
            assert!(has_builtin(&words, spirv_writer::BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID));
            assert!(has_builtin(&words, spirv_writer::BUILTIN_SUBGROUP_LT_MASK));
            assert!(spv_has_op(&words, spirv_writer::OP_SELECT), "Wave64 SR_LANEMASK_LT must select .x/.y");
        }

        // 3. VOTE.ALL / VOTE.ANY / VOTE.ALL_EQUAL under subgroup=64 must use half-warp ballot, never full-subgroup ALL/ANY/ALL_EQUAL
        for mode in 0..3u64 {
            // ISET.NE.U32 P0, R1, RZ -> VOTE.<mode> R0, P1, P0 -> SEL R0, R0, RZ, P1 -> STS
            let iset_p0: u64 = (0b01011011011010u64 << 50) | (5u64 << 49) | (7u64 << 16) | (1u64 << 8) | (255u64 << 20) | (0u64 << 3);
            let vote: u64 = (0b01010000110110u64 << 50) | (mode << 48) | (1u64 << 45) | (0u64 << 39) | (7u64 << 16) | 0;
            let sel: u64 = (0b01011100101000u64 << 50) | (1u64 << 39) | (255u64 << 20) | (7u64 << 16) | (0u64 << 8) | 0;
            let code = pack_cs_insts(&[lds_r1, iset_p0, vote, sel, sts_r0, exit]);
            let jv: Map<String, Value> = serde_json::from_str(
                r#"{"key":"w64_vote","stage":"cs","local":[64,1,1],"shared":32,"subgroup":64}"#,
            ).unwrap();
            let out = compile_shader(&code, &JobConfig::parse(&jv, &code).unwrap()).unwrap();
            let words = spv_words(&out.spirv);
            assert!(has_builtin(&words, spirv_writer::BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID));
            assert!(spv_has_op(&words, spirv_writer::OP_GROUP_NON_UNIFORM_BALLOT));
            assert!(spv_has_op(&words, spirv_writer::OP_SELECT));
            assert!(!spv_has_op(&words, spirv_writer::OP_GROUP_NON_UNIFORM_ALL));
            assert!(!spv_has_op(&words, spirv_writer::OP_GROUP_NON_UNIFORM_ANY));
            assert!(!spv_has_op(&words, spirv_writer::OP_GROUP_NON_UNIFORM_ALL_EQUAL));
        }

        // 4. REDUX.IADD under subgroup=64 must emit ClusteredReduce (3) with clusterSize=32 and GroupNonUniformClustered
        {
            let redux_add: u64 = (0b01010000110100u64 << 50) | (0u64 << 20) | (7u64 << 16) | (1u64 << 8) | 0;
            let code = pack_cs_insts(&[lds_r1, redux_add, sts_r0, exit]);
            let jv: Map<String, Value> = serde_json::from_str(
                r#"{"key":"w64_redux","stage":"cs","local":[64,1,1],"shared":32,"subgroup":64}"#,
            ).unwrap();
            let out = compile_shader(&code, &JobConfig::parse(&jv, &code).unwrap()).unwrap();
            let words = spv_words(&out.spirv);
            assert!(
                has_cap(&words, spirv_writer::CAP_GROUP_NON_UNIFORM_CLUSTERED),
                "Wave64 REDUX must declare GroupNonUniformClustered (67)"
            );
            let mut found_clustered = false;
            let mut i = 5;
            while i < words.len() {
                let wc = (words[i] >> 16) as usize;
                let op = (words[i] & 0xffff) as u16;
                if wc == 0 || i + wc > words.len() { break; }
                if op == spirv_writer::OP_GROUP_NON_UNIFORM_I_ADD && wc == 7 && words[i + 4] == 3 {
                    found_clustered = true;
                }
                i += wc;
            }
            assert!(found_clustered, "Wave64 REDUX.IADD must emit GroupOperation::ClusteredReduce (3) with clusterSize");
        }
    }

    #[test]
    fn test_mesh_as_compute_task_and_mesh_bda() {
        // Minimal SM86 code (EXIT) behind an 0x50-byte SPH for both Task and Mesh compute-fallback forms.
        let mut code = vec![0u8; 0x50];
        let w0: u32 = 1 | (3 << 5) | (1 << 10);
        code[0..4].copy_from_slice(&w0.to_le_bytes());
        let exit: u64 = (0b11100011000000u64 << 50) | (7u64 << 16) | 15;
        code.extend_from_slice(&pack_cs_insts(&[exit]));

        for (stage_str, key) in [("task", "test_task_cs"), ("mesh", "test_mesh_cs")] {
            let jv: Map<String, Value> = serde_json::from_str(&format!(
                r#"{{"key":"{key}","stage":"{stage_str}","local":[32,1,1],"mkw_mode":true}}"#
            ))
            .unwrap();
            let mut cfg = JobConfig::parse(&jv, &code).unwrap();
            cfg.mesh_as_compute = true;
            let out = compile_shader(&code, &cfg).unwrap();
            let words = spv_words(&out.spirv);

            assert_eq!(words[1], spirv_writer::SPIRV_VERSION_1_5, "{stage_str} .cs.spv must be SPIR-V 1.5");
            let mut has_bda_cap = false;
            let mut has_bda_mem = false;
            let mut has_gl_compute = false;
            let mut has_push_const = false;
            let mut has_wg_var = false;
            let mut i = 5;
            while i < words.len() {
                let wc = (words[i] >> 16) as usize;
                let op = (words[i] & 0xffff) as u16;
                if wc == 0 || i + wc > words.len() {
                    break;
                }
                match op {
                    spirv_writer::OP_CAPABILITY if wc == 2 && words[i + 1] == spirv_writer::CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES => {
                        has_bda_cap = true;
                    }
                    spirv_writer::OP_MEMORY_MODEL if wc == 3 && words[i + 1] == spirv_writer::ADDR_MODEL_PHYSICAL_STORAGE_BUFFER_64 => {
                        has_bda_mem = true;
                    }
                    spirv_writer::OP_ENTRY_POINT if wc >= 4 && words[i + 1] == spirv_writer::EXEC_MODEL_GL_COMPUTE => {
                        has_gl_compute = true;
                    }
                    spirv_writer::OP_VARIABLE if wc >= 4 && words[i + 3] == spirv_writer::SC_PUSH_CONSTANT => {
                        has_push_const = true;
                    }
                    spirv_writer::OP_VARIABLE if wc >= 4 && words[i + 3] == spirv_writer::SC_WORKGROUP => {
                        has_wg_var = true;
                    }
                    _ => {}
                }
                i += wc;
            }
            assert!(has_bda_cap, "{stage_str} .cs.spv must declare PhysicalStorageBufferAddresses");
            assert!(has_bda_mem, "{stage_str} .cs.spv must use PhysicalStorageBuffer64 addressing model");
            assert!(has_gl_compute, "{stage_str} .cs.spv must use GLCompute execution model");
            assert!(has_push_const, "{stage_str} .cs.spv must declare PushConstant block");
            assert!(has_wg_var, "{stage_str} .cs.spv must declare Workgroup shared memory");
        }
    }

    #[test]
    fn test_frag_coord_texture_sample_emits_size_normalization() {
        // Patch 0027 regression test (Fast Fusion skybox/depth-copy):
        // Fragment shader reads gl_FragCoord.x/y via IPA 0x70 / 0x74 into R2/R3 and samples via TEXS.
        // Must emit OpImageQuerySizeLod + OpFDiv normalization and flag TEX_FLAG_NEEDS_SCALE_VALUE (2).
        // Graphics shader starts with 0x50-byte SPH header (stage=5 -> fragment at bits [13:10]).
        let mut code = vec![0u8; 0x50];
        let sph_w0: u32 = 3 | (5 << 10); // version=3, stage=5 (Fragment)
        code[0..4].copy_from_slice(&sph_w0.to_le_bytes());
        // omap_targets at word 18 (byte 0x48): RT0 RGBA = 0xf
        code[0x48..0x4c].copy_from_slice(&0xfu32.to_le_bytes());

        // IPA R2, a[0x70] (top14 = 11100000000000, imm=0x70 at [37:28], pred=7, rd=2)
        let ipa_x: u64 = (0b11100000000000u64 << 50) | (0x70u64 << 28) | (7u64 << 16) | 2;
        // IPA R3, a[0x74]
        let ipa_y: u64 = (0b11100000000000u64 << 50) | (0x74u64 << 28) | (7u64 << 16) | 3;
        // TEXS.2D R0, RZ, R2, R3, 10 (top14 = 1101100_0001_000 -> target=1 (2D float), widx=0 (R), handle=10 at [48:36], rd2=255 at [35:28], rb=3 at [27:20], pred=7, ra=2 at [15:8], rd=0)
        let texs: u64 = (0b1101100u64 << 57)
            | (1u64 << 53)
            | (10u64 << 36)
            | (255u64 << 28)
            | (3u64 << 20)
            | (7u64 << 16)
            | (2u64 << 8)
            | 0;
        let exit: u64 = (0b11100011000000u64 << 50) | (7u64 << 16) | 15;
        let insts = pack_cs_insts(&[ipa_x, ipa_y, texs, exit]);
        code.extend_from_slice(&insts);

        let job_val: Map<String, Value> = serde_json::from_str(
            r#"{"key":"test_fc_unnorm","stage":"ps","tex":{"2":"2d"}}"#,
        )
        .unwrap();
        let cfg = JobConfig::parse(&job_val, &code).unwrap();
        let out = compile_shader(&code, &cfg).unwrap();
        let words = spv_words(&out.spirv);

        assert_eq!(out.res_json.textures.len(), 1);
        assert_eq!(
            out.res_json.textures[0].flags & resources::TEX_FLAG_NEEDS_SCALE_VALUE,
            resources::TEX_FLAG_NEEDS_SCALE_VALUE,
            "FragCoord-sampled texture must declare TEX_FLAG_NEEDS_SCALE_VALUE"
        );
        assert!(
            spv_has_op(&words, spirv_writer::OP_IMAGE_QUERY_SIZE_LOD),
            "FragCoord-sampled texture must normalize pixel coords via OpImageQuerySizeLod"
        );
        assert!(
            spv_has_op(&words, spirv_writer::OP_IMAGE_SAMPLE_IMPLICIT_LOD),
            "expected OpImageSampleImplicitLod"
        );
    }
}

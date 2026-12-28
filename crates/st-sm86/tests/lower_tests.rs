//! Unit and differential integration tests for pure-Rust `st-sm86`.

use oozextract::Extractor;
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use st_sm86::ampere::{
    CaptureResult, CONTROL_SIZE, GfxStage, Instruction, LoweringOptions, Nvn2LowerConfig,
    Nvn2Lowered, ProgramCaptureState, analyze_geometry_exit, constant_accepted_clip_prefix,
    lower_nvn2_shader, lower_nvn2_shaders_par, lower_to_maxwell, static_atexit_target,
};
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::Path;

#[test]
fn test_instruction_bits_and_le_roundtrip() {
    let insn = Instruction {
        words: [0x1234_5678, 0x9abc_def0, 0xfedc_ba98, 0x7654_3210],
    };
    let bytes = insn.to_le_bytes();
    assert_eq!(Instruction::from_le_bytes(&bytes), insn);
    assert_eq!(insn.bits(0, 12), 0x678);
    assert_eq!(insn.bits(12, 4), 0x5);
    assert_eq!(insn.bits(16, 8), 0x34);
    assert_eq!(insn.bits(24, 8), 0x12);
    // Cross-word extraction (bits 28..36): low nibble of word1 + high nibble of word0
    assert_eq!(insn.bits(28, 8), 0x01);
    // Full 32-bit extraction
    assert_eq!(insn.bits(32, 32), 0x9abc_def0);
    assert_eq!(insn.bits(96, 32), 0x7654_3210);
}

#[test]
fn test_program_capture_straight_line_and_forward_branch() {
    let mut cap = ProgramCaptureState::new();
    let nop = Instruction {
        words: [0x0000_7918, 0, 0, 0],
    };
    // BRA +32 bytes (jumps from index 1 -> index 4)
    let bra_fwd = Instruction {
        words: [0x0000_7947, 32, 0x0380_0000, 0],
    };
    let exit_uncond = Instruction {
        words: [0x0000_794d, 0, 0x0380_0000, 0],
    };
    assert_eq!(cap.observe(nop, 0), CaptureResult::Continue);
    assert_eq!(cap.observe(bra_fwd, 1), CaptureResult::Continue);
    // EXIT at index 2 is BEFORE last_forward_target (4), so capture must continue!
    assert_eq!(cap.observe(exit_uncond, 2), CaptureResult::Continue);
    assert_eq!(cap.observe(nop, 3), CaptureResult::Continue);
    // EXIT at index 4 meets last_forward_target (4) -> Complete!
    assert_eq!(cap.observe(exit_uncond, 4), CaptureResult::Complete);
}

#[test]
fn test_geometry_exit_envelope_analysis() {
    let truncated = [Instruction::default(); 6];
    let env = analyze_geometry_exit(&truncated);
    assert!(!env.is_ok());
    assert_eq!(env.error, Some("native exit envelope truncated"));

    // Construct a minimal valid geometry exit envelope:
    // 0..5: setup (target = 7 * 16 = 112), 5: MOV R0/R1/R3 / kill setup, 6: EXIT, 7..10: handler
    let mut prog = vec![Instruction::default(); 10];
    prog[0] = Instruction {
        words: [0x0000_734e, 0, 0, 0],
    };
    prog[1] = Instruction {
        words: [0x0003_7802, 7 * 16, 0xf00, 0],
    };
    prog[2] = Instruction {
        words: [0x0000_7210, 3, 0x07f1_e0ff, 0],
    };
    prog[3] = Instruction {
        words: [0x0101_7210, 0xff, 0x007f_e4ff, 0],
    };
    prog[4] = Instruction {
        words: [0x0000_7357, 0, 0, 0],
    };
    // Index 5: S2R R0, SR_TID_X -> kills R0; not enough to kill R1, R3, P0, so let's add 3 more insns
    let mut valid = vec![Instruction::default(); 13];
    valid[0..5].copy_from_slice(&prog[0..5]);
    valid[1].words[1] = 10 * 16; // handler at index 10
    // 5: MOV R0, 0
    valid[5] = Instruction {
        words: [0x0000_7802, 0, 0xf00, 0],
    };
    // 6: MOV R1, 0
    valid[6] = Instruction {
        words: [0x0001_7802, 0, 0xf00, 0],
    };
    // 7: MOV R3, 0
    valid[7] = Instruction {
        words: [0x0003_7802, 0, 0xf00, 0],
    };
    // 8: ISETP.EQ.U32 P0, PT, RZ, RZ, PT (kills P0 without reading live regs/preds)
    valid[8] = Instruction {
        words: [0xff00_780c, 0, 0x03f0_0000, 0],
    };
    // 9: unconditional EXIT
    valid[9] = Instruction {
        words: [0x0000_794d, 0, 0x0380_0000, 0],
    };
    // 10..13: handler body
    valid[10] = Instruction {
        words: [0x00ff_7324, 0xff, 0, 0],
    };
    valid[11] = Instruction {
        words: [0x0000_7957, 0, 0, 0],
    };
    valid[12] = Instruction {
        words: [0x0000_794d, 0, 0x0380_0000, 0],
    };

    let env = analyze_geometry_exit(&valid);
    assert!(env.is_ok(), "unexpected error: {:?}", env.error);
    assert_eq!(env.handler, 10 * 16);
    assert_eq!(env.exits.len(), 1);
    assert_eq!(env.exits[0].offset, 9 * 16);
    assert_eq!(env.exits[0].predicate, 7);

    // Also verify static_atexit_target recognizes the 5-insn prefix
    assert_eq!(static_atexit_target(&valid), Some(10 * 16));
}

#[test]
fn test_constant_accepted_clip_prefix() {
    let mut prefix = Vec::new();
    for p in 0..7u32 {
        prefix.push(Instruction {
            words: [0xff00_780b, 0x3f80_0000, 0x03f1_c000 | (p << 17), 0],
        });
    }
    assert!(constant_accepted_clip_prefix(&prefix));
    prefix.pop();
    assert!(!constant_accepted_clip_prefix(&prefix));
}

#[test]
fn test_lower_to_maxwell_basic_and_errors() {
    // Empty program rejected
    let empty = lower_to_maxwell(&[], LoweringOptions::default());
    assert!(!empty.is_ok());
    assert_eq!(empty.error, Some("invalid native program size"));

    // NOP + MOV R0, 0x12345678 + EXIT
    let prog = [
        Instruction {
            words: [0x0000_7918, 0, 0, 0],
        },
        Instruction {
            words: [0x0000_7802, 0x1234_5678, 0x0000_0f00, 0],
        },
        Instruction {
            words: [0x0000_794d, 0, 0x0380_0000, 0],
        },
    ];
    let lowered = lower_to_maxwell(&prog, LoweringOptions::default());
    assert!(lowered.is_ok(), "error: {:?}", lowered.error);
    assert_eq!(lowered.source_size, 48);
    assert_eq!(lowered.instructions.len(), 3);
    assert_eq!(lowered.instructions[0], 0x50b0_0000_0007_0f00);
    assert_eq!(
        lowered.instructions[1],
        0x0100_0000_0007_f000u64 | (0x1234_5678u64 << 20)
    );
    assert_eq!(lowered.instructions[2], 0xe300_0000_0007_000f);

    // Unsupported opcode reports exact byte offset
    let bad = [
        prog[0],
        Instruction {
            words: [0x0000_7fff, 0, 0, 0],
        },
        prog[2],
    ];
    let failed = lower_to_maxwell(&bad, LoweringOptions::default());
    assert!(!failed.is_ok());
    assert_eq!(failed.error, Some("unsupported native opcode"));
    assert_eq!(failed.error_offset, 16);
}

#[test]
fn test_lower_nvn2_shader_compute_dkc1_and_validation() {
    // Too small
    assert!(lower_nvn2_shader(&[0u8; 16], &[0u8; 16], Nvn2LowerConfig::default()).is_err());

    // Valid synthetic compute NVN2 shader
    let mut ctl = vec![0u8; 0xE0];
    ctl[0..4].copy_from_slice(&0x9876_1234u32.to_le_bytes());
    ctl[4..8].copy_from_slice(&0xC9u32.to_le_bytes());
    ctl[0x38..0x3C].copy_from_slice(&32u32.to_le_bytes()); // code_len = 2 insns
    ctl[0x58..0x5C].copy_from_slice(&64u32.to_le_bytes()); // local_x
    ctl[0x5C..0x60].copy_from_slice(&2u32.to_le_bytes()); // local_y
    ctl[0x60..0x64].copy_from_slice(&1u32.to_le_bytes()); // local_z
    ctl[0x64..0x68].copy_from_slice(&1024u32.to_le_bytes()); // shared
    ctl[0xa9..0xb1].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
    ctl[0xb1] = 11;
    ctl[0xb2] = 12;
    ctl[0xb3] = 13;
    ctl[0xb4] = 14;
    ctl[0xb5] = 15;
    ctl[0xb6] = 16;

    let mut code = Vec::new();
    code.extend_from_slice(
        &Instruction {
            words: [0x0000_7918, 0, 0, 0],
        }
        .to_le_bytes(),
    );
    code.extend_from_slice(
        &Instruction {
            words: [0x0000_794d, 0, 0x0380_0000, 0],
        }
        .to_le_bytes(),
    );

    let out_no_sep =
        lower_nvn2_shader(&ctl, &code, Nvn2LowerConfig { include_separate_samplers: false, ..Default::default() })
            .expect("compute lower without separate samplers");
    assert_eq!(out_no_sep.stage, GfxStage::Cs);
    assert_eq!(&out_no_sep.control[0x860..0x868], &[b'D', b'K', b'C', b'1', 16, 11, 12, 13]);
    assert_eq!(&out_no_sep.control[0x860 + 20..0x860 + 22], &[0, 0]);

    let out_sep =
        lower_nvn2_shader(&ctl, &code, Nvn2LowerConfig { include_separate_samplers: true, ..Default::default() })
            .expect("compute lower with separate samplers");
    assert_eq!(&out_sep.control[0x860 + 20..0x860 + 22], &[14, 15]);
    assert_ne!(out_no_sep.code_hash, out_sep.code_hash);
}

thread_local! {
    static TEST_OODLE: RefCell<Extractor> = RefCell::new(Extractor::new());
}

fn read_totksprg(path: &Path) -> Vec<(GfxStage, [u8; 32], [u8; CONTROL_SIZE], Vec<u8>, Vec<u8>)> {
    let data = fs::read(path).unwrap();
    assert_eq!(&data[0..8], b"TOTKSPRG");
    let prg_head = 12 + 32 + CONTROL_SIZE;
    let mut out = Vec::new();
    let mut off = 16usize;
    while data.len() - off >= prg_head {
        let stage_raw = u32::from_le_bytes(data[off..off + 4].try_into().unwrap());
        let len = u32::from_le_bytes(data[off + 4..off + 8].try_into().unwrap()) as usize;
        let c1_len = u32::from_le_bytes(data[off + 8..off + 12].try_into().unwrap()) as usize;
        let rec_total = prg_head + len + c1_len;
        if rec_total > data.len() - off {
            break;
        }
        let stage = GfxStage::from_u32(stage_raw).unwrap();
        let mut hash = [0u8; 32];
        hash.copy_from_slice(&data[off + 12..off + 44]);
        let mut ctl = [0u8; CONTROL_SIZE];
        ctl.copy_from_slice(&data[off + 44..off + prg_head]);
        let code = data[off + prg_head..off + prg_head + len].to_vec();
        let c1 = data[off + prg_head + len..off + rec_total].to_vec();
        out.push((stage, hash, ctl, code, c1));
        off += rec_total;
    }
    out
}

#[test]
fn test_real_yoshi_gsc_differential_byte_identical_parity() {
    let temp = std::env::temp_dir();
    let gsc_path = temp.join(r"st-shaders-test\gsc.bin");
    let ref_path = temp.join(r"st-shaders-test\yoshi_gsc\seed-programs.bin");
    if !gsc_path.is_file() || !ref_path.is_file() {
        eprintln!("SKIPPING Yoshi GSC differential test: temp fixtures absent");
        return;
    }

    const NVN2_MAGIC: [u8; 8] = [0x34, 0x12, 0x76, 0x98, 0xC9, 0x00, 0x00, 0x00];
    let buf = fs::read(&gsc_path).unwrap();
    let mut seen_sha = HashSet::<[u8; 20]>::new();
    let mut entries: Vec<(&[u8], usize)> = Vec::new();
    let mut i = 24usize;
    while i + 15 <= buf.len() {
        if !(matches!(buf[i + 8], 0x8C | 0xCC) && matches!(buf[i + 9] & 0x0F, 0x06 | 0x0A | 0x0C)) {
            i += 1;
            continue;
        }
        let n = u32::from_le_bytes(buf[i..i + 4].try_into().unwrap()) as usize;
        if n == 0 || n > 65_536 || i < n * 20 + 4 {
            i += 1;
            continue;
        }
        let hbase = i - n * 20;
        if u32::from_le_bytes(buf[hbase - 4..hbase].try_into().unwrap()) as usize != n {
            i += 1;
            continue;
        }
        let mut cur = i + 4;
        let mut local = Vec::with_capacity(n);
        let mut ok = true;
        for idx in 0..n {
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
            sha.copy_from_slice(&buf[hbase + idx * 20..hbase + (idx + 1) * 20]);
            local.push((sha, blob, unc));
        }
        if ok && local.len() == n {
            for (sha, blob, unc) in local {
                if seen_sha.insert(sha) {
                    entries.push((blob, unc));
                }
            }
            i = cur;
        } else {
            i += 1;
        }
    }

    let raw_all: Vec<(Vec<u8>, Vec<u8>)> = entries
        .into_par_iter()
        .filter_map(|(blob, unc)| {
            let mut dec = vec![0u8; unc];
            let written = TEST_OODLE
                .with(|c| c.borrow_mut().read_from_slice(blob, &mut dec))
                .ok()?;
            dec.truncate(written);
            let mut pos = 0usize;
            while let Some(rel) = dec[pos..].windows(8).position(|w| w == NVN2_MAGIC) {
                let ctl_at = pos + rel;
                pos = ctl_at + 8;
                if ctl_at < 8 || ctl_at + 0x68 > dec.len() {
                    continue;
                }
                let ctl_len =
                    u32::from_le_bytes(dec[ctl_at - 4..ctl_at].try_into().unwrap()) as usize;
                if !(0x68..=0x400000).contains(&ctl_len) || ctl_at + ctl_len > dec.len() {
                    continue;
                }
                let ctl = &dec[ctl_at..ctl_at + ctl_len];
                let code_size = u32::from_le_bytes(ctl[0x38..0x3C].try_into().unwrap());
                let c1_size = u32::from_le_bytes(ctl[0x3C..0x40].try_into().unwrap());
                let c1_off = u32::from_le_bytes(ctl[0x40..0x44].try_into().unwrap());
                let c1_end = u32::from_le_bytes(ctl[0x44..0x48].try_into().unwrap());
                if code_size == 0 || code_size > 0x400000 {
                    continue;
                }
                let mut total = code_size;
                if c1_end > total && c1_end - total <= 0x10000 {
                    total = c1_end;
                }
                if c1_size != 0 && c1_size <= 0x10000 {
                    if let Some(end2) = c1_off.checked_add(c1_size)
                        && end2 > total
                        && end2 - total <= 0x10000
                    {
                        total = end2;
                    }
                }
                let code_end = ctl_at - 4;
                let cands = [
                    total as usize,
                    c1_end as usize,
                    code_size as usize,
                    (total as usize).next_multiple_of(0x100),
                    (code_size as usize).next_multiple_of(0x100),
                ];
                for clen in cands {
                    if clen >= 16 && clen + 4 <= code_end {
                        let lat = code_end - clen - 4;
                        if u32::from_le_bytes(dec[lat..lat + 4].try_into().unwrap()) as usize
                            == clen
                        {
                            return Some((ctl.to_vec(), dec[lat + 4..code_end].to_vec()));
                        }
                    }
                }
            }
            None
        })
        .collect();

    let mut seen_raw = HashSet::new();
    let mut raw_unique = Vec::new();
    for (ctl, code) in raw_all {
        let mut h = Sha256::new();
        h.update(&ctl);
        h.update(&code);
        let key: [u8; 32] = h.finalize().into();
        if seen_raw.insert(key) {
            raw_unique.push((ctl, code));
        }
    }
    assert_eq!(raw_unique.len(), 4980);

    let lowered = lower_nvn2_shaders_par(&raw_unique, Nvn2LowerConfig::default());
    let mut by_hash: HashMap<[u8; 32], Nvn2Lowered> = HashMap::new();
    let mut ok_count = 0usize;
    let mut err_counts: BTreeMap<String, usize> = BTreeMap::new();
    for r in lowered {
        match r {
            Ok(v) => {
                ok_count += 1;
                by_hash.entry(v.code_hash).or_insert(v);
            }
            Err(e) => {
                let s = e.to_string();
                let k = s.split(": ").last().unwrap_or(&s).to_string();
                *err_counts.entry(k).or_insert(0) += 1;
            }
        }
    }

    assert!(ok_count >= 4418, "expected at least 4418 lowered shaders, got {ok_count}");
    assert_eq!(ok_count + err_counts.values().sum::<usize>(), 4980);
    assert!(by_hash.len() >= 4167);

    let refs = read_totksprg(&ref_path);
    assert_eq!(refs.len(), 4167);
    for (stage, hash, ctl, code, c1) in refs {
        let got = by_hash
            .get(&hash)
            .expect("every C++20 lowered shader must exist in pure-Rust output");
        assert_eq!(got.stage, stage);
        assert_eq!(got.control, ctl);
        assert_eq!(got.code, code);
        assert_eq!(got.c1, c1);
    }
}

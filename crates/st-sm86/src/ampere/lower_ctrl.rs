//! Control-flow, ATEXIT, CSMTEST, KILL, TRAP, and reconvergence opcodes.

use crate::ampere::{
    Instruction,
    lower::{InsnFlow, LowerCtx, Relocation, address_of},
};

impl<'a> LowerCtx<'a> {
    pub(crate) fn lower_ctrl(&mut self) -> InsnFlow {
        let index = self.index;
        let insn = self.insn;
        let opcode = self.opcode;

        match opcode {
            0x95c => InsnFlow::Fail(index, "native runtime breakpoint/trap"),
            0x957 => {
                // BMOV.64 ATEXIT_PC, 0 clears the registration after finalization.
                let Some(atexit) = self.atexit_target else {
                    return InsnFlow::Fail(index, "native ATEXIT clear mode");
                };
                if index * 16 != atexit + 16
                    || insn.words[0] != 0x7957
                    || insn.words[1] != 0
                    || insn.words[2] != 0
                {
                    return InsnFlow::Fail(index, "native ATEXIT clear mode");
                }
                self.atexit_active = false;
                InsnFlow::Break
            }
            0x80d => {
                // CSMTEST (Fast Clip State Machine / Trivial Reject): conservatively never trivially reject.
                // Reset/accumulate forms write no GPRs or predicates (dst predicates = PT/PT -> bits 81..86 all 1).
                if (insn.words[2] & !0x1000u32) == 0x03fe_0000 {
                    return InsnFlow::Break;
                }
                // Query form (FCSM_TR): sets P_tr = false, !P_tr = true via unsigned (RZ < RZ) so early-exit cull
                // branches are not taken and Vulkan's hardware frustum clipper handles clipping accurately.
                if insn.words[1] == 0x8000_0000
                    && (insn.words[2] & !(0x3fu32 << 17)) == 0x0380_6000
                {
                    self.emit(
                        0x5b60_0000_0000_0000u64
                            | self.predicate
                            | (insn.bits(84, 3) as u64)
                            | ((insn.bits(81, 3) as u64) << 3)
                            | (255u64 << 8)
                            | (255u64 << 20)
                            | (7u64 << 39)
                            | (1u64 << 49),
                    );
                    return InsnFlow::Break;
                }
                InsnFlow::Fail(index, "native clip state machine (CSMTEST)")
            }
            0x95b => {
                // Fragment discard; execution predicate is preserved.
                if insn.words[1] != 0 || insn.words[2] != 0x0380_0000 {
                    return InsnFlow::Fail(index, "native fragment discard mode");
                }
                self.emit(0xe330_0000_0000_000fu64 | self.predicate);
                InsnFlow::Break
            }
            0x949 | 0x958 => {
                // Captured BRX / BRXU with absolute native-PC table values.
                let expected_w2 = if opcode == 0x958 {
                    0x0b80_0000u32
                } else {
                    0x0380_0000u32
                };
                if insn.bits(12, 4) != 7 || (insn.words[2] & !0x3_ffffu32) != expected_w2 {
                    return InsnFlow::Fail(index, "native computed branch mode");
                }
                let raw = (insn.words[1] as u64) | (((insn.words[2] & 0x3_ffff) as u64) << 32);
                let relative = ((raw << 14) as i64) >> 14;
                if (index as i64) * 16 + 16 + relative != 0 {
                    return InsnFlow::Fail(index, "native computed branch relative base");
                }
                let offset = -(address_of(self.result.instructions.len() as u32) as i64) - 8;
                if offset < -0x80_0000 {
                    return InsnFlow::Fail(index, "native computed branch range");
                }
                let source = if opcode == 0x958 {
                    self.uniform_register(insn.bits(24, 8))
                } else {
                    insn.bits(24, 8)
                };
                if source == u32::MAX {
                    return InsnFlow::Fail(index, "native uniform computed branch source");
                }
                self.emit(
                    0xe250_0000_0000_000fu64
                        | self.predicate
                        | ((source as u64) << 8)
                        | (((offset as u64) & 0xff_ffff) << 20),
                );
                self.computed_branch = true;
                InsnFlow::Break
            }
            0x944 => {
                // Verified CALL.REL.NOINC with return PC link register, or predicated +16 skip over BRA.
                if self.native_predicate != 7
                    && (insn.words[0] & !0xf000u32) == 0x944
                    && insn.words[1] == 16
                    && insn.words[2] == 0x03c0_0000
                    && (insn.words[3] & 0xc000_01ff) == 0
                    && (index as usize) + 2 < self.code.len()
                    && self.code[(index + 1) as usize].words[0] == 0x7947
                    && (self.code[(index + 1) as usize].words[2] & !0x3_ffffu32) == 0x0380_0000
                    && (self.code[(index + 1) as usize].words[3] & 0xc000_01ff) == 0
                {
                    self.relocations.push(Relocation {
                        output_index: self.result.instructions.len() as u32,
                        target: (index + 2) as i64,
                    });
                    self.emit(0xe240_0000_0000_000fu64 | self.predicate);
                    return InsnFlow::Break;
                }

                let mut link = u32::MAX;
                let mut written = [false; 256];
                let mut prior = index;
                while prior > 0 && index - prior < 64 {
                    prior -= 1;
                    let candidate = self.code[prior as usize];
                    let prior_opcode = candidate.bits(0, 12);
                    if (candidate.words[0] & !0x00ff_0000u32) == 0x0000_7802
                        && candidate.words[1] == (index + 1) * 16
                        && candidate.words[2] == 0xf00
                    {
                        link = candidate.bits(16, 8);
                        break;
                    }
                    if matches!(
                        prior_opcode,
                        0x947 | 0x949 | 0x958 | 0x944 | 0x950 | 0x94d | 0x945 | 0x941 | 0x942
                    ) {
                        break;
                    }
                    let written_reg = candidate.bits(16, 8);
                    written[written_reg as usize] = true;
                    if matches!(prior_opcode, 0x225 | 0x625 | 0x825) {
                        written[((written_reg + 1) & 0xff) as usize] = true;
                    }
                }
                if insn.words[0] != 0x7944
                    || (insn.words[2] & !0x3_ffffu32) != 0x03c0_0000
                    || link >= 250
                    || written[link as usize]
                {
                    return InsnFlow::Fail(index, "native call linkage mode");
                }
                let raw = (insn.words[1] as u64) | (((insn.words[2] & 0x3_ffff) as u64) << 32);
                let relative = ((raw << 14) as i64) >> 14;
                let target = (index as i64) * 16 + 16 + relative;
                if target < 0 || target % 16 != 0 {
                    return InsnFlow::Fail(index, "native call destination alignment");
                }
                let target_insn = (target / 16) as u32;
                for call in 0..self.call_targets.len() {
                    if self.call_targets[call] == target_insn && self.call_links[call] != link {
                        return InsnFlow::Fail(index, "native inconsistent call linkage");
                    }
                }
                self.call_targets.push(target_insn);
                self.call_links.push(link);
                self.relocations.push(Relocation {
                    output_index: self.result.instructions.len() as u32,
                    target: target / 16,
                });
                self.emit(0xe260_0000_0007_000fu64);
                InsnFlow::Break
            }
            0x950 => {
                // Verified RET.REL.NODEC epilogue restoring the call link.
                let return_reg = insn.bits(24, 8);
                let active_link = self.active_link;
                let copies_link = |prior: Instruction, link: u32| -> bool {
                    if prior.bits(16, 8) != return_reg || prior.bits(12, 4) != 7 {
                        return false;
                    }
                    if (prior.words[0] & 0xff00_ffff) == 0x0000_7202 {
                        return prior.words[1] == link && prior.words[2] == 0xf00;
                    }
                    if (prior.words[0] & 0xff00_ffff) == 0xff00_7224 {
                        return prior.words[1] == 0xff && prior.words[2] == (0x078e_0000 | link);
                    }
                    false
                };
                let mut linked = active_link.is_some_and(|l| return_reg == l);
                if let Some(link) = active_link {
                    let mut prior = index;
                    while !linked && prior > self.active_entry {
                        prior -= 1;
                        if copies_link(self.code[prior as usize], link) {
                            linked = true;
                        } else if self.code[prior as usize].bits(16, 8) == return_reg {
                            break;
                        }
                    }
                }
                if !self.main_exited
                    || !linked
                    || (insn.words[0] & 0x00ff_ffff) != 0x0000_7950
                    || return_reg >= 249
                    || (insn.words[2] & !0x3_ffffu32) != 0x03c0_0000
                    || !self.barrier_tokens.is_empty()
                {
                    return InsnFlow::Fail(index, "native return linkage mode");
                }
                let raw = (insn.words[1] as u64) | (((insn.words[2] & 0x3_ffff) as u64) << 32);
                let relative = ((raw << 14) as i64) >> 14;
                if (index as i64) * 16 + 16 + relative != 0 {
                    return InsnFlow::Fail(index, "native return relative base");
                }
                self.emit(0xe320_0000_0007_000fu64);
                let mut complete = !self.computed_branch;
                for &target in &self.call_targets {
                    complete &= target <= index;
                }
                if complete {
                    return InsnFlow::Finish(index);
                }
                InsnFlow::Break
            }
            0x945 | 0x941 | 0x942 | 0x948 | 0x348 => {
                // BSSY / BSYNC / BREAK / WARPSYNC: no-op under independent thread emulation.
                InsnFlow::Break
            }
            0x947 => {
                // BRA
                let mut bra = insn;
                if (bra.words[2] & !0x3_ffffu32) == 0x0b80_0000 {
                    let mode = bra.words[1] & 3;
                    if (bra.words[0] & 0x00ff_ffff) != 0x7947
                        || mode < 2
                        || (mode == 3 && bra.bits(24, 8) >= 63)
                    {
                        return InsnFlow::Fail(index, "native divergence branch mode");
                    }
                    if mode == 2 {
                        return InsnFlow::Break;
                    }
                    bra.words[0] = 0x7947;
                    bra.words[1] &= !3u32;
                    bra.words[2] = 0x0380_0000 | (bra.words[2] & 0x3_ffff);
                } else if (bra.words[1] & 3) == 1 {
                    if (bra.words[2] & 0xf87c_0000) != 0 || (bra.words[3] & 0x1ff) != 0 {
                        return InsnFlow::Fail(index, "native branch convergence mode");
                    }
                    bra.words[1] &= !3u32;
                }
                self.insn = bra;
                let mut branch_predicate = self.predicate;
                if opcode == 0x947 && bra.bits(87, 4) != 7 {
                    if bra.bits(12, 4) != 7 {
                        self.relocations.push(Relocation {
                            output_index: self.result.instructions.len() as u32,
                            target: (index + 1) as i64,
                        });
                        self.emit(
                            0xe240_0000_0000_000fu64 | (((bra.bits(12, 4) ^ 8) as u64) << 16),
                        );
                    }
                    branch_predicate = (bra.bits(87, 4) as u64) << 16;
                } else if bra.bits(87, 4) != 7 {
                    return InsnFlow::Fail(index, "native extra branch condition");
                }
                let raw = (bra.words[1] as u64) | (((bra.words[2] & 0x3_ffff) as u64) << 32);
                let relative = ((raw << 14) as i64) >> 14;
                let target = (index as i64) * 16 + 16 + relative;
                if target < 0 || target % 16 != 0 {
                    return InsnFlow::Fail(index, "native branch destination alignment");
                }
                self.relocations.push(Relocation {
                    output_index: self.result.instructions.len() as u32,
                    target: target / 16,
                });
                self.emit(0xe240_0000_0000_000fu64 | branch_predicate);
                if target == (index as i64) * 16 && branch_predicate == (7u64 << 16) {
                    if self.computed_branch {
                        return InsnFlow::Finish(index);
                    }
                    let only_nops = self.code[(index as usize + 1)..]
                        .iter()
                        .all(|k| k.bits(0, 12) == 0x918 || k.bits(12, 4) == 15);
                    if only_nops {
                        return InsnFlow::Finish(index);
                    }
                }
                InsnFlow::Break
            }
            0x94d => {
                // EXIT
                if let Some(ref ge) = self.geometry_exit
                    && index * 16 < ge.handler
                {
                    let handler = ge.handler;
                    self.relocations.push(Relocation {
                        output_index: self.result.instructions.len() as u32,
                        target: (handler / 16) as i64,
                    });
                    self.emit(0xe240_0000_0000_000fu64 | self.predicate);
                    return InsnFlow::Break;
                }
                if self.atexit_active
                    && let Some(atexit) = self.atexit_target
                {
                    if insn.bits(84, 2) != 0 || insn.bits(87, 4) != 7 || index * 16 >= atexit {
                        return InsnFlow::Fail(index, "native ATEXIT transfer mode");
                    }
                    self.relocations.push(Relocation {
                        output_index: self.result.instructions.len() as u32,
                        target: (atexit / 16) as i64,
                    });
                    self.emit(0xe240_0000_0000_000fu64 | self.predicate);
                    return InsnFlow::Break;
                }
                if insn.bits(84, 2) != 0 {
                    return InsnFlow::Fail(index, "native conditional/special EXIT");
                }
                if insn.bits(87, 4) != 7 {
                    if self.native_predicate != 7 {
                        self.relocations.push(Relocation {
                            output_index: self.result.instructions.len() as u32,
                            target: (index + 1) as i64,
                        });
                        self.emit(
                            0xe240_0000_0000_000fu64
                                | (((self.native_predicate ^ 8) as u64) << 16),
                        );
                    }
                    self.emit(0xe300_0000_0000_000fu64 | ((insn.bits(87, 4) as u64) << 16));
                    return InsnFlow::Break;
                }
                self.emit(0xe300_0000_0000_000fu64 | self.predicate);
                if insn.bits(12, 4) != 7 {
                    return InsnFlow::Break;
                }
                if !self.barrier_tokens.is_empty() {
                    return InsnFlow::Fail(index, "native unclosed reconvergence scope");
                }
                if self.call_targets.is_empty() {
                    let pending_branch = self.relocations.iter().any(|r| r.target > index as i64);
                    if !pending_branch && !self.computed_branch {
                        return InsnFlow::Finish(index);
                    }
                    return InsnFlow::Break;
                }
                if self.main_exited {
                    let mut complete = !self.relocations.iter().any(|r| r.target > index as i64);
                    for &target in &self.call_targets {
                        complete &= target <= index;
                    }
                    if complete && !self.computed_branch {
                        return InsnFlow::Finish(index);
                    }
                    return InsnFlow::Break;
                }
                for &target in &self.call_targets {
                    if target <= index {
                        return InsnFlow::Fail(index, "native call target overlaps main program");
                    }
                }
                self.main_exited = true;
                InsnFlow::Break
            }
            _ => unreachable!("unexpected opcode in lower_ctrl: {opcode:#x}"),
        }
    }
}

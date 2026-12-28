//! ALU, integer/float arithmetic, half-precision, matrix/HMMA/LDSM/MOVM, warp/shuffle/vote,
//! predicate/uniform, conversion, LEA, IADD3, LOP3, PRMT, and MOV opcodes.

use crate::ampere::lower::{HalfSource, InsnFlow, LowerCtx, Relocation};

impl<'a> LowerCtx<'a> {
    pub(crate) fn lower_alu(&mut self) -> InsnFlow {
        let index = self.index;
        let insn = self.insn;
        let opcode = self.opcode;

        match opcode {
            0x225 | 0x625 | 0x825 => {
                // IMAD.WIDE
                let a = insn.bits(24, 8);
                let c = insn.bits(64, 8);
                if (insn.words[2] & !0x2ffu32) != 0x078e_0000
                    || (self.dest & 1) != 0
                    || self.dest >= 246
                    || (opcode == 0x225 && (insn.words[1] & !0xffu32) != 0)
                    || (opcode == 0x625 && (!self.valid_cbuf() || insn.bits(59, 5) != 0))
                    || (opcode == 0x625 && insn.bits(38, 16) > 0xfff8)
                    || (opcode != 0x625 && c != 255 && ((c & 1) != 0 || c >= 246))
                {
                    return InsnFlow::Fail(index, "native wide multiply mode");
                }
                let b = if opcode == 0x625 {
                    c
                } else if opcode == 0x825 {
                    248u32
                } else {
                    insn.bits(32, 8)
                };
                if opcode == 0x825 {
                    self.mov_imm(b, insn.words[1]);
                }
                self.multiply_high(a, b, insn.bits(73, 1) != 0);
                self.multiply_low(a, b, 255, false, 247);
                if opcode == 0x625 {
                    if insn.bits(38, 16) >= 0x8000 {
                        let cb = self.cbuf();
                        self.emit(
                            0x4c98_0000_0000_0000u64 | self.predicate | 252 | (15u64 << 39) | cb,
                        );
                        self.emit(
                            0x4c98_0000_0000_0000u64
                                | self.predicate
                                | 253
                                | (15u64 << 39)
                                | (cb + (1u64 << 20)),
                        );
                    } else {
                        let bnk = self.bank() as u64;
                        self.emit(
                            0xef90_0000_0000_0000u64
                                | self.predicate
                                | 252
                                | (255u64 << 8)
                                | ((insn.bits(38, 16) as u64) << 20)
                                | (bnk << 36)
                                | (5u64 << 48),
                        );
                    }
                } else {
                    self.copy_reg(252, c);
                    self.copy_reg(253, if c == 255 { 255 } else { c + 1 });
                }
                self.emit(
                    0x5c10_0000_0000_0000u64
                        | self.predicate
                        | self.dest
                        | (247u64 << 8)
                        | (252u64 << 20)
                        | (1u64 << 47),
                );
                self.emit(
                    0x5c10_0000_0000_0000u64
                        | self.predicate
                        | (self.dest + 1)
                        | (249u64 << 8)
                        | (253u64 << 20)
                        | (1u64 << 43),
                );
                InsnFlow::Break
            }
            0x311 => {
                // F2I.FTZ.U64.TRUNC
                let source = insn.bits(32, 8);
                if insn.words[2] != 0x0021_d800
                    || (insn.words[1] & 0xffff_ff00) != 0
                    || (self.dest & 1) != 0
                    || self.dest >= 246
                {
                    return InsnFlow::Fail(index, "native float-to-integer conversion mode");
                }
                let pred = self.predicate;
                let emit_f2i = |this: &mut Self, target: u64, from: u32| {
                    this.emit(
                        0x5cb0_0000_0000_0000u64
                            | pred
                            | target
                            | (2u64 << 8)
                            | (2u64 << 10)
                            | ((from as u64) << 20)
                            | (3u64 << 39)
                            | (1u64 << 44),
                    );
                };
                self.mov_imm(252, 0x2f80_0000);
                self.emit(
                    0x5c68_0000_0000_0000u64
                        | pred
                        | 250
                        | ((source as u64) << 8)
                        | (252u64 << 20),
                );
                emit_f2i(self, 251, 250);
                self.emit(
                    0x5cb8_0000_0000_0000u64
                        | pred
                        | 250
                        | (2u64 << 8)
                        | (2u64 << 10)
                        | (251u64 << 20),
                );
                self.mov_imm(252, 0x4f80_0000);
                self.emit(
                    0x5c68_0000_0000_0000u64 | pred | 250 | (250u64 << 8) | (252u64 << 20),
                );
                self.emit(
                    0x5c58_0000_0000_0000u64
                        | pred
                        | 250
                        | ((source as u64) << 8)
                        | (250u64 << 20)
                        | (1u64 << 45),
                );
                let dst = self.dest;
                emit_f2i(self, dst, 250);
                self.emit(
                    0x5c98_0000_0000_0000u64 | pred | (dst + 1) | (15u64 << 39) | (251u64 << 20),
                );
                InsnFlow::Break
            }
            0x312 => {
                // I2F.U64.F32.RN
                let source = insn.bits(32, 8);
                if (insn.words[2] & !0xc000u32) != 0x0030_1000
                    || (insn.words[1] & 0xffff_ff00) != 0
                    || (source & 1) != 0
                    || source >= 246
                {
                    return InsnFlow::Fail(index, "native integer-to-float conversion mode");
                }
                self.emit(
                    self.base(0x5cb8_0000_0000_0000u64)
                        | (2u64 << 8)
                        | (3u64 << 10)
                        | ((source as u64) << 20)
                        | ((insn.bits(78, 2) as u64) << 39),
                );
                InsnFlow::Break
            }
            0x310 => {
                // F2F 64-bit: F2F.F64.F32 (w2=0x00201800) and F2F.F32.F64 (w2=0x00301000).
                let to_f64 = insn.words[2] == 0x0020_1800;
                let from_f64 = insn.words[2] == 0x0030_1000;
                let src = insn.bits(32, 8);
                let dst = self.dest as u32;
                if (!to_f64 && !from_f64)
                    || insn.bits(24, 8) != 0
                    || (insn.words[1] & !0xc000_00ffu32) != 0
                    || (to_f64 && ((dst & 1) != 0 || dst >= self.scratch_limit - 1))
                    || (from_f64 && src != 255 && ((src & 1) != 0 || src >= self.scratch_limit - 1))
                {
                    return InsnFlow::Fail(index, "native 64-bit float conversion mode");
                }
                self.emit(
                    self.base(0x5ca8_0000_0000_0000u64)
                        | ((if to_f64 { 3u64 } else { 2u64 }) << 8)
                        | ((if to_f64 { 2u64 } else { 3u64 }) << 10)
                        | ((src as u64) << 20)
                        | ((insn.bits(62, 1) as u64) << 49)
                        | ((insn.bits(63, 1) as u64) << 45),
                );
                InsnFlow::Break
            }
            0x228 | 0xa28 => {
                // DMUL Rd, Ra, Rb / c[bank][off]
                let a = insn.bits(24, 8);
                let dst = self.dest as u32;
                let limit = self.scratch_limit - 1;
                if (insn.words[2] & !0x0000_c300u32) != 0
                    || (dst != 255 && ((dst & 1) != 0 || dst >= limit))
                    || (a != 255 && ((a & 1) != 0 || a >= limit))
                {
                    return InsnFlow::Fail(index, "native DMUL mode");
                }
                if opcode == 0xa28 {
                    if !self.valid_cbuf() {
                        return InsnFlow::Fail(index, "native DMUL cbuf mode");
                    }
                    let cb = self.cbuf();
                    self.emit(
                        self.base(0x4c80_0000_0000_0000u64)
                            | ((a as u64) << 8)
                            | cb
                            | ((insn.bits(78, 2) as u64) << 39)
                            | ((insn.bits(63, 1) as u64) << 45)
                            | ((insn.bits(73, 1) as u64) << 46)
                            | ((insn.bits(72, 1) as u64) << 48)
                            | ((insn.bits(62, 1) as u64) << 49),
                    );
                } else {
                    let b = insn.bits(32, 8);
                    if (insn.words[1] & !0xc000_00ffu32) != 0
                        || (b != 255 && ((b & 1) != 0 || b >= limit))
                    {
                        return InsnFlow::Fail(index, "native DMUL mode");
                    }
                    self.emit(
                        self.base(0x5c80_0000_0000_0000u64)
                            | ((a as u64) << 8)
                            | ((b as u64) << 20)
                            | ((insn.bits(78, 2) as u64) << 39)
                            | ((insn.bits(63, 1) as u64) << 45)
                            | ((insn.bits(73, 1) as u64) << 46)
                            | ((insn.bits(72, 1) as u64) << 48)
                            | ((insn.bits(62, 1) as u64) << 49),
                    );
                }
                InsnFlow::Break
            }
            0x229 | 0x629 | 0xa29 => {
                // DADD Rd, Ra, Rc / c[bank][off]
                let a = insn.bits(24, 8);
                let dst = self.dest as u32;
                let limit = self.scratch_limit - 1;
                if (dst != 255 && ((dst & 1) != 0 || dst >= limit))
                    || (a != 255 && ((a & 1) != 0 || a >= limit))
                {
                    return InsnFlow::Fail(index, "native DADD mode");
                }
                if opcode == 0x629 || opcode == 0xa29 {
                    if !self.valid_cbuf() || (insn.words[2] & !0x0000_c300u32) != 0 {
                        return InsnFlow::Fail(index, "native DADD cbuf mode");
                    }
                    let cb = self.cbuf();
                    self.emit(
                        self.base(0x4c70_0000_0000_0000u64)
                            | ((a as u64) << 8)
                            | cb
                            | ((insn.bits(78, 2) as u64) << 39)
                            | ((insn.bits(63, 1) as u64) << 45)
                            | ((insn.bits(73, 1) as u64) << 46)
                            | ((insn.bits(72, 1) as u64) << 48)
                            | ((insn.bits(62, 1) as u64) << 49),
                    );
                } else {
                    let c = insn.bits(64, 8);
                    if insn.words[1] != 0
                        || (insn.words[2] & !0x0000_cf00u32 & !0xffu32) != 0
                        || (c != 255 && ((c & 1) != 0 || c >= limit))
                    {
                        return InsnFlow::Fail(index, "native DADD mode");
                    }
                    self.emit(
                        self.base(0x5c70_0000_0000_0000u64)
                            | ((a as u64) << 8)
                            | ((c as u64) << 20)
                            | ((insn.bits(78, 2) as u64) << 39)
                            | ((insn.bits(75, 1) as u64) << 45)
                            | ((insn.bits(73, 1) as u64) << 46)
                            | ((insn.bits(72, 1) as u64) << 48)
                            | ((insn.bits(74, 1) as u64) << 49),
                    );
                }
                InsnFlow::Break
            }
            0x22b | 0x62b | 0xa2b => {
                // DFMA Rd, Ra, Rb, Rc (0x62b: Rc * Ra + c[]; 0xa2b: c[] * Ra + Rc)
                let a = insn.bits(24, 8);
                let c = insn.bits(64, 8);
                let dst = self.dest as u32;
                let limit = self.scratch_limit - 1;
                if (insn.words[2] & !0x0000_c900u32 & !0xffu32) != 0
                    || (dst != 255 && ((dst & 1) != 0 || dst >= limit))
                    || (a != 255 && ((a & 1) != 0 || a >= limit))
                    || (c != 255 && ((c & 1) != 0 || c >= limit))
                {
                    return InsnFlow::Fail(index, "native DFMA mode");
                }
                if opcode == 0x22b {
                    let b = insn.bits(32, 8);
                    if (insn.words[1] & !0x8000_00ffu32) != 0
                        || (b != 255 && ((b & 1) != 0 || b >= limit))
                    {
                        return InsnFlow::Fail(index, "native DFMA mode");
                    }
                    let neg_ab = insn.bits(72, 1) ^ insn.bits(63, 1);
                    self.emit(
                        self.base(0x5b70_0000_0000_0000u64)
                            | ((a as u64) << 8)
                            | ((b as u64) << 20)
                            | ((c as u64) << 39)
                            | ((neg_ab as u64) << 48)
                            | ((insn.bits(75, 1) as u64) << 49)
                            | ((insn.bits(78, 2) as u64) << 51),
                    );
                } else {
                    if !self.valid_cbuf() {
                        return InsnFlow::Fail(index, "native DFMA cbuf mode");
                    }
                    let rc_mul = opcode == 0x62b;
                    let neg_ab =
                        insn.bits(72, 1) ^ if rc_mul { insn.bits(75, 1) } else { insn.bits(63, 1) };
                    let neg_c = if rc_mul { insn.bits(63, 1) } else { insn.bits(75, 1) };
                    let cb = self.cbuf();
                    self.emit(
                        self.base(if rc_mul {
                            0x5370_0000_0000_0000u64
                        } else {
                            0x4b70_0000_0000_0000u64
                        }) | ((a as u64) << 8)
                            | cb
                            | ((c as u64) << 39)
                            | ((neg_ab as u64) << 48)
                            | ((neg_c as u64) << 49)
                            | ((insn.bits(78, 2) as u64) << 51),
                    );
                }
                InsnFlow::Break
            }
            0x304 => {
                // F2F.F16.F32
                if insn.words[2] != 0x0020_0800
                    || insn.bits(24, 8) != 0
                    || (insn.words[1] & !0xc000_00ffu32) != 0
                {
                    return InsnFlow::Fail(index, "native scalar float conversion mode");
                }
                self.emit(
                    self.base(0x5ca8_0000_0000_0000u64)
                        | (1u64 << 8)
                        | (2u64 << 10)
                        | ((insn.bits(32, 8) as u64) << 20)
                        | ((insn.bits(62, 1) as u64) << 49)
                        | ((insn.bits(63, 1) as u64) << 45),
                );
                InsnFlow::Break
            }
            0x23e | 0xa3e => {
                // F2FP.PACK_AB / MERGE_C
                if insn.bits(62, 2) != 0
                    || insn.bits(73, 5) != 0
                    || insn.bits(79, 2) != 0
                    || insn.bits(81, 10) != 0
                    || insn.bits(91, 1) != 0
                {
                    return InsnFlow::Fail(index, "native float packing modifiers");
                }
                let merge = insn.bits(78, 1) != 0;
                if insn.bits(72, 1) != 0 {
                    return InsnFlow::Fail(index, "native float packing selector");
                }
                let a = if merge {
                    self.operand(2, false)
                } else {
                    self.operand(0, false)
                };
                let b = self.operand(1, false);
                if merge {
                    self.copy_reg(250, a);
                } else {
                    self.emit(
                        0x5ca8_0000_0000_0000u64
                            | self.predicate
                            | 250
                            | (1u64 << 8)
                            | (2u64 << 10)
                            | ((a as u64) << 20),
                    );
                }
                self.emit(
                    0x5ca8_0000_0000_0000u64
                        | self.predicate
                        | 251
                        | (1u64 << 8)
                        | (2u64 << 10)
                        | ((b as u64) << 20),
                );
                self.emit(
                    self.base(0x5c18_0000_0000_0000u64)
                        | (250u64 << 8)
                        | (251u64 << 20)
                        | (16u64 << 39),
                );
                InsnFlow::Break
            }
            0x232 | 0x832 | 0xa32 => {
                // HMUL2
                if insn.bits(78, 2) != 0 || insn.bits(81, 10) != 0 || insn.bits(91, 1) != 0 {
                    return InsnFlow::Fail(index, "native half multiply mode");
                }
                let a = self.half_source(0);
                let b = self.half_source(1);
                let precision = if insn.bits(76, 1) != 0 {
                    2u64
                } else {
                    insn.bits(80, 1) as u64
                };
                self.emit(
                    self.base(0x5d08_0000_0000_0000u64)
                        | ((a.reg as u64) << 8)
                        | ((b.reg as u64) << 20)
                        | ((b.swizzle as u64) << 28)
                        | ((b.absolute as u64) << 30)
                        | (((a.negate != b.negate) as u64) << 31)
                        | ((insn.bits(77, 1) as u64) << 32)
                        | (precision << 39)
                        | ((a.absolute as u64) << 44)
                        | ((a.swizzle as u64) << 47),
                );
                InsnFlow::Break
            }
            0x234 | 0x634 => {
                // HSETP2 reg (0x234) or cbuf (0x634)
                let combine = insn.bits(69, 2);
                if insn.bits(16, 8) != 0
                    || insn.bits(64, 5) != 0
                    || combine > 2
                    || insn.bits(91, 1) != 0
                    || (opcode == 0x234 && (insn.words[1] & 0x0fff_ff00) != 0)
                {
                    return InsnFlow::Fail(index, "native packed half predicate mode");
                }
                let a = self.half_source(0);
                let b = self.half_source(if opcode == 0x234 { 1 } else { 2 });
                self.emit(
                    0x5d20_0000_0000_0000u64
                        | self.predicate
                        | ((insn.bits(81, 3) as u64) << 3)
                        | (insn.bits(84, 3) as u64)
                        | ((insn.bits(80, 1) as u64) << 6)
                        | ((a.reg as u64) << 8)
                        | ((b.reg as u64) << 20)
                        | ((b.swizzle as u64) << 28)
                        | ((b.absolute as u64) << 30)
                        | ((b.negate as u64) << 31)
                        | ((insn.bits(76, 4) as u64) << 35)
                        | ((insn.bits(87, 4) as u64) << 39)
                        | ((a.negate as u64) << 43)
                        | ((a.absolute as u64) << 44)
                        | ((combine as u64) << 45)
                        | ((a.swizzle as u64) << 47)
                        | ((insn.bits(71, 1) as u64) << 49),
                );
                InsnFlow::Break
            }
            0x230 | 0x430 | 0x630 => {
                // HADD2
                if insn.bits(76, 1) != 0
                    || insn.bits(79, 1) != 0
                    || insn.bits(81, 10) != 0
                    || insn.bits(91, 1) != 0
                {
                    return InsnFlow::Fail(index, "native half add mode");
                }
                let a = self.half_source(0);
                let b = self.half_source(if opcode == 0x230 { 1 } else { 2 });
                if insn.bits(78, 1) != 0 {
                    if a.reg != 255
                        || !a.negate
                        || a.absolute
                        || a.swizzle != 0
                        || b.swizzle < 2
                        || insn.bits(77, 1) != 0
                        || insn.bits(80, 1) != 0
                    {
                        return InsnFlow::Fail(index, "native float-output half add mode");
                    }
                    self.extract_half(b, 0, self.dest as u32);
                } else {
                    self.emit(
                        self.base(0x5d10_0000_0000_0000u64)
                            | ((a.reg as u64) << 8)
                            | ((b.reg as u64) << 20)
                            | ((b.swizzle as u64) << 28)
                            | ((b.absolute as u64) << 30)
                            | ((b.negate as u64) << 31)
                            | ((insn.bits(77, 1) as u64) << 32)
                            | ((insn.bits(80, 1) as u64) << 39)
                            | ((a.negate as u64) << 43)
                            | ((a.absolute as u64) << 44)
                            | ((a.swizzle as u64) << 47),
                    );
                }
                InsnFlow::Break
            }
            0x231 | 0x431 | 0x631 | 0x831 | 0xa31 => {
                // HFMA2
                let relu = insn.bits(79, 1) != 0;
                if insn.bits(78, 1) != 0
                    || insn.bits(85, 1) != 0
                    || insn.bits(91, 1) != 0
                    || (if relu {
                        insn.bits(77, 1) != 0
                    } else {
                        insn.bits(87, 4) != 0
                    })
                {
                    return InsnFlow::Fail(index, "native half fused multiply-add mode");
                }
                if relu && self.native_predicate != 7 {
                    self.relocations.push(Relocation {
                        output_index: self.result.instructions.len() as u32,
                        target: (index + 1) as i64,
                    });
                    self.emit(
                        0xe240_0000_0000_000fu64 | (((self.native_predicate ^ 8) as u64) << 16),
                    );
                    self.predicate = 7u64 << 16;
                }
                let mut a = self.half_source(0);
                let mut b = self.half_source(1);
                let c = self.half_source(2);
                if insn.bits(86, 1) != 0 {
                    if b.swizzle != 0 || b.absolute || b.reg >= 250 {
                        return InsnFlow::Fail(index, "native half mixed-sign source mode");
                    }
                    self.emit(
                        0x3828_0000_0000_0000u64
                            | self.predicate
                            | 250
                            | ((b.reg as u64) << 8)
                            | (16u64 << 20),
                    );
                    self.emit(
                        0x3848_0000_0000_0000u64
                            | self.predicate
                            | 251
                            | ((b.reg as u64) << 8)
                            | (16u64 << 20),
                    );
                    self.emit(
                        0x5c40_0000_0000_0000u64
                            | self.predicate
                            | 251
                            | (251u64 << 8)
                            | (250u64 << 20)
                            | (1u64 << 41)
                            | (7u64 << 48),
                    );
                    self.emit(
                        0x0400_0000_0000_0000u64
                            | self.predicate
                            | 251
                            | (251u64 << 8)
                            | (0x8000u64 << 20)
                            | (2u64 << 53),
                    );
                    b.reg = 251;
                }
                if b.absolute || c.absolute || (a.absolute && a.reg >= 248) {
                    return InsnFlow::Fail(index, "native half fused multiply-add absolute source");
                }
                if a.absolute {
                    let mask_abs = if a.swizzle == 1 {
                        0x7fff_ffffu64
                    } else {
                        0x7fff_7fffu64
                    };
                    self.emit(
                        0x0400_0000_0000_0000u64
                            | self.predicate
                            | 250
                            | ((a.reg as u64) << 8)
                            | (mask_abs << 20),
                    );
                    a.reg = 250;
                    a.absolute = false;
                }
                let precision = if insn.bits(76, 1) != 0 {
                    2u64
                } else {
                    insn.bits(80, 1) as u64
                };
                self.emit(
                    0x5d00_0000_0000_0000u64
                        | self.predicate
                        | (if relu { 254u64 } else { self.dest })
                        | ((a.reg as u64) << 8)
                        | ((b.reg as u64) << 20)
                        | ((b.swizzle as u64) << 28)
                        | ((c.negate as u64) << 30)
                        | (((a.negate != b.negate) as u64) << 31)
                        | ((insn.bits(77, 1) as u64) << 32)
                        | ((c.swizzle as u64) << 35)
                        | (precision << 37)
                        | ((c.reg as u64) << 39)
                        | ((a.swizzle as u64) << 47),
                );
                if relu {
                    self.save_predicate(1u32 << 6);
                    for lane in 0..2u32 {
                        self.emit(
                            0x3828_0000_0007_0000u64
                                | 251
                                | (254u64 << 8)
                                | (((lane * 16) as u64) << 20),
                        );
                        self.emit(
                            0x0400_0000_0007_0000u64 | 251 | (251u64 << 8) | (0xffffu64 << 20),
                        );
                        self.emit(
                            0x0400_0000_0007_0000u64 | 252 | (251u64 << 8) | (0x7fffu64 << 20),
                        );
                        self.mov_imm(250, 0x7c00);
                        self.emit(
                            0x5b60_0000_0007_0000u64
                                | 7
                                | (6u64 << 3)
                                | (250u64 << 8)
                                | (252u64 << 20)
                                | (7u64 << 39)
                                | (1u64 << 49),
                        );
                        self.emit(
                            0x3828_0000_0007_0000u64 | 252 | (251u64 << 8) | (15u64 << 20),
                        );
                        self.mov_imm(250, 1);
                        self.emit(
                            0x5c10_0000_0007_0000u64
                                | 252
                                | (252u64 << 8)
                                | (250u64 << 20)
                                | (1u64 << 48),
                        );
                        self.emit(
                            0x5c40_0000_0007_0000u64
                                | 251
                                | (251u64 << 8)
                                | (252u64 << 20)
                                | (7u64 << 48),
                        );
                        self.mov_imm(250, 0x7fff);
                        self.emit(
                            0x5ca0_0000_0007_0000u64
                                | 251
                                | (250u64 << 8)
                                | (251u64 << 20)
                                | (6u64 << 39),
                        );
                        if lane == 0 {
                            self.emit(
                                self.base(0x5c98_0000_0000_0000u64)
                                    | (251u64 << 20)
                                    | (15u64 << 39),
                            );
                        } else {
                            self.emit(
                                0x3848_0000_0007_0000u64 | 251 | (251u64 << 8) | (16u64 << 20),
                            );
                            self.emit(
                                self.base(0x5c40_0000_0000_0000u64)
                                    | (self.dest << 8)
                                    | (251u64 << 20)
                                    | (1u64 << 41)
                                    | (7u64 << 48),
                            );
                        }
                    }
                    self.restore_predicate(1u32 << 6);
                }
                InsnFlow::Break
            }
            0x240 | 0x840 => {
                // HMNMX2
                if insn.bits(76, 11) != 0 || insn.bits(91, 1) != 0 {
                    return InsnFlow::Fail(index, "native half min/max mode");
                }
                let a = self.half_source(0);
                let b = if opcode == 0x840 {
                    HalfSource {
                        reg: 255,
                        swizzle: 0,
                        absolute: false,
                        negate: false,
                    }
                } else {
                    self.half_source(1)
                };
                if a.swizzle == 1 || b.swizzle == 1 || (b.reg >= 250 && b.reg != 255) {
                    return InsnFlow::Fail(index, "native half min/max source mode");
                }
                for lane in 0..2u32 {
                    self.extract_half(a, lane, 250);
                    if opcode == 0x840 {
                        let half = (insn.words[1] >> (lane * 16)) & 0xffff;
                        self.mov_imm(251, half);
                        self.extract_half(
                            HalfSource {
                                reg: 251,
                                swizzle: 2,
                                absolute: false,
                                negate: false,
                            },
                            0,
                            251,
                        );
                    } else {
                        self.extract_half(b, lane, 251);
                    }
                    let target = if lane == 0 { 252u32 } else { 250u32 };
                    self.emit(
                        0x5c60_0000_0000_0000u64
                            | self.predicate
                            | (target as u64)
                            | (250u64 << 8)
                            | (251u64 << 20)
                            | ((insn.bits(87, 3) as u64) << 39)
                            | ((insn.bits(90, 1) as u64) << 42),
                    );
                    self.emit(
                        0x5ca8_0000_0000_0000u64
                            | self.predicate
                            | (target as u64)
                            | (1u64 << 8)
                            | (2u64 << 10)
                            | ((target as u64) << 20),
                    );
                }
                self.emit(
                    self.base(0x5c18_0000_0000_0000u64)
                        | (250u64 << 8)
                        | (252u64 << 20)
                        | (16u64 << 39),
                );
                InsnFlow::Break
            }
            0xc24 | 0xe24 => {
                // IMAD low word with uniform multiplier or addend.
                let negate_c = opcode == 0xe24 && insn.bits(63, 1) != 0;
                if (insn.words[2] & !0x0800_02ffu32) != 0x078e_0000
                    || (insn.words[1] & !(0xffu32 | if negate_c { 0x8000_0000 } else { 0 })) != 0
                {
                    return InsnFlow::Fail(index, "native uniform-addend multiply mode");
                }
                let a = self.operand(0, false);
                let b = self.operand(1, false);
                let mut c = self.operand(2, false);
                if negate_c {
                    self.emit(
                        0x5c10_0000_0000_0000u64
                            | self.predicate
                            | 252
                            | (255u64 << 8)
                            | ((c as u64) << 20)
                            | (1u64 << 48),
                    );
                    c = 252;
                }
                self.multiply_low(a, b, c, false, u32::MAX);
                InsnFlow::Break
            }
            0x224 => {
                // IMAD register / zero-product move
                if insn.bits(24, 8) == 255
                    && insn.words[1] == 255
                    && insn.bits(75, 1) != 0
                    && (insn.words[2] & !0xaffu32) == 0x078e_0000
                {
                    self.emit(
                        self.base(0x5c10_0000_0000_0000u64)
                            | (255u64 << 8)
                            | ((insn.bits(64, 8) as u64) << 20)
                            | (1u64 << 48),
                    );
                    return InsnFlow::Break;
                }
                if insn.bits(24, 8) == 255
                    && insn.words[1] == 255
                    && (insn.words[2] & !0xffu32) == 0x078e_0000
                {
                    self.emit(
                        self.base(0x5c98_0000_0000_0000u64)
                            | (15u64 << 39)
                            | ((insn.bits(64, 8) as u64) << 20),
                    );
                    return InsnFlow::Break;
                }
                if insn.bits(24, 8) == 255
                    && insn.words[1] == 255
                    && insn.bits(74, 1) != 0
                    && (insn.words[2] & !0x0380_06ffu32) == 0x000e_0000
                    && insn.bits(64, 8) < 250
                {
                    let carry_in = insn.bits(87, 3);
                    let uniform_carry = self.rewritten_uniform && carry_in != 7;
                    if uniform_carry && carry_in > 1 {
                        return InsnFlow::Fail(index, "native integer carry mode");
                    }
                    let source = if uniform_carry { 6 - carry_in } else { carry_in };
                    let mask = 1u32 << source;
                    self.mov_imm(250, 1);
                    if uniform_carry {
                        self.emit(
                            0x38e8_0000_0007_0000u64 | 253 | (255u64 << 8) | ((mask as u64) << 20),
                        );
                        self.emit(
                            0x38f0_0000_0007_0000u64 | (239u64 << 8) | ((mask as u64) << 20),
                        );
                    }
                    self.emit(
                        0x5ca0_0000_0000_0000u64
                            | self.predicate
                            | 250
                            | (250u64 << 8)
                            | (255u64 << 20)
                            | ((source as u64) << 39)
                            | ((insn.bits(90, 1) as u64) << 42),
                    );
                    if uniform_carry {
                        self.emit(
                            0x38f0_0000_0007_0000u64 | (253u64 << 8) | ((mask as u64) << 20),
                        );
                    }
                    self.emit(
                        self.base(0x5c10_0000_0000_0000u64)
                            | ((insn.bits(64, 8) as u64) << 8)
                            | (250u64 << 20),
                    );
                    return InsnFlow::Break;
                }
                if insn.bits(24, 8) == 255
                    && insn.bits(32, 8) == 255
                    && (insn.words[1] & !0x8000_00ffu32) == 0
                    && (insn.words[2] & !0xbffu32) == 0x078e_0000
                {
                    self.emit(
                        0x5c10_0000_0000_0000u64
                            | self.predicate
                            | self.dest
                            | (255u64 << 8)
                            | ((insn.bits(64, 8) as u64) << 20)
                            | ((insn.bits(75, 1) as u64) << 48),
                    );
                    return InsnFlow::Break;
                }
                if (insn.words[2] & !0xaffu32) != 0x078e_0000 || (insn.words[1] & !0xffu32) != 0 {
                    return InsnFlow::Fail(index, "native integer register multiply mode");
                }
                let mut c = insn.bits(64, 8);
                if insn.bits(75, 1) != 0 && c != 255 {
                    self.emit(
                        0x5c10_0000_0000_0000u64
                            | self.predicate
                            | 252
                            | (255u64 << 8)
                            | ((c as u64) << 20)
                            | (1u64 << 48),
                    );
                    c = 252;
                }
                self.multiply_low(insn.bits(24, 8), insn.bits(32, 8), c, false, u32::MAX);
                InsnFlow::Break
            }
            0x2a5 | 0x8a5 => {
                // UIMAD.WIDE.U32
                let a = self.uniform_register(insn.bits(24, 8));
                let b = if opcode == 0x2a5 {
                    self.uniform_register(insn.bits(32, 8))
                } else {
                    248u32
                };
                let c = insn.bits(64, 8);
                let c_low = self.uniform_register(c);
                let c_high = if c == 63 {
                    255u32
                } else {
                    self.uniform_register(c + 1)
                };
                let d_low = self.uniform_register(insn.bits(16, 8));
                let d_high = self.uniform_register(insn.bits(16, 8) + 1);
                if self.native_predicate != 7
                    || (opcode == 0x2a5 && (insn.words[1] & !0xffu32) != 0)
                    || (insn.words[2] & !0xffu32) != 0x0f8e_0000
                    || (insn.bits(16, 8) & 1) != 0
                    || (c != 63 && (c & 1) != 0)
                    || a == u32::MAX
                    || b == u32::MAX
                    || c_low == u32::MAX
                    || c_high == u32::MAX
                    || d_low == u32::MAX
                    || d_high == u32::MAX
                    || d_low == 255
                {
                    return InsnFlow::Fail(index, "native uniform wide multiply mode");
                }
                if opcode == 0x8a5 {
                    self.mov_imm(248, insn.words[1]);
                }
                self.xmad(250, a, b, 255, false, false, 0, false);
                self.xmad(251, a, b, 250, true, false, 2, false);
                self.xmad(250, a, b, 251, false, true, 1, false);
                self.xmad(252, a, b, 251, true, true, 2, false);
                self.emit(0x3828_0000_0007_0000u64 | 250 | (250u64 << 8) | (16u64 << 20));
                self.emit(0x5c10_0000_0007_0000u64 | 253 | (250u64 << 8) | (252u64 << 20));
                self.xmad(250, a, b, 255, false, false, 0, false);
                self.xmad(251, a, b, 255, true, false, 0, false);
                self.xmad(251, a, b, 251, false, true, 0, false);
                self.emit(
                    0x5c18_0000_0007_0000u64 | 250 | (251u64 << 8) | (250u64 << 20) | (16u64 << 39),
                );
                self.emit(
                    0x5c10_0000_0007_0000u64
                        | 250
                        | (250u64 << 8)
                        | ((c_low as u64) << 20)
                        | (1u64 << 47),
                );
                self.emit(
                    0x5c10_0000_0007_0000u64
                        | (d_high as u64)
                        | (253u64 << 8)
                        | ((c_high as u64) << 20)
                        | (1u64 << 43),
                );
                self.emit(
                    0x5c10_0000_0007_0000u64 | (d_low as u64) | (250u64 << 8) | (255u64 << 20),
                );
                InsnFlow::Break
            }
            0x227 | 0xa27 | 0x827 => {
                // IMAD.HI
                if (insn.words[2] & !0x2ffu32) != 0x078e_0000
                    || self.dest >= 246
                    || (opcode == 0x227 && (insn.words[1] & !0xffu32) != 0)
                    || (opcode == 0xa27 && (!self.valid_cbuf() || insn.bits(59, 5) != 0))
                {
                    return InsnFlow::Fail(index, "native high multiply mode");
                }
                let a = insn.bits(24, 8);
                let b = if opcode == 0x227 {
                    insn.bits(32, 8)
                } else {
                    248u32
                };
                if opcode == 0x827 {
                    self.mov_imm(b, insn.words[1]);
                }
                if opcode == 0xa27 {
                    let cb = self.cbuf();
                    self.emit(
                        0x4c98_0000_0000_0000u64
                            | self.predicate
                            | (b as u64)
                            | (15u64 << 39)
                            | cb,
                    );
                }
                self.multiply_high(a, b, insn.bits(73, 1) != 0);
                self.emit(
                    self.base(0x5c10_0000_0000_0000u64)
                        | (249u64 << 8)
                        | ((insn.bits(64, 8) as u64) << 20),
                );
                InsnFlow::Break
            }
            0xa24 => {
                // IMAD, constant-buffer multiplier
                if (insn.words[2] & !0x2ffu32) != 0x078e_0000
                    || !self.valid_cbuf()
                    || insn.bits(62, 2) != 0
                {
                    return InsnFlow::Fail(index, "native integer constant-buffer multiply mode");
                }
                let cb = self.cbuf();
                self.emit(
                    0x4c98_0000_0000_0000u64 | self.predicate | 252 | (15u64 << 39) | cb,
                );
                self.multiply_low(insn.bits(24, 8), 252, insn.bits(64, 8), false, u32::MAX);
                InsnFlow::Break
            }
            0x424 | 0x624 => {
                // IMAD.MOV.U32: zero product plus immediate/cbuf
                if opcode == 0x624
                    && insn.bits(24, 8) == 255
                    && (insn.words[2] & !0x0780_0000u32) == 0x000e_06ff
                {
                    let source = self.operand(2, false);
                    self.mov_imm(250, 1);
                    self.emit(
                        0x5ca0_0000_0000_0000u64
                            | self.predicate
                            | 250
                            | (250u64 << 8)
                            | (255u64 << 20)
                            | ((insn.bits(87, 3) as u64) << 39)
                            | ((insn.bits(90, 1) as u64) << 42),
                    );
                    self.emit(
                        self.base(0x5c10_0000_0000_0000u64)
                            | ((source as u64) << 8)
                            | (250u64 << 20),
                    );
                    return InsnFlow::Break;
                }
                if insn.bits(24, 8) != 255
                    || insn.bits(64, 8) != 255
                    || insn.words[2] != 0x078e_00ff
                {
                    let negate_c = opcode == 0x624 && insn.bits(63, 1) != 0;
                    if (insn.words[2] & !0x2ffu32) != 0x078e_0000
                        || (opcode == 0x624 && insn.bits(62, 1) != 0)
                    {
                        return InsnFlow::Fail(index, "native multiply wide addend mode");
                    }
                    let a = self.operand(0, false);
                    let b = self.operand(1, false);
                    let mut c = self.operand(2, false);
                    if negate_c {
                        self.emit(
                            0x5c10_0000_0000_0000u64
                                | self.predicate
                                | 252
                                | (255u64 << 8)
                                | ((c as u64) << 20)
                                | (1u64 << 48),
                        );
                        c = 252;
                    }
                    self.multiply_low(a, b, c, false, u32::MAX);
                    return InsnFlow::Break;
                }
                if opcode == 0x624 {
                    if !self.valid_cbuf() || insn.bits(62, 2) != 0 {
                        return InsnFlow::Fail(index, "native integer move constant buffer");
                    }
                    let cb = self.cbuf();
                    self.emit(self.base(0x4c98_0000_0000_0000u64) | (15u64 << 39) | cb);
                } else {
                    self.emit(
                        self.base(0x0100_0000_0000_0000u64)
                            | (15u64 << 12)
                            | ((insn.words[1] as u64) << 20),
                    );
                }
                InsnFlow::Break
            }
            0x824 => {
                // IMAD immediate
                let negate_c = insn.bits(75, 1) != 0;
                if insn.bits(74, 1) != 0 {
                    if (insn.words[2] & !0x0780_0effu32) != 0x000e_0000
                        || (negate_c && insn.words[1] != 1)
                    {
                        return InsnFlow::Fail(index, "native extended immediate multiply mode");
                    }
                    let a = insn.bits(24, 8);
                    let mut c = insn.bits(64, 8);
                    if negate_c {
                        self.mov_imm(251, u32::MAX);
                        self.emit(
                            0x5c40_0000_0000_0000u64
                                | self.predicate
                                | 251
                                | (251u64 << 8)
                                | ((c as u64) << 20)
                                | (2u64 << 41)
                                | (7u64 << 48),
                        );
                        c = 251;
                    }
                    self.carry_value(insn.bits(87, 3), insn.bits(90, 1));
                    if insn.words[1] == 1 {
                        self.emit(
                            self.base(0x5c10_0000_0000_0000u64)
                                | ((a as u64) << 8)
                                | ((c as u64) << 20),
                        );
                    } else {
                        self.multiply_low(a, insn.words[1], c, true, u32::MAX);
                    }
                    self.emit(
                        self.base(0x5c10_0000_0000_0000u64) | (self.dest << 8) | (253u64 << 20),
                    );
                    return InsnFlow::Break;
                }
                if insn.words[1] == 1 && (insn.words[2] & 0xffff_f700) == 0x078e_0200 {
                    self.emit(
                        self.base(0x5c10_0000_0000_0000u64)
                            | ((insn.bits(24, 8) as u64) << 8)
                            | ((insn.bits(64, 8) as u64) << 20)
                            | ((negate_c as u64) << 48),
                    );
                    return InsnFlow::Break;
                }
                let multiplier = insn.words[1];
                if insn.bits(64, 8) == 255
                    && !negate_c
                    && multiplier > 1
                    && (multiplier & (multiplier - 1)) == 0
                    && (insn.words[2] & !0x2ffu32) == 0x078e_0000
                {
                    let shift = multiplier.trailing_zeros();
                    self.emit(
                        self.base(0x3848_0000_0000_0000u64)
                            | ((insn.bits(24, 8) as u64) << 8)
                            | ((shift as u64) << 20),
                    );
                    return InsnFlow::Break;
                }
                if insn.words[1] != 48 || insn.words[2] != 0x078e_02ff {
                    if (insn.words[2] & !0xaffu32) != 0x078e_0000 {
                        return InsnFlow::Fail(index, "native integer multiply mode");
                    }
                    let mut c = insn.bits(64, 8);
                    if negate_c && c != 255 {
                        self.emit(
                            0x5c10_0000_0000_0000u64
                                | self.predicate
                                | 252
                                | (255u64 << 8)
                                | ((c as u64) << 20)
                                | (1u64 << 48),
                        );
                        c = 252;
                    }
                    self.multiply_low(insn.bits(24, 8), insn.words[1], c, true, u32::MAX);
                    return InsnFlow::Break;
                }
                let source = insn.bits(24, 8) as u64;
                self.emit(
                    0x5c18_0000_0000_0000u64
                        | self.predicate
                        | 250
                        | (source << 8)
                        | (source << 20)
                        | (1u64 << 39),
                );
                self.emit(
                    self.base(0x3848_0000_0000_0000u64) | (250u64 << 8) | (4u64 << 20),
                );
                InsnFlow::Break
            }
            0x806 => {
                // VOTE
                if insn.words[1] != 0
                    || insn.bits(72, 2) > 2
                    || (insn.words[2] & !0x078e_0300u32) != 0
                {
                    return InsnFlow::Fail(index, "native vote mode");
                }
                self.emit(
                    self.base(0x50d8_0000_0000_0000u64)
                        | ((insn.bits(87, 4) as u64) << 39)
                        | ((insn.bits(81, 3) as u64) << 45)
                        | ((insn.bits(72, 2) as u64) << 48),
                );
                InsnFlow::Break
            }
            0x886 => {
                // VOTEU ballot and independent uniform predicate output.
                let output = insn.bits(81, 3);
                let target = insn.bits(16, 8);
                let mapped_target = self.uniform_register(target);
                let mode = insn.bits(72, 2);
                if mapped_target == u32::MAX
                    || insn.bits(24, 8) != 0
                    || insn.words[1] != 0
                    || (insn.words[2] & !0x078e_0300u32) != 0
                    || mode > 2
                {
                    return InsnFlow::Fail(index, "native uniform vote mode");
                }
                if self.native_predicate == 15 {
                    return InsnFlow::Break;
                }
                let temporary = if output == 7 { 7u32 } else { 6 - output };
                let mask = 1u32 << temporary;
                if self.native_predicate == 7 {
                    if output != 7 {
                        self.emit(
                            0x38e8_0000_0007_0000u64 | 253 | (255u64 << 8) | ((mask as u64) << 20),
                        );
                    }
                    self.emit(
                        0x50d8_0000_0007_0000u64
                            | (mapped_target as u64)
                            | ((insn.bits(87, 4) as u64) << 39)
                            | ((temporary as u64) << 45)
                            | ((mode as u64) << 48),
                    );
                    if output != 7 {
                        self.emit(
                            0x38e8_0000_0007_0000u64 | 239 | (239u64 << 8) | ((mask as u64) << 20),
                        );
                        self.emit(
                            0x38f0_0000_0007_0000u64 | (253u64 << 8) | ((mask as u64) << 20),
                        );
                    }
                    return InsnFlow::Break;
                }
                // Predicated @Pg VOTEU: only lanes with Pg true participate; uniform outputs (URd, UPd)
                // are updated warp-uniformly only when at least one active lane satisfies Pg.
                let src_pred = insn.bits(87, 4);
                let any_pred = if temporary == 6 { 5u32 } else { 6u32 };
                self.emit(0x38e8_0000_0007_0000u64 | 253 | (255u64 << 8) | (0x7fu64 << 20));
                self.emit(
                    0x50d8_0000_0007_0000u64
                        | 250
                        | ((self.native_predicate as u64) << 39)
                        | (7u64 << 45)
                        | (1u64 << 48),
                );
                self.emit(
                    0x5090_0000_0007_0000u64
                        | (6u64 << 3)
                        | 7
                        | ((self.native_predicate as u64) << 12)
                        | ((src_pred as u64) << 29)
                        | (7u64 << 39),
                );
                self.emit(
                    0x50d8_0000_0007_0000u64 | 251 | (6u64 << 39) | (7u64 << 45) | (1u64 << 48),
                );
                self.emit(
                    0x5b60_0000_0007_0000u64
                        | 7
                        | ((any_pred as u64) << 3)
                        | (250u64 << 8)
                        | (255u64 << 20)
                        | (7u64 << 39)
                        | (5u64 << 49),
                );
                if mapped_target != 255 {
                    self.emit(
                        0x5ca0_0000_0007_0000u64
                            | (mapped_target as u64)
                            | (251u64 << 8)
                            | ((mapped_target as u64) << 20)
                            | ((any_pred as u64) << 39),
                    );
                }
                if output != 7 {
                    if mode == 1 {
                        self.emit(
                            0x5b60_0000_0007_0000u64
                                | 7
                                | ((temporary as u64) << 3)
                                | (251u64 << 8)
                                | (255u64 << 20)
                                | (7u64 << 39)
                                | (5u64 << 49),
                        );
                    } else if mode == 0 {
                        self.emit(
                            0x5b60_0000_0007_0000u64
                                | 7
                                | ((temporary as u64) << 3)
                                | (251u64 << 8)
                                | (250u64 << 20)
                                | (7u64 << 39)
                                | (2u64 << 49),
                        );
                    } else {
                        let eq_tmp = if temporary != 4 && any_pred != 4 {
                            4u32
                        } else if temporary != 5 && any_pred != 5 {
                            5u32
                        } else {
                            6u32
                        };
                        self.emit(
                            0x5b60_0000_0007_0000u64
                                | 7
                                | ((eq_tmp as u64) << 3)
                                | (251u64 << 8)
                                | (255u64 << 20)
                                | (7u64 << 39)
                                | (2u64 << 49),
                        );
                        self.emit(
                            0x5b60_0000_0007_0000u64
                                | 7
                                | ((temporary as u64) << 3)
                                | (251u64 << 8)
                                | (250u64 << 20)
                                | ((eq_tmp as u64) << 39)
                                | (1u64 << 45)
                                | (2u64 << 49),
                        );
                    }
                    self.emit(
                        0x38e8_0000_0000_0000u64
                            | ((any_pred as u64) << 16)
                            | 239
                            | (239u64 << 8)
                            | ((mask as u64) << 20),
                    );
                }
                self.emit(0x38f0_0000_0007_0000u64 | (253u64 << 8) | (0x7fu64 << 20));
                InsnFlow::Break
            }
            0x3c2 => {
                // R2UR
                let target = self.uniform_register(self.dest as u32);
                if target == u32::MAX
                    || target == 255
                    || insn.words[1] != 0
                    || insn.words[2] != 0x000e_0000
                {
                    return InsnFlow::Fail(index, "native register-to-uniform mode");
                }
                self.save_predicate(1u32 << 6);
                self.emit(
                    0x50d8_0000_0007_0000u64
                        | 250
                        | ((self.native_predicate as u64) << 39)
                        | (6u64 << 45)
                        | (1u64 << 48),
                );
                self.emit(
                    0x5c10_0000_0007_0000u64 | 251 | (250u64 << 8) | (255u64 << 20) | (1u64 << 49),
                );
                self.emit(
                    0x5c40_0000_0007_0000u64 | 250 | (250u64 << 8) | (251u64 << 20) | (7u64 << 48),
                );
                self.emit(0x5c30_0000_0007_0000u64 | 250 | (250u64 << 20));
                self.emit(
                    0xef10_0000_0007_0000u64
                        | 251
                        | ((insn.bits(24, 8) as u64) << 8)
                        | (250u64 << 20)
                        | (1u64 << 29)
                        | (31u64 << 34)
                        | (7u64 << 48),
                );
                self.emit(
                    0x5ca0_0000_0007_0000u64
                        | (target as u64)
                        | (251u64 << 8)
                        | ((target as u64) << 20)
                        | (6u64 << 39),
                );
                self.restore_predicate(1u32 << 6);
                InsnFlow::Break
            }
            0x81c => {
                // PLOP3.LUT
                let target = insn.bits(81, 3);
                let target2 = insn.bits(84, 3);
                let lut = insn.bits(64, 3) | (insn.bits(72, 5) << 3);
                let lut2 = insn.bits(16, 8);
                if (target == 7 && target2 == 7)
                    || (target2 == 7 && lut2 != 0)
                    || target == target2
                    || insn.words[1] != 0
                {
                    return InsnFlow::Fail(index, "native predicate LUT mode");
                }
                if target2 != 7 {
                    let guard = self.native_predicate & 7;
                    let second_first = target == guard;
                    let first_dst = if second_first { target2 } else { target };
                    let first_lut = if second_first { lut2 } else { lut };
                    let second_dst = if second_first { target } else { target2 };
                    let second_lut = if second_first { lut } else { lut2 };
                    let uc = insn.bits(67, 1) != 0;
                    let c_in = insn.bits(68, 4);
                    let flip_c = |t: u32| -> u32 { ((t & 0x55) << 1) | ((t & 0xaa) >> 1) };
                    self.predicate_lut(
                        first_lut,
                        insn.bits(87, 4),
                        insn.bits(77, 4),
                        c_in,
                        first_dst,
                        uc,
                    );
                    if second_dst != 7 {
                        let eff_lut2 = if uc && (c_in & 8) != 0 {
                            flip_c(second_lut)
                        } else {
                            second_lut
                        };
                        self.emit(
                            0x5be0_0000_0000_0000u64
                                | self.predicate
                                | 255
                                | (250u64 << 8)
                                | (251u64 << 20)
                                | ((eff_lut2 as u64) << 28)
                                | (3u64 << 36)
                                | (252u64 << 39)
                                | ((second_dst as u64) << 48),
                        );
                    }
                    return InsnFlow::Break;
                }
                if insn.bits(67, 1) == 0 && (lut == 0xfe || lut == 0xa8) {
                    self.emit(
                        0x5090_0000_0000_0000u64
                            | self.predicate
                            | ((target as u64) << 3)
                            | 7
                            | ((insn.bits(87, 4) as u64) << 12)
                            | (1u64 << 24)
                            | ((insn.bits(77, 4) as u64) << 29)
                            | ((insn.bits(68, 4) as u64) << 39)
                            | (((lut == 0xfe) as u64) << 45),
                    );
                    return InsnFlow::Break;
                }
                if insn.bits(67, 1) == 0
                    && (lut == 0x80 || (lut == 8 && insn.bits(68, 4) == 7 && insn.bits(77, 4) == 7))
                {
                    let a_pred = insn.bits(87, 4) ^ if lut == 8 { 8u32 } else { 0u32 };
                    self.emit(
                        0x5090_0000_0000_0000u64
                            | self.predicate
                            | ((target as u64) << 3)
                            | 7
                            | ((a_pred as u64) << 12)
                            | ((insn.bits(77, 4) as u64) << 29)
                            | ((insn.bits(68, 4) as u64) << 39),
                    );
                    return InsnFlow::Break;
                }
                self.predicate_lut(
                    lut,
                    insn.bits(87, 4),
                    insn.bits(77, 4),
                    insn.bits(68, 4),
                    target,
                    insn.bits(67, 1) != 0,
                );
                InsnFlow::Break
            }
            0x89c => {
                // UPLOP3.LUT
                let target = insn.bits(81, 3);
                let lut = insn.bits(64, 3) | (insn.bits(72, 5) << 3);
                if insn.bits(84, 3) != 7
                    || insn.bits(67, 1) != 0
                    || insn.bits(16, 8) != 0
                    || insn.words[1] != 0
                {
                    return InsnFlow::Fail(index, "native uniform predicate LUT mode");
                }
                if target == 7 {
                    return InsnFlow::Break;
                }
                let slot = |op: u32| -> u32 {
                    if (op & 7) == 7 {
                        op
                    } else {
                        (op & 8) | (6 - (op & 7))
                    }
                };
                self.predicate = (slot(self.native_predicate) as u64) << 16;
                self.emit(0x38e8_0000_0007_0000u64 | 254 | (255u64 << 8) | (0x7fu64 << 20));
                self.emit(0x38f0_0000_0007_0000u64 | (239u64 << 8) | (0x7fu64 << 20));
                self.predicate_lut(
                    lut,
                    slot(insn.bits(87, 4)),
                    slot(insn.bits(77, 4)),
                    slot(insn.bits(68, 4)),
                    6 - target,
                    false,
                );
                self.emit(
                    0x38e8_0000_0007_0000u64
                        | 239
                        | (239u64 << 8)
                        | (((1u32 << (6 - target)) as u64) << 20),
                );
                self.emit(0x38f0_0000_0007_0000u64 | (254u64 << 8) | (0x7fu64 << 20));
                InsnFlow::Break
            }
            0x883 => {
                // UP2UR
                let target = self.uniform_register(insn.bits(16, 8));
                let mask = insn.words[1];
                if target == u32::MAX
                    || insn.bits(24, 8) != 63
                    || self.native_predicate != 7
                    || insn.words[2] != 0x0800_0000
                    || mask > 0x7f
                {
                    return InsnFlow::Fail(index, "native uniform predicate move mode");
                }
                if target == 255 {
                    return InsnFlow::Break;
                }
                self.mov_imm(target, 0);
                for k in 0..7u32 {
                    if ((mask >> k) & 1) == 0 {
                        continue;
                    }
                    self.emit(
                        0x3800_0000_0007_0000u64
                            | 250
                            | (239u64 << 8)
                            | ((((6 - k) | (1u32 << 8)) as u64) << 20),
                    );
                    self.emit(
                        0x36f0_0000_0007_0000u64
                            | (target as u64)
                            | (250u64 << 8)
                            | (((k | (1u32 << 8)) as u64) << 20)
                            | ((target as u64) << 39),
                    );
                }
                InsnFlow::Break
            }
            0x882 => {
                // UMOV immediate
                let target = self.uniform_register(self.dest as u32);
                if target == u32::MAX || insn.words[2] != 0 {
                    return InsnFlow::Fail(index, "native uniform immediate move mode");
                }
                if target != 255 {
                    self.mov_imm(target, insn.words[1]);
                }
                InsnFlow::Break
            }
            0xc82 => {
                // UMOV UR, UR
                let source = if insn.words[1] < 64 {
                    self.uniform_register(insn.words[1])
                } else {
                    u32::MAX
                };
                let target = self.uniform_register(self.dest as u32);
                if target == u32::MAX || source == u32::MAX || insn.words[2] != 0x0800_0000 {
                    return InsnFlow::Fail(index, "native uniform move mode");
                }
                if target != 255 {
                    self.copy_reg(target, source);
                }
                InsnFlow::Break
            }
            0x899 => {
                // USHF immediate (unguarded)
                let low = insn.bits(24, 8);
                let high = insn.bits(64, 8);
                let dst_reg = self.uniform_register(insn.bits(16, 8));
                let low_reg = self.uniform_register(low);
                let high_reg = self.uniform_register(high);
                let dst_ok = dst_reg != u32::MAX && dst_reg != 255;
                let low_ok = low_reg != u32::MAX && low_reg != 255;
                let high_ok = high_reg != u32::MAX && high_reg != 255;
                if insn.words[2] == (0x0801_1400 | high)
                    && low == 63
                    && high_ok
                    && dst_ok
                    && self.native_predicate == 7
                    && insn.words[1] <= 32
                {
                    self.emit(
                        0x3828_0000_0000_0000u64
                            | self.predicate
                            | (dst_reg as u64)
                            | ((high_reg as u64) << 8)
                            | ((insn.words[1] as u64) << 20)
                            | (1u64 << 48),
                    );
                    return InsnFlow::Break;
                }
                let right_low = insn.words[2] == 0x0800_163f && low_ok;
                let right_high = insn.words[2] == (0x0801_1600 | high) && low == 63 && high_ok;
                if (right_low || right_high)
                    && dst_ok
                    && self.native_predicate == 7
                    && insn.words[1] <= 32
                {
                    let src = if right_high { high_reg } else { low_reg };
                    self.emit(
                        0x3828_0000_0000_0000u64
                            | self.predicate
                            | (dst_reg as u64)
                            | ((src as u64) << 8)
                            | ((insn.words[1] as u64) << 20),
                    );
                    return InsnFlow::Break;
                }
                if insn.words[2] == (0x0801_0600 | high)
                    && low_ok
                    && high_ok
                    && dst_ok
                    && self.native_predicate == 7
                    && insn.words[1] <= 32
                {
                    self.emit(
                        0x36f8_0000_0000_0000u64
                            | self.predicate
                            | (dst_reg as u64)
                            | ((low_reg as u64) << 8)
                            | ((high_reg as u64) << 39)
                            | ((insn.words[1] as u64) << 20),
                    );
                    return InsnFlow::Break;
                }
                let high_result = insn.words[2] == (0x0801_0600 | high) && low == 63 && high_ok;
                let low_result = insn.words[2] == 0x0800_063f && low_ok;
                if !dst_ok
                    || self.native_predicate != 7
                    || insn.words[1] > 32
                    || (!high_result && !low_result)
                {
                    return InsnFlow::Fail(index, "native uniform shift mode");
                }
                let src = if high_result { high_reg } else { low_reg };
                self.emit(
                    0x3848_0000_0000_0000u64
                        | self.predicate
                        | (dst_reg as u64)
                        | ((src as u64) << 8)
                        | ((insn.words[1] as u64) << 20),
                );
                InsnFlow::Break
            }
            0xf89 => {
                // SHFL imm lane & imm mask
                let lane = insn.bits(53, 5);
                let mask = insn.bits(40, 13);
                let mode = insn.bits(58, 2);
                if insn.words[2] != 0x000e_0000
                    || insn.bits(32, 8) != 0
                    || insn.bits(60, 4) != 0
                {
                    return InsnFlow::Fail(index, "native immediate shuffle mode");
                }
                self.emit(
                    self.base(0xef10_0000_0000_0000u64)
                        | ((insn.bits(24, 8) as u64) << 8)
                        | ((lane as u64) << 20)
                        | (1u64 << 28)
                        | (1u64 << 29)
                        | ((mode as u64) << 30)
                        | ((mask as u64) << 34)
                        | (7u64 << 48),
                );
                InsnFlow::Break
            }
            0x822 => {
                // FSWZADD
                let swizzle = insn.words[1];
                if swizzle > 0xff || insn.words[2] > 255 {
                    return InsnFlow::Fail(index, "native swizzled add mode");
                }
                let maxwell = ((swizzle & 0x55) << 1) | ((swizzle & 0xaa) >> 1);
                self.emit(
                    self.base(0x50f8_0000_0000_0000u64)
                        | ((insn.bits(24, 8) as u64) << 8)
                        | ((insn.bits(64, 8) as u64) << 20)
                        | ((maxwell as u64) << 28),
                );
                InsnFlow::Break
            }
            0x989 => {
                // SHFL imm lane & reg mask
                if (insn.words[1] & 0xf01f_ffff) != 0 || (insn.words[2] & !0x000e_00ffu32) != 0 {
                    return InsnFlow::Fail(index, "native register-mask shuffle mode");
                }
                self.emit(
                    self.base(0xef10_0000_0000_0000u64)
                        | ((insn.bits(24, 8) as u64) << 8)
                        | ((insn.bits(53, 5) as u64) << 20)
                        | (1u64 << 28)
                        | ((insn.bits(58, 2) as u64) << 30)
                        | ((insn.bits(64, 8) as u64) << 39)
                        | ((insn.bits(81, 3) as u64) << 48),
                );
                InsnFlow::Break
            }
            0x589 => {
                // SHFL reg lane & imm mask
                if (insn.words[2] & !0x000e_0000u32) != 0
                    || insn.bits(53, 5) != 0
                    || insn.bits(60, 4) != 0
                {
                    return InsnFlow::Fail(index, "native shuffle mode");
                }
                self.emit(
                    0xef10_0000_0000_0000u64
                        | self.predicate
                        | self.dest
                        | ((insn.bits(24, 8) as u64) << 8)
                        | ((insn.bits(32, 8) as u64) << 20)
                        | (1u64 << 29)
                        | ((insn.bits(58, 2) as u64) << 30)
                        | ((insn.bits(40, 13) as u64) << 34)
                        | ((insn.bits(81, 3) as u64) << 48),
                );
                InsnFlow::Break
            }
            0x2bd => {
                // UFLO.U32
                let td = self.uniform_register(self.dest as u32);
                let ts = self.uniform_register(insn.words[1]);
                if td == u32::MAX
                    || td == 255
                    || ts == u32::MAX
                    || (insn.words[2] & !0x400u32) != 0x080e_0000
                    || self.native_predicate != 7
                {
                    return InsnFlow::Fail(index, "native uniform leading bit mode");
                }
                self.emit(
                    0x5c30_0000_0000_0000u64
                        | self.predicate
                        | (td as u64)
                        | ((ts as u64) << 20)
                        | ((insn.bits(74, 1) as u64) << 41),
                );
                InsnFlow::Break
            }
            0x2be => {
                // UBREV
                let td = self.uniform_register(self.dest as u32);
                let ts = self.uniform_register(insn.words[1]);
                if td == u32::MAX
                    || td == 255
                    || ts == u32::MAX
                    || insn.words[2] != 0x0800_0000
                    || self.native_predicate != 7
                {
                    return InsnFlow::Fail(index, "native uniform bit reverse mode");
                }
                self.emit(
                    0x3828_0000_0000_0000u64
                        | self.predicate
                        | (td as u64)
                        | ((ts as u64) << 8)
                        | (1u64 << 39)
                        | (1u64 << 40),
                );
                InsnFlow::Break
            }
            0x2bf => {
                // UPOPC
                let td = self.uniform_register(self.dest as u32);
                let ts = self.uniform_register(insn.words[1]);
                if td == u32::MAX
                    || td == 255
                    || ts == u32::MAX
                    || insn.words[2] != 0x0800_0000
                    || self.native_predicate != 7
                {
                    return InsnFlow::Fail(index, "native uniform population count mode");
                }
                self.emit(
                    0x5c08_0000_0000_0000u64
                        | self.predicate
                        | (td as u64)
                        | ((ts as u64) << 20),
                );
                InsnFlow::Break
            }
            0x3a1 => {
                // MATCH.ALL
                let source = insn.bits(24, 8);
                let target = insn.bits(81, 3);
                let words = if insn.bits(73, 1) != 0 { 2u32 } else { 1u32 };
                if self.dest != 255
                    || source >= 256 - words
                    || (words == 2 && (source & 1) != 0)
                    || target >= 6
                    || self.native_predicate != 7
                    || insn.words[1] != 0
                    || (insn.words[2] & !0xe_0200u32) != 0
                {
                    return InsnFlow::Fail(index, "native warp match mode");
                }
                self.save_predicate(1u32 << 6);
                self.emit(
                    0x50d8_0000_0007_0000u64
                        | 250
                        | (7u64 << 39)
                        | (7u64 << 45)
                        | (1u64 << 48),
                );
                self.emit(
                    0x5c10_0000_0007_0000u64 | 251 | (250u64 << 8) | (255u64 << 20) | (1u64 << 49),
                );
                self.emit(
                    0x5c40_0000_0007_0000u64 | 250 | (250u64 << 8) | (251u64 << 20) | (7u64 << 48),
                );
                self.emit(0x5c30_0000_0007_0000u64 | 250 | (250u64 << 20));
                for word in 0..words {
                    self.emit(
                        0xef10_0000_0007_0000u64
                            | ((251 + word) as u64)
                            | (((source + word) as u64) << 8)
                            | (250u64 << 20)
                            | (1u64 << 29)
                            | (31u64 << 34)
                            | (7u64 << 48),
                    );
                }
                self.emit(
                    0x5b60_0000_0007_0000u64
                        | 7
                        | (6u64 << 3)
                        | ((source as u64) << 8)
                        | (251u64 << 20)
                        | (7u64 << 39)
                        | (2u64 << 49),
                );
                if words == 2 {
                    self.emit(
                        0x5b60_0000_0007_0000u64
                            | 7
                            | (6u64 << 3)
                            | (((source + 1) as u64) << 8)
                            | (252u64 << 20)
                            | (6u64 << 39)
                            | (2u64 << 49),
                    );
                }
                self.emit(
                    0x50d8_0000_0007_0000u64 | 255 | (6u64 << 39) | ((target as u64) << 45),
                );
                self.restore_predicate(1u32 << 6);
                InsnFlow::Break
            }
            0x3c4 => {
                // REDUX.SUM, .MAX.{U32,S32}, .MIN.{U32,S32}, .OR, .AND, or .XOR
                let source = insn.bits(24, 8);
                let target = self.uniform_register(self.dest as u32);
                let is_signed = insn.bits(73, 1) != 0;
                let mode = insn.words[2] & !0x200u32;
                let maximum = mode == 0x14000;
                let minimum = mode == 0x10000;
                let bitwise_and = insn.words[2] == 0x0000;
                let bitwise_or = insn.words[2] == 0x4000;
                let bitwise_xor = insn.words[2] == 0x8000;
                let sum = insn.words[2] == 0xc000;
                let supported = if self.options.native_redux {
                    sum || maximum || minimum || bitwise_or || bitwise_and || bitwise_xor
                } else {
                    sum || maximum || minimum || bitwise_or
                };
                if target == u32::MAX
                    || target == 255
                    || insn.words[1] != 0
                    || !supported
                    || self.native_predicate != 7
                {
                    return InsnFlow::Fail(index, "native warp reduction mode");
                }
                if self.options.native_redux {
                    // Single synthetic Maxwell REDUX opcode (top14 = 01010000110100, 0x50d0)
                    // lowered directly to 1 Vulkan OpGroupNonUniform* instruction in st-sm86-spirv.
                    let redux_op: u64 = if sum {
                        0
                    } else if minimum {
                        if is_signed { 2 } else { 1 }
                    } else if maximum {
                        if is_signed { 4 } else { 3 }
                    } else if bitwise_or {
                        5
                    } else if bitwise_and {
                        6
                    } else {
                        7
                    };
                    self.emit(
                        0x50d0_0000_0007_0000u64
                            | (target as u64)
                            | ((source as u64) << 8)
                            | (redux_op << 20),
                    );
                    return InsnFlow::Break;
                }
                self.emit(
                    0x50d8_0000_0007_0000u64
                        | 250
                        | (7u64 << 39)
                        | (7u64 << 45)
                        | (1u64 << 48),
                );
                let identity = if minimum {
                    if is_signed { 0x7fff_ffffu32 } else { u32::MAX }
                } else if maximum && is_signed {
                    0x8000_0000u32
                } else {
                    0u32
                };
                self.mov_imm(target, identity);
                if is_signed && (minimum || maximum) {
                    self.mov_imm(253, identity);
                }
                for lane in 0..32u64 {
                    self.emit(
                        0xef10_0000_0007_0000u64
                            | 251
                            | ((source as u64) << 8)
                            | (lane << 20)
                            | (1u64 << 28)
                            | (1u64 << 29)
                            | (31u64 << 34)
                            | (7u64 << 48),
                    );
                    self.emit(
                        0x3828_0000_0007_0000u64 | 252 | (250u64 << 8) | (lane << 20),
                    );
                    self.emit(0x0400_0000_0007_0000u64 | 252 | (252u64 << 8) | (1u64 << 20));
                    self.emit(
                        0x5c10_0000_0007_0000u64
                            | 252
                            | (255u64 << 8)
                            | (252u64 << 20)
                            | (1u64 << 48),
                    );
                    if is_signed && (minimum || maximum) {
                        self.emit(
                            0x5be0_0000_0007_0000u64
                                | 251
                                | (251u64 << 8)
                                | (252u64 << 20)
                                | (0xcau64 << 28)
                                | (253u64 << 39),
                        );
                    } else {
                        self.emit(
                            0x5c40_0000_0007_0000u64
                                | 251
                                | (251u64 << 8)
                                | (252u64 << 20)
                                | (7u64 << 48)
                                | (if minimum {
                                    (1u64 << 41) | (1u64 << 40)
                                } else {
                                    0
                                }),
                        );
                    }
                    if maximum || minimum {
                        self.emit(
                            0x5c20_0000_0007_0000u64
                                | (target as u64)
                                | ((target as u64) << 8)
                                | (251u64 << 20)
                                | ((if minimum { 7u64 } else { 15u64 }) << 39)
                                | ((u64::from(is_signed)) << 48),
                        );
                    } else if bitwise_or {
                        self.emit(
                            0x5c40_0000_0007_0000u64
                                | (target as u64)
                                | ((target as u64) << 8)
                                | (251u64 << 20)
                                | (1u64 << 41)
                                | (7u64 << 48),
                        );
                    } else {
                        self.emit(
                            0x5c10_0000_0007_0000u64
                                | (target as u64)
                                | ((target as u64) << 8)
                                | (251u64 << 20),
                        );
                    }
                }
                InsnFlow::Break
            }
            0x301 => {
                // BREV register
                if insn.words[2] != 0 || insn.words[1] > 255 {
                    return InsnFlow::Fail(index, "native bit reverse mode");
                }
                self.emit(
                    self.base(0x3828_0000_0000_0000u64)
                        | ((insn.words[1] as u64) << 8)
                        | (1u64 << 39)
                        | (1u64 << 40),
                );
                InsnFlow::Break
            }
            0x219 | 0xa19 | 0xc19 => {
                // SHF reg/cbuf/uniform
                let low = insn.bits(24, 8);
                let high = insn.bits(64, 8);
                let shift = if opcode == 0xc19 {
                    self.uniform_register(insn.bits(32, 8))
                } else if opcode == 0xa19 {
                    self.operand(1, false)
                } else {
                    insn.bits(32, 8)
                };
                let right = insn.bits(76, 1) != 0;
                let high_result = insn.bits(80, 1) != 0;
                let fmt = insn.bits(73, 2);
                let w2_mask = !(0x0001_18ffu32 | if opcode == 0xc19 { 0x0800_0000 } else { 0 });
                let w1_ok = if opcode == 0xa19 {
                    self.valid_cbuf() && insn.bits(62, 2) == 0 && self.operand_error.is_none()
                } else {
                    insn.words[1] <= 255
                };
                if right
                    && high_result
                    && low == 255
                    && fmt == 2
                    && shift != u32::MAX
                    && w1_ok
                    && (insn.words[2] & w2_mask) == 0x0000_0400
                {
                    self.emit(
                        self.base(0x5c28_0000_0000_0000u64)
                            | ((high as u64) << 8)
                            | ((shift as u64) << 20)
                            | ((insn.bits(75, 1) as u64) << 39)
                            | (1u64 << 48),
                    );
                    return InsnFlow::Break;
                }
                if opcode != 0xa19
                    && right
                    && !high_result
                    && high == 255
                    && fmt == 3
                    && shift != u32::MAX
                    && insn.words[1] <= 255
                    && (insn.words[2] & w2_mask) == 0x0000_0600
                {
                    self.emit(
                        self.base(0x5c28_0000_0000_0000u64)
                            | ((low as u64) << 8)
                            | ((shift as u64) << 20),
                    );
                    return InsnFlow::Break;
                }
                if !w1_ok
                    || fmt != 3
                    || shift == u32::MAX
                    || (insn.words[2] & w2_mask) != 0x0000_0600
                    || (if right {
                        !high_result || low != 255
                    } else if high_result {
                        low != 255
                    } else {
                        high != 255
                    })
                {
                    return InsnFlow::Fail(
                        index,
                        self.operand_error.unwrap_or("native register shift mode"),
                    );
                }
                let ra = if right { high } else { 255 };
                let rc = if right {
                    255
                } else if high_result {
                    high
                } else {
                    low
                };
                self.emit(
                    self.base(if right {
                        0x5cf8_0000_0000_0000u64
                    } else {
                        0x5bf8_0000_0000_0000u64
                    }) | ((ra as u64) << 8)
                        | ((shift as u64) << 20)
                        | ((rc as u64) << 39)
                        | ((insn.bits(75, 1) as u64) << 50),
                );
                InsnFlow::Break
            }
            0x300 | 0xd00 => {
                // FLO
                let mask = !(0x600u32 | if opcode == 0xd00 { 0x0800_0000 } else { 0 });
                if (insn.words[2] & mask) != 0x000e_0000 {
                    return InsnFlow::Fail(index, "native leading bit mode");
                }
                let source = self.operand(1, false);
                self.emit(
                    self.base(0x5c30_0000_0000_0000u64)
                        | ((source as u64) << 20)
                        | ((insn.bits(63, 1) as u64) << 40)
                        | ((insn.bits(74, 1) as u64) << 41)
                        | ((insn.bits(73, 1) as u64) << 48),
                );
                InsnFlow::Break
            }
            0x309 | 0xd09 => {
                // POPC
                if insn.words[2] != (if opcode == 0xd09 { 0x0800_0000 } else { 0 }) {
                    return InsnFlow::Fail(index, "native population count mode");
                }
                let source = self.operand(1, false);
                self.emit(
                    self.base(0x5c08_0000_0000_0000u64)
                        | ((source as u64) << 20)
                        | ((insn.bits(63, 1) as u64) << 40),
                );
                InsnFlow::Break
            }
            0x23a => {
                // MOVM.16.MT88
                let source = insn.bits(24, 8);
                if insn.words[1] != 0 || insn.words[2] != 0 || source >= 246 || self.dest >= 246 {
                    return InsnFlow::Fail(index, "native matrix move mode");
                }
                let pred = self.predicate;
                self.emit(0xf0c8_0000_0000_0000u64 | pred | 246);
                self.emit(0x0400_0000_0000_0000u64 | pred | 249 | (246u64 << 8) | (3u64 << 20));
                self.emit(0x3848_0000_0000_0000u64 | pred | 249 | (249u64 << 8) | (3u64 << 20));
                self.emit(0x3828_0000_0000_0000u64 | pred | 247 | (246u64 << 8) | (3u64 << 20));
                self.emit(0x5c10_0000_0000_0000u64 | pred | 249 | (249u64 << 8) | (247u64 << 20));
                self.emit(
                    0xef10_0000_0000_0000u64
                        | pred
                        | 247
                        | ((source as u64) << 8)
                        | (249u64 << 20)
                        | (1u64 << 29)
                        | (31u64 << 34)
                        | (7u64 << 48),
                );
                self.emit(0x1c00_0000_0000_0000u64 | pred | 249 | (249u64 << 8) | (4u64 << 20));
                self.emit(
                    0xef10_0000_0000_0000u64
                        | pred
                        | 248
                        | ((source as u64) << 8)
                        | (249u64 << 20)
                        | (1u64 << 29)
                        | (31u64 << 34)
                        | (7u64 << 48),
                );
                self.emit(0x3828_0000_0000_0000u64 | pred | 249 | (246u64 << 8) | (2u64 << 20));
                self.emit(0x0400_0000_0000_0000u64 | pred | 249 | (249u64 << 8) | (1u64 << 20));
                self.emit(0x3848_0000_0000_0000u64 | pred | 249 | (249u64 << 8) | (4u64 << 20));
                self.emit(0x5c28_0000_0000_0000u64 | pred | 247 | (247u64 << 8) | (249u64 << 20));
                self.emit(
                    0x0400_0000_0000_0000u64 | pred | 247 | (247u64 << 8) | (0xffffu64 << 20),
                );
                self.emit(0x5c28_0000_0000_0000u64 | pred | 248 | (248u64 << 8) | (249u64 << 20));
                self.emit(
                    0x5c18_0000_0000_0000u64
                        | pred
                        | self.dest
                        | (248u64 << 8)
                        | (247u64 << 20)
                        | (16u64 << 39),
                );
                InsnFlow::Break
            }
            0x23c => self.lower_hmma(),
            0x83b => {
                // LDSM.16.M88.{1,2,4}
                let count = 1u32 << insn.bits(72, 2);
                let transpose = insn.bits(78, 1) != 0;
                if insn.bits(72, 2) == 3
                    || (insn.words[2] & !0x4300u32) != 0
                    || insn.bits(32, 8) != 0
                    || (self.dest as u32) + count > 246
                {
                    return InsnFlow::Fail(index, "native matrix load mode");
                }
                let mut address = insn.bits(24, 8);
                let offset = insn.bits(40, 24) as u64;
                let pred = self.predicate;
                if address != 255
                    && address >= (self.dest as u32)
                    && address < (self.dest as u32) + count
                {
                    self.emit(
                        0x5c10_0000_0000_0000u64
                            | pred
                            | 253
                            | ((address as u64) << 8)
                            | (255u64 << 20),
                    );
                    address = 253;
                }
                if transpose {
                    self.emit(0xf0c8_0000_0000_0000u64 | pred | 246);
                    self.emit(
                        0x0400_0000_0000_0000u64 | pred | 247 | (246u64 << 8) | (3u64 << 20),
                    );
                    self.emit(
                        0x3848_0000_0000_0000u64 | pred | 247 | (247u64 << 8) | (1u64 << 20),
                    );
                    self.emit(
                        0x3828_0000_0000_0000u64 | pred | 248 | (246u64 << 8) | (2u64 << 20),
                    );
                    self.emit(
                        0x3848_0000_0000_0000u64 | pred | 248 | (248u64 << 8) | (1u64 << 20),
                    );
                    for matrix in 0..count {
                        for half in 0..2u32 {
                            self.emit(
                                0x1c00_0000_0000_0000u64
                                    | pred
                                    | 249
                                    | (247u64 << 8)
                                    | (((matrix * 8 + half) as u64) << 20),
                            );
                            self.emit(
                                0xef10_0000_0000_0000u64
                                    | pred
                                    | 250
                                    | ((address as u64) << 8)
                                    | (249u64 << 20)
                                    | (1u64 << 29)
                                    | (31u64 << 34)
                                    | (7u64 << 48),
                            );
                            self.emit(
                                0x5c10_0000_0000_0000u64
                                    | pred
                                    | 250
                                    | (250u64 << 8)
                                    | (248u64 << 20),
                            );
                            self.emit(
                                0xef48_0000_0000_0000u64
                                    | pred
                                    | ((251 + half) as u64)
                                    | (250u64 << 8)
                                    | (offset << 20)
                                    | (2u64 << 48),
                            );
                        }
                        self.emit(
                            0x5c18_0000_0000_0000u64
                                | pred
                                | (self.dest + (matrix as u64))
                                | (252u64 << 8)
                                | (251u64 << 20)
                                | (16u64 << 39),
                        );
                    }
                    return InsnFlow::Break;
                }
                self.emit(0xf0c8_0000_0000_0000u64 | pred | 250);
                self.emit(0x3828_0000_0000_0000u64 | pred | 251 | (250u64 << 8) | (2u64 << 20));
                self.emit(0x0400_0000_0000_0000u64 | pred | 250 | (250u64 << 8) | (3u64 << 20));
                self.emit(0x3848_0000_0000_0000u64 | pred | 250 | (250u64 << 8) | (2u64 << 20));
                for matrix in 0..count {
                    let mut lane = 251u32;
                    if matrix != 0 {
                        self.emit(
                            0x1c00_0000_0000_0000u64
                                | pred
                                | 252
                                | (251u64 << 8)
                                | (((matrix * 8) as u64) << 20),
                        );
                        lane = 252;
                    }
                    self.emit(
                        0xef10_0000_0000_0000u64
                            | pred
                            | 253
                            | ((address as u64) << 8)
                            | ((lane as u64) << 20)
                            | (1u64 << 29)
                            | (31u64 << 34)
                            | (7u64 << 48),
                    );
                    self.emit(
                        0x5c10_0000_0000_0000u64 | pred | 253 | (253u64 << 8) | (250u64 << 20),
                    );
                    self.emit(
                        0xef48_0000_0000_0000u64
                            | pred
                            | (self.dest + (matrix as u64))
                            | (253u64 << 8)
                            | (offset << 20)
                            | (4u64 << 48),
                    );
                }
                InsnFlow::Break
            }
            0x919 | 0x9c3 => {
                // S2R / S2UR
                let special = insn.bits(72, 8);
                if insn.words[1] != 0
                    || insn.words[2] != (special << 8)
                    || !matches!(
                        special,
                        0 | 17 | 19 | 29 | 30 | 31 | 33 | 34 | 35 | 37 | 38 | 39 | 56 | 57 | 58 | 59 | 60
                    )
                {
                    return InsnFlow::Fail(index, "native special register");
                }
                let target = if opcode == 0x9c3 {
                    self.uniform_register(self.dest as u32)
                } else {
                    self.dest as u32
                };
                if target == u32::MAX {
                    return InsnFlow::Fail(index, "native uniform special destination");
                }
                self.emit(
                    0xf0c8_0000_0000_0000u64
                        | self.predicate
                        | (target as u64)
                        | ((special as u64) << 20),
                );
                InsnFlow::Break
            }
            0x28c | 0x88c => {
                // UISETP
                let output = insn.bits(81, 3);
                let a = self.uniform_register(insn.bits(24, 8));
                let b = if opcode == 0x88c {
                    252u32
                } else {
                    self.uniform_register(insn.bits(32, 8))
                };
                let combine = insn.bits(87, 3);
                let combine_op = insn.bits(74, 2);
                if output > 6
                    || insn.bits(84, 3) != 7
                    || insn.bits(72, 1) != 0
                    || combine_op == 3
                    || insn.bits(12, 4) != 7
                    || a == u32::MAX
                    || b == u32::MAX
                {
                    return InsnFlow::Fail(index, "native uniform comparison mode");
                }
                let temporary = 6 - output;
                let combine_slot = if combine == 7 { 7u32 } else { 6 - combine };
                let combine_mask = if combine == 7 {
                    0u32
                } else {
                    1u32 << combine_slot
                };
                let mask = (1u32 << temporary) | combine_mask;
                if opcode == 0x88c {
                    self.mov_imm(252, insn.words[1]);
                }
                self.emit(
                    0x38e8_0000_0007_0000u64 | 253 | (255u64 << 8) | ((mask as u64) << 20),
                );
                if combine_mask != 0 {
                    self.emit(
                        0x38f0_0000_0007_0000u64 | (239u64 << 8) | ((combine_mask as u64) << 20),
                    );
                }
                self.emit(
                    0x5b60_0000_0007_0000u64
                        | 7
                        | ((temporary as u64) << 3)
                        | ((a as u64) << 8)
                        | ((b as u64) << 20)
                        | ((combine_slot as u64) << 39)
                        | ((insn.bits(90, 1) as u64) << 42)
                        | ((combine_op as u64) << 45)
                        | ((insn.bits(73, 1) as u64) << 48)
                        | ((insn.bits(76, 3) as u64) << 49),
                );
                self.emit(
                    0x38e8_0000_0007_0000u64
                        | 239
                        | (239u64 << 8)
                        | (((1u32 << temporary) as u64) << 20),
                );
                self.emit(
                    0x38f0_0000_0007_0000u64 | (253u64 << 8) | ((mask as u64) << 20),
                );
                InsnFlow::Break
            }
            0x287 | 0x887 => {
                // USEL
                let condition = insn.bits(87, 3);
                let target = self.uniform_register(self.dest as u32);
                let a = self.uniform_register(insn.bits(24, 8));
                let b = if opcode == 0x887 {
                    252u32
                } else {
                    self.uniform_register(insn.bits(32, 8))
                };
                if condition > 6
                    || target == u32::MAX
                    || a == u32::MAX
                    || b == u32::MAX
                    || insn.bits(12, 4) != 7
                    || (insn.words[2] & !0x0780_0000u32) != 0x0800_0000
                {
                    return InsnFlow::Fail(index, "native uniform select mode");
                }
                if opcode == 0x887 && index > 0 && insn.words[1] <= 0x7ffff {
                    let prev = self.code[(index - 1) as usize];
                    if prev.bits(0, 12) == 0x88c
                        && prev.bits(12, 4) == 7
                        && prev.bits(24, 8) == insn.bits(24, 8)
                        && prev.bits(81, 3) == condition
                        && prev.words[1] == insn.words[1]
                        && (prev.words[2] & !(7u32 << 17)) == 0x0bf0_1070
                        && (insn.words[2] & !(7u32 << 23)) == 0x0800_0000
                    {
                        self.emit(
                            0x3820_0000_0007_0000u64
                                | (target as u64)
                                | ((a as u64) << 8)
                                | ((insn.words[1] as u64) << 20)
                                | (7u64 << 39),
                        );
                        return InsnFlow::Break;
                    }
                }
                if opcode == 0x887 {
                    self.mov_imm(252, insn.words[1]);
                }
                let temporary = 6 - condition;
                let mask = 1u32 << temporary;
                self.emit(
                    0x38e8_0000_0007_0000u64 | 253 | (255u64 << 8) | ((mask as u64) << 20),
                );
                self.emit(
                    0x38f0_0000_0007_0000u64 | (239u64 << 8) | ((mask as u64) << 20),
                );
                self.emit(
                    0x5ca0_0000_0007_0000u64
                        | (target as u64)
                        | ((a as u64) << 8)
                        | ((b as u64) << 20)
                        | ((temporary as u64) << 39)
                        | ((insn.bits(90, 1) as u64) << 42),
                );
                self.emit(
                    0x38f0_0000_0007_0000u64 | (253u64 << 8) | ((mask as u64) << 20),
                );
                InsnFlow::Break
            }
            0x305 | 0xb05 | 0xd05 => {
                // F2I NTZ
                let mode = insn.words[2] & !(if opcode == 0xd05 { 0x0800_0000u32 } else { 0u32 });
                let half = opcode == 0x305 && (mode & !0x100u32) == 0x0010_f000;
                let small = (mode & !0xc100u32) == 0x0021_2800;
                let byte = (mode & !0x1c100u32) == 0x0020_2000;
                let word = (mode & !0x1c100u32) == 0x0020_3000;
                let extended_word = word
                    && (insn.bits(78, 2) == 2
                        || (insn.bits(78, 2) == 3 && insn.bits(80, 1) == 0));
                let absolute = insn.bits(62, 1) != 0;
                let negate = insn.bits(63, 1) != 0;
                if (!half && !small && !byte && !word)
                    || (half && (absolute || negate))
                    || ((byte || small || extended_word)
                        && (insn.bits(24, 8) != 0
                            || (insn.words[3] & 0xc000_01ff) != 0
                            || insn.bits(91, 1) != u32::from(opcode == 0xd05)))
                    || (opcode != 0xb05
                        && (insn.words[1] & if half { 0x2fff_ff00 } else { 0x3fff_ff00 }) != 0)
                    || (opcode == 0xd05 && self.uniform_register(insn.bits(32, 8)) == u32::MAX)
                {
                    return InsnFlow::Fail(index, "native float-to-integer conversion mode");
                }
                let is_signed = insn.bits(72, 1) != 0;
                let mat_kind = if opcode == 0xb05 {
                    2
                } else if opcode == 0xd05 {
                    3
                } else {
                    0
                };
                let mut source =
                    self.materialize(mat_kind, insn.bits(32, 8), 252, absolute, negate);
                if half {
                    self.extract_half(
                        HalfSource {
                            reg: source,
                            swizzle: if insn.bits(60, 1) != 0 { 3 } else { 2 },
                            absolute: false,
                            negate: false,
                        },
                        0,
                        252,
                    );
                    source = 252;
                }
                let pred = self.predicate;
                if byte {
                    self.emit(
                        0x5800_0000_0000_0000u64
                            | pred
                            | 250
                            | ((source as u64) << 8)
                            | ((source as u64) << 20)
                            | (7u64 << 39)
                            | (7u64 << 48),
                    );
                    self.emit(
                        0x5c40_0000_0000_0000u64
                            | pred
                            | 250
                            | ((source as u64) << 8)
                            | (250u64 << 20)
                            | (7u64 << 48),
                    );
                    self.mov_imm(252, if is_signed { 0xc300_0000 } else { 0 });
                    self.emit(
                        0x5c60_0000_0000_0000u64
                            | pred
                            | 250
                            | (250u64 << 8)
                            | (252u64 << 20)
                            | (15u64 << 39),
                    );
                    self.mov_imm(252, if is_signed { 0x42fe_0000 } else { 0x437f_0000 });
                    self.emit(
                        0x5c60_0000_0000_0000u64
                            | pred
                            | 250
                            | (250u64 << 8)
                            | (252u64 << 20)
                            | (7u64 << 39),
                    );
                    source = 250;
                } else if !is_signed {
                    self.emit(
                        0x5800_0000_0000_0000u64
                            | pred
                            | 250
                            | ((source as u64) << 8)
                            | ((source as u64) << 20)
                            | (7u64 << 39)
                            | (7u64 << 48),
                    );
                    self.emit(
                        0x5c40_0000_0000_0000u64
                            | pred
                            | 250
                            | ((source as u64) << 8)
                            | (250u64 << 20)
                            | (7u64 << 48),
                    );
                    if !small && !byte {
                        self.mov_imm(252, 0x4f80_0000);
                        self.emit(
                            0x5800_0000_0000_0000u64
                                | pred
                                | 251
                                | (250u64 << 8)
                                | (252u64 << 20)
                                | (7u64 << 39)
                                | (6u64 << 48),
                        );
                        self.mov_imm(252, 0x4f7f_ffff);
                        self.emit(
                            0x5c60_0000_0000_0000u64
                                | pred
                                | 250
                                | (250u64 << 8)
                                | (252u64 << 20)
                                | (7u64 << 39),
                        );
                    }
                    source = 250;
                }
                let dst_fmt = if byte {
                    0u64
                } else if small {
                    1u64
                } else {
                    2u64
                };
                self.emit(
                    self.base(0x5cb0_0000_0000_0000u64)
                        | (dst_fmt << 8)
                        | (2u64 << 10)
                        | ((is_signed as u64) << 12)
                        | ((source as u64) << 20)
                        | ((insn.bits(78, 2) as u64) << 39)
                        | ((insn.bits(80, 1) as u64) << 44),
                );
                if !is_signed && !small && !byte {
                    self.emit(
                        self.base(0x5c40_0000_0000_0000u64)
                            | (self.dest << 8)
                            | (251u64 << 20)
                            | (1u64 << 41)
                            | (7u64 << 48),
                    );
                }
                InsnFlow::Break
            }
            0x816 => {
                // PRMT
                if insn.words[1] > 0xffff || (insn.words[2] & !0xffu32) != 0 {
                    return InsnFlow::Fail(index, "native permutation mode");
                }
                if !matches!(insn.words[1], 0x5410 | 0x5432 | 0x7610 | 0x7632) {
                    let a = insn.bits(24, 8);
                    let c = insn.bits(64, 8);
                    if a >= 250 && a != 255 {
                        return InsnFlow::Fail(index, "native permutation source");
                    }
                    self.mov_imm(250, 0);
                    for i in 0..4u32 {
                        let select = (insn.words[1] >> (i * 4)) & 0xf;
                        let source = if (select & 4) != 0 { c } else { a };
                        let position = (select & 3) * 8;
                        let bfe_desc = if (select & 8) != 0 {
                            (position + 7) | (1u32 << 8)
                        } else {
                            position | (8u32 << 8)
                        };
                        self.emit(
                            0x3800_0000_0000_0000u64
                                | self.predicate
                                | 251
                                | ((source as u64) << 8)
                                | ((bfe_desc as u64) << 20)
                                | ((((select >> 3) & 1) as u64) << 48),
                        );
                        self.emit(
                            0x36f0_0000_0000_0000u64
                                | self.predicate
                                | 250
                                | (251u64 << 8)
                                | ((((i * 8) | (8u32 << 8)) as u64) << 20)
                                | (250u64 << 39),
                        );
                    }
                    self.emit(
                        self.base(0x5c10_0000_0000_0000u64) | (250u64 << 8) | (255u64 << 20),
                    );
                    return InsnFlow::Break;
                }
                let a = insn.bits(24, 8);
                let b = insn.bits(64, 8);
                if insn.words[1] != 0x5432 && insn.words[1] != 0x7632 {
                    self.emit(
                        0x0400_0000_0000_0000u64
                            | self.predicate
                            | 250
                            | ((a as u64) << 8)
                            | (0xffffu64 << 20),
                    );
                } else {
                    self.emit(
                        0x3828_0000_0000_0000u64
                            | self.predicate
                            | 250
                            | ((a as u64) << 8)
                            | (16u64 << 20),
                    );
                }
                if insn.words[1] == 0x7610 || insn.words[1] == 0x7632 {
                    self.emit(
                        0x0400_0000_0000_0000u64
                            | self.predicate
                            | 251
                            | ((b as u64) << 8)
                            | (0xffff_0000u64 << 20),
                    );
                    if insn.bits(77, 4) == 7 {
                        self.emit(
                            0x5c10_0000_0000_0000u64
                                | self.predicate
                                | 250
                                | (250u64 << 8)
                                | (251u64 << 20),
                        );
                        self.emit(
                            self.base(0x5c10_0000_0000_0000u64) | (250u64 << 8) | (252u64 << 20),
                        );
                    } else {
                        self.emit(
                            self.base(0x5c10_0000_0000_0000u64) | (250u64 << 8) | (251u64 << 20),
                        );
                    }
                } else {
                    self.emit(
                        self.base(0x5c18_0000_0000_0000u64)
                            | ((b as u64) << 8)
                            | (250u64 << 20)
                            | (16u64 << 39),
                    );
                }
                InsnFlow::Break
            }
            0x307 | 0xb07 => {
                // FRND.F32
                if insn.bits(75, 2) != 2
                    || insn.bits(84, 2) != 2
                    || insn.bits(81, 3) != 0
                    || insn.bits(86, 6) != 0
                    || (opcode == 0xb07 && !self.valid_cbuf())
                {
                    return InsnFlow::Fail(index, "native floating round format");
                }
                let src = if opcode == 0xb07 {
                    self.cbuf()
                } else {
                    (insn.bits(32, 8) as u64) << 20
                };
                self.emit(
                    self.base(if opcode == 0xb07 {
                        0x4ca8_0000_0000_0000u64
                    } else {
                        0x5ca8_0000_0000_0000u64
                    }) | (2u64 << 8)
                        | (2u64 << 10)
                        | src
                        | (((8 + insn.bits(78, 2)) as u64) << 39)
                        | ((insn.bits(80, 1) as u64) << 44)
                        | ((insn.bits(63, 1) as u64) << 45)
                        | ((insn.bits(62, 1) as u64) << 49),
                );
                InsnFlow::Break
            }
            0x803 => {
                // P2R
                if insn.words[1] > 0x7f || (insn.words[2] & !0x3000u32) != 0 {
                    return InsnFlow::Fail(index, "native predicate-to-register mode");
                }
                self.emit(
                    self.base(0x38e8_0000_0000_0000u64)
                        | ((insn.bits(24, 8) as u64) << 8)
                        | ((insn.words[1] as u64) << 20)
                        | ((insn.bits(76, 2) as u64) << 41),
                );
                InsnFlow::Break
            }
            0x804 => {
                // R2P
                if insn.bits(16, 8) != 0
                    || insn.words[1] > 0x7f
                    || (insn.words[2] & !0x3000u32) != 0
                {
                    return InsnFlow::Fail(index, "native register-to-predicate mode");
                }
                self.emit(
                    0x38f0_0000_0000_0000u64
                        | self.predicate
                        | ((insn.bits(24, 8) as u64) << 8)
                        | ((insn.words[1] as u64) << 20)
                        | ((insn.bits(76, 2) as u64) << 41),
                );
                InsnFlow::Break
            }
            0xc02 | 0x202 | 0x802 | 0xa02 => {
                // MOV
                let mask = !(if opcode == 0xc02 { 0x8000u32 } else { 0u32 });
                if insn.bits(72, 4) != 15 || (insn.bits(76, 16) & mask) != 0 {
                    return InsnFlow::Fail(index, "native MOV modifiers");
                }
                if opcode == 0x802 {
                    self.emit(
                        self.base(0x0100_0000_0000_0000u64)
                            | (15u64 << 12)
                            | ((insn.words[1] as u64) << 20),
                    );
                } else if opcode == 0xc02 {
                    let source = if insn.words[1] < 64 {
                        self.uniform_register(insn.words[1])
                    } else {
                        u32::MAX
                    };
                    if source == u32::MAX || insn.words[2] != 0x0800_0f00 {
                        return InsnFlow::Fail(index, "native uniform move source");
                    }
                    self.emit(
                        self.base(0x5c98_0000_0000_0000u64)
                            | (15u64 << 39)
                            | ((source as u64) << 20),
                    );
                } else if opcode == 0x202 {
                    if insn.bits(40, 24) != 0 {
                        return InsnFlow::Fail(index, "native MOV register modifiers");
                    }
                    self.emit(
                        self.base(0x5c98_0000_0000_0000u64)
                            | (15u64 << 39)
                            | ((insn.bits(32, 8) as u64) << 20),
                    );
                } else {
                    if !self.valid_cbuf() || insn.bits(62, 2) != 0 {
                        return InsnFlow::Fail(index, "native MOV constant buffer");
                    }
                    let cb = self.cbuf();
                    self.emit(self.base(0x4c98_0000_0000_0000u64) | (15u64 << 39) | cb);
                }
                InsnFlow::Break
            }
            0x223 | 0x423 | 0x623 | 0x823 | 0xa23 | 0xc23 | 0xe23 => {
                // FFMA
                let mask = !(if opcode == 0xe23 || opcode == 0xc23 {
                    0x400u32
                } else {
                    0u32
                });
                if insn.bits(76, 1) != 0 || (insn.bits(81, 11) & mask) != 0 {
                    return InsnFlow::Fail(index, "native FFMA denormal/source mode");
                }
                let a = self.operand(0, true);
                let b = self.operand(1, true);
                let c = self.operand(2, true);
                self.emit(
                    self.base(0x5980_0000_0000_0000u64)
                        | ((a as u64) << 8)
                        | ((b as u64) << 20)
                        | ((c as u64) << 39)
                        | ((insn.bits(77, 1) as u64) << 50)
                        | ((insn.bits(78, 2) as u64) << 51)
                        | ((insn.bits(80, 1) as u64) << 53),
                );
                InsnFlow::Break
            }
            0x220 | 0x820 | 0xa20 | 0xc20 => {
                // FMUL
                let scale = insn.bits(84, 3);
                if insn.bits(76, 1) != 0
                    || scale == 0
                    || insn.bits(81, 3) != 0
                    || insn.bits(87, 4) != 0
                    || insn.bits(91, 1) != u32::from(opcode == 0xc20)
                    || (scale != 4 && (insn.bits(80, 1) == 0 || insn.bits(78, 2) != 0))
                {
                    return InsnFlow::Fail(index, "native FMUL scale/mode");
                }
                let a = self.operand(0, true);
                let b = self.operand(1, true);
                const SCALE_TABLE: [u64; 8] = [0, 3, 2, 1, 0, 6, 5, 4];
                self.emit(
                    self.base(0x5c68_0000_0000_0000u64)
                        | ((a as u64) << 8)
                        | ((b as u64) << 20)
                        | ((insn.bits(78, 2) as u64) << 39)
                        | (SCALE_TABLE[scale as usize] << 41)
                        | ((insn.bits(80, 1) as u64) << 44)
                        | ((insn.bits(77, 1) as u64) << 50),
                );
                InsnFlow::Break
            }
            0x221 | 0x421 | 0x621 | 0x821 | 0xa21 | 0xe21 => {
                // FADD
                if insn.bits(81, 10) != 0 || insn.bits(91, 1) != u32::from(opcode == 0xe21) {
                    return InsnFlow::Fail(index, "native FADD mode");
                }
                let form = insn.bits(9, 3);
                let a = self.operand(0, true);
                let b = self.operand(if form == 2 || form == 3 || form == 7 { 2 } else { 1 }, true);
                self.emit(
                    self.base(0x5c58_0000_0000_0000u64)
                        | ((a as u64) << 8)
                        | ((b as u64) << 20)
                        | ((insn.bits(78, 2) as u64) << 39)
                        | ((insn.bits(80, 1) as u64) << 44)
                        | ((insn.bits(77, 1) as u64) << 50),
                );
                InsnFlow::Break
            }
            0x209 | 0x809 | 0xa09 | 0xc09 => {
                // FMNMX
                if insn.bits(74, 6) != 0
                    || insn.bits(84, 3) != 0
                    || (opcode != 0xc09 && insn.bits(91, 1) != 0)
                {
                    return InsnFlow::Fail(index, "native floating min/max mode");
                }
                let a = self.operand(0, true);
                let b = self.operand(1, true);
                self.emit(
                    self.base(0x5c60_0000_0000_0000u64)
                        | ((a as u64) << 8)
                        | ((b as u64) << 20)
                        | ((insn.bits(87, 3) as u64) << 39)
                        | ((insn.bits(90, 1) as u64) << 42)
                        | ((insn.bits(80, 1) as u64) << 44),
                );
                InsnFlow::Break
            }
            0x308 | 0x908 | 0xb08 | 0xd08 => {
                // MUFU
                let operation = insn.bits(74, 6);
                let modifiers =
                    insn.bits(80, 12) & !(if opcode == 0xd08 { 0x800u32 } else { 0u32 });
                if operation > 9
                    || operation == 6
                    || operation == 7
                    || (operation == 9 && insn.bits(73, 1) != 0)
                    || modifiers != 0
                {
                    return InsnFlow::Fail(index, "native MUFU mode");
                }
                let turns = operation == 0 || operation == 1;
                let pred = self.predicate;
                if insn.bits(73, 1) != 0 {
                    if opcode != 0x308 || insn.bits(60, 2) > 1 {
                        return InsnFlow::Fail(index, "native half special-function source");
                    }
                    self.emit(
                        0x5ca8_0000_0000_0000u64
                            | pred
                            | 250
                            | (2u64 << 8)
                            | (1u64 << 10)
                            | ((insn.bits(32, 8) as u64) << 20)
                            | ((insn.bits(60, 1) as u64) << 41)
                            | ((insn.bits(63, 1) as u64) << 45)
                            | ((insn.bits(62, 1) as u64) << 49),
                    );
                    if turns {
                        self.emit(
                            0x1e00_0000_0000_0000u64
                                | pred
                                | 250
                                | (250u64 << 8)
                                | (0x40c9_0fdbu64 << 20),
                        );
                    }
                    self.emit(
                        0x5080_0000_0000_0000u64
                            | pred
                            | 250
                            | (250u64 << 8)
                            | ((operation as u64) << 20),
                    );
                    self.emit(
                        self.base(0x5ca8_0000_0000_0000u64)
                            | (1u64 << 8)
                            | (2u64 << 10)
                            | (250u64 << 20),
                    );
                } else {
                    let mut src = self.operand(1, true);
                    if operation == 9 {
                        self.emit(
                            0x0400_0000_0000_0000u64
                                | pred
                                | 249
                                | ((src as u64) << 8)
                                | (0x8000_0000u64 << 20),
                        );
                        self.emit(
                            0x0400_0000_0000_0000u64
                                | pred
                                | 250
                                | ((src as u64) << 8)
                                | (0x7fff_ffffu64 << 20),
                        );
                        self.emit(
                            0x1e00_0000_0000_0000u64
                                | pred
                                | 250
                                | (250u64 << 8)
                                | (0xc038_aa3bu64 << 20),
                        );
                        self.emit(
                            0x5080_0000_0000_0000u64 | pred | 250 | (250u64 << 8) | (2u64 << 20),
                        );
                        self.mov_imm(252, 0x3f80_0000);
                        self.emit(
                            0x5c58_0000_0000_0000u64 | pred | 251 | (252u64 << 8) | (250u64 << 20),
                        );
                        self.emit(
                            0x5c58_0000_0000_0000u64
                                | pred
                                | 250
                                | (252u64 << 8)
                                | (250u64 << 20)
                                | (1u64 << 45),
                        );
                        self.emit(
                            0x5080_0000_0000_0000u64 | pred | 251 | (251u64 << 8) | (4u64 << 20),
                        );
                        self.emit(
                            0x5c68_0000_0000_0000u64 | pred | 250 | (250u64 << 8) | (251u64 << 20),
                        );
                        self.emit(
                            self.base(0x5c40_0000_0000_0000u64)
                                | (250u64 << 8)
                                | (249u64 << 20)
                                | (1u64 << 41)
                                | (7u64 << 48),
                        );
                    } else {
                        if turns {
                            self.emit(
                                0x1e00_0000_0000_0000u64
                                    | pred
                                    | 250
                                    | ((src as u64) << 8)
                                    | (0x40c9_0fdbu64 << 20),
                            );
                            src = 250;
                        }
                        self.emit(
                            self.base(0x5080_0000_0000_0000u64)
                                | ((src as u64) << 8)
                                | ((operation as u64) << 20),
                        );
                    }
                }
                InsnFlow::Break
            }
            0x81a => {
                // SGXT imm
                if (insn.words[2] & !0x200u32) != 0 || insn.words[1] > 32 || self.dest >= 255 {
                    return InsnFlow::Fail(index, "native sign extend mode");
                }
                self.emit(
                    self.base(0x3800_0000_0000_0000u64)
                        | ((insn.bits(24, 8) as u64) << 8)
                        | (((insn.words[1] << 8) as u64) << 20)
                        | ((insn.bits(73, 1) as u64) << 48),
                );
                InsnFlow::Break
            }
            0x21a => {
                // SGXT reg
                if (insn.words[2] & !0x200u32) != 0 || insn.words[1] > 255 || self.dest >= 255 {
                    return InsnFlow::Fail(index, "native sign extend register mode");
                }
                let width = insn.bits(32, 8);
                self.mov_imm(251, 32);
                self.emit(
                    0x5c20_0000_0000_0000u64
                        | self.predicate
                        | 250
                        | ((width as u64) << 8)
                        | (251u64 << 20)
                        | (7u64 << 39),
                );
                self.emit(
                    0x3848_0000_0000_0000u64
                        | self.predicate
                        | 250
                        | (250u64 << 8)
                        | (8u64 << 20),
                );
                self.emit(
                    self.base(0x5c00_0000_0000_0000u64)
                        | ((insn.bits(24, 8) as u64) << 8)
                        | (250u64 << 20)
                        | ((insn.bits(73, 1) as u64) << 48),
                );
                InsnFlow::Break
            }
            0x226 => {
                // IDP4A
                let a = insn.bits(24, 8);
                let b = insn.bits(32, 8);
                let c = insn.bits(64, 8);
                if (insn.words[2] & !0x6ffu32) != 0
                    || (insn.words[1] & !0xffu32) != 0
                    || self.dest >= 246
                {
                    return InsnFlow::Fail(index, "native dot product mode");
                }
                self.copy_reg(249, c);
                for i in 0..4u64 {
                    self.emit(
                        0x3800_0000_0000_0000u64
                            | self.predicate
                            | 247
                            | ((a as u64) << 8)
                            | ((i * 8) << 20)
                            | (8u64 << 28)
                            | ((insn.bits(73, 1) as u64) << 48),
                    );
                    self.emit(
                        0x3800_0000_0000_0000u64
                            | self.predicate
                            | 248
                            | ((b as u64) << 8)
                            | ((i * 8) << 20)
                            | (8u64 << 28)
                            | ((insn.bits(74, 1) as u64) << 48),
                    );
                    self.multiply_low(247, 248, 249, false, 249);
                }
                self.emit(self.base(0x5c98_0000_0000_0000u64) | (249u64 << 20) | (15u64 << 39));
                InsnFlow::Break
            }
            0x299 => {
                // USHF reg
                let dst = self.uniform_register(insn.bits(16, 8));
                let low = self.uniform_register(insn.bits(24, 8));
                let shift = self.uniform_register(insn.bits(32, 8));
                let high = self.uniform_register(insn.bits(64, 8));
                let right = insn.bits(76, 1) != 0;
                let high_result = insn.bits(80, 1) != 0;
                if dst == u32::MAX
                    || dst == 255
                    || low == u32::MAX
                    || shift == u32::MAX
                    || high == u32::MAX
                    || self.native_predicate != 7
                    || insn.bits(73, 2) != 3
                    || (insn.words[2] & !0x0001_18ffu32) != 0x0800_0600
                {
                    return InsnFlow::Fail(index, "native uniform register shift mode");
                }
                let source = if high_result && low == 255 {
                    high
                } else if !high_result && high == 255 {
                    low
                } else {
                    return InsnFlow::Fail(index, "native uniform funnel shift");
                };
                self.emit(
                    (if right {
                        0x5c28_0000_0000_0000u64
                    } else {
                        0x5c48_0000_0000_0000u64
                    }) | self.predicate
                        | (dst as u64)
                        | ((source as u64) << 8)
                        | ((shift as u64) << 20)
                        | ((insn.bits(75, 1) as u64) << 39),
                );
                InsnFlow::Break
            }
            0x419 => {
                // SHF.L[.W].U32.HI Rd, RZ, Rb, imm
                if insn.bits(24, 8) != 255 || (insn.words[2] & !0x8ffu32) != 0x0001_0600 {
                    return InsnFlow::Fail(index, "native funnel shift immediate mode");
                }
                self.mov_imm(250, insn.words[1]);
                self.emit(
                    self.base(0x5c48_0000_0000_0000u64)
                        | (250u64 << 8)
                        | ((insn.bits(64, 8) as u64) << 20)
                        | ((insn.bits(75, 1) as u64) << 39),
                );
                InsnFlow::Break
            }
            0x499 => {
                // USHF.L[.W].U32.HI URd, URZ, URc, imm (high word of imm:0 << URc)
                let dst = self.uniform_register(insn.bits(16, 8));
                let shift = self.uniform_register(insn.bits(64, 8));
                if dst == u32::MAX
                    || dst == 255
                    || shift == u32::MAX
                    || self.native_predicate != 7
                    || insn.bits(24, 8) != 63
                    || (insn.words[2] & !0x8ffu32) != 0x0801_0600
                {
                    return InsnFlow::Fail(index, "native uniform funnel shift immediate mode");
                }
                self.mov_imm(250, insn.words[1]);
                self.emit(
                    0x5c48_0000_0000_0000u64
                        | self.predicate
                        | (dst as u64)
                        | (250u64 << 8)
                        | ((shift as u64) << 20)
                        | ((insn.bits(75, 1) as u64) << 39),
                );
                InsnFlow::Break
            }
            0x805 => {
                // CS2R SRZ
                if insn.bits(72, 8) != 255 || insn.bits(80, 1) == 0 || self.dest >= 249 {
                    return InsnFlow::Fail(index, "native special-register read");
                }
                self.mov_imm(self.dest as u32, 0);
                self.mov_imm((self.dest as u32) + 1, 0);
                InsnFlow::Break
            }
            0x306 | 0xd06 => {
                // I2F.{F16,F32}.{U,S}{8,16}
                let source = if opcode == 0xd06 {
                    self.uniform_register(insn.bits(32, 8))
                } else {
                    insn.bits(32, 8)
                };
                let dst_fmt = insn.bits(75, 2);
                let format =
                    insn.words[2] & !(0x1c00u32 | if opcode == 0xd06 { 0x0800_0000 } else { 0 });
                let selector = insn.bits(60, 2);
                let half = format == 0x0010_0000;
                if (dst_fmt != 1 && dst_fmt != 2)
                    || (format != 0 && !half)
                    || (half && selector > 1)
                    || (insn.words[1] & 0xcfff_ff00) != 0
                    || source == u32::MAX
                {
                    return InsnFlow::Fail(index, "native byte-to-float conversion mode");
                }
                self.emit(
                    self.base(0x5cb8_0000_0000_0000u64)
                        | ((dst_fmt as u64) << 8)
                        | ((if half { 1u64 } else { 0u64 }) << 10)
                        | ((insn.bits(74, 1) as u64) << 13)
                        | ((source as u64) << 20)
                        | (((if half { selector * 2 } else { selector }) as u64) << 41),
                );
                InsnFlow::Break
            }
            0x245 | 0xa45 | 0xc45 => {
                // I2FP.F32.U32
                let mask = !(0x400u32
                    | 0xc000u32
                    | if opcode == 0xc45 { 0x0800_0000 } else { 0 });
                if (insn.words[2] & mask) != 0x0020_1000 {
                    return InsnFlow::Fail(index, "native packed integer-to-float format");
                }
                let src = self.operand(1, false);
                self.emit(
                    self.base(0x5cb8_0000_0000_0000u64)
                        | (2u64 << 8)
                        | (2u64 << 10)
                        | ((insn.bits(74, 1) as u64) << 13)
                        | ((src as u64) << 20)
                        | ((insn.bits(78, 2) as u64) << 39),
                );
                InsnFlow::Break
            }
            0x207 | 0x807 | 0xa07 | 0xc07 => {
                // SEL (0xc07: uniform register b)
                let a = self.operand(0, false);
                let b = self.operand(1, false);
                self.emit(
                    self.base(0x5ca0_0000_0000_0000u64)
                        | ((a as u64) << 8)
                        | ((b as u64) << 20)
                        | ((insn.bits(87, 3) as u64) << 39)
                        | ((insn.bits(90, 1) as u64) << 42),
                );
                InsnFlow::Break
            }
            0x208 | 0x808 | 0xa08 | 0xc08 => {
                // FSEL (0xc08: uniform register b)
                let a = self.operand(0, true);
                let b = self.operand(1, true);
                self.emit(
                    self.base(0x5ca0_0000_0000_0000u64)
                        | ((a as u64) << 8)
                        | ((b as u64) << 20)
                        | ((insn.bits(87, 3) as u64) << 39)
                        | ((insn.bits(90, 1) as u64) << 42),
                );
                InsnFlow::Break
            }
            0x20a | 0x80a | 0xa0a => {
                // FSET.BF
                if insn.bits(64, 8) != 0
                    || insn.bits(74, 2) == 3
                    || insn.bits(81, 6) != 0
                    || insn.bits(91, 1) != 0
                {
                    return InsnFlow::Fail(index, "native floating comparison output mode");
                }
                let a = self.operand(0, true);
                let b = self.operand(1, true);
                self.emit(
                    self.base(0x5800_0000_0000_0000u64)
                        | ((a as u64) << 8)
                        | ((b as u64) << 20)
                        | ((insn.bits(87, 4) as u64) << 39)
                        | ((insn.bits(74, 2) as u64) << 45)
                        | ((insn.bits(76, 4) as u64) << 48)
                        | (1u64 << 52)
                        | ((insn.bits(80, 1) as u64) << 55),
                );
                InsnFlow::Break
            }
            0x434 => {
                // HSETP2 imm
                self.mov_imm(250, insn.words[1]);
                self.emit(
                    0x5d20_0000_0000_0000u64
                        | self.predicate
                        | (insn.bits(84, 3) as u64)
                        | ((insn.bits(81, 3) as u64) << 3)
                        | ((insn.bits(80, 1) as u64) << 6)
                        | ((insn.bits(24, 8) as u64) << 8)
                        | (250u64 << 20)
                        | ((insn.bits(76, 4) as u64) << 35)
                        | ((insn.bits(87, 3) as u64) << 39)
                        | ((insn.bits(90, 1) as u64) << 42)
                        | ((insn.bits(72, 1) as u64) << 43)
                        | ((insn.bits(73, 1) as u64) << 44)
                        | ((insn.bits(69, 2) as u64) << 45)
                        | ((insn.bits(74, 2) as u64) << 47)
                        | ((insn.bits(71, 1) as u64) << 49),
                );
                InsnFlow::Break
            }
            0x20b | 0x80b | 0xa0b | 0xc0b | 0x20c | 0x80c | 0xa0c | 0xc0c => {
                // FSETP / ISETP
                let floating = (opcode & 0x1ff) == 0xb;
                if !floating && insn.bits(72, 1) != 0 {
                    let ex_compare = insn.bits(76, 3);
                    let ex_combine = insn.bits(74, 2);
                    let ex_pp = insn.bits(87, 4);
                    let first = insn.bits(81, 3);
                    let second = insn.bits(84, 3);
                    let guard = self.native_predicate & 7;
                    if ex_compare == 0
                        || ex_compare == 7
                        || ex_combine > 2
                        || (first == second && first != 7)
                    {
                        return InsnFlow::Fail(index, "native extended integer comparison");
                    }
                    let ea = self.operand(0, false);
                    let eb = self.operand(1, false);
                    let sign = (insn.bits(73, 1) as u64) << 48;
                    let low =
                        ((insn.bits(68, 3) as u64) << 39) | ((insn.bits(71, 1) as u64) << 42);
                    let pred = self.predicate;
                    let emit_isetp =
                        |this: &mut Self, target: u32, x: u32, y: u32, cmp: u32, inp: u64, comb: u32| {
                            this.emit(
                                0x5b60_0000_0000_0000u64
                                    | pred
                                    | 7
                                    | ((target as u64) << 3)
                                    | ((x as u64) << 8)
                                    | ((y as u64) << 20)
                                    | inp
                                    | ((comb as u64) << 45)
                                    | sign
                                    | ((cmp as u64) << 49),
                            );
                        };
                    if (ex_compare == 2 || ex_compare == 5)
                        && second == 7
                        && ex_pp == 7
                        && ex_combine == 0
                    {
                        emit_isetp(
                            self,
                            first,
                            ea,
                            eb,
                            ex_compare,
                            low,
                            if ex_compare == 5 { 1 } else { 0 },
                        );
                        return InsnFlow::Break;
                    }
                    let mut scratch = 6u32;
                    while scratch == guard
                        || scratch == first
                        || scratch == second
                        || ((ex_pp & 7) != 7 && scratch == (ex_pp & 7))
                    {
                        scratch -= 1;
                    }
                    let from_scratch = (scratch as u64) << 39;
                    self.save_predicate(1u32 << scratch);
                    if ex_compare == 2 || ex_compare == 5 {
                        emit_isetp(
                            self,
                            scratch,
                            ea,
                            eb,
                            ex_compare,
                            low,
                            if ex_compare == 5 { 1 } else { 0 },
                        );
                    } else {
                        emit_isetp(self, scratch, ea, eb, 2, low, 0);
                        emit_isetp(
                            self,
                            scratch,
                            ea,
                            eb,
                            if ex_compare <= 3 { 1 } else { 4 },
                            from_scratch,
                            1,
                        );
                    }
                    if ex_pp != 7 || ex_combine != 0 {
                        self.emit(
                            0x5090_0000_0000_0000u64
                                | pred
                                | ((scratch as u64) << 3)
                                | 7
                                | ((scratch as u64) << 12)
                                | ((ex_combine as u64) << 24)
                                | ((ex_pp as u64) << 29)
                                | (7u64 << 39),
                        );
                    }
                    let second_first = first == guard;
                    let order = if second_first { [1u32, 0u32] } else { [0u32, 1u32] };
                    for output in order {
                        let target = if output != 0 { second } else { first };
                        if target != 7 {
                            emit_isetp(
                                self,
                                target,
                                255,
                                255,
                                2,
                                from_scratch | ((output as u64) << 42),
                                0,
                            );
                        }
                    }
                    self.restore_predicate(1u32 << scratch);
                    return InsnFlow::Break;
                }
                let a = self.operand(0, floating);
                let b = self.operand(1, floating);
                let combine = insn.bits(74, 2);
                if combine > 2 {
                    return InsnFlow::Fail(index, "native predicate combination");
                }
                let mut out = (if floating {
                    0x5bb0_0000_0000_0000u64
                } else {
                    0x5b60_0000_0000_0000u64
                }) | self.predicate
                    | (insn.bits(84, 3) as u64)
                    | ((insn.bits(81, 3) as u64) << 3)
                    | ((a as u64) << 8)
                    | ((b as u64) << 20)
                    | ((insn.bits(87, 3) as u64) << 39)
                    | ((insn.bits(90, 1) as u64) << 42)
                    | ((combine as u64) << 45);
                if floating {
                    out |= ((insn.bits(80, 1) as u64) << 47) | ((insn.bits(76, 4) as u64) << 48);
                } else {
                    out |= ((insn.bits(73, 1) as u64) << 48) | ((insn.bits(76, 3) as u64) << 49);
                }
                self.emit(out);
                InsnFlow::Break
            }
            0x212 | 0x812 | 0xa12 | 0xc12 => {
                // LOP3.LUT
                let lut = insn.bits(72, 8);
                let pred_target = insn.bits(81, 3);
                let pop = insn.bits(80, 1);
                let pp = insn.bits(87, 4);
                let combine_pp = pred_target != 7 && (pop != 0 || pp != 15);
                if (opcode == 0x212 && insn.bits(40, 24) != 0)
                    || (opcode == 0xa12 && insn.bits(62, 2) != 0)
                {
                    return InsnFlow::Fail(index, "native LUT/predicate mode");
                }
                let b = if opcode == 0x212 {
                    insn.bits(32, 8)
                } else if opcode == 0x812 {
                    self.mov_imm(251, insn.words[1]);
                    251
                } else if opcode == 0xc12 {
                    let ub = self.uniform_register(insn.bits(32, 8));
                    if ub == u32::MAX {
                        return InsnFlow::Fail(index, "native uniform logic source");
                    }
                    ub
                } else {
                    self.operand(1, false)
                };
                let a = insn.bits(24, 8);
                let c = insn.bits(64, 8);
                if !combine_pp {
                    self.emit(
                        0x5be0_0000_0000_0000u64
                            | self.predicate
                            | self.dest
                            | ((a as u64) << 8)
                            | ((b as u64) << 20)
                            | ((lut as u64) << 28)
                            | ((if pred_target == 7 { 0u64 } else { 3u64 }) << 36)
                            | ((c as u64) << 39)
                            | ((pred_target as u64) << 48),
                    );
                } else {
                    self.emit(
                        0x5be0_0000_0000_0000u64
                            | self.predicate
                            | 250
                            | ((a as u64) << 8)
                            | ((b as u64) << 20)
                            | ((lut as u64) << 28)
                            | ((c as u64) << 39)
                            | (7u64 << 48),
                    );
                    if self.dest != 255 {
                        self.copy_reg(self.dest as u32, 250);
                    }
                    self.emit(
                        0x5b60_0000_0000_0000u64
                            | self.predicate
                            | 7
                            | ((pred_target as u64) << 3)
                            | (250u64 << 8)
                            | (255u64 << 20)
                            | (((pp & 7) as u64) << 39)
                            | ((((pp >> 3) & 1) as u64) << 42)
                            | ((if pop != 0 { 0u64 } else { 1u64 }) << 45)
                            | (5u64 << 49),
                    );
                }
                InsnFlow::Break
            }
            0x213 | 0xa13 | 0xc13 => {
                // IABS
                if (insn.words[2] & !(if opcode == 0xc13 { 0x0800_0000 } else { 0 })) != 0 {
                    return InsnFlow::Fail(index, "native integer absolute mode");
                }
                let source = self.operand(1, false);
                self.emit(
                    0x5c10_0000_0000_0000u64
                        | self.predicate
                        | 250
                        | (255u64 << 8)
                        | ((source as u64) << 20)
                        | (1u64 << 48),
                );
                self.emit(
                    self.base(0x5c20_0000_0000_0000u64)
                        | ((source as u64) << 8)
                        | (250u64 << 20)
                        | (15u64 << 39)
                        | (1u64 << 48),
                );
                InsnFlow::Break
            }
            0x217 | 0x817 | 0xa17 | 0xc17 => {
                // IMNMX
                let w2_mask = !(0x0400_0200u32 | if opcode == 0xc17 { 0x0800_0000 } else { 0 });
                if (insn.words[2] & w2_mask) != 0x0380_0000
                    || (opcode != 0xa17 && opcode != 0x817 && insn.words[1] > 255)
                    || (opcode == 0xa17 && (!self.valid_cbuf() || insn.bits(62, 2) != 0))
                {
                    return InsnFlow::Fail(index, "native integer min/max mode");
                }
                let wide_immediate = opcode == 0x817 && insn.words[1] > 0x7ffff;
                let source = if opcode == 0xc17 {
                    self.uniform_register(insn.words[1])
                } else if opcode == 0xa17 {
                    self.operand(1, false)
                } else if wide_immediate {
                    250u32
                } else {
                    insn.words[1]
                };
                if source == u32::MAX {
                    return InsnFlow::Fail(index, "native uniform min/max operand");
                }
                if wide_immediate {
                    self.mov_imm(250, insn.words[1]);
                }
                self.emit(
                    self.base(if opcode == 0x817 && !wide_immediate {
                        0x3820_0000_0000_0000u64
                    } else {
                        0x5c20_0000_0000_0000u64
                    }) | ((insn.bits(24, 8) as u64) << 8)
                        | ((source as u64) << 20)
                        | ((insn.bits(87, 4) as u64) << 39)
                        | ((insn.bits(73, 1) as u64) << 48),
                );
                InsnFlow::Break
            }
            0x819 => {
                // SHF.HI immediate shift
                if (insn.words[2] & !255u32) == 0x0001_0200 && insn.words[1] <= 32 {
                    self.mov_imm(251, insn.words[1]);
                    self.emit(
                        self.base(0x5bf8_0000_0000_0000u64)
                            | ((insn.bits(24, 8) as u64) << 8)
                            | ((insn.bits(64, 8) as u64) << 39)
                            | (251u64 << 20)
                            | (2u64 << 37),
                    );
                    return InsnFlow::Break;
                }
                let is_signed = insn.bits(73, 2) == 2;
                if insn.bits(80, 1) == 0
                    && insn.bits(76, 1) == 0
                    && insn.bits(64, 8) == 255
                    && insn.bits(73, 2) == 3
                    && insn.bits(75, 1) == 0
                    && insn.words[1] <= 32
                {
                    self.emit(
                        self.base(0x3848_0000_0000_0000u64)
                            | ((insn.bits(24, 8) as u64) << 8)
                            | ((insn.words[1] as u64) << 20),
                    );
                    return InsnFlow::Break;
                }
                if insn.bits(80, 1) == 0
                    && insn.bits(76, 1) != 0
                    && insn.bits(64, 8) == 255
                    && (insn.bits(73, 2) == 3 || is_signed)
                    && insn.bits(75, 1) == 0
                    && insn.words[1] <= 32
                {
                    self.emit(
                        self.base(0x3828_0000_0000_0000u64)
                            | ((insn.bits(24, 8) as u64) << 8)
                            | ((insn.words[1] as u64) << 20),
                    );
                    return InsnFlow::Break;
                }
                if (insn.bits(73, 2) != 3 && !is_signed)
                    || insn.bits(75, 1) != 0
                    || insn.bits(80, 1) == 0
                    || insn.words[1] > 32
                {
                    return InsnFlow::Fail(index, "native funnel-shift mode");
                }
                let low = insn.bits(24, 8);
                let high = insn.bits(64, 8);
                let shift = insn.words[1];
                if insn.bits(76, 1) != 0 {
                    if low != 255 {
                        return InsnFlow::Fail(index, "native nonzero low right-shift word");
                    }
                    self.emit(
                        self.base(0x3828_0000_0000_0000u64)
                            | ((high as u64) << 8)
                            | ((shift as u64) << 20)
                            | ((is_signed as u64) << 48),
                    );
                } else {
                    if is_signed {
                        return InsnFlow::Fail(index, "native signed left funnel shift");
                    }
                    self.emit(
                        self.base(0x36f8_0000_0000_0000u64)
                            | ((low as u64) << 8)
                            | ((high as u64) << 39)
                            | ((shift as u64) << 20),
                    );
                }
                InsnFlow::Break
            }
            0xc11 => {
                // LEA Rd, Ra, URb, shift
                let b = self.uniform_register(insn.words[1]);
                if insn.bits(80, 1) != 0
                    && insn.bits(72, 1) == 0
                    && insn.bits(62, 2) == 0
                    && insn.bits(64, 8) == 255
                    && (insn.words[1] & !0xffu32) == 0
                    && b != u32::MAX
                {
                    let shift = (((32 - insn.bits(75, 5)) as u64) << 20)
                        | ((insn.bits(73, 1) as u64) << 48);
                    self.emit(
                        0x3828_0000_0000_0000u64
                            | self.predicate
                            | 250
                            | ((insn.bits(24, 8) as u64) << 8)
                            | shift,
                    );
                    self.emit(
                        self.base(0x5c10_0000_0000_0000u64) | (250u64 << 8) | ((b as u64) << 20),
                    );
                    return InsnFlow::Break;
                }
                if b == u32::MAX || (insn.words[2] & !0xf800u32) != 0x0f8e_00ff {
                    return self.lower_lea_low_word();
                }
                self.emit(
                    self.base(0x5c18_0000_0000_0000u64)
                        | ((insn.bits(24, 8) as u64) << 8)
                        | ((b as u64) << 20)
                        | ((insn.bits(75, 5) as u64) << 39),
                );
                InsnFlow::Break
            }
            0xa11 => {
                // LEA constant base
                if insn.bits(80, 1) != 0
                    && insn.bits(81, 3) == 7
                    && insn.bits(64, 8) == 255
                    && insn.bits(75, 5) != 0
                    && insn.bits(72, 1) == 0
                    && insn.bits(62, 2) == 0
                {
                    let b = self.operand(1, false);
                    self.emit(
                        0x3828_0000_0000_0000u64
                            | self.predicate
                            | 250
                            | ((insn.bits(24, 8) as u64) << 8)
                            | (((32 - insn.bits(75, 5)) as u64) << 20)
                            | ((insn.bits(73, 1) as u64) << 48),
                    );
                    if insn.bits(74, 1) == 0 {
                        self.emit(
                            self.base(0x5c10_0000_0000_0000u64)
                                | (250u64 << 8)
                                | ((b as u64) << 20),
                        );
                        return InsnFlow::Break;
                    }
                    self.emit(
                        0x5c10_0000_0000_0000u64
                            | self.predicate
                            | 250
                            | (250u64 << 8)
                            | ((b as u64) << 20),
                    );
                    let condition = insn.bits(87, 3);
                    let negate = insn.bits(90, 1);
                    if condition != 7 || negate == 0 {
                        self.mov_imm(252, 1);
                        self.emit(
                            0x5c10_0000_0000_0000u64
                                | ((((negate << 3) | condition) as u64) << 16)
                                | 250
                                | (250u64 << 8)
                                | (252u64 << 20),
                        );
                    }
                    self.emit(
                        self.base(0x5c10_0000_0000_0000u64) | (250u64 << 8) | (255u64 << 20),
                    );
                    return InsnFlow::Break;
                }
                if insn.bits(74, 1) != 0 {
                    let b = self.operand(1, false);
                    let shift = (((32 - insn.bits(75, 5)) as u64) << 20)
                        | ((insn.bits(73, 1) as u64) << 48);
                    self.emit(
                        0x3828_0000_0000_0000u64
                            | self.predicate
                            | 250
                            | ((insn.bits(24, 8) as u64) << 8)
                            | shift,
                    );
                    self.emit(
                        0x5c10_0000_0000_0000u64
                            | self.predicate
                            | 250
                            | (250u64 << 8)
                            | ((b as u64) << 20),
                    );
                    self.carry_value(insn.bits(87, 3), insn.bits(90, 1));
                    self.emit(
                        self.base(0x5c10_0000_0000_0000u64) | (250u64 << 8) | (253u64 << 20),
                    );
                    return InsnFlow::Break;
                }
                if insn.bits(72, 1) != 0 || insn.bits(80, 1) != 0 || insn.bits(62, 2) != 0 {
                    return InsnFlow::Fail(index, "native constant LEA carry mode");
                }
                let b = self.operand(1, false);
                self.emit(
                    self.base(0x5c18_0000_0000_0000u64)
                        | ((insn.bits(24, 8) as u64) << 8)
                        | ((b as u64) << 20)
                        | ((insn.bits(75, 5) as u64) << 39),
                );
                if insn.bits(81, 3) != 7 {
                    self.emit(
                        0x5b60_0000_0000_0000u64
                            | self.predicate
                            | 7
                            | ((insn.bits(81, 3) as u64) << 3)
                            | (self.dest << 8)
                            | ((b as u64) << 20)
                            | (7u64 << 39)
                            | (1u64 << 49),
                    );
                }
                InsnFlow::Break
            }
            0x211 | 0x811 => self.lower_lea_low_word(),
            0x210 | 0x810 | 0xa10 | 0xc10 => self.lower_iadd3(),
            0x845 | 0x906 => {
                // I2FP.F32 / I2F.F32 of a 32-bit immediate
                let is_signed = insn.bits(74, 1) != 0;
                if (insn.words[2] & !(0xc000u32 | 0x400u32)) != 0x0020_1000 || self.dest == 255 {
                    return InsnFlow::Fail(index, "native integer immediate conversion mode");
                }
                let value: i64 = if is_signed {
                    (insn.words[1] as i32) as i64
                } else {
                    insn.words[1] as i64
                };
                if value > (1 << 24) || value < -(1 << 24) {
                    return InsnFlow::Fail(index, "native integer immediate conversion range");
                }
                self.mov_imm(self.dest as u32, (value as f32).to_bits());
                InsnFlow::Break
            }
            _ => InsnFlow::Fail(index, "unsupported native opcode"),
        }
    }

    fn lower_hmma(&mut self) -> InsnFlow {
        let index = self.index;
        let insn = self.insn;
        let env_var = std::env::var("EDEN_NX2_TENSOR").ok();
        let mode = env_var.as_deref().unwrap_or("");
        let emulate_by_default = !cfg!(target_os = "android");
        let emulate = if env_var.is_some() {
            mode == "emulate"
        } else {
            emulate_by_default
        };
        let a = insn.bits(24, 8);
        let b = insn.bits(32, 8);
        let c = insn.bits(64, 8);
        if (insn.words[1] & !0xffu32) != 0
            || (insn.words[2] & !0x8ffu32) > 0x800
            || self.dest + 2 > 246
            || a + 4 > 246
            || b + 2 > 246
            || (c != 255 && c + 2 > 246)
        {
            return InsnFlow::Fail(index, "native matrix multiply mode");
        }
        if mode == "stub" {
            for row in 0..2u32 {
                if c == 255 {
                    self.mov_imm((self.dest as u32) + row, 0);
                } else if (c as u64) != self.dest {
                    self.copy_reg((self.dest as u32) + row, c + row);
                }
            }
            return InsnFlow::Break;
        }
        if mode == "fast" && self.options.support_cooperative_matrix {
            if insn.bits(12, 4) != 7 {
                return InsnFlow::Fail(
                    index,
                    "native matrix multiply requires unconditional participation",
                );
            }
            let register_limit = self.scratch_limit;
            if (insn.words[3] & 0xc000_01ff) != 0
                || self.dest % 2 != 0
                || a % 4 != 0
                || b % 2 != 0
                || (c != 255 && c % 2 != 0)
                || (self.dest as u32) + 2 > register_limit
                || a + 4 > register_limit
                || b + 2 > register_limit
                || (c != 255 && c + 2 > register_limit)
            {
                return InsnFlow::Fail(index, "native matrix multiply encoding or register span");
            }
            self.emit(
                (0x5D3u64 << 52)
                    | self.predicate
                    | ((c as u64) << 39)
                    | ((b as u64) << 20)
                    | ((a as u64) << 8)
                    | self.dest,
            );
            return InsnFlow::Break;
        }
        if self.options.native_redux && emulate && self.native_predicate == 7 {
            let form = insn.words[2] & !0xffu32;
            if form == 0 || form == 0x800 {
                let depth_is_8 = if form == 0 { 1u64 } else { 0u64 };
                let a_count = if form == 0 { 2u32 } else { 4u32 };
                let b_count = if form == 0 { 1u32 } else { 2u32 };
                if (insn.words[1] & !0xffu32) == 0
                    && (self.dest & 1) == 0
                    && (a & (a_count - 1)) == 0
                    && a + a_count <= 246
                    && (b & (b_count - 1)) == 0
                    && b + b_count <= 246
                    && (c == 255 || (c & 1) == 0)
                {
                    self.emit(
                        (0x5D3u64 << 52)
                            | self.predicate
                            | (depth_is_8 << 48)
                            | ((c as u64) << 39)
                            | ((b as u64) << 20)
                            | ((a as u64) << 8)
                            | self.dest,
                    );
                    return InsnFlow::Break;
                }
            }
        }
        if !emulate {
            return InsnFlow::Fail(
                index,
                "native matrix multiply (EDEN_NX2_TENSOR is not emulate)",
            );
        }
        let pred = self.predicate;
        if self.hmma_f32_registers_free {
            let form = insn.words[2] & !0xffu32;
            let depth = if form == 0 { 8u32 } else { 16u32 };
            let a_count = depth / 4;
            let b_count = depth / 8;
            if self.native_predicate != 7
                || (form != 0 && form != 0x800)
                || (insn.words[1] & !0xffu32) != 0
                || (self.dest & 1) != 0
                || (a & (a_count - 1)) != 0
                || a + a_count > 246
                || (b & (b_count - 1)) != 0
                || b + b_count > 246
                || (c != 255 && (c & 1) != 0)
            {
                return InsnFlow::Fail(index, "native half matrix multiply mode");
            }
            let emit_add = |this: &mut Self, target: u32, lhs: u32, rhs: u32| {
                this.emit(
                    0x5c10_0000_0000_0000u64
                        | pred
                        | (target as u64)
                        | ((lhs as u64) << 8)
                        | ((rhs as u64) << 20),
                );
            };
            let emit_shuffle_lane = |this: &mut Self, target: u32, source: u32, lane: u32| {
                this.emit(
                    0xef10_0000_0000_0000u64
                        | pred
                        | (target as u64)
                        | ((source as u64) << 8)
                        | ((lane as u64) << 20)
                        | (1u64 << 29)
                        | (0x1fu64 << 34)
                        | (7u64 << 48),
                );
            };
            let emit_round_half = |this: &mut Self, reg: u32| {
                this.emit(
                    0x5ca8_0000_0000_0000u64
                        | pred
                        | (reg as u64)
                        | (1u64 << 8)
                        | (2u64 << 10)
                        | ((reg as u64) << 20),
                );
            };
            let emit_fma = |this: &mut Self, target: u32, lhs: u32, rhs: u32| {
                this.emit(
                    0x5980_0000_0000_0000u64
                        | pred
                        | (target as u64)
                        | ((lhs as u64) << 8)
                        | ((rhs as u64) << 20)
                        | ((target as u64) << 39),
                );
            };
            for row in 0..2u32 {
                for col in 0..2u32 {
                    self.extract_half(
                        HalfSource {
                            reg: if c == 255 { 255 } else { c + row },
                            swizzle: 0,
                            absolute: false,
                            negate: false,
                        },
                        col,
                        240 + row * 2 + col,
                    );
                }
            }
            self.emit(0xf0c8_0000_0000_0000u64 | pred | 250);
            self.emit(0x0400_0000_0000_0000u64 | pred | 251 | (250u64 << 8) | (0x1cu64 << 20));
            self.emit(0x0400_0000_0000_0000u64 | pred | 252 | (250u64 << 8) | (3u64 << 20));
            self.emit(0x3848_0000_0000_0000u64 | pred | 252 | (252u64 << 8) | (3u64 << 20));
            for pair in 0..(depth / 2) {
                self.mov_imm(253, pair & 3);
                emit_add(self, 254, 252, 253);
                emit_add(self, 253, 251, 253);
                emit_shuffle_lane(self, 244, a + if pair >= 4 { 2 } else { 0 }, 253);
                emit_shuffle_lane(self, 245, a + if pair >= 4 { 3 } else { 1 }, 253);
                emit_shuffle_lane(self, 246, b + pair / 4, 254);
                self.mov_imm(253, 4);
                emit_add(self, 254, 254, 253);
                emit_shuffle_lane(self, 247, b + pair / 4, 254);
                for half in 0..2u32 {
                    self.extract_half(
                        HalfSource {
                            reg: 246,
                            swizzle: 0,
                            absolute: false,
                            negate: false,
                        },
                        half,
                        253,
                    );
                    self.extract_half(
                        HalfSource {
                            reg: 247,
                            swizzle: 0,
                            absolute: false,
                            negate: false,
                        },
                        half,
                        254,
                    );
                    for row in 0..2u32 {
                        self.extract_half(
                            HalfSource {
                                reg: 244 + row,
                                swizzle: 0,
                                absolute: false,
                                negate: false,
                            },
                            half,
                            250,
                        );
                        emit_fma(self, 240 + row * 2, 250, 253);
                        emit_fma(self, 241 + row * 2, 250, 254);
                    }
                }
                if (pair & 3) == 3 {
                    for reg in 240..244u32 {
                        emit_round_half(self, reg);
                        if pair + 1 < depth / 2 {
                            self.extract_half(
                                HalfSource {
                                    reg,
                                    swizzle: 2,
                                    absolute: false,
                                    negate: false,
                                },
                                0,
                                reg,
                            );
                        }
                    }
                }
            }
            for row in 0..2u32 {
                self.emit(
                    0x5c18_0000_0000_0000u64
                        | pred
                        | (self.dest + (row as u64))
                        | (((241 + row * 2) as u64) << 8)
                        | (((240 + row * 2) as u64) << 20)
                        | (16u64 << 39),
                );
            }
            return InsnFlow::Break;
        }
        let emit_shuffle = |this: &mut Self, target: u32, source_reg: u32| {
            this.emit(
                0xef10_0000_0000_0000u64
                    | pred
                    | (target as u64)
                    | ((source_reg as u64) << 8)
                    | (246u64 << 20)
                    | (1u64 << 29)
                    | (31u64 << 34)
                    | (7u64 << 48),
            );
        };
        let emit_lane_a = |this: &mut Self, i: u32| {
            this.emit(0xf0c8_0000_0000_0000u64 | pred | 246);
            this.emit(0x0400_0000_0000_0000u64 | pred | 246 | (246u64 << 8) | (0x1cu64 << 20));
            if i != 0 {
                this.emit(
                    0x1c00_0000_0000_0000u64 | pred | 246 | (246u64 << 8) | ((i as u64) << 20),
                );
            }
        };
        let emit_lane_b = |this: &mut Self, add: u32| {
            this.emit(0xf0c8_0000_0000_0000u64 | pred | 246);
            this.emit(0x0400_0000_0000_0000u64 | pred | 246 | (246u64 << 8) | (3u64 << 20));
            this.emit(0x3848_0000_0000_0000u64 | pred | 246 | (246u64 << 8) | (3u64 << 20));
            if add != 0 {
                this.emit(
                    0x1c00_0000_0000_0000u64 | pred | 246 | (246u64 << 8) | ((add as u64) << 20),
                );
            }
        };
        let emit_hfma2 = |this: &mut Self, accumulator: u32, swizzle_a: u32, pair: u32| {
            this.emit(
                0x5d00_0000_0000_0000u64
                    | pred
                    | (accumulator as u64)
                    | (251u64 << 8)
                    | ((pair as u64) << 20)
                    | ((accumulator as u64) << 39)
                    | ((swizzle_a as u64) << 47),
            );
        };
        for row in 0..2u32 {
            if c == 255 {
                self.mov_imm(252 + row, 0);
            } else {
                self.copy_reg(252 + row, c + row);
            }
        }
        for i in 0..4u32 {
            for k_block in 0..2u32 {
                emit_lane_b(self, i);
                emit_shuffle(self, 247, b + k_block);
                emit_lane_b(self, 4 + i);
                emit_shuffle(self, 248, b + k_block);
                self.emit(
                    0x0400_0000_0000_0000u64 | pred | 249 | (247u64 << 8) | (0xffffu64 << 20),
                );
                self.emit(
                    0x5c18_0000_0000_0000u64
                        | pred
                        | 249
                        | (248u64 << 8)
                        | (249u64 << 20)
                        | (16u64 << 39),
                );
                self.emit(0x3828_0000_0000_0000u64 | pred | 250 | (247u64 << 8) | (16u64 << 20));
                self.emit(
                    0x0400_0000_0000_0000u64
                        | pred
                        | 248
                        | (248u64 << 8)
                        | (0xffff_0000u64 << 20),
                );
                self.emit(0x5c10_0000_0000_0000u64 | pred | 250 | (250u64 << 8) | (248u64 << 20));
                for row in 0..2u32 {
                    emit_lane_a(self, i);
                    emit_shuffle(self, 251, a + k_block * 2 + row);
                    emit_hfma2(self, 252 + row, 2, 249);
                    emit_hfma2(self, 252 + row, 3, 250);
                }
            }
        }
        for row in 0..2u32 {
            self.copy_reg((self.dest as u32) + row, 252 + row);
        }
        InsnFlow::Break
    }

    fn lower_lea_low_word(&mut self) -> InsnFlow {
        let index = self.index;
        let insn = self.insn;
        let opcode = self.opcode;
        if insn.bits(80, 1) != 0 {
            if opcode == 0xc11 {
                return InsnFlow::Fail(index, "native uniform high effective address mode");
            }
            let c = insn.bits(64, 8);
            if insn.bits(72, 1) != 0
                || insn.bits(81, 3) != 7
                || (c != 255 && (opcode != 0x211 || insn.bits(73, 1) != 0 || c >= 250))
                || (opcode == 0x211 && insn.bits(62, 2) != 0)
            {
                return InsnFlow::Fail(index, "native high effective address mode");
            }
            let mut b = insn.bits(32, 8);
            if opcode == 0x811 {
                b = if insn.words[1] != 0 { 251 } else { 255 };
                if b == 251 {
                    self.mov_imm(251, insn.words[1]);
                }
            }
            let shift =
                (((32 - insn.bits(75, 5)) as u64) << 20) | ((insn.bits(73, 1) as u64) << 48);
            if c != 255 {
                self.emit(
                    0x3828_0000_0000_0000u64
                        | self.predicate
                        | 250
                        | ((insn.bits(24, 8) as u64) << 8)
                        | shift,
                );
                self.emit(
                    0x3848_0000_0000_0000u64
                        | self.predicate
                        | 252
                        | ((c as u64) << 8)
                        | ((insn.bits(75, 5) as u64) << 20),
                );
                self.emit(
                    0x5c40_0000_0000_0000u64
                        | self.predicate
                        | 250
                        | (250u64 << 8)
                        | (252u64 << 20)
                        | (1u64 << 41),
                );
                self.emit(
                    0x5c10_0000_0000_0000u64
                        | self.predicate
                        | 250
                        | (250u64 << 8)
                        | ((b as u64) << 20),
                );
                if insn.bits(74, 1) != 0 {
                    let condition = insn.bits(87, 3);
                    let negate = insn.bits(90, 1);
                    if condition != 7 || negate == 0 {
                        self.mov_imm(252, 1);
                        self.emit(
                            0x5c10_0000_0000_0000u64
                                | ((((negate << 3) | condition) as u64) << 16)
                                | 250
                                | (250u64 << 8)
                                | (252u64 << 20),
                        );
                    }
                }
                self.emit(self.base(0x5c10_0000_0000_0000u64) | (250u64 << 8) | (255u64 << 20));
            } else if b == 255 {
                self.emit(
                    self.base(0x3828_0000_0000_0000u64) | ((insn.bits(24, 8) as u64) << 8) | shift,
                );
            } else {
                self.emit(
                    0x3828_0000_0000_0000u64
                        | self.predicate
                        | 250
                        | ((insn.bits(24, 8) as u64) << 8)
                        | shift,
                );
                self.emit(
                    self.base(0x5c10_0000_0000_0000u64) | (250u64 << 8) | ((b as u64) << 20),
                );
            }
            return InsnFlow::Break;
        }
        let carry_out = insn.bits(81, 3);
        if opcode == 0x211 && carry_out != 7 {
            let shift = insn.bits(75, 5);
            if self.native_predicate != 7
                || (insn.words[1] & !0xffu32) != 0
                || insn.words[2] != (0x0780_00ff | (shift << 11) | (carry_out << 17))
            {
                return InsnFlow::Fail(index, "native uniform LEA carry mode");
            }
            let b = insn.bits(32, 8);
            if !self.rewritten_uniform {
                self.emit(
                    self.base(0x5c18_0000_0000_0000u64)
                        | ((insn.bits(24, 8) as u64) << 8)
                        | ((b as u64) << 20)
                        | ((shift as u64) << 39),
                );
                self.emit(
                    0x5b60_0000_0000_0000u64
                        | self.predicate
                        | 7
                        | ((carry_out as u64) << 3)
                        | (self.dest << 8)
                        | ((b as u64) << 20)
                        | (7u64 << 39)
                        | (1u64 << 49),
                );
                return InsnFlow::Break;
            }
            let temporary = 6 - carry_out;
            let mask = 1u32 << temporary;
            self.emit(
                0x5c18_0000_0000_0000u64
                    | self.predicate
                    | 250
                    | ((insn.bits(24, 8) as u64) << 8)
                    | ((b as u64) << 20)
                    | ((shift as u64) << 39),
            );
            self.save_predicate(mask);
            self.emit(
                0x5b60_0000_0000_0000u64
                    | self.predicate
                    | 7
                    | ((temporary as u64) << 3)
                    | (250u64 << 8)
                    | ((b as u64) << 20)
                    | (7u64 << 39)
                    | (1u64 << 49),
            );
            self.emit(
                0x38e8_0000_0007_0000u64 | 239 | (239u64 << 8) | ((mask as u64) << 20),
            );
            self.restore_predicate(mask);
            self.emit(self.base(0x5c98_0000_0000_0000u64) | (15u64 << 39) | (250u64 << 20));
            return InsnFlow::Break;
        }
        if insn.bits(74, 1) != 0
            || insn.bits(80, 1) != 0
            || insn.bits(81, 3) != 7
            || (opcode == 0x211 && insn.bits(62, 1) != 0)
            || (opcode == 0xc11 && insn.bits(62, 2) != 0)
        {
            return InsnFlow::Fail(index, "native LEA carry/high mode");
        }
        let mut b = insn.bits(32, 8);
        if opcode == 0x811 {
            self.mov_imm(251, insn.words[1]);
            b = 251;
        }
        if opcode == 0xc11 {
            b = self.operand(1, false);
            if let Some(err) = self.operand_error {
                return InsnFlow::Fail(index, err);
            }
        }
        self.emit(
            self.base(0x5c18_0000_0000_0000u64)
                | ((insn.bits(24, 8) as u64) << 8)
                | ((b as u64) << 20)
                | ((insn.bits(75, 5) as u64) << 39)
                | ((if opcode == 0x211 {
                    insn.bits(63, 1) as u64
                } else {
                    0
                }) << 48),
        );
        InsnFlow::Break
    }

    fn lower_iadd3(&mut self) -> InsnFlow {
        let index = self.index;
        let insn = self.insn;
        let opcode = self.opcode;

        if matches!(opcode, 0x210 | 0x810 | 0xa10)
            && insn.bits(64, 8) == 255
            && insn.bits(73, 1) == 0
            && insn.bits(75, 2) == 0
            && insn.bits(84, 3) == 7
            && (insn.bits(77, 4) == 15 || (insn.bits(74, 1) != 0 && insn.bits(77, 4) == 7))
            && insn.bits(72, 1) == 0
            && (insn.bits(81, 3) != 7 || insn.bits(74, 1) != 0)
            && (opcode == 0x810 || insn.bits(63, 1) == 0)
        {
            let carry_in = insn.bits(74, 1) != 0;
            let carry_out = insn.bits(81, 3);
            let a = insn.bits(24, 8);
            if (carry_in && carry_out != 7)
                || (opcode == 0x210 && (insn.words[1] & !0xffu32) != 0)
                || (opcode == 0xa10 && !self.valid_cbuf())
                || (self.rewritten_uniform && carry_out != 7 && carry_out > 1)
                || (self.rewritten_uniform
                    && carry_in
                    && insn.bits(87, 3) > 1
                    && insn.bits(87, 3) != 7)
            {
                return InsnFlow::Fail(index, "native integer carry mode");
            }
            if opcode == 0x810 {
                self.emit(
                    0x1c00_0000_0000_0000u64
                        | self.predicate
                        | 250
                        | ((a as u64) << 8)
                        | ((insn.words[1] as u64) << 20),
                );
            } else if opcode == 0xa10 {
                let b = self.operand(1, false);
                self.emit(
                    0x5c10_0000_0000_0000u64
                        | self.predicate
                        | 250
                        | ((a as u64) << 8)
                        | ((b as u64) << 20),
                );
            } else {
                self.emit(
                    0x5c10_0000_0000_0000u64
                        | self.predicate
                        | 250
                        | ((a as u64) << 8)
                        | ((insn.bits(32, 8) as u64) << 20),
                );
            }
            if !carry_in {
                let target = if self.rewritten_uniform {
                    6 - carry_out
                } else {
                    carry_out
                };
                let mask = 1u32 << target;
                if self.rewritten_uniform {
                    self.save_predicate(mask);
                }
                self.emit(
                    0x5b60_0000_0000_0000u64
                        | self.predicate
                        | 7
                        | ((target as u64) << 3)
                        | (250u64 << 8)
                        | ((a as u64) << 20)
                        | (7u64 << 39)
                        | (1u64 << 49),
                );
                if self.rewritten_uniform {
                    self.emit(
                        0x38e8_0000_0007_0000u64 | 239 | (239u64 << 8) | ((mask as u64) << 20),
                    );
                    self.restore_predicate(mask);
                }
                self.emit(self.base(0x5c98_0000_0000_0000u64) | (15u64 << 39) | (250u64 << 20));
                return InsnFlow::Break;
            }
            let condition = insn.bits(87, 3);
            let source = if self.rewritten_uniform && condition != 7 {
                6 - condition
            } else {
                condition
            };
            let mask = 1u32 << source;
            self.mov_imm(252, 1);
            if self.rewritten_uniform && condition != 7 {
                self.save_predicate(mask);
                self.emit(
                    0x38f0_0000_0007_0000u64 | (239u64 << 8) | ((mask as u64) << 20),
                );
            }
            self.emit(
                0x5ca0_0000_0000_0000u64
                    | self.predicate
                    | 251
                    | (252u64 << 8)
                    | (255u64 << 20)
                    | ((source as u64) << 39)
                    | ((insn.bits(90, 1) as u64) << 42),
            );
            if self.rewritten_uniform && condition != 7 {
                self.restore_predicate(mask);
            }
            if insn.bits(77, 4) == 7 {
                self.emit(
                    0x5c10_0000_0000_0000u64
                        | self.predicate
                        | 250
                        | (250u64 << 8)
                        | (251u64 << 20),
                );
                self.emit(self.base(0x5c10_0000_0000_0000u64) | (250u64 << 8) | (252u64 << 20));
            } else {
                self.emit(self.base(0x5c10_0000_0000_0000u64) | (250u64 << 8) | (251u64 << 20));
            }
            return InsnFlow::Break;
        }

        let w1_allowed = if opcode == 0x210 {
            0xffu32 | 0x8000_0000
        } else {
            0xffff_ffffu32
        };
        if (insn.words[1] & !w1_allowed) == 0
            && insn.bits(72, 2) == 0
            && insn.bits(81, 3) != 7
            && insn.bits(74, 1) == 0
            && insn.bits(77, 4) == 15
            && insn.bits(87, 4) == 15
        {
            let first_output = insn.bits(81, 3);
            let second_output = insn.bits(84, 3);
            if self.rewritten_uniform || first_output == second_output {
                return InsnFlow::Fail(index, "native integer carry mode");
            }
            let negate_b = opcode != 0x810 && insn.bits(63, 1) != 0;
            let negate_c = insn.bits(75, 1) != 0;
            let a = insn.bits(24, 8);
            let mut b = if opcode == 0x210 {
                insn.bits(32, 8)
            } else {
                self.operand(1, false)
            };
            let mut c = insn.bits(64, 8);
            let pred = self.predicate;
            if negate_b {
                self.emit(
                    0x0400_0000_0000_0000u64
                        | pred
                        | 251
                        | ((b as u64) << 8)
                        | (0xffff_ffffu64 << 20)
                        | (2u64 << 53),
                );
                b = 251;
            }
            if negate_c {
                self.emit(
                    0x0400_0000_0000_0000u64
                        | pred
                        | 252
                        | ((c as u64) << 8)
                        | (0xffff_ffffu64 << 20)
                        | (2u64 << 53),
                );
                c = 252;
            }
            let emit_accumulate = |this: &mut Self, source: u32| {
                this.emit(
                    0x5c10_0000_0000_0000u64
                        | pred
                        | 253
                        | (253u64 << 8)
                        | ((source as u64) << 20)
                        | (1u64 << 47),
                );
                this.emit(
                    0x5c10_0000_0000_0000u64
                        | pred
                        | 254
                        | (254u64 << 8)
                        | (255u64 << 20)
                        | (1u64 << 43),
                );
            };
            self.emit(
                0x5c10_0000_0000_0000u64
                    | pred
                    | 253
                    | ((a as u64) << 8)
                    | ((b as u64) << 20)
                    | (1u64 << 47),
            );
            self.emit(
                0x5c10_0000_0000_0000u64 | pred | 254 | (255u64 << 8) | (255u64 << 20) | (1u64 << 43),
            );
            if c != 255 {
                emit_accumulate(self, c);
            }
            if negate_b || negate_c {
                self.mov_imm(250, u32::from(negate_b) + u32::from(negate_c));
                emit_accumulate(self, 250);
            }
            if self.dest != 255 {
                self.emit(self.base(0x5c98_0000_0000_0000u64) | (15u64 << 39) | (253u64 << 20));
            }
            let guard_first =
                (self.native_predicate & 7) != 7 && first_output == (self.native_predicate & 7);
            let order = if guard_first { [1u32, 0u32] } else { [0u32, 1u32] };
            for output in order {
                let target = if output != 0 {
                    second_output
                } else {
                    first_output
                };
                if target == 7 {
                    continue;
                }
                self.mov_imm(250, output + 1);
                self.emit(
                    0x5b60_0000_0000_0000u64
                        | pred
                        | 7
                        | ((target as u64) << 3)
                        | (254u64 << 8)
                        | (250u64 << 20)
                        | (7u64 << 39)
                        | (6u64 << 49),
                );
            }
            return InsnFlow::Break;
        }

        if insn.bits(74, 1) != 0 && insn.bits(72, 2) == 0 {
            let carry2 = insn.bits(77, 4);
            if insn.bits(81, 3) != 7
                || insn.bits(84, 3) != 7
                || self.rewritten_uniform
                || (opcode == 0x210 && (insn.words[1] & !0x8000_00ffu32) != 0)
                || (opcode == 0xa10 && !self.valid_cbuf())
            {
                return InsnFlow::Fail(index, "native integer carry mode");
            }
            let a = insn.bits(24, 8);
            let mut b = if opcode == 0x210 {
                insn.bits(32, 8)
            } else {
                self.operand(1, false)
            };
            let mut c = insn.bits(64, 8);
            let pred = self.predicate;
            if opcode != 0x810 && insn.bits(63, 1) != 0 {
                self.emit(
                    0x0400_0000_0000_0000u64
                        | pred
                        | 251
                        | ((b as u64) << 8)
                        | (0xffff_ffffu64 << 20)
                        | (2u64 << 53),
                );
                b = 251;
            }
            if insn.bits(75, 1) != 0 {
                self.emit(
                    0x0400_0000_0000_0000u64
                        | pred
                        | 252
                        | ((c as u64) << 8)
                        | (0xffff_ffffu64 << 20)
                        | (2u64 << 53),
                );
                c = 252;
            }
            self.emit(
                0x5c10_0000_0000_0000u64 | pred | 250 | ((a as u64) << 8) | ((b as u64) << 20),
            );
            self.emit(
                0x5c10_0000_0000_0000u64 | pred | 251 | (250u64 << 8) | ((c as u64) << 20),
            );
            self.carry_value(insn.bits(87, 3), insn.bits(90, 1));
            if carry2 != 15 {
                self.emit(
                    0x5c10_0000_0000_0000u64 | pred | 251 | (251u64 << 8) | (253u64 << 20),
                );
                self.carry_value(insn.bits(77, 3), insn.bits(80, 1));
            }
            self.emit(self.base(0x5c10_0000_0000_0000u64) | (251u64 << 8) | (253u64 << 20));
            return InsnFlow::Break;
        }

        if opcode == 0xa10 && insn.bits(81, 3) != 7 {
            if insn.bits(64, 8) != 255
                || insn.bits(73, 4) != 0
                || insn.bits(84, 7) != 0x7f
                || insn.bits(77, 4) != 15
                || insn.bits(63, 1) != 0
                || insn.bits(72, 1) != 0
            {
                return InsnFlow::Fail(index, "native constant add carry mode");
            }
            let b = self.operand(1, false);
            self.emit(
                self.base(0x5c10_0000_0000_0000u64)
                    | ((insn.bits(24, 8) as u64) << 8)
                    | ((b as u64) << 20),
            );
            self.emit(
                0x5b60_0000_0000_0000u64
                    | self.predicate
                    | 7
                    | ((insn.bits(81, 3) as u64) << 3)
                    | (self.dest << 8)
                    | ((b as u64) << 20)
                    | (7u64 << 39)
                    | (1u64 << 49),
            );
            return InsnFlow::Break;
        }

        if opcode == 0xa10 && insn.bits(74, 1) != 0 {
            if insn.bits(24, 8) != 255 || (insn.words[2] & !0x0780_0000u32) != 0x007f_e4ff {
                return InsnFlow::Fail(index, "native extended constant add mode");
            }
            let b = self.operand(1, false);
            self.mov_imm(250, 1);
            self.emit(
                0x5ca0_0000_0000_0000u64
                    | self.predicate
                    | 250
                    | (250u64 << 8)
                    | (255u64 << 20)
                    | ((insn.bits(87, 3) as u64) << 39)
                    | ((insn.bits(90, 1) as u64) << 42),
            );
            self.emit(self.base(0x5c10_0000_0000_0000u64) | ((b as u64) << 8) | (250u64 << 20));
            return InsnFlow::Break;
        }

        let negate_b = opcode != 0x810 && insn.bits(63, 1) != 0;
        if negate_b && insn.bits(72, 1) != 0 {
            return InsnFlow::Fail(index, "native integer add modifiers");
        }
        if insn.bits(64, 8) != 255
            && (insn.bits(73, 4) & !4u32) == 0
            && insn.bits(77, 7) == 0x7f
            && insn.bits(84, 7) == 0x7f
        {
            let b = self.operand(1, false);
            self.emit(
                0x5c10_0000_0000_0000u64
                    | self.predicate
                    | 250
                    | ((insn.bits(24, 8) as u64) << 8)
                    | ((b as u64) << 20)
                    | ((negate_b as u64) << 48)
                    | ((insn.bits(72, 1) as u64) << 49),
            );
            self.emit(
                self.base(0x5c10_0000_0000_0000u64)
                    | (250u64 << 8)
                    | ((insn.bits(64, 8) as u64) << 20)
                    | ((insn.bits(75, 1) as u64) << 48),
            );
            return InsnFlow::Break;
        }
        if insn.bits(64, 8) != 255
            || insn.bits(73, 1) != 0
            || insn.bits(77, 7) != 0x7f
            || insn.bits(84, 7) != 0x7f
        {
            return InsnFlow::Fail(index, "native integer carry/third source");
        }
        if opcode == 0xa10 || opcode == 0xc10 {
            if opcode == 0xc10 && (insn.words[1] & !0x8000_003fu32) != 0 {
                return InsnFlow::Fail(index, "native uniform add operand");
            }
            let b = self.operand(1, false);
            self.emit(
                self.base(0x5c10_0000_0000_0000u64)
                    | ((insn.bits(24, 8) as u64) << 8)
                    | ((b as u64) << 20)
                    | ((insn.bits(63, 1) as u64) << 48)
                    | ((insn.bits(72, 1) as u64) << 49),
            );
        } else if opcode == 0x210 {
            if (insn.words[1] & !0x8000_00ffu32) != 0 {
                return InsnFlow::Fail(index, "native integer add register modifiers");
            }
            self.emit(
                self.base(0x5c10_0000_0000_0000u64)
                    | ((insn.bits(24, 8) as u64) << 8)
                    | ((insn.bits(32, 8) as u64) << 20)
                    | ((insn.bits(63, 1) as u64) << 48)
                    | ((insn.bits(72, 1) as u64) << 49),
            );
        } else {
            self.emit(
                self.base(0x1c00_0000_0000_0000u64)
                    | ((insn.bits(24, 8) as u64) << 8)
                    | ((insn.words[1] as u64) << 20)
                    | ((insn.bits(72, 1) as u64) << 56),
            );
        }
        InsnFlow::Break
    }
}

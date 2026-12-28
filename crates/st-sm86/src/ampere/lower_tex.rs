//! Texture opcodes: TXD (`0xb6c`, `0xf6c`), TXQ (`0x370`, `0xb6f`), TLD (`0xf66`, `0xb66`),
//! TMML (`0xb69`), TLD4 (`0xb63`, `0xf63`, `0x364`), and TEX (`0xf60`, `0x361`, `0xb60`).

use crate::ampere::{
    lower::{InsnFlow, LowerCtx},
    lower_group_disabled,
};

impl<'a> LowerCtx<'a> {
    pub(crate) fn lower_tex(&mut self) -> InsnFlow {
        let index = self.index;
        let insn = self.insn;
        let opcode = self.opcode;

        match opcode {
            0xb6c => {
                // TXD 2D or ARRAY_2D, arbitrary channel mask.
                let binding = insn.bits(54, 5);
                let offset = insn.bits(40, 14);
                let coordinates = insn.bits(24, 8);
                let derivatives = insn.bits(32, 8);
                let dimension = insn.bits(61, 3);
                let high = insn.bits(64, 8);
                let mask = insn.bits(72, 4);
                let channels = mask.count_ones();
                if (insn.words[2] & !(0xfffu32 | (1u32 << 26))) != 0x001e_0000
                    || mask == 0
                    || insn.bits(59, 2) != 0
                    || (dimension != 1 && dimension != 5)
                    || binding >= 18
                    || offset > 0x1fff
                    || (channels > 1 && (self.dest & 1) != 0)
                    || self.dest >= 248
                    || (channels <= 2 && high != 255)
                    || (high != 255 && ((channels > 3 && (high & 1) != 0) || high >= 248))
                    || coordinates >= 248
                    || derivatives >= 247
                {
                    return InsnFlow::Fail(index, "native gradient texture mode");
                }
                if self.result.required_texture_buffer != u32::MAX
                    && self.result.required_texture_buffer != binding
                {
                    return InsnFlow::Fail(index, "native texture descriptor buffer conflict");
                }
                self.result.required_texture_buffer = binding;
                let consecutive = channels <= 2 || high == (self.dest as u32) + 2;
                let target = if consecutive { self.dest } else { 248u64 };
                self.emit(
                    0xde00_0000_0000_0000u64
                        | self.predicate
                        | target
                        | ((coordinates as u64) << 8)
                        | ((derivatives as u64) << 20)
                        | ((if dimension == 5 { 3u64 } else { 2u64 }) << 28)
                        | ((mask as u64) << 31)
                        | ((offset as u64) << 36)
                        | ((insn.bits(90, 1) as u64) << 49)
                        | (7u64 << 51),
                );
                if !consecutive {
                    for i in 0..channels {
                        if i >= 2 && high == 255 {
                            break;
                        }
                        let to = if i < 2 {
                            (self.dest as u32) + i
                        } else {
                            high + (i - 2)
                        };
                        if to != 255 {
                            self.copy_reg(to, 248 + i);
                        }
                    }
                }
                InsnFlow::Break
            }
            0xf6c => {
                // TXD 2D or ARRAY_2D with uniform-register bindless handle (URc at bits 40-45).
                let coordinates = insn.bits(24, 8);
                let derivatives = insn.bits(32, 8);
                let handle = self.uniform_register(insn.bits(40, 6));
                let dimension = insn.bits(61, 3);
                let high = insn.bits(64, 8);
                let mask = insn.bits(72, 4);
                let channels = mask.count_ones();
                let coord_regs = if dimension == 5 { 3u32 } else { 2u32 };
                let limit = self.scratch_limit;
                if (insn.words[1] & 0x1fff_c000) != 0
                    || (insn.words[2] & !(0xfffu32 | (1u32 << 26))) != 0x081e_0000
                    || insn.bits(96, 9) != 0
                    || mask == 0
                    || (dimension != 1 && dimension != 5)
                    || handle == u32::MAX
                    || handle == 255
                    || coordinates >= limit
                    || coordinates + coord_regs > limit
                    || derivatives >= limit
                    || derivatives + 4 > limit
                    || (self.dest != 255 && (self.dest as u32) + channels.min(2) > limit)
                    || (channels > 2 && high != 255 && high + (channels - 2) > limit)
                {
                    return InsnFlow::Fail(index, "native uniform-handle gradient texture mode");
                }
                self.emit_bindless_handle(246, handle, self.native_predicate);
                for i in 0..coord_regs {
                    self.copy_reg(247 + i, coordinates + i);
                }
                self.emit(
                    0xde40_0000_0000_0000u64
                        | self.predicate
                        | 250
                        | (246u64 << 8)
                        | ((derivatives as u64) << 20)
                        | ((if dimension == 5 { 3u64 } else { 2u64 }) << 28)
                        | ((mask as u64) << 31)
                        | ((insn.bits(90, 1) as u64) << 49)
                        | (7u64 << 51),
                );
                for i in 0..channels {
                    let to = if i < 2 {
                        if self.dest == 255 {
                            255
                        } else {
                            (self.dest as u32) + i
                        }
                    } else if high == 255 {
                        255
                    } else {
                        high + (i - 2)
                    };
                    if to != 255 {
                        self.copy_reg(to, 250 + i);
                    }
                }
                InsnFlow::Break
            }
            0x370 => {
                // TXQ.B texture dimensions on a handle in a register (bindless).
                if insn.bits(72, 4) == 0
                    || insn.bits(72, 4) > 3
                    || insn.bits(76, 14) != 0
                    || insn.bits(91, 1) != 0
                    || self.dest >= 254
                    || (insn.bits(72, 4) == 3 && (self.dest & 1) != 0)
                {
                    return InsnFlow::Fail(index, "native texture dimension query mode");
                }
                self.emit(
                    0xdf50_0000_0000_0000u64
                        | self.predicate
                        | self.dest
                        | ((insn.bits(24, 8) as u64) << 8)
                        | (1u64 << 22)
                        | ((insn.bits(72, 4) as u64) << 31)
                        | ((insn.bits(90, 1) as u64) << 49),
                );
                InsnFlow::Break
            }
            0xb6f => {
                // TXQ texture dimensions, one or two packed scalar pairs across Rd / Rd2.
                let mask = insn.bits(72, 4);
                let second_dest = insn.bits(64, 8);
                let lo_mask = mask & 0x3;
                let hi_mask = mask & 0xc;
                let binding = insn.bits(54, 5);
                let offset = insn.bits(40, 14);
                let mut src_a = insn.bits(24, 8);
                let single_hi = lo_mask == 0 && (hi_mask == 4 || hi_mask == 8) && second_dest == 255;
                if insn.bits(59, 5) != 0
                    || mask == 0
                    || insn.bits(76, 14) != 0
                    || insn.bits(91, 1) != 0
                    || binding >= 18
                    || offset > 0x1fff
                {
                    return InsnFlow::Fail(index, "native texture dimension query mode");
                }
                if single_hi {
                    if self.dest >= 254 {
                        return InsnFlow::Fail(index, "native texture dimension query mode");
                    }
                } else if (hi_mask != 0 && second_dest == 255)
                    || (hi_mask == 0 && second_dest != 255)
                    || (lo_mask != 0 && self.dest >= 255)
                    || (lo_mask == 3 && ((self.dest & 1) != 0 || self.dest >= 254))
                    || (hi_mask != 0 && second_dest >= 255)
                    || (hi_mask == 0xc && ((second_dest & 1) != 0 || second_dest >= 254))
                {
                    return InsnFlow::Fail(index, "native texture dimension query mode");
                }
                if binding >= 3
                    || (self.result.required_texture_buffer != u32::MAX
                        && self.result.required_texture_buffer != binding)
                {
                    let limit = self.scratch_limit;
                    let lo_count = lo_mask.count_ones();
                    let hi_count = hi_mask.count_ones();
                    if lower_group_disabled("tex_bindless")
                        || (src_a != 255 && src_a >= limit)
                        || (self.dest != 255
                            && (self.dest as u32) + (if single_hi { 1 } else { lo_count }) > limit)
                        || (!single_hi && second_dest != 255 && second_dest + hi_count > limit)
                    {
                        return InsnFlow::Fail(index, "native texture descriptor buffer conflict");
                    }
                    self.emit(
                        0x4c98_0000_0007_0000u64
                            | 246
                            | (15u64 << 39)
                            | ((offset as u64) << 20)
                            | ((binding as u64) << 34),
                    );
                    self.copy_reg(247, src_a);
                    self.emit(
                        0xdf50_0000_0000_0000u64
                            | self.predicate
                            | 250
                            | (246u64 << 8)
                            | (1u64 << 22)
                            | ((mask as u64) << 31)
                            | ((insn.bits(90, 1) as u64) << 49),
                    );
                    if single_hi {
                        if self.dest != 255 {
                            self.copy_reg(self.dest as u32, 250);
                        }
                    } else {
                        let mut out_i = 0u32;
                        for i in 0..lo_count {
                            if self.dest != 255 {
                                self.copy_reg((self.dest as u32) + i, 250 + out_i);
                            }
                            out_i += 1;
                        }
                        for i in 0..hi_count {
                            if second_dest != 255 {
                                self.copy_reg(second_dest + i, 250 + out_i);
                            }
                            out_i += 1;
                        }
                    }
                    return InsnFlow::Break;
                }
                self.result.required_texture_buffer = binding;
                if single_hi {
                    self.emit(
                        0xdf48_0000_0000_0000u64
                            | self.predicate
                            | self.dest
                            | ((src_a as u64) << 8)
                            | (1u64 << 22)
                            | ((hi_mask as u64) << 31)
                            | ((offset as u64) << 36)
                            | ((insn.bits(90, 1) as u64) << 49),
                    );
                    return InsnFlow::Break;
                }
                if lo_mask != 0
                    && hi_mask != 0
                    && src_a != 255
                    && (src_a == (self.dest as u32)
                        || (lo_mask == 3 && src_a == (self.dest as u32) + 1))
                {
                    self.copy_reg(250, src_a);
                    src_a = 250;
                }
                if lo_mask != 0 {
                    self.emit(
                        0xdf48_0000_0000_0000u64
                            | self.predicate
                            | self.dest
                            | ((src_a as u64) << 8)
                            | (1u64 << 22)
                            | ((lo_mask as u64) << 31)
                            | ((offset as u64) << 36)
                            | ((insn.bits(90, 1) as u64) << 49),
                    );
                }
                if hi_mask != 0 {
                    self.emit(
                        0xdf48_0000_0000_0000u64
                            | self.predicate
                            | (second_dest as u64)
                            | ((src_a as u64) << 8)
                            | (1u64 << 22)
                            | ((hi_mask as u64) << 31)
                            | ((offset as u64) << 36)
                            | ((insn.bits(90, 1) as u64) << 49),
                    );
                }
                InsnFlow::Break
            }
            0xf66 => {
                // TLD.SCR.LZ with the handle in a uniform register (bit 91).
                let handle = self.uniform_register(insn.bits(40, 6));
                let mask = insn.bits(72, 4);
                let second_dest = insn.bits(64, 8);
                let source_a = insn.bits(24, 8);
                let source_b = insn.bits(32, 8);
                let dimension = insn.bits(61, 3);
                let array = dimension == 5;
                let volume = dimension == 2;
                let split = second_dest != 255;
                let components = mask.count_ones();
                let limit = self.scratch_limit;
                if handle == u32::MAX
                    || handle == 255
                    || insn.bits(46, 13) != 0
                    || insn.bits(91, 1) == 0
                    || insn.bits(60, 1) == 0
                    || insn.bits(59, 1) != 0
                    || insn.bits(76, 5) != 0
                    || insn.bits(81, 3) != 7
                    || insn.bits(87, 3) != 1
                    || (dimension != 0 && dimension != 1 && !array && !volume)
                    || mask == 0
                    || ((array || volume) && source_a + 1 >= limit)
                    || (self.dest != 255
                        && (self.dest as u32)
                            + (if split {
                                components.min(2)
                            } else {
                                components
                            })
                            > limit)
                    || (split && components > 2 && second_dest + components - 2 > limit)
                {
                    return InsnFlow::Fail(index, "native bindless texel fetch mode");
                }
                self.copy_reg(250, source_a);
                if array || volume {
                    self.copy_reg(251, source_a + 1);
                }
                if dimension != 0 {
                    self.copy_reg(if array || volume { 252 } else { 251 }, source_b);
                }
                self.copy_reg(246, handle);
                let dim_enc = if array {
                    3u64
                } else if volume {
                    4u64
                } else if dimension == 0 {
                    0u64
                } else {
                    2u64
                };
                self.emit(
                    0xdd00_0000_0000_0000u64
                        | self.predicate
                        | 250
                        | (250u64 << 8)
                        | (246u64 << 20)
                        | (dim_enc << 28)
                        | ((mask as u64) << 31)
                        | ((insn.bits(90, 1) as u64) << 49)
                        | (7u64 << 51),
                );
                for i in 0..components {
                    let target = if !split || i < 2 {
                        if self.dest == 255 {
                            255
                        } else {
                            (self.dest as u32) + i
                        }
                    } else {
                        second_dest + (i - 2)
                    };
                    if target != 255 {
                        self.copy_reg(target, 250 + i);
                    }
                }
                InsnFlow::Break
            }
            0xb66 => {
                // TLD.SCR.LZ, direct texel fetch
                if (insn.words[2] & !0xffu32) == 0x059e_8700 {
                    let binding = insn.bits(54, 5);
                    let offset = insn.bits(40, 14);
                    let a = insn.bits(24, 8);
                    let b = insn.bits(32, 8);
                    let high = insn.bits(64, 8);
                    let limit = self.scratch_limit;
                    if insn.bits(59, 5) != 6
                        || binding >= 18
                        || offset > 0x1fff
                        || a + 1 >= limit
                        || b >= limit
                        || (self.dest != 255 && (self.dest as u32) >= limit)
                        || (high != 255 && high >= limit)
                        || (self.result.required_texture_buffer != u32::MAX
                            && self.result.required_texture_buffer != binding)
                    {
                        return InsnFlow::Fail(index, "native half explicit texel fetch mode");
                    }
                    self.result.required_texture_buffer = binding;
                    for i in 0..2 {
                        self.copy_reg(250 + i, a + i);
                    }
                    self.copy_reg(246, b);
                    self.emit(
                        0xdc00_0000_0000_0000u64
                            | self.predicate
                            | 250
                            | (250u64 << 8)
                            | (246u64 << 20)
                            | (2u64 << 28)
                            | (7u64 << 31)
                            | ((offset as u64) << 36)
                            | (1u64 << 49)
                            | (7u64 << 51)
                            | (1u64 << 55),
                    );
                    let dest_reg = self.dest as u32;
                    let mut pack = |target: u32, low: u32, upper: u32| {
                        if target == 255 {
                            return;
                        }
                        self.emit(
                            0x5ca8_0000_0000_0000u64
                                | self.predicate
                                | 246
                                | (1u64 << 8)
                                | (2u64 << 10)
                                | ((low as u64) << 20),
                        );
                        self.emit(
                            0x5ca8_0000_0000_0000u64
                                | self.predicate
                                | 247
                                | (1u64 << 8)
                                | (2u64 << 10)
                                | ((upper as u64) << 20),
                        );
                        self.emit(
                            0x5c18_0000_0000_0000u64
                                | self.predicate
                                | (target as u64)
                                | (247u64 << 8)
                                | (246u64 << 20)
                                | (16u64 << 39),
                        );
                    };
                    pack(dest_reg, 250, 251);
                    pack(high, 252, 255);
                    return InsnFlow::Break;
                }
                if insn.bits(87, 3) == 3 {
                    // TLD.SCR.LL (explicit LOD), 2D or ARRAY_2D, FP32/INT32
                    let mask = insn.bits(72, 4);
                    let second_dest = insn.bits(64, 8);
                    let dimension = insn.bits(61, 3);
                    let array = dimension == 5;
                    let a = insn.bits(24, 8);
                    let b = insn.bits(32, 8);
                    let binding = insn.bits(54, 5);
                    let offset = insn.bits(40, 14);
                    let components = mask.count_ones();
                    let limit = self.scratch_limit;
                    let split = second_dest != 255;
                    if insn.bits(60, 1) == 0
                        || insn.bits(59, 1) != 0
                        || (dimension != 1 && !array)
                        || mask == 0
                        || insn.bits(76, 5) != 0
                        || insn.bits(81, 3) != 7
                        || insn.bits(91, 1) != 0
                        || binding >= 18
                        || offset > 0x1fff
                        || a + 1 >= limit
                        || (if array { b + 1 } else { b }) >= limit
                        || (self.dest != 255
                            && (self.dest as u32)
                                + (if split {
                                    components.min(2)
                                } else {
                                    components
                                })
                                > limit)
                        || (split && components > 2 && second_dest + (components - 2) > limit)
                        || (self.result.required_texture_buffer != u32::MAX
                            && self.result.required_texture_buffer != binding)
                    {
                        return InsnFlow::Fail(index, "native explicit-LOD texel fetch mode");
                    }
                    self.result.required_texture_buffer = binding;
                    self.copy_reg(250, a);
                    self.copy_reg(251, a + 1);
                    if array {
                        self.copy_reg(252, b);
                    }
                    self.copy_reg(246, if array { b + 1 } else { b });
                    self.emit(
                        0xdc00_0000_0000_0000u64
                            | self.predicate
                            | 250
                            | (250u64 << 8)
                            | (246u64 << 20)
                            | ((if array { 3u64 } else { 2u64 }) << 28)
                            | ((mask as u64) << 31)
                            | ((offset as u64) << 36)
                            | ((insn.bits(90, 1) as u64) << 49)
                            | (7u64 << 51)
                            | (1u64 << 55),
                    );
                    for i in 0..components {
                        let target = if !split || i < 2 {
                            if self.dest == 255 {
                                255
                            } else {
                                (self.dest as u32) + i
                            }
                        } else {
                            second_dest + (i - 2)
                        };
                        if target != 255 {
                            self.copy_reg(target, 250 + i);
                        }
                    }
                    return InsnFlow::Break;
                }
                let mut mask = insn.bits(72, 4);
                let dimension = insn.bits(61, 3);
                let array = dimension == 5;
                let volume = dimension == 2;
                let aoffi = insn.bits(76, 1) != 0;
                let ms = insn.bits(78, 1) != 0;
                let mut source_a = insn.bits(24, 8);
                let mut source_b = insn.bits(32, 8);
                let mut second_dest = insn.bits(64, 8);
                if second_dest == 255 && (mask == 5 || mask == 6) {
                    mask |= 8;
                    second_dest = 246;
                }
                let split = second_dest != 255;
                const RG_MASKS: [u32; 8] = [1, 2, 4, 8, 3, 9, 10, 12];
                const RGBA_MASKS: [u32; 5] = [7, 11, 13, 14, 15];
                let mut swizzle = u32::MAX;
                if split {
                    for (i, &m) in RGBA_MASKS.iter().enumerate() {
                        if m == mask {
                            swizzle = i as u32;
                        }
                    }
                } else {
                    for (i, &m) in RG_MASKS.iter().enumerate() {
                        if m == mask {
                            swizzle = i as u32;
                        }
                    }
                }
                if insn.bits(60, 1) == 0
                    || (dimension != 0 && dimension != 1 && !array && !volume)
                    || (ms && dimension != 1)
                    || (aoffi && (dimension != 1 || ms))
                    || swizzle == u32::MAX
                    || insn.bits(77, 1) != 0
                    || insn.bits(80, 1) != 0
                    || insn.bits(81, 3) != 7
                    || insn.bits(87, 3) != 1
                    || insn.bits(59, 1) != 0
                    || insn.bits(40, 14) > 0x1fff
                    || insn.bits(54, 5) >= 18
                    || self.dest == 255
                    || ((mask & (mask - 1)) != 0 && ((self.dest & 1) != 0 || self.dest >= 254))
                    || (split && mask == 15 && ((second_dest & 1) != 0 || second_dest >= 254))
                    || (array && ((source_a & 1) != 0 || source_a >= 249))
                    || ((volume || ms || aoffi) && ((source_a & 1) != 0 || source_a >= 254))
                {
                    return InsnFlow::Fail(index, "native texel fetch mode or descriptor binding");
                }
                if aoffi {
                    self.emit(
                        0x3800_0000_0000_0000u64
                            | self.predicate
                            | 247
                            | ((source_b as u64) << 8)
                            | (4u64 << 28)
                            | (1u64 << 48),
                    );
                    self.emit(
                        0x5c10_0000_0000_0000u64
                            | self.predicate
                            | 250
                            | ((source_a as u64) << 8)
                            | (247u64 << 20),
                    );
                    self.emit(
                        0x3800_0000_0000_0000u64
                            | self.predicate
                            | 247
                            | ((source_b as u64) << 8)
                            | (4u64 << 20)
                            | (4u64 << 28)
                            | (1u64 << 48),
                    );
                    self.emit(
                        0x5c10_0000_0000_0000u64
                            | self.predicate
                            | 251
                            | (((source_a + 1) as u64) << 8)
                            | (247u64 << 20),
                    );
                    source_a = 250;
                    source_b = 251;
                }
                let binding = insn.bits(54, 5);
                if binding >= 3
                    || (self.result.required_texture_buffer != u32::MAX
                        && self.result.required_texture_buffer != binding)
                {
                    if insn.bits(79, 1) != 0 || lower_group_disabled("tex_bindless") {
                        return InsnFlow::Fail(
                            index,
                            "native half texel fetch descriptor buffer conflict",
                        );
                    }
                    if !aoffi {
                        self.copy_reg(250, source_a);
                        if array || volume || ms {
                            self.copy_reg(251, source_a + 1);
                            self.copy_reg(252, source_b);
                        } else if dimension == 1 {
                            self.copy_reg(251, source_b);
                        }
                    }
                    self.emit(
                        0x4c98_0000_0007_0000u64
                            | 246
                            | (15u64 << 39)
                            | ((insn.bits(40, 14) as u64) << 20)
                            | ((binding as u64) << 34),
                    );
                    let dim_enc = if array {
                        3u64
                    } else if volume {
                        4u64
                    } else if dimension == 0 {
                        0u64
                    } else {
                        2u64
                    };
                    self.emit(
                        0xdd00_0000_0000_0000u64
                            | self.predicate
                            | 250
                            | (250u64 << 8)
                            | (246u64 << 20)
                            | (dim_enc << 28)
                            | ((mask as u64) << 31)
                            | ((insn.bits(90, 1) as u64) << 49)
                            | ((u64::from(ms)) << 50)
                            | (7u64 << 51),
                    );
                    let count = mask.count_ones();
                    for i in 0..count {
                        let dst_i = if split && i >= 2 {
                            second_dest + i - 2
                        } else {
                            (self.dest as u32) + i
                        };
                        self.copy_reg(dst_i, 250 + i);
                    }
                    return InsnFlow::Break;
                }
                self.result.required_texture_buffer = binding;
                if array {
                    self.copy_reg(250, source_a + 1);
                    self.copy_reg(251, source_b);
                    source_b = 250;
                }
                let dim_bits = if ms {
                    6u64
                } else if array {
                    8u64
                } else if volume {
                    7u64
                } else if dimension == 0 {
                    0u64
                } else {
                    2u64
                };
                self.emit(
                    (0xda00_0000_0000_0000u64 ^ ((insn.bits(79, 1) as u64) << 59))
                        | self.predicate
                        | self.dest
                        | ((source_a as u64) << 8)
                        | ((source_b as u64) << 20)
                        | ((second_dest as u64) << 28)
                        | ((insn.bits(40, 14) as u64) << 36)
                        | ((insn.bits(90, 1) as u64) << 49)
                        | ((swizzle as u64) << 50)
                        | (dim_bits << 53),
                );
                InsnFlow::Break
            }
            0xb69 => {
                // TMML (LOD query), 2D.
                let mask = insn.bits(72, 4);
                let second_dest = insn.bits(64, 8);
                let source_a = insn.bits(24, 8);
                let source_b = insn.bits(32, 8);
                let binding = insn.bits(54, 5);
                if insn.bits(61, 3) != 1
                    || insn.bits(76, 4) != 0
                    || insn.bits(80, 10) != 0
                    || insn.bits(59, 1) != 0
                    || insn.bits(40, 14) > 0x1fff
                    || binding >= 18
                    || mask == 0
                    || source_a >= 246
                    || (self.result.required_texture_buffer != u32::MAX
                        && self.result.required_texture_buffer != binding)
                {
                    return InsnFlow::Fail(index, "native texture LOD query mode");
                }
                self.result.required_texture_buffer = binding;
                self.copy_reg(250, source_a);
                self.copy_reg(251, if source_b == 255 { source_a + 1 } else { source_b });
                self.emit(
                    0xdf58_0000_0000_0000u64
                        | self.predicate
                        | 250
                        | (250u64 << 8)
                        | (255u64 << 20)
                        | (2u64 << 28)
                        | ((mask as u64) << 31)
                        | ((insn.bits(40, 14) as u64) << 36)
                        | ((insn.bits(90, 1) as u64) << 49),
                );
                let components = mask.count_ones();
                let split = second_dest != 255;
                for i in 0..components {
                    let target = if !split || i < 2 {
                        if self.dest == 255 {
                            255
                        } else {
                            (self.dest as u32) + i
                        }
                    } else {
                        second_dest + (i - 2)
                    };
                    if target != 255 {
                        self.copy_reg(target, 250 + i);
                    }
                }
                InsnFlow::Break
            }
            0xb63 => {
                // TLD4 (gather), 2D / CUBE / ARRAY_2D without depth compare.
                let mask = insn.bits(72, 4);
                let second_dest = insn.bits(64, 8);
                let source_a = insn.bits(24, 8);
                let source_b = insn.bits(32, 8);
                let binding = insn.bits(54, 5);
                let dimension = insn.bits(61, 3);
                let coords = match dimension {
                    1 => 2u32,
                    3 | 5 => 3u32,
                    _ => 0u32,
                };
                let maxwell_dim = match dimension {
                    1 => 2u64,
                    3 => 6u64,
                    5 => 3u64,
                    _ => 0u64,
                };
                let offset_mode = insn.bits(76, 2);
                let extra = if offset_mode == 1 {
                    1u32
                } else if offset_mode == 2 {
                    2u32
                } else {
                    0u32
                };
                let operands = coords + extra;
                let in_a = if operands <= 4 {
                    (operands + 1) / 2
                } else {
                    coords
                };
                let components = mask.count_ones();
                let split = second_dest != 255;
                let scratch_start = self.scratch_limit;
                let first_outputs = if split { components.min(2) } else { components };
                if coords == 0
                    || offset_mode == 3
                    || (dimension == 3 && offset_mode != 0)
                    || insn.bits(60, 1) == 0
                    || insn.bits(78, 3) != 0
                    || insn.bits(91, 1) != 0
                    || insn.bits(81, 3) != 7
                    || insn.bits(59, 1) != 0
                    || insn.bits(40, 14) > 0x1fff
                    || binding >= 18
                    || insn.bits(89, 1) != 0
                    || mask == 0
                    || (source_a != 255 && source_a + in_a > scratch_start)
                    || (operands > in_a && source_b != 255 && source_b + operands - in_a > scratch_start)
                    || (self.dest != 255 && (self.dest as u32) + first_outputs > scratch_start)
                    || (split && components > 2 && second_dest + components - 2 > scratch_start)
                    || (self.result.required_texture_buffer != u32::MAX
                        && self.result.required_texture_buffer != binding)
                {
                    return InsnFlow::Fail(index, "native texture gather mode");
                }
                self.result.required_texture_buffer = binding;
                for i in 0..operands {
                    let first = if i < in_a { source_a } else { source_b };
                    let source = if first == 255 {
                        255
                    } else {
                        first + if i < in_a { i } else { i - in_a }
                    };
                    let target = if i < coords {
                        250 + i
                    } else {
                        246 + (i - coords)
                    };
                    self.copy_reg(target, source);
                }
                self.emit(
                    0xc800_0000_0000_0000u64
                        | self.predicate
                        | 250
                        | (250u64 << 8)
                        | ((if offset_mode == 0 { 255u64 } else { 246u64 }) << 20)
                        | (maxwell_dim << 28)
                        | ((mask as u64) << 31)
                        | ((insn.bits(40, 14) as u64) << 36)
                        | ((insn.bits(90, 1) as u64) << 49)
                        | (7u64 << 51)
                        | ((offset_mode as u64) << 54)
                        | ((insn.bits(87, 2) as u64) << 56),
                );
                for i in 0..components {
                    let target = if !split || i < 2 {
                        if self.dest == 255 {
                            255
                        } else {
                            (self.dest as u32) + i
                        }
                    } else {
                        second_dest + (i - 2)
                    };
                    if target != 255 {
                        self.copy_reg(target, 250 + i);
                    }
                }
                InsnFlow::Break
            }
            0xf63 => {
                // TLD4.SCR (gather) 2D or ARRAY_2D with uniform-register handle.
                let a = insn.bits(24, 8);
                let b = insn.bits(32, 8);
                let array = insn.bits(61, 3) == 5;
                let offset_mode = insn.bits(76, 2);
                let coords = if array { 3u32 } else { 2u32 };
                let extra = if offset_mode == 1 {
                    1u32
                } else if offset_mode == 2 {
                    2u32
                } else {
                    0u32
                };
                let operands = coords + extra;
                let in_a = if operands <= 4 {
                    (operands + 1) / 2
                } else {
                    coords
                };
                let handle = self.uniform_register(insn.bits(40, 6));
                let mask = insn.bits(72, 4);
                let second = insn.bits(64, 8);
                let count = mask.count_ones();
                let first = count.min(2);
                if (insn.words[1] & !0x3fffu32) != (if array { 0xb000_0000 } else { 0x3000_0000 })
                    || (insn.words[2] & !0x0580_3fffu32) != 0x081e_0000
                    || offset_mode == 3
                    || insn.bits(96, 9) != 0
                    || handle == u32::MAX
                    || handle == 255
                    || count == 0
                    || (a != 255 && a + in_a > self.scratch_limit)
                    || (operands > in_a && b != 255 && b + (operands - in_a) > self.scratch_limit)
                    || (self.dest != 255 && (self.dest as u32) + first > self.scratch_limit)
                    || (count > 2 && second != 255 && second + count - 2 > self.scratch_limit)
                {
                    return InsnFlow::Fail(index, "native uniform-handle texture gather mode");
                }
                let value = |i: u32| -> u32 {
                    if i < in_a {
                        if a == 255 { 255 } else { a + i }
                    } else if b == 255 {
                        255
                    } else {
                        b + (i - in_a)
                    }
                };
                for i in 0..coords {
                    self.copy_reg(250 + i, value(i));
                }
                self.emit_bindless_handle(246, handle, self.native_predicate);
                for i in 0..extra {
                    self.copy_reg(247 + i, value(coords + i));
                }
                self.emit(
                    0xdef8_0000_0000_0000u64
                        | self.predicate
                        | 250
                        | (250u64 << 8)
                        | (246u64 << 20)
                        | ((if array { 3u64 } else { 2u64 }) << 28)
                        | ((mask as u64) << 31)
                        | ((offset_mode as u64) << 36)
                        | ((insn.bits(87, 2) as u64) << 38)
                        | ((insn.bits(90, 1) as u64) << 49),
                );
                for i in 0..count {
                    let target = if i < 2 {
                        if self.dest == 255 {
                            255
                        } else {
                            (self.dest as u32) + i
                        }
                    } else if second == 255 {
                        255
                    } else {
                        second + i - 2
                    };
                    if target != 255 {
                        self.copy_reg(target, 250 + i);
                    }
                }
                InsnFlow::Break
            }
            0x364 => {
                // TLD4.SCR.B (gather) 2D, CUBE, or ARRAY_2D with per-lane bindless handle.
                let a = insn.bits(24, 8);
                let b = insn.bits(32, 8);
                let dimension = insn.bits(61, 3);
                let coords = if dimension == 1 {
                    2u32
                } else if dimension == 3 || dimension == 5 {
                    3u32
                } else {
                    0u32
                };
                let maxwell_dim = if dimension == 1 {
                    2u64
                } else if dimension == 3 {
                    6u64
                } else if dimension == 5 {
                    3u64
                } else {
                    0u64
                };
                let offset_mode = insn.bits(76, 2);
                let extra_off = if offset_mode == 1 {
                    1u32
                } else if offset_mode == 2 {
                    2u32
                } else {
                    0u32
                };
                let depth_compare = insn.bits(78, 1) != 0;
                let operands = coords + 1 + extra_off + u32::from(depth_compare);
                let in_a = (operands + 1) / 2;
                let mask = insn.bits(72, 4);
                let second = insn.bits(64, 8);
                let count = mask.count_ones();
                let first = count.min(2);
                let limit = self.scratch_limit;
                if coords == 0
                    || insn.bits(59, 1) == 0
                    || insn.bits(60, 1) == 0
                    || insn.bits(40, 19) != 0
                    || offset_mode == 3
                    || (dimension == 3 && offset_mode != 0)
                    || operands > 4
                    || insn.bits(79, 2) != 0
                    || insn.bits(81, 3) != 7
                    || insn.bits(84, 3) >= 6
                    || insn.bits(89, 1) != 0
                    || insn.bits(91, 1) != 0
                    || insn.bits(96, 9) != 0
                    || mask == 0
                    || a == 255
                    || b == 255
                    || a + in_a > limit
                    || b + (operands - in_a) > limit
                    || (self.dest != 255 && (self.dest as u32) + first > limit)
                    || (count > 2 && second != 255 && second + count - 2 > limit)
                {
                    return InsnFlow::Fail(index, "native bindless texture gather mode");
                }
                let value = |i: u32| -> u32 {
                    if i < in_a { a + i } else { b + (i - in_a) }
                };
                for i in 0..coords {
                    self.copy_reg(250 + i, value(i));
                }
                let mut meta = 246u32;
                self.emit_bindless_handle(meta, value(coords), self.native_predicate);
                meta += 1;
                for i in 0..extra_off {
                    self.copy_reg(meta, value(coords + 1 + i));
                    meta += 1;
                }
                if depth_compare {
                    self.copy_reg(meta, value(coords + 1 + extra_off));
                }
                self.emit(
                    0xdef8_0000_0000_0000u64
                        | self.predicate
                        | 250
                        | (250u64 << 8)
                        | (246u64 << 20)
                        | (maxwell_dim << 28)
                        | ((mask as u64) << 31)
                        | ((offset_mode as u64) << 36)
                        | ((insn.bits(87, 2) as u64) << 38)
                        | ((insn.bits(90, 1) as u64) << 49)
                        | ((depth_compare as u64) << 50),
                );
                for i in 0..count {
                    let target = if i < 2 {
                        if self.dest == 255 {
                            255
                        } else {
                            (self.dest as u32) + i
                        }
                    } else if second == 255 {
                        255
                    } else {
                        second + i - 2
                    };
                    if target != 255 {
                        self.copy_reg(target, 250 + i);
                    }
                }
                InsnFlow::Break
            }
            0xf60 => {
                // TEX.SCR 2D, implicit/zero LOD, FP32, uniform bindless handle.
                let a = insn.bits(24, 8);
                let b = insn.bits(32, 8);
                let handle = self.uniform_register(insn.bits(40, 6));
                let mask = insn.bits(72, 4);
                let second = insn.bits(64, 8);
                let count = mask.count_ones();
                let first = count.min(2);
                let lod = insn.bits(87, 1);
                if (insn.words[1] & !0x3fffu32) != 0x3000_0000
                    || (insn.words[2] & !0x0480_0fffu32) != 0x081e_0000
                    || insn.bits(96, 9) != 0
                    || handle == u32::MAX
                    || handle == 255
                    || (a != 255 && a >= self.scratch_limit)
                    || (b != 255 && b >= self.scratch_limit)
                    || count == 0
                    || (self.dest != 255
                        && ((self.dest as u32) + first > self.scratch_limit
                            || (first > 1 && (self.dest & 1) != 0)))
                    || (count > 2
                        && second != 255
                        && (second + count - 2 > self.scratch_limit
                            || (count == 4 && (second & 1) != 0)))
                {
                    return self.lower_tex_uniform_operand_list();
                }
                self.copy_reg(250, a);
                self.copy_reg(251, b);
                self.emit_bindless_handle(246, handle, self.native_predicate);
                self.emit(
                    0xde80_0000_0000_0000u64
                        | self.predicate
                        | 250
                        | (250u64 << 8)
                        | (246u64 << 20)
                        | (2u64 << 28)
                        | ((mask as u64) << 31)
                        | ((lod as u64) << 37)
                        | ((insn.bits(90, 1) as u64) << 49)
                        | (7u64 << 51),
                );
                for i in 0..count {
                    let target = if i < 2 {
                        if self.dest == 255 {
                            255
                        } else {
                            (self.dest as u32) + i
                        }
                    } else if second == 255 {
                        255
                    } else {
                        second + i - 2
                    };
                    if target != 255 {
                        self.copy_reg(target, 250 + i);
                    }
                }
                InsnFlow::Break
            }
            0x361 => {
                // TEX.SCR.B, per-lane bindless descriptor: 2D or cube.
                if (insn.words[1] & !0xffu32) == 0x7800_0000
                    || (insn.words[1] & !0xffu32) == 0x6800_0000
                {
                    let a = insn.bits(24, 8);
                    let b = insn.bits(32, 8);
                    let scalar = insn.bits(60, 1) != 0;
                    let mask = insn.bits(72, 4);
                    let lod = insn.bits(87, 3);
                    let second = insn.bits(64, 8);
                    let count = mask.count_ones();
                    let limit = self.scratch_limit;
                    if (insn.words[1] & !0xffu32)
                        != (if scalar { 0x7800_0000 } else { 0x6800_0000 })
                        || (insn.words[2] & !0x0780_0fffu32) != 0x001e_0000
                        || (mask != 1 && mask != 3 && mask != 7 && mask != 15)
                        || (lod != 0 && lod != 1 && lod != 3)
                        || (scalar && lod == 3)
                        || a + (if scalar { 1 } else { 2 }) >= limit
                        || b + (if scalar || lod == 3 { 1 } else { 0 }) >= limit
                        || (scalar && (a & 1) != 0)
                        || (self.dest as u32) >= limit
                        || (count > 1 && ((self.dest & 1) != 0 || (self.dest as u32) + 1 >= limit))
                        || (if count <= 2 {
                            second != 255
                        } else {
                            second >= limit
                        })
                        || (count == 4 && ((second & 1) != 0 || second + 1 >= limit))
                    {
                        return self.lower_tex_0xb60();
                    }
                    self.copy_reg(252, a);
                    self.copy_reg(253, a + 1);
                    self.copy_reg(254, if scalar { b } else { a + 2 });
                    self.emit_bindless_handle(
                        250,
                        if scalar { b + 1 } else { b },
                        self.native_predicate,
                    );
                    if lod == 3 {
                        self.copy_reg(251, b + 1);
                    }
                    self.emit(
                        0xde80_0000_0000_0000u64
                            | self.predicate
                            | 250
                            | (252u64 << 8)
                            | (250u64 << 20)
                            | (6u64 << 28)
                            | ((mask as u64) << 31)
                            | ((lod as u64) << 37)
                            | (7u64 << 51)
                            | ((insn.bits(90, 1) as u64) << 49),
                    );
                    for component in 0..count {
                        let dst_c = if component < 2 {
                            (self.dest as u32) + component
                        } else {
                            second + component - 2
                        };
                        self.copy_reg(dst_c, 250 + component);
                    }
                    return InsnFlow::Break;
                }
                if (insn.words[1] & 0xffff_ff00) == 0x3800_0000
                    && (insn.bits(87, 3) != 0 || insn.bits(76, 5) != 0)
                {
                    return self.lower_tex_0xb60();
                }
                if (insn.words[1] & 0xffff_ff00) != 0x3800_0000 {
                    return self.lower_tex_0xb60();
                }
                let tex_u = insn.bits(16, 8);
                let tex_v = insn.bits(24, 8);
                let descriptor = insn.bits(32, 8);
                let mask = insn.bits(72, 4);
                let sample_dest = insn.bits(64, 8);
                let count = mask.count_ones();
                if (insn.words[2] & !0x0400_0fffu32) != 0x001e_0000
                    || insn.bits(96, 9) != 0
                    || count == 0
                    || (tex_u != 255 && tex_u >= self.scratch_limit)
                    || (tex_v != 255 && tex_v >= self.scratch_limit)
                    || descriptor == 255
                    || (sample_dest != 255 && sample_dest + count > self.scratch_limit)
                {
                    return InsnFlow::Fail(index, "native per-lane bindless sample mode");
                }
                self.copy_reg(250, tex_u);
                self.copy_reg(251, tex_v);
                self.emit_bindless_handle(246, descriptor, self.native_predicate);
                self.emit(
                    0xde80_0000_0000_0000u64
                        | self.predicate
                        | 250
                        | (250u64 << 8)
                        | (246u64 << 20)
                        | (2u64 << 28)
                        | ((mask as u64) << 31)
                        | ((insn.bits(90, 1) as u64) << 49)
                        | (7u64 << 51),
                );
                for i in 0..count {
                    if sample_dest != 255 {
                        self.copy_reg(sample_dest + i, 250 + i);
                    }
                }
                InsnFlow::Break
            }
            0xb60 => self.lower_tex_0xb60(),
            _ => unreachable!("unexpected opcode in lower_tex: {opcode:#x}"),
        }
    }

    fn general_tex(&mut self, native_bindless: bool) -> bool {
        let insn = self.insn;
        let mask = insn.bits(72, 4);
        let second_dest = insn.bits(64, 8);
        let split = second_dest != 255;
        let depth_compare = insn.bits(78, 1) != 0;
        let dimension = insn.bits(61, 3);
        let lod = insn.bits(87, 3);
        let source_a = insn.bits(24, 8);
        let source_b = insn.bits(32, 8);

        const COORDINATE_COUNT: [u32; 8] = [1, 2, 3, 3, 2, 3, 0, 4];
        const MAXWELL_TYPE: [u64; 8] = [0, 2, 4, 6, 1, 3, 0, 7];
        let offsets = insn.bits(76, 1) != 0;
        if dimension == 6
            || insn.bits(77, 1) != 0
            || insn.bits(80, 1) != 0
            || insn.bits(91, 1) != 0
            || insn.bits(81, 3) != 7
            || insn.bits(59, 1) != u32::from(native_bindless)
            || (if native_bindless {
                insn.bits(40, 19) != 0
            } else {
                insn.bits(40, 14) > 0x1fff || insn.bits(54, 5) >= 18
            })
            || (lod > 3 && lod != 6 && lod != 7)
            || (depth_compare && mask != 1)
            || mask == 0
        {
            return false;
        }
        let coordinates = COORDINATE_COUNT[dimension as usize];
        let has_lod = lod == 2 || lod == 3 || lod == 6 || lod == 7;
        let count = coordinates
            + u32::from(native_bindless)
            + u32::from(has_lod)
            + u32::from(offsets)
            + u32::from(depth_compare);
        let in_a = if count <= 4 && insn.bits(60, 1) != 0 {
            (count + 1) / 2
        } else {
            coordinates
        };
        let value = |i: u32| -> u32 {
            if i < in_a {
                if source_a == 255 { 255 } else { source_a + i }
            } else if source_b == 255 {
                255
            } else {
                source_b + (i - in_a)
            }
        };
        let limit = if self.uses_uniform_bank { 216u32 } else { 246u32 };
        let components = mask.count_ones();
        let low_count = if insn.bits(79, 1) != 0 {
            if split { 1 } else { (components + 1) / 2 }
        } else if split {
            components.min(2)
        } else {
            components
        };
        let high_count = if insn.bits(79, 1) != 0 {
            1
        } else if components > 2 {
            components - 2
        } else {
            0
        };
        if (source_a != 255 && source_a + in_a > limit)
            || (count > in_a && source_b != 255 && source_b + (count - in_a) > limit)
            || (self.dest != 255 && (self.dest as u32) + low_count > limit)
            || (split && second_dest + high_count > limit)
        {
            return false;
        }
        let binding = insn.bits(54, 5);
        let bindless = native_bindless
            || binding >= 3
            || (self.result.required_texture_buffer != u32::MAX
                && self.result.required_texture_buffer != binding);
        if !bindless {
            self.result.required_texture_buffer = binding;
        }
        for i in 0..coordinates {
            self.copy_reg(250 + i, value(i));
        }
        let mut meta = 246u32;
        let mut next = coordinates;
        if native_bindless {
            self.emit_bindless_handle(meta, value(next), self.native_predicate);
            meta += 1;
            next += 1;
        } else if bindless {
            self.emit(
                0x4c98_0000_0007_0000u64
                    | (meta as u64)
                    | (15u64 << 39)
                    | ((insn.bits(40, 14) as u64) << 20)
                    | ((binding as u64) << 34),
            );
            meta += 1;
        }
        if has_lod {
            self.copy_reg(meta, value(next));
            meta += 1;
            next += 1;
        }
        if offsets {
            self.copy_reg(meta, value(next));
            meta += 1;
            next += 1;
        }
        if depth_compare {
            self.copy_reg(meta, value(next));
            meta += 1;
        }
        self.emit(
            (if bindless {
                0xde80_0000_0000_0000u64
            } else {
                0xc000_0000_0000_0000u64
            }) | self.predicate
                | 250
                | (250u64 << 8)
                | ((if meta == 246 { 255u64 } else { 246u64 }) << 20)
                | (MAXWELL_TYPE[dimension as usize] << 28)
                | ((mask as u64) << 31)
                | (if bindless {
                    0
                } else {
                    (insn.bits(40, 14) as u64) << 36
                })
                | ((insn.bits(90, 1) as u64) << 49)
                | ((depth_compare as u64) << 50)
                | (7u64 << 51)
                | ((offsets as u64) << (if bindless { 36 } else { 54 }))
                | ((lod as u64) << (if bindless { 37 } else { 55 })),
        );
        if insn.bits(79, 1) != 0 {
            let dest_reg = self.dest as u32;
            let mut pack = |target: u32, low: u32, high: u32| {
                if target == 255 {
                    return;
                }
                self.emit(
                    0x5ca8_0000_0000_0000u64
                        | self.predicate
                        | 246
                        | (1u64 << 8)
                        | (2u64 << 10)
                        | ((low as u64) << 20),
                );
                self.emit(
                    0x5ca8_0000_0000_0000u64
                        | self.predicate
                        | 247
                        | (1u64 << 8)
                        | (2u64 << 10)
                        | ((high as u64) << 20),
                );
                self.emit(
                    0x5c18_0000_0000_0000u64
                        | self.predicate
                        | (target as u64)
                        | (247u64 << 8)
                        | (246u64 << 20)
                        | (16u64 << 39),
                );
            };
            pack(dest_reg, 250, if components > 1 { 251 } else { 255 });
            if components > 2 {
                let second_tgt = if split {
                    second_dest
                } else if dest_reg == 255 {
                    255
                } else {
                    dest_reg + 1
                };
                pack(second_tgt, 252, if components > 3 { 253 } else { 255 });
            }
            return true;
        }
        for i in 0..components {
            let target = if !split || i < 2 {
                if self.dest == 255 {
                    255
                } else {
                    (self.dest as u32) + i
                }
            } else {
                second_dest + (i - 2)
            };
            if target != 255 {
                self.copy_reg(target, 250 + i);
            }
        }
        true
    }

    fn emit_tex_helper(&mut self, tex_bindless: bool, tex_binding: u32, bound: u64) -> bool {
        if !tex_bindless {
            self.emit(bound);
            return true;
        }
        let coords = ((bound >> 8) & 0xff) as u32;
        let meta = ((bound >> 20) & 0xff) as u32;
        let blod = ((bound >> 55) & 7) as u32;
        let aoffi = ((bound >> 54) & 1) as u32;
        let count = (if blod == 2 || blod == 3 || blod == 6 || blod == 7 {
            1u32
        } else {
            0u32
        }) + aoffi
            + (((bound >> 50) & 1) as u32);
        if ((bound >> 58) & 1) != 0 || (coords >= 246 && coords <= 246 + count) {
            return false;
        }
        if meta != 255 && meta < 247 {
            for i in (0..count).rev() {
                self.copy_reg(247 + i, meta + i);
            }
        } else {
            for i in 0..count {
                self.copy_reg(247 + i, if meta == 255 { 255 } else { meta + i });
            }
        }
        self.emit(
            0x4c98_0000_0007_0000u64
                | 246
                | (15u64 << 39)
                | (((bound >> 36) & 0x1fff) << 20)
                | ((tex_binding as u64) << 34),
        );
        self.emit(
            0xde80_0000_0000_0000u64
                | self.predicate
                | (bound & 0xf_ffff_ffffu64 & !(0xffu64 << 20))
                | (246u64 << 20)
                | (bound & (0x1fu64 << 49))
                | ((aoffi as u64) << 36)
                | ((blod as u64) << 37),
        );
        true
    }

    fn lower_tex_0xb60(&mut self) -> InsnFlow {
        let index = self.index;
        let insn = self.insn;
        let half = insn.bits(79, 1) != 0;
        let native_bindless = self.opcode == 0x361;
        let mask = insn.bits(72, 4);
        let second_dest = insn.bits(64, 8);
        const RG_MASKS: [u32; 8] = [1, 2, 4, 8, 3, 9, 10, 12];
        const RGBA_MASKS: [u32; 5] = [7, 11, 13, 14, 15];
        let mut swizzle = u32::MAX;
        let split = second_dest != 255;
        let depth_compare = insn.bits(78, 1) != 0;
        let dimension = insn.bits(61, 3);
        let lod = insn.bits(87, 3);
        let source_a = insn.bits(24, 8);
        let source_b = insn.bits(32, 8);

        if native_bindless {
            if !self.general_tex(true) {
                return InsnFlow::Fail(index, "native texture mode or descriptor binding");
            }
            return InsnFlow::Break;
        }

        let reserved_register = self.scratch_limit;
        let tex_binding = insn.bits(54, 5);
        let tex_bindless = (tex_binding >= 3
            || (self.result.required_texture_buffer != u32::MAX
                && self.result.required_texture_buffer != tex_binding))
            && tex_binding < 18
            && !lower_group_disabled("tex_bindless");

        if insn.bits(60, 1) == 0 && dimension == 7 && lod == 3 {
            let components = mask.count_ones();
            if depth_compare
                || components == 0
                || split != (components > 2)
                || insn.bits(76, 1) != 0
                || insn.bits(81, 3) != 7
                || insn.bits(59, 1) != 0
                || insn.bits(40, 14) > 0x1fff
                || insn.bits(54, 5) != 2
                || source_a >= 246
                || source_b >= 250
                || self.dest == 255
                || (components > 1 && ((self.dest & 1) != 0 || self.dest >= 254))
                || (components == 4 && ((second_dest & 1) != 0 || second_dest >= 254))
            {
                if self.general_tex(false) {
                    return InsnFlow::Break;
                }
                return InsnFlow::Fail(index, "native array-cube vector sample mode");
            }
            self.result.required_texture_buffer = 2;
            self.emit(
                0xc000_0000_0000_0000u64
                    | self.predicate
                    | 250
                    | ((source_a as u64) << 8)
                    | ((source_b as u64) << 20)
                    | (7u64 << 28)
                    | ((mask as u64) << 31)
                    | ((insn.bits(77, 1) as u64) << 35)
                    | ((insn.bits(40, 14) as u64) << 36)
                    | ((insn.bits(90, 1) as u64) << 49)
                    | (7u64 << 51)
                    | ((lod as u64) << 55),
            );
            for i in 0..components {
                let dst_i = if i < 2 {
                    (self.dest as u32) + i
                } else {
                    second_dest + i - 2
                };
                self.copy_reg(dst_i, 250 + i);
            }
            return InsnFlow::Break;
        }

        if half && ((dimension != 1 && dimension != 5) || depth_compare || insn.bits(76, 2) != 0) {
            if self.general_tex(false) {
                return InsnFlow::Break;
            }
            return InsnFlow::Fail(index, "native half texture sample mode");
        }

        if !native_bindless && dimension == 5 && depth_compare && lod <= 1 && !split && mask == 1 {
            if insn.bits(60, 1) == 0
                || insn.bits(76, 2) != 0
                || insn.bits(81, 3) != 7
                || insn.bits(59, 1) != 0
                || insn.bits(40, 14) > 0x1fff
                || insn.bits(54, 5) >= 18
                || (source_a & 1) != 0
                || (source_b & 1) != 0
                || source_a >= 248
                || source_b >= 248
                || self.dest >= 248
            {
                if self.general_tex(false) {
                    return InsnFlow::Break;
                }
                return InsnFlow::Fail(index, "native array depth comparison sample mode");
            }
            if !tex_bindless {
                self.result.required_texture_buffer = tex_binding;
            }
            for i in 0..3 {
                let source = if i < 2 { source_a + i } else { source_b };
                self.copy_reg(250 + i, source);
            }
            let bound = 0xc000_0000_0000_0000u64
                | self.predicate
                | self.dest
                | (250u64 << 8)
                | (((source_b + 1) as u64) << 20)
                | (3u64 << 28)
                | (1u64 << 31)
                | ((insn.bits(40, 14) as u64) << 36)
                | ((insn.bits(90, 1) as u64) << 49)
                | (1u64 << 50)
                | (7u64 << 51)
                | ((lod as u64) << 55);
            if !self.emit_tex_helper(tex_bindless, tex_binding, bound) {
                return InsnFlow::Fail(index, "native texture descriptor buffer conflict");
            }
            return InsnFlow::Break;
        }

        if dimension == 5 && lod == 3 && !depth_compare && !split && insn.bits(60, 1) != 0 {
            let components = mask.count_ones();
            if components == 0
                || components > 2
                || insn.bits(76, 2) != 0
                || insn.bits(79, 1) != 0
                || insn.bits(81, 3) != 7
                || insn.bits(59, 1) != 0
                || insn.bits(40, 14) > 0x1fff
                || insn.bits(54, 5) >= 18
                || source_a >= 249
                || source_b >= 249
                || (self.dest as u32) + components > 255
            {
                if self.general_tex(false) {
                    return InsnFlow::Break;
                }
                return InsnFlow::Fail(index, "native array explicit-LOD sample mode");
            }
            if !tex_bindless {
                self.result.required_texture_buffer = tex_binding;
            }
            self.copy_reg(250, source_a);
            self.copy_reg(251, source_a + 1);
            self.copy_reg(252, source_b);
            let bound = 0xc000_0000_0000_0000u64
                | self.predicate
                | self.dest
                | (250u64 << 8)
                | (((source_b + 1) as u64) << 20)
                | (3u64 << 28)
                | ((mask as u64) << 31)
                | ((insn.bits(40, 14) as u64) << 36)
                | ((insn.bits(90, 1) as u64) << 49)
                | (7u64 << 51)
                | ((lod as u64) << 55);
            if !self.emit_tex_helper(tex_bindless, tex_binding, bound) {
                return InsnFlow::Fail(index, "native texture descriptor buffer conflict");
            }
            return InsnFlow::Break;
        }

        if dimension == 1 && lod == 3 && insn.bits(76, 2) == 1 {
            let count = mask.count_ones();
            if insn.bits(60, 1) == 0
                || depth_compare
                || count == 0
                || insn.bits(81, 3) != 7
                || insn.bits(59, 1) != 0
                || insn.bits(40, 14) > 0x1fff
                || insn.bits(54, 5) >= 18
                || (source_a & 1) != 0
                || source_a > 248
                || (source_b & 1) != 0
                || source_b > 248
                || self.dest >= 250
                || (count > 1 && (self.dest & 1) != 0)
                || (count <= 2 && split)
                || (count > 2 && (second_dest >= 250 || (count == 4 && (second_dest & 1) != 0)))
            {
                if self.general_tex(false) {
                    return InsnFlow::Break;
                }
                return InsnFlow::Fail(index, "native explicit-LOD offset sample mode");
            }
            if !tex_bindless {
                self.result.required_texture_buffer = tex_binding;
            }
            self.copy_reg(250, source_a);
            self.copy_reg(251, source_a + 1);
            self.copy_reg(252, source_b);
            self.copy_reg(253, source_b + 1);
            let bound = 0xc000_0000_0000_0000u64
                | self.predicate
                | 250
                | (250u64 << 8)
                | (252u64 << 20)
                | (2u64 << 28)
                | ((mask as u64) << 31)
                | ((insn.bits(40, 14) as u64) << 36)
                | ((insn.bits(90, 1) as u64) << 49)
                | (7u64 << 51)
                | (1u64 << 54)
                | (3u64 << 55);
            if !self.emit_tex_helper(tex_bindless, tex_binding, bound) {
                return InsnFlow::Fail(index, "native texture descriptor buffer conflict");
            }
            for component in 0..count {
                let dst_c = if component < 2 {
                    (self.dest as u32) + component
                } else {
                    second_dest + component - 2
                };
                self.copy_reg(dst_c, 250 + component);
            }
            return InsnFlow::Break;
        }

        if dimension == 7
            && !depth_compare
            && ((insn.bits(60, 1) != 0 && lod == 0) || (insn.bits(60, 1) == 0 && lod == 3))
        {
            let scalar = insn.bits(60, 1) != 0;
            let cnt = mask.count_ones();
            if mask == 0
                || insn.bits(76, 2) != 0
                || insn.bits(81, 3) != 7
                || insn.bits(59, 1) != 0
                || insn.bits(40, 14) > 0x1fff
                || insn.bits(54, 5) >= 18
                || (source_a & if scalar { 1 } else { 3 }) != 0
                || (scalar && (source_b & 1) != 0)
                || source_a >= (if scalar { 248 } else { 245 })
                || source_b >= 248
                || self.dest >= 248
                || (cnt > 1 && (self.dest & 1) != 0)
                || (cnt > 2 && (!split || second_dest >= 248))
                || (cnt > 3 && (second_dest & 1) != 0)
            {
                if self.general_tex(false) {
                    return InsnFlow::Break;
                }
                return InsnFlow::Fail(index, "native scalar cube array sample mode");
            }
            if !tex_bindless {
                self.result.required_texture_buffer = tex_binding;
            }
            self.copy_reg(250, source_a);
            self.copy_reg(251, source_a + 1);
            self.copy_reg(252, if scalar { source_b } else { source_a + 2 });
            self.copy_reg(253, if scalar { source_b + 1 } else { source_a + 3 });
            let bound = 0xc000_0000_0000_0000u64
                | self.predicate
                | 250
                | (250u64 << 8)
                | ((if scalar { 255u64 } else { source_b as u64 }) << 20)
                | (7u64 << 28)
                | ((mask as u64) << 31)
                | ((insn.bits(40, 14) as u64) << 36)
                | ((insn.bits(90, 1) as u64) << 49)
                | (7u64 << 51)
                | ((lod as u64) << 55);
            if !self.emit_tex_helper(tex_bindless, tex_binding, bound) {
                return InsnFlow::Fail(index, "native texture descriptor buffer conflict");
            }
            for component in 0..cnt {
                let dst_c = if component < 2 {
                    (self.dest as u32) + component
                } else {
                    second_dest + component - 2
                };
                self.copy_reg(dst_c, 250 + component);
            }
            return InsnFlow::Break;
        }

        if dimension == 7 && depth_compare && lod == 0 && !split && mask == 1 {
            if insn.bits(60, 1) != 0
                || insn.bits(76, 2) != 0
                || insn.bits(81, 3) != 7
                || insn.bits(59, 1) != 0
                || insn.bits(40, 14) > 0x1fff
                || insn.bits(54, 5) >= 18
                || (source_a & 3) != 0
                || source_a > 244
                || source_b >= 248
                || self.dest >= 248
            {
                if self.general_tex(false) {
                    return InsnFlow::Break;
                }
                return InsnFlow::Fail(index, "native cube array depth comparison sample mode");
            }
            if !tex_bindless {
                self.result.required_texture_buffer = tex_binding;
            }
            let bound = 0xc000_0000_0000_0000u64
                | self.predicate
                | self.dest
                | ((source_a as u64) << 8)
                | ((source_b as u64) << 20)
                | (7u64 << 28)
                | (1u64 << 31)
                | ((insn.bits(40, 14) as u64) << 36)
                | ((insn.bits(90, 1) as u64) << 49)
                | (1u64 << 50)
                | (7u64 << 51);
            if !self.emit_tex_helper(tex_bindless, tex_binding, bound) {
                return InsnFlow::Fail(index, "native texture descriptor buffer conflict");
            }
            return InsnFlow::Break;
        }

        let aoffi = insn.bits(76, 1) != 0;
        if dimension == 1 && (lod == 2 || (lod <= 1 && (mask == 5 || mask == 6 || aoffi))) {
            let count = mask.count_ones();
            let binding = insn.bits(54, 5);
            if half
                || depth_compare
                || mask == 0
                || insn.bits(60, 1) == 0
                || insn.bits(77, 1) != 0
                || (aoffi && lod > 1)
                || insn.bits(81, 3) != 7
                || insn.bits(59, 1) != 0
                || insn.bits(40, 14) > 0x1fff
                || binding >= 18
                || ((lod == 2 || aoffi) && (source_a & 1) != 0)
                || source_a >= 248
                || source_b >= 248
                || self.dest >= 248
                || (count > 1 && ((self.dest & 1) != 0 || self.dest + 1 >= 248))
                || (if count <= 2 {
                    split
                } else {
                    !split || second_dest >= 248
                })
                || (count == 4 && ((second_dest & 1) != 0 || second_dest + 1 >= 248))
            {
                if self.general_tex(false) {
                    return InsnFlow::Break;
                }
                return InsnFlow::Fail(index, "native biased texture sample mode");
            }
            let bindless = binding >= 3
                || (self.result.required_texture_buffer != u32::MAX
                    && self.result.required_texture_buffer != binding);
            if !bindless {
                self.result.required_texture_buffer = binding;
            }
            if bindless {
                self.emit(
                    0x4c98_0000_0007_0000u64
                        | 248
                        | (15u64 << 39)
                        | ((insn.bits(40, 14) as u64) << 20)
                        | ((binding as u64) << 34),
                );
                if lod == 2 || aoffi {
                    self.copy_reg(249, source_b);
                }
            }
            if lod != 2 && !aoffi {
                self.copy_reg(250, source_a);
                self.copy_reg(251, source_b);
            }
            let ra = if lod == 2 || aoffi { source_a } else { 250 };
            let rb = if bindless {
                248
            } else if lod == 2 || aoffi {
                source_b
            } else {
                255
            };
            self.emit(
                (if bindless {
                    0xde80_0000_0000_0000u64
                } else {
                    0xc000_0000_0000_0000u64
                }) | self.predicate
                    | 250
                    | ((ra as u64) << 8)
                    | ((rb as u64) << 20)
                    | (2u64 << 28)
                    | ((mask as u64) << 31)
                    | (7u64 << 51)
                    | ((insn.bits(90, 1) as u64) << 49)
                    | ((lod as u64) << (if bindless { 37 } else { 55 }))
                    | ((aoffi as u64) << (if bindless { 36 } else { 54 }))
                    | (if bindless {
                        0
                    } else {
                        (insn.bits(40, 14) as u64) << 36
                    }),
            );
            for component in 0..count {
                let dst_c = if component < 2 {
                    (self.dest as u32) + component
                } else {
                    second_dest + component - 2
                };
                self.copy_reg(dst_c, 250 + component);
            }
            return InsnFlow::Break;
        }

        if dimension == 5 && depth_compare && lod <= 1 && !split && mask == 1 {
            if insn.bits(60, 1) == 0
                || insn.bits(76, 2) != 0
                || insn.bits(81, 3) != 7
                || insn.bits(59, 1) != 0
                || insn.bits(40, 14) > 0x1fff
                || insn.bits(54, 5) >= 18
                || (source_a & 1) != 0
                || (source_b & 1) != 0
                || source_a + 1 >= reserved_register
                || source_b + 1 >= reserved_register
                || (self.dest as u32) >= reserved_register
            {
                if self.general_tex(false) {
                    return InsnFlow::Break;
                }
                return InsnFlow::Fail(index, "native array depth comparison sample mode");
            }
            if !tex_bindless {
                self.result.required_texture_buffer = tex_binding;
            }
            for i in 0..3 {
                let source = if i < 2 { source_a + i } else { source_b };
                self.copy_reg(250 + i, source);
            }
            let bound = 0xc000_0000_0000_0000u64
                | self.predicate
                | self.dest
                | (250u64 << 8)
                | (((source_b + 1) as u64) << 20)
                | (3u64 << 28)
                | (1u64 << 31)
                | ((insn.bits(40, 14) as u64) << 36)
                | ((insn.bits(90, 1) as u64) << 49)
                | (1u64 << 50)
                | (7u64 << 51)
                | ((lod as u64) << 55);
            if !self.emit_tex_helper(tex_bindless, tex_binding, bound) {
                return InsnFlow::Fail(index, "native texture descriptor buffer conflict");
            }
            return InsnFlow::Break;
        }

        if dimension == 5 && lod == 2 && !lower_group_disabled("array2d_bias") {
            if half
                || insn.bits(60, 1) == 0
                || depth_compare
                || mask != 15
                || !split
                || insn.bits(76, 2) != 0
                || insn.bits(81, 3) != 7
                || insn.bits(59, 1) != 0
                || insn.bits(40, 14) > 0x1fff
                || insn.bits(54, 5) != 2
                || (source_a & 1) != 0
                || (source_b & 1) != 0
                || source_a >= 249
                || source_b >= 249
                || (self.dest & 1) != 0
                || self.dest >= 254
                || (second_dest & 1) != 0
                || second_dest >= 254
            {
                if self.general_tex(false) {
                    return InsnFlow::Break;
                }
                return InsnFlow::Fail(index, "native Array2D bias texture mode");
            }
            if self.result.required_texture_buffer != u32::MAX
                && self.result.required_texture_buffer != 2
            {
                return InsnFlow::Fail(index, "native texture descriptor buffer conflict");
            }
            self.result.required_texture_buffer = 2;
            self.copy_reg(250, source_a);
            self.copy_reg(251, source_a + 1);
            self.copy_reg(252, source_b);
            self.copy_reg(253, source_b + 1);
            self.emit(
                0xc000_0000_0000_0000u64
                    | self.predicate
                    | 250
                    | (250u64 << 8)
                    | (253u64 << 20)
                    | (3u64 << 28)
                    | ((mask as u64) << 31)
                    | ((insn.bits(40, 14) as u64) << 36)
                    | ((insn.bits(90, 1) as u64) << 49)
                    | (7u64 << 51)
                    | (2u64 << 55),
            );
            self.copy_reg(self.dest as u32, 250);
            self.copy_reg((self.dest as u32) + 1, 251);
            self.copy_reg(second_dest, 252);
            self.copy_reg(second_dest + 1, 253);
            return InsnFlow::Break;
        }

        if (dimension == 3 && (lod == 0 || lod == 1 || lod == 3))
            || (dimension == 2 && (lod <= 1 || (lod == 2 && !lower_group_disabled("cube3d_lod"))))
        {
            let lod_register = (dimension == 3 && lod == 3) || (dimension == 2 && lod == 2);
            let components = mask.count_ones();
            if insn.bits(60, 1) == 0
                || depth_compare
                || components == 0
                || insn.bits(76, 2) != 0
                || insn.bits(81, 3) != 7
                || insn.bits(59, 1) != 0
                || insn.bits(40, 14) > 0x1fff
                || insn.bits(54, 5) >= 18
                || (source_a & 1) != 0
                || (lod_register && (source_b & 1) != 0)
                || source_a >= 249
                || source_b >= 249
                || self.dest == 255
                || (components > 1 && ((self.dest & 1) != 0 || self.dest >= 254))
                || (components > 2 && (!split || second_dest >= 248))
                || (components == 4 && (second_dest & 1) != 0)
            {
                if self.general_tex(false) {
                    return InsnFlow::Break;
                }
                return InsnFlow::Fail(index, "native cube explicit-LOD sample mode");
            }
            let binding = insn.bits(54, 5);
            let bindless = binding >= 3
                || (self.result.required_texture_buffer != u32::MAX
                    && self.result.required_texture_buffer != binding);
            if !bindless {
                self.result.required_texture_buffer = binding;
            }
            self.copy_reg(if bindless { 252 } else { 250 }, source_a);
            self.copy_reg(if bindless { 253 } else { 251 }, source_a + 1);
            self.copy_reg(if bindless { 254 } else { 252 }, source_b);
            if bindless {
                self.emit(
                    0x4c98_0000_0007_0000u64
                        | 250
                        | (15u64 << 39)
                        | ((insn.bits(40, 14) as u64) << 20)
                        | ((binding as u64) << 34),
                );
                if lod_register {
                    self.copy_reg(251, source_b + 1);
                }
            }
            let ra = if bindless { 252u64 } else { 250u64 };
            let rb = if bindless {
                250u64
            } else if lod_register {
                (source_b + 1) as u64
            } else {
                255u64
            };
            self.emit(
                (if bindless {
                    0xde80_0000_0000_0000u64
                } else {
                    0xc000_0000_0000_0000u64
                }) | self.predicate
                    | 250
                    | (ra << 8)
                    | (rb << 20)
                    | ((if dimension == 3 { 6u64 } else { 4u64 }) << 28)
                    | ((mask as u64) << 31)
                    | (if bindless {
                        0
                    } else {
                        (insn.bits(40, 14) as u64) << 36
                    })
                    | ((insn.bits(90, 1) as u64) << 49)
                    | (7u64 << 51)
                    | ((lod as u64) << (if bindless { 37 } else { 55 })),
            );
            for component in 0..components {
                let dst_c = if component < 2 {
                    (self.dest as u32) + component
                } else {
                    second_dest + component - 2
                };
                self.copy_reg(dst_c, 250 + component);
            }
            return InsnFlow::Break;
        }

        if split {
            for (i, &m) in RGBA_MASKS.iter().enumerate() {
                if m == mask {
                    swizzle = i as u32;
                }
            }
        } else {
            for (i, &m) in RG_MASKS.iter().enumerate() {
                if m == mask {
                    swizzle = i as u32;
                }
            }
        }

        if native_bindless
            || insn.bits(60, 1) == 0
            || (dimension != 1 && dimension != 5)
            || swizzle == u32::MAX
            || insn.bits(76, 2) != 0
            || insn.bits(81, 3) != 7
            || (lod > 1 && (lod != 3 || dimension != 1 || depth_compare))
            || (lod == 3 && ((source_a & 1) != 0 || source_a >= 249))
            || insn.bits(59, 1) != 0
            || insn.bits(40, 14) > 0x1fff
            || insn.bits(54, 5) >= 18
            || self.dest == 255
            || (!half
                && (mask & (mask - 1)) != 0
                && ((self.dest & 1) != 0 || self.dest >= 254))
            || (!half && split && mask == 15 && ((second_dest & 1) != 0 || second_dest >= 254))
            || (depth_compare
                && (dimension != 1
                    || split
                    || mask != 1
                    || (source_a & 1) != 0
                    || source_a >= 249))
            || (dimension == 5 && ((source_a & 1) != 0 || source_a >= 249))
        {
            if !self.general_tex(false) {
                return InsnFlow::Fail(index, "native texture mode or descriptor binding");
            }
            return InsnFlow::Break;
        }

        let binding = insn.bits(54, 5);
        if binding >= 3
            || (self.result.required_texture_buffer != u32::MAX
                && self.result.required_texture_buffer != binding)
        {
            if half || dimension != 1 || depth_compare || lod > 1 {
                if self.general_tex(false) {
                    return InsnFlow::Break;
                }
                return InsnFlow::Fail(index, "native mixed-bank texture sample mode");
            }
            self.copy_reg(250, source_a);
            self.copy_reg(251, source_b);
            self.emit(
                0x4c98_0000_0007_0000u64
                    | 253
                    | (15u64 << 39)
                    | ((insn.bits(40, 14) as u64) << 20)
                    | ((binding as u64) << 34),
            );
            self.emit(
                0xde80_0000_0000_0000u64
                    | self.predicate
                    | 250
                    | (250u64 << 8)
                    | (253u64 << 20)
                    | (2u64 << 28)
                    | ((mask as u64) << 31)
                    | ((lod as u64) << 37)
                    | (7u64 << 51)
                    | ((insn.bits(90, 1) as u64) << 49),
            );
            let count = mask.count_ones();
            for component in 0..count {
                let dst_c = if component < 2 {
                    (self.dest as u32) + component
                } else {
                    second_dest + component - 2
                };
                self.copy_reg(dst_c, 250 + component);
            }
            return InsnFlow::Break;
        }

        self.result.required_texture_buffer = binding;
        let mode_bits = if dimension == 5 {
            if lod != 0 { 8u64 } else { 7u64 }
        } else if depth_compare {
            if lod != 0 { 6u64 } else { 4u64 }
        } else if lod == 3 {
            3u64
        } else if lod != 0 {
            2u64
        } else {
            1u64
        };
        self.emit(
            (if half {
                0xd000_0000_0000_0000u64
            } else {
                0xd800_0000_0000_0000u64
            }) | self.predicate
                | self.dest
                | ((insn.bits(24, 8) as u64) << 8)
                | ((insn.bits(32, 8) as u64) << 20)
                | ((insn.bits(64, 8) as u64) << 28)
                | ((insn.bits(40, 14) as u64) << 36)
                | ((insn.bits(90, 1) as u64) << 49)
                | ((swizzle as u64) << 50)
                | (mode_bits << 53),
        );
        InsnFlow::Break
    }

    fn lower_tex_uniform_operand_list(&mut self) -> InsnFlow {
        let index = self.index;
        let insn = self.insn;
        let mask = insn.bits(72, 4);
        let second_dest = insn.bits(64, 8);
        let split = second_dest != 255;
        let depth_compare = insn.bits(78, 1) != 0;
        let dimension = insn.bits(61, 3);
        let lod = insn.bits(87, 3);
        let source_a = insn.bits(24, 8);
        let source_b = insn.bits(32, 8);
        let offsets = insn.bits(76, 1) != 0;
        let handle_reg = self.uniform_register(insn.bits(40, 6));
        const COORDINATE_COUNT: [u32; 8] = [1, 2, 3, 3, 2, 3, 0, 4];
        const MAXWELL_TYPE: [u64; 8] = [0, 2, 4, 6, 1, 3, 0, 7];
        let reg_limit = self.scratch_limit;
        let coordinates = COORDINATE_COUNT[dimension as usize];
        let has_lod = lod == 2 || lod == 3 || lod == 6 || lod == 7;
        let count =
            coordinates + u32::from(has_lod) + u32::from(offsets) + u32::from(depth_compare);
        if handle_reg == u32::MAX
            || handle_reg == 255
            || insn.bits(46, 14) != 0
            || dimension == 6
            || insn.bits(77, 1) != 0
            || insn.bits(79, 2) != 0
            || insn.bits(81, 3) != 7
            || insn.bits(84, 3) != 1
            || insn.bits(91, 1) == 0
            || insn.bits(92, 13) != 0
            || (lod > 3 && lod != 6 && lod != 7)
            || (depth_compare && mask != 1)
            || mask == 0
            || (insn.bits(60, 1) == 0 && count <= 4)
        {
            return InsnFlow::Fail(index, "native uniform texture mode");
        }
        let in_a = if count <= 4 {
            (count + 1) / 2
        } else {
            coordinates
        };
        let value = |i: u32| -> u32 {
            if i < in_a {
                if source_a == 255 { 255 } else { source_a + i }
            } else if source_b == 255 {
                255
            } else {
                source_b + (i - in_a)
            }
        };
        let components = mask.count_ones();
        let low_count = if split { components.min(2) } else { components };
        let high_count = if components > 2 { components - 2 } else { 1 };
        if (source_a != 255 && source_a + in_a > reg_limit)
            || (count > in_a && source_b != 255 && source_b + (count - in_a) > reg_limit)
            || (self.dest != 255 && (self.dest as u32) + low_count > reg_limit)
            || (split && second_dest + high_count > reg_limit)
        {
            return InsnFlow::Fail(index, "native uniform texture register overflow");
        }
        for i in 0..coordinates {
            self.copy_reg(250 + i, value(i));
        }
        let mut meta = 246u32;
        self.emit_bindless_handle(meta, handle_reg, self.native_predicate);
        meta += 1;
        let mut next = coordinates;
        if has_lod {
            self.copy_reg(meta, value(next));
            meta += 1;
            next += 1;
        }
        if offsets {
            self.copy_reg(meta, value(next));
            meta += 1;
            next += 1;
        }
        if depth_compare {
            self.copy_reg(meta, value(next));
        }
        self.emit(
            0xde80_0000_0000_0000u64
                | self.predicate
                | 250
                | (250u64 << 8)
                | (246u64 << 20)
                | (MAXWELL_TYPE[dimension as usize] << 28)
                | ((mask as u64) << 31)
                | ((offsets as u64) << 36)
                | ((lod as u64) << 37)
                | ((insn.bits(90, 1) as u64) << 49)
                | ((depth_compare as u64) << 50)
                | (7u64 << 51),
        );
        for i in 0..components {
            let target = if !split || i < 2 {
                if self.dest == 255 {
                    255
                } else {
                    (self.dest as u32) + i
                }
            } else {
                second_dest + (i - 2)
            };
            if target != 255 {
                self.copy_reg(target, 250 + i);
            }
        }
        InsnFlow::Break
    }
}

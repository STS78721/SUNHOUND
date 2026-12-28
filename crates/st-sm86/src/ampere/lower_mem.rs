//! Memory, constant load, global/shared/local load/store, atomics, surface ops,
//! attribute/IPA/geometry output, barrier, and NOP opcodes.

use crate::ampere::{
    lower::{InsnFlow, LowerCtx},
    lower_group_disabled,
};

impl<'a> LowerCtx<'a> {
    pub(crate) fn lower_mem(&mut self) -> InsnFlow {
        let index = self.index;
        let insn = self.insn;
        let opcode = self.opcode;

        match opcode {
            0xab9 | 0xabb => {
                // ULDC U32/U64 direct or indexed, U8/U16 direct.
                let uniform_dest = insn.bits(16, 8);
                let index_reg = insn.bits(24, 8);
                let width = insn.bits(73, 3);
                let subword = opcode == 0xab9 && (width == 0 || width == 2);
                let alignment = if width == 0 {
                    1u32
                } else if width == 2 {
                    2u32
                } else {
                    4u32
                };
                let target = self.uniform_register(uniform_dest);
                let index_target = if opcode == 0xabb {
                    self.uniform_register(index_reg)
                } else {
                    255u32
                };
                let expected_w2 = if opcode == 0xab9 { 0u32 } else { 0x0800_0000u32 };
                if target == u32::MAX
                    || target == 255
                    || (!subword && width != 4 && width != 5)
                    || (subword && insn.bits(38, 16) >= 0x8000)
                    || (opcode == 0xab9 && width == 5 && insn.bits(38, 16) > 0xfff8)
                    || (width == 5
                        && ((uniform_dest & 1) != 0
                            || self.uniform_register(uniform_dest + 1) != target + 1))
                    || self.bank() >= 18
                    || insn.bits(38, 16) % alignment != 0
                    || insn.bits(62, 2) != 0
                    || (insn.words[2] & !0xe00u32) != expected_w2
                    || index_target == u32::MAX
                {
                    return InsnFlow::Fail(index, "native uniform constant load mode");
                }
                if opcode == 0xab9 && width == 4 {
                    let cb = self.cbuf();
                    self.emit(
                        0x4c98_0000_0000_0000u64
                            | self.predicate
                            | (target as u64)
                            | (15u64 << 39)
                            | cb,
                    );
                } else if opcode == 0xab9 && width == 5 && insn.bits(38, 16) >= 0x8000 {
                    let cb = self.cbuf();
                    self.emit(
                        0x4c98_0000_0000_0000u64
                            | self.predicate
                            | (target as u64)
                            | (15u64 << 39)
                            | cb,
                    );
                    self.emit(
                        0x4c98_0000_0000_0000u64
                            | self.predicate
                            | ((target + 1) as u64)
                            | (15u64 << 39)
                            | (cb + (1u64 << 20)),
                    );
                } else {
                    let bnk = self.bank() as u64;
                    self.emit(
                        0xef90_0000_0000_0000u64
                            | self.predicate
                            | (target as u64)
                            | ((index_target as u64) << 8)
                            | ((insn.bits(38, 16) as u64) << 20)
                            | (bnk << 36)
                            | ((width as u64) << 48),
                    );
                }
                InsnFlow::Break
            }
            0xb82 => {
                // LDC, 8 to 64 bits, indexed byte offset, including segmented (.IS) addressing.
                let width = insn.bits(73, 3);
                let mode = insn.bits(78, 2);
                if width > 5
                    || (mode != 0 && mode != 2)
                    || (insn.words[2] & !0xce00u32) != 0
                    || (insn.words[1] & 0xf800_003f) != 0
                    || self.bank() >= 18
                    || (width == 5 && ((self.dest & 1) != 0 || self.dest >= 254))
                {
                    return InsnFlow::Fail(index, "native indexed constant load mode");
                }
                let bnk = self.bank() as u64;
                self.emit(
                    self.base(0xef90_0000_0000_0000u64)
                        | ((insn.bits(24, 8) as u64) << 8)
                        | ((insn.bits(38, 16) as u64) << 20)
                        | (bnk << 36)
                        | ((mode as u64) << 44)
                        | ((width as u64) << 48),
                );
                InsnFlow::Break
            }
            0x98e => {
                // RED.E.{ADD..XOR}.STRONG.GPU (op in bits 87-89, type in 73-75), register or uniform address.
                if (insn.words[2] & !0x0380_0e3fu32) == 0x0c10_e100 && insn.bits(24, 8) == 255 {
                    let address = self.uniform_register(insn.bits(64, 6));
                    let ty = insn.bits(73, 3);
                    let offset = ((insn.bits(40, 24) << 8) as i32) >> 8;
                    if address == u32::MAX
                        || (address & 1) != 0
                        || ty > 5
                        || !(-0x80000..=0x7ffff).contains(&offset)
                    {
                        return InsnFlow::Fail(index, "native global reduction uniform address");
                    }
                    self.emit(
                        0xebf8_0000_0000_0000u64
                            | self.predicate
                            | (insn.bits(32, 8) as u64)
                            | ((address as u64) << 8)
                            | ((ty as u64) << 20)
                            | ((insn.bits(87, 3) as u64) << 23)
                            | ((((offset as u32) & 0xf_ffff) as u64) << 28)
                            | (1u64 << 48),
                    );
                    return InsnFlow::Break;
                }
                let offset = ((insn.bits(40, 24) << 8) as i32) >> 8;
                let ty = insn.bits(73, 3);
                let operation = insn.bits(87, 4);
                let address = insn.bits(24, 8);
                if insn.bits(91, 1) != 0
                    || ty > 5
                    || operation > 7
                    || !(-0x80000..=0x7ffff).contains(&offset)
                    || (insn.bits(32, 8) >= 250 && insn.bits(32, 8) != 255)
                    || (address != 255
                        && (address >= 249 || (insn.bits(72, 1) != 0 && (address & 1) != 0)))
                {
                    return InsnFlow::Fail(index, "native global reduction mode");
                }
                self.emit(
                    0xebf8_0000_0000_0000u64
                        | self.predicate
                        | (insn.bits(32, 8) as u64)
                        | ((address as u64) << 8)
                        | ((ty as u64) << 20)
                        | ((operation as u64) << 23)
                        | ((((offset as u32) & 0xf_ffff) as u64) << 28)
                        | ((insn.bits(72, 1) as u64) << 48),
                );
                InsnFlow::Break
            }
            0xf8c => {
                // ATOMS.POPC.INC.32 with no returned value: one increment per active lane.
                let stride = insn.bits(78, 2);
                let offset = ((insn.bits(40, 24) << 8) as i32) >> 8;
                if self.dest != 255
                    || insn.bits(32, 8) != 0
                    || (offset & 3) != 0
                    || (insn.words[2] & !0xc000u32) != 0x0d00_003f
                {
                    return InsnFlow::Fail(index, "native shared increment mode");
                }
                let mut address = insn.bits(24, 8);
                if stride != 0 && address != 255 {
                    self.emit(
                        0x3848_0000_0000_0000u64
                            | self.predicate
                            | 251
                            | ((address as u64) << 8)
                            | (((stride + 1) as u64) << 20),
                    );
                    address = 251;
                }
                self.mov_imm(250, 1);
                self.emit(
                    0xec00_0000_0000_0000u64
                        | self.predicate
                        | 255
                        | ((address as u64) << 8)
                        | (250u64 << 20)
                        | (((((offset as u32) >> 2) & 0x3f_ffff) as u64) << 30),
                );
                InsnFlow::Break
            }
            0x38c => {
                // ATOMS.ADD, MIN, MAX, AND, OR, INC, DEC.U32.
                let offset = insn.bits(40, 24);
                let operation = insn.bits(87, 4);
                if (insn.words[2] & !0x0780_0000u32) != 0
                    || (offset & 3) != 0
                    || operation > 8
                    || operation == 3
                    || operation == 4
                {
                    return InsnFlow::Fail(index, "native shared atomic mode");
                }
                self.emit(
                    0xec00_0000_0000_0000u64
                        | self.predicate
                        | self.dest
                        | ((insn.bits(24, 8) as u64) << 8)
                        | ((insn.bits(32, 8) as u64) << 20)
                        | (((offset >> 2) as u64) << 30)
                        | ((operation as u64) << 52),
                );
                InsnFlow::Break
            }
            0x3a8 => {
                // ATOMG.E.<op>.STRONG.GPU U32 at a 64-bit register address plus an offset.
                let address = insn.bits(24, 8);
                let atom_op = insn.bits(87, 4);
                let offset = ((insn.bits(40, 24) << 8) as i32) >> 8;
                if (insn.words[2] & !0x0780_0000u32) != 0x001e_e100
                    || atom_op > 8
                    || (address & 1) != 0
                    || address >= 246
                    || !(-0x80000..=0x7ffff).contains(&offset)
                {
                    return InsnFlow::Fail(index, "native global atomic register mode");
                }
                self.emit(
                    0xed00_0000_0000_0000u64
                        | self.predicate
                        | self.dest
                        | ((address as u64) << 8)
                        | ((insn.bits(32, 8) as u64) << 20)
                        | ((((offset as u32) & 0xf_ffff) as u64) << 28)
                        | (1u64 << 48)
                        | ((atom_op as u64) << 52),
                );
                InsnFlow::Break
            }
            0x9a8 => {
                // ATOMG.E.ADD.STRONG.GPU U32 through a uniform pointer plus an offset.
                let address = self.uniform_register(insn.bits(64, 6));
                let offset = ((insn.bits(40, 24) << 8) as i32) >> 8;
                if insn.bits(24, 8) != 255
                    || !(-(1 << 19)..(1 << 19)).contains(&offset)
                    || (insn.words[2] & !0x3fu32) != 0x081e_e140
                    || address == u32::MAX
                    || (address & 1) != 0
                {
                    return InsnFlow::Fail(index, "native global atomic mode");
                }
                self.emit(
                    0xed00_0000_0000_0000u64
                        | self.predicate
                        | self.dest
                        | ((address as u64) << 8)
                        | ((insn.bits(32, 8) as u64) << 20)
                        | ((((offset as u32) & 0xf_ffff) as u64) << 28)
                        | (1u64 << 48),
                );
                InsnFlow::Break
            }
            0x59f => {
                // SURED.D.<op>.U32, direct descriptor.
                let binding = insn.bits(54, 5);
                let offset = insn.bits(40, 14);
                let coordinate = insn.bits(24, 8);
                let data = insn.bits(32, 8);
                let first_reserved = self.scratch_limit;
                let dimension = insn.bits(61, 3);
                let red_op = insn.bits(87, 3);
                let coord_count = if dimension >= 4 {
                    3u32
                } else if dimension >= 2 {
                    2u32
                } else {
                    1u32
                };
                if (insn.words[2] & !0x0380_0000u32) != 0x0010_e000
                    || dimension > 5
                    || insn.bits(59, 2) != 0
                    || binding >= 18
                    || offset > 0x1fff
                    || coordinate + coord_count > first_reserved
                    || (data >= first_reserved && data != 255)
                {
                    return InsnFlow::Fail(index, "native surface reduction mode");
                }
                if binding >= 3 && !lower_group_disabled("tex_bindless") {
                    self.emit(
                        0x4c98_0000_0007_0000u64
                            | 246
                            | (15u64 << 39)
                            | ((offset as u64) << 20)
                            | ((binding as u64) << 34),
                    );
                    self.emit(
                        0xeb50_0000_0000_0000u64
                            | self.predicate
                            | (data as u64)
                            | ((coordinate as u64) << 8)
                            | ((red_op as u64) << 24)
                            | ((dimension as u64) << 33)
                            | (246u64 << 39),
                    );
                    return InsnFlow::Break;
                }
                if self.result.required_surface_buffer != u32::MAX
                    && self.result.required_surface_buffer != binding
                {
                    return InsnFlow::Fail(index, "native surface descriptor buffer conflict");
                }
                self.result.required_surface_buffer = binding;
                self.emit(
                    0xeb50_0000_0000_0000u64
                        | self.predicate
                        | (data as u64)
                        | ((coordinate as u64) << 8)
                        | ((red_op as u64) << 24)
                        | ((dimension as u64) << 33)
                        | ((offset as u64) << 36)
                        | (1u64 << 51),
                );
                InsnFlow::Break
            }
            0xb97 => {
                // SULD.P.1D/1D buffer/2D/3D.IGN, direct descriptor, channel mask at 72-75.
                let binding = insn.bits(54, 5);
                let offset = insn.bits(40, 14);
                let coordinate = insn.bits(24, 8);
                let channels = insn.bits(72, 4);
                let dimension = insn.bits(61, 3);
                let coord_count = if dimension >= 4 {
                    3u32
                } else if dimension == 3 {
                    2u32
                } else {
                    1u32
                };
                let first_reserved = self.scratch_limit;
                if (insn.words[2] & !0xf00u32) != 0x001e_0000
                    || channels == 0
                    || dimension == 2
                    || dimension > 5
                    || binding >= 18
                    || offset > 0x1fff
                    || insn.bits(59, 2) != 0
                    || (self.dest as u32) >= first_reserved
                    || coordinate + coord_count > first_reserved
                {
                    return InsnFlow::Fail(index, "native formatted surface load mode");
                }
                if binding >= 3 && !lower_group_disabled("tex_bindless") {
                    self.emit(
                        0x4c98_0000_0007_0000u64
                            | 246
                            | (15u64 << 39)
                            | ((offset as u64) << 20)
                            | ((binding as u64) << 34),
                    );
                    self.emit(
                        self.base(0xeb00_0000_0000_0000u64)
                            | ((coordinate as u64) << 8)
                            | ((channels as u64) << 20)
                            | (7u64 << 30)
                            | ((dimension as u64) << 33)
                            | (246u64 << 39),
                    );
                    return InsnFlow::Break;
                }
                if self.result.required_surface_buffer != u32::MAX
                    && self.result.required_surface_buffer != binding
                {
                    return InsnFlow::Fail(index, "native surface descriptor buffer conflict");
                }
                self.result.required_surface_buffer = binding;
                self.emit(
                    self.base(0xeb00_0000_0000_0000u64)
                        | ((coordinate as u64) << 8)
                        | ((channels as u64) << 20)
                        | ((dimension as u64) << 33)
                        | ((offset as u64) << 36)
                        | (1u64 << 51),
                );
                InsnFlow::Break
            }
            0xb9b => {
                // SUST.P.1D_BUFFER/2D/3D.IGN, direct descriptor, channel mask at 72-75.
                let binding = insn.bits(54, 5);
                let offset = insn.bits(40, 14);
                let data = insn.bits(32, 8);
                let coordinate = insn.bits(24, 8);
                let dimension = insn.bits(61, 3);
                let channels = insn.bits(72, 4);
                let coord_count = if dimension >= 4 {
                    3u32
                } else if dimension == 3 {
                    2u32
                } else {
                    1u32
                };
                let data_count = channels.count_ones();
                let first_reserved = self.scratch_limit;
                if (insn.words[2] >> 16) != 0x0010
                    || channels == 0
                    || dimension == 2
                    || dimension > 5
                    || binding >= 18
                    || offset > 0x1fff
                    || insn.bits(59, 2) != 0
                    || data + data_count > first_reserved
                    || coordinate + coord_count > first_reserved
                {
                    return InsnFlow::Fail(index, "native formatted surface store mode");
                }
                if binding >= 3 && !lower_group_disabled("tex_bindless") {
                    self.emit(
                        0x4c98_0000_0007_0000u64
                            | 246
                            | (15u64 << 39)
                            | ((offset as u64) << 20)
                            | ((binding as u64) << 34),
                    );
                    self.emit(
                        0xeb20_0000_0000_0000u64
                            | self.predicate
                            | (data as u64)
                            | ((coordinate as u64) << 8)
                            | ((channels as u64) << 20)
                            | ((dimension as u64) << 33)
                            | (246u64 << 39),
                    );
                    return InsnFlow::Break;
                }
                if self.result.required_surface_buffer != u32::MAX
                    && self.result.required_surface_buffer != binding
                {
                    return InsnFlow::Fail(index, "native surface descriptor buffer conflict");
                }
                self.result.required_surface_buffer = binding;
                self.emit(
                    0xeb20_0000_0000_0000u64
                        | self.predicate
                        | (data as u64)
                        | ((coordinate as u64) << 8)
                        | ((channels as u64) << 20)
                        | ((dimension as u64) << 33)
                        | ((offset as u64) << 36)
                        | (1u64 << 51),
                );
                InsnFlow::Break
            }
            0x593 => {
                // SUATOM.D.IGN.<op>, direct descriptor.
                let binding = insn.bits(54, 5);
                let offset = insn.bits(40, 14);
                let data = insn.bits(32, 8);
                let coordinate = insn.bits(24, 8);
                let dimension = insn.bits(61, 3);
                let atom_op = insn.bits(87, 4);
                let coord_count = if dimension >= 4 {
                    3u32
                } else if dimension == 3 {
                    2u32
                } else {
                    1u32
                };
                let first_reserved = self.scratch_limit;
                if (insn.words[2] & !0x0780_0000u32) != 0x001e_e000
                    || atom_op > 8
                    || dimension == 2
                    || dimension > 5
                    || binding >= 18
                    || offset > 0x1fff
                    || insn.bits(59, 2) != 0
                    || coordinate + coord_count > first_reserved
                    || (data >= first_reserved && data != 255)
                    || ((self.dest as u32) >= first_reserved && self.dest != 255)
                {
                    return InsnFlow::Fail(index, "native formatted surface atomic mode");
                }
                if binding >= 3 && !lower_group_disabled("tex_bindless") {
                    self.emit(
                        0x4c98_0000_0007_0000u64
                            | 246
                            | (15u64 << 39)
                            | ((offset as u64) << 20)
                            | ((binding as u64) << 34),
                    );
                    self.emit(
                        self.base(0xea70_0000_0000_0000u64)
                            | ((coordinate as u64) << 8)
                            | ((data as u64) << 20)
                            | ((atom_op as u64) << 29)
                            | ((dimension as u64) << 33)
                            | (246u64 << 39),
                    );
                    return InsnFlow::Break;
                }
                if self.result.required_texture_buffer != u32::MAX
                    && self.result.required_texture_buffer != binding
                {
                    return InsnFlow::Fail(index, "native surface descriptor buffer conflict");
                }
                self.result.required_texture_buffer = binding;
                self.emit(
                    self.base(0xea00_0000_0000_0000u64)
                        | ((coordinate as u64) << 8)
                        | ((data as u64) << 20)
                        | ((atom_op as u64) << 29)
                        | ((dimension as u64) << 33)
                        | ((offset as u64) << 36),
                );
                InsnFlow::Break
            }
            0x918 => {
                if insn.words[1] != 0 || insn.words[2] != 0 {
                    return InsnFlow::Fail(index, "native NOP mode");
                }
                self.emit(0x50b0_0000_0000_0f00u64 | self.predicate);
                InsnFlow::Break
            }
            0x992 => {
                // MEMBAR.SC
                let scope = insn.bits(76, 3);
                if insn.words[1] != 0
                    || insn.words[2] != (scope << 12)
                    || !matches!(scope, 0 | 2 | 3 | 5)
                {
                    return InsnFlow::Fail(index, "native memory barrier scope");
                }
                let legacy_scope = match scope {
                    0 => 0u64,
                    2 => 1u64,
                    3 => 2u64,
                    _ => 3u64,
                };
                self.emit(0xef98_0000_0000_0000u64 | self.predicate | (legacy_scope << 8));
                InsnFlow::Break
            }
            0x9ab => {
                // ERRBAR
                if insn.words[1] != 0 || insn.words[2] != 0 {
                    return InsnFlow::Fail(index, "native error barrier mode");
                }
                self.emit(0xef98_0000_0000_0000u64 | self.predicate | (1u64 << 8));
                InsnFlow::Break
            }
            0xb1d => {
                // BAR.SYNC 0
                if insn.words[1] != 0
                    || (insn.words[2] & !0x0001_0000u32) != 0
                    || self.native_predicate != 7
                {
                    return InsnFlow::Fail(index, "native workgroup barrier mode");
                }
                self.emit(
                    0xf0a8_0000_0000_0000u64
                        | self.predicate
                        | (1u64 << 43)
                        | (1u64 << 44)
                        | (1u64 << 39)
                        | (7u64 << 39),
                );
                InsnFlow::Break
            }
            0x388 | 0x984 | 0x988 => {
                // Shared memory load/store with scaled register offsets.
                let width = insn.bits(73, 3);
                let stride = insn.bits(78, 2);
                let store = opcode != 0x984;
                let uniform_base = opcode != 0x388 && insn.bits(91, 1) != 0;
                let base_register = if uniform_base {
                    self.uniform_register(if opcode == 0x988 {
                        insn.bits(64, 6)
                    } else {
                        insn.bits(32, 8)
                    })
                } else {
                    255u32
                };
                let mode_bits = (if uniform_base { 0x0800_0000u32 } else { 0u32 })
                    | (if opcode == 0x988 { 0x3fu32 } else { 0u32 });
                if width > 6
                    || (insn.words[2] & !mode_bits) != ((width << 9) | (stride << 14))
                    || (opcode == 0x984 && !uniform_base && insn.bits(32, 8) != 0)
                    || (opcode == 0x988 && !uniform_base)
                    || base_register == u32::MAX
                {
                    return InsnFlow::Fail(index, "native shared memory addressing mode");
                }
                let mut address = insn.bits(24, 8);
                if stride != 0 && address != 255 {
                    self.emit(
                        0x3848_0000_0000_0000u64
                            | self.predicate
                            | 250
                            | ((address as u64) << 8)
                            | (((stride + 1) as u64) << 20),
                    );
                    address = 250;
                }
                if base_register != 255 {
                    self.emit(
                        0x5c10_0000_0000_0000u64
                            | self.predicate
                            | 250
                            | ((address as u64) << 8)
                            | ((base_register as u64) << 20),
                    );
                    address = 250;
                }
                let data = if store {
                    insn.bits(32, 8)
                } else {
                    self.dest as u32
                };
                self.emit(
                    (if store {
                        0xef58_0000_0000_0000u64
                    } else {
                        0xef48_0000_0000_0000u64
                    }) | self.predicate
                        | (data as u64)
                        | ((address as u64) << 8)
                        | ((insn.bits(40, 24) as u64) << 20)
                        | ((width as u64) << 48),
                );
                InsnFlow::Break
            }
            0x381 | 0x981 => {
                // LDG.E of 8 to 128 bits, register or uniform 64-bit address.
                let size = insn.bits(73, 3);
                let scoped_descriptor = opcode == 0x981 && insn.words[2] == 0x0c1e_bd00;
                let mut address = insn.bits(24, 8);
                if size > 6
                    || (opcode == 0x381 && insn.bits(32, 8) != 0)
                    || (size == 5 && (self.dest & 1) != 0)
                    || (size == 6 && (self.dest & 3) != 0)
                {
                    return InsnFlow::Fail(index, "native global load mode");
                }
                if opcode == 0x381 {
                    if (insn.words[2] & !0xfe0fu32) != 0x001e_0100
                        || (address & 1) != 0
                        || address >= 246
                    {
                        return InsnFlow::Fail(index, "native global load mode");
                    }
                } else if (insn.words[2] & 0xff) == 0
                    && insn.bits(76, 1) != 0
                    && insn.bits(90, 1) != 0
                    && insn.bits(62, 2) == 0
                {
                    if (address & 1) != 0 || address >= 246 {
                        return InsnFlow::Fail(index, "native global load descriptor address pair");
                    }
                } else {
                    let uniform_address = if insn.bits(38, 2) != 0 {
                        u32::MAX
                    } else {
                        self.uniform_register(insn.bits(32, 6))
                    };
                    if (insn.words[2] & !(0x0400_0000u32 | 0x3f | 0xe00 | 0xf000)) != 0x081e_0100
                        || uniform_address == u32::MAX
                        || (uniform_address & 1) != 0
                    {
                        return InsnFlow::Fail(index, "native global load uniform addressing mode");
                    }
                    if address == 255 {
                        address = uniform_address;
                    } else {
                        if insn.bits(90, 1) != 0 && ((address & 1) != 0 || address >= 246) {
                            return InsnFlow::Fail(
                                index,
                                "native global load register address pair",
                            );
                        }
                        self.emit(
                            0x5c10_0000_0000_0000u64
                                | self.predicate
                                | 250
                                | ((uniform_address as u64) << 8)
                                | ((address as u64) << 20)
                                | (1u64 << 47),
                        );
                        self.emit(
                            0x5c10_0000_0000_0000u64
                                | self.predicate
                                | 251
                                | (((uniform_address + 1) as u64) << 8)
                                | ((if insn.bits(90, 1) != 0 {
                                    address + 1
                                } else {
                                    255
                                } as u64)
                                    << 20)
                                | (1u64 << 43),
                        );
                        address = 250;
                    }
                }
                let load_pred = (7u32 - insn.bits(64, 3)) | (insn.bits(67, 1) << 3);
                let n_regs = if size < 4 { 1u32 } else { 1u32 << (size - 4) };
                let ldg_body = 0xeed0_0000_0000_0000u64
                    | self.dest
                    | ((address as u64) << 8)
                    | ((insn.bits(40, 24) as u64) << 20)
                    | (1u64 << 45)
                    | ((scoped_descriptor as u64) << 46)
                    | ((size as u64) << 48);
                if load_pred == 7 {
                    self.emit(ldg_body | self.predicate);
                } else if load_pred == 15 {
                    if self.dest != 255 {
                        for r in 0..n_regs {
                            self.mov_imm((self.dest as u32) + r, 0);
                        }
                    }
                } else {
                    let outer_pred = ((self.predicate >> 16) & 0xf) as u32;
                    if outer_pred == 7 {
                        self.emit(ldg_body | ((load_pred as u64) << 16));
                        if self.dest != 255 {
                            for r in 0..n_regs {
                                self.emit(
                                    0x0100_0000_0000_0000u64
                                        | (((load_pred ^ 8) as u64) << 16)
                                        | (self.dest + (r as u64))
                                        | (15u64 << 12),
                                );
                            }
                        }
                    } else {
                        if self.guarded_uniform || self.output_mask != 0 {
                            return InsnFlow::Fail(index, "native predicated global load mode");
                        }
                        self.save_predicate(1u32 << 6);
                        self.emit(
                            0x38a0_0000_0007_0000u64
                                | 252
                                | (255u64 << 8)
                                | (0x7ffffu64 << 20)
                                | (1u64 << 56)
                                | (((outer_pred ^ 8) as u64) << 39),
                        );
                        self.emit(
                            0x38a0_0000_0007_0000u64
                                | 254
                                | (255u64 << 8)
                                | (0x7ffffu64 << 20)
                                | (1u64 << 56)
                                | (((load_pred ^ 8) as u64) << 39),
                        );
                        self.emit(
                            0x5be0_0000_0007_0000u64
                                | 255
                                | (252u64 << 8)
                                | (254u64 << 20)
                                | (0xc0u64 << 28)
                                | (3u64 << 36)
                                | (255u64 << 39)
                                | (6u64 << 48),
                        );
                        self.emit(ldg_body | (6u64 << 16));
                        if self.dest != 255 {
                            self.emit(
                                0x5be0_0000_0007_0000u64
                                    | 255
                                    | (252u64 << 8)
                                    | (254u64 << 20)
                                    | (0x30u64 << 28)
                                    | (3u64 << 36)
                                    | (255u64 << 39)
                                    | (6u64 << 48),
                            );
                            for r in 0..n_regs {
                                self.emit(
                                    0x0100_0000_0000_0000u64
                                        | (6u64 << 16)
                                        | (self.dest + (r as u64))
                                        | (15u64 << 12),
                                );
                            }
                        }
                        self.restore_predicate(1u32 << 6);
                    }
                }
                InsnFlow::Break
            }
            0x386 | 0x986 => {
                // Global store of 32/64/128 bits, 64-bit address.
                let mut data = insn.bits(32, 8);
                let size = insn.bits(73, 3);
                if size > 6
                    || (data != 255
                        && ((size == 5 && (data & 1) != 0)
                            || (size == 6 && (data & 3) != 0)
                            || data + (if size < 4 { 1u32 } else { 1u32 << (size - 4) }) > 246))
                {
                    return InsnFlow::Fail(index, "native global store size");
                }
                if data == 255 && size > 4 {
                    data = if size == 6 { 248 } else { 250 };
                    for i in 0..(1u32 << (size - 4)) {
                        self.mov_imm(data + i, 0);
                    }
                }
                let mut address = insn.bits(24, 8);
                let extended = insn.bits(72, 1) != 0;
                if opcode == 0x986
                    && insn.bits(90, 1) != 0
                    && insn.bits(76, 1) != 0
                    && insn.bits(79, 1) == 0
                    && address != 255
                {
                    if (address & 1) != 0 || address >= 254 {
                        return InsnFlow::Fail(index, "native global store descriptor address pair");
                    }
                } else if opcode == 0x986 {
                    let uniform_address = self.uniform_register(insn.bits(64, 6));
                    if (insn.words[2] & !(0x0400_0000u32 | 0x4000u32 | 0x3f | 0xe00)) != 0x0810_a100
                        || uniform_address == u32::MAX
                        || (uniform_address & 1) != 0
                        || !extended
                    {
                        return InsnFlow::Fail(index, "native global store uniform addressing mode");
                    }
                    if address == 255 {
                        address = uniform_address;
                    } else {
                        if insn.bits(90, 1) != 0 && ((address & 1) != 0 || address >= 254) {
                            return InsnFlow::Fail(
                                index,
                                "native global store register address pair",
                            );
                        }
                        self.emit(
                            0x5c10_0000_0000_0000u64
                                | self.predicate
                                | 250
                                | ((uniform_address as u64) << 8)
                                | ((address as u64) << 20)
                                | (1u64 << 47),
                        );
                        self.emit(
                            0x5c10_0000_0000_0000u64
                                | self.predicate
                                | 251
                                | (((uniform_address + 1) as u64) << 8)
                                | ((if insn.bits(90, 1) != 0 {
                                    address + 1
                                } else {
                                    255
                                } as u64)
                                    << 20)
                                | (1u64 << 43),
                        );
                        address = 250;
                    }
                } else if (insn.words[2] & !0xe00u32) != 0x0010_a100 {
                    return InsnFlow::Fail(index, "native global store register addressing mode");
                }
                self.emit(
                    0xeed8_0000_0000_0000u64
                        | self.predicate
                        | (data as u64)
                        | ((address as u64) << 8)
                        | ((insn.bits(40, 24) as u64) << 20)
                        | ((extended as u64) << 45)
                        | ((size as u64) << 48),
                );
                InsnFlow::Break
            }
            0x91a => {
                // DEPBAR.LE SBn, count{, mask}
                if insn.words[0] != 0x791a
                    || (insn.words[1] & !0x7fffu32) != 0x8000
                    || insn.words[2] != 0
                {
                    return InsnFlow::Fail(index, "native dependency barrier mode");
                }
                InsnFlow::Break
            }
            0x324 | 0x924 => {
                // OUT (geometry emit/cut), register or immediate stream.
                if !self.options.geometry_stage {
                    return InsnFlow::Fail(index, "native geometry output outside geometry stage");
                }
                let ty = insn.bits(78, 2);
                if (insn.words[2] & !0xc000u32) != 0 {
                    return InsnFlow::Fail(index, "native geometry output mode");
                }
                if ty == 0 {
                    if self.dest == 255
                        && (insn.words[2] == 0 || (opcode == 0x324 && insn.words[1] == 255))
                    {
                        return InsnFlow::Break;
                    }
                    return InsnFlow::Fail(index, "native geometry finalization mode");
                }
                let handle = (insn.bits(24, 8) as u64) << 8;
                let flags = (ty as u64) << 39;
                if opcode == 0x324 {
                    if (insn.words[1] & !0xffu32) != 0 {
                        return InsnFlow::Fail(index, "native geometry output stream");
                    }
                    self.emit(
                        self.base(0xfbe0_0000_0000_0000u64)
                            | handle
                            | ((insn.words[1] as u64) << 20)
                            | flags,
                    );
                } else {
                    if insn.words[1] > 0x7ffff {
                        return InsnFlow::Fail(index, "native geometry output stream");
                    }
                    self.emit(
                        self.base(0xf6e0_0000_0000_0000u64)
                            | handle
                            | ((insn.words[1] as u64) << 20)
                            | flags,
                    );
                }
                InsnFlow::Break
            }
            0x923 => {
                // ISBERD map read (geometry/tessellation handle read, or task/mesh WG_INDEX/payload read)
                if self.options.task_mesh_stage != 0 {
                    let ra = insn.bits(24, 8);
                    let imm = insn.bits(40, 24);
                    if imm > 0x7ff {
                        return InsnFlow::Fail(index, "native task/mesh ISBERD offset out of range");
                    }
                    let subop: u64 = if ra == 255 && imm == 0 { 0 } else { 1 };
                    self.emit(
                        self.base(0xefd8_0000_0000_0000u64)
                            | ((ra as u64) << 8)
                            | ((imm as u64) << 20)
                            | (subop << 32),
                    );
                    return InsnFlow::Break;
                }
                if !self.options.geometry_stage && !self.options.tessellation_stage {
                    return InsnFlow::Fail(
                        index,
                        "native stage buffer read outside geometry stage",
                    );
                }
                if insn.bits(32, 32) != 0 || insn.words[2] != 0 || insn.bits(24, 8) == 255 {
                    return InsnFlow::Fail(index, "native stage buffer read mode");
                }
                self.emit(
                    self.base(0x5c98_0000_0000_0000u64)
                        | (15u64 << 39)
                        | ((insn.bits(24, 8) as u64) << 20),
                );
                InsnFlow::Break
            }
            0x927 => {
                // ISBEWR: task/mesh payload & mesh output writes, or no-op in other stages
                if self.options.task_mesh_stage != 0 {
                    let ra = insn.bits(24, 8);
                    let rb = insn.bits(32, 8);
                    let imm = insn.bits(40, 24);
                    let w2 = insn.words[2];
                    if imm > 0x7ff {
                        return InsnFlow::Fail(index, "native task/mesh ISBEWR offset out of range");
                    }
                    let subop: u64 = if self.options.task_mesh_stage == 1 {
                        if ra == 255 && imm == 4 {
                            0 // task_count = Rb
                        } else {
                            1 // tp[min((Ra + imm - 0x10) >> 2, 1023)] = Rb
                        }
                    } else if (w2 & 0x4000) != 0 {
                        2 // SKEW: mv[(Ra + imm) >> 2] = Rb
                    } else if ra == 255 && imm == 3 && (w2 & 0x0800) != 0 {
                        3 // mprims = Rb
                    } else {
                        4 // mib[(Ra + imm) - 4] = Rb & 0xff
                    };
                    self.emit(
                        0xeff0_0000_0000_0000u64
                            | self.predicate
                            | (rb as u64)
                            | ((ra as u64) << 8)
                            | ((imm as u64) << 20)
                            | (subop << 32),
                    );
                }
                InsnFlow::Break
            }
            0x34e => {
                // LEPC: 64-bit address of next instruction -> reads as zero.
                if insn.bits(24, 8) != 0
                    || insn.words[1] != 0
                    || insn.words[2] != 0
                    || self.dest >= 254
                {
                    return InsnFlow::Fail(index, "native program counter load mode");
                }
                self.mov_imm(self.dest as u32, 0);
                self.mov_imm((self.dest as u32) + 1, 0);
                InsnFlow::Break
            }
            0x357 => {
                if insn.bits(16, 8) != 0
                    || insn.bits(32, 32) != 0
                    || insn.words[2] != 0
                    || self.native_predicate != 7
                {
                    return InsnFlow::Fail(index, "native geometry prologue mode");
                }
                InsnFlow::Break
            }
            0x321 | 0x322 => {
                // ALD / AST
                let attr_mode = insn.bits(76, 2);
                let patch = attr_mode == 1 && insn.bits(24, 8) == 255;
                if !patch && attr_mode != 0 {
                    return InsnFlow::Fail(index, "native indexed/patch attribute access");
                }
                let output_attr = insn.bits(79, 1) != 0;
                let address = insn.bits(40, 10);
                let components = insn.bits(74, 2) + 1;
                if address % 4 != 0
                    || address + components * 4 > 0x400
                    || insn.bits(24, 8) != 255
                {
                    return InsnFlow::Fail(index, "native attribute address or indexing");
                }
                if opcode == 0x322 && address == 0x5c && components == 1 {
                    return InsnFlow::Break;
                }
                let mut value_reg = if opcode == 0x321 {
                    self.dest as u32
                } else {
                    insn.bits(32, 8)
                };
                if value_reg == 255 {
                    if opcode == 0x321 {
                        return InsnFlow::Break;
                    }
                    for i in 0..components {
                        self.mov_imm(250 + i, 0);
                    }
                    value_reg = 250;
                }
                if value_reg + components > 255 {
                    return InsnFlow::Fail(index, "native attribute register range");
                }
                let vertex = if opcode == 0x321 {
                    insn.bits(32, 8)
                } else {
                    insn.bits(64, 8)
                };
                let translated = (if opcode == 0x321 {
                    0xefd8_0000_0000_0000u64
                } else {
                    0xeff0_0000_0000_0000u64
                }) | self.predicate
                    | (value_reg as u64)
                    | (255u64 << 8)
                    | ((address as u64) << 20)
                    | ((output_attr as u64) << 32)
                    | ((vertex as u64) << 39)
                    | ((patch as u64) << 46)
                    | (((components - 1) as u64) << 47);
                self.emit(translated);
                InsnFlow::Break
            }
            0x387 | 0x987 | 0x983 => {
                // Local spill loads and stores with a byte offset.
                let store = opcode != 0x983;
                let uniform = opcode == 0x987 || (!store && insn.bits(91, 1) != 0);
                let data = insn.bits(32, 8);
                let offset = insn.bits(40, 24);
                let mut address = if uniform {
                    self.uniform_register(if store { insn.bits(64, 6) } else { data })
                } else {
                    insn.bits(24, 8)
                };
                let controls = if uniform {
                    insn.words[2] & !(0x0800_0000u32 | if store { 0x3f } else { 0 })
                } else {
                    insn.words[2]
                };
                if uniform
                    && (address == u32::MAX || insn.bits(24, 8) != 255 || insn.bits(91, 1) == 0)
                {
                    return InsnFlow::Fail(index, "native local uniform address mode");
                }
                let width = insn.bits(73, 3);
                let scratch = self.scratch_limit;
                if width == 5 || width == 6 {
                    let count = 1u32 << (width - 4);
                    let first = if store { data } else { self.dest as u32 };
                    if (!uniform && address != 255 && address >= scratch)
                        || (if store {
                            insn.bits(16, 8) != 0
                        } else {
                            !uniform && data != 0
                        })
                        || (if first == 255 {
                            !store
                        } else {
                            (first & (count - 1)) != 0 || first + count > scratch
                        })
                        || (offset & (count * 4 - 1)) != 0
                        || offset > 0x80_0000 - count * 4
                        || (if store {
                            controls != (0x0010_0000 | (width << 9))
                        } else {
                            controls != (0x0010_0000 | (width << 9))
                                && controls != (0x0030_0000 | (width << 9))
                        })
                    {
                        return InsnFlow::Fail(index, "native local vector spill mode");
                    }
                    if !store && address >= first && address < first + count {
                        self.emit(
                            0x5c98_0000_0000_0000u64
                                | self.predicate
                                | 251
                                | (15u64 << 39)
                                | ((address as u64) << 20),
                        );
                        address = 251;
                    }
                    for word in 0..count {
                        let reg_out = if first == 255 { 255 } else { first + word };
                        self.emit(
                            (if store {
                                0xef50_0000_0000_0000u64
                            } else {
                                0xef40_0000_0000_0000u64
                            }) | self.predicate
                                | (reg_out as u64)
                                | ((address as u64) << 8)
                                | (((offset + word * 4) as u64) << 20)
                                | (4u64 << 48),
                        );
                    }
                    return InsnFlow::Break;
                }
                if (!uniform && address != 255 && address >= scratch)
                    || (store && (insn.bits(16, 8) != 0 || (data != 255 && data >= scratch)))
                    || (!store && ((!uniform && data != 0) || (self.dest as u32) >= scratch))
                    || width > 4
                    || (store && width != 0 && width != 2 && width != 4)
                    || (offset & ((1u32 << (width / 2)) - 1)) != 0
                    || offset > 0x80_0000 - (1u32 << (width / 2))
                    || (if store {
                        controls != (0x0010_0000 | (width << 9))
                    } else {
                        controls != (0x0010_0000 | (width << 9))
                            && controls != (0x0030_0000 | (width << 9))
                    })
                {
                    return InsnFlow::Fail(index, "native local scalar spill mode");
                }
                self.emit(
                    (if store {
                        0xef50_0000_0000_0000u64
                    } else {
                        0xef40_0000_0000_0000u64
                    }) | self.predicate
                        | (if store { data as u64 } else { self.dest })
                        | ((address as u64) << 8)
                        | ((offset as u64) << 20)
                        | ((width as u64) << 48),
                );
                InsnFlow::Break
            }
            0x526 => {
                // IPA.PASS / CONSTANT with the attribute indexed by a uniform register.
                let index_register = self.uniform_register(insn.bits(24, 8));
                if index_register == u32::MAX
                    || insn.bits(32, 8) != 255
                    || (insn.bits(76, 4) != 0 && insn.bits(76, 4) != 4)
                    || insn.bits(81, 3) != 7
                {
                    return InsnFlow::Fail(index, "native indexed IPA mode");
                }
                if index_register == 255 {
                    self.emit(
                        self.base(0xe000_0000_0000_0000u64)
                            | (255u64 << 8)
                            | (255u64 << 20)
                            | ((insn.bits(64, 8) as u64) << 30)
                            | ((insn.bits(78, 1) as u64) << 55),
                    );
                    return InsnFlow::Break;
                }
                self.emit(
                    0x1c00_0000_0000_0000u64
                        | self.predicate
                        | 250
                        | ((index_register as u64) << 8)
                        | (((insn.bits(64, 8) * 4) as u64) << 20),
                );
                self.emit(
                    self.base(0xe000_0000_0000_0000u64)
                        | (250u64 << 8)
                        | (255u64 << 20)
                        | ((insn.bits(64, 8) as u64) << 30)
                        | (1u64 << 38)
                        | ((insn.bits(78, 1) as u64) << 55),
                );
                InsnFlow::Break
            }
            0x326 => {
                // IPA.PASS / CONSTANT, default or centroid sample location.
                if insn.bits(32, 8) != 255
                    || insn.bits(76, 2) > 1
                    || insn.bits(79, 1) != 0
                    || insn.bits(81, 3) != 7
                {
                    return InsnFlow::Fail(index, "native IPA interpolation mode");
                }
                self.emit(
                    self.base(0xe000_0000_0000_0000u64)
                        | (255u64 << 8)
                        | (255u64 << 20)
                        | ((insn.bits(64, 8) as u64) << 30)
                        | ((insn.bits(76, 2) as u64) << 52)
                        | ((insn.bits(78, 1) as u64) << 55),
                );
                InsnFlow::Break
            }
            _ => unreachable!("unexpected opcode in lower_mem: {opcode:#x}"),
        }
    }
}

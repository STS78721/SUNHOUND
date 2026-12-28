//! Main Ampere SM86 → Maxwell SM53 lowering engine (driver, context, handle tracking,
//! uniform register rewrite/guard, and opcode dispatch).

use crate::ampere::{
    Instruction, LoweredProgram, LoweringOptions,
    geometry_exit::{
        GEOMETRY_EXIT_SETUP_INSTRUCTIONS, GeometryExitEnvelope, analyze_geometry_exit,
    },
    prefix::{frustum_export_region, static_atexit_target},
};

#[derive(Debug, Clone, Copy)]
pub(crate) struct Relocation {
    pub output_index: u32,
    pub target: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CbufHandle {
    pub kind: u8,
    pub pred: u8,
    pub single_def: u8,
    pub is_upred: u8,
    pub b0: u8,
    pub b1: u8,
    pub o0: u16,
    pub o1: u16,
}

impl Default for CbufHandle {
    fn default() -> Self {
        Self {
            kind: 0,
            pred: 7,
            single_def: 0,
            is_upred: 0,
            b0: 0,
            b1: 0,
            o0: 0,
            o1: 0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct HandleState {
    pub reg: [CbufHandle; 256],
    pub p_up: [u8; 7],
}

impl Default for HandleState {
    fn default() -> Self {
        Self {
            reg: [CbufHandle::default(); 256],
            p_up: [0xff; 7],
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct HalfSource {
    pub reg: u32,
    pub swizzle: u32,
    pub absolute: bool,
    pub negate: bool,
}

pub(crate) enum InsnFlow {
    Break,
    Finish(u32),
    Fail(u32, &'static str),
}

/// UR0..UR(low_cap-1) live in R[uniform_base..237] and the next 6 URs in R240-R245 (R239 holds
/// the uniform predicates), so even/odd pairs stay adjacent. When max_native_gpr < 216,
/// uniform_base == 216 and low_cap == 22 (UR0-UR21 in R216-R237, UR22-UR27 in R240-R245).
/// URZ (63) maps to RZ (255).
#[inline]
pub(crate) fn map_uniform_register(uniform_base: u32, reg: u32) -> u32 {
    let low_cap = 238u32 - uniform_base;
    if reg < low_cap {
        uniform_base + reg
    } else if reg < low_cap + 6 {
        240 + (reg - low_cap)
    } else if reg == 63 {
        255
    } else {
        u32::MAX
    }
}

#[inline]
pub(crate) fn address_of(index: u32) -> u32 {
    0x50u32 + index * 8 + ((index + 1) / 3) * 8
}

pub(crate) struct LowerCtx<'a> {
    pub code: &'a [Instruction],
    pub options: LoweringOptions,
    pub result: LoweredProgram,
    pub atexit_target: Option<u32>,
    pub atexit_active: bool,
    pub geometry_exit: Option<GeometryExitEnvelope>,
    pub relocations: Vec<Relocation>,
    pub barrier_tokens: Vec<u32>,
    pub call_targets: Vec<u32>,
    pub call_links: Vec<u32>,
    pub main_exited: bool,
    pub computed_branch: bool,
    pub uses_uniform_bank: bool,
    pub uniform_base: u32,
    pub scratch_limit: u32,
    pub hmma_f32_registers_free: bool,
    pub needs_handle_track: bool,
    pub cur_handles: HandleState,

    // Per-instruction state:
    pub index: u32,
    pub insn: Instruction,
    pub opcode: u32,
    pub rewritten_uniform: bool,
    pub native_predicate: u32,
    pub guarded_uniform: bool,
    pub output_mask: u32,
    pub predicate: u64,
    pub dest: u64,
    pub operand_error: Option<&'static str>,
    pub active_link: Option<u32>,
    pub active_entry: u32,
}

impl<'a> LowerCtx<'a> {
    #[inline]
    pub fn uniform_register(&self, reg: u32) -> u32 {
        map_uniform_register(self.uniform_base, reg)
    }

    #[inline]
    pub fn emit(&mut self, word: u64) {
        self.result.instructions.push(word);
    }

    #[inline]
    pub fn base(&self, opcode_bits: u64) -> u64 {
        opcode_bits | self.predicate | self.dest
    }

    #[inline]
    pub fn bank(&self) -> u32 {
        let value = self.insn.bits(54, 5);
        if value == 24 { 17 } else { value }
    }

    #[inline]
    pub fn cbuf(&self) -> u64 {
        (((self.insn.bits(38, 16) / 4) as u64) << 20) | ((self.bank() as u64) << 34)
    }

    #[inline]
    pub fn valid_cbuf(&self) -> bool {
        self.insn.bits(91, 1) == 0 && self.bank() < 18 && (self.insn.bits(38, 16) % 4) == 0
    }

    pub fn emit_bindless_handle(&mut self, dst_reg: u32, handle_reg: u32, use_pg: u32) {
        let h = if self.needs_handle_track && handle_reg < 255 {
            self.cur_handles.reg[handle_reg as usize]
        } else {
            CbufHandle::default()
        };
        let mut matched = false;
        if h.kind != 0 {
            if h.is_upred != 0 {
                if h.pred == 7 {
                    matched = true;
                } else if use_pg != 7 {
                    let mapped = self.cur_handles.p_up[(use_pg & 7) as usize];
                    if mapped != 0xff {
                        let up_use = if (use_pg & 8) != 0 {
                            (mapped as u32) ^ 8
                        } else {
                            mapped as u32
                        };
                        matched = (h.pred as u32) == up_use;
                    }
                }
            } else {
                matched = h.pred == 7
                    || (h.pred as u32) == use_pg
                    || (use_pg != 7
                        && h.pred != 7
                        && use_pg != ((h.pred as u32) ^ 8)
                        && h.single_def != 0);
            }
        }
        if matched {
            self.emit(
                0x4c98_0000_0007_0000u64
                    | (dst_reg as u64)
                    | (15u64 << 39)
                    | ((h.o0 as u64) << 20)
                    | ((h.b0 as u64) << 34),
            );
            if h.kind == 2 {
                self.emit(
                    0x4c40_0000_0007_0000u64
                        | (dst_reg as u64)
                        | ((dst_reg as u64) << 8)
                        | ((h.o1 as u64) << 20)
                        | ((h.b1 as u64) << 34)
                        | (1u64 << 41)
                        | (7u64 << 48),
                );
            }
            return;
        }
        self.emit(
            0x5c98_0000_0007_0000u64
                | (dst_reg as u64)
                | (15u64 << 39)
                | ((handle_reg as u64) << 20),
        );
    }

    #[inline]
    pub fn save_predicate(&mut self, mask: u32) {
        self.emit(0x38e8_0000_0007_0000u64 | 253 | (255u64 << 8) | ((mask as u64) << 20));
    }

    #[inline]
    pub fn restore_predicate(&mut self, mask: u32) {
        self.emit(0x38f0_0000_0007_0000u64 | (253u64 << 8) | ((mask as u64) << 20));
    }

    pub fn predicate_lut(
        &mut self,
        mut lut: u32,
        a: u32,
        b: u32,
        c: u32,
        target: u32,
        uniform_c: bool,
    ) {
        let inputs = [a, b, c];
        for (i, &inp) in inputs.iter().enumerate() {
            if i == 2 && uniform_c {
                if (c & 7) == 7 {
                    self.emit(
                        0x0100_0000_0000_0000u64
                            | self.predicate
                            | 252
                            | (15u64 << 12)
                            | ((u32::MAX as u64) << 20),
                    );
                } else {
                    self.emit(
                        0x3800_0000_0000_0000u64
                            | self.predicate
                            | 252
                            | (239u64 << 8)
                            | ((((6 - (c & 7)) | (1u32 << 8)) as u64) << 20),
                    );
                    self.emit(
                        0x5c10_0000_0000_0000u64
                            | self.predicate
                            | 252
                            | (255u64 << 8)
                            | (252u64 << 20)
                            | (1u64 << 48),
                    );
                }
                if (c & 8) != 0 {
                    lut = ((lut & 0x55) << 1) | ((lut & 0xaa) >> 1);
                }
                continue;
            }
            self.emit(
                0x38a0_0000_0000_0000u64
                    | self.predicate
                    | ((250 + i) as u64)
                    | (255u64 << 8)
                    | (0x7ffffu64 << 20)
                    | (1u64 << 56)
                    | (((inp ^ 8) as u64) << 39),
            );
        }
        self.emit(
            0x5be0_0000_0000_0000u64
                | self.predicate
                | 255
                | (250u64 << 8)
                | (251u64 << 20)
                | ((lut as u64) << 28)
                | (3u64 << 36)
                | (252u64 << 39)
                | ((target as u64) << 48),
        );
    }

    #[inline]
    pub fn mov_imm(&mut self, reg: u32, value: u32) {
        self.emit(
            0x0100_0000_0000_0000u64
                | self.predicate
                | (reg as u64)
                | (15u64 << 12)
                | ((value as u64) << 20),
        );
    }

    pub fn materialize(
        &mut self,
        kind: u32,
        mut reg: u32,
        scratch: u32,
        absolute: bool,
        negate: bool,
    ) -> u32 {
        if kind == 3 {
            let mapped = self.uniform_register(reg);
            if mapped == u32::MAX {
                self.operand_error = Some("native uniform source register");
                return 255;
            }
            reg = mapped;
        } else if kind == 1 {
            self.mov_imm(scratch, self.insn.words[1]);
            reg = scratch;
        } else if kind == 2 {
            if !self.valid_cbuf() {
                self.operand_error = Some("native constant buffer address");
                return 255;
            }
            let cb = self.cbuf();
            self.emit(
                0x4c98_0000_0000_0000u64
                    | self.predicate
                    | (scratch as u64)
                    | (15u64 << 39)
                    | cb,
            );
            reg = scratch;
        }
        if absolute || negate {
            if reg != scratch {
                self.emit(
                    0x5c98_0000_0000_0000u64
                        | self.predicate
                        | (scratch as u64)
                        | ((reg as u64) << 20)
                        | (15u64 << 39),
                );
            }
            if absolute {
                self.emit(
                    0x0400_0000_0000_0000u64
                        | self.predicate
                        | (scratch as u64)
                        | ((scratch as u64) << 8)
                        | (0x7fff_ffffu64 << 20),
                );
            }
            if negate {
                self.emit(
                    0x0400_0000_0000_0000u64
                        | self.predicate
                        | (scratch as u64)
                        | ((scratch as u64) << 8)
                        | (0x8000_0000u64 << 20)
                        | (2u64 << 53),
                );
            }
            reg = scratch;
        }
        reg
    }

    pub fn operand(&mut self, which: u32, floating: bool) -> u32 {
        let form = self.insn.bits(9, 3);
        let mut reg = 0u32;
        let mut kind = 0u32;
        let mut abs = 0u32;
        let mut neg = 0u32;
        if which == 0 {
            reg = self.insn.bits(24, 8);
            abs = self.insn.bits(73, 1);
            neg = self.insn.bits(72, 1);
        } else {
            if !(1..=7).contains(&form) {
                self.operand_error = Some("native ALU source form");
                return 255;
            }
            let wide = if which == 1 {
                form == 4 || form == 5 || form == 6
            } else {
                form == 2 || form == 3 || form == 7
            };
            if wide {
                kind = if form == 6 || form == 7 {
                    3
                } else if form == 4 || form == 2 {
                    1
                } else {
                    2
                };
                if kind == 3 {
                    reg = self.insn.bits(32, 8);
                }
                if kind == 2 || kind == 3 {
                    abs = self.insn.bits(62, 1);
                    neg = self.insn.bits(63, 1);
                }
            } else {
                let upper = if which == 1 {
                    form == 2 || form == 3 || form == 7
                } else {
                    true
                };
                reg = self.insn.bits(if upper { 64 } else { 32 }, 8);
                abs = self.insn.bits(if upper { 74 } else { 62 }, 1);
                neg = self.insn.bits(if upper { 75 } else { 63 }, 1);
            }
        }
        self.materialize(
            kind,
            reg,
            250 + which,
            floating && abs != 0,
            floating && neg != 0,
        )
    }

    pub fn half_source(&mut self, which: u32) -> HalfSource {
        if which == 0 {
            return HalfSource {
                reg: self.insn.bits(24, 8),
                swizzle: self.insn.bits(74, 2),
                absolute: self.insn.bits(73, 1) != 0,
                negate: self.insn.bits(72, 1) != 0,
            };
        }
        let form = self.insn.bits(9, 3);
        let wide = if which == 1 {
            form == 4 || form == 5
        } else {
            form == 2 || form == 3
        };
        if wide {
            let immediate = form == 2 || form == 4;
            let reg = self.materialize(if immediate { 1 } else { 2 }, 255, 250 + which, false, false);
            return HalfSource {
                reg,
                swizzle: if immediate { 0 } else { self.insn.bits(60, 2) },
                absolute: !immediate && self.insn.bits(62, 1) != 0,
                negate: !immediate && self.insn.bits(63, 1) != 0,
            };
        }
        let upper = which == 2 || form == 2 || form == 3;
        HalfSource {
            reg: self.insn.bits(if upper { 64 } else { 32 }, 8),
            swizzle: self.insn.bits(if upper { 81 } else { 60 }, 2),
            absolute: self.insn.bits(if upper { 83 } else { 62 }, 1) != 0,
            negate: self.insn.bits(if upper { 84 } else { 63 }, 1) != 0,
        }
    }

    pub fn extract_half(&mut self, source: HalfSource, lane: u32, target: u32) {
        let high = source.swizzle == 3 || (source.swizzle == 0 && lane == 1);
        self.emit(
            0x5ca8_0000_0000_0000u64
                | self.predicate
                | (target as u64)
                | (2u64 << 8)
                | ((if source.swizzle == 1 { 2u64 } else { 1u64 }) << 10)
                | ((source.reg as u64) << 20)
                | ((high as u64) << 41)
                | ((source.negate as u64) << 45)
                | ((source.absolute as u64) << 49),
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn xmad(
        &mut self,
        target: u32,
        a: u32,
        b: u32,
        c: u32,
        a_high: bool,
        b_high: bool,
        mode: u32,
        immediate: bool,
    ) {
        let op = if immediate {
            0x3600_0000_0000_0000u64
        } else {
            0x5b00_0000_0000_0000u64
        };
        let b_field = if immediate {
            (b >> if b_high { 16 } else { 0 }) & 0xffff
        } else {
            b
        };
        self.emit(
            op | self.predicate
                | (target as u64)
                | ((a as u64) << 8)
                | ((b_field as u64) << 20)
                | (((!immediate && b_high) as u64) << 35)
                | ((c as u64) << 39)
                | ((mode as u64) << 50)
                | ((a_high as u64) << 53),
        );
    }

    pub fn multiply_low(&mut self, a: u32, b: u32, c: u32, immediate: bool, target: u32) {
        self.xmad(250, a, b, c, false, false, 0, immediate);
        self.xmad(251, a, b, 255, true, false, 0, immediate);
        self.xmad(251, a, b, 251, false, true, 0, immediate);
        let dst = if target == u32::MAX {
            self.dest
        } else {
            target as u64
        };
        self.emit(
            0x5c18_0000_0000_0000u64
                | self.predicate
                | dst
                | (251u64 << 8)
                | (250u64 << 20)
                | (16u64 << 39),
        );
    }

    pub fn multiply_high(&mut self, a: u32, b: u32, is_signed: bool) {
        self.xmad(250, a, b, 255, false, false, 0, false);
        self.xmad(251, a, b, 250, true, false, 2, false);
        self.xmad(250, a, b, 251, false, true, 1, false);
        self.xmad(252, a, b, 251, true, true, 2, false);
        self.emit(
            0x3828_0000_0000_0000u64 | self.predicate | 250 | (250u64 << 8) | (16u64 << 20),
        );
        self.emit(
            0x5c10_0000_0000_0000u64 | self.predicate | 249 | (250u64 << 8) | (252u64 << 20),
        );
        if is_signed {
            for (value, other) in [(a, b), (b, a)] {
                self.emit(
                    0x3828_0000_0000_0000u64
                        | self.predicate
                        | 246
                        | ((value as u64) << 8)
                        | (31u64 << 20)
                        | (1u64 << 48),
                );
                self.emit(
                    0x5c40_0000_0000_0000u64
                        | self.predicate
                        | 246
                        | (246u64 << 8)
                        | ((other as u64) << 20)
                        | (7u64 << 48),
                );
                self.emit(
                    0x5c10_0000_0000_0000u64
                        | self.predicate
                        | 249
                        | (249u64 << 8)
                        | (246u64 << 20)
                        | (1u64 << 48),
                );
            }
        }
    }

    pub fn carry_value(&mut self, pred: u32, negate: u32) {
        self.mov_imm(253, 1);
        self.emit(
            0x5ca0_0000_0000_0000u64
                | self.predicate
                | 253
                | (253u64 << 8)
                | (255u64 << 20)
                | ((pred as u64) << 39)
                | ((negate as u64) << 42),
        );
    }

    #[inline]
    pub fn copy_reg(&mut self, target: u32, source: u32) {
        self.emit(
            0x5c98_0000_0000_0000u64
                | self.predicate
                | (target as u64)
                | (15u64 << 39)
                | ((source as u64) << 20),
        );
    }
}

fn step_handle(
    st: &mut HandleState,
    insn: Instruction,
    uses_uniform_bank: bool,
    uniform_base: u32,
) {
    let pg = insn.bits(12, 4);
    if pg == 15 {
        return;
    }
    let op = insn.bits(0, 12);
    let clear_pred = |st: &mut HandleState, p: u32| {
        if p >= 7 {
            return;
        }
        st.p_up[p as usize] = 0xff;
        for h in &mut st.reg {
            if h.kind != 0 && h.is_upred == 0 && h.pred != 7 && ((h.pred as u32) & 7) == p {
                *h = CbufHandle::default();
            }
        }
    };
    let clear_upred = |st: &mut HandleState, up: u32| {
        if up >= 7 {
            return;
        }
        for h in &mut st.reg {
            if h.kind != 0 && h.is_upred != 0 && h.pred != 7 && ((h.pred as u32) & 7) == up {
                *h = CbufHandle::default();
            }
        }
        for k in 0..7 {
            if st.p_up[k] != 0xff && ((st.p_up[k] as u32) & 7) == up {
                st.p_up[k] = 0xff;
            }
        }
    };

    if op == 0x804 {
        st.p_up.fill(0xff);
        for h in &mut st.reg {
            if h.kind != 0 && h.is_upred == 0 && h.pred != 7 {
                *h = CbufHandle::default();
            }
        }
    } else if op == 0x81c {
        clear_pred(st, insn.bits(81, 3));
        clear_pred(st, insn.bits(84, 3));
        if pg == 7 && insn.bits(67, 1) != 0 && insn.bits(81, 3) < 7 && insn.bits(84, 3) == 7 {
            let lut = insn.bits(64, 3) | (insn.bits(72, 5) << 3);
            let a = insn.bits(87, 4);
            let b = insn.bits(77, 4);
            let c = insn.bits(68, 4);
            if a == 7 && b == 7 && (c & 7) < 7 && (((lut >> 7) & 1) != ((lut >> 6) & 1)) {
                st.p_up[insn.bits(81, 3) as usize] =
                    if (lut & 0x80) != 0 { c } else { c ^ 8 } as u8;
            }
        }
    } else if (op & 0x1ff) == 0xb
        || (op & 0x1ff) == 0xc
        || op == 0x234
        || op == 0x434
        || op == 0x634
        || op == 0x806
    {
        clear_pred(st, insn.bits(81, 3));
        clear_pred(st, insn.bits(84, 3));
    } else if matches!(
        op,
        0x210
            | 0x810
            | 0xa10
            | 0xc10
            | 0x212
            | 0x812
            | 0xa12
            | 0xc12
            | 0x211
            | 0x811
            | 0xa11
            | 0xc11
            | 0x225
            | 0x625
            | 0x825
            | 0x3a1
    ) {
        clear_pred(st, insn.bits(81, 3));
    }

    if matches!(
        op,
        0x28c | 0x88c | 0xa8c | 0x89c | 0x886 | 0x2a5 | 0x8a5 | 0x9c3
    ) {
        clear_upred(st, insn.bits(81, 3));
        clear_upred(st, insn.bits(84, 3));
    }

    let uniform_dst = matches!(
        op,
        0x2a4
            | 0x4a4
            | 0x8a4
            | 0x891
            | 0x890
            | 0x290
            | 0x292
            | 0x092
            | 0x892
            | 0x291
            | 0x896
            | 0x899
            | 0x499
            | 0x882
            | 0xc82
            | 0xab9
            | 0xabb
            | 0x883
            | 0x3c2
            | 0x2bd
            | 0x2be
            | 0x2bf
            | 0x886
            | 0x2a5
            | 0x8a5
            | 0x9c3
    );
    if uniform_dst {
        if uses_uniform_bank {
            let ur = map_uniform_register(uniform_base, insn.bits(16, 8));
            if ur < 246 {
                let ur_i = ur as usize;
                if op == 0xab9
                    && insn.bits(73, 3) == 4
                    && insn.bits(62, 2) == 0
                    && insn.bits(91, 1) == 0
                    && insn.bits(54, 5) < 18
                    && (insn.bits(38, 16) % 4) == 0
                    && (insn.words[2] & !0xe00u32) == 0
                {
                    let b = if insn.bits(54, 5) == 24 {
                        17u32
                    } else {
                        insn.bits(54, 5)
                    };
                    let off = (insn.bits(38, 16) / 4) as u16;
                    st.reg[ur_i] = CbufHandle {
                        kind: 1,
                        pred: pg as u8,
                        single_def: u8::from(st.reg[ur_i].kind == 0),
                        is_upred: 1,
                        b0: b as u8,
                        b1: 0,
                        o0: off,
                        o1: 0,
                    };
                } else if op == 0x292
                    && insn.bits(72, 8) == 0xfc
                    && insn.bits(64, 8) == 63
                    && insn.bits(81, 3) == 7
                    && insn.bits(80, 1) == 0
                {
                    let ua = map_uniform_register(uniform_base, insn.bits(24, 8));
                    let ub = map_uniform_register(uniform_base, insn.bits(32, 8));
                    let ha = if ua < 246 {
                        st.reg[ua as usize]
                    } else {
                        CbufHandle::default()
                    };
                    let hb = if ub < 246 {
                        st.reg[ub as usize]
                    } else {
                        CbufHandle::default()
                    };
                    if ha.kind == 1
                        && hb.kind == 1
                        && ha.is_upred != 0
                        && hb.is_upred != 0
                        && (ha.pred == 7 || (ha.pred as u32) == pg)
                        && (hb.pred == 7 || (hb.pred as u32) == pg)
                    {
                        let pr = if ha.pred != 7 {
                            ha.pred
                        } else if hb.pred != 7 {
                            hb.pred
                        } else {
                            pg as u8
                        };
                        st.reg[ur_i] = CbufHandle {
                            kind: 2,
                            pred: pr,
                            single_def: 0,
                            is_upred: 1,
                            b0: ha.b0,
                            b1: hb.b0,
                            o0: ha.o0,
                            o1: hb.o0,
                        };
                    } else {
                        st.reg[ur_i] = CbufHandle::default();
                    }
                } else if op == 0xc82 && insn.words[1] < 64 && insn.words[2] == 0x0800_0000 {
                    let usrc = map_uniform_register(uniform_base, insn.words[1]);
                    let src = if usrc < 246 {
                        st.reg[usrc as usize]
                    } else {
                        CbufHandle::default()
                    };
                    if src.kind != 0
                        && src.is_upred != 0
                        && (src.pred == 7 || (src.pred as u32) == pg)
                    {
                        let mut copy_h = src;
                        copy_h.pred = if src.pred == 7 { pg as u8 } else { src.pred };
                        copy_h.single_def =
                            u8::from(src.single_def != 0 && (ur == usrc || st.reg[ur_i].kind == 0));
                        st.reg[ur_i] = copy_h;
                    } else {
                        st.reg[ur_i] = CbufHandle::default();
                    }
                } else {
                    st.reg[ur_i] = CbufHandle::default();
                    if (((op == 0xab9 || op == 0xabb) && insn.bits(73, 3) == 5) || op == 0x2a5)
                        && ur + 1 < 246
                    {
                        st.reg[ur_i + 1] = CbufHandle::default();
                    }
                }
            }
        }
        return;
    }

    let no_gpr_dst = matches!(
        op,
        0x89c
            | 0x28c
            | 0x88c
            | 0xa8c
            | 0x947
            | 0x949
            | 0x958
            | 0x950
            | 0x94d
            | 0x945
            | 0x941
            | 0x942
            | 0x948
            | 0x348
            | 0x918
            | 0x91a
            | 0x927
            | 0x324
            | 0x924
            | 0x957
            | 0x80d
            | 0x992
            | 0x322
            | 0x385
            | 0x386
            | 0xb85
            | 0x985
            | 0xb9b
            | 0x59f
            | 0x98e
            | 0xf8c
            | 0x804
            | 0x81c
            | 0x234
            | 0x434
            | 0x634
    ) || (op & 0x1ff) == 0xb
        || (op & 0x1ff) == 0xc;
    if no_gpr_dst {
        return;
    }

    let rd = insn.bits(16, 8);
    if op == 0x944 {
        let skipped_call = pg != 7 && insn.words[1] == 16;
        if !skipped_call {
            *st = HandleState::default();
        }
        return;
    }
    if op == 0xa02
        && insn.bits(72, 4) == 15
        && insn.bits(76, 16) == 0
        && insn.bits(62, 2) == 0
        && insn.bits(91, 1) == 0
        && insn.bits(54, 5) < 18
        && (insn.bits(38, 16) % 4) == 0
    {
        if rd < 255 {
            let b = if insn.bits(54, 5) == 24 {
                17u32
            } else {
                insn.bits(54, 5)
            };
            let off = (insn.bits(38, 16) / 4) as u16;
            let rd_i = rd as usize;
            st.reg[rd_i] = CbufHandle {
                kind: 1,
                pred: pg as u8,
                single_def: u8::from(st.reg[rd_i].kind == 0),
                is_upred: 0,
                b0: b as u8,
                b1: 0,
                o0: off,
                o1: 0,
            };
        }
        return;
    }
    if op == 0xa12
        && insn.bits(72, 8) == 0xfc
        && insn.bits(81, 3) == 7
        && insn.bits(80, 1) == 0
        && insn.bits(87, 4) == 15
        && insn.bits(62, 2) == 0
        && insn.bits(91, 1) == 0
        && insn.bits(54, 5) < 18
        && (insn.bits(38, 16) % 4) == 0
        && insn.bits(64, 8) == 255
    {
        if rd < 255 {
            let ra = insn.bits(24, 8);
            let src = if ra < 255 {
                st.reg[ra as usize]
            } else {
                CbufHandle::default()
            };
            let rd_i = rd as usize;
            if src.kind == 1 && src.is_upred == 0 && (src.pred == 7 || (src.pred as u32) == pg) {
                let b = if insn.bits(54, 5) == 24 {
                    17u32
                } else {
                    insn.bits(54, 5)
                };
                let off = (insn.bits(38, 16) / 4) as u16;
                st.reg[rd_i] = CbufHandle {
                    kind: 2,
                    pred: if src.pred == 7 { pg as u8 } else { src.pred },
                    single_def: u8::from(
                        src.single_def != 0 && (ra == rd || st.reg[rd_i].kind == 0),
                    ),
                    is_upred: 0,
                    b0: src.b0,
                    b1: b as u8,
                    o0: src.o0,
                    o1: off,
                };
            } else {
                st.reg[rd_i] = CbufHandle::default();
            }
        }
        return;
    }
    if op == 0x202
        && insn.bits(72, 4) == 15
        && insn.bits(76, 16) == 0
        && insn.bits(40, 24) == 0
    {
        if rd < 255 {
            let rb = insn.bits(32, 8);
            let src = if rb < 255 {
                st.reg[rb as usize]
            } else {
                CbufHandle::default()
            };
            let rd_i = rd as usize;
            if src.kind != 0 && src.is_upred == 0 && (src.pred == 7 || (src.pred as u32) == pg) {
                let mut copy_h = src;
                copy_h.pred = if src.pred == 7 { pg as u8 } else { src.pred };
                copy_h.single_def =
                    u8::from(src.single_def != 0 && (rd == rb || st.reg[rd_i].kind == 0));
                st.reg[rd_i] = copy_h;
            } else {
                st.reg[rd_i] = CbufHandle::default();
            }
        }
        return;
    }

    let kill_count = if matches!(op, 0x225 | 0x625 | 0x825) {
        2u32
    } else if matches!(
        op,
        0x321 | 0x381 | 0x981 | 0xb82 | 0x387 | 0x987 | 0x983 | 0xb97
    ) || matches!(
        op & 0x3ff,
        0x360 | 0x361 | 0x363 | 0x364 | 0x366 | 0x369 | 0x36c | 0x36f
    ) {
        4u32
    } else {
        1u32
    };
    for k in 0..kill_count {
        if rd + k >= 255 {
            break;
        }
        st.reg[(rd + k) as usize] = CbufHandle::default();
    }
    if kill_count == 4
        && !matches!(
            op,
            0x321 | 0x381 | 0x981 | 0xb82 | 0x387 | 0x987 | 0x983 | 0xb97
        )
    {
        let sd = insn.bits(64, 8);
        for k in 0..2 {
            if sd + k >= 255 {
                break;
            }
            st.reg[(sd + k) as usize] = CbufHandle::default();
        }
    }
}

/// Lowers a captured Ampere SM86 instruction sequence into Maxwell SM53 instructions,
/// matching `Shader::Ampere::LowerToMaxwell` in `lower_to_maxwell.h` 100% identically.
pub fn lower_to_maxwell(code: &[Instruction], options: LoweringOptions) -> LoweredProgram {
    let mut result = LoweredProgram::new();
    let mut atexit_target = static_atexit_target(code);
    let mut atexit_active = atexit_target.is_some();
    let deferred_clip = if options.allow_rasterizer_clip {
        frustum_export_region(code)
    } else {
        None
    };
    result.requires_rasterizer_clip = deferred_clip.is_some();

    let mut uses_uniform_bank = false;
    for instruction in code {
        let op = instruction.bits(0, 12);
        uses_uniform_bank |= matches!(
            op,
            0x3c4
                | 0x2bd
                | 0xc0c
                | 0x986
                | 0x9a8
                | 0xc12
                | 0xc17
                | 0xe24
                | 0xc24
                | 0xd00
                | 0xd09
                | 0x9c3
                | 0xc45
                | 0x2a4
                | 0x891
                | 0x890
                | 0x290
                | 0x28c
                | 0x88c
                | 0x287
                | 0x887
                | 0x958
                | 0xab9
                | 0xabb
                | 0x899
                | 0xc20
                | 0xe21
                | 0xe23
                | 0xc02
                | 0x886
                | 0x3c2
                | 0xc82
                | 0x882
                | 0x292
                | 0x092
                | 0x892
                | 0x291
                | 0x981
                | 0xc13
                | 0xc10
                | 0xc23
                | 0x526
                | 0x2be
                | 0x8a4
                | 0xd05
                | 0x89c
                | 0x883
                | 0x2a5
                | 0xd06
                | 0xd08
                | 0x299
                | 0xc09
                | 0xf60
                | 0x987
                | 0xc0b
                | 0xc11
                | 0x896
                | 0xf66
                | 0x2bf
                | 0xf63
                | 0xf6c
                | 0x8a5
                | 0x4a4
                | 0xc07
                | 0xc08
                | 0x499
        ) || ((op == 0x984 || op == 0x988) && instruction.bits(91, 1) != 0)
            || (op == 0x81c && instruction.bits(67, 1) != 0)
            || (op == 0x983 && instruction.bits(91, 1) != 0);
    }

    let mut uniform_base = 216u32;
    if uses_uniform_bank {
        let mut max_native_gpr = 0u32;
        for insn in code {
            if insn.bits(12, 4) == 15 {
                continue;
            }
            let op = insn.bits(0, 12);
            for bit in [16u32, 24, 32, 64] {
                if bit == 32
                    && insn.bits(9, 3) != 1
                    && !matches!(op, 0xb60 | 0xb66 | 0xf60 | 0xf63 | 0xf66 | 0xf6c)
                {
                    continue;
                }
                let reg = insn.bits(bit, 8);
                if reg < 246 && reg > max_native_gpr {
                    max_native_gpr = reg;
                }
            }
        }
        if (216..236).contains(&max_native_gpr) {
            uniform_base = ((max_native_gpr + 4) & !1u32).min(238);
        }
    }
    let scratch_limit = if uses_uniform_bank { uniform_base } else { 246u32 };

    let hmma_f32_registers_free = !uses_uniform_bank
        && !code.iter().any(|instruction| {
            for bit in [16u32, 24, 32, 64] {
                let reg = instruction.bits(bit, 8);
                if (236..246).contains(&reg) {
                    return true;
                }
            }
            false
        });

    let fail_early = |mut res: LoweredProgram, index: u32, reason: &'static str| -> LoweredProgram {
        res.instructions.clear();
        res.source_instruction_offsets.clear();
        res.error_offset = index * 16;
        res.error = Some(reason);
        res
    };

    if code.is_empty() || code.len() > 65536 {
        return fail_early(result, 0, "invalid native program size");
    }

    let mut geometry_exit = None;
    if options.geometry_stage && code[0].bits(0, 12) == 0x34e {
        let env = analyze_geometry_exit(code);
        if let Some(err) = env.error {
            return fail_early(result, env.error_offset / 16, err);
        }
        geometry_exit = Some(env);
        atexit_target = None;
        atexit_active = false;
    }

    if let Some(target) = atexit_target {
        let end = (target / 16) as usize;
        if end + 2 >= code.len()
            || code[end].words[0] != 0x00ff_7324
            || code[end].words[1] != 255
            || code[end].words[2] != 0
            || code[end + 1].words[0] != 0x7957
            || code[end + 1].words[1] != 0
            || code[end + 1].words[2] != 0
            || code[end + 2].words[0] != 0x794d
            || code[end + 2].words[1] != 0
            || code[end + 2].words[2] != 0x0380_0000
        {
            return fail_early(result, 0, "native unverified ATEXIT finalization epilogue");
        }
    }

    let needs_handle_track = code.iter().any(|insn| {
        matches!(
            insn.bits(0, 12),
            0x361 | 0x364 | 0xf60 | 0xf63 | 0xf6c
        )
    });

    let mut block_of = vec![0u32; code.len()];
    let mut block_start = vec![0u8; code.len()];
    let mut block_in: Vec<HandleState> = Vec::new();

    if needs_handle_track {
        let rel_target = |idx: u32| -> i64 {
            let i = idx as usize;
            let raw =
                (code[i].words[1] as u64) | (((code[i].words[2] & 0x3_ffff) as u64) << 32);
            let rel = ((raw << 14) as i64) >> 14;
            let byte_tgt = (idx as i64) * 16 + 16 + rel;
            if byte_tgt < 0 || byte_tgt % 16 != 0 {
                return -1;
            }
            let insn_tgt = byte_tgt / 16;
            if insn_tgt < code.len() as i64 {
                insn_tgt
            } else {
                -1
            }
        };
        block_start[0] = 1;
        for i in 0..code.len() {
            let op = code[i].bits(0, 12);
            let pg = code[i].bits(12, 4);
            if pg == 15 {
                continue;
            }
            if op == 0x947 {
                if (code[i].words[2] & !0x3_ffffu32) == 0x0b80_0000 && (code[i].words[1] & 3) == 2 {
                    continue;
                }
                let t = rel_target(i as u32);
                if t >= 0 {
                    block_start[t as usize] = 1;
                }
                if i + 1 < code.len() {
                    block_start[i + 1] = 1;
                }
            } else if op == 0x944 {
                let t = rel_target(i as u32);
                if t >= 0 {
                    block_start[t as usize] = 1;
                }
                if i + 1 < code.len() {
                    block_start[i + 1] = 1;
                }
                if pg != 7
                    && code[i].words[1] == 16
                    && i + 2 < code.len()
                    && code[i + 1].words[0] == 0x7947
                {
                    block_start[i + 2] = 1;
                }
            } else if matches!(op, 0x94d | 0x950 | 0x949 | 0x958) {
                if op == 0x94d
                    && let Some(target) = atexit_target
                    && ((target / 16) as usize) < code.len()
                {
                    block_start[(target / 16) as usize] = 1;
                }
                if i + 1 < code.len() {
                    block_start[i + 1] = 1;
                }
            }
        }

        struct BlockInfo {
            start: u32,
            end: u32,
            preds: Vec<u32>,
            succs: Vec<u32>,
        }
        let mut blocks: Vec<BlockInfo> = Vec::new();
        for i in 0..code.len() {
            if block_start[i] != 0 {
                blocks.push(BlockInfo {
                    start: i as u32,
                    end: i as u32,
                    preds: Vec::new(),
                    succs: Vec::new(),
                });
            }
            block_of[i] = (blocks.len() - 1) as u32;
            blocks.last_mut().unwrap().end = (i + 1) as u32;
        }
        let num_blocks = blocks.len();
        for b in 0..num_blocks {
            let last = (blocks[b].end - 1) as usize;
            let op = code[last].bits(0, 12);
            let pg = code[last].bits(12, 4);
            let mut edges: Vec<u32> = Vec::new();
            let mut falls_through = true;
            if pg != 15 && op == 0x947 {
                let div = (code[last].words[2] & !0x3_ffffu32) == 0x0b80_0000
                    && (code[last].words[1] & 3) == 2;
                let conv = (code[last].words[2] & !0x3_ffffu32) == 0x0b80_0000
                    && (code[last].words[1] & 3) == 3;
                if !div {
                    let t = rel_target(last as u32);
                    if t >= 0 {
                        edges.push(t as u32);
                    }
                    if conv || (pg == 7 && code[last].bits(87, 4) == 7) {
                        falls_through = false;
                    }
                }
            } else if pg != 15 && op == 0x944 {
                let t = rel_target(last as u32);
                if t >= 0 {
                    edges.push(t as u32);
                }
                if pg != 7
                    && code[last].words[1] == 16
                    && last + 2 < code.len()
                    && code[last + 1].words[0] == 0x7947
                {
                    edges.push((last + 2) as u32);
                }
            } else if pg != 15 && matches!(op, 0x94d | 0x950 | 0x949 | 0x958) {
                if op == 0x94d
                    && let Some(target) = atexit_target
                    && ((target / 16) as usize) < code.len()
                {
                    edges.push(target / 16);
                }
                if op != 0x94d || (pg == 7 && code[last].bits(87, 4) == 7) {
                    falls_through = false;
                }
            }
            if falls_through && b + 1 < num_blocks {
                edges.push(blocks[b + 1].start);
            }
            for to_insn in edges {
                let dst = block_of[to_insn as usize];
                blocks[b].succs.push(dst);
                blocks[dst as usize].preds.push(b as u32);
            }
        }

        block_in = vec![HandleState::default(); num_blocks];
        let mut block_out = vec![HandleState::default(); num_blocks];
        let mut visited = vec![0u8; num_blocks];
        let mut changed = true;
        let mut iter = 0u32;
        while changed && iter < 16 {
            changed = false;
            for b in 0..num_blocks {
                let mut incoming = HandleState::default();
                if b > 0 {
                    let mut first_p = true;
                    for &p_u32 in &blocks[b].preds {
                        let p = p_u32 as usize;
                        if visited[p] == 0 {
                            continue;
                        }
                        if first_p {
                            incoming = block_out[p].clone();
                            first_p = false;
                        } else {
                            for r in 0..255 {
                                if incoming.reg[r].kind == 0 {
                                    continue;
                                }
                                let a = incoming.reg[r];
                                let q = block_out[p].reg[r];
                                if a.kind != q.kind
                                    || a.pred != q.pred
                                    || a.is_upred != q.is_upred
                                    || a.b0 != q.b0
                                    || a.b1 != q.b1
                                    || a.o0 != q.o0
                                    || a.o1 != q.o1
                                {
                                    incoming.reg[r] = CbufHandle::default();
                                } else {
                                    incoming.reg[r].single_def &= q.single_def;
                                }
                            }
                            for k in 0..7 {
                                if incoming.p_up[k] != block_out[p].p_up[k] {
                                    incoming.p_up[k] = 0xff;
                                }
                            }
                        }
                    }
                }
                if visited[b] != 0 && iter > 0 && incoming == block_in[b] {
                    continue;
                }
                block_in[b] = incoming.clone();
                let mut out = incoming;
                for i in blocks[b].start..blocks[b].end {
                    step_handle(&mut out, code[i as usize], uses_uniform_bank, uniform_base);
                }
                if visited[b] == 0 || out != block_out[b] {
                    block_out[b] = out;
                    visited[b] = 1;
                    changed = true;
                }
            }
            iter += 1;
        }
        if changed {
            for st in &mut block_in {
                *st = HandleState::default();
            }
        }
    }

    let mut ctx = LowerCtx {
        code,
        options,
        result,
        atexit_target,
        atexit_active,
        geometry_exit,
        relocations: Vec::new(),
        barrier_tokens: Vec::new(),
        call_targets: Vec::new(),
        call_links: Vec::new(),
        main_exited: false,
        computed_branch: false,
        uses_uniform_bank,
        uniform_base,
        scratch_limit,
        hmma_f32_registers_free,
        needs_handle_track,
        cur_handles: HandleState::default(),
        index: 0,
        insn: Instruction::default(),
        opcode: 0,
        rewritten_uniform: false,
        native_predicate: 7,
        guarded_uniform: false,
        output_mask: 0,
        predicate: 7u64 << 16,
        dest: 0,
        operand_error: None,
        active_link: None,
        active_entry: 0,
    };

    let finish = |mut ctx: LowerCtx<'_>, index: u32| -> LoweredProgram {
        for relocation in &ctx.relocations {
            if relocation.target > index as i64 {
                ctx.result.instructions.clear();
                ctx.result.source_instruction_offsets.clear();
                ctx.result.error_offset = index * 16;
                ctx.result.error = Some("native branch or call leaves captured program");
                return ctx.result;
            }
            let target = ctx.result.source_instruction_offsets[relocation.target as usize];
            let relative =
                address_of(target) as i64 - address_of(relocation.output_index) as i64 - 8;
            if !(-0x80_0000..=0x7f_ffff).contains(&relative) {
                ctx.result.instructions.clear();
                ctx.result.source_instruction_offsets.clear();
                ctx.result.error_offset = index * 16;
                ctx.result.error = Some("lowered branch distance");
                return ctx.result;
            }
            ctx.result.instructions[relocation.output_index as usize] |=
                ((relative as u64) & 0xff_ffff) << 20;
        }
        ctx.result.source_size = (index + 1) * 16;
        ctx.result
    };

    let fail = |mut ctx: LowerCtx<'_>, index: u32, reason: &'static str| -> LoweredProgram {
        ctx.result.instructions.clear();
        ctx.result.source_instruction_offsets.clear();
        ctx.result.error_offset = index * 16;
        ctx.result.error = Some(reason);
        ctx.result
    };

    for idx_usize in 0..code.len() {
        let index = idx_usize as u32;
        if ctx.needs_handle_track && block_start[idx_usize] != 0 {
            ctx.cur_handles = block_in[block_of[idx_usize] as usize].clone();
        }
        let orig_insn = code[idx_usize];
        let step_result = step_one_instruction(&mut ctx, index, orig_insn, deferred_clip);
        match step_result {
            StepOutcome::Continue => {
                if ctx.needs_handle_track {
                    step_handle(
                        &mut ctx.cur_handles,
                        orig_insn,
                        ctx.uses_uniform_bank,
                        ctx.uniform_base,
                    );
                }
            }
            StepOutcome::Finish(idx) => return finish(ctx, idx),
            StepOutcome::Fail(idx, reason) => return fail(ctx, idx, reason),
        }
    }

    let reason = if ctx.main_exited {
        "native program lacks captured library return"
    } else {
        "native program has no unconditional EXIT"
    };
    fail(ctx, code.len() as u32, reason)
}

enum StepOutcome {
    Continue,
    Finish(u32),
    Fail(u32, &'static str),
}

fn step_one_instruction(
    ctx: &mut LowerCtx<'_>,
    index: u32,
    orig_insn: Instruction,
    deferred_clip: Option<crate::ampere::ClipExportRegion>,
) -> StepOutcome {
    ctx.index = index;
    ctx.insn = orig_insn;
    ctx.result
        .source_instruction_offsets
        .push(ctx.result.instructions.len() as u32);

    if let Some(ref ge) = ctx.geometry_exit
        && (index < GEOMETRY_EXIT_SETUP_INSTRUCTIONS || index * 16 == ge.handler + 16)
    {
        return StepOutcome::Continue;
    }

    let mut opcode = ctx.insn.bits(0, 12);
    if let Some(dc) = deferred_clip
        && (index == dc.reset || index == dc.query || index == dc.early_exit)
    {
        return StepOutcome::Continue;
    }
    if ctx.insn.bits(12, 4) == 15 {
        return StepOutcome::Continue;
    }

    ctx.active_link = None;
    ctx.active_entry = 0;
    if ctx.main_exited {
        for call in 0..ctx.call_targets.len() {
            if ctx.call_targets[call] <= index && ctx.call_targets[call] >= ctx.active_entry {
                ctx.active_entry = ctx.call_targets[call];
                ctx.active_link = Some(ctx.call_links[call]);
            }
        }
        let no_destination = matches!(opcode, 0x950 | 0x947 | 0x918 | 0x927)
            || (opcode & 0x1ff) == 0x00c
            || (opcode & 0x1ff) == 0x00b;
        let pair = matches!(opcode, 0x225 | 0x625 | 0x825);
        if let Some(link) = ctx.active_link
            && !no_destination
            && (ctx.insn.bits(16, 8) == link || (pair && ctx.insn.bits(16, 8) + 1 == link))
        {
            return StepOutcome::Fail(index, "native callee overwrites link register");
        }
    }

    let scratch_limit = ctx.scratch_limit;
    for bit in [16u32, 24, 32, 64] {
        if bit == 32
            && ctx.insn.bits(9, 3) != 1
            && !matches!(opcode, 0xb60 | 0xb66 | 0xf60 | 0xf63 | 0xf66 | 0xf6c)
        {
            continue;
        }
        let reg = ctx.insn.bits(bit, 8);
        if reg >= scratch_limit && reg < 255 {
            return StepOutcome::Fail(index, "native program uses lowering scratch registers");
        }
    }

    let mut rewritten_uniform = false;
    let mut uniform_guard = false;
    let mut checked_guard = false;
    let mut uniform_output = 7u32;
    let guarded_ushf = opcode == 0x899 && ctx.insn.bits(12, 4) != 7;
    if matches!(
        opcode,
        0x2a4
            | 0x4a4
            | 0x8a4
            | 0x891
            | 0x890
            | 0x290
            | 0x292
            | 0x092
            | 0x892
            | 0x291
            | 0x896
    ) || guarded_ushf
    {
        if !matches!(opcode, 0x292 | 0x092 | 0x892)
            && (ctx.insn.bits(12, 4) & 7) == 7
            && ctx.insn.bits(12, 4) != 7
        {
            return StepOutcome::Fail(index, "native inverted uniform true predicate");
        }
        uniform_guard = ctx.insn.bits(12, 4) != 7;
        checked_guard = uniform_guard && !matches!(opcode, 0x292 | 0x092 | 0x892);
        rewritten_uniform = true;
        let dst = ctx.uniform_register(ctx.insn.bits(16, 8));
        let a = ctx.uniform_register(ctx.insn.bits(24, 8));
        let c = ctx.uniform_register(ctx.insn.bits(64, 8));
        if dst == u32::MAX || a == u32::MAX || c == u32::MAX {
            return StepOutcome::Fail(index, "native uniform arithmetic register");
        }
        ctx.insn.words[0] = (ctx.insn.words[0] & 0xffff) | (dst << 16) | (a << 24);
        ctx.insn.words[2] = (ctx.insn.words[2] & !0x0800_00ffu32) | c;
        if matches!(opcode, 0x2a4 | 0x290 | 0x292 | 0x092 | 0x291) {
            let b = ctx.uniform_register(ctx.insn.bits(32, 8));
            if b == u32::MAX {
                return StepOutcome::Fail(index, "native uniform arithmetic second register");
            }
            ctx.insn.words[1] = (ctx.insn.words[1] & !0xffu32) | b;
        }
        if matches!(opcode, 0x292 | 0x092 | 0x892) && ctx.insn.bits(80, 4) != 0xe {
            if ctx.insn.bits(80, 1) != 0 {
                return StepOutcome::Fail(index, "native uniform logic predicate output");
            }
            uniform_output = ctx.insn.bits(81, 3);
            ctx.insn.words[2] =
                (ctx.insn.words[2] & !(7u32 << 17)) | ((6 - uniform_output) << 17);
        }
        opcode = match opcode {
            0x899 => 0x819,
            0x896 => 0x816,
            0x2a4 => 0x224,
            0x4a4 => 0x424,
            0x8a4 => 0x824,
            0x891 => 0x811,
            0x890 => 0x810,
            0x292 | 0x092 => 0x212,
            0x892 => 0x812,
            0x291 => 0x211,
            _ => 0x210,
        };
    }

    let uniform_predication = matches!(opcode, 0xabb | 0xab9 | 0xc82 | 0x882);
    let native_predicate = ctx.insn.bits(12, 4);
    let guarded_uniform = (uniform_predication || uniform_guard) && native_predicate != 7;
    let guard_slot = 6u32.wrapping_sub(native_predicate & 7);
    let predicate = (if guarded_uniform {
        (native_predicate & 8) | guard_slot
    } else {
        native_predicate
    } as u64)
        << 16;
    let dest = ctx.insn.bits(16, 8) as u64;
    let guard_mask = if guard_slot < 7 {
        1u32 << guard_slot
    } else {
        0u32
    };
    let output_mask = if uniform_output == 7 {
        0u32
    } else {
        1u32 << (6 - uniform_output)
    };

    ctx.opcode = opcode;
    ctx.rewritten_uniform = rewritten_uniform;
    ctx.native_predicate = native_predicate;
    ctx.guarded_uniform = guarded_uniform;
    ctx.output_mask = output_mask;
    ctx.predicate = predicate;
    ctx.dest = dest;
    ctx.operand_error = None;

    if guarded_uniform {
        ctx.save_predicate(guard_mask);
        ctx.emit(0x38f0_0000_0007_0000u64 | (239u64 << 8) | ((guard_mask as u64) << 20));
    }
    let guarded_begin = ctx.result.instructions.len();
    if output_mask != 0 {
        ctx.emit(
            0x38e8_0000_0007_0000u64 | 254 | (255u64 << 8) | ((output_mask as u64) << 20),
        );
        ctx.emit(0x38f0_0000_0007_0000u64 | (239u64 << 8) | ((output_mask as u64) << 20));
    }

    let flow = dispatch_opcode(ctx);
    match flow {
        InsnFlow::Finish(idx) => return StepOutcome::Finish(idx),
        InsnFlow::Fail(idx, reason) => return StepOutcome::Fail(idx, reason),
        InsnFlow::Break => {}
    }

    if let Some(err) = ctx.operand_error {
        return StepOutcome::Fail(index, err);
    }
    if checked_guard {
        for &word in &ctx.result.instructions[guarded_begin..] {
            let target = (word & 0xff) as u32;
            if target == 253 || (((word >> 16) & 0xf) == 7 && target < 250) {
                return StepOutcome::Fail(index, "native uniform arithmetic predication");
            }
        }
    }
    if output_mask != 0 {
        ctx.emit(
            0x38e8_0000_0007_0000u64 | 239 | (239u64 << 8) | ((output_mask as u64) << 20),
        );
        ctx.emit(0x38f0_0000_0007_0000u64 | (254u64 << 8) | ((output_mask as u64) << 20));
    }
    if guarded_uniform {
        ctx.restore_predicate(guard_mask);
    }

    StepOutcome::Continue
}

fn dispatch_opcode(ctx: &mut LowerCtx<'_>) -> InsnFlow {
    match ctx.opcode {
        // Control flow, barriers, ATEXIT, CSMTEST, KILL, TRAP
        0x95c | 0x957 | 0x80d | 0x95b | 0x949 | 0x958 | 0x944 | 0x950 | 0x945 | 0x941 | 0x942
        | 0x948 | 0x348 | 0x947 | 0x94d => ctx.lower_ctrl(),

        // Texture operations (TXD, TXQ, TLD, TMML, TLD4, TEX)
        0xb6c | 0xf6c | 0x370 | 0xb6f | 0xf66 | 0xb66 | 0xb69 | 0xb63 | 0xf63 | 0x364 | 0xf60
        | 0x361 | 0xb60 => ctx.lower_tex(),

        // Memory, surface, attribute, geometry/IPA, barrier, NOP
        0xab9 | 0xabb | 0xb82 | 0x98e | 0xf8c | 0x38c | 0x3a8 | 0x9a8 | 0x59f | 0xb97 | 0xb9b
        | 0x593 | 0x918 | 0x992 | 0x9ab | 0xb1d | 0x388 | 0x984 | 0x988 | 0x381 | 0x981 | 0x386
        | 0x986 | 0x91a | 0x324 | 0x924 | 0x923 | 0x927 | 0x34e | 0x357 | 0x321 | 0x322 | 0x387
        | 0x987 | 0x983 | 0x526 | 0x326 => ctx.lower_mem(),

        // ALU, conversions, matrix, warp, predicate, uniform ops
        _ => ctx.lower_alu(),
    }
}

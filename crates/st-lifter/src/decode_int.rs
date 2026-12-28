//! AArch64 -> portable C integer, branch, system, load/store, exclusive, LSE atomic, PAC, STG,
//! bitfield, 3-source, and conditional select/compare lifter.
//! Exact 1-to-1 port of `recomp/lifter.py` (portable C mode).

use crate::decode_simd;

pub const COND_NAMES: [&str; 16] = [
    "EQ", "NE", "CS", "CC", "MI", "PL", "VS", "VC", "HI", "LS", "GE", "LT", "GT", "LE", "AL", "NV",
];

#[derive(Debug, Clone)]
pub enum Insn {
    Op(String),
    B(u64),
    Bcond { target: u64, cond: String },
    Bl(u64),
    Blr(String),
    Br(String),
    Ret,
    Trap(String),
}

impl Insn {
    #[inline]
    pub fn is_terminator(&self) -> bool {
        matches!(self, Insn::B(_) | Insn::Br(_) | Insn::Ret | Insn::Trap(_))
    }

    #[inline]
    pub fn kind_name(&self) -> &'static str {
        match self {
            Insn::Op(_) => "op",
            Insn::B(_) => "b",
            Insn::Bcond { .. } => "bcond",
            Insn::Bl(_) => "bl",
            Insn::Blr(_) => "blr",
            Insn::Br(_) => "br",
            Insn::Ret => "ret",
            Insn::Trap(_) => "trap",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Unsupported(pub String);

pub type LiftResult<T> = std::result::Result<T, Unsupported>;

#[inline]
pub fn bits(w: u32, lo: u32, n: u32) -> u32 {
    (w >> lo) & ((1u32 << n) - 1)
}

#[inline]
pub fn sext(v: u64, n: u32) -> i64 {
    let shift = 64 - n;
    ((v << shift) as i64) >> shift
}

#[inline]
pub fn ones(n: u32) -> u64 {
    if n >= 64 {
        u64::MAX
    } else {
        (1u64 << n) - 1
    }
}

#[inline]
pub fn ror(v: u64, r: u32, size: u32) -> u64 {
    let r = r % size;
    if r == 0 {
        v & ones(size)
    } else {
        ((v >> r) | (v << (size - r))) & ones(size)
    }
}

#[inline]
pub fn replicate(v: u64, esize: u32, size: u32) -> u64 {
    let mut out = 0u64;
    let mut i = 0u32;
    while i < size {
        out |= v << i;
        i += esize;
    }
    out
}

pub fn decode_bit_masks(n_bit: u32, imms: u32, immr: u32, size: u32, immediate: bool) -> LiftResult<(u64, u64)> {
    let x = (n_bit << 6) | (!imms & 0x3F);
    if x == 0 {
        return Err(Unsupported("reserved bitmask".to_string()));
    }
    let length = 31 - x.leading_zeros();
    if length < 1 {
        return Err(Unsupported("reserved bitmask".to_string()));
    }
    let levels = (1u32 << length) - 1;
    if immediate && (imms & levels) == levels {
        return Err(Unsupported("reserved bitmask".to_string()));
    }
    let s = imms & levels;
    let r = immr & levels;
    let diff = s.wrapping_sub(r) & 0x3F;
    let esize = 1u32 << length;
    let d = diff & levels;
    let welem = ones(s + 1);
    let telem = ones(d + 1);
    let wmask = replicate(ror(welem, r, esize), esize, size);
    let tmask = replicate(telem, esize, size);
    Ok((wmask, tmask))
}

#[inline]
pub fn hx(v: u64) -> String {
    format!("0x{v:x}ull")
}

// ---------------------------------------------------------------- register helpers

#[inline]
pub fn reg_x(r: u32) -> String {
    if r == 31 {
        "0ull".to_string()
    } else {
        format!("c->x[{r}]")
    }
}

#[inline]
pub fn reg_xs(r: u32) -> String {
    if r == 31 {
        "c->sp".to_string()
    } else {
        format!("c->x[{r}]")
    }
}

#[inline]
pub fn reg_w(r: u32) -> String {
    if r == 31 {
        "0u".to_string()
    } else {
        format!("(uint32_t)c->x[{r}]")
    }
}

#[inline]
pub fn reg_ws(r: u32) -> String {
    if r == 31 {
        "(uint32_t)c->sp".to_string()
    } else {
        format!("(uint32_t)c->x[{r}]")
    }
}

#[inline]
pub fn reg_r(sf: u32, r: u32, sp: bool) -> String {
    if sf != 0 {
        if sp { reg_xs(r) } else { reg_x(r) }
    } else if sp {
        reg_ws(r)
    } else {
        reg_w(r)
    }
}

#[inline]
pub fn set_reg(sf: u32, r: u32, expr: &str, sp: bool) -> String {
    if r == 31 && !sp {
        return format!("(void)({expr});");
    }
    let dst = if r == 31 {
        "c->sp".to_string()
    } else {
        format!("c->x[{r}]")
    };
    if sf != 0 {
        format!("{dst} = (uint64_t)({expr});")
    } else {
        format!("{dst} = (uint32_t)({expr});")
    }
}

pub fn shift_expr(sf: u32, val: &str, typ: u32, amt: u32) -> String {
    if amt == 0 && typ != 3 {
        return val.to_string();
    }
    match typ {
        0 => format!("({val} << {amt})"),
        1 => format!("({val} >> {amt})"),
        2 => {
            if sf != 0 {
                format!("(uint64_t)((int64_t){val} >> {amt})")
            } else {
                format!("(uint32_t)((int32_t){val} >> {amt})")
            }
        }
        _ => format!("ROR{}({val}, {amt})", if sf != 0 { 64 } else { 32 }),
    }
}

pub fn extend_expr(r: u32, option: u32, shift: u32) -> String {
    let base = reg_x(r);
    let e = match option {
        0 => format!("(uint64_t)(uint8_t){base}"),
        1 => format!("(uint64_t)(uint16_t){base}"),
        2 => format!("(uint64_t)(uint32_t){base}"),
        3 | 7 => base,
        4 => format!("(uint64_t)(int64_t)(int8_t){base}"),
        5 => format!("(uint64_t)(int64_t)(int16_t){base}"),
        6 => format!("(uint64_t)(int64_t)(int32_t){base}"),
        _ => unreachable!(),
    };
    if shift != 0 {
        format!("({e} << {shift})")
    } else {
        e
    }
}

#[inline]
pub fn cond_expr(cond: u32) -> String {
    if cond < 14 {
        format!("COND_{}(c)", COND_NAMES[cond as usize])
    } else {
        "1".to_string()
    }
}

// ---------------------------------------------------------------- top-level lift

/// Lift one AArch64 instruction word `w` at absolute guest address `pc`.
/// Unsupported encodings become a `Trap` with `rt_udf(c, pc); /* reason */`.
pub fn lift_or_trap(w: u32, pc: u64) -> Insn {
    match lift(w, pc) {
        Ok(ins) => ins,
        Err(Unsupported(msg)) => Insn::Trap(format!("rt_udf(c, {}); /* {msg} */", hx(pc))),
    }
}

/// Lift one AArch64 instruction word `w` at absolute guest address `pc`.
pub fn lift(w: u32, pc: u64) -> LiftResult<Insn> {
    let op0 = bits(w, 25, 4);
    if (op0 & 0b1110) == 0b1000 {
        return dp_imm(w, pc);
    }
    if (op0 & 0b1110) == 0b1010 {
        return branch_sys(w, pc);
    }
    if (op0 & 0b0101) == 0b0100 {
        return ldst(w, pc);
    }
    if (op0 & 0b0111) == 0b0101 {
        return dp_reg(w);
    }
    if (op0 & 0b0111) == 0b0111 {
        return Ok(Insn::Op(decode_simd::dp(w, pc)?));
    }
    Ok(Insn::Trap(format!("rt_udf(c, {});", hx(pc))))
}

// ---------------------------------------------------------------- data processing (imm)

fn dp_imm(w: u32, pc: u64) -> LiftResult<Insn> {
    let op = bits(w, 23, 3);
    let sf = bits(w, 31, 1);
    let rd = bits(w, 0, 5);
    let rn = bits(w, 5, 5);
    if op == 0 || op == 1 {
        let imm = sext(((bits(w, 5, 19) << 2) | bits(w, 29, 2)) as u64, 21);
        let val = if sf != 0 {
            ((pc & !0xFFF) as i64).wrapping_add(imm << 12) as u64
        } else {
            (pc as i64).wrapping_add(imm) as u64
        };
        return Ok(Insn::Op(set_reg(1, rd, &hx(val), false)));
    }
    if op == 2 {
        let opc = bits(w, 30, 1);
        let s = bits(w, 29, 1);
        let sh = bits(w, 22, 1);
        let imm = (bits(w, 10, 12) as u64) << (if sh != 0 { 12 } else { 0 });
        let a = reg_r(sf, rn, true);
        if s != 0 {
            let fn_name = format!(
                "{}{}",
                if opc != 0 { "subs" } else { "adds" },
                if sf != 0 { "64" } else { "32" }
            );
            return Ok(Insn::Op(set_reg(
                sf,
                rd,
                &format!("{fn_name}(c, {a}, {})", hx(imm)),
                false,
            )));
        }
        return Ok(Insn::Op(set_reg(
            sf,
            rd,
            &format!("{a} {} {}", if opc != 0 { "-" } else { "+" }, hx(imm)),
            true,
        )));
    }
    if op == 4 {
        let opc = bits(w, 29, 2);
        let n_bit = bits(w, 22, 1);
        if sf == 0 && n_bit != 0 {
            return Err(Unsupported("logical imm N=1 32-bit".to_string()));
        }
        let size = if sf != 0 { 64 } else { 32 };
        let (imm, _) = decode_bit_masks(n_bit, bits(w, 10, 6), bits(w, 16, 6), size, true)?;
        let a = reg_r(sf, rn, false);
        let h = hx(imm);
        return match opc {
            0 => Ok(Insn::Op(set_reg(sf, rd, &format!("{a} & {h}"), true))),
            1 => Ok(Insn::Op(set_reg(sf, rd, &format!("{a} | {h}"), true))),
            2 => Ok(Insn::Op(set_reg(sf, rd, &format!("{a} ^ {h}"), true))),
            _ => Ok(Insn::Op(set_reg(
                sf,
                rd,
                &format!("logic{size}(c, {a} & {h})"),
                false,
            ))),
        };
    }
    if op == 5 {
        let opc = bits(w, 29, 2);
        let hw = bits(w, 21, 2);
        if sf == 0 && hw > 1 {
            return Err(Unsupported("movw hw".to_string()));
        }
        let imm = (bits(w, 5, 16) as u64) << (hw * 16);
        return match opc {
            0 => Ok(Insn::Op(set_reg(
                sf,
                rd,
                &hx((!imm) & ones(if sf != 0 { 64 } else { 32 })),
                false,
            ))),
            2 => Ok(Insn::Op(set_reg(sf, rd, &hx(imm), false))),
            3 => {
                let mask = !(0xFFFFu64 << (hw * 16));
                Ok(Insn::Op(set_reg(
                    sf,
                    rd,
                    &format!("({} & {}) | {}", reg_x(rd), hx(mask), hx(imm)),
                    false,
                )))
            }
            _ => Err(Unsupported("movw opc".to_string())),
        };
    }
    if op == 6 {
        let opc = bits(w, 29, 2);
        let n_bit = bits(w, 22, 1);
        let immr = bits(w, 16, 6);
        let imms = bits(w, 10, 6);
        let size = if sf != 0 { 64 } else { 32 };
        if n_bit != sf {
            return Err(Unsupported("bitfield N".to_string()));
        }
        let (wmask, tmask) = decode_bit_masks(n_bit, imms, immr, size, false)?;
        let src = reg_r(sf, rn, false);
        let rot = if immr != 0 {
            format!("ROR{size}({src}, {immr})")
        } else {
            src.clone()
        };
        let m = ones(size);
        return match opc {
            2 => Ok(Insn::Op(set_reg(
                sf,
                rd,
                &format!("{rot} & {}", hx(wmask & tmask)),
                false,
            ))),
            0 => {
                let top = format!("(uint{size}_t)(-(int{size}_t)(({src} >> {imms}) & 1))");
                Ok(Insn::Op(set_reg(
                    sf,
                    rd,
                    &format!(
                        "({top} & {}) | ({rot} & {})",
                        hx((!tmask) & m),
                        hx(wmask & tmask)
                    ),
                    false,
                )))
            }
            1 => {
                let dst = reg_r(sf, rd, false);
                let bot = format!("(({dst} & {}) | ({rot} & {}))", hx((!wmask) & m), hx(wmask));
                Ok(Insn::Op(set_reg(
                    sf,
                    rd,
                    &format!("({dst} & {}) | ({bot} & {})", hx((!tmask) & m), hx(tmask)),
                    false,
                )))
            }
            _ => Err(Unsupported("bitfield opc".to_string())),
        };
    }
    if op == 7 {
        let rm = bits(w, 16, 5);
        let lsb = bits(w, 10, 6);
        let size = if sf != 0 { 64 } else { 32 };
        if lsb == 0 {
            return Ok(Insn::Op(set_reg(sf, rd, &reg_r(sf, rm, false), false)));
        }
        return Ok(Insn::Op(set_reg(
            sf,
            rd,
            &format!(
                "({} >> {lsb}) | ((uint{size}_t){} << {})",
                reg_r(sf, rm, false),
                reg_r(sf, rn, false),
                size - lsb
            ),
            false,
        )));
    }
    Err(Unsupported(format!("dp_imm {w:08x}")))
}

// ---------------------------------------------------------------- branches / system

fn branch_sys(w: u32, pc: u64) -> LiftResult<Insn> {
    if bits(w, 26, 5) == 0b00101 {
        let t = (pc as i64).wrapping_add(sext(bits(w, 0, 26) as u64, 26) * 4) as u64;
        return Ok(if bits(w, 31, 1) != 0 {
            Insn::Bl(t)
        } else {
            Insn::B(t)
        });
    }
    if bits(w, 25, 7) == 0b0101010 && bits(w, 4, 1) == 0 {
        let t = (pc as i64).wrapping_add(sext(bits(w, 5, 19) as u64, 19) * 4) as u64;
        let cond = bits(w, 0, 4);
        if cond >= 14 {
            return Ok(Insn::B(t));
        }
        return Ok(Insn::Bcond {
            target: t,
            cond: format!("COND_{}(c)", COND_NAMES[cond as usize]),
        });
    }
    if bits(w, 25, 6) == 0b011010 {
        let sf = bits(w, 31, 1);
        let nz = bits(w, 24, 1);
        let rt = bits(w, 0, 5);
        let t = (pc as i64).wrapping_add(sext(bits(w, 5, 19) as u64, 19) * 4) as u64;
        return Ok(Insn::Bcond {
            target: t,
            cond: format!("{} {} 0", reg_r(sf, rt, false), if nz != 0 { "!=" } else { "==" }),
        });
    }
    if bits(w, 25, 6) == 0b011011 {
        let b = (bits(w, 31, 1) << 5) | bits(w, 19, 5);
        let nz = bits(w, 24, 1);
        let rt = bits(w, 0, 5);
        let t = (pc as i64).wrapping_add(sext(bits(w, 5, 14) as u64, 14) * 4) as u64;
        return Ok(Insn::Bcond {
            target: t,
            cond: format!(
                "(({} >> {b}) & 1) {} 0",
                reg_x(rt),
                if nz != 0 { "!=" } else { "==" }
            ),
        });
    }
    if bits(w, 25, 7) == 0b1101011 {
        let mut opc = bits(w, 21, 4);
        let rn = bits(w, 5, 5);
        let op3 = bits(w, 10, 6);
        if bits(w, 16, 5) == 31 && (op3 == 2 || op3 == 3) && matches!(opc, 0 | 1 | 2 | 8 | 9) {
            opc &= 7;
        } else if bits(w, 16, 5) != 31 || op3 != 0 || bits(w, 0, 5) != 0 {
            return Err(Unsupported("branch reg variant".to_string()));
        }
        return match opc {
            0 => Ok(Insn::Br(reg_x(rn))),
            1 => Ok(Insn::Blr(reg_x(rn))),
            2 => Ok(Insn::Ret),
            _ => Err(Unsupported("branch reg opc".to_string())),
        };
    }
    if bits(w, 24, 8) == 0b11010100 {
        let opc = bits(w, 21, 3);
        let ll = bits(w, 0, 5);
        let imm = bits(w, 5, 16);
        if opc == 0 && ll == 1 {
            return Ok(Insn::Op(format!("rt_svc(c, {imm}, {});", hx(pc))));
        }
        if opc == 1 && ll == 0 {
            return Ok(Insn::Trap(format!("rt_brk(c, {imm}, {});", hx(pc))));
        }
        return Err(Unsupported("exception".to_string()));
    }
    if bits(w, 22, 10) == 0b1101010100 {
        return system(w);
    }
    Err(Unsupported(format!("branch_sys {w:08x}")))
}

fn system(w: u32) -> LiftResult<Insn> {
    let l = bits(w, 21, 1);
    let op0 = bits(w, 19, 2);
    let op1 = bits(w, 16, 3);
    let crn = bits(w, 12, 4);
    let crm = bits(w, 8, 4);
    let op2 = bits(w, 5, 3);
    let rt = bits(w, 0, 5);

    if op0 == 0 && l == 0 {
        if crn == 2 && op1 == 3 && rt == 31 {
            return Ok(Insn::Op("/* hint */".to_string()));
        }
        if crn == 3 && op1 == 3 && rt == 31 {
            if op2 == 2 {
                return Ok(Insn::Op("c->excl_addr = ~0ull;".to_string()));
            }
            return Ok(Insn::Op("__atomic_thread_fence(__ATOMIC_SEQ_CST);".to_string()));
        }
        return Err(Unsupported(format!("pstate/system {w:08x}")));
    }
    if op0 == 1 {
        if l == 0 && op1 == 3 && crn == 7 && crm == 4 && op2 == 1 {
            return Ok(Insn::Op(format!(
                "memset((void*)(uintptr_t)({} & ~63ull), 0, 64);",
                reg_x(rt)
            )));
        }
        return Ok(Insn::Op("/* cache maintenance */".to_string()));
    }

    let key = (op0, op1, crn, crm, op2);
    if l != 0 {
        let src = match key {
            (3, 3, 13, 0, 3) => "c->tpidrro",
            (3, 3, 13, 0, 2) => "c->tpidr",
            (3, 3, 14, 0, 0) => "((uint64_t)rt_tick_hz())",
            (3, 3, 14, 0, 1) | (3, 3, 14, 0, 2) => "rt_ticks()",
            (3, 3, 4, 2, 0) => "c->nzcv",
            (3, 3, 4, 4, 0) => "c->fpcr",
            (3, 3, 4, 4, 1) => "c->fpsr",
            (3, 3, 0, 0, 7) => "4ull",
            (3, 3, 0, 0, 1) => "0x8444c004ull",
            _ => return Err(Unsupported(format!("mrs ({op0}, {op1}, {crn}, {crm}, {op2})"))),
        };
        return Ok(Insn::Op(set_reg(1, rt, src, false)));
    }

    let v = reg_x(rt);
    let code = match key {
        (3, 3, 13, 0, 2) => format!("c->tpidr = {v};"),
        (3, 3, 4, 2, 0) => format!("c->nzcv = {v} & 0xf0000000ull;"),
        (3, 3, 4, 4, 0) => format!("c->fpcr = {v} & 0x7c00000ull; rt_fpcr_sync(c);"),
        (3, 3, 4, 4, 1) => format!("c->fpsr = {v} & 0xf800009full;"),
        _ => return Err(Unsupported(format!("msr ({op0}, {op1}, {crn}, {crm}, {op2})"))),
    };
    Ok(Insn::Op(code))
}

// ---------------------------------------------------------------- loads / stores

fn ldst(w: u32, pc: u64) -> LiftResult<Insn> {
    if bits(w, 26, 1) != 0 {
        return Ok(Insn::Op(decode_simd::ldst(w, pc)?));
    }
    if bits(w, 24, 6) == 0b001000 {
        return ldst_excl(w);
    }
    if bits(w, 27, 3) == 0b011 && bits(w, 24, 2) == 0 {
        let opc = bits(w, 30, 2);
        let rt = bits(w, 0, 5);
        let addr = (pc as i64).wrapping_add(sext(bits(w, 5, 19) as u64, 19) * 4) as u64;
        return match opc {
            0 => Ok(Insn::Op(set_reg(0, rt, &format!("LD32({})", hx(addr)), false))),
            1 => Ok(Insn::Op(set_reg(1, rt, &format!("LD64({})", hx(addr)), false))),
            2 => Ok(Insn::Op(set_reg(
                1,
                rt,
                &format!("(int64_t)(int32_t)LD32({})", hx(addr)),
                false,
            ))),
            _ => Ok(Insn::Op("/* prfm */".to_string())),
        };
    }
    if bits(w, 27, 3) == 0b101 {
        return ldst_pair(w);
    }
    if bits(w, 27, 3) == 0b111 {
        return ldst_reg(w);
    }
    if (w & 0xFFE0_0000) == 0xD920_0000 && bits(w, 10, 2) != 0 {
        return stg(w);
    }
    Err(Unsupported(format!("ldst {w:08x}")))
}

fn stg(w: u32) -> LiftResult<Insn> {
    let mode = bits(w, 10, 2);
    let rn = bits(w, 5, 5);
    if mode == 2 {
        return Ok(Insn::Op("/* stg */".to_string()));
    }
    let off = (sext(bits(w, 12, 9) as u64, 9) << 4) as u64;
    let dst = if rn == 31 {
        "c->sp".to_string()
    } else {
        format!("c->x[{rn}]")
    };
    Ok(Insn::Op(format!(
        "{dst} = {} + {}; /* stg */",
        reg_xs(rn),
        hx(off)
    )))
}

fn ldst_excl(w: u32) -> LiftResult<Insn> {
    let size = bits(w, 30, 2);
    let o2 = bits(w, 23, 1);
    let l = bits(w, 22, 1);
    let o1 = bits(w, 21, 1);
    let rs = bits(w, 16, 5);
    let rn = bits(w, 5, 5);
    let rt = bits(w, 0, 5);
    let nbits = 8u32 << size;
    let addr = reg_xs(rn);

    if o1 != 0 {
        if o2 != 0 {
            return cas(size, rs, rt, &addr);
        }
        if bits(w, 31, 1) != 0 {
            return excl_pair(bits(w, 30, 1), l, rs, bits(w, 10, 5), rt, &addr);
        }
        return casp(bits(w, 30, 1), rs, rt, &addr);
    }
    if o2 == 0 {
        if l != 0 {
            return Ok(Insn::Op(set_reg(1, rt, &format!("ldx{nbits}(c, {addr})"), false)));
        }
        return Ok(Insn::Op(format!(
            "{{ uint32_t st = stx{nbits}(c, {addr}, {}); {} }}",
            reg_x(rt),
            set_reg(0, rs, "st", false)
        )));
    }
    if l != 0 {
        return Ok(Insn::Op(set_reg(1, rt, &format!("lda{nbits}({addr})"), false)));
    }
    Ok(Insn::Op(format!("stl{nbits}({addr}, {});", reg_x(rt))))
}

fn excl_pair(sz: u32, l: u32, rs: u32, rt2: u32, rt: u32, addr: &str) -> LiftResult<Insn> {
    if l != 0 {
        if sz != 0 {
            return Ok(Insn::Op(format!(
                "{{ __uint128_t p = ldxp128(c, {addr}); {} {} }}",
                set_reg(1, rt, "(uint64_t)p", false),
                set_reg(1, rt2, "(uint64_t)(p >> 64)", false)
            )));
        }
        return Ok(Insn::Op(format!(
            "{{ uint64_t p = ldx64(c, {addr}); {} {} }}",
            set_reg(0, rt, "p", false),
            set_reg(0, rt2, "p >> 32", false)
        )));
    }
    let st = if sz != 0 {
        format!("stxp128(c, {addr}, {}, {})", reg_x(rt), reg_x(rt2))
    } else {
        format!(
            "stx64(c, {addr}, (uint64_t){} | ((uint64_t){} << 32))",
            reg_w(rt),
            reg_w(rt2)
        )
    };
    Ok(Insn::Op(format!(
        "{{ uint32_t st = {st}; {} }}",
        set_reg(0, rs, "st", false)
    )))
}

fn cas(size: u32, rs: u32, rt: u32, addr: &str) -> LiftResult<Insn> {
    let t = format!("uint{}_t", 8u32 << size);
    Ok(Insn::Op(format!(
        "{{ {t} e = ({t}){}; __atomic_compare_exchange_n(({t} *)(uintptr_t)({addr}), &e, ({t}){}, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST); {} }}",
        reg_x(rs),
        reg_x(rt),
        set_reg(u32::from(size == 3), rs, "e", false)
    )))
}

fn casp(sz: u32, rs: u32, rt: u32, addr: &str) -> LiftResult<Insn> {
    if (rs & 1) != 0 || (rt & 1) != 0 {
        return Err(Unsupported("casp odd register".to_string()));
    }
    let (t, e, v, lo, hi) = if sz != 0 {
        (
            "__uint128_t",
            format!("((__uint128_t){} << 64) | {}", reg_x(rs + 1), reg_x(rs)),
            format!("((__uint128_t){} << 64) | {}", reg_x(rt + 1), reg_x(rt)),
            set_reg(1, rs, "(uint64_t)e", false),
            set_reg(1, rs + 1, "(uint64_t)(e >> 64)", false),
        )
    } else {
        (
            "uint64_t",
            format!("(uint64_t){} | ((uint64_t){} << 32)", reg_w(rs), reg_w(rs + 1)),
            format!("(uint64_t){} | ((uint64_t){} << 32)", reg_w(rt), reg_w(rt + 1)),
            set_reg(0, rs, "e", false),
            set_reg(0, rs + 1, "e >> 32", false),
        )
    };
    Ok(Insn::Op(format!(
        "{{ {t} e = {e}; __atomic_compare_exchange_n(({t} *)(uintptr_t)({addr}), &e, {v}, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST); {lo} {hi} }}"
    )))
}

fn atomic(w: u32) -> LiftResult<Insn> {
    let size = bits(w, 30, 2);
    let a = bits(w, 23, 1);
    let r = bits(w, 22, 1);
    let rs = bits(w, 16, 5);
    let o3 = bits(w, 15, 1);
    let opc = bits(w, 12, 3);
    let rn = bits(w, 5, 5);
    let rt = bits(w, 0, 5);
    let nbits = 8u32 << size;
    let t = format!("uint{nbits}_t");
    let p = format!("({t} *)(uintptr_t)({})", reg_xs(rn));
    let v = format!("({t}){}", reg_x(rs));
    let order = ["__ATOMIC_RELAXED", "__ATOMIC_RELEASE", "__ATOMIC_ACQUIRE", "__ATOMIC_ACQ_REL"]
        [((a << 1) | r) as usize];

    let expr = if o3 != 0 {
        if opc == 4 && a != 0 && r == 0 && rs == 31 {
            return Ok(Insn::Op(set_reg(
                u32::from(size == 3),
                rt,
                &format!("__atomic_load_n({p}, __ATOMIC_ACQUIRE)"),
                false,
            )));
        }
        if opc != 0 {
            return Err(Unsupported("ldapr".to_string()));
        }
        format!("__atomic_exchange_n({p}, {v}, {order})")
    } else if opc < 4 {
        let (fn_name, operand) = match opc {
            0 => ("add", v),
            1 => ("and", format!("({t})~{}", reg_x(rs))),
            2 => ("xor", v),
            _ => ("or", v),
        };
        format!("__atomic_fetch_{fn_name}({p}, {operand}, {order})")
    } else {
        let fn_name = ["smax", "smin", "umax", "umin"][(opc - 4) as usize];
        format!("atomic_{fn_name}{nbits}({}, {v})", reg_xs(rn))
    };
    Ok(Insn::Op(set_reg(u32::from(size == 3), rt, &expr, false)))
}

fn ldst_pair(w: u32) -> LiftResult<Insn> {
    let opc = bits(w, 30, 2);
    let mode = bits(w, 23, 2);
    let l = bits(w, 22, 1);
    let imm7 = sext(bits(w, 15, 7) as u64, 7);
    let rt2 = bits(w, 10, 5);
    let rn = bits(w, 5, 5);
    let rt = bits(w, 0, 5);
    if opc == 3 {
        return Err(Unsupported("pair opc 3".to_string()));
    }
    let scale = if opc == 2 { 3 } else { 2 };
    let off = imm7 << scale;
    let base = reg_xs(rn);
    let post = mode == 1;
    let wb = mode == 1 || mode == 3;
    let ea = if post {
        base.clone()
    } else if off >= 0 {
        format!("{base} + {off}")
    } else {
        format!("{base} - {}", -off)
    };
    let mut lines = vec![format!("uint64_t ea = {ea};")];
    if l != 0 {
        if opc == 2 {
            lines.push("uint64_t a = LD64(ea), b = LD64(ea + 8);".to_string());
        } else if opc == 1 {
            lines.push(
                "uint64_t a = (int64_t)(int32_t)LD32(ea), b = (int64_t)(int32_t)LD32(ea + 4);"
                    .to_string(),
            );
        } else {
            lines.push("uint64_t a = LD32(ea), b = LD32(ea + 4);".to_string());
        }
    } else if opc == 2 {
        lines.push(format!("ST64(ea, {}); ST64(ea + 8, {});", reg_x(rt), reg_x(rt2)));
    } else {
        lines.push(format!("ST32(ea, {}); ST32(ea + 4, {});", reg_w(rt), reg_w(rt2)));
    }
    if wb {
        let dst = if rn == 31 {
            "c->sp".to_string()
        } else {
            format!("c->x[{rn}]")
        };
        if !post {
            lines.push(format!("{dst} = ea;"));
        } else if off >= 0 {
            lines.push(format!("{dst} = ea + {off};"));
        } else {
            lines.push(format!("{dst} = ea - {};", -off));
        }
    }
    if l != 0 {
        lines.push(set_reg(1, rt, "a", false));
        lines.push(set_reg(1, rt2, "b", false));
    }
    Ok(Insn::Op(format!("{{ {} }}", lines.join(" "))))
}

fn ldst_reg(w: u32) -> LiftResult<Insn> {
    let size = bits(w, 30, 2);
    let opc = bits(w, 22, 2);
    let rn = bits(w, 5, 5);
    let rt = bits(w, 0, 5);
    let base = reg_xs(rn);
    let mut wb: Option<String> = None;

    let ea = if bits(w, 24, 2) == 1 {
        format!("{base} + {}", hx((bits(w, 10, 12) as u64) << size))
    } else {
        let kind = bits(w, 10, 2);
        if bits(w, 21, 1) != 0 {
            if kind == 0 {
                return atomic(w);
            }
            if kind != 2 {
                return Err(Unsupported("ldst reg pac".to_string()));
            }
            let rm = bits(w, 16, 5);
            let option = bits(w, 13, 3);
            let s = bits(w, 12, 1);
            if !matches!(option, 2 | 3 | 6 | 7) {
                return Err(Unsupported("ldst reg option".to_string()));
            }
            format!("{base} + {}", extend_expr(rm, option, if s != 0 { size } else { 0 }))
        } else {
            let imm9 = sext(bits(w, 12, 9) as u64, 9);
            let sign_imm = if imm9 >= 0 {
                format!("+ {imm9}")
            } else {
                format!("- {}", -imm9)
            };
            if kind == 0 || kind == 2 {
                format!("{base} {sign_imm}")
            } else if kind == 1 {
                wb = Some(format!("{base} {sign_imm}"));
                base.clone()
            } else {
                wb = Some("ea".to_string());
                format!("{base} {sign_imm}")
            }
        }
    };

    let nbits = 8u32 << size;
    let mut parts = vec![format!("uint64_t ea = {ea};")];
    let load: Option<String>;
    if opc == 0 {
        parts.push(format!(
            "ST{nbits}(ea, {});",
            if size == 3 { reg_x(rt) } else { reg_w(rt) }
        ));
        load = None;
    } else if opc == 1 {
        parts.push(format!("uint64_t v = LD{nbits}(ea);"));
        load = Some(set_reg(1, rt, "v", false));
    } else if size == 3 {
        return Ok(Insn::Op("/* prfm */".to_string()));
    } else if size == 2 && opc == 3 {
        return Err(Unsupported("ldst size2 opc3".to_string()));
    } else {
        parts.push(format!(
            "uint64_t v = (uint64_t)(int64_t)(int{nbits}_t)LD{nbits}(ea);"
        ));
        load = Some(set_reg(u32::from(opc == 2), rt, "v", false));
    }
    if let Some(wb_expr) = wb {
        let dst = if rn == 31 {
            "c->sp".to_string()
        } else {
            format!("c->x[{rn}]")
        };
        parts.push(format!("{dst} = {wb_expr};"));
    }
    if let Some(ld) = load {
        parts.push(ld);
    }
    Ok(Insn::Op(format!("{{ {} }}", parts.join(" "))))
}

// ---------------------------------------------------------------- data processing (reg)

fn dp_reg(w: u32) -> LiftResult<Insn> {
    let sf = bits(w, 31, 1);
    let rd = bits(w, 0, 5);
    let rn = bits(w, 5, 5);
    let rm = bits(w, 16, 5);
    let size = if sf != 0 { 64 } else { 32 };
    let op1 = bits(w, 28, 1);

    if op1 == 0 {
        if bits(w, 24, 4) == 0b1010 {
            let opc = bits(w, 29, 2);
            let sh = bits(w, 22, 2);
            let n_bit = bits(w, 21, 1);
            let amt = bits(w, 10, 6);
            if sf == 0 && amt >= 32 {
                return Err(Unsupported("logical shift amount".to_string()));
            }
            let mut b = shift_expr(sf, &reg_r(sf, rm, false), sh, amt);
            if n_bit != 0 {
                b = format!("(uint{size}_t)~{b}");
            }
            let a = reg_r(sf, rn, false);
            let expr = match opc {
                0 | 3 => format!("{a} & {b}"),
                1 => format!("{a} | {b}"),
                _ => format!("{a} ^ {b}"),
            };
            if opc == 3 {
                return Ok(Insn::Op(set_reg(
                    sf,
                    rd,
                    &format!("logic{size}(c, (uint{size}_t)({expr}))"),
                    false,
                )));
            }
            return Ok(Insn::Op(set_reg(sf, rd, &expr, false)));
        }
        if bits(w, 24, 4) == 0b1011 {
            let op = bits(w, 30, 1);
            let s = bits(w, 29, 1);
            let (a, b, sp_ok) = if bits(w, 21, 1) == 0 {
                let sh = bits(w, 22, 2);
                let amt = bits(w, 10, 6);
                if sh == 3 {
                    return Err(Unsupported("add shift ror".to_string()));
                }
                (
                    reg_r(sf, rn, false),
                    shift_expr(sf, &reg_r(sf, rm, false), sh, amt),
                    false,
                )
            } else {
                if bits(w, 22, 2) != 0 {
                    return Err(Unsupported("add ext opt".to_string()));
                }
                let option = bits(w, 13, 3);
                let amt = bits(w, 10, 3);
                let mut b = extend_expr(rm, option, amt);
                if sf == 0 {
                    b = format!("(uint32_t)({b})");
                }
                (reg_r(sf, rn, true), b, s == 0)
            };
            if s != 0 {
                let fn_name = format!("{}{size}", if op != 0 { "subs" } else { "adds" });
                return Ok(Insn::Op(set_reg(
                    sf,
                    rd,
                    &format!("{fn_name}(c, {a}, (uint{size}_t)({b}))"),
                    false,
                )));
            }
            return Ok(Insn::Op(set_reg(
                sf,
                rd,
                &format!("{a} {} {b}", if op != 0 { "-" } else { "+" }),
                sp_ok,
            )));
        }
        return Err(Unsupported(format!("dp_reg {w:08x}")));
    }

    let op2 = bits(w, 21, 4);
    if bits(w, 24, 4) == 0b1011 {
        let op54 = bits(w, 29, 2);
        let op31 = bits(w, 21, 3);
        let o0 = bits(w, 15, 1);
        let ra = bits(w, 10, 5);
        if op54 != 0 {
            return Err(Unsupported("dp3 op54".to_string()));
        }
        let sgn = if o0 != 0 { "-" } else { "+" };
        return match op31 {
            0 => Ok(Insn::Op(set_reg(
                sf,
                rd,
                &format!(
                    "{} {sgn} {} * {}",
                    reg_r(sf, ra, false),
                    reg_r(sf, rn, false),
                    reg_r(sf, rm, false)
                ),
                false,
            ))),
            1 => Ok(Insn::Op(set_reg(
                1,
                rd,
                &format!(
                    "{} {sgn} (uint64_t)((int64_t)(int32_t){} * (int64_t)(int32_t){})",
                    reg_x(ra),
                    reg_w(rn),
                    reg_w(rm)
                ),
                false,
            ))),
            5 => Ok(Insn::Op(set_reg(
                1,
                rd,
                &format!(
                    "{} {sgn} (uint64_t){} * (uint64_t){}",
                    reg_x(ra),
                    reg_w(rn),
                    reg_w(rm)
                ),
                false,
            ))),
            2 => Ok(Insn::Op(set_reg(
                1,
                rd,
                &format!(
                    "(uint64_t)(((__int128)(int64_t){} * (__int128)(int64_t){}) >> 64)",
                    reg_x(rn),
                    reg_x(rm)
                ),
                false,
            ))),
            6 => Ok(Insn::Op(set_reg(
                1,
                rd,
                &format!(
                    "(uint64_t)(((unsigned __int128){} * {}) >> 64)",
                    reg_x(rn),
                    reg_x(rm)
                ),
                false,
            ))),
            _ => Err(Unsupported("dp3".to_string())),
        };
    }

    if op2 == 0 {
        let op = bits(w, 30, 1);
        let s = bits(w, 29, 1);
        let fn_name = format!(
            "{}{}{size}",
            if op != 0 { "sbc" } else { "adc" },
            if s != 0 { "s" } else { "" }
        );
        return Ok(Insn::Op(set_reg(
            sf,
            rd,
            &format!("{fn_name}(c, {}, {})", reg_r(sf, rn, false), reg_r(sf, rm, false)),
            false,
        )));
    }

    if op2 == 2 {
        let op = bits(w, 30, 1);
        let imm_form = bits(w, 11, 1);
        let cond = bits(w, 12, 4);
        let nzcv = bits(w, 0, 4);
        let b = if imm_form != 0 {
            hx(rm as u64)
        } else {
            reg_r(sf, rm, false)
        };
        let fn_name = format!("{}{size}", if op != 0 { "subs" } else { "adds" });
        return Ok(Insn::Op(format!(
            "if ({}) (void){fn_name}(c, {}, {b}); else c->nzcv = {};",
            cond_expr(cond),
            reg_r(sf, rn, false),
            hx((nzcv as u64) << 28)
        )));
    }

    if op2 == 4 {
        let op = bits(w, 30, 1);
        let o2 = bits(w, 10, 2);
        let cond = bits(w, 12, 4);
        let b = reg_r(sf, rm, false);
        let alt = match (op, o2) {
            (0, 0) => b,
            (0, 1) => format!("{b} + 1"),
            (1, 0) => format!("~{b}"),
            (1, 1) => format!("-{b}"),
            _ => return Err(Unsupported("csel variant".to_string())),
        };
        return Ok(Insn::Op(set_reg(
            sf,
            rd,
            &format!(
                "({}) ? {} : (uint{size}_t)({alt})",
                cond_expr(cond),
                reg_r(sf, rn, false)
            ),
            false,
        )));
    }

    if op2 == 6 {
        let opcode = bits(w, 10, 6);
        if bits(w, 30, 1) != 0 {
            if bits(w, 16, 5) == 1 && sf != 0 && opcode <= 17 {
                return Ok(Insn::Op("/* pac */".to_string()));
            }
            if bits(w, 16, 5) != 0 {
                return Err(Unsupported("dp1 opcode2".to_string()));
            }
            let a = reg_r(sf, rn, false);
            let expr = match opcode {
                0 => format!("rbit{size}({a})"),
                1 => format!("rev16_{size}({a})"),
                2 => {
                    if sf == 0 {
                        format!("__builtin_bswap32({a})")
                    } else {
                        format!("rev32_64({a})")
                    }
                }
                3 if sf != 0 => format!("__builtin_bswap64({a})"),
                4 => format!("clz{size}({a})"),
                5 => format!("cls{size}({a})"),
                _ => return Err(Unsupported("dp1".to_string())),
            };
            return Ok(Insn::Op(set_reg(sf, rd, &expr, false)));
        }
        if (16..=23).contains(&opcode) {
            return Ok(Insn::Op(decode_simd::crc(w)?));
        }
        if sf != 0 && opcode == 12 {
            return Ok(Insn::Op(set_reg(
                1,
                rd,
                &format!(
                    "((uint64_t)rt_pacga({}, {}) << 32)",
                    reg_r(1, rn, false),
                    reg_r(1, rm, true)
                ),
                false,
            )));
        }
        let a = reg_r(sf, rn, false);
        let b = reg_r(sf, rm, false);
        let expr = match opcode {
            2 => format!("udiv{size}({a}, {b})"),
            3 => format!("sdiv{size}({a}, {b})"),
            8 => format!("{a} << ({b} & {})", size - 1),
            9 => format!("{a} >> ({b} & {})", size - 1),
            10 => format!("(uint{size}_t)((int{size}_t){a} >> ({b} & {}))", size - 1),
            11 => format!("ROR{size}({a}, {b} & {})", size - 1),
            _ => return Err(Unsupported("dp2".to_string())),
        };
        return Ok(Insn::Op(set_reg(sf, rd, &expr, false)));
    }

    Err(Unsupported(format!("dp_reg {w:08x}")))
}

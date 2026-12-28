//! Static jump-table resolution for computed `br`:
//! symbolic path execution + forward must-analysis + `.eh_frame` LSDA landing pad extraction +
//! bounded 1/2/3-unknown table solver.
//! Exact 1-to-1 port of `recomp/jumptables.py`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::rc::Rc;

use crate::decode_int::{bits, decode_bit_masks, sext};
use crate::nso::Module;

const MAX_BLOCK: usize = 64;
const MAX_DEPTH: usize = 4;
const MAX_PATHS: i32 = 32;
const MAX_COUNT: usize = 4096;
const MAX_CANDS: usize = 8;
const MAX_SET: usize = 8;
const MAX_STEPS: i64 = 1 << 19;
const MAX_ROUNDS: usize = 8;

const M32: u64 = 0xFFFF_FFFF;
const M64: u64 = 0xFFFF_FFFF_FFFF_FFFF;
const HS: u8 = 2;
const LO: u8 = 3;
const HI: u8 = 8;
const LS: u8 = 9;

#[inline]
fn mask(sz: u8) -> u64 {
    if sz == 32 { M32 } else { M64 }
}

// ---------------------------------------------------------------- expressions

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum BinOp {
    Add,
    Sub,
    And,
    Orr,
    Eor,
    Bic,
    Orn,
    Eon,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum ShiftOp {
    Lsl,
    Lsr,
    Asr,
    Ror,
}

const SHIFT_OPS: [ShiftOp; 4] = [ShiftOp::Lsl, ShiftOp::Lsr, ShiftOp::Asr, ShiftOp::Ror];

#[inline]
fn eval_bin(op: BinOp, a: u64, b: u64, sz: u8) -> u64 {
    let m = mask(sz);
    match op {
        BinOp::Add => a.wrapping_add(b) & m,
        BinOp::Sub => a.wrapping_sub(b) & m,
        BinOp::And => a & b,
        BinOp::Orr => a | b,
        BinOp::Eor => a ^ b,
        BinOp::Bic => a & !b & m,
        BinOp::Orn => (a | !b) & m,
        BinOp::Eon => (a ^ !b) & m,
    }
}

#[inline]
fn eval_sh(op: ShiftOp, a: u64, n: u8, sz: u8) -> u64 {
    let n = (n % sz) as u32;
    let m = mask(sz);
    if n == 0 {
        return a & m;
    }
    match op {
        ShiftOp::Lsl => a.wrapping_shl(n) & m,
        ShiftOp::Lsr => a >> n,
        ShiftOp::Asr => (sext(a, sz as u32) >> n) as u64 & m,
        ShiftOp::Ror => ((a >> n) | (a << (sz as u32 - n))) & m,
    }
}

#[inline]
fn eval_bfm(sz: u8, signed: bool, immr: u8, imms: u8, v: u64) -> u64 {
    let m = mask(sz);
    if imms >= immr {
        let w = (imms - immr + 1) as u32;
        let wmask = if w >= 64 { u64::MAX } else { (1u64 << w) - 1 };
        let f = (v >> immr) & wmask;
        (if signed { sext(f, w) as u64 } else { f }) & m
    } else {
        let w = (imms + 1) as u32;
        let wmask = if w >= 64 { u64::MAX } else { (1u64 << w) - 1 };
        let mut f = v & wmask;
        if signed {
            f = sext(f, w) as u64;
        }
        f.wrapping_shl((sz - immr) as u32) & m
    }
}

fn eval_bfi(sz: u8, immr: u8, imms: u8, d: u64, v: u64) -> u64 {
    let Ok((wmask, tmask)) = decode_bit_masks(
        u32::from(sz == 64),
        imms as u32,
        immr as u32,
        sz as u32,
        false,
    ) else {
        return d;
    };
    let m = mask(sz);
    let rot = if immr != 0 {
        eval_sh(ShiftOp::Ror, v, immr, sz)
    } else {
        v
    };
    let bot = (d & !wmask & m) | (rot & wmask);
    (d & !tmask & m) | (bot & tmask)
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum CselSel {
    Flags(Rc<FlagsRec>),
    Unknown(u32),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum FlagsRec {
    Sub(u8, Expr, Expr),
    Add(u8, Expr, Expr),
    Logic(u8, Expr),
    Ccmp {
        sz: u8,
        a: Expr,
        b: Expr,
        add: bool,
        cond: u8,
        imm: u8,
        prev: Option<Rc<FlagsRec>>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum ExprKind {
    C(u64),
    R(u8),
    U(u32),
    V(u64, u8),
    Vw(u64, u8),
    OneOf(u8, Vec<u64>),
    Lo(Expr),
    Zx(Expr),
    Sx(Expr),
    Bin(BinOp, u8, Expr, Expr),
    Shift(ShiftOp, u8, Expr, u8),
    Xt {
        bits: u8,
        signed: bool,
        sz: u8,
        x: Expr,
    },
    Bfm {
        sz: u8,
        signed: bool,
        immr: u8,
        imms: u8,
        x: Expr,
    },
    Bfi {
        sz: u8,
        immr: u8,
        imms: u8,
        dst: Expr,
        src: Expr,
    },
    Ld {
        size: u8,
        signed: bool,
        sz: u8,
        addr: Expr,
        epoch: u32,
    },
    Csel {
        sz: u8,
        x: Expr,
        y: Expr,
        cond: u8,
        sel: CselSel,
    },
}

type Expr = Rc<ExprKind>;

#[inline]
fn expr_c(v: u64, sz: u8) -> Expr {
    Rc::new(ExprKind::C(v & mask(sz)))
}

fn expr_lo(e: Expr) -> Expr {
    match e.as_ref() {
        ExprKind::C(v) => Rc::new(ExprKind::C(v & M32)),
        ExprKind::Zx(inner) | ExprKind::Sx(inner) => inner.clone(),
        ExprKind::OneOf(_, vals) if vals.last().copied().unwrap_or(0) <= M32 => e,
        _ => Rc::new(ExprKind::Lo(e)),
    }
}

fn expr_zx(e: Expr) -> Expr {
    match e.as_ref() {
        ExprKind::C(_) | ExprKind::OneOf(_, _) => e,
        _ => Rc::new(ExprKind::Zx(e)),
    }
}

fn expr_sx(e: Expr) -> Expr {
    match e.as_ref() {
        ExprKind::C(v) => expr_c(sext(*v, 32) as u64, 64),
        _ => Rc::new(ExprKind::Sx(e)),
    }
}

fn expr_binop(op: BinOp, sz: u8, a: Expr, b: Expr) -> Expr {
    if let (ExprKind::C(av), ExprKind::C(bv)) = (a.as_ref(), b.as_ref()) {
        return expr_c(eval_bin(op, *av, *bv, sz), sz);
    }
    if matches!(op, BinOp::Add | BinOp::Orr | BinOp::Eor)
        && matches!(a.as_ref(), ExprKind::C(0))
    {
        return b;
    }
    if matches!(op, BinOp::Add | BinOp::Sub | BinOp::Orr | BinOp::Eor)
        && matches!(b.as_ref(), ExprKind::C(0))
    {
        return a;
    }
    if op == BinOp::And
        && let ExprKind::C(bv) = b.as_ref()
    {
        if sz == 64 && *bv <= M32 {
            return if *bv != M32 {
                expr_zx(expr_binop(BinOp::And, 32, expr_lo(a), b))
            } else {
                expr_zx(expr_lo(a))
            };
        }
        if *bv == mask(sz) {
            return a;
        }
    }
    Rc::new(ExprKind::Bin(op, sz, a, b))
}

fn expr_shift(op: ShiftOp, sz: u8, a: Expr, n: u8) -> Expr {
    let n = n % sz;
    if n == 0 {
        return a;
    }
    if let ExprKind::C(av) = a.as_ref() {
        return expr_c(eval_sh(op, *av, n, sz), sz);
    }
    Rc::new(ExprKind::Shift(op, sz, a, n))
}

fn expr_bfm(sz: u8, signed: bool, immr: u8, imms: u8, x: Expr) -> Expr {
    if !signed && immr == 0 && imms == 31 && sz == 64 {
        return expr_zx(expr_lo(x));
    }
    if signed && immr == 0 && imms == 31 && sz == 64 {
        return expr_sx(expr_lo(x));
    }
    if imms == sz - 1 {
        return expr_shift(
            if signed { ShiftOp::Asr } else { ShiftOp::Lsr },
            sz,
            x,
            immr,
        );
    }
    if !signed && imms + 1 == immr {
        return expr_shift(ShiftOp::Lsl, sz, x, sz - immr);
    }
    if !signed && immr == 0 {
        let m = if imms + 1 >= 64 {
            u64::MAX
        } else {
            (1u64 << (imms + 1)) - 1
        };
        return expr_binop(BinOp::And, sz, x, expr_c(m, 64));
    }
    if !signed && sz == 64 && immr <= imms && imms < 32 {
        return expr_zx(expr_bfm(32, false, immr, imms, expr_lo(x)));
    }
    if let ExprKind::C(xv) = x.as_ref() {
        return expr_c(eval_bfm(sz, signed, immr, imms, *xv), sz);
    }
    Rc::new(ExprKind::Bfm {
        sz,
        signed,
        immr,
        imms,
        x,
    })
}

fn expr_bfi(sz: u8, immr: u8, imms: u8, dst: Expr, src: Expr) -> Expr {
    if let (ExprKind::C(dv), ExprKind::C(sv)) = (dst.as_ref(), src.as_ref()) {
        return expr_c(eval_bfi(sz, immr, imms, *dv, *sv), sz);
    }
    Rc::new(ExprKind::Bfi {
        sz,
        immr,
        imms,
        dst,
        src,
    })
}

fn expr_extend(e: Expr, option: u32, sz: u8) -> Expr {
    if option == 3 || option == 7 {
        return if sz == 64 { e } else { expr_lo(e) };
    }
    if option == 2 {
        return if sz == 64 {
            expr_zx(expr_lo(e))
        } else {
            expr_lo(e)
        };
    }
    if option == 6 {
        return if sz == 64 {
            expr_sx(expr_lo(e))
        } else {
            expr_lo(e)
        };
    }
    let b: u8 = if (option & 3) == 0 { 8 } else { 16 };
    let signed = option >= 4;
    let v = expr_lo(e);
    if let ExprKind::C(vv) = v.as_ref() {
        let x = vv & ((1u64 << b) - 1);
        return expr_c(if signed { sext(x, b as u32) as u64 } else { x }, sz);
    }
    Rc::new(ExprKind::Xt {
        bits: b,
        signed,
        sz,
        x: v,
    })
}

// ---------------------------------------------------------------- symbolic state

#[derive(Debug, Clone)]
enum CondRec {
    Flags {
        f: Rc<FlagsRec>,
        cond: u8,
        holds: bool,
    },
    Zero {
        sz: u8,
        x: Expr,
        holds: bool,
    },
    Bit {
        x: Expr,
        bit: u8,
        holds: bool,
    },
}

struct State {
    regs: [Expr; 32],
    flags: Option<Rc<FlagsRec>>,
    epoch: u32,
    mem: Vec<(Expr, u64, u8, Expr)>,
    conds: Vec<CondRec>,
    fresh: u32,
}

impl State {
    fn new() -> Self {
        let regs = std::array::from_fn(|r| Rc::new(ExprKind::R(r as u8)));
        State {
            regs,
            flags: None,
            epoch: 0,
            mem: Vec::new(),
            conds: Vec::new(),
            fresh: 0,
        }
    }

    fn unknown(&mut self) -> Expr {
        self.fresh += 1;
        Rc::new(ExprKind::U(self.fresh))
    }

    fn unknown_id(&mut self) -> u32 {
        self.fresh += 1;
        self.fresh
    }

    fn get(&self, r: u32, sz: u8, sp: bool) -> Expr {
        if r == 31 && !sp {
            return expr_c(0, 64);
        }
        let e = self.regs[r as usize].clone();
        if sz == 64 { e } else { expr_lo(e) }
    }

    fn set(&mut self, r: u32, sz: u8, e: Expr, sp: bool) {
        if r == 31 && !sp {
            return;
        }
        self.regs[r as usize] = if sz == 64 { e } else { expr_zx(e) };
    }

    fn kill(&mut self, r: u32, sz: u8, sp: bool) {
        if r != 31 || sp {
            let u = self.unknown();
            self.regs[r as usize] = if sz == 64 {
                u
            } else {
                Rc::new(ExprKind::Zx(u))
            };
        }
    }

    fn clobber(&mut self) {
        self.epoch += 1;
        self.mem.clear();
    }

    fn kill_all(&mut self) {
        for r in 0..32 {
            self.regs[r] = self.unknown();
        }
        self.flags = None;
        self.clobber();
    }

    fn call(&mut self) {
        for r in 0..19 {
            self.regs[r] = self.unknown();
        }
        self.regs[30] = self.unknown();
        self.flags = None;
        self.clobber();
    }

    fn store(&mut self, addr: Expr, size: u8, value: Expr) {
        let (base, off) = split_addr(&addr);
        let sz_u = size as u64;
        self.epoch += 1;
        self.mem.retain(|(b, o, n, _)| {
            *b == base
                && (o.wrapping_add(*n as u64) <= off || off.wrapping_add(sz_u) <= *o)
        });
        self.mem.push((base, off, size, value));
    }

    fn load(&self, size: u8, signed: bool, sz: u8, addr: Expr) -> Expr {
        let (base, off) = split_addr(&addr);
        for (b, o, n, v) in &self.mem {
            if *b == base && *o == off && *n == size {
                if size == 8 {
                    return v.clone();
                }
                if size == 4 {
                    return if signed && sz == 64 {
                        expr_sx(v.clone())
                    } else {
                        v.clone()
                    };
                }
                let nbits = 8 * size;
                if signed {
                    if let ExprKind::C(vv) = v.as_ref() {
                        let x = vv & ((1u64 << nbits) - 1);
                        return expr_c(sext(x, nbits as u32) as u64, sz);
                    }
                    return Rc::new(ExprKind::Xt {
                        bits: nbits,
                        signed: true,
                        sz,
                        x: v.clone(),
                    });
                }
                return expr_binop(BinOp::And, 32, v.clone(), expr_c((1u64 << nbits) - 1, 64));
            }
        }
        Rc::new(ExprKind::Ld {
            size,
            signed,
            sz,
            addr,
            epoch: self.epoch,
        })
    }
}

fn split_addr(addr: &Expr) -> (Expr, u64) {
    match addr.as_ref() {
        ExprKind::Bin(BinOp::Add, _, a, b) => {
            if let ExprKind::C(off) = b.as_ref() {
                return (a.clone(), *off);
            }
            (addr.clone(), 0)
        }
        ExprKind::C(off) => (Rc::new(ExprKind::C(0)), *off),
        _ => (addr.clone(), 0),
    }
}

fn addr_imm(st: &State, w: u32, scale: u32) -> Option<(Expr, Expr, Option<Expr>)> {
    let rn = bits(w, 5, 5);
    let base = st.get(rn, 64, true);
    if bits(w, 24, 1) != 0 {
        let off = (bits(w, 10, 12) as u64) << scale;
        return Some((
            base.clone(),
            expr_binop(BinOp::Add, 64, base, expr_c(off, 64)),
            None,
        ));
    }
    if bits(w, 21, 1) != 0 {
        if bits(w, 10, 2) != 2 {
            return None;
        }
        let mut off = expr_extend(st.get(bits(w, 16, 5), 64, false), bits(w, 13, 3), 64);
        if bits(w, 12, 1) != 0 {
            off = expr_shift(ShiftOp::Lsl, 64, off, scale as u8);
        }
        return Some((base.clone(), expr_binop(BinOp::Add, 64, base, off), None));
    }
    let imm = sext(bits(w, 12, 9) as u64, 9) as u64;
    let mode = bits(w, 10, 2);
    let new = expr_binop(BinOp::Add, 64, base.clone(), expr_c(imm, 64));
    match mode {
        1 => Some((base.clone(), base, Some(new))),
        3 => Some((base, new.clone(), Some(new))),
        _ => Some((base, new, None)),
    }
}

fn step_ldst(st: &mut State, w: u32, pc: u64) {
    let rt = bits(w, 0, 5);
    let rn = bits(w, 5, 5);
    if (w & 0x3B00_0000) == 0x1800_0000 {
        let opc = bits(w, 30, 2);
        let v = bits(w, 26, 1);
        if v == 0 && opc != 3 {
            let a = expr_c(
                (pc as i64).wrapping_add(sext(bits(w, 5, 19) as u64, 19) * 4) as u64,
                64,
            );
            let val = if opc != 0 {
                st.load(if opc == 1 { 8 } else { 4 }, opc == 2, 64, a)
            } else {
                expr_zx(st.load(4, false, 32, a))
            };
            st.set(rt, 64, val, false);
        }
        return;
    }
    if (w & 0x3A00_0000) == 0x2800_0000 {
        let mode = bits(w, 23, 2);
        let load = bits(w, 22, 1) != 0;
        let v = bits(w, 26, 1) != 0;
        let opc = bits(w, 30, 2);
        let scale = 2 + if !v { bits(w, 31, 1) } else { opc };
        let base = st.get(rn, 64, true);
        let off = (sext(bits(w, 15, 7) as u64, 7) << scale) as u64;
        let new = expr_binop(BinOp::Add, 64, base.clone(), expr_c(off, 64));
        let addr = if mode == 1 { base } else { new.clone() };
        let rt2 = bits(w, 10, 5);
        if load && !v {
            let sz = if opc != 0 { 64 } else { 32 };
            st.kill(rt, sz, false);
            st.kill(rt2, sz, false);
        } else if !load && !v && opc != 1 {
            let n = (1u8) << scale;
            let a = st.get(rt, 8 * n, false);
            let b = st.get(rt2, 8 * n, false);
            st.store(addr.clone(), n, a);
            st.store(expr_binop(BinOp::Add, 64, addr, expr_c(n as u64, 64)), n, b);
        } else if !load {
            st.clobber();
        }
        if mode == 1 || mode == 3 {
            st.set(rn, 64, new, true);
        }
        return;
    }
    if matches!(
        w & 0x3B20_0C00,
        0x3800_0000 | 0x3800_0400 | 0x3800_0C00 | 0x3820_0800
    ) || (w & 0x3B00_0000) == 0x3900_0000
    {
        let size = bits(w, 30, 2);
        let v = bits(w, 26, 1) != 0;
        let opc = bits(w, 22, 2);
        if v {
            let scale = size | (bits(w, 23, 1) << 2);
            let Some((_, _, new)) = addr_imm(st, w, scale) else {
                st.kill_all();
                return;
            };
            if (opc & 1) == 0 {
                st.clobber();
            }
            if let Some(nw) = new {
                st.set(rn, 64, nw, true);
            }
            return;
        }
        let Some((_, addr, new)) = addr_imm(st, w, size) else {
            st.kill_all();
            return;
        };
        let nbytes = (1u8) << size;
        if opc == 0 {
            let val = st.get(rt, if size == 3 { 64 } else { 32 }, false);
            st.store(addr, nbytes, val);
        } else if opc == 1 {
            let val = if size < 3 {
                expr_zx(st.load(nbytes, false, 32, addr))
            } else {
                st.load(8, false, 64, addr)
            };
            st.set(rt, 64, val, false);
        } else if size == 3 {
            // prfm
        } else if opc == 2 {
            let val = st.load(nbytes, true, 64, addr);
            st.set(rt, 64, val, false);
        } else if size < 2 {
            let val = st.load(nbytes, true, 32, addr);
            st.set(rt, 32, val, false);
        } else {
            st.kill_all();
            return;
        }
        if let Some(nw) = new {
            st.set(rn, 64, nw, true);
        }
        return;
    }
    if (w & 0xBE00_0000) == 0x0C00_0000 {
        if bits(w, 22, 1) == 0 {
            st.clobber();
        }
        if bits(w, 23, 1) != 0 {
            st.kill(rn, 64, true);
        }
        return;
    }
    let sz = if bits(w, 30, 2) == 3 { 64 } else { 32 };
    if (w & 0x3F00_0000) == 0x0800_0000 {
        st.kill(rt, sz, false);
        st.kill(bits(w, 16, 5), 32, false);
        st.kill(bits(w, 10, 5), sz, false);
        st.clobber();
        return;
    }
    if (w & 0x3B20_0C00) == 0x3820_0000 {
        st.kill(rt, sz, false);
        st.clobber();
        return;
    }
    st.kill_all();
}

fn step_dp_imm(st: &mut State, w: u32, pc: u64) {
    let sf = bits(w, 31, 1);
    let rd = bits(w, 0, 5);
    let rn = bits(w, 5, 5);
    let sz: u8 = if sf != 0 { 64 } else { 32 };
    let op = bits(w, 23, 3);
    match op {
        0 | 1 => {
            let imm = sext(((bits(w, 5, 19) << 2) | bits(w, 29, 2)) as u64, 21);
            let val = if sf != 0 {
                ((pc & !0xFFF) as i64).wrapping_add(imm << 12) as u64
            } else {
                (pc as i64).wrapping_add(imm) as u64
            };
            st.set(rd, 64, expr_c(val, 64), false);
        }
        2 => {
            let opc = bits(w, 30, 1);
            let s = bits(w, 29, 1) != 0;
            let imm_v = (bits(w, 10, 12) as u64) << if bits(w, 22, 1) != 0 { 12 } else { 0 };
            let imm = expr_c(imm_v, sz);
            let a = st.get(rn, sz, true);
            let r = expr_binop(if opc != 0 { BinOp::Sub } else { BinOp::Add }, sz, a.clone(), imm.clone());
            if s {
                st.flags = Some(Rc::new(if opc != 0 {
                    FlagsRec::Sub(sz, a, imm)
                } else {
                    FlagsRec::Add(sz, a, imm)
                }));
            }
            st.set(rd, sz, r, !s);
        }
        4 => {
            let opc = bits(w, 29, 2);
            let n_bit = bits(w, 22, 1);
            if sf == 0 && n_bit != 0 {
                st.kill_all();
                return;
            }
            let Ok((imm, _)) = decode_bit_masks(n_bit, bits(w, 10, 6), bits(w, 16, 6), sz as u32, true) else {
                st.kill_all();
                return;
            };
            let bop = match opc {
                0 | 3 => BinOp::And,
                1 => BinOp::Orr,
                _ => BinOp::Eor,
            };
            let r = expr_binop(bop, sz, st.get(rn, sz, false), expr_c(imm, sz));
            if opc == 3 {
                st.flags = Some(Rc::new(FlagsRec::Logic(sz, r.clone())));
            }
            st.set(rd, sz, r, opc != 3);
        }
        5 => {
            let opc = bits(w, 29, 2);
            let hw = bits(w, 21, 2);
            let imm = (bits(w, 5, 16) as u64) << (hw * 16);
            match opc {
                0 => st.set(rd, sz, expr_c(!imm, sz), false),
                2 => st.set(rd, sz, expr_c(imm, sz), false),
                3 => {
                    let old = st.get(rd, sz, false);
                    let val = if let ExprKind::C(ov) = old.as_ref() {
                        expr_c((ov & !(0xFFFFu64 << (hw * 16))) | imm, sz)
                    } else {
                        st.unknown()
                    };
                    st.set(rd, sz, val, false);
                }
                _ => st.kill_all(),
            }
        }
        6 => {
            let opc = bits(w, 29, 2);
            if opc == 1 {
                let d = st.get(rd, sz, false);
                let s = st.get(rn, sz, false);
                st.set(
                    rd,
                    sz,
                    expr_bfi(sz, bits(w, 16, 6) as u8, bits(w, 10, 6) as u8, d, s),
                    false,
                );
            } else if opc == 3 {
                st.kill(rd, sz, false);
            } else {
                let s = st.get(rn, sz, false);
                st.set(
                    rd,
                    sz,
                    expr_bfm(sz, opc == 0, bits(w, 16, 6) as u8, bits(w, 10, 6) as u8, s),
                    false,
                );
            }
        }
        _ => {
            if bits(w, 16, 5) == rn {
                let s = st.get(rn, sz, false);
                st.set(rd, sz, expr_shift(ShiftOp::Ror, sz, s, bits(w, 10, 6) as u8), false);
            } else {
                st.kill(rd, sz, false);
            }
        }
    }
}

fn step_dp_reg(st: &mut State, w: u32) {
    let sf = bits(w, 31, 1);
    let rd = bits(w, 0, 5);
    let rn = bits(w, 5, 5);
    let rm = bits(w, 16, 5);
    let sz: u8 = if sf != 0 { 64 } else { 32 };

    if (w & 0x1F00_0000) == 0x0A00_0000 {
        let opc = bits(w, 29, 2);
        let n_bit = bits(w, 21, 1);
        let b = expr_shift(
            SHIFT_OPS[bits(w, 22, 2) as usize],
            sz,
            st.get(rm, sz, false),
            bits(w, 10, 6) as u8,
        );
        let bop = match (n_bit, opc) {
            (0, 0 | 3) => BinOp::And,
            (0, 1) => BinOp::Orr,
            (0, 2) => BinOp::Eor,
            (_, 0 | 3) => BinOp::Bic,
            (_, 1) => BinOp::Orn,
            _ => BinOp::Eon,
        };
        let r = expr_binop(bop, sz, st.get(rn, sz, false), b);
        if opc == 3 {
            st.flags = Some(Rc::new(FlagsRec::Logic(sz, r.clone())));
        }
        st.set(rd, sz, r, false);
    } else if (w & 0x1F20_0000) == 0x0B00_0000 {
        let opc = bits(w, 30, 1);
        let s = bits(w, 29, 1) != 0;
        let typ = bits(w, 22, 2);
        if typ == 3 {
            st.kill_all();
            return;
        }
        let a = st.get(rn, sz, false);
        let b = expr_shift(
            SHIFT_OPS[typ as usize],
            sz,
            st.get(rm, sz, false),
            bits(w, 10, 6) as u8,
        );
        if s {
            st.flags = Some(Rc::new(if opc != 0 {
                FlagsRec::Sub(sz, a.clone(), b.clone())
            } else {
                FlagsRec::Add(sz, a.clone(), b.clone())
            }));
        }
        st.set(
            rd,
            sz,
            expr_binop(if opc != 0 { BinOp::Sub } else { BinOp::Add }, sz, a, b),
            false,
        );
    } else if (w & 0x1F20_0000) == 0x0B20_0000 {
        let opc = bits(w, 30, 1);
        let s = bits(w, 29, 1) != 0;
        let a = st.get(rn, sz, true);
        let b = expr_shift(
            ShiftOp::Lsl,
            sz,
            expr_extend(st.get(rm, 64, false), bits(w, 13, 3), sz),
            bits(w, 10, 3) as u8,
        );
        if s {
            st.flags = Some(Rc::new(if opc != 0 {
                FlagsRec::Sub(sz, a.clone(), b.clone())
            } else {
                FlagsRec::Add(sz, a.clone(), b.clone())
            }));
        }
        st.set(
            rd,
            sz,
            expr_binop(if opc != 0 { BinOp::Sub } else { BinOp::Add }, sz, a, b),
            !s,
        );
    } else if (w & 0x1FE0_0000) == 0x1A40_0000 && bits(w, 29, 1) != 0 {
        let b = if bits(w, 11, 1) != 0 {
            expr_c(rm as u64, sz)
        } else {
            st.get(rm, sz, false)
        };
        let a = st.get(rn, sz, false);
        st.flags = Some(Rc::new(FlagsRec::Ccmp {
            sz,
            a,
            b,
            add: bits(w, 30, 1) == 0,
            cond: bits(w, 12, 4) as u8,
            imm: bits(w, 0, 4) as u8,
            prev: st.flags.clone(),
        }));
    } else if (w & 0x1FE0_0000) == 0x1A00_0000 && (w & 0xFC00) != 0 {
        st.flags = None;
    } else if (w & 0x1FE0_0800) == 0x1A80_0000 && bits(w, 29, 1) == 0 {
        let x = st.get(rn, sz, false);
        let mut y = st.get(rm, sz, false);
        if bits(w, 10, 1) != 0 {
            y = if bits(w, 30, 1) == 0 {
                expr_binop(BinOp::Add, sz, y, expr_c(1, 64))
            } else {
                expr_binop(BinOp::Sub, sz, expr_c(0, 64), y)
            };
        } else if bits(w, 30, 1) != 0 {
            y = expr_binop(BinOp::Eor, sz, y, expr_c(mask(sz), 64));
        }
        let val = if x == y {
            x
        } else {
            let sel = match &st.flags {
                Some(f) => CselSel::Flags(f.clone()),
                None => CselSel::Unknown(st.unknown_id()),
            };
            Rc::new(ExprKind::Csel {
                sz,
                x,
                y,
                cond: bits(w, 12, 4) as u8,
                sel,
            })
        };
        st.set(rd, sz, val, false);
    } else {
        st.kill(rd, sz, false);
        if bits(w, 29, 1) != 0 {
            st.flags = None;
        }
    }
}

fn step_fp_simd(st: &mut State, w: u32) {
    if (w & 0x5F20_3C00) == 0x1E20_2000 || (w & 0x5F20_0C00) == 0x1E20_0400 {
        st.flags = None;
    } else if (w & 0x5F20_0000) == 0x1E00_0000 || (w & 0x5F20_FC00) == 0x1E20_0000 {
        if matches!(bits(w, 16, 3), 0 | 1 | 4 | 5 | 6) {
            st.kill(bits(w, 0, 5), if bits(w, 31, 1) != 0 { 64 } else { 32 }, false);
        }
    } else if (w & 0x9FE0_8400) == 0x0E00_0400 && matches!(bits(w, 11, 4), 5 | 7) {
        st.kill(bits(w, 0, 5), if bits(w, 30, 1) != 0 { 64 } else { 32 }, false);
    }
}

fn step(st: &mut State, w: u32, pc: u64) {
    let op0 = bits(w, 25, 4);
    if (op0 & 0b1110) == 0b1000 {
        step_dp_imm(st, w, pc);
    } else if (op0 & 0b0101) == 0b0100 {
        step_ldst(st, w, pc);
    } else if (op0 & 0b0111) == 0b0101 {
        step_dp_reg(st, w);
    } else if (op0 & 0b0111) == 0b0111 {
        step_fp_simd(st, w);
    } else if is_call(w) {
        st.call();
    } else if matches!(w & 0xFFFF_F01F, 0xD503_201F | 0xD503_301F) {
        // hints, barriers
    } else if (w & 0xFFF0_0000) == 0xD530_0000 {
        st.kill(bits(w, 0, 5), 64, false);
    } else if (w & 0xFFF0_0000) == 0xD510_0000 {
        st.flags = None;
    } else if (w & 0xFFF8_0000) == 0xD508_0000 {
        st.clobber();
    } else {
        st.kill_all();
    }
}

fn edge(st: &mut State, w: u32, taken: bool) {
    if (w & 0xFF00_0010) == 0x5400_0000 {
        let cond = bits(w, 0, 4) as u8;
        if cond < 14
            && let Some(f) = &st.flags
        {
            st.conds.push(CondRec::Flags {
                f: f.clone(),
                cond,
                holds: taken,
            });
        }
    } else if (w & 0x7E00_0000) == 0x3400_0000 {
        let sz = if bits(w, 31, 1) != 0 { 64 } else { 32 };
        let x = st.get(bits(w, 0, 5), sz, false);
        st.conds.push(CondRec::Zero {
            sz,
            x,
            holds: taken != (bits(w, 24, 1) != 0),
        });
    } else if (w & 0x7E00_0000) == 0x3600_0000 {
        let bit = ((bits(w, 31, 1) << 5) | bits(w, 19, 5)) as u8;
        let x = st.get(bits(w, 0, 5), 64, false);
        st.conds.push(CondRec::Bit {
            x,
            bit,
            holds: taken == (bits(w, 24, 1) != 0),
        });
    }
}

// ---------------------------------------------------------------- facts

#[derive(Debug, Clone, PartialEq, Eq)]
enum Fact {
    Expr(Expr),
    Set(Vec<u64>), // sorted unique, len <= MAX_SET
    Z,
}

type FactMap = BTreeMap<u8, Fact>;

fn init_state(st: &mut State, facts: &FactMap) {
    for (&r, v) in facts {
        st.regs[r as usize] = match v {
            Fact::Z => Rc::new(ExprKind::Zx(Rc::new(ExprKind::Lo(Rc::new(ExprKind::R(r)))))),
            Fact::Set(vals) => Rc::new(ExprKind::OneOf(r, vals.clone())),
            Fact::Expr(e) => e.clone(),
        };
    }
}

#[derive(Debug)]
struct Exhausted;

#[inline]
fn spend(budget: &mut i64, n: i64) -> Result<(), Exhausted> {
    *budget -= n;
    if *budget < 0 { Err(Exhausted) } else { Ok(()) }
}

fn run_path(
    module: &Module,
    path: &[(u64, u64, Option<bool>)],
    rn: u32,
    facts: Option<&FactMap>,
    budget: Option<&mut i64>,
) -> Result<(State, Expr), Exhausted> {
    if let Some(b) = budget {
        let steps: i64 = path.iter().map(|&(s, l, _)| ((l - s) >> 2) as i64).sum::<i64>() + 1;
        spend(b, steps)?;
    }
    let mut st = State::new();
    if let Some(f) = facts {
        init_state(&mut st, f);
    }
    let last_idx = path.len() - 1;
    for &(start, last, taken) in &path[..last_idx] {
        let mut a = start;
        while a < last {
            step(&mut st, module.word(a), a);
            a += 4;
        }
        let w = module.word(last);
        if let Some(t) = taken {
            edge(&mut st, w, t);
        } else if branch_target(w, last).is_none() && !is_br(w) {
            step(&mut st, w, last);
        }
    }
    let (start, last, _) = path[last_idx];
    let mut a = start;
    while a < last {
        step(&mut st, module.word(a), a);
        a += 4;
    }
    let target = st.get(rn, 64, false);
    Ok((st, target))
}

// ---------------------------------------------------------------- control flow

#[inline]
fn branch_target(w: u32, pc: u64) -> Option<u64> {
    if (w & 0xFC00_0000) == 0x1400_0000 {
        return Some((pc as i64).wrapping_add(sext((w & 0x03FF_FFFF) as u64, 26) * 4) as u64);
    }
    if (w & 0xFF00_0010) == 0x5400_0000 || (w & 0x7E00_0000) == 0x3400_0000 {
        return Some((pc as i64).wrapping_add(sext(bits(w, 5, 19) as u64, 19) * 4) as u64);
    }
    if (w & 0x7E00_0000) == 0x3600_0000 {
        return Some((pc as i64).wrapping_add(sext(bits(w, 5, 14) as u64, 14) * 4) as u64);
    }
    None
}

#[inline]
fn no_fallthrough(w: u32) -> bool {
    (w & 0xFC00_0000) == 0x1400_0000
        || (w & 0xFF00_001E) == 0x5400_000E
        || ((w & 0xFE00_0000) == 0xD600_0000 && (w & 0x01E0_0000) != 0x0020_0000)
        || (w >> 16) == 0
        || matches!(w & 0xFFE0_001F, 0xD420_0000 | 0xD440_0000)
}

#[inline]
fn ends_block(w: u32) -> bool {
    no_fallthrough(w) || (w & 0xFF00_0010) == 0x5400_0000 || (w & 0x7C00_0000) == 0x3400_0000
}

#[inline]
fn is_br(w: u32) -> bool {
    (w & 0xFFFF_FC1F) == 0xD61F_0000
}

#[inline]
fn is_call(w: u32) -> bool {
    (w & 0xFC00_0000) == 0x9400_0000 || (w & 0xFFFF_FC1F) == 0xD63F_0000
}

fn branch_index(module: &Module) -> &(Vec<u64>, Vec<u64>) {
    module.branch_index.get_or_init(|| {
        let mut pairs: Vec<(u64, u64)> = Vec::new();
        for (i, &w) in module.words.iter().enumerate() {
            let pc = module.lo + 4 * i as u64;
            if let Some(dst) = branch_target(w, pc) {
                pairs.push((dst, pc));
            }
        }
        pairs.sort_by_key(|&(dst, _)| dst);
        let mut dsts = Vec::with_capacity(pairs.len());
        let mut srcs = Vec::with_capacity(pairs.len());
        for (d, s) in pairs {
            dsts.push(d);
            srcs.push(s);
        }
        (dsts, srcs)
    })
}

fn branch_sources(module: &Module, entry: u64, end: u64) -> HashMap<u64, Vec<u64>> {
    let (dst, src) = branch_index(module);
    let i = dst.partition_point(|&d| d < entry);
    let j = dst.partition_point(|&d| d < end);
    let mut out: HashMap<u64, Vec<u64>> = HashMap::new();
    for k in i..j {
        out.entry(dst[k]).or_default().push(src[k]);
    }
    out
}

struct Cfg<'a> {
    module: &'a Module,
    pads: &'a HashMap<u64, Vec<(u64, u64)>>,
    leaders: Vec<u64>,
    stops: Vec<u64>,
    unknown: HashSet<u64>,
    everywhere: Vec<u64>,
    preds: HashMap<u64, Vec<(u64, Option<bool>)>>,
}

impl<'a> Cfg<'a> {
    fn new(
        module: &'a Module,
        entry: u64,
        end: u64,
        tables: &HashMap<u64, Option<BTreeSet<u64>>>,
        pads: &'a HashMap<u64, Vec<(u64, u64)>>,
    ) -> Self {
        let labels = branch_sources(module, entry, end);
        let mut leader_set: BTreeSet<u64> = BTreeSet::new();
        leader_set.insert(entry);
        for &k in labels.keys() {
            leader_set.insert(k);
        }
        for &k in pads.keys() {
            leader_set.insert(k);
        }
        for ts in tables.values().flatten() {
            for &t in ts {
                if t >= entry && t < end {
                    leader_set.insert(t);
                }
            }
        }
        let lo_idx = ((entry - module.lo) >> 2) as usize;
        let hi_idx = ((end - module.lo) >> 2) as usize;
        for (i, &w) in module.words[lo_idx..hi_idx].iter().enumerate() {
            if ends_block(w) {
                let after = entry + 4 * (i as u64 + 1);
                if after < end {
                    leader_set.insert(after);
                }
            }
        }
        let leaders: Vec<u64> = leader_set.into_iter().collect();
        let mut stops = Vec::with_capacity(leaders.len());
        for w in leaders.windows(2) {
            stops.push(w[1]);
        }
        stops.push(end);

        let mut unknown: HashSet<u64> = HashSet::new();
        unknown.insert(entry);
        for (&t, srcs) in &labels {
            if srcs.iter().any(|&a| a < entry || a >= end) {
                unknown.insert(t);
            }
        }

        let everywhere: Vec<u64> = tables
            .iter()
            .filter_map(|(&br, ts)| if ts.is_none() { Some(br) } else { None })
            .collect();

        let mut preds: HashMap<u64, Vec<(u64, Option<bool>)>> =
            leaders.iter().map(|&b| (b, Vec::new())).collect();
        for (&_b, &stop) in leaders.iter().zip(stops.iter()) {
            let last = stop - 4;
            let w = module.word(last);
            let t = branch_target(w, last);
            let cond = ((w & 0xFF00_0010) == 0x5400_0000 && (w & 0xE) != 0xE)
                || (w & 0x7C00_0000) == 0x3400_0000;
            if let Some(tgt) = t
                && tgt >= entry
                && tgt < end
                && let Some(p) = preds.get_mut(&tgt)
            {
                p.push((last, if cond && tgt != stop { Some(true) } else { None }));
            }
            if !no_fallthrough(w)
                && stop < end
                && t != Some(stop)
                && let Some(p) = preds.get_mut(&stop)
            {
                p.push((last, if cond { Some(false) } else { None }));
            }
        }
        for (&br, ts) in tables {
            if let Some(targets) = ts {
                for &t in targets {
                    if t >= entry
                        && t < end
                        && let Some(p) = preds.get_mut(&t)
                    {
                        p.push((br, None));
                    }
                }
            }
        }

        Cfg {
            module,
            pads,
            leaders,
            stops,
            unknown,
            everywhere,
            preds,
        }
    }

    fn block(&self, a: u64) -> u64 {
        let idx = self.leaders.partition_point(|&l| l <= a);
        self.leaders[idx - 1]
    }

    fn path_preds(&self, b: u64) -> Option<Vec<(u64, u64, Option<bool>)>> {
        if self.unknown.contains(&b) || self.pads.contains_key(&b) {
            return None;
        }
        let ps = self.preds.get(&b)?;
        if ps.is_empty() {
            return None;
        }
        Some(
            ps.iter()
                .map(|&(src, taken)| (self.block(src), src, taken))
                .collect(),
        )
    }
}

fn clean(e: &Expr, depth: u32) -> bool {
    match e.as_ref() {
        ExprKind::C(_) | ExprKind::V(_, _) | ExprKind::Vw(_, _) => true,
        ExprKind::R(_) | ExprKind::U(_) | ExprKind::Ld { .. } | ExprKind::OneOf(_, _) => false,
        _ if depth == 0 => false,
        ExprKind::Lo(a) | ExprKind::Zx(a) | ExprKind::Sx(a) | ExprKind::Shift(_, _, a, _)
        | ExprKind::Xt { x: a, .. } | ExprKind::Bfm { x: a, .. } => clean(a, depth - 1),
        ExprKind::Bin(_, _, a, b) | ExprKind::Bfi { dst: a, src: b, .. } => {
            clean(a, depth - 1) && clean(b, depth - 1)
        }
        ExprKind::Csel { x, y, sel, .. } => {
            clean(x, depth - 1)
                && clean(y, depth - 1)
                && match sel {
                    CselSel::Unknown(_) => false,
                    CselSel::Flags(f) => clean_flags(f, depth - 1),
                }
        }
    }
}

fn clean_flags(f: &FlagsRec, depth: u32) -> bool {
    if depth == 0 {
        return false;
    }
    match f {
        FlagsRec::Sub(_, a, b) | FlagsRec::Add(_, a, b) => {
            clean(a, depth - 1) && clean(b, depth - 1)
        }
        FlagsRec::Logic(_, a) => clean(a, depth - 1),
        FlagsRec::Ccmp { a, b, prev, .. } => {
            clean(a, depth - 1)
                && clean(b, depth - 1)
                && prev.as_ref().is_none_or(|p| clean_flags(p, depth - 1))
        }
    }
}

fn mentions_name(e: &Expr, a: u64) -> bool {
    match e.as_ref() {
        ExprKind::V(pc, _) | ExprKind::Vw(pc, _) => *pc == a,
        ExprKind::C(_) | ExprKind::R(_) | ExprKind::U(_) | ExprKind::OneOf(_, _) => false,
        ExprKind::Lo(x)
        | ExprKind::Zx(x)
        | ExprKind::Sx(x)
        | ExprKind::Shift(_, _, x, _)
        | ExprKind::Xt { x, .. }
        | ExprKind::Bfm { x, .. }
        | ExprKind::Ld { addr: x, .. } => mentions_name(x, a),
        ExprKind::Bin(_, _, x, y) | ExprKind::Bfi { dst: x, src: y, .. } => {
            mentions_name(x, a) || mentions_name(y, a)
        }
        ExprKind::Csel { x, y, sel, .. } => {
            mentions_name(x, a)
                || mentions_name(y, a)
                || match sel {
                    CselSel::Unknown(_) => false,
                    CselSel::Flags(f) => mentions_name_flags(f, a),
                }
        }
    }
}

fn mentions_name_flags(f: &FlagsRec, a: u64) -> bool {
    match f {
        FlagsRec::Sub(_, x, y) | FlagsRec::Add(_, x, y) => {
            mentions_name(x, a) || mentions_name(y, a)
        }
        FlagsRec::Logic(_, x) => mentions_name(x, a),
        FlagsRec::Ccmp { a: x, b: y, prev, .. } => {
            mentions_name(x, a)
                || mentions_name(y, a)
                || prev.as_ref().is_some_and(|p| mentions_name_flags(p, a))
        }
    }
}

fn facts_of(st: &State) -> FactMap {
    let mut out = FactMap::new();
    for (r, e) in st.regs[..31].iter().enumerate() {
        let r = r as u8;
        if clean(e, 8) {
            out.insert(r, Fact::Expr(e.clone()));
        } else if let ExprKind::OneOf(_, vals) = e.as_ref() {
            out.insert(r, Fact::Set(vals.clone()));
        } else if matches!(e.as_ref(), ExprKind::Zx(_)) {
            out.insert(r, Fact::Z);
        }
    }
    out
}

fn fact_values(v: &Fact) -> Option<Vec<u64>> {
    match v {
        Fact::Expr(e) => match e.as_ref() {
            ExprKind::C(c) => Some(vec![*c]),
            _ => None,
        },
        Fact::Set(vals) => Some(vals.clone()),
        Fact::Z => None,
    }
}

fn fact_zext(v: &Fact) -> bool {
    match v {
        Fact::Z => true,
        Fact::Expr(e) => match e.as_ref() {
            ExprKind::Zx(_) => true,
            ExprKind::C(c) => *c <= M32,
            _ => false,
        },
        Fact::Set(vals) => vals.last().copied().unwrap_or(0) <= M32,
    }
}

fn meet(a: Option<FactMap>, b: Option<&FactMap>) -> Option<FactMap> {
    let Some(bv) = b else {
        return a;
    };
    let Some(av) = a else {
        return Some(bv.clone());
    };
    let mut out = FactMap::new();
    for (&r, v) in &av {
        let Some(u) = bv.get(&r) else {
            continue;
        };
        if u == v {
            out.insert(r, v.clone());
            continue;
        }
        if !matches!(u, Fact::Z) && !matches!(v, Fact::Z)
            && let (Some(mut s1), Some(s2)) = (fact_values(u), fact_values(v))
        {
            s1.extend_from_slice(&s2);
            s1.sort_unstable();
            s1.dedup();
            if s1.len() <= MAX_SET {
                out.insert(r, Fact::Set(s1));
                continue;
            }
        }
        if fact_zext(u) && fact_zext(v) {
            out.insert(r, Fact::Z);
        }
    }
    Some(out)
}

fn compute_facts(cfg: &Cfg, budget: &mut i64) -> Result<Option<HashMap<u64, FactMap>>, Exhausted> {
    let module = cfg.module;
    let mut out: HashMap<u64, FactMap> = HashMap::new();
    let mut ins: HashMap<u64, FactMap> = HashMap::new();
    let mut calls: HashMap<u64, FactMap> = HashMap::new();
    let mut names: HashSet<u64> = HashSet::new();

    for _ in 0..64 {
        spend(budget, cfg.leaders.len() as i64)?;
        let mut changed = false;
        let mut anywhere: Option<FactMap> = None;
        for &br in &cfg.everywhere {
            anywhere = meet(anywhere, out.get(&br));
        }
        for (&b, &stop) in cfg.leaders.iter().zip(cfg.stops.iter()) {
            let d = if cfg.unknown.contains(&b) {
                FactMap::new()
            } else {
                let mut acc: Option<FactMap> = None;
                if let Some(ps) = cfg.preds.get(&b) {
                    for &(src, _) in ps {
                        acc = meet(acc, out.get(&src));
                    }
                }
                if let Some(ranges) = cfg.pads.get(&b) {
                    for &(lo_, hi_) in ranges {
                        for (&a, c) in &calls {
                            if a >= lo_ && a < hi_ {
                                acc = meet(acc, Some(c));
                            }
                        }
                    }
                }
                acc = meet(acc, anywhere.as_ref());
                match acc {
                    Some(m) => m,
                    None => continue,
                }
            };
            let last = stop - 4;
            if ins.get(&b) == Some(&d) && out.contains_key(&last) {
                continue;
            }
            ins.insert(b, d.clone());
            spend(budget, ((stop - b) >> 2) as i64)?;

            let mut st = State::new();
            init_state(&mut st, &d);
            let mut a = b;
            while a < stop {
                let w = module.word(a);
                if is_call(w) {
                    let c: FactMap = facts_of(&st)
                        .into_iter()
                        .filter(|&(r, _)| (19..30).contains(&r))
                        .collect();
                    if calls.get(&a) != Some(&c) {
                        calls.insert(a, c);
                        changed = true;
                    }
                }
                if a == last && (is_br(w) || branch_target(w, a).is_some()) {
                    break;
                }
                let before: [Expr; 31] = std::array::from_fn(|r| st.regs[r].clone());
                step(&mut st, w, a);
                for r in 0..31usize {
                    if !Rc::ptr_eq(&st.regs[r], &before[r]) {
                        let e = &st.regs[r];
                        if !matches!(e.as_ref(), ExprKind::OneOf(_, _)) && !clean(e, 8) {
                            st.regs[r] = if matches!(e.as_ref(), ExprKind::Zx(_)) {
                                Rc::new(ExprKind::Zx(Rc::new(ExprKind::Vw(a, r as u8))))
                            } else {
                                Rc::new(ExprKind::V(a, r as u8))
                            };
                            names.insert(a);
                        }
                    }
                }
                if names.contains(&a) {
                    for r in 0..31usize {
                        if Rc::ptr_eq(&st.regs[r], &before[r]) && mentions_name(&st.regs[r], a) {
                            st.regs[r] = st.unknown();
                        }
                    }
                }
                a += 4;
            }
            let out_d = facts_of(&st);
            if out.get(&last) != Some(&out_d) {
                out.insert(last, out_d);
                changed = true;
            }
        }
        if !changed {
            return Ok(Some(ins));
        }
    }
    Ok(None)
}

// ---------------------------------------------------------------- enumeration

struct UnknownVal;

fn eval_expr(module: &Module, e: &Expr, env: &[(Expr, u64)]) -> Result<u64, UnknownVal> {
    for (x, v) in env {
        if Rc::ptr_eq(e, x) {
            return Ok(*v);
        }
    }
    if let ExprKind::C(v) = e.as_ref() {
        return Ok(*v);
    }
    for (x, v) in env {
        if e == x {
            return Ok(*v);
        }
    }
    match e.as_ref() {
        ExprKind::Lo(a) => Ok(eval_expr(module, a, env)? & M32),
        ExprKind::Zx(a) => eval_expr(module, a, env),
        ExprKind::Sx(a) => Ok(sext(eval_expr(module, a, env)?, 32) as u64),
        ExprKind::Bin(op, sz, a, b) => {
            let av = eval_expr(module, a, env)?;
            let bv = eval_expr(module, b, env)?;
            Ok(eval_bin(*op, av, bv, *sz))
        }
        ExprKind::Shift(op, sz, a, n) => {
            let av = eval_expr(module, a, env)?;
            Ok(eval_sh(*op, av, *n, *sz))
        }
        ExprKind::Xt { bits: b, signed, sz, x } => {
            let v = eval_expr(module, x, env)? & ((1u64 << b) - 1);
            Ok((if *signed { sext(v, *b as u32) as u64 } else { v }) & mask(*sz))
        }
        ExprKind::Bfm { sz, signed, immr, imms, x } => {
            let v = eval_expr(module, x, env)?;
            Ok(eval_bfm(*sz, *signed, *immr, *imms, v))
        }
        ExprKind::Bfi { sz, immr, imms, dst, src } => {
            let d = eval_expr(module, dst, env)?;
            let s = eval_expr(module, src, env)?;
            Ok(eval_bfi(*sz, *immr, *imms, d, s))
        }
        ExprKind::Ld { size, signed, sz, addr, .. } => {
            let a = eval_expr(module, addr, env)?;
            if !module.in_const_mem(a, *size as u64) {
                return Err(UnknownVal);
            }
            Ok(module.read_int(a, *size as usize, *signed) & mask(*sz))
        }
        _ => Err(UnknownVal),
    }
}

#[inline]
fn holds(cond: u8, f: (u8, u8, u8, u8)) -> bool {
    let (n, z, c, v) = f;
    let r = match cond >> 1 {
        0 => z != 0,
        1 => c != 0,
        2 => n != 0,
        3 => v != 0,
        4 => c != 0 && z == 0,
        5 => n == v,
        6 => n == v && z == 0,
        _ => true,
    };
    r != ((cond & 1) != 0 && cond != 15)
}

#[inline]
fn compute_nzcv(kind: u8, sz: u8, x: u64, y: u64) -> (u8, u8, u8, u8) {
    let m = mask(sz);
    let top = sz - 1;
    match kind {
        0 => {
            // logic
            (((x >> top) & 1) as u8, u8::from(x == 0), 0, 0)
        }
        1 => {
            // add
            let r = x.wrapping_add(y) & m;
            let carry = if sz == 32 {
                (x & M32) + (y & M32) > M32
            } else {
                x.checked_add(y).is_none()
            };
            (
                ((r >> top) & 1) as u8,
                u8::from(r == 0),
                u8::from(carry),
                ((((!(x ^ y)) & (x ^ r)) >> top) & 1) as u8,
            )
        }
        _ => {
            // sub
            let r = x.wrapping_sub(y) & m;
            (
                ((r >> top) & 1) as u8,
                u8::from(r == 0),
                u8::from(x >= y),
                ((((x ^ y) & (x ^ r)) >> top) & 1) as u8,
            )
        }
    }
}

fn eval_flags(module: &Module, f: &FlagsRec, env: &[(Expr, u64)]) -> Vec<Option<(u8, u8, u8, u8)>> {
    match f {
        FlagsRec::Ccmp { sz, a, b, add, cond, imm, prev } => {
            let prev_opts = match prev {
                Some(p) => eval_flags(module, p, env),
                None => vec![None],
            };
            let mut compare = false;
            let mut fixed = false;
            for p in prev_opts {
                match p {
                    None => {
                        compare = true;
                        fixed = true;
                    }
                    Some(pf) => {
                        if holds(*cond, pf) {
                            compare = true;
                        } else {
                            fixed = true;
                        }
                    }
                }
            }
            let mut out = Vec::new();
            if fixed {
                out.push(Some((
                    (imm >> 3) & 1,
                    (imm >> 2) & 1,
                    (imm >> 1) & 1,
                    imm & 1,
                )));
            }
            if compare {
                let inner = if *add {
                    FlagsRec::Add(*sz, a.clone(), b.clone())
                } else {
                    FlagsRec::Sub(*sz, a.clone(), b.clone())
                };
                out.extend(eval_flags(module, &inner, env));
            }
            out
        }
        FlagsRec::Logic(sz, a) => match eval_expr(module, a, env) {
            Ok(v) => vec![Some(compute_nzcv(0, *sz, v, 0))],
            Err(UnknownVal) => vec![None],
        },
        FlagsRec::Add(sz, a, b) => match (eval_expr(module, a, env), eval_expr(module, b, env)) {
            (Ok(av), Ok(bv)) => vec![Some(compute_nzcv(1, *sz, av, bv))],
            _ => vec![None],
        },
        FlagsRec::Sub(sz, a, b) => match (eval_expr(module, a, env), eval_expr(module, b, env)) {
            (Ok(av), Ok(bv)) => vec![Some(compute_nzcv(2, *sz, av, bv))],
            _ => vec![None],
        },
    }
}

fn violated(module: &Module, rec: &CondRec, env: &[(Expr, u64)]) -> bool {
    match rec {
        CondRec::Flags { f, cond, holds: h } => {
            let opts = eval_flags(module, f, env);
            opts.iter().all(|o| o.is_some_and(|fv| holds(*cond, fv) != *h))
        }
        CondRec::Zero { sz, x, holds: h } => match eval_expr(module, x, env) {
            Ok(v) => ((v & mask(*sz)) == 0) != *h,
            Err(UnknownVal) => false,
        },
        CondRec::Bit { x, bit, holds: h } => match eval_expr(module, x, env) {
            Ok(v) => (((v >> *bit) & 1) != 0) != *h,
            Err(UnknownVal) => false,
        },
    }
}

fn swap_cond(c: u8) -> Option<u8> {
    match c {
        HS => Some(LS),
        LS => Some(HS),
        HI => Some(LO),
        LO => Some(HI),
        10 => Some(13),
        13 => Some(10),
        11 => Some(12),
        12 => Some(11),
        0 => Some(0),
        1 => Some(1),
        _ => None,
    }
}

#[derive(Debug, Clone)]
enum Domain {
    Range(u64), // 0..n
    List(Vec<u64>),
}

impl Domain {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Domain::Range(n) => *n as usize,
            Domain::List(v) => v.len(),
        }
    }

    #[inline]
    fn get(&self, i: usize) -> u64 {
        match self {
            Domain::Range(_) => i as u64,
            Domain::List(v) => v[i],
        }
    }

    fn to_vec(&self) -> Vec<u64> {
        match self {
            Domain::Range(n) => (0..*n).collect(),
            Domain::List(v) => v.clone(),
        }
    }
}

fn bounds(st: &State) -> Vec<(Expr, Domain)> {
    let mut out = Vec::new();
    for rec in &st.conds {
        match rec {
            CondRec::Zero { x, holds: h, .. } => {
                if *h {
                    out.push((x.clone(), Domain::List(vec![0])));
                }
            }
            CondRec::Flags { f, cond, holds: h } => {
                let (mut a, mut b) = match f.as_ref() {
                    FlagsRec::Ccmp { a, b, add, imm, .. } => {
                        let fixed = ((imm >> 3) & 1, (imm >> 2) & 1, (imm >> 1) & 1, imm & 1);
                        if *add || holds(*cond, fixed) == *h {
                            continue;
                        }
                        (a.clone(), b.clone())
                    }
                    FlagsRec::Sub(_, a, b) => (a.clone(), b.clone()),
                    _ => continue,
                };
                let mut c = Some(if *h { *cond } else { *cond ^ 1 });
                if matches!(a.as_ref(), ExprKind::C(_)) && !matches!(b.as_ref(), ExprKind::C(_)) {
                    std::mem::swap(&mut a, &mut b);
                    c = c.and_then(swap_cond);
                }
                let ExprKind::C(n) = b.as_ref() else {
                    continue;
                };
                if matches!(a.as_ref(), ExprKind::C(_)) {
                    continue;
                }
                let dom = match c {
                    Some(LS) if *n < MAX_COUNT as u64 => Some(Domain::Range(*n + 1)),
                    Some(LO) if *n > 0 && *n <= MAX_COUNT as u64 => Some(Domain::Range(*n)),
                    Some(0) => Some(Domain::List(vec![*n])),
                    _ => None,
                };
                if let Some(d) = dom {
                    let key = if matches!(a.as_ref(), ExprKind::Zx(_) | ExprKind::Sx(_)) {
                        expr_lo(a)
                    } else {
                        a
                    };
                    out.push((key, d));
                }
            }
            CondRec::Bit { .. } => {}
        }
    }
    out
}

fn collect_subexprs(e: &Expr, out: &mut Vec<Expr>) {
    match e.as_ref() {
        ExprKind::C(_) | ExprKind::R(_) | ExprKind::U(_) | ExprKind::V(_, _) | ExprKind::Vw(_, _) => {
            return;
        }
        ExprKind::OneOf(_, _) => {
            out.push(e.clone());
            return;
        }
        _ => {}
    }
    out.push(e.clone());
    match e.as_ref() {
        ExprKind::Lo(a)
        | ExprKind::Zx(a)
        | ExprKind::Sx(a)
        | ExprKind::Shift(_, _, a, _)
        | ExprKind::Xt { x: a, .. }
        | ExprKind::Bfm { x: a, .. }
        | ExprKind::Ld { addr: a, .. } => collect_subexprs(a, out),
        ExprKind::Bin(_, _, a, b) | ExprKind::Bfi { dst: a, src: b, .. } => {
            collect_subexprs(a, out);
            collect_subexprs(b, out);
        }
        ExprKind::Csel { x, y, sel, .. } => {
            collect_subexprs(x, out);
            collect_subexprs(y, out);
            if let CselSel::Flags(f) = sel {
                collect_subexprs_flags(f, out);
            }
        }
        _ => {}
    }
}

fn collect_subexprs_flags(f: &FlagsRec, out: &mut Vec<Expr>) {
    match f {
        FlagsRec::Sub(_, a, b) | FlagsRec::Add(_, a, b) => {
            collect_subexprs(a, out);
            collect_subexprs(b, out);
        }
        FlagsRec::Logic(_, a) => collect_subexprs(a, out),
        FlagsRec::Ccmp { a, b, prev, .. } => {
            collect_subexprs(a, out);
            collect_subexprs(b, out);
            if let Some(p) = prev {
                collect_subexprs_flags(p, out);
            }
        }
    }
}

fn collect_indices(e: &Expr, out: &mut Vec<Expr>) {
    if let ExprKind::Ld { addr, .. } = e.as_ref() {
        collect_subexprs(addr, out);
    }
    match e.as_ref() {
        ExprKind::C(_) | ExprKind::R(_) | ExprKind::U(_) | ExprKind::V(_, _) | ExprKind::Vw(_, _) => {}
        ExprKind::Lo(a)
        | ExprKind::Zx(a)
        | ExprKind::Sx(a)
        | ExprKind::Shift(_, _, a, _)
        | ExprKind::Xt { x: a, .. }
        | ExprKind::Bfm { x: a, .. }
        | ExprKind::Ld { addr: a, .. } => collect_indices(a, out),
        ExprKind::Bin(_, _, a, b) | ExprKind::Bfi { dst: a, src: b, .. } => {
            collect_indices(a, out);
            collect_indices(b, out);
        }
        ExprKind::Csel { x, y, sel, .. } => {
            collect_indices(x, out);
            collect_indices(y, out);
            if let CselSel::Flags(f) = sel {
                collect_indices_flags(f, out);
            }
        }
        ExprKind::OneOf(_, _) => {}
    }
}

fn collect_indices_flags(f: &FlagsRec, out: &mut Vec<Expr>) {
    match f {
        FlagsRec::Sub(_, a, b) | FlagsRec::Add(_, a, b) => {
            collect_indices(a, out);
            collect_indices(b, out);
        }
        FlagsRec::Logic(_, a) => collect_indices(a, out),
        FlagsRec::Ccmp { a, b, prev, .. } => {
            collect_indices(a, out);
            collect_indices(b, out);
            if let Some(p) = prev {
                collect_indices_flags(p, out);
            }
        }
    }
}

fn expr_domain(e: &Expr) -> Option<Domain> {
    match e.as_ref() {
        ExprKind::Bin(BinOp::And, _, _, b) => {
            if let ExprKind::C(m) = b.as_ref()
                && m.count_ones() <= 10
            {
                let mut out = Vec::new();
                let mut x = 0u64;
                loop {
                    out.push(x);
                    x = x.wrapping_sub(*m) & *m;
                    if x == 0 {
                        return Some(Domain::List(out));
                    }
                }
            }
            None
        }
        ExprKind::Bfm { sz, signed: false, immr, imms, .. } => {
            if immr <= imms && *imms < *immr + 10 {
                return Some(Domain::Range(1u64 << (*imms - *immr + 1)));
            }
            if imms < immr && *imms < 8 {
                let count = 1u64 << (*imms + 1);
                let m = mask(*sz);
                let sh = (*sz - *immr) as u32;
                let vals = (0..count).map(|v| v.wrapping_shl(sh) & m).collect();
                return Some(Domain::List(vals));
            }
            None
        }
        ExprKind::Bin(op @ (BinOp::Orr | BinOp::Add | BinOp::Eor), sz, a, b) => {
            let da = match a.as_ref() {
                ExprKind::C(v) => Domain::List(vec![*v]),
                _ => expr_domain(a)?,
            };
            let db = match b.as_ref() {
                ExprKind::C(v) => Domain::List(vec![*v]),
                _ => expr_domain(b)?,
            };
            if da.len() * db.len() > 256 {
                return None;
            }
            let mut vals: Vec<u64> = Vec::with_capacity(da.len() * db.len());
            for x in da.to_vec() {
                for y in db.to_vec() {
                    vals.push(eval_bin(*op, x, y, *sz));
                }
            }
            vals.sort_unstable();
            vals.dedup();
            Some(Domain::List(vals))
        }
        ExprKind::Shift(ShiftOp::Lsr, sz, _, n) if *n > *sz - 10 => {
            Some(Domain::Range(1u64 << (*sz - *n)))
        }
        ExprKind::Xt { signed: false, .. } => Some(Domain::Range(256)),
        ExprKind::Ld { size: 1, signed: false, .. } => Some(Domain::Range(256)),
        ExprKind::Csel { x, y, .. } => {
            let da = match x.as_ref() {
                ExprKind::C(v) => Domain::List(vec![*v]),
                _ => expr_domain(x)?,
            };
            let db = match y.as_ref() {
                ExprKind::C(v) => Domain::List(vec![*v]),
                _ => expr_domain(y)?,
            };
            if da.len() + db.len() > 256 {
                return None;
            }
            let mut vals = da.to_vec();
            vals.extend(db.to_vec());
            vals.sort_unstable();
            vals.dedup();
            Some(Domain::List(vals))
        }
        ExprKind::Zx(inner) => expr_domain(inner),
        ExprKind::Lo(inner) => {
            let d = expr_domain(inner)?;
            let mut vals: Vec<u64> = d.to_vec().into_iter().map(|v| v & M32).collect();
            vals.sort_unstable();
            vals.dedup();
            Some(Domain::List(vals))
        }
        ExprKind::Shift(ShiftOp::Lsl, sz, inner, n) => {
            let d = expr_domain(inner)?;
            let m = mask(*sz);
            let mut vals: Vec<u64> = d
                .to_vec()
                .into_iter()
                .map(|v| v.wrapping_shl(*n as u32) & m)
                .collect();
            vals.sort_unstable();
            vals.dedup();
            Some(Domain::List(vals))
        }
        ExprKind::OneOf(_, vals) => Some(Domain::List(vals.clone())),
        ExprKind::Bfi { sz, immr, imms, dst, .. } => {
            let dom = match dst.as_ref() {
                ExprKind::C(v) => Domain::List(vec![*v]),
                _ => expr_domain(dst)?,
            };
            let (width, at) = if imms >= immr {
                (*imms - *immr + 1, *immr)
            } else {
                (*imms + 1, 0)
            };
            if width > 4 || (dom.len() << width) > 256 {
                return None;
            }
            let mut vals = Vec::new();
            for d in dom.to_vec() {
                for i in 0..(1u64 << width) {
                    vals.push(eval_bfi(*sz, *immr, *imms, d, i << at));
                }
            }
            vals.sort_unstable();
            vals.dedup();
            Some(Domain::List(vals))
        }
        _ => None,
    }
}

fn try_combo(
    module: &Module,
    t: &Expr,
    st: &State,
    combo: &[&(Expr, Domain)],
    budget: &mut i64,
) -> Result<ComboOutcome, Exhausted> {
    let mut size = 1usize;
    for (_, d) in combo {
        size = size.saturating_mul(d.len());
        if size > MAX_COUNT {
            return Ok(ComboOutcome::NextCombo);
        }
    }
    let mut out = BTreeSet::new();
    let k = combo.len();
    let mut indices = vec![0usize; k];
    let mut env: Vec<(Expr, u64)> = Vec::with_capacity(k);

    'prod: loop {
        spend(budget, 1)?;
        env.clear();
        for j in 0..k {
            env.push((combo[j].0.clone(), combo[j].1.get(indices[j])));
        }
        if !st.conds.iter().any(|rec| violated(module, rec, &env)) {
            match eval_expr(module, t, &env) {
                Ok(val) => {
                    out.insert(val);
                }
                Err(UnknownVal) => {
                    if !out.is_empty() {
                        return Ok(ComboOutcome::AbortSolve);
                    }
                    return Ok(ComboOutcome::NextCombo);
                }
            }
        }
        // Increment mixed-radix odometer
        let mut pos = k;
        while pos > 0 {
            pos -= 1;
            indices[pos] += 1;
            if indices[pos] < combo[pos].1.len() {
                continue 'prod;
            }
            indices[pos] = 0;
        }
        break;
    }

    if !out.is_empty() {
        Ok(ComboOutcome::Solved(out))
    } else {
        Ok(ComboOutcome::NextCombo)
    }
}

enum ComboOutcome {
    Solved(BTreeSet<u64>),
    NextCombo,
    AbortSolve,
}

fn solve(
    module: &Module,
    t: &Expr,
    st: &State,
    masks: bool,
    budget: &mut i64,
) -> Result<Option<BTreeSet<u64>>, Exhausted> {
    if let Ok(v) = eval_expr(module, t, &[]) {
        let mut s = BTreeSet::new();
        s.insert(v);
        return Ok(Some(s));
    }
    let mut cands = bounds(st);
    if masks {
        let limit = cands
            .iter()
            .filter(|(_, d)| d.len() > 1)
            .map(|(_, d)| d.len())
            .min()
            .unwrap_or(MAX_COUNT);
        let mut subs = Vec::new();
        collect_indices(t, &mut subs);
        for e in subs {
            if let Some(d) = expr_domain(&e)
                && d.len() <= limit
            {
                cands.push((e, d));
            }
        }
    }
    cands.sort_by_key(|(_, d)| d.len());
    let mut seen: HashSet<Expr> = HashSet::new();
    let mut uniq: Vec<(Expr, Domain)> = Vec::new();
    for (e, d) in cands {
        if d.len() > 0 && seen.insert(e.clone()) {
            uniq.push((e, d));
        }
    }

    // k = 1
    for c0 in &uniq {
        match try_combo(module, t, st, &[c0], budget)? {
            ComboOutcome::Solved(s) => return Ok(Some(s)),
            ComboOutcome::AbortSolve => return Ok(None),
            ComboOutcome::NextCombo => {}
        }
    }
    let lim = uniq.len().min(MAX_CANDS);
    // k = 2
    for i in 0..lim {
        for j in (i + 1)..lim {
            match try_combo(module, t, st, &[&uniq[i], &uniq[j]], budget)? {
                ComboOutcome::Solved(s) => return Ok(Some(s)),
                ComboOutcome::AbortSolve => return Ok(None),
                ComboOutcome::NextCombo => {}
            }
        }
    }
    // k = 3
    for i in 0..lim {
        for j in (i + 1)..lim {
            for l in (j + 1)..lim {
                match try_combo(module, t, st, &[&uniq[i], &uniq[j], &uniq[l]], budget)? {
                    ComboOutcome::Solved(s) => return Ok(Some(s)),
                    ComboOutcome::AbortSolve => return Ok(None),
                    ComboOutcome::NextCombo => {}
                }
            }
        }
    }
    Ok(None)
}

// ---------------------------------------------------------------- exception landing pads

fn read_uleb(img: &[u8], mut o: usize) -> (u64, usize) {
    let mut v = 0u64;
    let mut sh = 0u32;
    loop {
        let b = img[o];
        o += 1;
        v |= ((b & 0x7F) as u64) << sh;
        sh += 7;
        if (b & 0x80) == 0 {
            return (v, o);
        }
    }
}

fn read_sleb(img: &[u8], o: usize) -> (i64, usize) {
    let (v, o2) = read_uleb(img, o);
    let n = 7 * (o2 - o) as u32;
    if n < 64 && ((v >> (n - 1)) & 1) != 0 {
        ((v as i64) - (1i64 << n), o2)
    } else {
        (v as i64, o2)
    }
}

fn read_enc(img: &[u8], o: usize, enc: u8) -> (i64, usize) {
    if enc == 0xFF {
        return (0, o);
    }
    let fmt = enc & 0x0F;
    let (mut v, o2): (i64, usize) = match fmt {
        0x01 => {
            let (u, o2) = read_uleb(img, o);
            (u as i64, o2)
        }
        0x09 => read_sleb(img, o),
        0x00 | 0x04 => (
            u64::from_le_bytes(img[o..o + 8].try_into().unwrap()) as i64,
            o + 8,
        ),
        0x02 => (
            u16::from_le_bytes(img[o..o + 2].try_into().unwrap()) as i64,
            o + 2,
        ),
        0x03 => (
            u32::from_le_bytes(img[o..o + 4].try_into().unwrap()) as i64,
            o + 4,
        ),
        0x0A => (
            i16::from_le_bytes(img[o..o + 2].try_into().unwrap()) as i64,
            o + 2,
        ),
        0x0B => (
            i32::from_le_bytes(img[o..o + 4].try_into().unwrap()) as i64,
            o + 4,
        ),
        0x0C => (
            i64::from_le_bytes(img[o..o + 8].try_into().unwrap()),
            o + 8,
        ),
        _ => (0, o),
    };
    if (enc & 0x70) == 0x10 {
        v += o as i64;
    }
    (v, o2)
}

fn parse_lsda(
    img: &[u8],
    o: usize,
    func: i64,
    base: u64,
    pads: &mut HashMap<u64, Vec<(u64, u64)>>,
) {
    let lp_enc = img[o];
    let (mut lpstart, mut o) = read_enc(img, o + 1, lp_enc);
    if lp_enc == 0xFF {
        lpstart = func;
    }
    let tt_enc = img[o];
    o += 1;
    if tt_enc != 0xFF {
        let (_, o2) = read_uleb(img, o);
        o = o2;
    }
    let cs_enc = img[o];
    let (n, mut o) = read_uleb(img, o + 1);
    let stop = o + n as usize;
    while o < stop {
        let (s, o2) = read_enc(img, o, cs_enc & 0x0F);
        let (ln, o3) = read_enc(img, o2, cs_enc & 0x0F);
        let (lp, o4) = read_enc(img, o3, cs_enc & 0x0F);
        let (_, o5) = read_uleb(img, o4);
        o = o5;
        if lp != 0 {
            let pad = (base as i64 + lpstart + lp) as u64;
            let cs_lo = (base as i64 + func + s) as u64;
            let cs_hi = (base as i64 + func + s + ln) as u64;
            pads.entry(pad).or_default().push((cs_lo, cs_hi));
        }
    }
}

pub fn landing_pads(module: &Module) -> &HashMap<u64, Vec<(u64, u64)>> {
    module.landing_pads.get_or_init(|| {
        let img = &module.image;
        let hdr = module.nso.eh_start;
        let mut pads: HashMap<u64, Vec<(u64, u64)>> = HashMap::new();
        if hdr != 0 && hdr + 4 < img.len() {
            let (o_i64, _) = read_enc(img, hdr + 4, img[hdr + 1]);
            let mut o = o_i64 as usize;
            let mut cies: HashMap<usize, (u8, Option<u8>)> = HashMap::new();
            while o + 8 <= img.len() {
                let length = u32::from_le_bytes(img[o..o + 4].try_into().unwrap());
                if length == 0 || length == 0xFFFF_FFFF {
                    break;
                }
                let nxt = o + 4 + length as usize;
                let cid = u32::from_le_bytes(img[o + 4..o + 8].try_into().unwrap());
                if cid == 0 {
                    let mut p = o + 9;
                    let aug_end = img[p..].iter().position(|&b| b == 0).unwrap_or(0) + p;
                    let aug = &img[p..aug_end];
                    p = aug_end + 1;
                    let (_, p2) = read_uleb(img, p);
                    let (_, p3) = read_sleb(img, p2);
                    p = if img[o + 8] == 1 {
                        p3 + 1
                    } else {
                        read_uleb(img, p3).1
                    };
                    let mut r_enc = 0u8;
                    let mut l_enc: Option<u8> = None;
                    if aug.first() == Some(&b'z') {
                        let (_, mut q) = read_uleb(img, p);
                        for &ch in &aug[1..] {
                            match ch {
                                b'P' => {
                                    let (_, q2) = read_enc(img, q + 1, img[q]);
                                    q = q2;
                                }
                                b'L' => {
                                    l_enc = Some(img[q]);
                                    q += 1;
                                }
                                b'R' => {
                                    r_enc = img[q];
                                    q += 1;
                                }
                                _ => {}
                            }
                        }
                    }
                    cies.insert(o, (r_enc, l_enc));
                } else if o + 4 >= cid as usize
                    && let Some(&(r_enc, Some(l_enc))) = cies.get(&(o + 4 - cid as usize))
                {
                    let (start, p1) = read_enc(img, o + 8, r_enc);
                    let (_, p2) = read_enc(img, p1, r_enc & 0x0F);
                    let (_, p3) = read_uleb(img, p2);
                    let (lsda, _) = read_enc(img, p3, l_enc);
                    if lsda != 0 {
                        parse_lsda(img, lsda as usize, start, module.base, &mut pads);
                    }
                }
                o = nxt;
            }
        }
        pads
    })
}

// ---------------------------------------------------------------- per-function resolution

fn explore(
    cfg: &Cfg,
    facts: Option<&HashMap<u64, FactMap>>,
    br_pc: u64,
    budget: &mut i64,
) -> Result<Option<BTreeSet<u64>>, Exhausted> {
    let module = cfg.module;
    let rn = bits(module.word(br_pc), 5, 5);
    let mut path_budget = MAX_PATHS;

    #[allow(clippy::too_many_arguments)]
    fn rec(
        cfg: &Cfg,
        facts: Option<&HashMap<u64, FactMap>>,
        rn: u32,
        path: &[(u64, u64, Option<bool>)],
        depth: usize,
        path_budget: &mut i32,
        budget: &mut i64,
    ) -> Result<Option<BTreeSet<u64>>, Exhausted> {
        *path_budget -= 1;
        if *path_budget < 0 {
            return Ok(None);
        }
        let top_facts = facts.and_then(|fm| fm.get(&path[0].0));
        let (st, t) = run_path(cfg.module, path, rn, top_facts, Some(budget))?;
        if let Some(r) = solve(cfg.module, &t, &st, false, budget)? {
            return Ok(Some(r));
        }
        if depth < MAX_DEPTH
            && let Some(preds) = cfg.path_preds(path[0].0)
        {
            let mut out = BTreeSet::new();
            let mut all_ok = true;
            for seg in preds {
                let mut next_path = Vec::with_capacity(path.len() + 1);
                next_path.push(seg);
                next_path.extend_from_slice(path);
                match rec(cfg, facts, rn, &next_path, depth + 1, path_budget, budget)? {
                    Some(r) => out.extend(r),
                    None => {
                        all_ok = false;
                        break;
                    }
                }
            }
            if all_ok {
                return Ok(Some(out));
            }
        }
        solve(cfg.module, &t, &st, true, budget)
    }

    let out = rec(
        cfg,
        facts,
        rn,
        &[(cfg.block(br_pc), br_pc, None)],
        0,
        &mut path_budget,
        budget,
    )?;
    match out {
        Some(ref set) if !set.is_empty() && set.iter().all(|&a| (a & 3) == 0 && module.in_text(a)) => {
            Ok(out)
        }
        _ => Ok(None),
    }
}

fn resolve_round(
    module: &Module,
    entry: u64,
    end: u64,
    brs: &[u64],
    tables: &HashMap<u64, Option<BTreeSet<u64>>>,
    pads: &HashMap<u64, Vec<(u64, u64)>>,
    budget: &mut i64,
) -> Result<HashMap<u64, Option<BTreeSet<u64>>>, Exhausted> {
    let cfg = Cfg::new(module, entry, end, tables, pads);
    let mut facts: Option<HashMap<u64, FactMap>> = None;
    let mut new = HashMap::with_capacity(brs.len());
    for &a in brs {
        let mut r = explore(&cfg, None, a, budget)?;
        if r.is_none() {
            if facts.is_none() {
                facts = Some(compute_facts(&cfg, budget)?.unwrap_or_default());
            }
            if let Some(ref f) = facts
                && !f.is_empty()
            {
                r = explore(&cfg, Some(f), a, budget)?;
            }
        }
        new.insert(a, r);
    }
    Ok(new)
}

fn resolve_all(
    module: &Module,
    entry: u64,
    end: u64,
    brs: &[u64],
    pads: &HashMap<u64, Vec<(u64, u64)>>,
    budget: &mut i64,
) -> Result<HashMap<u64, Option<BTreeSet<u64>>>, Exhausted> {
    let mut tables: HashMap<u64, BTreeSet<u64>> = HashMap::new();
    let mut result: HashMap<u64, Option<BTreeSet<u64>>> = brs.iter().map(|&a| (a, None)).collect();
    if brs.is_empty() {
        return Ok(result);
    }

    for _ in 0..MAX_ROUNDS {
        let mut grown = false;
        let tbl_view: HashMap<u64, Option<BTreeSet<u64>>> = tables
            .iter()
            .map(|(&k, v)| (k, Some(v.clone())))
            .collect();
        let round_res = resolve_round(module, entry, end, brs, &tbl_view, pads, budget)?;
        for (a, r) in round_res {
            if let Some(rset) = r {
                let entry_set = tables.entry(a).or_default();
                let before = entry_set.len();
                entry_set.extend(rset);
                if entry_set.len() > before {
                    grown = true;
                }
            }
        }
        if !grown {
            break;
        }
    }

    let mut dead: HashSet<u64> = HashSet::new();
    for _ in 0..MAX_ROUNDS {
        let full: HashMap<u64, Option<BTreeSet<u64>>> = brs
            .iter()
            .map(|&a| (a, tables.get(&a).cloned()))
            .collect();
        let new = resolve_round(module, entry, end, brs, &full, pads, budget)?;
        let mut bad = Vec::new();
        for &a in brs {
            let n_opt = &new[&a];
            let f_opt = &full[&a];
            let is_bad = (n_opt.is_none() && f_opt.is_some())
                || (n_opt.is_some()
                    && !dead.contains(&a)
                    && !n_opt
                        .as_ref()
                        .unwrap()
                        .is_subset(f_opt.as_ref().unwrap_or(&BTreeSet::new())));
            if is_bad {
                bad.push(a);
            }
        }
        if bad.is_empty() {
            result = brs
                .iter()
                .map(|&a| {
                    let v = if full[&a].is_some() {
                        new[&a].clone()
                    } else {
                        None
                    };
                    (a, v)
                })
                .collect();
            break;
        }
        for a in bad {
            if let Some(nset) = &new[&a] {
                tables.entry(a).or_default().extend(nset.iter().copied());
            } else {
                tables.remove(&a);
                dead.insert(a);
            }
        }
    }
    Ok(result)
}

// ---------------------------------------------------------------- public interface

fn table_shape(module: &Module, t: &Expr) -> bool {
    match t.as_ref() {
        ExprKind::C(v) => module.in_text(*v),
        ExprKind::Bin(BinOp::Add | BinOp::Sub, _, _, _) => refers(module, t),
        _ => false,
    }
}

fn refers(module: &Module, e: &Expr) -> bool {
    let mut has_addr = false;
    let mut has_var = false;
    let mut stack = vec![e.clone()];
    while let Some(x) = stack.pop() {
        match x.as_ref() {
            ExprKind::C(v) => has_addr |= module.in_image(*v, 1),
            ExprKind::R(_) | ExprKind::U(_) | ExprKind::V(_, _) | ExprKind::Vw(_, _) => {
                has_var = true;
            }
            ExprKind::Ld { addr, .. } => {
                has_var = true;
                has_addr = true;
                stack.push(addr.clone());
            }
            ExprKind::Lo(a)
            | ExprKind::Zx(a)
            | ExprKind::Sx(a)
            | ExprKind::Shift(_, _, a, _)
            | ExprKind::Xt { x: a, .. }
            | ExprKind::Bfm { x: a, .. } => stack.push(a.clone()),
            ExprKind::Bin(_, _, a, b) | ExprKind::Bfi { dst: a, src: b, .. } => {
                stack.push(a.clone());
                stack.push(b.clone());
            }
            ExprKind::Csel { x: a, y: b, sel, .. } => {
                stack.push(a.clone());
                stack.push(b.clone());
                if let CselSel::Flags(f) = sel {
                    push_flags_exprs(f, &mut stack);
                }
            }
            ExprKind::OneOf(_, _) => {}
        }
    }
    has_addr && has_var
}

fn push_flags_exprs(f: &FlagsRec, stack: &mut Vec<Expr>) {
    match f {
        FlagsRec::Sub(_, a, b) | FlagsRec::Add(_, a, b) => {
            stack.push(a.clone());
            stack.push(b.clone());
        }
        FlagsRec::Logic(_, a) => stack.push(a.clone()),
        FlagsRec::Ccmp { a, b, prev, .. } => {
            stack.push(a.clone());
            stack.push(b.clone());
            if let Some(p) = prev {
                push_flags_exprs(p, stack);
            }
        }
    }
}

/// True if the `br` register comes from address arithmetic (a table) rather than a load (pointer call).
pub fn is_computed(module: &Module, br_pc: u64, entry: u64) -> bool {
    let w = module.word(br_pc);
    if !is_br(w) {
        return false;
    }
    let mut s = br_pc;
    while s > entry && (br_pc - s) < (4 * MAX_BLOCK) as u64 && !ends_block(module.word(s - 4)) {
        s -= 4;
    }
    let (_, t) = run_path(module, &[(s, br_pc, None)], bits(w, 5, 5), None, None).unwrap();
    table_shape(module, &t)
}

/// Resolve all computed `br` jump tables in function `[entry, end)`.
/// Returns `br_pc -> Some(sorted targets in [entry, end))` or `None` if unproved / out of bounds.
pub fn resolve_function(
    module: &Module,
    entry: u64,
    end: u64,
) -> HashMap<u64, Option<Vec<u64>>> {
    let lo_idx = ((entry - module.lo) >> 2) as usize;
    let hi_idx = ((end - module.lo) >> 2) as usize;
    let mut brs = Vec::new();
    for (i, &w) in module.words[lo_idx..hi_idx].iter().enumerate() {
        if is_br(w) {
            let a = entry + 4 * i as u64;
            if is_computed(module, a, entry) {
                brs.push(a);
            }
        }
    }
    if brs.is_empty() {
        return HashMap::new();
    }
    let all_pads = landing_pads(module);
    let pads: HashMap<u64, Vec<(u64, u64)>> = all_pads
        .iter()
        .filter(|&(&a, _)| a >= entry && a < end)
        .map(|(&a, r)| (a, r.clone()))
        .collect();

    let mut budget = MAX_STEPS;
    let raw = match resolve_all(module, entry, end, &brs, &pads, &mut budget) {
        Ok(res) => res,
        Err(Exhausted) => brs.iter().map(|&a| (a, None)).collect(),
    };

    raw.into_iter()
        .map(|(br_pc, opt)| {
            let filtered = opt.and_then(|set| {
                let v: Vec<u64> = set.into_iter().collect();
                if v.is_empty() || v[0] < entry || *v.last().unwrap() >= end {
                    None
                } else {
                    Some(v)
                }
            });
            (br_pc, filtered)
        })
        .collect()
}

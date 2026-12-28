//! Portable C lowering of AArch64 FP / AdvSIMD / Crypto (AES, SHA1, SHA256) / CRC32 / SDOT / UDOT /
//! FP16 / SIMD loads & stores.
//! Exact 1-to-1 port of `recomp/simd_c.py` targeting `runtime/simd.h`.

use crate::decode_int::{
    COND_NAMES, LiftResult, Unsupported, bits, extend_expr, hx, reg_w, reg_x, reg_xs, set_reg, sext,
};

fn lop(name: &str, u: u32) -> String {
    if u != 0 {
        format!("LOP_{name} | LOP_U")
    } else {
        format!("LOP_{name}")
    }
}

#[inline]
fn vu(sz: u32) -> &'static str {
    ["vu8", "vu16", "vu32", "vu64"][sz as usize]
}

#[inline]
fn vs(sz: u32) -> &'static str {
    ["vs8", "vs16", "vs32", "vs64"][sz as usize]
}

#[inline]
fn ut(sz: u32) -> &'static str {
    ["uint8_t", "uint16_t", "uint32_t", "uint64_t"][sz as usize]
}

#[inline]
fn vr(t: &str, n: u32) -> String {
    format!("VREG({t}, {n})")
}

#[inline]
fn vq(t: &str, q: u32, n: u32) -> String {
    if q != 0 {
        format!("VREG({t}, {n})")
    } else {
        format!("VQ({t}, 0, {n})")
    }
}

#[inline]
fn vwr(t: &str, q: u32, d: u32, e: &str) -> String {
    format!("VW({t}, {q}, {d}, {e});")
}

#[inline]
fn cond_c(c: u32) -> String {
    if c < 14 {
        format!("COND_{}(c)", COND_NAMES[c as usize])
    } else {
        "1".to_string()
    }
}

#[allow(clippy::too_many_arguments)]
fn sl_gen(
    op: &str,
    sz: u32,
    ne: u32,
    d: u32,
    szd: u32,
    offd: u32,
    keep: u32,
    n: u32,
    szn: u32,
    offn: u32,
    m: i32,
    szm: u32,
    offm: u32,
    bidx: i32,
    bimm: u64,
) -> String {
    format!(
        "sl_gen(c, {op}, {sz}, {ne}, {d}, {szd}, {offd}, {keep}, {n}, {szn}, {offn}, {m}, {szm}, {offm}, {bidx}, {});",
        hx(bimm)
    )
}

#[allow(clippy::too_many_arguments)]
fn same(op: &str, sz: u32, ne: u32, d: u32, n: u32, m: i32, bimm: u64, bidx: i32) -> String {
    sl_gen(op, sz, ne, d, sz, 0, 0, n, sz, 0, m, sz, 0, bidx, bimm)
}

#[inline]
fn lanes(q: u32, sz: u32) -> u32 {
    (8u32 << q) >> sz
}

fn shuf(a: &str, b: &str, idx: &[u32]) -> String {
    let mut s = format!("SHUF({a}, {b}");
    for &i in idx {
        s.push_str(", ");
        s.push_str(&i.to_string());
    }
    s.push(')');
    s
}

fn u128_lit(v: u128) -> String {
    let lo = v as u64;
    let hi = (v >> 64) as u64;
    if hi != 0 {
        format!("((u128){} << 64 | {})", hx(hi), hx(lo))
    } else {
        hx(lo)
    }
}

struct FType {
    f: &'static str,
    f_up: &'static str,
    vt: &'static str,
    vu: &'static str,
    sf: &'static str,
    su: &'static str,
    set: &'static str,
}

const FT: [FType; 2] = [
    FType {
        f: "s",
        f_up: "S",
        vt: "vf32",
        vu: "vu32",
        sf: "VSF32",
        su: "VS32",
        set: "FP_SETS",
    },
    FType {
        f: "d",
        f_up: "D",
        vt: "vf64",
        vu: "vu64",
        sf: "VSF64",
        su: "VS64",
        set: "FP_SETD",
    },
];

fn fop3(u: u32, a: u32, opc: u32) -> Option<&'static str> {
    match (u, a, opc) {
        (0, 0, 0b11000) => Some("FOP_MAXNM"),
        (0, 0, 0b11010) => Some("FOP_ADD"),
        (0, 0, 0b11011) => Some("FOP_MULX"),
        (0, 0, 0b11110) => Some("FOP_MAX"),
        (0, 0, 0b11111) => Some("FOP_RECPS"),
        (0, 1, 0b11000) => Some("FOP_MINNM"),
        (0, 1, 0b11010) => Some("FOP_SUB"),
        (0, 1, 0b11110) => Some("FOP_MIN"),
        (0, 1, 0b11111) => Some("FOP_RSQRTS"),
        (1, 0, 0b11011) => Some("FOP_MUL"),
        (1, 0, 0b11111) => Some("FOP_DIV"),
        (1, 1, 0b11010) => Some("FOP_ABD"),
        _ => None,
    }
}

fn fpairv(u: u32, a: u32, opc: u32) -> Option<&'static str> {
    match (u, a, opc) {
        (1, 0, 0b11000) => Some("FOP_MAXNM"),
        (1, 1, 0b11000) => Some("FOP_MINNM"),
        (1, 0, 0b11010) => Some("FOP_ADD"),
        (1, 0, 0b11110) => Some("FOP_MAX"),
        (1, 1, 0b11110) => Some("FOP_MIN"),
        _ => None,
    }
}

fn fcmp3(u: u32, a: u32, opc: u32) -> Option<u32> {
    match (u, a, opc) {
        (0, 0, 0b11100) => Some(0),
        (1, 0, 0b11100) => Some(1),
        (1, 1, 0b11100) => Some(2),
        (1, 0, 0b11101) => Some(3),
        (1, 1, 0b11101) => Some(4),
        _ => None,
    }
}

fn vfp_expand_imm(imm8: u32, n: u32) -> u64 {
    let e = match n {
        16 => 5,
        32 => 8,
        _ => 11,
    };
    let f = n - e - 1;
    let sign = (imm8 >> 7) as u64;
    let b6 = ((imm8 >> 6) & 1) as u64;
    let exp = ((b6 ^ 1) << (e - 1))
        | ((if b6 != 0 { (1u64 << (e - 3)) - 1 } else { 0 }) << 2)
        | (((imm8 >> 4) & 3) as u64);
    let frac = ((imm8 & 15) as u64) << (f - 4);
    (sign << (n - 1)) | (exp << f) | frac
}

fn simd_expand_imm(op: u32, cmode: u32, imm8: u32) -> u64 {
    let i8 = imm8 as u64;
    let c = cmode >> 1;
    match c {
        0 => (i8 << 32) | i8,
        1 => ((i8 << 8) << 32) | (i8 << 8),
        2 => ((i8 << 16) << 32) | (i8 << 16),
        3 => ((i8 << 24) << 32) | (i8 << 24),
        4 => (0..64).step_by(16).fold(0u64, |acc, s| acc | (i8 << s)),
        5 => (0..64).step_by(16).fold(0u64, |acc, s| acc | ((i8 << 8) << s)),
        6 => {
            let v = if (cmode & 1) == 0 {
                (i8 << 8) | 0xFF
            } else {
                (i8 << 16) | 0xFFFF
            };
            (v << 32) | v
        }
        _ => {
            if (cmode & 1) == 0 && op == 0 {
                (0..64).step_by(8).fold(0u64, |acc, s| acc | (i8 << s))
            } else if (cmode & 1) == 0 && op != 0 {
                let mut imm = 0u64;
                for i in 0..8 {
                    if ((imm8 >> i) & 1) != 0 {
                        imm |= 0xFFu64 << (8 * i);
                    }
                }
                imm
            } else if (cmode & 1) != 0 && op == 0 {
                let v = vfp_expand_imm(imm8, 32);
                (v << 32) | v
            } else {
                vfp_expand_imm(imm8, 64)
            }
        }
    }
}

// ---------------------------------------------------------------- top level

fn fp16_misc2(w: u32) -> LiftResult<String> {
    let q = bits(w, 30, 1);
    let u = bits(w, 29, 1);
    let opc = bits(w, 12, 5);
    let n = bits(w, 5, 5);
    let d = bits(w, 0, 5);
    if opc != 0b01111 {
        return Err(Unsupported("fp16 misc".to_string()));
    }
    let x = vq("vu16", q, n);
    let expr = if u != 0 {
        format!("{x} ^ (uint16_t)0x8000")
    } else {
        format!("{x} & (uint16_t)0x7fff")
    };
    Ok(vwr("vu16", q, d, &expr))
}

pub fn dp(w: u32, _pc: u64) -> LiftResult<String> {
    let op0 = bits(w, 28, 4);
    let op1 = bits(w, 23, 2);
    let op2 = bits(w, 19, 4);
    let op3 = bits(w, 10, 9);

    if op0 == 0b0100 && (op1 & 2) == 0 && (op2 & 7) == 5 && (op3 & 0b110000011) == 0b10 {
        return crypto_aes(w);
    }
    if op0 == 0b0101 && (op1 & 2) == 0 && (op2 & 4) == 0 && (op3 & 0b000100011) == 0 {
        return crypto_sha3(w);
    }
    if op0 == 0b0101 && (op1 & 2) == 0 && (op2 & 7) == 5 && (op3 & 0b110000011) == 0b10 {
        return crypto_sha2(w);
    }
    if (op0 & 0b1101) == 0b0101 {
        if op1 == 0 && (op2 & 0b1100) == 0 && (op3 & 0b000100001) == 1 {
            return scalar_copy(w);
        }
        if (op1 & 2) == 0 && (op2 & 7) == 4 && (op3 & 0b110000011) == 0b10 {
            return misc2(w, true);
        }
        if (op1 & 2) == 0 && (op2 & 7) == 6 && (op3 & 0b110000011) == 0b10 {
            return scalar_pairwise(w);
        }
        if (op1 & 2) == 0 && (op2 & 4) != 0 && (op3 & 3) == 0 {
            return three_diff(w, true);
        }
        if (op1 & 2) == 0 && (op2 & 4) != 0 && (op3 & 1) != 0 {
            return three_same(w, true);
        }
        if op1 == 2 && (op3 & 1) != 0 {
            return shift_imm(w, true);
        }
        if (op1 & 2) != 0 && (op3 & 1) == 0 {
            return indexed(w, true);
        }
        return Err(Unsupported(format!("simd scalar {w:08x}")));
    }
    if (op0 & 0b1011) == 0 && (op1 & 2) == 0 && (op2 & 4) == 0 && (op3 & 0b000100011) == 0 {
        return tbl(w);
    }
    if (op0 & 0b1011) == 0 && (op1 & 2) == 0 && (op2 & 4) == 0 && (op3 & 0b000100011) == 2 {
        return permute(w);
    }
    if (op0 & 0b1011) == 0b0010 && (op1 & 2) == 0 && (op2 & 4) == 0 && (op3 & 0b000100001) == 0 {
        return ext(w);
    }
    if (op0 & 0b1001) == 0 {
        if op1 == 0 && (op2 & 0b1100) == 0 && (op3 & 0b000100001) == 1 {
            return copy(w);
        }
        if (op1 & 2) == 0 && (op2 & 4) != 0 && (op3 & 1) != 0 {
            return three_same(w, false);
        }
        if (op1 & 2) == 0 && (op2 & 4) != 0 && (op3 & 3) == 0 {
            return three_diff(w, false);
        }
        if (op1 & 2) == 0 && (op2 & 7) == 4 && (op3 & 0b110000011) == 0b10 {
            return misc2(w, false);
        }
        if op1 == 1 && op2 == 0b1111 && (op3 & 0b110000011) == 0b10 {
            return fp16_misc2(w);
        }
        if (op1 & 2) == 0 && (op2 & 7) == 6 && (op3 & 0b110000011) == 0b10 {
            return across(w);
        }
        if op1 == 2 && op2 == 0 && (op3 & 1) != 0 {
            return modimm(w);
        }
        if op1 == 2 && op2 != 0 && (op3 & 1) != 0 {
            return shift_imm(w, false);
        }
        if (op1 & 2) != 0 && (op3 & 1) == 0 {
            return indexed(w, false);
        }
        if (w & 0x9F20_FC00) == 0x0E00_9400 {
            return dot(w);
        }
        if (w & 0xBFF8_FC00) == 0x2EF8_F800 {
            return Ok(frsqrte_h(w));
        }
        return Err(Unsupported(format!("simd vector {w:08x}")));
    }
    if (op0 & 0b0101) == 0b0001 {
        if bits(w, 29, 1) != 0
            || (bits(w, 31, 1) != 0
                && ((op1 & 2) != 0 || ((op2 & 4) != 0 && (op3 & 0b111111) != 0)))
        {
            return Err(Unsupported("fp M/S".to_string()));
        }
        if (op1 & 2) != 0 {
            return fp_dp3(w);
        }
        if (op2 & 4) == 0 {
            return fp_fixed(w);
        }
        if (op3 & 0b111111) == 0 {
            return fp_int(w);
        }
        if (op3 & 0b11111) == 0b10000 {
            return fp_dp1(w);
        }
        if (op3 & 0b1111) == 0b1000 {
            return fp_cmp(w);
        }
        if (op3 & 0b111) == 0b100 {
            return fp_imm(w);
        }
        if (op3 & 3) == 1 {
            return fp_ccmp(w);
        }
        if (op3 & 3) == 2 {
            return fp_dp2(w);
        }
        if (op3 & 3) == 3 {
            return fp_csel(w);
        }
        return Err(Unsupported("fp op3".to_string()));
    }
    Err(Unsupported(format!("fp/simd {w:08x}")))
}

// ---------------------------------------------------------------- crypto

fn crypto_aes(w: u32) -> LiftResult<String> {
    if bits(w, 22, 2) != 0 {
        return Err(Unsupported("aes size".to_string()));
    }
    let opc = bits(w, 12, 5);
    if !matches!(opc, 4 | 5 | 6 | 7) {
        return Err(Unsupported("aes opcode".to_string()));
    }
    Ok(format!("sv_aes(c, {}, {}, {});", opc - 4, bits(w, 0, 5), bits(w, 5, 5)))
}

fn crypto_sha3(w: u32) -> LiftResult<String> {
    if bits(w, 22, 2) != 0 {
        return Err(Unsupported("sha size".to_string()));
    }
    let opc = bits(w, 12, 3);
    let d = bits(w, 0, 5);
    let n = bits(w, 5, 5);
    let m = bits(w, 16, 5);
    match opc {
        0..=2 => Ok(format!("sv_sha1hash(c, {opc}, {d}, {n}, {m});")),
        3 => Ok(format!("sv_sha_misc(c, 0, {d}, {n}, {m});")),
        4 | 5 => Ok(format!("sv_sha256hash(c, {}, {d}, {n}, {m});", u32::from(opc == 4))),
        6 => Ok(format!("sv_sha_misc(c, 3, {d}, {n}, {m});")),
        _ => Err(Unsupported("sha3 opcode".to_string())),
    }
}

fn crypto_sha2(w: u32) -> LiftResult<String> {
    if bits(w, 22, 2) != 0 {
        return Err(Unsupported("sha size".to_string()));
    }
    let opc = bits(w, 12, 5);
    let d = bits(w, 0, 5);
    let n = bits(w, 5, 5);
    let op = match opc {
        0 => 4,
        1 => 1,
        2 => 2,
        _ => return Err(Unsupported("sha2 opcode".to_string())),
    };
    Ok(format!("sv_sha_misc(c, {op}, {d}, {n}, 0);"))
}

// ---------------------------------------------------------------- copy / permute / table

fn decode_imm5(imm5: u32) -> LiftResult<(u32, u32)> {
    if (imm5 & 15) == 0 {
        return Err(Unsupported("copy imm5".to_string()));
    }
    let sz = imm5.trailing_zeros();
    Ok((sz, imm5 >> (sz + 1)))
}

fn scalar_copy(w: u32) -> LiftResult<String> {
    if bits(w, 29, 1) != 0 || bits(w, 11, 4) != 0 {
        return Err(Unsupported("scalar copy".to_string()));
    }
    let (sz, idx) = decode_imm5(bits(w, 16, 5))?;
    if sz > 3 {
        return Err(Unsupported("scalar dup size".to_string()));
    }
    let d = bits(w, 0, 5);
    let n = bits(w, 5, 5);
    let p = ["uint8_t", "sa16", "sa32", "sa64"][sz as usize];
    Ok(format!("c->v[{d}] = (({p} *)&c->v[{n}])[{idx}];"))
}

fn copy(w: u32) -> LiftResult<String> {
    let q = bits(w, 30, 1);
    let op = bits(w, 29, 1);
    let imm5 = bits(w, 16, 5);
    let imm4 = bits(w, 11, 4);
    let d = bits(w, 0, 5);
    let n = bits(w, 5, 5);
    let (sz, idx) = decode_imm5(imm5)?;
    if sz > 3 {
        return Err(Unsupported("copy size".to_string()));
    }
    let p = ["uint8_t", "sa16", "sa32", "sa64"][sz as usize];
    if op != 0 {
        if q == 0 {
            return Err(Unsupported("ins elem Q".to_string()));
        }
        let idx2 = imm4 >> sz;
        return Ok(format!("(({p} *)&c->v[{d}])[{idx}] = (({p} *)&c->v[{n}])[{idx2}];"));
    }
    match imm4 {
        0 => {
            if sz == 3 && q == 0 {
                return Err(Unsupported("dup 1d".to_string()));
            }
            let nl = (16usize) >> sz;
            let indices = vec![idx; nl];
            let v = vr(vu(sz), n);
            Ok(vwr(vu(sz), q, d, &shuf(&v, &v, &indices)))
        }
        1 => {
            if sz == 3 && q == 0 {
                return Err(Unsupported("dup 1d".to_string()));
            }
            Ok(vwr(vu(sz), q, d, &format!("({}){{}} + ({}){}", vu(sz), ut(sz), reg_x(n))))
        }
        3 => {
            if q == 0 {
                return Err(Unsupported("ins Q".to_string()));
            }
            Ok(format!("(({p} *)&c->v[{d}])[{idx}] = ({}){};", ut(sz), reg_x(n)))
        }
        5 => {
            if sz >= 2 + q {
                return Err(Unsupported("smov size".to_string()));
            }
            let st = ["int8_t", "int16_t", "int32_t"][sz as usize];
            Ok(set_reg(
                q,
                d,
                &format!("(uint64_t)(int64_t)({st})(({p} *)&c->v[{n}])[{idx}]"),
                false,
            ))
        }
        7 => {
            if (q != 0 && sz != 3) || (q == 0 && sz == 3) {
                return Err(Unsupported("umov size".to_string()));
            }
            Ok(set_reg(q, d, &format!("(({p} *)&c->v[{n}])[{idx}]"), false))
        }
        _ => Err(Unsupported("copy imm4".to_string())),
    }
}

fn permute(w: u32) -> LiftResult<String> {
    let q = bits(w, 30, 1);
    let sz = bits(w, 22, 2);
    let m = bits(w, 16, 5);
    let opc = bits(w, 12, 3);
    let n = bits(w, 5, 5);
    let d = bits(w, 0, 5);
    if opc == 0 || opc == 4 || (sz == 3 && q == 0) {
        return Err(Unsupported("permute".to_string()));
    }
    let ne = lanes(q, sz);
    let nl = 16u32 >> sz;
    let part = opc >> 2;
    let kind = opc & 3;
    let mut idx = Vec::with_capacity(nl as usize);
    for i in 0..ne {
        let v = if kind == 1 {
            let j = 2 * i + part;
            if j < ne { j } else { nl + j - ne }
        } else if kind == 2 {
            let p = i & !1;
            if (i & 1) == 0 { p + part } else { nl + p + part }
        } else {
            let base = part * ne / 2;
            if (i & 1) == 0 { base + i / 2 } else { nl + base + i / 2 }
        };
        idx.push(v);
    }
    idx.resize(nl as usize, 0);
    let t = vu(sz);
    Ok(vwr(t, q, d, &shuf(&vr(t, n), &vr(t, m), &idx)))
}

fn ext(w: u32) -> LiftResult<String> {
    let q = bits(w, 30, 1);
    let m = bits(w, 16, 5);
    let imm4 = bits(w, 11, 4);
    let n = bits(w, 5, 5);
    let d = bits(w, 0, 5);
    if bits(w, 22, 2) != 0 || (q == 0 && imm4 >= 8) {
        return Err(Unsupported("ext".to_string()));
    }
    let mut idx = Vec::with_capacity(16);
    if q != 0 {
        for i in 0..16 {
            idx.push(imm4 + i);
        }
    } else {
        for i in 0..8 {
            let v = imm4 + i;
            idx.push(if v < 8 { v } else { 16 + v - 8 });
        }
        idx.resize(16, 0);
    }
    Ok(vwr("vu8", q, d, &shuf(&vr("vu8", n), &vr("vu8", m), &idx)))
}

fn tbl(w: u32) -> LiftResult<String> {
    let q = bits(w, 30, 1);
    let m = bits(w, 16, 5);
    let ln = bits(w, 13, 2);
    let op = bits(w, 12, 1);
    let n = bits(w, 5, 5);
    let d = bits(w, 0, 5);
    if bits(w, 22, 2) != 0 {
        return Err(Unsupported("tbl op2".to_string()));
    }
    Ok(format!("sv_tbl(c, {q}, {ln}, {op}, {d}, {n}, {m});"))
}

fn dot(w: u32) -> LiftResult<String> {
    let q = bits(w, 30, 1);
    let u = bits(w, 29, 1);
    let sz = bits(w, 22, 2);
    let m = bits(w, 16, 5);
    let n = bits(w, 5, 5);
    let d = bits(w, 0, 5);
    if sz != 2 {
        return Err(Unsupported("dot size".to_string()));
    }
    Ok(format!("sv_dot(c, {q}, {u}, {d}, {n}, {m});"))
}

// ---------------------------------------------------------------- three same

fn pair_idx(q: u32, sz: u32) -> (Vec<u32>, Vec<u32>) {
    let ne = lanes(q, sz);
    let nl = 16u32 >> sz;
    let mut src = Vec::with_capacity((2 * ne) as usize);
    for i in 0..ne {
        src.push(i);
    }
    for i in 0..ne {
        src.push(nl + i);
    }
    let pad = ne % nl;
    let mut ev = Vec::with_capacity(nl as usize);
    let mut od = Vec::with_capacity(nl as usize);
    for k in 0..ne as usize {
        ev.push(src[2 * k]);
        od.push(src[2 * k + 1]);
    }
    ev.resize(nl as usize, pad);
    od.resize(nl as usize, pad);
    (ev, od)
}

fn three_same(w: u32, scalar: bool) -> LiftResult<String> {
    let q = bits(w, 30, 1);
    let u = bits(w, 29, 1);
    let sz = bits(w, 22, 2);
    let m = bits(w, 16, 5);
    let opc = bits(w, 11, 5);
    let n = bits(w, 5, 5);
    let d = bits(w, 0, 5);

    if opc >= 0b11000 {
        return three_same_fp(w, scalar);
    }
    if scalar {
        return three_same_scalar(u, sz, opc, d, n, m);
    }
    if sz == 3 && q == 0 && opc != 3 {
        return Err(Unsupported("3same 1d".to_string()));
    }
    let ne = lanes(q, sz);
    let t = vu(sz);
    let s = vs(sz);
    let a = vr(t, n);
    let b = vr(t, m);
    let o = vr(t, d);
    let sa = vr(s, n);
    let sb = vr(s, m);
    let (x, y) = if u != 0 { (&a, &b) } else { (&sa, &sb) };

    if matches!(opc, 0 | 2 | 4 | 12 | 13 | 14 | 15) && sz == 3 {
        return Err(Unsupported("3same size".to_string()));
    }
    match opc {
        0 => Ok(same(&lop("HADD", u), sz, ne, d, n, m as i32, 0, -1)),
        1 => Ok(vwr(t, q, d, &format!("({t})__builtin_elementwise_add_sat({x}, {y})"))),
        2 => Ok(same(&lop("RHADD", u), sz, ne, d, n, m as i32, 0, -1)),
        3 => {
            let a64 = vr("vu64", n);
            let b64 = vr("vu64", m);
            let o64 = vr("vu64", d);
            let e = match (u, sz) {
                (0, 0) => format!("{a64} & {b64}"),
                (0, 1) => format!("{a64} & ~{b64}"),
                (0, 2) => format!("{a64} | {b64}"),
                (0, 3) => format!("{a64} | ~{b64}"),
                (1, 0) => format!("{a64} ^ {b64}"),
                (1, 1) => format!("({o64} & {a64}) | (~{o64} & {b64})"),
                (1, 2) => format!("({o64} & ~{b64}) | ({a64} & {b64})"),
                _ => format!("({o64} & {b64}) | ({a64} & ~{b64})"),
            };
            Ok(vwr("vu64", q, d, &e))
        }
        4 => Ok(same(&lop("HSUB", u), sz, ne, d, n, m as i32, 0, -1)),
        5 => Ok(vwr(t, q, d, &format!("({t})__builtin_elementwise_sub_sat({x}, {y})"))),
        6 => Ok(vwr(t, q, d, &format!("({t})({x} > {y})"))),
        7 => Ok(vwr(t, q, d, &format!("({t})({x} >= {y})"))),
        8..=11 => {
            let name = ["SHL", "QSHL", "RSHL", "QRSHL"][(opc - 8) as usize];
            Ok(same(&lop(name, u), sz, ne, d, n, m as i32, 0, -1))
        }
        12 => Ok(vwr(t, q, d, &format!("({t})__builtin_elementwise_max({x}, {y})"))),
        13 => Ok(vwr(t, q, d, &format!("({t})__builtin_elementwise_min({x}, {y})"))),
        14 | 15 => {
            let e = format!(
                "({t})__builtin_elementwise_max({x}, {y}) - ({t})__builtin_elementwise_min({x}, {y})"
            );
            let expr = if opc == 15 { format!("{o} + ({e})") } else { e };
            Ok(vwr(t, q, d, &expr))
        }
        16 => Ok(vwr(t, q, d, &format!("{a} {} {b}", if u != 0 { "-" } else { "+" }))),
        17 => {
            let expr = if u != 0 {
                format!("({t})({a} == {b})")
            } else {
                format!("({t})(({a} & {b}) != 0)")
            };
            Ok(vwr(t, q, d, &expr))
        }
        _ => {
            if sz == 3 && opc != 23 {
                return Err(Unsupported("3same size".to_string()));
            }
            match opc {
                18 => Ok(vwr(
                    t,
                    q,
                    d,
                    &format!("{o} {} {a} * {b}", if u != 0 { "-" } else { "+" }),
                )),
                19 => {
                    if u != 0 {
                        if sz != 0 {
                            return Err(Unsupported("pmul size".to_string()));
                        }
                        return Ok(same(&lop("PMUL", 0), 0, ne, d, n, m as i32, 0, -1));
                    }
                    Ok(vwr(t, q, d, &format!("{a} * {b}")))
                }
                20 | 21 | 23 => {
                    if opc == 23 && u != 0 {
                        return Err(Unsupported("addp U".to_string()));
                    }
                    let (ev, od) = pair_idx(q, sz);
                    let (aa, bb) = if u != 0 || opc == 23 { (&a, &b) } else { (&sa, &sb) };
                    let l = shuf(aa, bb, &ev);
                    let r = shuf(aa, bb, &od);
                    if opc == 23 {
                        Ok(vwr(t, q, d, &format!("({t})({l} + {r})")))
                    } else {
                        let mm = if opc == 20 { "max" } else { "min" };
                        Ok(vwr(t, q, d, &format!("({t})__builtin_elementwise_{mm}({l}, {r})")))
                    }
                }
                22 => {
                    if sz != 1 && sz != 2 {
                        return Err(Unsupported("sqdmulh size".to_string()));
                    }
                    Ok(same(
                        &lop(if u != 0 { "SQRDMULH" } else { "SQDMULH" }, 0),
                        sz,
                        ne,
                        d,
                        n,
                        m as i32,
                        0,
                        -1,
                    ))
                }
                _ => Err(Unsupported("3same opcode".to_string())),
            }
        }
    }
}

fn three_same_scalar(u: u32, sz: u32, opc: u32, d: u32, n: u32, m: u32) -> LiftResult<String> {
    if opc == 1 || opc == 5 {
        let name = if opc == 1 {
            if u != 0 { "UQADD" } else { "SQADD" }
        } else if u != 0 {
            "UQSUB"
        } else {
            "SQSUB"
        };
        return Ok(same(&lop(name, 0), sz, 1, d, n, m as i32, 0, -1));
    }
    if opc == 9 || opc == 11 {
        let name = if opc == 9 { "QSHL" } else { "QRSHL" };
        return Ok(same(&lop(name, u), sz, 1, d, n, m as i32, 0, -1));
    }
    if opc == 22 {
        if sz != 1 && sz != 2 {
            return Err(Unsupported("sqdmulh size".to_string()));
        }
        return Ok(same(
            &lop(if u != 0 { "SQRDMULH" } else { "SQDMULH" }, 0),
            sz,
            1,
            d,
            n,
            m as i32,
            0,
            -1,
        ));
    }
    if sz != 3 {
        return Err(Unsupported("scalar 3same size".to_string()));
    }
    let a = format!("VS64({n})");
    let b = format!("VS64({m})");
    let sa = format!("(int64_t)VS64({n})");
    let sb = format!("(int64_t)VS64({m})");
    let (x, y) = if u != 0 { (&a, &b) } else { (&sa, &sb) };
    match opc {
        6 => Ok(format!("c->v[{d}] = ({x} > {y}) ? ~0ull : 0;")),
        7 => Ok(format!("c->v[{d}] = ({x} >= {y}) ? ~0ull : 0;")),
        8 | 10 => Ok(same(
            &lop(if opc == 8 { "SHL" } else { "RSHL" }, u),
            3,
            1,
            d,
            n,
            m as i32,
            0,
            -1,
        )),
        16 => Ok(format!("c->v[{d}] = (uint64_t)({a} {} {b});", if u != 0 { "-" } else { "+" })),
        17 => {
            if u != 0 {
                Ok(format!("c->v[{d}] = ({a} == {b}) ? ~0ull : 0;"))
            } else {
                Ok(format!("c->v[{d}] = ({a} & {b}) ? ~0ull : 0;"))
            }
        }
        _ => Err(Unsupported("scalar 3same opcode".to_string())),
    }
}

fn three_same_fp(w: u32, scalar: bool) -> LiftResult<String> {
    let q = bits(w, 30, 1);
    let u = bits(w, 29, 1);
    let a_ = bits(w, 23, 1);
    let sz = bits(w, 22, 1);
    let m = bits(w, 16, 5);
    let opc = bits(w, 11, 5);
    let n = bits(w, 5, 5);
    let d = bits(w, 0, 5);

    if !scalar && sz != 0 && q == 0 {
        return Err(Unsupported("fp 2d Q".to_string()));
    }
    let ft = &FT[sz as usize];
    if let Some(cop) = fcmp3(u, a_, opc) {
        if scalar {
            return Ok(format!(
                "c->v[{d}] = ({})vcmp_{}(c, {cop}, ({}){{{}({n})}}, ({}){{{}({m})}})[0];",
                ut(2 + sz),
                ft.f,
                ft.vt,
                ft.sf,
                ft.vt,
                ft.sf
            ));
        }
        return Ok(vwr(
            ft.vu,
            q,
            d,
            &format!(
                "vcmp_{}(c, {cop}, {}, {})",
                ft.f,
                vq(ft.vt, q, n),
                vq(ft.vt, q, m)
            ),
        ));
    }
    if scalar {
        if !matches!(
            (u, a_, opc),
            (0, 0, 0b11011) | (0, 0, 0b11111) | (0, 1, 0b11111) | (1, 1, 0b11010)
        ) {
            return Err(Unsupported("scalar fp 3same".to_string()));
        }
        let fop = fop3(u, a_, opc).unwrap();
        let x = if fop == "FOP_RECPS" || fop == "FOP_RSQRTS" {
            format!("neg_{}({}({n}))", ft.f, ft.sf)
        } else {
            format!("{}({n})", ft.sf)
        };
        return Ok(format!(
            "{}({d}, op_{}(c, {fop}, {x}, {}({m}), 0));",
            ft.set, ft.f, ft.sf
        ));
    }
    let mut aa = vq(ft.vt, q, n);
    let bb = vq(ft.vt, q, m);
    if let Some(fp) = fpairv(u, a_, opc) {
        let (ev, od) = pair_idx(q, 2 + sz);
        return Ok(format!(
            "SV_FOP_{}({fp}, {q}, {d}, {}, {}, ({}){{}});",
            ft.f_up,
            shuf(&aa, &bb, &ev),
            shuf(&aa, &bb, &od),
            ft.vt
        ));
    }
    if u == 0 && opc == 0b11001 {
        let mul_a = if a_ != 0 {
            format!("vneg_{}({aa})", ft.f)
        } else {
            aa
        };
        return Ok(format!(
            "SV_FOP_{}(FOP_MADD, {q}, {d}, {}, {mul_a}, {bb});",
            ft.f_up,
            vq(ft.vt, q, d)
        ));
    }
    let fop = fop3(u, a_, opc).ok_or_else(|| Unsupported("fp 3same opcode".to_string()))?;
    if fop == "FOP_RECPS" || fop == "FOP_RSQRTS" {
        aa = format!("vneg_{}({aa})", ft.f);
    }
    Ok(format!(
        "SV_FOP_{}({fop}, {q}, {d}, {aa}, {bb}, ({}){{}});",
        ft.f_up, ft.vt
    ))
}

// ---------------------------------------------------------------- three different

fn three_diff(w: u32, scalar: bool) -> LiftResult<String> {
    let q = bits(w, 30, 1);
    let u = bits(w, 29, 1);
    let sz = bits(w, 22, 2);
    let m = bits(w, 16, 5);
    let opc = bits(w, 12, 4);
    let n = bits(w, 5, 5);
    let d = bits(w, 0, 5);

    if scalar {
        if u != 0 || !matches!(opc, 9 | 11 | 13) || (sz != 1 && sz != 2) {
            return Err(Unsupported("scalar 3diff".to_string()));
        }
        let op = match opc {
            9 => "SQDMLAL",
            11 => "SQDMLSL",
            _ => "SQDMULL",
        };
        return Ok(sl_gen(&lop(op, 0), sz, 1, d, sz + 1, 0, 0, n, sz, 0, m as i32, sz, 0, -1, 0));
    }
    if opc == 14 {
        if u != 0 {
            return Err(Unsupported("pmull U".to_string()));
        }
        if sz == 3 {
            return Ok(format!("sl_pmull64(c, {q}, {d}, {n}, {m});"));
        }
        if sz != 0 {
            return Err(Unsupported("pmull size".to_string()));
        }
    }
    if sz == 3 || opc == 15 {
        return Err(Unsupported("3diff size".to_string()));
    }
    let ne = 8u32 >> sz;
    let off = q * ne;
    if opc == 4 || opc == 6 {
        let op = ["ADDHN", "RADDHN", "SUBHN", "RSUBHN"][(usize::from(opc == 6) * 2) + u as usize];
        return Ok(sl_gen(&lop(op, 0), sz, ne, d, sz, off, q, n, sz + 1, 0, m as i32, sz + 1, 0, -1, 0));
    }
    if opc == 1 || opc == 3 {
        let op = if opc == 1 { "ADDW" } else { "SUBW" };
        return Ok(sl_gen(&lop(op, u), sz, ne, d, sz + 1, 0, 0, n, sz + 1, 0, m as i32, sz, off, -1, 0));
    }
    let op = match opc {
        0 => "ADDL",
        2 => "SUBL",
        5 => "ABAL",
        7 => "ABDL",
        8 => "MLAL",
        9 => "SQDMLAL",
        10 => "MLSL",
        11 => "SQDMLSL",
        12 => "MULL",
        13 => "SQDMULL",
        14 => "PMULL",
        _ => return Err(Unsupported("3diff opcode".to_string())),
    };
    let is_sqd = op.starts_with("SQD");
    if is_sqd && (u != 0 || (sz != 1 && sz != 2)) {
        return Err(Unsupported("sqdmull".to_string()));
    }
    let u_flag = if is_sqd || op.starts_with("PM") { 0 } else { u };
    Ok(sl_gen(&lop(op, u_flag), sz, ne, d, sz + 1, 0, 0, n, sz, off, m as i32, sz, off, -1, 0))
}

// ---------------------------------------------------------------- two-register misc

fn misc2(w: u32, scalar: bool) -> LiftResult<String> {
    let q = bits(w, 30, 1);
    let u = bits(w, 29, 1);
    let sz = bits(w, 22, 2);
    let opc = bits(w, 12, 5);
    let n = bits(w, 5, 5);
    let d = bits(w, 0, 5);

    if opc >= 0b11000 || opc == 0b10110 || opc == 0b10111 || (0b01100..=0b01111).contains(&opc) {
        return misc2_fp(w, scalar);
    }
    if scalar {
        return misc2_scalar(u, sz, opc, d, n);
    }
    let ne = lanes(q, sz);
    let t = vu(sz);
    let s = vs(sz);

    if opc == 0 || (opc == 1 && u == 0) {
        let gsz = match (u, opc) {
            (0, 0) => 3,
            (1, 0) => 2,
            (0, 1) => 1,
            _ => return Err(Unsupported("rev".to_string())),
        };
        if sz >= gsz {
            return Err(Unsupported("rev".to_string()));
        }
        let es = 1u32 << sz;
        let gb = 1u32 << gsz;
        let mut idx = Vec::with_capacity(16);
        for i in 0..16u32 {
            let g = (i / gb) * gb;
            let o = i % gb;
            let e = o / es;
            let b = o % es;
            idx.push(g + (gb / es - 1 - e) * es + b);
        }
        let v = vr("vu8", n);
        return Ok(vwr("vu8", q, d, &shuf(&v, &v, &idx)));
    }
    if sz == 3 && q == 0 && !matches!(opc, 0b10010 | 0b10100 | 0b10011) {
        return Err(Unsupported("misc 1d".to_string()));
    }
    if opc == 2 || opc == 6 {
        if sz == 3 {
            return Err(Unsupported("addlp size".to_string()));
        }
        return Ok(format!(
            "sl_addlp(c, {u}, {}, {q}, {sz}, {d}, {n});",
            u32::from(opc == 6)
        ));
    }
    if opc == 3 {
        return Ok(same(&lop(if u != 0 { "USQADD" } else { "SUQADD" }, 0), sz, ne, d, n, -1, 0, -1));
    }
    if opc == 4 {
        if sz == 3 {
            return Err(Unsupported("clz size".to_string()));
        }
        return Ok(same(&lop(if u != 0 { "CLZ" } else { "CLS" }, 0), sz, ne, d, n, -1, 0, -1));
    }
    if opc == 5 {
        if u == 0 {
            if sz != 0 {
                return Err(Unsupported("cnt size".to_string()));
            }
            return Ok(same(&lop("CNT", 0), 0, ne, d, n, -1, 0, -1));
        }
        if sz == 0 {
            return Ok(vwr("vu64", q, d, &format!("~{}", vr("vu64", n))));
        }
        if sz == 1 {
            return Ok(same(&lop("RBIT", 0), 0, lanes(q, 0), d, n, -1, 0, -1));
        }
        return Err(Unsupported("not/rbit size".to_string()));
    }
    if opc == 7 {
        return Ok(same(&lop(if u != 0 { "SQNEG" } else { "SQABS" }, 0), sz, ne, d, n, -1, 0, -1));
    }
    let a = vr(t, n);
    let sa = vr(s, n);
    if opc == 8 {
        return Ok(vwr(t, q, d, &format!("({t})({sa} {} 0)", if u != 0 { ">=" } else { ">" })));
    }
    if opc == 9 {
        return Ok(vwr(t, q, d, &format!("({t})({sa} {} 0)", if u != 0 { "<=" } else { "==" })));
    }
    if opc == 10 && u == 0 {
        return Ok(vwr(t, q, d, &format!("({t})({sa} < 0)")));
    }
    if opc == 11 {
        if u != 0 {
            return Ok(vwr(t, q, d, &format!("-{a}")));
        }
        let sh = (8u32 << sz) - 1;
        return Ok(vwr(
            t,
            q,
            d,
            &format!("(({t}){sa} ^ ({t})({sa} >> {sh})) - ({t})({sa} >> {sh})"),
        ));
    }
    if opc == 0b10010 || opc == 0b10100 {
        if sz == 3 {
            return Err(Unsupported("xtn size".to_string()));
        }
        let op = match (opc, u) {
            (0b10010, 0) => "XTN",
            (0b10010, 1) => "SQXTUN",
            (0b10100, 0) => "SQXTN",
            _ => "UQXTN",
        };
        let ne = 8u32 >> sz;
        return Ok(sl_gen(&lop(op, 0), sz, ne, d, sz, q * ne, q, n, sz + 1, 0, -1, 0, 0, -1, 0));
    }
    if opc == 0b10011 && u != 0 {
        if sz == 3 {
            return Err(Unsupported("shll size".to_string()));
        }
        let ne = 8u32 >> sz;
        return Ok(sl_gen(&lop("SHLL", 0), sz, ne, d, sz + 1, 0, 0, n, sz, q * ne, -1, 0, 0, -1, 0));
    }
    Err(Unsupported("misc2 opcode".to_string()))
}

fn misc2_scalar(u: u32, sz: u32, opc: u32, d: u32, n: u32) -> LiftResult<String> {
    if opc == 3 {
        return Ok(same(&lop(if u != 0 { "USQADD" } else { "SUQADD" }, 0), sz, 1, d, n, -1, 0, -1));
    }
    if opc == 7 {
        return Ok(same(&lop(if u != 0 { "SQNEG" } else { "SQABS" }, 0), sz, 1, d, n, -1, 0, -1));
    }
    if opc == 0b10010 || opc == 0b10100 {
        if sz == 3 || (opc == 0b10010 && u == 0) {
            return Err(Unsupported("scalar xtn".to_string()));
        }
        let op = match (opc, u) {
            (0b10010, 1) => "SQXTUN",
            (0b10100, 0) => "SQXTN",
            _ => "UQXTN",
        };
        return Ok(sl_gen(&lop(op, 0), sz, 1, d, sz, 0, 0, n, sz + 1, 0, -1, 0, 0, -1, 0));
    }
    if sz != 3 {
        return Err(Unsupported("scalar misc size".to_string()));
    }
    let a = format!("VS64({n})");
    let sa = format!("(int64_t)VS64({n})");
    match opc {
        8 => Ok(format!("c->v[{d}] = ({sa} {} 0) ? ~0ull : 0;", if u != 0 { ">=" } else { ">" })),
        9 => Ok(format!("c->v[{d}] = ({sa} {} 0) ? ~0ull : 0;", if u != 0 { "<=" } else { "==" })),
        10 if u == 0 => Ok(format!("c->v[{d}] = ({sa} < 0) ? ~0ull : 0;")),
        11 => {
            if u != 0 {
                Ok(format!("c->v[{d}] = (uint64_t)-{a};"))
            } else {
                Ok(format!("c->v[{d}] = ({sa} < 0) ? (uint64_t)-{a} : {a};"))
            }
        }
        _ => Err(Unsupported("scalar misc opcode".to_string())),
    }
}

fn misc2_fp(w: u32, scalar: bool) -> LiftResult<String> {
    let q = bits(w, 30, 1);
    let u = bits(w, 29, 1);
    let a_ = bits(w, 23, 1);
    let sz = bits(w, 22, 1);
    let opc = bits(w, 12, 5);
    let n = bits(w, 5, 5);
    let d = bits(w, 0, 5);
    let ft = &FT[sz as usize];

    if opc == 0b10110 || opc == 0b10111 {
        if a_ != 0 {
            return Err(Unsupported("fcvtn a".to_string()));
        }
        if opc == 0b10110 && u != 0 {
            if sz == 0 {
                return Err(Unsupported("fcvtxn size".to_string()));
            }
            if scalar {
                return Ok(format!("FP_SETS({d}, simd_d2s_odd(c, VSF64({n})));"));
            }
            return Ok(format!("sv_fcvtn(c, 1, {q}, 1, {d}, {n});"));
        }
        if scalar || u != 0 {
            return Err(Unsupported("fcvtn/l".to_string()));
        }
        if opc == 0b10110 {
            return Ok(format!("sv_fcvtn(c, {sz}, {q}, 0, {d}, {n});"));
        }
        return Ok(format!("sv_fcvtl(c, {sz}, {q}, {d}, {n});"));
    }
    if !scalar && sz != 0 && q == 0 {
        return Err(Unsupported("fp misc 2d Q".to_string()));
    }
    let x = vq(ft.vt, q, n);
    if (0b01100..=0b01111).contains(&opc) {
        if a_ == 0 {
            return Err(Unsupported("fp16 misc".to_string()));
        }
        if opc == 0b01111 {
            if scalar {
                return Err(Unsupported("scalar fabs".to_string()));
            }
            let mask = if sz == 0 {
                "0x80000000u"
            } else {
                "0x8000000000000000ull"
            };
            let expr = if u != 0 {
                format!("{} ^ {mask}", vr(ft.vu, n))
            } else {
                format!("{} & ~{mask}", vr(ft.vu, n))
            };
            return Ok(vwr(ft.vu, q, d, &expr));
        }
        let (op, swap) = match (opc, u) {
            (0b01100, 0) => (2, false),
            (0b01100, 1) => (1, false),
            (0b01101, 0) => (0, false),
            (0b01101, 1) => (1, true),
            (0b01110, 0) => (2, true),
            _ => return Err(Unsupported("fcm zero".to_string())),
        };
        if scalar {
            let mut aa = format!("({}){{{}({n})}}", ft.vt, ft.sf);
            let mut bb = format!("({}){{}}", ft.vt);
            if swap {
                std::mem::swap(&mut aa, &mut bb);
            }
            return Ok(format!(
                "c->v[{d}] = ({})vcmp_{}(c, {op}, {aa}, {bb})[0];",
                ut(2 + sz),
                ft.f
            ));
        }
        let mut aa = x;
        let mut bb = format!("({}){{}}", ft.vt);
        if swap {
            std::mem::swap(&mut aa, &mut bb);
        }
        return Ok(vwr(ft.vu, q, d, &format!("vcmp_{}(c, {op}, {aa}, {bb})", ft.f)));
    }
    if opc == 0b11111 {
        if a_ == 0 {
            return Err(Unsupported("fp misc 11111".to_string()));
        }
        if u != 0 {
            if scalar {
                return Err(Unsupported("scalar fsqrt".to_string()));
            }
            return Ok(format!(
                "SV_FOP_{}(FOP_SQRT, {q}, {d}, {x}, {x}, ({}){{}});",
                ft.f_up, ft.vt
            ));
        }
        if !scalar {
            return Err(Unsupported("vector frecpx".to_string()));
        }
        return Ok(format!("{}({d}, recpx_{}(c, {}({n})));", ft.set, ft.f, ft.sf));
    }
    if opc == 0b11000 || opc == 0b11001 {
        if scalar {
            return Err(Unsupported("scalar frint".to_string()));
        }
        let rm = match (u, a_, opc & 1) {
            (0, 0, 0) => 0,
            (0, 0, 1) => 2,
            (0, 1, 0) => 1,
            (0, 1, 1) => 3,
            (1, 0, 0) => 4,
            (1, 0, 1) => 5,
            (1, 1, 1) => 6,
            _ => return Err(Unsupported("frint".to_string())),
        };
        return Ok(vwr(ft.vt, q, d, &format!("vfrint_{}(c, {x}, {rm})", ft.f)));
    }
    if opc == 0b11010 || opc == 0b11011 || (opc == 0b11100 && a_ == 0) {
        let rm = match (opc, a_) {
            (0b11010, 0) => 0,
            (0b11010, 1) => 1,
            (0b11011, 0) => 2,
            (0b11011, 1) => 3,
            _ => 4,
        };
        if scalar {
            return Ok(format!(
                "c->v[{d}] = ({})toint_{}(c, {}({n}), {rm}, 0, {}, {u});",
                ut(2 + sz),
                ft.f,
                ft.sf,
                32u32 << sz
            ));
        }
        return Ok(vwr(ft.vu, q, d, &format!("vtoint_{}(c, {x}, {rm}, 0, {u})", ft.f)));
    }
    if opc == 0b11100 {
        if scalar || sz != 0 {
            return Err(Unsupported("urecpe".to_string()));
        }
        return Ok(same(
            &lop(if u != 0 { "URSQRTE" } else { "URECPE" }, 0),
            2,
            lanes(q, 2),
            d,
            n,
            -1,
            0,
            -1,
        ));
    }
    if opc == 0b11101 {
        if a_ == 0 {
            if scalar {
                return Ok(format!(
                    "{}({d}, fromint_{}(c, {}({n}), {}, {u}, 0));",
                    ft.set,
                    ft.f,
                    ft.su,
                    32u32 << sz
                ));
            }
            return Ok(vwr(
                ft.vt,
                q,
                d,
                &format!("vfromint_{}(c, {}, 0, {u})", ft.f, vr(ft.vu, n)),
            ));
        }
        let fn_kind = if u != 0 { "rsqrte" } else { "recpe" };
        if scalar {
            return Ok(format!("{}({d}, {fn_kind}_{}(c, {}({n})));", ft.set, ft.f, ft.sf));
        }
        return Ok(vwr(ft.vt, q, d, &format!("v{fn_kind}_{}(c, {x})", ft.f)));
    }
    Err(Unsupported("fp misc opcode".to_string()))
}

// ---------------------------------------------------------------- across lanes / pairwise

fn across(w: u32) -> LiftResult<String> {
    let q = bits(w, 30, 1);
    let u = bits(w, 29, 1);
    let sz = bits(w, 22, 2);
    let opc = bits(w, 12, 5);
    let n = bits(w, 5, 5);
    let d = bits(w, 0, 5);

    if opc == 0b01100 || opc == 0b01111 {
        if u == 0 {
            return Err(Unsupported("fp16 across".to_string()));
        }
        if q == 0 || (sz & 1) != 0 {
            return Err(Unsupported("fp across size".to_string()));
        }
        let fop = match (opc, sz >> 1) {
            (0b01100, 0) => "FOP_MAXNM",
            (0b01100, 1) => "FOP_MINNM",
            (0b01111, 0) => "FOP_MAX",
            _ => "FOP_MIN",
        };
        return Ok(format!("sv_fred_s(c, {fop}, {d}, {n});"));
    }
    let op = match opc {
        0b00011 => 1,
        0b01010 => 2,
        0b11010 => 3,
        0b11011 => 0,
        _ => return Err(Unsupported("across".to_string())),
    };
    if (op == 0 && u != 0) || sz == 3 || (sz == 2 && q == 0) {
        return Err(Unsupported("across".to_string()));
    }
    Ok(format!("sl_across(c, {op}, {u}, {q}, {sz}, {d}, {n});"))
}

fn scalar_pairwise(w: u32) -> LiftResult<String> {
    let u = bits(w, 29, 1);
    let sz = bits(w, 22, 2);
    let opc = bits(w, 12, 5);
    let n = bits(w, 5, 5);
    let d = bits(w, 0, 5);

    if u == 0 {
        if opc == 0b11011 && sz == 3 {
            return Ok(format!("c->v[{d}] = (uint64_t)(VS64({n}) + VHI64({n}));"));
        }
        return Err(Unsupported("scalar pairwise".to_string()));
    }
    let fop = match (opc, sz >> 1) {
        (0b01100, 0) => "FOP_MAXNM",
        (0b01100, 1) => "FOP_MINNM",
        (0b01101, 0) => "FOP_ADD",
        (0b01111, 0) => "FOP_MAX",
        (0b01111, 1) => "FOP_MIN",
        _ => return Err(Unsupported("scalar fp pairwise".to_string())),
    };
    let ft = &FT[(sz & 1) as usize];
    let v = vr(ft.vt, n);
    Ok(format!("{}({d}, pair_{}(c, {fop}, {v}[0], {v}[1]));", ft.set, ft.f))
}

// ---------------------------------------------------------------- modified immediate

fn modimm(w: u32) -> LiftResult<String> {
    let q = bits(w, 30, 1);
    let op = bits(w, 29, 1);
    let cmode = bits(w, 12, 4);
    let o2 = bits(w, 11, 1);
    let d = bits(w, 0, 5);
    let imm8 = (bits(w, 16, 3) << 5) | bits(w, 5, 5);

    if o2 != 0 {
        return Err(Unsupported("fmov half imm".to_string()));
    }
    if cmode == 15 && op != 0 && q == 0 {
        return Err(Unsupported("fmov 1d".to_string()));
    }
    let mut imm = simd_expand_imm(op, cmode, imm8);
    if (cmode < 8 && (cmode & 1) != 0) || ((8..12).contains(&cmode) && (cmode & 1) != 0) {
        if op != 0 {
            imm = !imm;
            return Ok(vwr("vu64", q, d, &format!("{} & {}", vr("vu64", d), hx(imm))));
        }
        return Ok(vwr("vu64", q, d, &format!("{} | {}", vr("vu64", d), hx(imm))));
    }
    if op != 0 && cmode != 14 && cmode != 15 {
        imm = !imm;
    }
    let v: u128 = if q != 0 {
        (imm as u128) | ((imm as u128) << 64)
    } else {
        imm as u128
    };
    Ok(format!("c->v[{d}] = {};", u128_lit(v)))
}

fn frsqrte_h(w: u32) -> String {
    let q = bits(w, 30, 1);
    let n = bits(w, 5, 5);
    let d = bits(w, 0, 5);
    vwr("vu16", q, d, &format!("vfromint_h_rsqrte(c, {})", vq("vu16", q, n)))
}

// ---------------------------------------------------------------- shift by immediate

fn shift_imm(w: u32, scalar: bool) -> LiftResult<String> {
    let mut q = bits(w, 30, 1);
    let u = bits(w, 29, 1);
    let immh = bits(w, 19, 4);
    let immb = bits(w, 16, 3);
    let opc = bits(w, 11, 5);
    let n = bits(w, 5, 5);
    let d = bits(w, 0, 5);

    if immh == 0 {
        return Err(Unsupported("shift immh".to_string()));
    }
    let sz = 31 - immh.leading_zeros();
    let es = 8u32 << sz;
    let ih = (immh << 3) | immb;
    let rsh = 2 * es - ih;
    let lsh = ih - es;
    if scalar {
        q = 1;
    }
    let ne = if scalar { 1 } else { lanes(q, sz) };
    let narrow = (0b10000..=0b10011).contains(&opc);

    if opc == 0b11100 || opc == 0b11111 {
        if sz < 2 {
            return Err(Unsupported("fp16 fixed".to_string()));
        }
        if sz == 3 && q == 0 {
            return Err(Unsupported("fixed 1d".to_string()));
        }
        let ft = &FT[(sz - 2) as usize];
        let fb = rsh;
        if opc == 0b11100 {
            if scalar {
                return Ok(format!(
                    "{}({d}, fromint_{}(c, {}({n}), {es}, {u}, {fb}));",
                    ft.set, ft.f, ft.su
                ));
            }
            return Ok(vwr(
                ft.vt,
                q,
                d,
                &format!("vfromint_{}(c, {}, {fb}, {u})", ft.f, vr(ft.vu, n)),
            ));
        }
        if scalar {
            return Ok(format!(
                "c->v[{d}] = ({})toint_{}(c, {}({n}), 3, {fb}, {es}, {u});",
                ut(sz),
                ft.f,
                ft.sf
            ));
        }
        return Ok(vwr(
            ft.vu,
            q,
            d,
            &format!("vtoint_{}(c, {}, 3, {fb}, {u})", ft.f, vq(ft.vt, q, n)),
        ));
    }

    if narrow {
        if sz == 3 {
            return Err(Unsupported("narrow shift size".to_string()));
        }
        let ne = if scalar { 1 } else { 8u32 >> sz };
        let (op_name, op_u) = match (opc, u) {
            (0b10000, 0) => ("SHRN", 0),
            (0b10001, 0) => ("RSHRN", 0),
            (0b10000, 1) => ("QSHRUN", 0),
            (0b10001, 1) => ("QRSHRUN", 0),
            (0b10010, 0) => ("QSHRN", 0),
            (0b10010, 1) => ("QSHRN", 1),
            (0b10011, 0) => ("QRSHRN", 0),
            _ => ("QRSHRN", 1),
        };
        if scalar && (op_name == "SHRN" || op_name == "RSHRN") {
            return Err(Unsupported("scalar shrn".to_string()));
        }
        let part = if scalar { 0 } else { q };
        return Ok(sl_gen(
            &lop(op_name, op_u),
            sz,
            ne,
            d,
            sz,
            part * ne,
            part,
            n,
            sz + 1,
            0,
            -1,
            0,
            0,
            -1,
            rsh as u64,
        ));
    }

    if opc == 0b10100 {
        if scalar || sz == 3 {
            return Err(Unsupported("sshll".to_string()));
        }
        let ne = 8u32 >> sz;
        return Ok(sl_gen(
            &lop("SHLLI", u),
            sz,
            ne,
            d,
            sz + 1,
            0,
            0,
            n,
            sz,
            q * ne,
            -1,
            0,
            0,
            -1,
            lsh as u64,
        ));
    }

    if sz == 3 && q == 0 {
        return Err(Unsupported("shift 1d".to_string()));
    }
    if scalar && sz != 3 && opc != 0b01100 && opc != 0b01110 {
        return Err(Unsupported("scalar shift size".to_string()));
    }
    let t = vu(sz);
    let s = vs(sz);
    match opc {
        0 | 2 => {
            let mut e = if u != 0 {
                if rsh >= es {
                    format!("({t}){{}}")
                } else {
                    format!("({} >> {rsh})", vr(t, n))
                }
            } else {
                format!("({t})({} >> {})", vr(s, n), rsh.min(es - 1))
            };
            if opc == 2 {
                e = format!("{} + {e}", vr(t, d));
            }
            if !scalar {
                Ok(vwr(t, q, d, &e))
            } else {
                Ok(format!("c->v[{d}] = (uint64_t)(({e})[0]);"))
            }
        }
        4 | 6 => Ok(same(
            &lop(if opc == 4 { "RSHRI" } else { "RSRAI" }, u),
            sz,
            ne,
            d,
            n,
            -1,
            rsh as u64,
            -1,
        )),
        8 => {
            if u == 0 {
                return Err(Unsupported("sri U".to_string()));
            }
            Ok(same(&lop("SRI", 0), sz, ne, d, n, -1, rsh as u64, -1))
        }
        10 => {
            if u != 0 {
                return Ok(same(&lop("SLI", 0), sz, ne, d, n, -1, lsh as u64, -1));
            }
            let e = format!("{} << {lsh}", vr(t, n));
            if !scalar {
                Ok(vwr(t, q, d, &e))
            } else {
                Ok(format!("c->v[{d}] = (uint64_t)(({e})[0]);"))
            }
        }
        12 => {
            if u == 0 {
                return Err(Unsupported("sqshlu U".to_string()));
            }
            Ok(same(&lop("QSHLUI", 0), sz, ne, d, n, -1, lsh as u64, -1))
        }
        14 => Ok(same(&lop("QSHLI", u), sz, ne, d, n, -1, lsh as u64, -1)),
        _ => Err(Unsupported("shift imm opcode".to_string())),
    }
}

// ---------------------------------------------------------------- indexed element

fn indexed(w: u32, scalar: bool) -> LiftResult<String> {
    let q = bits(w, 30, 1);
    let u = bits(w, 29, 1);
    let sz = bits(w, 22, 2);
    let l = bits(w, 21, 1);
    let m_bit = bits(w, 20, 1);
    let rm = bits(w, 16, 4);
    let opc = bits(w, 12, 4);
    let h = bits(w, 11, 1);
    let n = bits(w, 5, 5);
    let d = bits(w, 0, 5);

    let fp = matches!(opc, 1 | 5 | 9) && !(u != 0 && opc != 9);
    if fp {
        if sz < 2 {
            return Err(Unsupported("fp16 indexed".to_string()));
        }
        let fsz = sz & 1;
        let idx = if fsz != 0 {
            if l != 0 {
                return Err(Unsupported("indexed L".to_string()));
            }
            h
        } else {
            (h << 1) | l
        };
        let m = (m_bit << 4) | rm;
        if !scalar && fsz != 0 && q == 0 {
            return Err(Unsupported("indexed 2d Q".to_string()));
        }
        let ft = &FT[fsz as usize];
        if scalar {
            let el = format!("{}[{idx}]", vr(ft.vt, m));
            if opc == 9 {
                return Ok(format!(
                    "{}({d}, op_{}(c, {}, {}({n}), {el}, 0));",
                    ft.set,
                    ft.f,
                    if u != 0 { "FOP_MULX" } else { "FOP_MUL" },
                    ft.sf
                ));
            }
            let x = if opc == 1 {
                format!("{}({n})", ft.sf)
            } else {
                format!("neg_{}({}({n}))", ft.f, ft.sf)
            };
            return Ok(format!(
                "{}({d}, op_{}(c, FOP_MADD, {}({d}), {x}, {el}));",
                ft.set, ft.f, ft.sf
            ));
        }
        let el = format!("vsplat_{}({}, {idx}, {q})", ft.f, vr(ft.vt, m));
        if opc == 9 {
            return Ok(format!(
                "SV_FOP_{}({}, {q}, {d}, {}, {el}, ({}){{}});",
                ft.f_up,
                if u != 0 { "FOP_MULX" } else { "FOP_MUL" },
                vq(ft.vt, q, n),
                ft.vt
            ));
        }
        let x = if opc == 1 {
            vq(ft.vt, q, n)
        } else {
            format!("vneg_{}({})", ft.f, vq(ft.vt, q, n))
        };
        return Ok(format!(
            "SV_FOP_{}(FOP_MADD, {q}, {d}, {}, {x}, {el});",
            ft.f_up,
            vq(ft.vt, q, d)
        ));
    }

    let (idx, m) = if sz == 1 {
        ((h << 2) | (l << 1) | m_bit, rm)
    } else if sz == 2 {
        ((h << 1) | l, (m_bit << 4) | rm)
    } else {
        return Err(Unsupported("indexed size".to_string()));
    };
    let t = vu(sz);
    if scalar {
        let op = match (u, opc) {
            (0, 3) => "SQDMLAL",
            (0, 7) => "SQDMLSL",
            (0, 11) => "SQDMULL",
            (0, 12) => "SQDMULH",
            (0, 13) => "SQRDMULH",
            _ => return Err(Unsupported("scalar indexed".to_string())),
        };
        let szd = if op == "SQDMULH" || op == "SQRDMULH" {
            sz
        } else {
            sz + 1
        };
        return Ok(sl_gen(&lop(op, 0), sz, 1, d, szd, 0, 0, n, sz, 0, m as i32, sz, 0, idx as i32, 0));
    }

    let ne = lanes(q, sz);
    let vm = vr(t, m);
    let el = shuf(&vm, &vm, &vec![idx; (16usize) >> sz]);
    if (u, opc) == (0, 8) {
        return Ok(vwr(t, q, d, &format!("{} * {el}", vr(t, n))));
    }
    if (u, opc) == (1, 0) || (u, opc) == (1, 4) {
        return Ok(vwr(
            t,
            q,
            d,
            &format!("{} {} {} * {el}", vr(t, d), if opc == 0 { "+" } else { "-" }, vr(t, n)),
        ));
    }
    if (u, opc) == (0, 12) || (u, opc) == (0, 13) {
        return Ok(same(
            &lop(if opc == 12 { "SQDMULH" } else { "SQRDMULH" }, 0),
            sz,
            ne,
            d,
            n,
            m as i32,
            0,
            idx as i32,
        ));
    }
    let lng = match opc {
        2 => "MLAL",
        6 => "MLSL",
        10 => "MULL",
        3 => "SQDMLAL",
        7 => "SQDMLSL",
        11 => "SQDMULL",
        _ => return Err(Unsupported("indexed opcode".to_string())),
    };
    let is_sq = lng.starts_with("SQ");
    if u != 0 && is_sq {
        return Err(Unsupported("indexed opcode".to_string()));
    }
    let ne = 8u32 >> sz;
    let u_flag = if is_sq { 0 } else { u };
    Ok(sl_gen(&lop(lng, u_flag), sz, ne, d, sz + 1, 0, 0, n, sz, q * ne, m as i32, sz, 0, idx as i32, 0))
}

// ---------------------------------------------------------------- scalar FP

fn ftype(w: u32) -> LiftResult<usize> {
    let t = bits(w, 22, 2);
    if t > 1 {
        return Err(Unsupported("fp type".to_string()));
    }
    Ok(t as usize)
}

fn fp_dp3(w: u32) -> LiftResult<String> {
    let tb = bits(w, 22, 2);
    let o1 = bits(w, 21, 1);
    let o0 = bits(w, 15, 1);
    let d = bits(w, 0, 5);
    let n = bits(w, 5, 5);
    let m = bits(w, 16, 5);
    let a = bits(w, 10, 5);
    let na = o1;
    let nn = o1 ^ o0;
    if tb == 3 {
        let xa = if na != 0 {
            format!("neg_s(simd_h2s(c, VS16({a})))")
        } else {
            format!("simd_h2s(c, VS16({a}))")
        };
        let xn = if nn != 0 {
            format!("neg_s(simd_h2s(c, VS16({n})))")
        } else {
            format!("simd_h2s(c, VS16({n}))")
        };
        return Ok(format!(
            "c->v[{d}] = simd_s2h(c, op_s(c, FOP_MADD, {xa}, {xn}, simd_h2s(c, VS16({m}))));"
        ));
    }
    let t = ftype(w)?;
    Ok(format!("fp_fma_{}(c, {na}, {nn}, {d}, {n}, {m}, {a});", FT[t].f))
}

fn fp_dp2(w: u32) -> LiftResult<String> {
    let tb = bits(w, 22, 2);
    let opc = bits(w, 12, 4);
    let d = bits(w, 0, 5);
    let n = bits(w, 5, 5);
    let m = bits(w, 16, 5);
    let fop = match opc {
        0 => "FOP_MUL",
        1 => "FOP_DIV",
        2 => "FOP_ADD",
        3 => "FOP_SUB",
        4 => "FOP_MAX",
        5 => "FOP_MIN",
        6 => "FOP_MAXNM",
        7 => "FOP_MINNM",
        8 => "FOP_NMUL",
        _ => return Err(Unsupported("fp dp2".to_string())),
    };
    if tb == 3 {
        return Ok(format!(
            "c->v[{d}] = simd_s2h(c, op_s(c, {fop}, simd_h2s(c, VS16({n})), simd_h2s(c, VS16({m})), 0));"
        ));
    }
    let t = ftype(w)?;
    Ok(format!("fp_op_{}(c, {fop}, {d}, {n}, {m});", FT[t].f))
}

fn fp_dp1(w: u32) -> LiftResult<String> {
    let t = bits(w, 22, 2);
    let opc = bits(w, 15, 6);
    let d = bits(w, 0, 5);
    let n = bits(w, 5, 5);

    if t == 3 {
        return match opc {
            0 => Ok(format!("c->v[{d}] = VS16({n});")),
            1 => Ok(format!("c->v[{d}] = VS16({n}) & 0x7fffu;")),
            2 => Ok(format!("c->v[{d}] = VS16({n}) ^ 0x8000u;")),
            3 => Ok(format!(
                "c->v[{d}] = simd_s2h(c, op_s(c, FOP_SQRT, simd_h2s(c, VS16({n})), simd_h2s(c, VS16({n})), 0));"
            )),
            4 => Ok(format!("FP_SETS({d}, simd_h2s(c, VS16({n})));")),
            5 => Ok(format!("FP_SETD({d}, simd_h2d(c, VS16({n})));")),
            8 | 9 | 10 | 11 | 12 | 14 | 15 => {
                let rm = match opc {
                    8 => 0,
                    9 => 1,
                    10 => 2,
                    11 => 3,
                    12 => 4,
                    14 => 5,
                    _ => 6,
                };
                Ok(format!(
                    "c->v[{d}] = simd_s2h(c, frint_s(c, simd_h2s(c, VS16({n})), {rm}));"
                ))
            }
            _ => Err(Unsupported("fp16 dp1".to_string())),
        };
    }
    if t == 2 {
        return Err(Unsupported("fp type".to_string()));
    }
    let ft = &FT[t as usize];
    let sign = if t == 0 {
        "0x80000000u"
    } else {
        "0x8000000000000000ull"
    };
    match opc {
        0 => Ok(format!("c->v[{d}] = {}({n});", ft.su)),
        1 => Ok(format!("c->v[{d}] = {}({n}) & ~{sign};", ft.su)),
        2 => Ok(format!("c->v[{d}] = {}({n}) ^ {sign};", ft.su)),
        3 => Ok(format!("fp_op_{}(c, FOP_SQRT, {d}, {n}, {n});", ft.f)),
        4 | 5 | 7 => {
            let to = match opc {
                4 => 0,
                5 => 1,
                _ => 3,
            };
            if to == t {
                return Err(Unsupported("fcvt same".to_string()));
            }
            if to == 3 {
                return Ok(format!(
                    "c->v[{d}] = {}(c, {}({n}));",
                    if t == 0 { "simd_s2h" } else { "simd_dd2h" },
                    ft.sf
                ));
            }
            if to != 0 {
                Ok(format!("FP_SETD({d}, simd_s2d(c, VSF32({n})));"))
            } else {
                Ok(format!("FP_SETS({d}, simd_d2s(c, VSF64({n})));"))
            }
        }
        _ => {
            let rm = match opc {
                8 => 0,
                9 => 1,
                10 => 2,
                11 => 3,
                12 => 4,
                14 => 5,
                15 => 6,
                _ => return Err(Unsupported("fp dp1 opcode".to_string())),
            };
            Ok(format!("{}({d}, frint_{}(c, {}({n}), {rm}));", ft.set, ft.f, ft.sf))
        }
    }
}

fn fp_cmp(w: u32) -> LiftResult<String> {
    let tb = bits(w, 22, 2);
    if bits(w, 14, 2) != 0 || bits(w, 0, 3) != 0 {
        return Err(Unsupported("fcmp op".to_string()));
    }
    let n = bits(w, 5, 5);
    let m = bits(w, 16, 5);
    let zero = bits(w, 3, 1);
    if tb == 3 {
        let b = if zero != 0 {
            "0".to_string()
        } else {
            format!("simd_h2s(c, VS16({m}))")
        };
        return Ok(format!("c->nzcv = cmp_s(c, simd_h2s(c, VS16({n})), {b});"));
    }
    let t = ftype(w)?;
    let ft = &FT[t];
    let b = if zero != 0 {
        "0".to_string()
    } else {
        format!("{}({m})", ft.sf)
    };
    Ok(format!("c->nzcv = cmp_{}(c, {}({n}), {b});", ft.f, ft.sf))
}

fn fp_ccmp(w: u32) -> LiftResult<String> {
    let tb = bits(w, 22, 2);
    let n = bits(w, 5, 5);
    let m = bits(w, 16, 5);
    let cnd = bits(w, 12, 4);
    let nzcv = bits(w, 0, 4);
    if tb == 3 {
        return Ok(format!(
            "c->nzcv = {} ? cmp_s(c, simd_h2s(c, VS16({n})), simd_h2s(c, VS16({m}))) : {};",
            cond_c(cnd),
            hx((nzcv as u64) << 28)
        ));
    }
    let t = ftype(w)?;
    let ft = &FT[t];
    Ok(format!(
        "c->nzcv = {} ? cmp_{}(c, {}({n}), {}({m})) : {};",
        cond_c(cnd),
        ft.f,
        ft.sf,
        ft.sf,
        hx((nzcv as u64) << 28)
    ))
}

fn fp_csel(w: u32) -> LiftResult<String> {
    let tb = bits(w, 22, 2);
    let d = bits(w, 0, 5);
    let n = bits(w, 5, 5);
    let m = bits(w, 16, 5);
    let cnd = bits(w, 12, 4);
    if tb == 3 {
        return Ok(format!(
            "c->v[{d}] = {} ? VS16({n}) : VS16({m});",
            cond_c(cnd)
        ));
    }
    let t = ftype(w)?;
    let su = FT[t].su;
    Ok(format!("c->v[{d}] = {} ? {su}({n}) : {su}({m});", cond_c(cnd)))
}

fn fp_imm(w: u32) -> LiftResult<String> {
    let tb = bits(w, 22, 2);
    if bits(w, 5, 5) != 0 {
        return Err(Unsupported("fmov imm5".to_string()));
    }
    let imm8 = bits(w, 13, 8);
    let d = bits(w, 0, 5);
    if tb == 3 {
        return Ok(format!("c->v[{d}] = {};", hx(vfp_expand_imm(imm8, 16))));
    }
    let t = ftype(w)?;
    Ok(format!("c->v[{d}] = {};", hx(vfp_expand_imm(imm8, 32u32 << t))))
}

fn fp_fixed(w: u32) -> LiftResult<String> {
    let sf = bits(w, 31, 1);
    let t = bits(w, 22, 2);
    let rmode = bits(w, 19, 2);
    let opc = bits(w, 16, 3);
    let scale = bits(w, 10, 6);
    let n = bits(w, 5, 5);
    let d = bits(w, 0, 5);

    if t == 2 {
        return Err(Unsupported("fixed type".to_string()));
    }
    if sf == 0 && scale < 32 {
        return Err(Unsupported("fixed scale".to_string()));
    }
    let fb = 64 - scale;
    let ib = if sf != 0 { 64 } else { 32 };
    if t == 3 {
        if rmode == 0 && (opc == 2 || opc == 3) {
            let src = if sf != 0 { reg_x(n) } else { reg_w(n) };
            return Ok(format!(
                "c->v[{d}] = simd_s2h(c, fromint_s(c, {src}, {ib}, {}, {fb}));",
                opc & 1
            ));
        }
        if rmode == 3 && (opc == 0 || opc == 1) {
            return Ok(set_reg(
                sf,
                d,
                &format!("toint_s(c, simd_h2s(c, VS16({n})), 3, {fb}, {ib}, {opc})"),
                false,
            ));
        }
        return Err(Unsupported("fixed opcode".to_string()));
    }
    let ft = &FT[t as usize];
    if rmode == 0 && (opc == 2 || opc == 3) {
        let src = if sf != 0 { reg_x(n) } else { reg_w(n) };
        return Ok(format!(
            "{}({d}, fromint_{}(c, {src}, {ib}, {}, {fb}));",
            ft.set,
            ft.f,
            opc & 1
        ));
    }
    if rmode == 3 && (opc == 0 || opc == 1) {
        return Ok(set_reg(
            sf,
            d,
            &format!("toint_{}(c, {}({n}), 3, {fb}, {ib}, {opc})", ft.f, ft.sf),
            false,
        ));
    }
    Err(Unsupported("fixed opcode".to_string()))
}

fn fp_int(w: u32) -> LiftResult<String> {
    let sf = bits(w, 31, 1);
    let t = bits(w, 22, 2);
    let rmode = bits(w, 19, 2);
    let opc = bits(w, 16, 3);
    let n = bits(w, 5, 5);
    let d = bits(w, 0, 5);

    if opc == 6 || opc == 7 {
        if t == 2 && sf != 0 && rmode == 1 {
            return if opc == 6 {
                Ok(set_reg(1, d, &format!("VHI64({n})"), false))
            } else {
                Ok(format!("VHI64({d}) = {};", reg_x(n)))
            };
        }
        if t == 3 && rmode == 0 {
            return if opc == 6 {
                Ok(set_reg(sf, d, &format!("VS16({n})"), false))
            } else {
                Ok(format!(
                    "c->v[{d}] = (uint16_t)({});",
                    if sf != 0 { reg_x(n) } else { reg_w(n) }
                ))
            };
        }
        if rmode != 0 || t != sf || t > 1 {
            return Err(Unsupported("fmov general".to_string()));
        }
        if opc == 6 {
            let src = if sf != 0 {
                format!("VS64({n})")
            } else {
                format!("VS32({n})")
            };
            return Ok(set_reg(sf, d, &src, false));
        }
        return Ok(format!(
            "c->v[{d}] = {};",
            if sf != 0 { reg_x(n) } else { reg_w(n) }
        ));
    }
    if t == 2 {
        return Err(Unsupported("fp int type".to_string()));
    }
    let ib = if sf != 0 { 64 } else { 32 };
    if t == 3 {
        if opc == 2 || opc == 3 {
            if rmode != 0 {
                return Err(Unsupported("cvtf rmode".to_string()));
            }
            return Ok(format!(
                "c->v[{d}] = simd_s2h(c, fromint_s(c, {}, {ib}, {}, 0));",
                if sf != 0 { reg_x(n) } else { reg_w(n) },
                opc & 1
            ));
        }
        let rm = if opc == 4 || opc == 5 {
            if rmode != 0 {
                return Err(Unsupported("fcvta rmode".to_string()));
            }
            4
        } else {
            rmode
        };
        return Ok(set_reg(
            sf,
            d,
            &format!("toint_s(c, simd_h2s(c, VS16({n})), {rm}, 0, {ib}, {})", opc & 1),
            false,
        ));
    }
    let ft = &FT[t as usize];
    let ib = if sf != 0 { 64 } else { 32 };
    if opc == 2 || opc == 3 {
        if rmode != 0 {
            return Err(Unsupported("cvtf rmode".to_string()));
        }
        return Ok(format!(
            "{}({d}, fromint_{}(c, {}, {ib}, {}, 0));",
            ft.set,
            ft.f,
            if sf != 0 { reg_x(n) } else { reg_w(n) },
            opc & 1
        ));
    }
    let rm = if opc == 4 || opc == 5 {
        if rmode != 0 {
            return Err(Unsupported("fcvta rmode".to_string()));
        }
        4
    } else {
        rmode
    };
    Ok(set_reg(
        sf,
        d,
        &format!("toint_{}(c, {}({n}), {rm}, 0, {ib}, {})", ft.f, ft.sf, opc & 1),
        false,
    ))
}

// ---------------------------------------------------------------- SIMD loads / stores

pub fn ldst(w: u32, pc: u64) -> LiftResult<String> {
    let rt = bits(w, 0, 5);
    if bits(w, 27, 3) == 0b011 && bits(w, 24, 2) == 0 {
        let opc = bits(w, 30, 2);
        if opc == 3 {
            return Err(Unsupported("ldr literal opc".to_string()));
        }
        let addr = (pc as i64).wrapping_add(sext(bits(w, 5, 19) as u64, 19) * 4) as u64;
        let ld = ["LD32", "LD64", "LD128"][opc as usize];
        return Ok(format!("c->v[{rt}] = {ld}({});", hx(addr)));
    }
    if bits(w, 31, 1) == 0 && matches!(bits(w, 24, 6), 0b001100 | 0b001101) {
        return ldst_struct(w);
    }
    if bits(w, 27, 3) == 0b101 {
        return ldst_pair(w);
    }
    if bits(w, 27, 3) == 0b111 {
        return ldst_reg(w);
    }
    Err(Unsupported(format!("ldst simd {w:08x}")))
}

fn ldst_pair(w: u32) -> LiftResult<String> {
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
    let scale = 2 + opc;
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
    let (ld, st) = match scale {
        2 => ("LD32", "ST32"),
        3 => ("LD64", "ST64"),
        _ => ("LD128", "ST128"),
    };
    let sz = 1u32 << scale;
    let mut lines = vec![format!("uint64_t ea = {ea};")];
    if l != 0 {
        lines.push(format!("u128 a = {ld}(ea), b = {ld}(ea + {sz});"));
        lines.push(format!("c->v[{rt}] = a; c->v[{rt2}] = b;"));
    } else {
        let (v1, v2) = match scale {
            2 => (format!("VS32({rt})"), format!("VS32({rt2})")),
            3 => (format!("VS64({rt})"), format!("VS64({rt2})")),
            _ => (format!("c->v[{rt}]"), format!("c->v[{rt2}]")),
        };
        lines.push(format!("{st}(ea, {v1}); {st}(ea + {sz}, {v2});"));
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
    Ok(format!("{{ {} }}", lines.join(" ")))
}

fn ldst_reg(w: u32) -> LiftResult<String> {
    let size = bits(w, 30, 2);
    let opc = bits(w, 22, 2);
    let rn = bits(w, 5, 5);
    let rt = bits(w, 0, 5);
    let scale = if (opc & 2) != 0 {
        if size != 0 {
            return Err(Unsupported("ldst simd size".to_string()));
        }
        4
    } else {
        size
    };
    let l = opc & 1;
    let base = reg_xs(rn);
    let mut wb: Option<String> = None;

    let ea = match bits(w, 24, 2) {
        1 => format!("{base} + {}", hx((bits(w, 10, 12) as u64) << scale)),
        0 => {
            let kind = bits(w, 10, 2);
            if bits(w, 21, 1) != 0 {
                if kind != 2 {
                    return Err(Unsupported("ldst simd reg kind".to_string()));
                }
                let rm = bits(w, 16, 5);
                let option = bits(w, 13, 3);
                let s = bits(w, 12, 1);
                if !matches!(option, 2 | 3 | 6 | 7) {
                    return Err(Unsupported("ldst simd reg option".to_string()));
                }
                format!("{base} + {}", extend_expr(rm, option, if s != 0 { scale } else { 0 }))
            } else {
                let imm9 = sext(bits(w, 12, 9) as u64, 9);
                let si = if imm9 >= 0 {
                    format!("+ {imm9}")
                } else {
                    format!("- {}", -imm9)
                };
                match kind {
                    0 => format!("{base} {si}"),
                    1 => {
                        wb = Some(format!("{base} {si}"));
                        base.clone()
                    }
                    3 => {
                        wb = Some("ea".to_string());
                        format!("{base} {si}")
                    }
                    _ => return Err(Unsupported("ldst simd unprivileged".to_string())),
                }
            }
        }
        _ => return Err(Unsupported("ldst simd".to_string())),
    };

    let mut parts = vec![format!("uint64_t ea = {ea};")];
    if l != 0 {
        let ld = ["LD8", "LD16", "LD32", "LD64", "LD128"][scale as usize];
        parts.push(format!("c->v[{rt}] = {ld}(ea);"));
    } else {
        let src = match scale {
            0 => format!("VS8({rt})"),
            1 => format!("VS16({rt})"),
            2 => format!("VS32({rt})"),
            3 => format!("VS64({rt})"),
            _ => format!("c->v[{rt}]"),
        };
        let st = ["ST8", "ST16", "ST32", "ST64", "ST128"][scale as usize];
        parts.push(format!("{st}(ea, {src});"));
    }
    if let Some(wb_expr) = wb {
        let dst = if rn == 31 {
            "c->sp".to_string()
        } else {
            format!("c->x[{rn}]")
        };
        parts.push(format!("{dst} = {wb_expr};"));
    }
    Ok(format!("{{ {} }}", parts.join(" ")))
}

fn ldst_struct(w: u32) -> LiftResult<String> {
    let q = bits(w, 30, 1);
    let l = bits(w, 22, 1);
    let post = bits(w, 23, 1);
    let rm = bits(w, 16, 5);
    let rn = bits(w, 5, 5);
    let rt = bits(w, 0, 5);
    let sz = bits(w, 10, 2);

    if post == 0 && rm != 0 {
        return Err(Unsupported("ldst struct rm".to_string()));
    }
    let base = reg_xs(rn);
    let (total, acc) = if bits(w, 24, 1) == 0 {
        if bits(w, 21, 1) != 0 {
            return Err(Unsupported("ldst multiple bit21".to_string()));
        }
        let opc = bits(w, 12, 4);
        let (selem, rpt) = match opc {
            0 => (4u32, 1u32),
            2 => (1, 4),
            4 => (3, 1),
            6 => (1, 3),
            7 => (1, 1),
            8 => (2, 1),
            10 => (1, 2),
            _ => return Err(Unsupported("ldst multiple opcode".to_string())),
        };
        if sz == 3 && q == 0 && selem > 1 {
            return Err(Unsupported("ldst multiple 1d".to_string()));
        }
        let total = (8u32 << q) * selem * rpt;
        let acc = if selem == 1 {
            let step = if q != 0 { 16 } else { 8 };
            let mut stmts = Vec::with_capacity(rpt as usize);
            for i in 0..rpt {
                let r = (rt + i) % 32;
                let off = i * step;
                if l != 0 {
                    stmts.push(format!(
                        "c->v[{r}] = {}(ea + {off});",
                        if q != 0 { "LD128" } else { "LD64" }
                    ));
                } else if q != 0 {
                    stmts.push(format!("ST128(ea + {off}, c->v[{r}]);"));
                } else {
                    stmts.push(format!("ST64(ea + {off}, VS64({r}));"));
                }
            }
            stmts.join(" ")
        } else {
            format!(
                "sl_{}(c, {q}, {sz}, {selem}, {rpt}, {rt}, ea);",
                if l != 0 { "ldm" } else { "stm" }
            )
        };
        (total, acc)
    } else {
        let opc = bits(w, 13, 3);
        let s = bits(w, 12, 1);
        let r = bits(w, 21, 1);
        let mut scale = opc >> 1;
        let selem = (((opc & 1) << 1) | r) + 1;
        if scale == 3 {
            if l == 0 || s != 0 {
                return Err(Unsupported("ldnr".to_string()));
            }
            let total = selem << sz;
            let acc = format!("sl_ldr(c, {q}, {sz}, {selem}, {rt}, ea);");
            (total, acc)
        } else {
            let idx = if scale == 0 {
                (q << 3) | (s << 2) | sz
            } else if scale == 1 {
                if (sz & 1) != 0 {
                    return Err(Unsupported("ld1 h size".to_string()));
                }
                (q << 2) | (s << 1) | (sz >> 1)
            } else {
                if (sz & 2) != 0 {
                    return Err(Unsupported("ld1 s size".to_string()));
                }
                if (sz & 1) != 0 {
                    if s != 0 {
                        return Err(Unsupported("ld1 d S".to_string()));
                    }
                    scale = 3;
                    q
                } else {
                    (q << 1) | s
                }
            };
            let total = selem << scale;
            let acc = format!(
                "sl_{}(c, {scale}, {selem}, {idx}, {rt}, ea);",
                if l != 0 { "lds" } else { "sts" }
            );
            (total, acc)
        }
    };

    let mut parts = vec![format!("uint64_t ea = {base};"), acc];
    if post != 0 {
        let dst = if rn == 31 {
            "c->sp".to_string()
        } else {
            format!("c->x[{rn}]")
        };
        if rm == 31 {
            parts.push(format!("{dst} = ea + {total};"));
        } else {
            parts.push(format!("{dst} = ea + {};", reg_x(rm)));
        }
    }
    Ok(format!("{{ {} }}", parts.join(" ")))
}

// ---------------------------------------------------------------- CRC32

pub fn crc(w: u32) -> LiftResult<String> {
    let sf = bits(w, 31, 1);
    let rm = bits(w, 16, 5);
    let c_bit = bits(w, 12, 1);
    let sz = bits(w, 10, 2);
    let rn = bits(w, 5, 5);
    let rd = bits(w, 0, 5);
    if (sz == 3) != (sf != 0) {
        return Err(Unsupported("crc size".to_string()));
    }
    let val = if sz == 3 { reg_x(rm) } else { reg_w(rm) };
    Ok(set_reg(
        0,
        rd,
        &format!(
            "{}({}, {val}, {})",
            if c_bit != 0 { "CRC32C" } else { "CRC32" },
            reg_w(rn),
            1u32 << sz
        ),
        false,
    ))
}

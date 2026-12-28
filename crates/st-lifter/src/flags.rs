//! Function-local lazy NZCV (`Flags F`) reaching-definitions pass.
//! Exact 1-to-1 port of `recomp/flags.py` without regex overhead.

use anyhow::{Result, bail};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FlagKind {
    Sub32,
    Sub64,
    Add32,
    Add64,
    Logic32,
    Logic64,
    Nz,
}

impl FlagKind {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            FlagKind::Sub32 => "sub32",
            FlagKind::Sub64 => "sub64",
            FlagKind::Add32 => "add32",
            FlagKind::Add64 => "add64",
            FlagKind::Logic32 => "logic32",
            FlagKind::Logic64 => "logic64",
            FlagKind::Nz => "nz",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlagEffect {
    pub reads: bool,
    pub writes: Option<FlagKind>,
}

#[inline]
fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

#[inline]
fn word_boundary_before(bytes: &[u8], pos: usize) -> bool {
    pos == 0 || !is_word_byte(bytes[pos - 1])
}

/// Match `COND_([A-Z]{2})(c)` at `pos`.
fn match_cond_at(bytes: &[u8], pos: usize) -> Option<[u8; 2]> {
    if pos + 10 > bytes.len() {
        return None;
    }
    if &bytes[pos..pos + 5] == b"COND_"
        && bytes[pos + 5].is_ascii_uppercase()
        && bytes[pos + 6].is_ascii_uppercase()
        && &bytes[pos + 7..pos + 10] == b"(c)"
    {
        Some([bytes[pos + 5], bytes[pos + 6]])
    } else {
        None
    }
}

/// Match `\b(subs|adds|logic)(32|64)(c, ` at `pos`. Returns `(len, FlagKind)`.
fn match_kind_def_at(bytes: &[u8], pos: usize) -> Option<(usize, FlagKind)> {
    if !word_boundary_before(bytes, pos) {
        return None;
    }
    let rest = &bytes[pos..];
    let (op_len, is_sub, is_add) = if rest.starts_with(b"subs") {
        (4, true, false)
    } else if rest.starts_with(b"adds") {
        (4, false, true)
    } else if rest.starts_with(b"logic") {
        (5, false, false)
    } else {
        return None;
    };
    let tail = &rest[op_len..];
    let is_64 = if tail.starts_with(b"64(c, ") {
        true
    } else if tail.starts_with(b"32(c, ") {
        false
    } else {
        return None;
    };
    let kind = match (is_sub, is_add, is_64) {
        (true, _, false) => FlagKind::Sub32,
        (true, _, true) => FlagKind::Sub64,
        (_, true, false) => FlagKind::Add32,
        (_, true, true) => FlagKind::Add64,
        (false, false, false) => FlagKind::Logic32,
        (false, false, true) => FlagKind::Logic64,
    };
    Some((op_len + 6, kind))
}

/// Match `\b(adcs|sbcs)(32|64)(c, ` at `pos`. Returns `(len, op_str, sz_str)`.
fn match_carry_def_at(bytes: &[u8], pos: usize) -> Option<(usize, &'static str, &'static str)> {
    if !word_boundary_before(bytes, pos) {
        return None;
    }
    let rest = &bytes[pos..];
    let op = if rest.starts_with(b"adcs") {
        "adcs"
    } else if rest.starts_with(b"sbcs") {
        "sbcs"
    } else {
        return None;
    };
    let tail = &rest[4..];
    let sz = if tail.starts_with(b"64(c, ") {
        "64"
    } else if tail.starts_with(b"32(c, ") {
        "32"
    } else {
        return None;
    };
    Some((10, op, sz))
}

/// Match `\b(adc|sbc)(32|64)(c, ` at `pos`. Returns `(len, op_str, sz_str)`.
fn match_carry_use_at(bytes: &[u8], pos: usize) -> Option<(usize, &'static str, &'static str)> {
    if !word_boundary_before(bytes, pos) {
        return None;
    }
    let rest = &bytes[pos..];
    let op = if rest.starts_with(b"adc") {
        "adc"
    } else if rest.starts_with(b"sbc") {
        "sbc"
    } else {
        return None;
    };
    let tail = &rest[3..];
    let sz = if tail.starts_with(b"64(c, ") {
        "64"
    } else if tail.starts_with(b"32(c, ") {
        "32"
    } else {
        return None;
    };
    Some((9, op, sz))
}

/// Match `(void)(subs|adds)(32|64)(c, ` at `pos`. Returns `(len, kind_str)`.
fn match_void_kind_at(bytes: &[u8], pos: usize) -> Option<(usize, &'static str)> {
    let rest = &bytes[pos..];
    if !rest.starts_with(b"(void)") {
        return None;
    }
    let after = &rest[6..];
    let (is_sub, sz_tail) = if after.starts_with(b"subs") {
        (true, &after[4..])
    } else if after.starts_with(b"adds") {
        (false, &after[4..])
    } else {
        return None;
    };
    let kind_str = if sz_tail.starts_with(b"64(c, ") {
        if is_sub { "sub64" } else { "add64" }
    } else if sz_tail.starts_with(b"32(c, ") {
        if is_sub { "sub32" } else { "add32" }
    } else {
        return None;
    };
    Some((16, kind_str))
}

pub fn effect(code: &str) -> Result<FlagEffect> {
    let bytes = code.as_bytes();
    let mut reads = code.contains("(c->nzcv)");
    let has_nz_def = code.contains("c->nzcv = ");
    let mut has_carry_def = false;
    let mut def_kind: Option<FlagKind> = None;
    let mut def_count = 0usize;

    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'C' && match_cond_at(bytes, i).is_some() {
            reads = true;
            i += 10;
            continue;
        }
        if (b == b'a' || b == b's') && match_carry_def_at(bytes, i).is_some() {
            reads = true;
            has_carry_def = true;
            i += 10;
            continue;
        }
        if (b == b'a' || b == b's') && match_carry_use_at(bytes, i).is_some() {
            reads = true;
            i += 9;
            continue;
        }
        if (b == b's' || b == b'a' || b == b'l')
            && let Some((len, k)) = match_kind_def_at(bytes, i)
        {
            def_kind = Some(k);
            def_count += 1;
            i += len;
            continue;
        }
        i += 1;
    }

    if has_nz_def || has_carry_def {
        return Ok(FlagEffect {
            reads,
            writes: Some(FlagKind::Nz),
        });
    }
    if def_count > 1 {
        bail!("several flag definitions in one instruction: {code}");
    }
    Ok(FlagEffect {
        reads,
        writes: def_kind,
    })
}

#[derive(Debug, Clone)]
pub struct FlagPlan {
    pub reader: Vec<Option<FlagKind>>,
    pub pack: Vec<bool>,
    pub exit: Vec<Option<FlagKind>>,
    pub entry: bool,
    pub entry_read: bool,
    pub after_call: usize,
    pub used: bool,
}

impl FlagPlan {
    pub fn decl(&self) -> &'static str {
        if self.entry {
            "Flags F = {.nz = c->nzcv};"
        } else {
            "Flags F = {0};"
        }
    }

    pub fn publish(&self, i: usize) -> String {
        match self.exit[i] {
            Some(k) => format!("c->nzcv = fnz_{}(&F); ", k.as_str()),
            None => String::new(),
        }
    }

    pub fn rewrite(&self, i: usize, code: &str) -> Result<String> {
        let rk = self.reader[i];
        let dk = effect(code)?.writes;
        if rk.is_none() && dk.is_none() {
            return Ok(code.to_string());
        }

        let mut cur = code.to_string();

        if let Some(rk) = rk {
            let rks = rk.as_str();
            let bytes = cur.as_bytes();
            let mut out = String::with_capacity(cur.len() + 32);
            let mut pos = 0;
            while pos < bytes.len() {
                let b = bytes[pos];
                if b == b'C'
                    && let Some(cc) = match_cond_at(bytes, pos)
                {
                    out.push_str("fc_");
                    out.push_str(rks);
                    out.push_str("(&F, CC_");
                    out.push(cc[0] as char);
                    out.push(cc[1] as char);
                    out.push(')');
                    pos += 10;
                    continue;
                }
                if (b == b'a' || b == b's')
                    && let Some((len, op, sz)) = match_carry_def_at(bytes, pos)
                {
                    out.push_str(op);
                    out.push_str(sz);
                    out.push_str("f(&F, fc_");
                    out.push_str(rks);
                    out.push_str("(&F, CC_CS), ");
                    pos += len;
                    continue;
                }
                if (b == b'a' || b == b's')
                    && let Some((len, op, sz)) = match_carry_use_at(bytes, pos)
                {
                    out.push_str(op);
                    out.push_str(sz);
                    out.push_str("f(fc_");
                    out.push_str(rks);
                    out.push_str("(&F, CC_CS), ");
                    pos += len;
                    continue;
                }
                if b == b'(' && bytes[pos..].starts_with(b"(c->nzcv)") {
                    out.push_str("(fnz_");
                    out.push_str(rks);
                    out.push_str("(&F))");
                    pos += 9;
                    continue;
                }
                out.push(b as char);
                pos += 1;
            }
            cur = out;
        }

        if dk == Some(FlagKind::Nz) {
            let bytes = cur.as_bytes();
            let mut out = String::with_capacity(cur.len() + 16);
            let mut pos = 0;
            while pos < bytes.len() {
                if bytes[pos] == b'c' && bytes[pos..].starts_with(b"c->nzcv = ") {
                    out.push_str("F.nz = ");
                    pos += 10;
                    continue;
                }
                if bytes[pos] == b'('
                    && let Some((len, ks)) = match_void_kind_at(bytes, pos)
                {
                    out.push_str("F.nz = nz_");
                    out.push_str(ks);
                    out.push('(');
                    pos += len;
                    continue;
                }
                out.push(bytes[pos] as char);
                pos += 1;
            }
            cur = out;
        } else if let Some(dk) = dk {
            let bytes = cur.as_bytes();
            let mut out = String::with_capacity(cur.len() + 32);
            let mut pos = 0;
            while pos < bytes.len() {
                let b = bytes[pos];
                if (b == b's' || b == b'a' || b == b'l')
                    && let Some((len, k)) = match_kind_def_at(bytes, pos)
                {
                    out.push('f');
                    out.push_str(k.as_str());
                    out.push_str("(&F, ");
                    pos += len;
                    continue;
                }
                out.push(b as char);
                pos += 1;
            }
            if self.pack[i] {
                out.push_str(" F.nz = fnz_");
                out.push_str(dk.as_str());
                out.push_str("(&F);");
            }
            cur = out;
        }

        // Verification: ensure no flag access was left behind.
        if has_remaining_flag_access(&cur) {
            bail!("flag access left after the rewrite: {cur}");
        }
        Ok(cur)
    }
}

fn has_remaining_flag_access(code: &str) -> bool {
    if code.contains("c->nzcv") {
        return true;
    }
    let bytes = code.as_bytes();
    for i in 0..bytes.len() {
        let b = bytes[i];
        if b == b'C' && match_cond_at(bytes, i).is_some() {
            return true;
        }
        if (b == b's' || b == b'a' || b == b'l') && match_kind_def_at(bytes, i).is_some() {
            return true;
        }
        if (b == b'a' || b == b's') && match_carry_use_at(bytes, i).is_some() {
            return true;
        }
    }
    false
}

const DEF_ENTRY: u32 = u32::MAX;
const DEF_CALL: u32 = u32::MAX - 1;

/// Insert all sorted elements of `src` into sorted `dst`. Returns true if `dst` changed.
fn merge_sorted(dst: &mut Vec<u32>, src: &[u32]) -> bool {
    let mut changed = false;
    for &x in src {
        if let Err(pos) = dst.binary_search(&x) {
            dst.insert(pos, x);
            changed = true;
        }
    }
    changed
}

pub fn plan(
    effects: &[FlagEffect],
    succ: &[Vec<usize>],
    calls: &[bool],
    exits: &[usize],
) -> FlagPlan {
    let n = effects.len();
    let mut p = FlagPlan {
        reader: vec![None; n],
        pack: vec![false; n],
        exit: vec![None; n],
        entry: false,
        entry_read: false,
        after_call: 0,
        used: false,
    };
    if !effects.iter().any(|e| e.reads || e.writes.is_some()) {
        return p;
    }
    p.used = true;

    let mut reach: Vec<Vec<u32>> = vec![Vec::new(); n];
    reach[0].push(DEF_ENTRY);
    let mut work: Vec<usize> = vec![0];
    let single_def = |d: u32| [d];

    while let Some(i) = work.pop() {
        let out_slice: &[u32];
        let tmp: [u32; 1];
        if effects[i].writes.is_some() {
            tmp = single_def(i as u32);
            out_slice = &tmp;
        } else if calls[i] {
            tmp = single_def(DEF_CALL);
            out_slice = &tmp;
        } else {
            // Avoid borrow conflict by cloning small reach[i]
            let cur = reach[i].clone();
            for &s in &succ[i] {
                if merge_sorted(&mut reach[s], &cur) {
                    work.push(s);
                }
            }
            continue;
        }
        for &s in &succ[i] {
            if merge_sorted(&mut reach[s], out_slice) {
                work.push(s);
            }
        }
    }

    let use_defs = |p: &mut FlagPlan, r: &[u32]| -> FlagKind {
        let mut first_kind: Option<FlagKind> = None;
        let mut multi = false;
        let mut has_entry = false;
        for &d in r {
            if d == DEF_CALL {
                continue;
            }
            let k = if d == DEF_ENTRY {
                has_entry = true;
                FlagKind::Nz
            } else {
                effects[d as usize].writes.unwrap()
            };
            match first_kind {
                None => first_kind = Some(k),
                Some(prev) if prev != k => multi = true,
                _ => {}
            }
        }
        if has_entry {
            p.entry = true;
        }
        if !multi
            && let Some(k) = first_kind
        {
            return k;
        }
        for &d in r {
            if d != DEF_ENTRY && d != DEF_CALL {
                p.pack[d as usize] = true;
            }
        }
        FlagKind::Nz
    };

    for (i, eff) in effects.iter().enumerate() {
        if eff.reads {
            if reach[i].binary_search(&DEF_CALL).is_ok() {
                p.after_call += 1;
            }
            if reach[i].binary_search(&DEF_ENTRY).is_ok() {
                p.entry_read = true;
            }
            p.reader[i] = Some(use_defs(&mut p, &reach[i]));
        }
    }

    for &i in exits {
        // Entry flags alone are still in c->nzcv.
        let mut has_non_call = false;
        let mut only_entry = true;
        for &d in &reach[i] {
            if d == DEF_CALL {
                continue;
            }
            has_non_call = true;
            if d != DEF_ENTRY {
                only_entry = false;
            }
        }
        if has_non_call && !only_entry {
            p.exit[i] = Some(use_defs(&mut p, &reach[i]));
        }
    }

    p
}

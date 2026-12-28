//! Function-local general register (GPR/SP) caching & forward dirty-spill pass.
//! Exact 1-to-1 port of `recomp/regs.py` using `u32` bitmasks and zero-regex scanning.

pub const SP: usize = 31;
pub const LOCALS: usize = 6;

pub const SPILL: &str = "\x00S";
pub const RELOAD: &str = "\x00R";
pub const RELOAD_CALL: &str = "\x00C";

/// Bitmask of AAPCS64 callee-saved registers: X19..=X29 and SP (31).
pub const CALLEE_SAVED_MASK: u32 = ((1u32 << 11) - 1) << 19 | (1u32 << 31);

#[inline]
fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Match `c->x[(\d+)]` or `c->sp\b` starting at `pos`. Returns `(len, reg_idx)`.
fn match_reg_at(bytes: &[u8], pos: usize) -> Option<(usize, usize)> {
    if pos + 5 > bytes.len() || &bytes[pos..pos + 3] != b"c->" {
        return None;
    }
    if bytes[pos + 3] == b's' && bytes[pos + 4] == b'p' {
        let end = pos + 5;
        if end == bytes.len() || !is_word_byte(bytes[end]) {
            return Some((5, SP));
        }
        return None;
    }
    if bytes[pos + 3] == b'x' && bytes[pos + 4] == b'[' {
        let mut p = pos + 5;
        let start = p;
        let mut val: usize = 0;
        while p < bytes.len() && bytes[p].is_ascii_digit() {
            val = val * 10 + (bytes[p] - b'0') as usize;
            p += 1;
        }
        if p > start && p < bytes.len() && bytes[p] == b']' && val < 32 {
            return Some((p + 1 - pos, val));
        }
    }
    None
}

/// True if `code` contains `\brt_(?:svc|brk|udf)\(c\b`.
pub fn has_escape(code: &str) -> bool {
    let bytes = code.as_bytes();
    let mut i = 0;
    while i + 8 <= bytes.len() {
        if bytes[i] == b'r'
            && (i == 0 || !is_word_byte(bytes[i - 1]))
            && (bytes[i..].starts_with(b"rt_svc(c")
                || bytes[i..].starts_with(b"rt_brk(c")
                || bytes[i..].starts_with(b"rt_udf(c"))
        {
            let end = i + 8;
            if end == bytes.len() || !is_word_byte(bytes[end]) {
                return true;
            }
        }
        i += 1;
    }
    false
}

/// Count register references in `text` into `counts[0..32]`.
fn count_refs(text: &str, counts: &mut [u32; 32]) {
    let bytes = text.as_bytes();
    let mut i = 0;
    while i + 5 <= bytes.len() {
        if bytes[i] == b'c'
            && let Some((len, r)) = match_reg_at(bytes, i)
        {
            counts[r] += 1;
            i += len;
            continue;
        }
        i += 1;
    }
}

/// Bitmask of registers written by plain assignment (`c->x[n] = ...`, `c->sp = ...`, not `==`).
fn written_mask(text: &str) -> u32 {
    let bytes = text.as_bytes();
    let mut mask = 0u32;
    let mut i = 0;
    while i + 5 <= bytes.len() {
        if bytes[i] == b'c'
            && let Some((len, r)) = match_reg_at(bytes, i)
        {
            let mut p = i + len;
            while p < bytes.len() && bytes[p].is_ascii_whitespace() {
                p += 1;
            }
            if p < bytes.len() && bytes[p] == b'=' && (p + 1 == bytes.len() || bytes[p + 1] != b'=')
            {
                mask |= 1u32 << r;
            }
            i += len;
            continue;
        }
        i += 1;
    }
    mask
}

#[inline]
fn reg_local_name(r: usize) -> String {
    if r == SP {
        "sp_".to_string()
    } else {
        format!("x{r}")
    }
}

#[inline]
fn reg_cpu_name(r: usize) -> String {
    if r == SP {
        "c->sp".to_string()
    } else {
        format!("c->x[{r}]")
    }
}

#[derive(Debug, Clone)]
pub struct RegPlan {
    pub regs: Vec<usize>,
    pub local_mask: u32,
    pub spill: Vec<u32>,
    pub reload: String,
    pub reload_call: String,
}

impl RegPlan {
    pub fn decl(&self) -> String {
        if self.regs.is_empty() {
            return String::new();
        }
        let mut s = String::from("uint64_t ");
        for (idx, &r) in self.regs.iter().enumerate() {
            if idx > 0 {
                s.push_str(", ");
            }
            s.push_str(&reg_local_name(r));
            s.push_str(" = ");
            s.push_str(&reg_cpu_name(r));
        }
        s.push(';');
        s
    }

    pub fn resolve(&self, i: usize, text: &str) -> String {
        let bytes = text.as_bytes();
        let mut out = String::with_capacity(text.len() + 32);
        let mut pos = 0;
        let mut has_nul = false;
        while pos < bytes.len() {
            let b = bytes[pos];
            if b == 0 {
                has_nul = true;
            }
            if b == b'c'
                && let Some((len, r)) = match_reg_at(bytes, pos)
                && (self.local_mask & (1u32 << r)) != 0
            {
                out.push_str(&reg_local_name(r));
                pos += len;
                continue;
            }
            out.push(b as char);
            pos += 1;
        }
        if !has_nul {
            return out;
        }
        let spill_mask = self.spill[i];
        let mut spill_str = String::new();
        if spill_mask != 0 {
            for r in 0..32 {
                if (spill_mask & (1u32 << r)) != 0 {
                    spill_str.push_str(&reg_cpu_name(r));
                    spill_str.push_str(" = ");
                    spill_str.push_str(&reg_local_name(r));
                    spill_str.push_str("; ");
                }
            }
        }
        out.replace(SPILL, &spill_str)
            .replace(RELOAD, &self.reload)
            .replace(RELOAD_CALL, &self.reload_call)
    }
}

pub fn plan(
    texts: &[String],
    succ: &[Vec<usize>],
    clean: &[bool],
    n_locals: usize,
    kept_mask: u32,
) -> RegPlan {
    let n = texts.len();
    let mut counts = [0u32; 32];
    for t in texts {
        count_refs(t, &mut counts);
    }

    let mut used_regs: Vec<(usize, u32)> = counts
        .iter()
        .enumerate()
        .filter(|&(_, &c)| c > 0)
        .map(|(r, &c)| (r, c))
        .collect();
    used_regs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    used_regs.truncate(n_locals);

    let mut local_mask = 0u32;
    let mut regs: Vec<usize> = used_regs.into_iter().map(|(r, _)| r).collect();
    regs.sort_unstable();
    for &r in &regs {
        local_mask |= 1u32 << r;
    }

    let writes: Vec<u32> = texts.iter().map(|t| written_mask(t) & local_mask).collect();
    let mut dirty = vec![0u32; n];
    let mut seen = vec![false; n];
    let mut work: Vec<usize> = Vec::new();
    if n > 0 {
        seen[0] = true;
        work.push(0);
    }
    while let Some(i) = work.pop() {
        let out = if clean[i] { 0 } else { dirty[i] | writes[i] };
        for &s in &succ[i] {
            if !seen[s] || (out & !dirty[s]) != 0 {
                seen[s] = true;
                dirty[s] |= out;
                work.push(s);
            }
        }
    }
    let every = writes.iter().copied().fold(0u32, |a, b| a | b);
    for i in 0..n {
        if !seen[i] {
            dirty[i] = every;
        }
    }

    let spill: Vec<u32> = (0..n)
        .map(|i| {
            if texts[i].contains(SPILL) {
                dirty[i] | writes[i]
            } else {
                0
            }
        })
        .collect();

    let mut reload = String::new();
    let mut reload_call = String::new();
    for &r in &regs {
        let stmt = format!(" {} = {};", reg_local_name(r), reg_cpu_name(r));
        reload.push_str(&stmt);
        if (kept_mask & (1u32 << r)) == 0 {
            reload_call.push_str(&stmt);
        }
    }

    RegPlan {
        regs,
        local_mask,
        spill,
        reload,
        reload_call,
    }
}

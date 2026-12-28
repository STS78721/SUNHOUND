//! Function discovery: `.eh_frame_hdr`, exported `STT_FUNC`, `R_AARCH64_RELATIVE`, `BL`, `ADR`
//! (with the YATMB#5 `writes_rd` stop fix), `ADRP+ADD`, branch-boundary fixpoint, and `setjmp_owners`.
//! Exact 1-to-1 parity with `recomp/module.py` and `recomp/gen.py`.

use std::collections::{HashMap, HashSet};

use anyhow::{Result, bail};

use crate::nso::{Module, R_AARCH64_GLOB_DAT, R_AARCH64_JUMP_SLOT, R_AARCH64_RELATIVE};

#[derive(Debug, Clone, Default)]
pub struct DiscoverStats {
    pub seeds: usize,
    pub bl_targets: usize,
    pub materialised_targets: usize,
    pub initial_starts: usize,
    pub rounds: usize,
    pub functions: usize,
}

#[inline]
fn sext(v: u32, n: u32) -> i64 {
    let shift = 64 - n;
    (((v as u64) << shift) as i64) >> shift
}

#[inline]
fn imm21(w: u32) -> i64 {
    let raw = (((w >> 5) & 0x7_FFFF) << 2) | ((w >> 29) & 3);
    sext(raw, 21)
}

fn read_encoded(img: &[u8], off: usize, enc: u8, pc_base: usize) -> Result<(i64, usize)> {
    let fmt = enc & 0x0F;
    let app = enc & 0x70;
    let (mut v, size): (i64, usize) = match fmt {
        0x0B => (i32::from_le_bytes(img[off..off + 4].try_into()?) as i64, 4),
        0x03 => (u32::from_le_bytes(img[off..off + 4].try_into()?) as i64, 4),
        0x0C => (i64::from_le_bytes(img[off..off + 8].try_into()?), 8),
        0x04 => (u64::from_le_bytes(img[off..off + 8].try_into()?) as i64, 8),
        _ => bail!("unsupported pointer encoding {enc:#x}"),
    };
    if app == 0x10 {
        v += off as i64;
    } else if app == 0x30 {
        v += pc_base as i64;
    }
    Ok((v, size))
}

/// Function starts from `.eh_frame_hdr`'s binary search table (absolute addresses).
pub fn eh_frame_functions(module: &Module) -> Result<Vec<u64>> {
    let img = &module.image;
    let hdr = module.nso.eh_start;
    if hdr == 0 || hdr + 4 > img.len() {
        return Ok(Vec::new());
    }
    let ptr_enc = img[hdr + 1];
    let cnt_enc = img[hdr + 2];
    let tbl_enc = img[hdr + 3];
    let mut off = hdr + 4;
    let (_, sz) = read_encoded(img, off, ptr_enc, hdr)?;
    off += sz;
    let (count, sz) = read_encoded(img, off, cnt_enc, hdr)?;
    off += sz;
    let count = count.max(0) as usize;
    let mut starts = Vec::with_capacity(count);
    for _ in 0..count {
        let (loc, sz) = read_encoded(img, off, tbl_enc, hdr)?;
        off += sz;
        let (_, sz) = read_encoded(img, off, tbl_enc, hdr)?;
        off += sz;
        let addr = (module.base as i128) + (loc as i128);
        if addr >= 0 {
            starts.push(addr as u64);
        }
    }
    Ok(starts)
}

/// Known function starts: `.eh_frame_hdr`, exported `STT_FUNC` symbols, `R_AARCH64_RELATIVE` targets in `.text`.
pub fn seeds(module: &Module) -> Result<Vec<u64>> {
    let mut out = eh_frame_functions(module)?;
    for sym in &module.nso.syms {
        if sym.shndx != 0 && (sym.info & 0xF) == 2 {
            out.push(module.base.wrapping_add(sym.value));
        }
    }
    for rel in &module.nso.relocs {
        if rel.typ == R_AARCH64_RELATIVE {
            let addr = (module.base as i128) + (rel.addend as i128);
            if addr >= 0 {
                out.push(addr as u64);
            }
        }
    }
    out.retain(|&a| module.in_text(a));
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

#[inline]
fn is_dp(x: u32) -> bool {
    (x & 0x1C00_0000) == 0x1000_0000 || (x & 0x0E00_0000) == 0x0A00_0000
}

#[inline]
fn is_load(x: u32) -> bool {
    (x & 0x0A00_0000) == 0x0800_0000 && ((x >> 22) & 1) == 1
}

/// Discover all function starts of `module` as sorted word indices into `module.words`.
pub fn discover(module: &Module) -> Result<(Vec<usize>, DiscoverStats)> {
    let w = &module.words;
    let n = w.len() as i64;
    let pc0 = module.lo as i64;

    let seed_addrs = seeds(module)?;
    let seed_idx: Vec<usize> = seed_addrs
        .iter()
        .map(|&a| ((a - module.lo) >> 2) as usize)
        .collect();

    let mut bl_tgt: Vec<usize> = Vec::new();
    let mut br_edges: Vec<(usize, usize)> = Vec::new();
    let mut adr_list: Vec<usize> = Vec::new();
    let mut br_list: Vec<usize> = Vec::new();
    let mut term_list: Vec<usize> = Vec::new();
    let mut mat: Vec<usize> = Vec::new();

    // Single pass to collect direct branches, BL, ADR, BR, terminators, and ADRP+ADD.
    for (i, &word) in w.iter().enumerate() {
        let i64_i = i as i64;

        // B and BL: imm26
        if (word & 0x7C00_0000) == 0x1400_0000 {
            let tgt = i64_i + sext(word & 0x03FF_FFFF, 26);
            if (word >> 31) != 0 {
                if tgt >= 0 && tgt < n {
                    bl_tgt.push(tgt as usize);
                }
            } else {
                term_list.push(i);
                if tgt >= 0 && tgt < n {
                    br_edges.push((i, tgt as usize));
                }
            }
            continue;
        }

        // B.cond (o1=0 or o1=1) and CBZ/CBNZ: imm19 at bit 5
        if (word & 0xFE00_0010) == 0x5400_0000 || (word & 0x7E00_0000) == 0x3400_0000 {
            let tgt = i64_i + sext((word >> 5) & 0x7_FFFF, 19);
            if tgt >= 0 && tgt < n {
                br_edges.push((i, tgt as usize));
            }
            continue;
        }

        // TBZ/TBNZ: imm14 at bit 5
        if (word & 0x7E00_0000) == 0x3600_0000 {
            let tgt = i64_i + sext((word >> 5) & 0x3FFF, 14);
            if tgt >= 0 && tgt < n {
                br_edges.push((i, tgt as usize));
            }
            continue;
        }

        // BR Xn
        if (word & 0xFFFF_FC1F) == 0xD61F_0000 {
            br_list.push(i);
            continue;
        }

        // RET / RETAA / RETAB
        if (word & 0xFFFF_FC1F) == 0xD65F_0000 || word == 0xD65F_0BFF || word == 0xD65F_0FFF {
            term_list.push(i);
            continue;
        }

        // ADR
        if (word & 0x9F00_0000) == 0x1000_0000 {
            adr_list.push(i);
            continue;
        }

        // ADD (imm, 64-bit, unshifted) -> scan back up to 8 instructions for matching ADRP
        if (word & 0xFFC0_0000) == 0x9100_0000 {
            let rn = (word >> 5) & 31;
            for k in 1..=8 {
                if i < k {
                    break;
                }
                let p = i - k;
                let x = w[p];
                if (x & 31) != rn {
                    continue;
                }
                if (x & 0x9F00_0000) == 0x9000_0000 {
                    let page = ((pc0 + (p as i64) * 4) & !0xFFF) + (imm21(x) << 12);
                    let add_byte = page + ((word >> 10) & 0xFFF) as i64;
                    if add_byte >= module.lo as i64
                        && add_byte < module.hi as i64
                        && (add_byte & 3) == 0
                    {
                        mat.push(((add_byte - pc0) >> 2) as usize);
                    }
                    break;
                }
                if is_dp(x) || is_load(x) {
                    // Intermediate instruction writes `rn` (not ADRP): stop scanning back.
                    break;
                }
            }
        }
    }

    // Filter ADR instructions (skip jump-table anchors using YATMB#5 writes_rd stop logic).
    for &adr_i in &adr_list {
        let word = w[adr_i];
        let rd = word & 31;
        let mut near = false;

        if !br_list.is_empty() {
            let nxt_br = br_list.partition_point(|&b| b < adr_i);
            if nxt_br < br_list.len() {
                let br_idx = br_list[nxt_br];
                let nxt_term = term_list.partition_point(|&t| t < adr_i);
                let same_blk = if nxt_term < term_list.len() {
                    br_idx < term_list[nxt_term]
                } else {
                    true
                };
                if br_idx - adr_i <= 16 && same_blk && ((w[br_idx] >> 5) & 31) == rd {
                    near = true;
                }
            }
        }

        if !near {
            for k in 1..=8 {
                let pos = (adr_i + k).min(w.len() - 1);
                let x = w[pos];
                let is_add = (x & 0xFF20_0000) == 0x8B00_0000 || (x & 0xFFE0_0000) == 0x8B20_0000;
                let uses_rd = ((x >> 5) & 31) == rd || ((x >> 16) & 31) == rd;
                if is_add && uses_rd {
                    near = true;
                    break;
                }
                let is_call =
                    (x & 0xFC00_0000) == 0x9400_0000 || (x & 0xFFFF_FC1F) == 0xD63F_0000;
                let writes_rd = ((is_dp(x) || is_load(x)) && (x & 31) == rd) || (is_call && rd < 19);
                let is_stop = (x & 0xFFFF_FC1F) == 0xD65F_0000
                    || x == 0xD65F_0BFF
                    || x == 0xD65F_0FFF
                    || (x & 0xFC00_0000) == 0x1400_0000
                    || writes_rd;
                if is_stop {
                    break;
                }
            }
        }

        if !near {
            let adr_byte = pc0 + (adr_i as i64) * 4 + imm21(word);
            if adr_byte >= module.lo as i64 && adr_byte < module.hi as i64 && (adr_byte & 3) == 0 {
                mat.push(((adr_byte - pc0) >> 2) as usize);
            }
        }
    }

    bl_tgt.sort_unstable();
    bl_tgt.dedup();
    mat.sort_unstable();
    mat.dedup();

    let mut starts: Vec<usize> =
        Vec::with_capacity(seed_idx.len() + bl_tgt.len() + mat.len());
    starts.extend_from_slice(&seed_idx);
    starts.extend_from_slice(&bl_tgt);
    starts.extend_from_slice(&mat);
    starts.sort_unstable();
    starts.dedup();

    let mut stats = DiscoverStats {
        seeds: seed_idx.len(),
        bl_targets: bl_tgt.len(),
        materialised_targets: mat.len(),
        initial_starts: starts.len(),
        rounds: 0,
        functions: 0,
    };

    // Branch-boundary fixpoint: a direct branch leaving its enclosing function turns its target into a new start.
    let n_usize = w.len();
    let mut new_starts: Vec<usize> = Vec::new();
    loop {
        stats.rounds += 1;
        new_starts.clear();
        for &(src, tgt) in &br_edges {
            let f = starts.partition_point(|&s| s <= src);
            if f == 0 {
                continue;
            }
            let idx = f - 1;
            let lo_fn = starts[idx];
            let hi_fn = if idx + 1 < starts.len() {
                starts[idx + 1]
            } else {
                n_usize
            };
            if (tgt < lo_fn || tgt >= hi_fn) && starts.binary_search(&tgt).is_err() {
                new_starts.push(tgt);
            }
        }
        if new_starts.is_empty() {
            break;
        }
        new_starts.sort_unstable();
        new_starts.dedup();
        starts.extend_from_slice(&new_starts);
        starts.sort_unstable();
    }

    stats.functions = starts.len();
    Ok((starts, stats))
}

fn is_setjmp_name(name: &str) -> bool {
    matches!(name, "setjmp" | "_setjmp" | "__setjmp" | "sigsetjmp")
}

/// Absolute function starts of `module` that call `setjmp` (via PLT stub or direct export).
/// `abs_starts` must be sorted ascending.
pub fn setjmp_owners(module: &Module, abs_starts: &[u64]) -> HashSet<u64> {
    let nso = &module.nso;
    let mut names: HashMap<u64, &str> = HashMap::new();
    for rel in &nso.relocs {
        if (rel.typ == R_AARCH64_JUMP_SLOT || rel.typ == R_AARCH64_GLOB_DAT)
            && rel.sym != 0
            && let Some(sym) = nso.syms.get(rel.sym as usize)
        {
            names.insert(module.base + rel.offset, sym.name.as_str());
        }
    }

    let mut targets: HashSet<u64> = HashSet::new();
    let w = &module.words;
    if w.len() >= 4 {
        for i in 0..w.len() - 3 {
            let w0 = w[i];
            if (w0 & 0x9F00_001F) == 0x9000_0010
                && (w[i + 1] & 0xFFC0_03FF) == 0xF940_0211
                && (w[i + 2] & 0xFFC0_03FF) == 0x9100_0210
                && w[i + 3] == 0xD61F_0220
            {
                let pc = module.lo + 4 * i as u64;
                let page = ((pc & !0xFFF) as i64) + (imm21(w0) << 12);
                let got = (page + ((((w[i + 1] >> 10) & 0xFFF) as i64) << 3)) as u64;
                if let Some(&sym_name) = names.get(&got)
                    && is_setjmp_name(sym_name)
                {
                    targets.insert(pc);
                }
            }
        }
    }

    for sym in &nso.syms {
        if sym.shndx != 0 && (sym.info & 0xF) == 2 && is_setjmp_name(&sym.name) {
            targets.insert(module.base + sym.value);
        }
    }

    if targets.is_empty() {
        return HashSet::new();
    }

    let mut owners = HashSet::new();
    for (i, &word) in w.iter().enumerate() {
        if (word & 0xFC00_0000) == 0x9400_0000 {
            let pc = module.lo + 4 * i as u64;
            let tgt = (pc as i64 + 4 * sext(word & 0x03FF_FFFF, 26)) as u64;
            if targets.contains(&tgt) {
                let idx = abs_starts.partition_point(|&s| s <= pc);
                if idx > 0 {
                    owners.insert(abs_starts[idx - 1]);
                }
            }
        }
    }
    owners
}

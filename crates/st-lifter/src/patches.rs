//! Code patch table (`patches-*.txt`), `mod.json` patch loader, and `patches.h` generator.
//! Matches `recomp/patches.py`.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;

use anyhow::{Context, Result, bail};

use crate::layout::ModuleLayout;
use crate::nso::Module;

pub const PAGE: u64 = 0x1000;

#[derive(Debug, Clone)]
pub struct PatchSet {
    pub name: String,
    pub env: String,
    pub default: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PatchWord {
    Raw(u32),
    Page(u32),
}

#[derive(Debug, Clone)]
pub struct PatchSite {
    pub set_idx: usize,
    pub repl: Vec<PatchWord>,
    pub orig: u32,
}

#[derive(Debug, Clone)]
pub struct PatchSpan {
    pub set_idx: usize,
    pub words: Vec<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardKind {
    Ptr,
    Vcall,
}

impl GuardKind {
    pub fn as_str(self) -> &'static str {
        match self {
            GuardKind::Ptr => "ptr",
            GuardKind::Vcall => "vcall",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GuardActionSt32 {
    pub base_reg: u32,
    pub offset: i64,
    pub value: u32,
}

#[derive(Debug, Clone)]
pub struct PatchGuard {
    pub set_idx: usize,
    pub target: u64,
    pub kind: GuardKind,
    pub reg: u32,
    pub orig: u32,
    pub action: Option<GuardActionSt32>,
}

#[derive(Debug, Clone, Default)]
pub struct PatchTable {
    pub sets: Vec<PatchSet>,
    /// `module -> (offset -> PatchSite)`
    pub sites: HashMap<String, BTreeMap<u64, PatchSite>>,
    pub page: u64,
    /// `module -> (back-edge offset -> head offset)`
    pub spins: HashMap<String, BTreeMap<u64, u64>>,
    /// `module -> (offset -> PatchSpan)`
    pub spans: HashMap<String, BTreeMap<u64, PatchSpan>>,
    /// `module -> (offset -> PatchGuard)`
    pub guards: HashMap<String, BTreeMap<u64, PatchGuard>>,
    /// `(module, offset) -> source ("table" or mod name)`
    pub sources: HashMap<(String, u64), String>,
    /// Enabled code mods' bytes `(module, offset, bytes)`
    pub image: Vec<(String, u64, Vec<u8>)>,
}

pub fn adrp(pc: u64, target: u64, rd: u32) -> Result<u32> {
    let imm = ((target >> 12) as i64) - ((pc >> 12) as i64);
    if !(-(1i64 << 20)..(1i64 << 20)).contains(&imm) {
        bail!("{pc:#x}: patch page {target:#x} out of ADRP range");
    }
    let imm_u = (imm as u32) & 0x1F_FFFF;
    Ok(0x9000_0000 | ((imm_u & 3) << 29) | ((imm_u >> 2) << 5) | (rd & 31))
}

impl PatchTable {
    pub fn guards_for(&self, name: &str, base: u64) -> HashMap<u64, PatchGuard> {
        let Some(m) = self.guards.get(name) else {
            return HashMap::new();
        };
        m.iter()
            .map(|(&off, g)| {
                let mut abs = g.clone();
                abs.target = base + g.target;
                (base + off, abs)
            })
            .collect()
    }

    pub fn spins_for(&self, name: &str, base: u64) -> HashMap<u64, u64> {
        let Some(m) = self.spins.get(name) else {
            return HashMap::new();
        };
        m.iter().map(|(&b, &h)| (base + b, base + h)).collect()
    }

    pub fn spans_for(&self, name: &str, base: u64) -> BTreeMap<u64, (usize, u64)> {
        let Some(m) = self.spans.get(name) else {
            return BTreeMap::new();
        };
        m.iter()
            .map(|(&off, sp)| (base + off, (sp.set_idx, base + off + 4 * sp.words.len() as u64)))
            .collect()
    }

    pub fn for_module(&self, name: &str, base: u64) -> Result<HashMap<u64, (usize, Vec<u32>)>> {
        let Some(m) = self.sites.get(name) else {
            return Ok(HashMap::new());
        };
        let mut out = HashMap::with_capacity(m.len());
        for (&off, site) in m {
            let a = base + off;
            let mut words = Vec::with_capacity(site.repl.len());
            for &pw in &site.repl {
                match pw {
                    PatchWord::Raw(w) => words.push(w),
                    PatchWord::Page(reg) => words.push(adrp(a, self.page, reg)?),
                }
            }
            out.insert(a, (site.set_idx, words));
        }
        Ok(out)
    }
}

fn parse_hex_u64(s: &str) -> Result<u64> {
    let clean = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")).unwrap_or(s);
    u64::from_str_radix(clean, 16).with_context(|| format!("invalid hex {s:?}"))
}

fn parse_hex_i64(s: &str) -> Result<i64> {
    let (neg, rest) = match s.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, s),
    };
    let v = parse_hex_u64(rest)? as i64;
    Ok(if neg { -v } else { v })
}

fn parse_xreg(s: &str) -> Option<u32> {
    let rest = s.strip_prefix('x')?;
    let r: u32 = rest.parse().ok()?;
    (r <= 30).then_some(r)
}

fn parse_hex_u32(s: &str) -> Result<u32> {
    let clean = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")).unwrap_or(s);
    u32::from_str_radix(clean, 16).with_context(|| format!("invalid hex32 {s:?}"))
}

/// Load a `patches-*.txt` file against `mods`.
pub fn load(path: &Path, mods: &[ModuleLayout]) -> Result<PatchTable> {
    let text = fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    let mut table = PatchTable::default();
    let mut index: HashMap<String, usize> = HashMap::new();
    let bases: HashMap<&str, (u64, u64)> = mods.iter().map(|m| (m.name.as_str(), (m.base, m.size))).collect();

    for (no, raw) in text.lines().enumerate() {
        let line = raw.split('#').next().unwrap_or("");
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.is_empty() {
            continue;
        }
        let where_str = format!("{}:{}", path.display(), no + 1);
        match f[0] {
            "set" if f.len() == 4 => {
                if index.contains_key(f[1]) {
                    bail!("{where_str}: set {} defined twice", f[1]);
                }
                let def: i32 = f[3]
                    .parse()
                    .with_context(|| format!("{where_str}: invalid default {}", f[3]))?;
                index.insert(f[1].to_string(), table.sets.len());
                table.sets.push(PatchSet {
                    name: f[1].to_string(),
                    env: f[2].to_string(),
                    default: def,
                });
            }
            "site" if f.len() >= 6 => {
                let &set_idx = index
                    .get(f[1])
                    .ok_or_else(|| anyhow::anyhow!("{where_str}: unknown set {}", f[1]))?;
                if !bases.contains_key(f[2]) {
                    bail!("{where_str}: module {} not in the layout", f[2]);
                }
                let off = parse_hex_u64(f[3])?;
                let orig = parse_hex_u32(f[4])?;
                let mut repl = Vec::with_capacity(f.len() - 5);
                for &w in &f[5..] {
                    if let Some(rest) = w.strip_prefix("@page:x") {
                        let reg: u32 = rest
                            .parse()
                            .with_context(|| format!("{where_str}: invalid reg in {w}"))?;
                        repl.push(PatchWord::Page(reg));
                    } else {
                        repl.push(PatchWord::Raw(parse_hex_u32(w)?));
                    }
                }
                if let Some(sp_map) = table.spans.get(f[2]) {
                    for (&o, sp) in sp_map {
                        if off >= o && off < o + 4 * sp.words.len() as u64 {
                            bail!("{where_str}: {}+{off:#x} is both a site and in a span", f[2]);
                        }
                    }
                }
                let mod_sites = table.sites.entry(f[2].to_string()).or_default();
                if mod_sites.contains_key(&off) {
                    bail!("{where_str}: {}+{off:#x} patched twice", f[2]);
                }
                mod_sites.insert(off, PatchSite { set_idx, repl, orig });
                table.sources.insert((f[2].to_string(), off), "table".to_string());
            }
            "span" if f.len() >= 6 => {
                let &set_idx = index
                    .get(f[1])
                    .ok_or_else(|| anyhow::anyhow!("{where_str}: unknown set {}", f[1]))?;
                if !bases.contains_key(f[2]) {
                    bail!("{where_str}: module {} not in the layout", f[2]);
                }
                let off = parse_hex_u64(f[3])?;
                let mut words = Vec::with_capacity(f.len() - 4);
                for &w in &f[4..] {
                    words.push(parse_hex_u32(w)?);
                }
                if words.is_empty() {
                    bail!("{where_str}: span {} is empty", f[1]);
                }
                if let Some(site_map) = table.sites.get(f[2]) {
                    for &o in site_map.keys() {
                        if o >= off && o < off + 4 * words.len() as u64 {
                            bail!("{where_str}: {}+{o:#x} is both a site and in a span", f[2]);
                        }
                    }
                }
                let mod_spans = table.spans.entry(f[2].to_string()).or_default();
                if mod_spans.contains_key(&off) {
                    bail!("{where_str}: {}+{off:#x} spanned twice", f[2]);
                }
                for (&o, sp) in mod_spans.iter() {
                    if off < o + 4 * sp.words.len() as u64 && o < off + 4 * words.len() as u64 {
                        bail!("{where_str}: {}+{off:#x} overlaps the span at {o:#x}", f[2]);
                    }
                }
                mod_spans.insert(off, PatchSpan { set_idx, words });
                table.sources.insert((f[2].to_string(), off), "table".to_string());
            }
            "guard" if f.len() == 8 || f.len() == 12 => {
                let &set_idx = index
                    .get(f[1])
                    .ok_or_else(|| anyhow::anyhow!("{where_str}: unknown set {}", f[1]))?;
                if !bases.contains_key(f[2]) {
                    bail!("{where_str}: module {} not in the layout", f[2]);
                }
                let kind = match f[5] {
                    "ptr" => GuardKind::Ptr,
                    "vcall" => GuardKind::Vcall,
                    other => bail!("{where_str}: guard kind {other} is not known"),
                };
                let reg = parse_xreg(f[6])
                    .ok_or_else(|| anyhow::anyhow!("{where_str}: guard register {} is not known", f[6]))?;
                let off = parse_hex_u64(f[3])?;
                let target = parse_hex_u64(f[4])?;
                let orig = parse_hex_u32(f[7])?;
                if (off & 3) != 0 || (target & 3) != 0 {
                    bail!("{where_str}: guard address {off:#x} or target {target:#x} is not 4-aligned");
                }
                let action = if f.len() == 12 {
                    if f[8] != "st32" {
                        bail!("{where_str}: guard action {} {} is not st32 x<n>", f[8], f[9]);
                    }
                    let base_reg = parse_xreg(f[9]).ok_or_else(|| {
                        anyhow::anyhow!("{where_str}: guard action st32 {} is not x<n>", f[9])
                    })?;
                    let offset = parse_hex_i64(f[10])?;
                    let value = parse_hex_u32(f[11])?;
                    Some(GuardActionSt32 {
                        base_reg,
                        offset,
                        value,
                    })
                } else {
                    None
                };
                let mod_guards = table.guards.entry(f[2].to_string()).or_default();
                if mod_guards.contains_key(&off) {
                    bail!("{where_str}: {}+{off:#x} guarded twice", f[2]);
                }
                mod_guards.insert(
                    off,
                    PatchGuard {
                        set_idx,
                        target,
                        kind,
                        reg,
                        orig,
                        action,
                    },
                );
            }
            "spin" if f.len() >= 4 => {
                if !bases.contains_key(f[1]) {
                    bail!("{where_str}: module {} not in the layout", f[1]);
                }
                let head = parse_hex_u64(f[2])?;
                let mod_spins = table.spins.entry(f[1].to_string()).or_default();
                for &b_str in &f[3..] {
                    let b = parse_hex_u64(b_str)?;
                    if mod_spins.contains_key(&b) {
                        bail!("{where_str}: {}+{b:#x} is a back-edge twice", f[1]);
                    }
                    mod_spins.insert(b, head);
                }
            }
            _ => bail!("{where_str}: cannot parse {raw:?}"),
        }
    }

    let &(base, size) = bases
        .get("main")
        .ok_or_else(|| anyhow::anyhow!("main not in layout"))?;
    let page = (base + size + PAGE - 1) & !(PAGE - 1);
    let nxt = mods.iter().map(|m| m.base).filter(|&b| b > base).min();
    if let Some(n) = nxt
        && page + PAGE > n
    {
        bail!("no room for the patch page after main ({page:#x})");
    }
    table.page = page;
    Ok(table)
}

/// Merge code patches shipped in `<mods_dir>/<mod>/mod.json`.
pub fn load_mods(table: &mut PatchTable, mods_dir: &Path, bases: &HashMap<String, u64>) -> Result<()> {
    let Ok(rd) = fs::read_dir(mods_dir) else {
        return Ok(());
    };
    let mut names: Vec<String> = rd
        .filter_map(|e| e.ok())
        .filter_map(|e| e.file_name().into_string().ok())
        .collect();
    names.sort();

    for name in names {
        let path = mods_dir.join(&name).join("mod.json");
        let Ok(raw) = fs::read_to_string(&path) else {
            continue;
        };
        let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
            continue;
        };
        let Some(mp) = val.get("patches").and_then(|v| v.as_object()) else {
            continue;
        };
        let where_str = format!("{}: patches", path.display());
        let mut index: HashMap<String, usize> = table
            .sets
            .iter()
            .enumerate()
            .map(|(i, s)| (s.name.clone(), i))
            .collect();

        let clash = |table: &PatchTable, module: &str, off: u64, nwords: usize| -> Option<String> {
            if table.sites.get(module).is_some_and(|m| m.contains_key(&off)) {
                return table.sources.get(&(module.to_string(), off)).cloned();
            }
            if let Some(sp_map) = table.spans.get(module) {
                for (&o, sp) in sp_map {
                    if off < o + 4 * sp.words.len() as u64 && o < off + 4 * nwords as u64 {
                        return table.sources.get(&(module.to_string(), o)).cloned();
                    }
                }
            }
            None
        };

        if let Some(spans) = mp.get("spans").and_then(|v| v.as_array()) {
            for sp in spans {
                let obj = sp
                    .as_object()
                    .ok_or_else(|| anyhow::anyhow!("{where_str}: span must be an object"))?;
                for k in ["set", "env", "module", "off", "words"] {
                    if !obj.contains_key(k) {
                        bail!("{where_str}: span misses \"{k}\"");
                    }
                }
                let set_name = obj["set"].as_str().unwrap_or("");
                let env_name = obj["env"].as_str().unwrap_or("");
                let mod_name = obj["module"].as_str().unwrap_or("");
                if !(env_name.starts_with("NS2_")
                    || env_name.starts_with("MKW_")
                    || env_name.starts_with("DKB_")
                    || env_name.starts_with("TOTK_"))
                {
                    bail!("{where_str}: env switch {env_name} needs a known game/NS2 prefix");
                }
                let set_idx = if let Some(&idx) = index.get(set_name) {
                    if table.sets[idx].env != env_name {
                        bail!("{where_str}: set {set_name} has two env switches");
                    }
                    idx
                } else {
                    let idx = table.sets.len();
                    index.insert(set_name.to_string(), idx);
                    table.sets.push(PatchSet {
                        name: set_name.to_string(),
                        env: env_name.to_string(),
                        default: 0,
                    });
                    idx
                };
                if !bases.contains_key(mod_name) {
                    bail!("{where_str}: module {mod_name} not in the layout");
                }
                let off = parse_hex_u64(obj["off"].as_str().unwrap_or(""))?;
                let words_arr = obj["words"]
                    .as_array()
                    .ok_or_else(|| anyhow::anyhow!("{where_str}: span {set_name} words must be array"))?;
                let mut words = Vec::with_capacity(words_arr.len());
                for w in words_arr {
                    words.push(parse_hex_u32(w.as_str().unwrap_or(""))?);
                }
                if words.is_empty() {
                    bail!("{where_str}: span {set_name} is empty");
                }
                if let Some(other) = clash(table, mod_name, off, words.len())
                    && other != name
                {
                    bail!("{where_str}: span at {mod_name}+{off:#x} overlaps {other}, not merged");
                }
                if let Some(sites) = table.sites.get(mod_name) {
                    for &o in sites.keys() {
                        if o >= off && o < off + 4 * words.len() as u64 {
                            bail!("{where_str}: {mod_name}+{o:#x} is both a site and in a span");
                        }
                    }
                }
                let mod_spans = table.spans.entry(mod_name.to_string()).or_default();
                if mod_spans.contains_key(&off) {
                    bail!("{where_str}: {mod_name}+{off:#x} spanned twice");
                }
                for (&o, existing) in mod_spans.iter() {
                    if off < o + 4 * existing.words.len() as u64 && o < off + 4 * words.len() as u64 {
                        bail!("{where_str}: {mod_name}+{off:#x} overlaps the span at {o:#x}");
                    }
                }
                mod_spans.insert(off, PatchSpan { set_idx, words });
                table.sources.insert((mod_name.to_string(), off), name.clone());
            }
        }

        if let Some(sites) = mp.get("sites").and_then(|v| v.as_array()) {
            for st in sites {
                let obj = st
                    .as_object()
                    .ok_or_else(|| anyhow::anyhow!("{where_str}: site must be an object"))?;
                for k in ["set", "env", "module", "off", "orig", "repl"] {
                    if !obj.contains_key(k) {
                        bail!("{where_str}: site misses \"{k}\"");
                    }
                }
                let set_name = obj["set"].as_str().unwrap_or("");
                let env_name = obj["env"].as_str().unwrap_or("");
                let mod_name = obj["module"].as_str().unwrap_or("");
                if !(env_name.starts_with("NS2_")
                    || env_name.starts_with("MKW_")
                    || env_name.starts_with("DKB_")
                    || env_name.starts_with("TOTK_"))
                {
                    bail!("{where_str}: env switch {env_name} needs a known game/NS2 prefix");
                }
                let set_idx = if let Some(&idx) = index.get(set_name) {
                    if table.sets[idx].env != env_name {
                        bail!("{where_str}: set {set_name} has two env switches");
                    }
                    idx
                } else {
                    let idx = table.sets.len();
                    index.insert(set_name.to_string(), idx);
                    table.sets.push(PatchSet {
                        name: set_name.to_string(),
                        env: env_name.to_string(),
                        default: 0,
                    });
                    idx
                };
                if !bases.contains_key(mod_name) {
                    bail!("{where_str}: module {mod_name} not in the layout");
                }
                let off = parse_hex_u64(obj["off"].as_str().unwrap_or(""))?;
                let orig = parse_hex_u32(obj["orig"].as_str().unwrap_or(""))?;
                let repl_arr = obj["repl"]
                    .as_array()
                    .ok_or_else(|| anyhow::anyhow!("{where_str}: site {set_name} repl must be array"))?;
                let mut repl = Vec::with_capacity(repl_arr.len());
                for w in repl_arr {
                    let s = w.as_str().unwrap_or("");
                    if let Some(rest) = s.strip_prefix("@page:x") {
                        let reg = u32::from_str_radix(rest, 16)
                            .with_context(|| format!("{where_str}: invalid reg {s}"))?;
                        repl.push(PatchWord::Page(reg));
                    } else {
                        repl.push(PatchWord::Raw(parse_hex_u32(s)?));
                    }
                }
                if let Some(other) = clash(table, mod_name, off, 1)
                    && other != name
                {
                    bail!("{where_str}: site at {mod_name}+{off:#x} overlaps {other}, not merged");
                }
                if let Some(spans) = table.spans.get(mod_name) {
                    for (&o, sp) in spans {
                        if off >= o && off < o + 4 * sp.words.len() as u64 {
                            bail!("{where_str}: {mod_name}+{off:#x} is both a site and in a span");
                        }
                    }
                }
                let mod_sites = table.sites.entry(mod_name.to_string()).or_default();
                if mod_sites.contains_key(&off) {
                    bail!("{where_str}: {mod_name}+{off:#x} patched twice");
                }
                mod_sites.insert(off, PatchSite { set_idx, repl, orig });
                table.sources.insert((mod_name.to_string(), off), name.clone());
            }
        }
    }
    Ok(())
}

/// Target of a direct branch `w` at `a` (`b`, `b.cond`, `cbz`/`cbnz`, `tbz`/`tbnz`), or `None`.
pub fn branch_target(w: u32, a: u64) -> Option<u64> {
    if (w >> 26) == 0x05 {
        let imm = (((w & 0x03FF_FFFF) ^ 0x0200_0000) as i64) - 0x0200_0000;
        return Some((a as i64 + (imm << 2)) as u64);
    }
    if (w & 0xFF00_0010) == 0x5400_0000 || (w & 0x7E00_0000) == 0x3400_0000 {
        let imm = ((((w >> 5) & 0x7FFFF) ^ 0x40000) as i64) - 0x40000;
        return Some((a as i64 + (imm << 2)) as u64);
    }
    if (w & 0x7E00_0000) == 0x3600_0000 {
        let imm = ((((w >> 5) & 0x3FFF) ^ 0x2000) as i64) - 0x2000;
        return Some((a as i64 + (imm << 2)) as u64);
    }
    None
}

/// Verify all patch sites, spans, and spins for module `name` match the module's bytes.
pub fn check(table: &PatchTable, module: &Module, name: &str) -> Result<()> {
    if let Some(sites) = table.sites.get(name) {
        for (&off, site) in sites {
            let a = module.base + off;
            if !module.in_text(a) {
                bail!("{name}+{off:#x}: patch site outside .text");
            }
            let have = module.word(a);
            if have != site.orig {
                bail!(
                    "{name}+{off:#x}: module has {have:08x}, the patch expects {:08x}",
                    site.orig
                );
            }
        }
    }
    if let Some(spans) = table.spans.get(name) {
        for (&off, span) in spans {
            for (i, &want) in span.words.iter().enumerate() {
                let a = module.base + off + 4 * i as u64;
                if !module.in_text(a) {
                    bail!("{name}+{off:#x}: patch span outside .text");
                }
                let have = module.word(a);
                if have != want {
                    bail!(
                        "{name}+{:#x}: module has {have:08x}, the span expects {want:08x}",
                        off + 4 * i as u64
                    );
                }
            }
        }
    }
    if let Some(guards) = table.guards.get(name) {
        for (&off, g) in guards {
            let a = module.base + off;
            let t = module.base + g.target;
            if !module.in_text(a) || !module.in_text(t) {
                bail!("{name}+{off:#x}: guard or its target {name}+{:#x} outside .text", g.target);
            }
            let have = module.word(a);
            if have != g.orig {
                bail!(
                    "{name}+{off:#x}: module has {have:08x}, the guard expects {:08x}",
                    g.orig
                );
            }
        }
    }
    if let Some(spins) = table.spins.get(name) {
        for (&b, &head) in spins {
            let a = module.base + b;
            if !module.in_text(a) || branch_target(module.word(a), a) != Some(module.base + head) {
                bail!(
                    "{name}+{b:#x}: not a direct branch to the spin wait head {name}+{head:#x}"
                );
            }
        }
    }
    Ok(())
}

/// Generate `patches.h` matching `recomp/patches.py::header_text`.
pub fn header_text(table: &PatchTable, marker: &str) -> String {
    let sets_str = table
        .sets
        .iter()
        .enumerate()
        .map(|(i, s)| format!("X({i}, {}, \"{}\", {})", s.name, s.env, s.default))
        .collect::<Vec<_>>()
        .join(" ");
    let img_str = table
        .image
        .iter()
        .map(|(m, off, data)| {
            let escaped: String = data.iter().map(|b| format!("\\x{b:02x}")).collect();
            format!("X(\"{m}\", {off:#x}, \"{escaped}\", {})", data.len())
        })
        .collect::<Vec<_>>()
        .join(" ");
    let lines = [
        format!(
            "// {marker}: code patch sets, generated by recomp/gen.py --patches. Do not edit or commit."
        ),
        "#pragma once".to_string(),
        String::new(),
        format!("#define RT_PATCH_COUNT {}", table.sets.len()),
        format!("#define RT_PATCH_PAGE {:#x}ull", table.page),
        "// X(index, name, env switch, default)".to_string(),
        format!("#define RT_PATCH_SETS(X) {sets_str}"),
        String::new(),
        "// the enabled code mods' bytes (gen.py --image): X(module, offset, \"bytes\", count)"
            .to_string(),
        format!("#define RT_IMAGE_PATCH_COUNT {}", table.image.len()),
        format!("#define RT_IMAGE_PATCHES(X) {img_str}"),
        String::new(),
    ];
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_guard_ptr_and_vcall_with_st32() {
        let mods = vec![ModuleLayout {
            name: "main".to_string(),
            base: 0x70_0000_0000,
            size: 0x0245_0000,
        }];
        let text = "\
set poolguard DKB_FIX_POOL_GUARD 1
guard poolguard main 410df0 410d4c ptr x9 f9401927 st32 x29 -2c ffffffff
guard poolguard main 41075c 410d4c vcall x9 b940028a
";
        let path = std::env::temp_dir().join("st_lifter_guard_test.txt");
        std::fs::write(&path, text).unwrap();
        let table = load(&path, &mods).unwrap();
        let _ = std::fs::remove_file(&path);
        let guards = table.guards.get("main").expect("main guards");
        assert_eq!(guards.len(), 2);
        let g0 = &guards[&0x410df0];
        assert_eq!(g0.orig, 0xf940_1927);
        assert_eq!(g0.reg, 9);
        assert_eq!(g0.target, 0x410d4c);
        assert_eq!(g0.kind, GuardKind::Ptr);
        let act = g0.action.expect("st32 action");
        assert_eq!(act.base_reg, 29);
        assert_eq!(act.offset, -0x2c);
        assert_eq!(act.value, 0xffff_ffff);
        let g1 = &guards[&0x41075c];
        assert_eq!(g1.kind, GuardKind::Vcall);
        assert_eq!(g1.orig, 0xb940_028a);
        assert_eq!(g1.reg, 9);
        assert!(g1.action.is_none());
    }
}

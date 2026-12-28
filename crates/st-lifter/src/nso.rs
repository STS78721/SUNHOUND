//! NSO0 loader: decompress segments (LZ4 / ZBIC), build the memory image, parse MOD0/dynamic info.

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::OnceLock;

use anyhow::{Context, Result, bail};

pub const DT_NULL: u64 = 0;
pub const DT_NEEDED: u64 = 1;
pub const DT_PLTRELSZ: u64 = 2;
pub const DT_HASH: u64 = 4;
pub const DT_STRTAB: u64 = 5;
pub const DT_SYMTAB: u64 = 6;
pub const DT_RELA: u64 = 7;
pub const DT_RELASZ: u64 = 8;
pub const DT_STRSZ: u64 = 10;
pub const DT_JMPREL: u64 = 23;
pub const DT_RELRSZ: u64 = 0x23;
pub const DT_RELR: u64 = 0x24;
pub const DT_RELACOUNT: u64 = 0x6FFF_FFF9;
pub const DT_GNU_HASH: u64 = 0x6FFF_FEF5;

pub const R_AARCH64_ABS64: u32 = 257;
pub const R_AARCH64_GLOB_DAT: u32 = 1025;
pub const R_AARCH64_JUMP_SLOT: u32 = 1026;
pub const R_AARCH64_RELATIVE: u32 = 1027;

#[derive(Debug, Clone)]
pub struct Sym {
    pub name: String,
    pub info: u8,
    pub shndx: u16,
    pub value: u64,
    pub size: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct Reloc {
    pub offset: u64,
    pub typ: u32,
    pub sym: u32,
    pub addend: i64,
}

#[derive(Debug)]
pub struct Nso {
    pub is_nro: bool,
    pub build_id: String,
    pub text: (u32, u32),
    pub rodata: (u32, u32),
    pub data: (u32, u32),
    pub bss_size: u32,
    pub size: usize,
    pub image: Vec<u8>,
    pub dynamic: usize,
    pub bss_start: usize,
    pub bss_end: usize,
    pub eh_start: usize,
    pub eh_end: usize,
    pub module_obj: usize,
    pub dyn_entries: HashMap<u64, u64>,
    pub strtab: usize,
    pub needed: Vec<String>,
    pub syms: Vec<Sym>,
    pub relocs: Vec<Reloc>,
}

fn read_u16(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes(buf[off..off + 2].try_into().unwrap())
}

fn read_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}

fn read_i32(buf: &[u8], off: usize) -> i32 {
    i32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}

fn read_u64(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
}

fn read_i64(buf: &[u8], off: usize) -> i64 {
    i64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
}

fn bytes_to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0xF) as usize] as char);
    }
    out
}

fn zbic_decompress(src: &[u8], dec_size: usize) -> Result<Vec<u8>> {
    let out = zstd::bulk::decompress(src, dec_size)
        .with_context(|| format!("ZBIC/zstd decompression failed (expected {dec_size:#x} bytes)"))?;
    if out.len() != dec_size {
        bail!(
            "ZBIC decompression failed: got {:#x}, expected {:#x}",
            out.len(),
            dec_size
        );
    }
    Ok(out)
}

impl Nso {
    /// Fast header-only size and build-id calculation matching `Nso::load(path)?` for both NSO0 and NRO0.
    pub fn header_info(path: &Path) -> Result<(u64, String, bool)> {
        use std::io::Read;
        let mut f = fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mut hdr = [0u8; 0x80];
        f.read_exact(&mut hdr)
            .with_context(|| format!("read NSO/NRO header {}", path.display()))?;
        if &hdr[..4] == b"NSO0" {
            let flags = read_u32(&hdr, 0x0C);
            let data_mem_off = read_u32(&hdr, 0x34) as u64;
            let data_dec_size = read_u32(&hdr, 0x38) as u64;
            let data_comp_size = read_u32(&hdr, 0x68) as u64;
            let bss_size = read_u32(&hdr, 0x3C) as u64;
            let data_len = if (flags & (1 << 2)) != 0 {
                data_dec_size
            } else {
                data_comp_size
            };
            let end = data_mem_off + data_len + bss_size;
            let bid_slice = &hdr[0x40..0x60];
            let bid_end = bid_slice
                .iter()
                .rposition(|&b| b != 0)
                .map_or(0, |i| i + 1);
            return Ok((((end + 0xFFF) & !0xFFF), bytes_to_hex(&bid_slice[..bid_end]), false));
        }
        if &hdr[0x10..0x14] == b"NRO0" {
            let d_off = read_u32(&hdr, 0x30) as u64;
            let d_sz = read_u32(&hdr, 0x34) as u64;
            let bss_size = read_u32(&hdr, 0x38) as u64;
            let end = d_off + d_sz + bss_size;
            let build_id = bytes_to_hex(&hdr[0x40..0x60]);
            return Ok((((end + 0xFFF) & !0xFFF), build_id, true));
        }
        bail!("{}: not an NSO0 or NRO0 file", path.display());
    }

    /// Fast header-only size calculation matching `Nso::load(path)?.size`.
    pub fn image_size(path: &Path) -> Result<u64> {
        Ok(Self::header_info(path)?.0)
    }

    pub fn load(path: &Path) -> Result<Self> {
        let raw = fs::read(path).with_context(|| format!("read {}", path.display()))?;
        Self::from_bytes(&raw, &path.display().to_string())
    }

    pub fn from_bytes(raw: &[u8], label: &str) -> Result<Self> {
        if raw.len() >= 0x80 && &raw[0x10..0x14] == b"NRO0" {
            let nro_size = read_u32(raw, 0x18) as usize;
            let t_off = read_u32(raw, 0x20);
            let t_sz = read_u32(raw, 0x24);
            let r_off = read_u32(raw, 0x28);
            let r_sz = read_u32(raw, 0x2C);
            let d_off = read_u32(raw, 0x30);
            let d_sz = read_u32(raw, 0x34);
            let bss_size = read_u32(raw, 0x38);
            let build_id = bytes_to_hex(&raw[0x40..0x60]);
            let end = d_off as usize + d_sz as usize + bss_size as usize;
            let size = (end + 0xFFF) & !0xFFF;
            let mut image = vec![0u8; size];
            let copy_len = raw.len().min(nro_size).min(size);
            image[..copy_len].copy_from_slice(&raw[..copy_len]);
            let mut nso = Nso {
                is_nro: true,
                build_id,
                text: (t_off, t_sz),
                rodata: (r_off, r_sz),
                data: (d_off, d_sz),
                bss_size,
                size,
                image,
                dynamic: 0,
                bss_start: 0,
                bss_end: 0,
                eh_start: 0,
                eh_end: 0,
                module_obj: 0,
                dyn_entries: HashMap::new(),
                strtab: 0,
                needed: Vec::new(),
                syms: Vec::new(),
                relocs: Vec::new(),
            };
            nso.parse_mod0(label)?;
            return Ok(nso);
        }
        if raw.len() < 0x100 || &raw[..4] != b"NSO0" {
            bail!("{label}: not an NSO0 or NRO0 file");
        }
        let flags = read_u32(raw, 0x0C);
        let bid_slice = &raw[0x40..0x60];
        let bid_end = bid_slice
            .iter()
            .rposition(|&b| b != 0)
            .map_or(0, |i| i + 1);
        let build_id = bytes_to_hex(&bid_slice[..bid_end]);

        let mut segs: Vec<(u32, Vec<u8>)> = Vec::with_capacity(3);
        for i in 0..3 {
            let base = 0x10 + i * 0x10;
            let file_off = read_u32(raw, base) as usize;
            let mem_off = read_u32(raw, base + 4);
            let dec_size = read_u32(raw, base + 8) as usize;
            let comp_size = read_u32(raw, 0x60 + i * 4) as usize;
            if file_off + comp_size > raw.len() {
                bail!("{label}: segment {i} out of file bounds");
            }
            let src = &raw[file_off..file_off + comp_size];
            let data = if (flags & (1 << i)) != 0 {
                if (flags & 0x80) != 0 {
                    zbic_decompress(src, dec_size)?
                } else {
                    lz4_flex::block::decompress(src, dec_size)
                        .with_context(|| format!("{label}: LZ4 decompress segment {i} failed"))?
                }
            } else {
                src.to_vec()
            };
            segs.push((mem_off, data));
        }

        let bss_size = read_u32(raw, 0x3C);
        let text = (segs[0].0, segs[0].1.len() as u32);
        let rodata = (segs[1].0, segs[1].1.len() as u32);
        let data = (segs[2].0, segs[2].1.len() as u32);
        let end = segs[2].0 as usize + segs[2].1.len() + bss_size as usize;
        let size = (end + 0xFFF) & !0xFFF;

        let mut image = vec![0u8; size];
        for (off, seg) in &segs {
            let o = *off as usize;
            image[o..o + seg.len()].copy_from_slice(seg);
        }

        let mut nso = Nso {
            is_nro: false,
            build_id,
            text,
            rodata,
            data,
            bss_size,
            size,
            image,
            dynamic: 0,
            bss_start: 0,
            bss_end: 0,
            eh_start: 0,
            eh_end: 0,
            module_obj: 0,
            dyn_entries: HashMap::new(),
            strtab: 0,
            needed: Vec::new(),
            syms: Vec::new(),
            relocs: Vec::new(),
        };
        nso.parse_mod0(label)?;
        Ok(nso)
    }

    #[inline]
    pub fn u32_at(&self, off: usize) -> u32 {
        read_u32(&self.image, off)
    }

    #[inline]
    pub fn u64_at(&self, off: usize) -> u64 {
        read_u64(&self.image, off)
    }

    pub fn cstr(&self, off: usize) -> String {
        if off >= self.image.len() {
            return String::new();
        }
        let slice = &self.image[off..];
        let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
        String::from_utf8_lossy(&slice[..end]).into_owned()
    }

    fn parse_mod0(&mut self, label: &str) -> Result<()> {
        let mod0 = self.u32_at(4) as usize;
        if mod0 + 28 > self.image.len() || &self.image[mod0..mod0 + 4] != b"MOD0" {
            bail!("{label}: missing MOD0 header at {mod0:#x}");
        }
        let rel = |img: &[u8], i: usize| -> usize {
            (mod0 as isize + read_i32(img, mod0 + 4 + i * 4) as isize) as usize
        };
        self.dynamic = rel(&self.image, 0);
        self.bss_start = rel(&self.image, 1);
        self.bss_end = rel(&self.image, 2);
        self.eh_start = rel(&self.image, 3);
        self.eh_end = rel(&self.image, 4);
        self.module_obj = rel(&self.image, 5);

        let mut needed_offs = Vec::new();
        let mut off = self.dynamic;
        while off + 16 <= self.image.len() {
            let tag = self.u64_at(off);
            let val = self.u64_at(off + 8);
            off += 16;
            if tag == DT_NULL {
                break;
            }
            if tag == DT_NEEDED {
                needed_offs.push(val as usize);
            }
            self.dyn_entries.entry(tag).or_insert(val);
        }

        let strtab = self.dyn_entries.get(&DT_STRTAB).copied().unwrap_or(0) as usize;
        self.strtab = strtab;
        self.needed = needed_offs.into_iter().map(|n| self.cstr(strtab + n)).collect();

        let nsyms = self.symbol_count();
        if nsyms > 0
            && let Some(&st) = self.dyn_entries.get(&DT_SYMTAB)
        {
            let st = st as usize;
            self.syms.reserve(nsyms);
            for i in 0..nsyms {
                let o = st + i * 24;
                if o + 24 > self.image.len() {
                    break;
                }
                let name_off = read_u32(&self.image, o) as usize;
                let info = self.image[o + 4];
                let shndx = read_u16(&self.image, o + 6);
                let value = read_u64(&self.image, o + 8);
                let size = read_u64(&self.image, o + 16);
                let name = self.cstr(strtab + name_off);
                self.syms.push(Sym {
                    name,
                    info,
                    shndx,
                    value,
                    size,
                });
            }
        }

        for (base_tag, size_tag) in [(DT_RELA, DT_RELASZ), (DT_JMPREL, DT_PLTRELSZ)] {
            if let (Some(&b), Some(&sz)) = (
                self.dyn_entries.get(&base_tag),
                self.dyn_entries.get(&size_tag),
            ) {
                let b = b as usize;
                let n = (sz / 24) as usize;
                self.relocs.reserve(n);
                for i in 0..n {
                    let o = b + i * 24;
                    let r_off = read_u64(&self.image, o);
                    let r_info = read_u64(&self.image, o + 8);
                    let r_add = read_i64(&self.image, o + 16);
                    self.relocs.push(Reloc {
                        offset: r_off,
                        typ: (r_info & 0xFFFF_FFFF) as u32,
                        sym: (r_info >> 32) as u32,
                        addend: r_add,
                    });
                }
            }
        }

        if let (Some(&relr), Some(&relrsz)) = (
            self.dyn_entries.get(&DT_RELR),
            self.dyn_entries.get(&DT_RELRSZ),
        ) {
            let relr = relr as usize;
            let count = (relrsz / 8) as usize;
            let mut where_addr: u64 = 0;
            for i in 0..count {
                let e = self.u64_at(relr + i * 8);
                if (e & 1) == 0 {
                    let addend = self.u64_at(e as usize) as i64;
                    self.relocs.push(Reloc {
                        offset: e,
                        typ: R_AARCH64_RELATIVE,
                        sym: 0,
                        addend,
                    });
                    where_addr = e + 8;
                    continue;
                }
                for k in 0..63u64 {
                    if ((e >> (k + 1)) & 1) != 0 {
                        let a = where_addr + k * 8;
                        let addend = self.u64_at(a as usize) as i64;
                        self.relocs.push(Reloc {
                            offset: a,
                            typ: R_AARCH64_RELATIVE,
                            sym: 0,
                            addend,
                        });
                    }
                }
                where_addr += 63 * 8;
            }
        }

        Ok(())
    }

    pub fn symbol_count(&self) -> usize {
        if let Some(&h) = self.dyn_entries.get(&DT_HASH) {
            return self.u32_at(h as usize + 4) as usize;
        }
        let Some(&h) = self.dyn_entries.get(&DT_GNU_HASH) else {
            return 0;
        };
        let h = h as usize;
        let nbuckets = self.u32_at(h) as usize;
        let symoffset = self.u32_at(h + 4) as usize;
        let bloom_size = self.u32_at(h + 8) as usize;
        let buckets = h + 16 + bloom_size * 8;
        let mut last = 0usize;
        for i in 0..nbuckets {
            let v = self.u32_at(buckets + 4 * i) as usize;
            if v > last {
                last = v;
            }
        }
        if last < symoffset {
            return symoffset;
        }
        let chains = buckets + 4 * nbuckets;
        while (self.u32_at(chains + 4 * (last - symoffset)) & 1) == 0 {
            last += 1;
        }
        last + 1
    }

    pub fn imports(&self) -> Vec<&Sym> {
        self.syms
            .iter()
            .filter(|s| !s.name.is_empty() && s.shndx == 0)
            .collect()
    }

    pub fn exports(&self) -> Vec<&Sym> {
        self.syms
            .iter()
            .filter(|s| !s.name.is_empty() && s.shndx != 0)
            .collect()
    }
}

/// Loaded NSO module at its guest base, ready for discovery, jump-table resolution, and parallel lifting.
pub struct Module {
    pub name: String,
    pub nso: Nso,
    pub base: u64,
    pub image: Vec<u8>,
    pub lo: u64,
    pub hi: u64,
    pub words: Vec<u32>,
    /// Cached sorted (targets, sources) of every direct branch in `.text` (computed lazily once).
    pub(crate) branch_index: OnceLock<(Vec<u64>, Vec<u64>)>,
    /// Cached exception landing pads from `.eh_frame` LSDAs (computed lazily once).
    pub(crate) landing_pads: OnceLock<HashMap<u64, Vec<(u64, u64)>>>,
}

impl Module {
    pub fn load(name: &str, path: &Path, base: u64, image_patches: &[(usize, Vec<u8>)]) -> Result<Self> {
        let nso = Nso::load(path)?;
        let mut image = nso.image.clone();
        for (off, data) in image_patches {
            if off + data.len() > image.len() {
                bail!("{name}: image patch at {off:#x}+{} out of bounds", data.len());
            }
            image[*off..*off + data.len()].copy_from_slice(data);
        }
        let text_off = nso.text.0 as usize;
        let text_len = nso.text.1 as usize;
        let nwords = text_len / 4;
        let mut words = Vec::with_capacity(nwords);
        for chunk in image[text_off..text_off + nwords * 4].chunks_exact(4) {
            words.push(u32::from_le_bytes(chunk.try_into().unwrap()));
        }
        let lo = base + nso.text.0 as u64;
        let hi = lo + nso.text.1 as u64;
        Ok(Module {
            name: name.to_string(),
            nso,
            base,
            image,
            lo,
            hi,
            words,
            branch_index: OnceLock::new(),
            landing_pads: OnceLock::new(),
        })
    }

    #[inline]
    pub fn in_text(&self, a: u64) -> bool {
        a >= self.lo && a < self.hi && (a & 3) == 0
    }

    #[inline]
    pub fn in_image(&self, a: u64, n: u64) -> bool {
        a >= self.base
            && a.checked_add(n)
                .is_some_and(|end| end <= self.base + self.image.len() as u64)
    }

    #[inline]
    pub fn word(&self, a: u64) -> u32 {
        self.words[((a - self.lo) >> 2) as usize]
    }

    /// Little-endian integer of `n` bytes (1, 2, 4, or 8) at guest address `a`.
    #[inline]
    pub fn read_int(&self, a: u64, n: usize, signed: bool) -> u64 {
        let o = (a - self.base) as usize;
        let mut v: u64 = 0;
        for i in 0..n {
            v |= (self.image[o + i] as u64) << (8 * i);
        }
        if signed && n < 8 {
            let bits = 8 * n;
            let shift = 64 - bits;
            (((v << shift) as i64) >> shift) as u64
        } else {
            v
        }
    }

    #[inline]
    pub fn in_const_mem(&self, a: u64, n: u64) -> bool {
        let Some(end) = a.checked_add(n) else {
            return false;
        };
        for (off, size) in [self.nso.text, self.nso.rodata] {
            let s = self.base + off as u64;
            let e = s + size as u64;
            if a >= s && end <= e {
                return true;
            }
        }
        false
    }
}

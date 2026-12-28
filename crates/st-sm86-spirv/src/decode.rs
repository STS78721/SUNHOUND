//! Complete 64-bit Maxwell (SM50/SM53) instruction decoder with 14-bit LUT.

use std::sync::OnceLock;

pub const RZ: u8 = 255;
pub const PT: u8 = 7;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OpKind {
    Unknown,
    Nop,
    // Move
    MovR,
    MovI,
    MovC,
    Mov32i,
    SelR,
    SelI,
    SelC,
    // Float ALU
    FaddR,
    FaddI,
    FaddC,
    Fadd32i,
    FmulR,
    FmulI,
    FmulC,
    Fmul32i,
    FfmaR,
    FfmaI,
    FfmaC,
    FfmaRc,
    Ffma32i,
    FmnmxR,
    FmnmxI,
    FmnmxC,
    FsetR,
    FsetI,
    FsetC,
    FsetpR,
    FsetpI,
    FsetpC,
    Mufu,
    RroR,
    RroI,
    RroC,
    Fswzadd,
    // Half-float ALU
    Hadd2R,
    Hadd2I,
    Hadd2C,
    Hadd232i,
    Hmul2R,
    Hmul2I,
    Hmul2C,
    Hmul232i,
    Hfma2R,
    Hfma2I,
    Hfma2C,
    Hfma2Rc,
    Hfma232i,
    Hset2R,
    Hset2I,
    Hset2C,
    Hsetp2R,
    Hsetp2I,
    Hsetp2C,
    // Double ALU
    DaddR,
    DaddI,
    DaddC,
    DmulR,
    DmulI,
    DmulC,
    DfmaR,
    DfmaI,
    DfmaC,
    DfmaRc,
    DmnmxR,
    DmnmxI,
    DmnmxC,
    DsetpR,
    DsetpI,
    DsetpC,
    // Conversions
    F2fR,
    F2fI,
    F2fC,
    F2iR,
    F2iI,
    F2iC,
    I2fR,
    I2fI,
    I2fC,
    I2iR,
    I2iI,
    I2iC,
    // Integer ALU
    IaddR,
    IaddI,
    IaddC,
    Iadd32i,
    Iadd3R,
    Iadd3I,
    Iadd3C,
    IscaddR,
    IscaddI,
    IscaddC,
    Iscadd32i,
    ImadR,
    ImadI,
    ImadC,
    ImadRc,
    Imad32i,
    ImulR,
    ImulI,
    ImulC,
    Imul32i,
    XmadR,
    XmadI,
    XmadC,
    XmadRc,
    ImnmxR,
    ImnmxI,
    ImnmxC,
    IsetR,
    IsetI,
    IsetC,
    IsetpR,
    IsetpI,
    IsetpC,
    IcmpR,
    IcmpI,
    IcmpC,
    IcmpRc,
    LeaR,
    LeaI,
    LeaC,
    LeaHiR,
    LeaHiC,
    // Logic / Bitfield / Shift
    LopR,
    LopI,
    LopC,
    Lop3R,
    Lop3I,
    Lop3C,
    Lop32i,
    ShlR,
    ShlI,
    ShlC,
    ShrR,
    ShrI,
    ShrC,
    ShfLR,
    ShfLI,
    ShfRR,
    ShfRI,
    BfeR,
    BfeI,
    BfeC,
    BfiR,
    BfiI,
    BfiC,
    BfiRc,
    PopcR,
    PopcI,
    PopcC,
    FloR,
    FloI,
    FloC,
    PrmtR,
    PrmtI,
    PrmtC,
    PrmtRc,
    // Predicate / Special
    Pset,
    Psetp,
    Cset,
    Csetp,
    P2rR,
    P2rI,
    P2rC,
    R2pR,
    R2pI,
    R2pC,
    S2r,
    Cs2r,
    // Warp
    Vote,
    Shfl,
    Redux,
    Hmma,
    // Control Flow & Barriers
    Bra,
    Brx,
    Cal,
    Ret,
    Exit,
    Kil,
    Ssy,
    Sync,
    Pbk,
    Brk,
    Pcnt,
    Cont,
    Pret,
    Bar,
    Membar,
    Depbar,
    // Memory
    Ldc,
    Ldg,
    Stg,
    Lds,
    Sts,
    Ldl,
    Stl,
    Ld,
    St,
    Atom,
    AtomCas,
    Atoms,
    AtomsCas,
    Red,
    // Attributes & Geometry
    Al2p,
    Ald,
    Ast,
    Ipa,
    Isberd,
    OutR,
    OutI,
    OutC,
    // Texture
    Tex,
    TexB,
    Texs,
    TexsF16,
    Tld,
    TldB,
    Tlds,
    TldsF16,
    Tld4,
    Tld4B,
    Tld4s,
    Tld4sF16,
    Txd,
    TxdB,
    Txq,
    TxqB,
    Tmml,
    TmmlB,
    // Surface / Storage Image
    Suld,
    SuldB,
    SuldD,
    SuldDB,
    Sust,
    SustB,
    SustD,
    SustDB,
    Suatom,
    SuatomB,
    SuatomB2,
    SuatomCas,
    SuatomCasB,
    Sured,
    SuredB,
}

#[derive(Debug, Clone, Copy)]
pub struct DecodedInst {
    pub addr: u32,
    pub raw: u64,
    pub kind: OpKind,
    pub pred: u8,
    pub pred_inv: bool,
}

impl DecodedInst {
    #[inline]
    pub fn is_always_false(&self) -> bool {
        self.pred == PT && self.pred_inv
    }

    #[inline]
    pub fn is_unconditional(&self) -> bool {
        self.pred == PT && !self.pred_inv
    }

    #[inline]
    pub fn rd(&self) -> u8 {
        (self.raw & 0xff) as u8
    }

    #[inline]
    pub fn ra(&self) -> u8 {
        ((self.raw >> 8) & 0xff) as u8
    }

    #[inline]
    pub fn rb(&self) -> u8 {
        ((self.raw >> 20) & 0xff) as u8
    }

    #[inline]
    pub fn rc(&self) -> u8 {
        ((self.raw >> 39) & 0xff) as u8
    }

    #[inline]
    pub fn imm20_raw(&self) -> u32 {
        (((self.raw >> 37) & 0x80000) | ((self.raw >> 20) & 0x7ffff)) as u32
    }

    #[inline]
    pub fn imm20_signed(&self) -> i32 {
        let v = self.imm20_raw();
        ((v << 12) as i32) >> 12
    }

    #[inline]
    pub fn imm20_float_bits(&self) -> u32 {
        self.imm20_raw() << 12
    }

    #[inline]
    pub fn imm32(&self) -> u32 {
        (self.raw >> 20) as u32
    }

    #[inline]
    pub fn cb_slot(&self) -> u32 {
        ((self.raw >> 34) & 0x1f) as u32
    }

    #[inline]
    pub fn cb_word_off(&self) -> u32 {
        ((self.raw >> 20) & 0x3fff) as u32
    }

    #[inline]
    pub fn branch_target(&self) -> u32 {
        let rel = (((self.raw >> 20) as i32) << 8) >> 8;
        (self.addr as i64 + rel as i64 + 8) as u32
    }

    #[inline]
    pub fn has_no_pred(&self) -> bool {
        matches!(
            self.kind,
            OpKind::Cal | OpKind::Ssy | OpKind::Pbk | OpKind::Pcnt | OpKind::Pret
        )
    }

    #[inline]
    pub fn ccc(&self) -> u32 {
        (self.raw & 0x1f) as u32
    }

    #[inline]
    pub fn is_terminator(&self) -> bool {
        matches!(
            self.kind,
            OpKind::Bra
                | OpKind::Brx
                | OpKind::Exit
                | OpKind::Ret
                | OpKind::Sync
                | OpKind::Brk
                | OpKind::Cont
        )
    }

    #[inline]
    pub fn is_unconditional_terminator(&self) -> bool {
        if !self.is_unconditional() {
            return false;
        }
        match self.kind {
            OpKind::Bra | OpKind::Brx | OpKind::Exit | OpKind::Ret | OpKind::Sync | OpKind::Brk | OpKind::Cont => {
                self.ccc() == 15 // Ccc::T
            }
            _ => false,
        }
    }
}

static LUT: OnceLock<Box<[OpKind; 16384]>> = OnceLock::new();

fn build_lut() -> Box<[OpKind; 16384]> {
    let mut table = Box::new([OpKind::Unknown; 16384]);
    let mut best_x = vec![99u8; 16384];

    let entries: &[(&str, OpKind)] = &[
        ("1110111110100x", OpKind::Al2p),
        ("1110111111011x", OpKind::Ald),
        ("1110111111110x", OpKind::Ast),
        ("11101101xxxxxx", OpKind::Atom),
        ("111011101111xx", OpKind::AtomCas),
        ("11101100xxxxxx", OpKind::Atoms),
        ("111011100xxxxx", OpKind::AtomsCas),
        ("1111000010101x", OpKind::Bar),
        ("0101110000000x", OpKind::BfeR),
        ("0011100x00000x", OpKind::BfeI),
        ("0100110000000x", OpKind::BfeC),
        ("0101101111110x", OpKind::BfiR),
        ("0011011x11110x", OpKind::BfiI),
        ("0100101111110x", OpKind::BfiC),
        ("0101001111110x", OpKind::BfiRc),
        ("111000100100xx", OpKind::Bra),
        ("111000110100xx", OpKind::Brk),
        ("111000100101xx", OpKind::Brx),
        ("111000100110xx", OpKind::Cal),
        ("111000110101xx", OpKind::Cont),
        ("0101000010011x", OpKind::Cset),
        ("0101000010100x", OpKind::Csetp),
        ("0101000011001x", OpKind::Cs2r),
        ("0101110001110x", OpKind::DaddR),
        ("0011100x01110x", OpKind::DaddI),
        ("0100110001110x", OpKind::DaddC),
        ("1111000011110x", OpKind::Depbar),
        ("010110110111xx", OpKind::DfmaR),
        ("0011011x0111xx", OpKind::DfmaI),
        ("010010110111xx", OpKind::DfmaC),
        ("010100110111xx", OpKind::DfmaRc),
        ("0101110001010x", OpKind::DmnmxR),
        ("0011100x01010x", OpKind::DmnmxI),
        ("0100110001010x", OpKind::DmnmxC),
        ("0101110010000x", OpKind::DmulR),
        ("0011100x10000x", OpKind::DmulI),
        ("0100110010000x", OpKind::DmulC),
        ("010110111000xx", OpKind::DsetpR),
        ("0011011x1000xx", OpKind::DsetpI),
        ("010010111000xx", OpKind::DsetpC),
        ("111000110000xx", OpKind::Exit),
        ("0101110010101x", OpKind::F2fR),
        ("0011100x10101x", OpKind::F2fI),
        ("0100110010101x", OpKind::F2fC),
        ("0101110010110x", OpKind::F2iR),
        ("0011100x10110x", OpKind::F2iI),
        ("0100110010110x", OpKind::F2iC),
        ("0101110001011x", OpKind::FaddR),
        ("0011100x01011x", OpKind::FaddI),
        ("0100110001011x", OpKind::FaddC),
        ("000010xxxxxxxx", OpKind::Fadd32i),
        ("010110011xxxxx", OpKind::FfmaR),
        ("0011001x1xxxxx", OpKind::FfmaI),
        ("010010011xxxxx", OpKind::FfmaC),
        ("010100011xxxxx", OpKind::FfmaRc),
        ("000011xxxxxxxx", OpKind::Ffma32i),
        ("0101110000110x", OpKind::FloR),
        ("0011100x00110x", OpKind::FloI),
        ("0100110000110x", OpKind::FloC),
        ("0101110001100x", OpKind::FmnmxR),
        ("0011100x01100x", OpKind::FmnmxI),
        ("0100110001100x", OpKind::FmnmxC),
        ("0101110001101x", OpKind::FmulR),
        ("0011100x01101x", OpKind::FmulI),
        ("0100110001101x", OpKind::FmulC),
        ("00011110xxxxxx", OpKind::Fmul32i),
        ("01011000xxxxxx", OpKind::FsetR),
        ("0011000xxxxxxx", OpKind::FsetI),
        ("01001000xxxxxx", OpKind::FsetC),
        ("010110111011xx", OpKind::FsetpR),
        ("0011011x1011xx", OpKind::FsetpI),
        ("010010111011xx", OpKind::FsetpC),
        ("0101000011111x", OpKind::Fswzadd),
        ("0101110100010x", OpKind::Hadd2R),
        ("0111101x0xxxxx", OpKind::Hadd2I),
        ("0111101x1xxxxx", OpKind::Hadd2C),
        ("0010110xxxxxxx", OpKind::Hadd232i),
        ("0101110100000x", OpKind::Hfma2R),
        ("01110xxx0xxxxx", OpKind::Hfma2I),
        ("01110xxx1xxxxx", OpKind::Hfma2C),
        ("01100xxx1xxxxx", OpKind::Hfma2Rc),
        ("0010100xxxxxxx", OpKind::Hfma232i),
        ("0101110100001x", OpKind::Hmul2R),
        ("0111100x0xxxxx", OpKind::Hmul2I),
        ("0111100x1xxxxx", OpKind::Hmul2C),
        ("0010101xxxxxxx", OpKind::Hmul232i),
        ("0101110100011x", OpKind::Hset2R),
        ("0111110x0xxxxx", OpKind::Hset2I),
        ("0111110x1xxxxx", OpKind::Hset2C),
        ("0101110100100x", OpKind::Hsetp2R),
        ("010111010011xx", OpKind::Hmma),
        ("0111111x0xxxxx", OpKind::Hsetp2I),
        ("0111111x1xxxxx", OpKind::Hsetp2C),
        ("0101110010111x", OpKind::I2fR),
        ("0011100x10111x", OpKind::I2fI),
        ("0100110010111x", OpKind::I2fC),
        ("0101110011100x", OpKind::I2iR),
        ("0011100x11100x", OpKind::I2iI),
        ("0100110011100x", OpKind::I2iC),
        ("0101110000010x", OpKind::IaddR),
        ("0011100x00010x", OpKind::IaddI),
        ("0100110000010x", OpKind::IaddC),
        ("0001110xxxxxxx", OpKind::Iadd32i),
        ("010111001100xx", OpKind::Iadd3R),
        ("0011100x1100xx", OpKind::Iadd3I),
        ("010011001100xx", OpKind::Iadd3C),
        ("010110110100xx", OpKind::IcmpR),
        ("0011011x0100xx", OpKind::IcmpI),
        ("010010110100xx", OpKind::IcmpC),
        ("010100110100xx", OpKind::IcmpRc),
        ("010110100xxxxx", OpKind::ImadR),
        ("0011010x0xxxxx", OpKind::ImadI),
        ("010010100xxxxx", OpKind::ImadC),
        ("010100100xxxxx", OpKind::ImadRc),
        ("000100xxxxxxxx", OpKind::Imad32i),
        ("0101110000100x", OpKind::ImnmxR),
        ("0011100x00100x", OpKind::ImnmxI),
        ("0100110000100x", OpKind::ImnmxC),
        ("0101110000111x", OpKind::ImulR),
        ("0011100x00111x", OpKind::ImulI),
        ("0100110000111x", OpKind::ImulC),
        ("00011111xxxxxx", OpKind::Imul32i),
        ("11100000xxxxxx", OpKind::Ipa),
        ("1110111111010x", OpKind::Isberd),
        ("0101110000011x", OpKind::IscaddR),
        ("0011100x00011x", OpKind::IscaddI),
        ("0100110000011x", OpKind::IscaddC),
        ("000101xxxxxxxx", OpKind::Iscadd32i),
        ("010110110101xx", OpKind::IsetR),
        ("0011011x0101xx", OpKind::IsetI),
        ("010010110101xx", OpKind::IsetC),
        ("010110110110xx", OpKind::IsetpR),
        ("0011011x0110xx", OpKind::IsetpI),
        ("010010110110xx", OpKind::IsetpC),
        ("111000110011xx", OpKind::Kil),
        ("100xxxxxxxxxxx", OpKind::Ld),
        ("1110111110010x", OpKind::Ldc),
        ("1110111011010x", OpKind::Ldg),
        ("1110111101000x", OpKind::Ldl),
        ("1110111101001x", OpKind::Lds),
        ("0101101111010x", OpKind::LeaR),
        ("0011011x11010x", OpKind::LeaI),
        ("0100101111010x", OpKind::LeaC),
        ("0101101111011x", OpKind::LeaHiR),
        ("000110xxxxxxxx", OpKind::LeaHiC),
        ("0101110001000x", OpKind::LopR),
        ("0011100x01000x", OpKind::LopI),
        ("0100110001000x", OpKind::LopC),
        ("0101101111100x", OpKind::Lop3R),
        ("001111xxxxxxxx", OpKind::Lop3I),
        ("0000001xxxxxxx", OpKind::Lop3C),
        ("000001xxxxxxxx", OpKind::Lop32i),
        ("1110111110011x", OpKind::Membar),
        ("0101110010011x", OpKind::MovR),
        ("0011100x10011x", OpKind::MovI),
        ("0100110010011x", OpKind::MovC),
        ("000000010000xx", OpKind::Mov32i),
        ("0101000010000x", OpKind::Mufu),
        ("0101000010110x", OpKind::Nop),
        ("1111101111100x", OpKind::OutR),
        ("1111011x11100x", OpKind::OutI),
        ("1110101111100x", OpKind::OutC),
        ("0101110011101x", OpKind::P2rR),
        ("0011100x11101x", OpKind::P2rI),
        ("0100110011101x", OpKind::P2rC),
        ("111000101010xx", OpKind::Pbk),
        ("111000101011xx", OpKind::Pcnt),
        ("0101110000001x", OpKind::PopcR),
        ("0011100x00001x", OpKind::PopcI),
        ("0100110000001x", OpKind::PopcC),
        ("111000100111xx", OpKind::Pret),
        ("010110111100xx", OpKind::PrmtR),
        ("0011011x1100xx", OpKind::PrmtI),
        ("010010111100xx", OpKind::PrmtC),
        ("010100111100xx", OpKind::PrmtRc),
        ("0101000010001x", OpKind::Pset),
        ("0101000010010x", OpKind::Psetp),
        ("0101110011110x", OpKind::R2pR),
        ("0011100x11110x", OpKind::R2pI),
        ("0100110011110x", OpKind::R2pC),
        ("1110101111111x", OpKind::Red),
        ("111000110010xx", OpKind::Ret),
        ("0101110010010x", OpKind::RroR),
        ("0011100x10010x", OpKind::RroI),
        ("0100110010010x", OpKind::RroC),
        ("1111000011001x", OpKind::S2r),
        ("0101110010100x", OpKind::SelR),
        ("0011100x10100x", OpKind::SelI),
        ("0100110010100x", OpKind::SelC),
        ("0101101111111x", OpKind::ShfLR),
        ("0101110011111x", OpKind::ShfRR),
        ("0011011x11111x", OpKind::ShfLI),
        ("0011100x11111x", OpKind::ShfRI),
        ("1110111100010x", OpKind::Shfl),
        ("0101110001001x", OpKind::ShlR),
        ("0011100x01001x", OpKind::ShlI),
        ("0100110001001x", OpKind::ShlC),
        ("0101110000101x", OpKind::ShrR),
        ("0011100x00101x", OpKind::ShrI),
        ("0100110000101x", OpKind::ShrC),
        ("111000101001xx", OpKind::Ssy),
        ("101xxxxxxxxxxx", OpKind::St),
        ("1110111011011x", OpKind::Stg),
        ("1110111101010x", OpKind::Stl),
        ("1110111101011x", OpKind::Sts),
        ("1110101001110x", OpKind::SuatomB),
        ("11101010x0xxxx", OpKind::Suatom),
        ("1110101110xxxx", OpKind::SuatomB2),
        ("1110101011010x", OpKind::SuatomCasB),
        ("1110101x1xxxxx", OpKind::SuatomCas),
        ("1110101100010x", OpKind::SuldDB),
        ("1110101100011x", OpKind::SuldD),
        ("1110101100000x", OpKind::SuldB),
        ("1110101100001x", OpKind::Suld),
        ("1110101101010x", OpKind::SuredB),
        ("1110101101011x", OpKind::Sured),
        ("1110101100110x", OpKind::SustDB),
        ("1110101100111x", OpKind::SustD),
        ("1110101100100x", OpKind::SustB),
        ("1110101100101x", OpKind::Sust),
        ("1111000011111x", OpKind::Sync),
        ("11000xxxxxxxxx", OpKind::Tex),
        ("1101111010xxxx", OpKind::TexB),
        ("1101100xxxxxxx", OpKind::Texs),
        ("1101000xxxxxxx", OpKind::TexsF16),
        ("11011100xxxxxx", OpKind::Tld),
        ("11011101xxxxxx", OpKind::TldB),
        ("1101101xxxxxxx", OpKind::Tlds),
        ("1101001xxxxxxx", OpKind::TldsF16),
        ("110010xxxxxxxx", OpKind::Tld4),
        ("1101111011xxxx", OpKind::Tld4B),
        ("1101111100xxxx", OpKind::Tld4s),
        ("1101111110xxxx", OpKind::Tld4sF16),
        ("1101111101011x", OpKind::Tmml),
        ("1101111101100x", OpKind::TmmlB),
        ("110111100xxxxx", OpKind::Txd),
        ("1101111001xxxx", OpKind::TxdB),
        ("1101111101001x", OpKind::Txq),
        ("1101111101010x", OpKind::TxqB),
        ("0101000011010x", OpKind::Redux),
        ("0101000011011x", OpKind::Vote),
        ("0101101100xxxx", OpKind::XmadR),
        ("0011011x00xxxx", OpKind::XmadI),
        ("0100111xxxxxxx", OpKind::XmadC),
        ("010100010xxxxx", OpKind::XmadRc),
    ];

    for &(pat, kind) in entries {
        assert_eq!(pat.len(), 14, "pattern length mismatch: {pat}");
        let mut mask = 0u32;
        let mut val = 0u32;
        let mut xbits = 0u8;
        for b in pat.bytes() {
            mask <<= 1;
            val <<= 1;
            match b {
                b'0' => mask |= 1,
                b'1' => {
                    mask |= 1;
                    val |= 1;
                }
                _ => xbits += 1,
            }
        }
        for i in 0..16384u32 {
            if (i & mask) == val && xbits < best_x[i as usize] {
                best_x[i as usize] = xbits;
                table[i as usize] = kind;
            }
        }
    }
    table
}

#[inline]
pub fn decode_word(addr: u32, raw: u64) -> DecodedInst {
    let lut = LUT.get_or_init(build_lut);
    let top14 = ((raw >> 50) & 0x3fff) as usize;
    let kind = lut[top14];
    let (pred, pred_inv) = if matches!(
        kind,
        OpKind::Cal | OpKind::Ssy | OpKind::Pbk | OpKind::Pcnt | OpKind::Pret
    ) {
        (PT, false)
    } else {
        let p = ((raw >> 16) & 0xf) as u8;
        (p & 7, (p & 8) != 0)
    };
    DecodedInst {
        addr,
        raw,
        kind,
        pred,
        pred_inv,
    }
}

/// Decodes all instructions from a code buffer (starting at `code_base`, e.g., `0x50` for graphics or `0x00` for compute).
/// Note: returns instructions mapped by their byte offset relative to `code_base` (same addressing Ryujinx uses: `0x00` for first qword after SPH/code start!).
/// WAIT: Let's verify Ryujinx's instruction addressing!
/// In Ryujinx `Decoder.cs`:
///   - Graphics: `startAddress = 0x50` (after SPH), `address` starts at `0`, `buffer = GetCode(startAddress + address, 8)`, scheduling word at `(address & 0x1f) == 0`!
///   - Compute: `startAddress = 0x00`, `address` starts at `0`, scheduling word at `(address & 0x1f) == 0`!
///   - Relative branches: `target = address + sext24(raw >> 20) + 8`.
pub fn decode_stream(code: &[u8], start_offset: usize) -> Vec<DecodedInst> {
    if code.len() <= start_offset {
        return Vec::new();
    }
    let slice = &code[start_offset..];
    let n_qwords = slice.len() / 8;
    let mut out = Vec::with_capacity((n_qwords * 3) / 4 + 1);
    for idx in 0..n_qwords {
        let addr = (idx * 8) as u32;
        if (addr & 0x1f) == 0 {
            continue; // Maxwell scheduling control word every 32 bytes
        }
        let raw = u64::from_le_bytes([
            slice[idx * 8],
            slice[idx * 8 + 1],
            slice[idx * 8 + 2],
            slice[idx * 8 + 3],
            slice[idx * 8 + 4],
            slice[idx * 8 + 5],
            slice[idx * 8 + 6],
            slice[idx * 8 + 7],
        ]);
        out.push(decode_word(addr, raw));
    }
    out
}

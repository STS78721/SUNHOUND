//! Prefix and structural analyses ported 1-to-1 from `lower_to_maxwell.h`:
//! - `constant_accepted_clip_prefix`
//! - `static_atexit_target`
//! - `single_invocation_root_input`
//! - `frustum_export_region` / `passthrough_frustum_exports`

use crate::ampere::Instruction;

/// Recognizes a constant clip batch where all seven outside predicates are false in every
/// invocation.
pub fn constant_accepted_clip_prefix(prefix: &[Instruction]) -> bool {
    let mut positive_uniform = [false; 28];
    let mut false_predicates = [false; 7];
    for insn in prefix {
        let op = insn.bits(0, 12);
        let dst = insn.bits(16, 8) as usize;
        if op == 0x9c3
            && insn.words[0] == (0x79c3u32 | ((dst as u32) << 16))
            && dst < positive_uniform.len()
            && insn.words[1] == 0
            && (insn.words[2] == 0x1e00 || insn.words[2] == 0x1f00)
        {
            positive_uniform[dst] = true;
            continue;
        }
        let output = insn.bits(81, 3) as usize;
        if output >= false_predicates.len() {
            return false;
        }
        let controls = insn.words[2] & !(7u32 << 17);
        let immediate = insn.words[0] == 0xff00_780b
            && insn.words[1] == 0x3f80_0000
            && controls == 0x03f1_c000;
        let uniform = insn.words[0] == 0xff00_7c0b
            && controls == 0x0bf1_c000
            && (insn.words[1] as usize) < positive_uniform.len()
            && positive_uniform[insn.words[1] as usize];
        if !immediate && !uniform {
            return false;
        }
        false_predicates[output] = true;
    }
    false_predicates.iter().all(|&v| v)
}

/// Detects the 5-instruction static ATEXIT registration prefix and returns the target PC.
pub fn static_atexit_target(code: &[Instruction]) -> Option<u32> {
    if code.len() < 5 {
        return None;
    }
    const PREFIX: [[u32; 3]; 5] = [
        [0x0000_734e, 0, 0],
        [0x0003_7802, 0, 0x0000_0f00],
        [0x0000_7210, 3, 0x07f1_e0ff],
        [0x0101_7210, 0xff, 0x007f_e4ff],
        [0x0000_7357, 0, 0],
    ];
    for (i, expected) in PREFIX.iter().enumerate() {
        for (j, &word) in expected.iter().enumerate() {
            if !(i == 1 && j == 1) && code[i].words[j] != word {
                return None;
            }
        }
    }
    let target = code[1].words[1];
    if target < 5 * 16 || target % 16 != 0 || target >= 65536 * 16 {
        return None;
    }
    Some(target)
}

/// Narrow proof for the first logical vertex in a single-invocation geometry shader.
pub fn single_invocation_root_input(prefix: &[Instruction], input: u32) -> bool {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Value {
        Unknown,
        Zero,
        InvocationInfo,
    }
    let mut values = [Value::Unknown; 256];
    values[255] = Value::Zero;
    for op in prefix {
        let opcode = op.bits(0, 12);
        let dest = op.bits(16, 8);
        match opcode {
            0x20c | 0x210 | 0x224 | 0x34e | 0x357 | 0x424 | 0x802 | 0x805 | 0x816 | 0x919
            | 0x981 | 0xab9 => {}
            _ => return false,
        }
        if (opcode & 0x1ff) == 0xb || (opcode & 0x1ff) == 0xc {
            continue;
        }
        let mut value = Value::Unknown;
        if opcode == 0x919 && op.words[1] == 0 && op.words[2] == 0x1d00 {
            value = Value::InvocationInfo;
        }
        if opcode == 0x816
            && op.words[1] == 0x7770
            && op.words[2] == 255
            && values[op.bits(24, 8) as usize] == Value::InvocationInfo
        {
            value = Value::Zero;
        }
        if opcode == 0x224
            && (op.words[1] & !255u32) == 0
            && (op.words[2] & !0x2ffu32) == 0x078e_0000
            && values[op.bits(64, 8) as usize] == Value::Zero
            && (values[op.bits(24, 8) as usize] == Value::Zero
                || values[op.bits(32, 8) as usize] == Value::Zero)
        {
            value = Value::Zero;
        }
        let end = (dest + 4).min(255);
        for slot in &mut values[dest as usize..end as usize] {
            *slot = Value::Unknown;
        }
        if dest != 255 && op.bits(12, 4) == 7 {
            values[dest as usize] = value;
        }
    }
    input < 255 && values[input as usize] == Value::Zero
}

/// Recognized read-only position/attribute export with a frustum early-out.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ClipExportRegion {
    pub reset: u32,
    pub query: u32,
    pub early_exit: u32,
}

pub fn frustum_export_region(code: &[Instruction]) -> Option<ClipExportRegion> {
    const MISSING: u32 = u32::MAX;
    let mut reset = MISSING;
    let mut query = MISSING;
    let mut early_exit = MISSING;
    let mut position_store = MISSING;

    let pure = |op: u32| -> bool {
        matches!(
            op,
            0x202
                | 0x802
                | 0xa02
                | 0x20b
                | 0x220
                | 0x221
                | 0x223
                | 0x308
                | 0x321
                | 0x322
                | 0x381
                | 0x621
                | 0x623
                | 0x80d
                | 0x810
                | 0x811
                | 0x824
                | 0x94d
                | 0x981
                | 0x9c3
                | 0xa10
                | 0xa20
                | 0xa23
                | 0xab9
                | 0xb82
                | 0xc20
        )
    };
    let written = |op: &Instruction| -> u32 {
        match op.bits(0, 12) {
            0x20b | 0x322 | 0x80d | 0x94d | 0x9c3 | 0xab9 => 0,
            0x321 => 1 + op.bits(74, 2),
            0x381 | 0x981 => {
                let sz = op.bits(73, 3);
                if sz < 4 { 1 } else { 1u32 << (sz - 4) }
            }
            0xb82 => {
                if op.bits(73, 3) == 5 {
                    2
                } else {
                    1
                }
            }
            _ => 1,
        }
    };

    for (idx, op) in code.iter().enumerate() {
        let i = idx as u32;
        let kind = op.bits(0, 12);
        if !pure(kind) {
            return None;
        }
        if kind == 0x80d {
            if op.words[0] != 0x780d {
                return None;
            }
            if op.words[1] == 0xc432_1111 && op.words[2] == 0x03fe_0000 && reset == MISSING {
                reset = i;
            } else if op.words[1] == 0x8000_0000 && op.words[2] == 0x03f0_6000 && query == MISSING
            {
                query = i;
            } else {
                return None;
            }
        }
        if kind == 0x94d {
            if op.words[0] == 0x94d
                && op.words[1] == 0
                && op.words[2] == 0x0380_0000
                && early_exit == MISSING
            {
                early_exit = i;
            } else if op.words[0] != 0x794d
                || op.words[1] != 0
                || op.words[2] != 0x0380_0000
                || idx + 1 != code.len()
            {
                return None;
            }
        }
        if kind == 0x322 {
            let address = op.bits(40, 10);
            let count = op.bits(74, 2) + 1;
            if address < 0x80 && address + count * 4 > 0x70 {
                if address != 0x70 || count != 4 || position_store != MISSING {
                    return None;
                }
                position_store = i;
            }
        }
    }

    if reset == MISSING
        || query == MISSING
        || early_exit == MISSING
        || position_store == MISSING
        || !(reset < query && query < early_exit && early_exit < position_store)
    {
        return None;
    }

    let pos = code[position_store as usize].bits(32, 8);
    if pos + 4 > 216 || code[position_store as usize].bits(12, 4) != 7 {
        return None;
    }

    for i in (query + 1)..(code.len() as u32) {
        if i == early_exit {
            continue;
        }
        let op = &code[i as usize];
        let kind = op.bits(0, 12);
        if op.bits(12, 4) != 7
            || kind == 0x20b
            || kind == 0x824
            || kind == 0x811
            || kind == 0xa10
            || (kind == 0x810 && op.bits(74, 1) != 0)
        {
            return None;
        }
    }

    let unchanged = |reg: u32, from: u32, to: u32| -> bool {
        for i in (from + 1)..to {
            let first = code[i as usize].bits(16, 8);
            let count = written(&code[i as usize]);
            if reg >= first && reg < first + count {
                return false;
            }
        }
        true
    };
    let definition = |reg: u32, before: u32| -> u32 {
        for i in (0..before).rev() {
            let first = code[i as usize].bits(16, 8);
            let count = written(&code[i as usize]);
            if reg >= first && reg < first + count {
                return i;
            }
        }
        MISSING
    };

    let mut predicates = [MISSING; 7];
    for i in 0..reset {
        let op = &code[i as usize];
        let kind = op.bits(0, 12);
        if kind == 0x20b || kind == 0x810 || kind == 0xa10 || kind == 0x811 {
            let p = op.bits(81, 3) as usize;
            if p < 7 {
                predicates[p] = i;
            }
            if kind != 0x811 {
                let q = op.bits(84, 3) as usize;
                if q < 7 {
                    predicates[q] = i;
                }
            }
        }
    }

    for (p_idx, &index) in predicates.iter().enumerate() {
        let p = p_idx as u32;
        if index == MISSING {
            return None;
        }
        let cmp = &code[index as usize];
        let rhs = if p == 6 { 255 } else { pos + p / 2 };
        let negative = if p < 6 && (p & 1) != 0 {
            0x8000_0000u32
        } else {
            0u32
        };
        if cmp.bits(0, 12) != 0x20b
            || cmp.bits(12, 4) != 7
            || cmp.bits(81, 3) != p
            || (cmp.words[2] & !(7u32 << 17)) != 0x03f1_9000
            || cmp.words[1] != (rhs | negative)
            || (rhs != 255 && !unchanged(rhs, index, position_store))
        {
            return None;
        }
        let lhs = cmp.bits(24, 8);
        if p == 6 {
            if lhs != pos + 3 || !unchanged(lhs, index, position_store) {
                return None;
            }
            continue;
        }
        if lhs >= pos && lhs < pos + 4 {
            return None;
        }
        let mul_index = definition(lhs, index);
        if mul_index == MISSING {
            return None;
        }
        let mul = &code[mul_index as usize];
        if mul.bits(0, 12) != 0xc20
            || mul.bits(12, 4) != 7
            || mul.bits(24, 8) != pos + 3
            || mul.words[2] != 0x0841_0000
            || mul.words[1] >= 28
            || !unchanged(pos + 3, mul_index, position_store)
        {
            return None;
        }
        let mut uniform_definition = MISSING;
        for j in (0..mul_index).rev() {
            let kind = code[j as usize].bits(0, 12);
            let first = code[j as usize].bits(16, 8);
            let count = if kind == 0x9c3 {
                1
            } else if kind == 0xab9 {
                4
            } else {
                0
            };
            if mul.words[1] >= first && mul.words[1] < first + count {
                uniform_definition = j;
                break;
            }
        }
        if uniform_definition == MISSING {
            return None;
        }
        let sr = &code[uniform_definition as usize];
        if sr.bits(0, 12) != 0x9c3
            || sr.bits(12, 4) != 7
            || sr.words[1] != 0
            || sr.words[2] != ((if p < 4 { 30u32 } else { 31u32 }) << 8)
        {
            return None;
        }
    }

    Some(ClipExportRegion {
        reset,
        query,
        early_exit,
    })
}

#[inline]
pub fn passthrough_frustum_exports(code: &[Instruction]) -> bool {
    frustum_export_region(code).is_some()
}

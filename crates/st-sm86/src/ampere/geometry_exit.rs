//! Exact pure-Rust port of `geometry_exit.h`.

use crate::ampere::Instruction;

pub const GEOMETRY_EXIT_SETUP_INSTRUCTIONS: u32 = 5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GeometryExit {
    pub offset: u32,
    pub predicate: u32,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GeometryExitEnvelope {
    pub exits: Vec<GeometryExit>,
    pub handler: u32,
    pub error_offset: u32,
    pub error: Option<&'static str>,
}

impl GeometryExitEnvelope {
    #[inline]
    pub fn is_ok(&self) -> bool {
        self.error.is_none()
    }
}

pub fn analyze_geometry_exit(code: &[Instruction]) -> GeometryExitEnvelope {
    const MODE_MASK: u32 = 0xc000_01ff;
    const SETUP: usize = GEOMETRY_EXIT_SETUP_INSTRUCTIONS as usize;

    let mut result = GeometryExitEnvelope::default();
    let fail = |index: usize, reason: &'static str| -> GeometryExitEnvelope {
        GeometryExitEnvelope {
            exits: Vec::new(),
            handler: 0,
            error_offset: (index * 16) as u32,
            error: Some(reason),
        }
    };
    let bits = |index: usize, offset: u32, count: u32| -> u32 { code[index].bits(offset, count) };
    let is_insn = |index: usize, word0: u32, word1: u32, word2: u32| -> bool {
        let words = &code[index].words;
        words[0] == word0
            && words[1] == word1
            && words[2] == word2
            && (words[3] & MODE_MASK) == 0
    };
    let is_exit = |index: usize| -> bool {
        let words = &code[index].words;
        (words[0] & !0xf000u32) == 0x94d
            && words[1] == 0
            && words[2] == 0x0380_0000
            && (words[3] & MODE_MASK) == 0
            && bits(index, 12, 4) != 15
    };

    let count = code.len();
    if count < SETUP + 4 {
        return fail(count, "native exit envelope truncated");
    }
    let target = code[1].words[1];
    if !is_insn(0, 0x734e, 0, 0)
        || !is_insn(1, 0x37802, target, 0xf00)
        || !is_insn(2, 0x7210, 3, 0x07f1_e0ff)
        || !(is_insn(3, 0x0101_7210, 0xff, 0x007f_e4ff)
            || is_insn(3, 0xff01_7224, 0xff, 0x000e_0401))
        || !is_insn(4, 0x7357, 0, 0)
    {
        return fail(0, "native exit handler installation");
    }
    let handler = (target / 16) as usize;
    if target % 16 != 0 || handler <= SETUP + 1 || handler + 3 != count {
        return fail(1, "native exit handler location");
    }
    if !is_insn(handler, 0x00ff_7324, 0xff, 0)
        || !is_insn(handler + 1, 0x7957, 0, 0)
        || !is_insn(handler + 2, 0x794d, 0, 0x0380_0000)
    {
        return fail(handler, "native exit handler body");
    }
    if !is_exit(handler - 1) || bits(handler - 1, 12, 4) != 7 {
        return fail(handler - 1, "native exit handler reached by fallthrough");
    }

    for index in SETUP..handler {
        let opcode = bits(index, 0, 12);
        let family = opcode & 0x1ff;
        if family == 0x14e || (0x154..=0x157).contains(&family) {
            return fail(index, "native exit handler state access in body");
        }
        if opcode == 0x94d {
            if !is_exit(index) {
                return fail(index, "native body EXIT mode");
            }
            result.exits.push(GeometryExit {
                offset: (index * 16) as u32,
                predicate: bits(index, 12, 4),
            });
            continue;
        }
        if family < 0x140
            || family >= 0x160
            || opcode == 0x941
            || opcode == 0x942
            || opcode == 0x948
        {
            continue;
        }
        let words = &code[index].words;
        let noinc_call = opcode == 0x944 && (words[2] & 0x0040_0000) != 0;
        if opcode != 0x945 && opcode != 0x947 && !noinc_call {
            return fail(index, "native control flow in exit envelope body");
        }
        let raw = (words[1] as u64) | (((words[2] & 0x3_ffff) as u64) << 32);
        let relative = if opcode == 0x945 {
            (words[1] as i32) as i64
        } else {
            ((raw << 14) as i64) >> 14
        };
        let destination = (index as i64) * 16 + 16 + relative;
        if destination % 16 != 0
            || destination < (SETUP * 16) as i64
            || destination >= (handler * 16) as i64
        {
            return fail(index, "native branch leaves exit envelope body");
        }
    }

    let mut live_registers: u32 = 0b1011;
    let mut live_predicates: u32 = 0b1;
    let mut index = SETUP;
    while live_registers != 0 || live_predicates != 0 {
        let opcode = bits(index, 0, 12);
        let family = opcode & 0x1ff;
        let form = (opcode >> 9) & 7;
        let guard = bits(index, 12, 4);

        let mut reads: u32 = 0;
        let mut read_predicates: u32 = 0;
        let mut writes: u32 = 0;
        let mut write_predicates: u32 = 0;

        let read_register = |reads: &mut u32, reg: u32| {
            if reg < 32 {
                *reads |= 1u32 << reg;
            }
        };
        let write_register = |writes: &mut u32, reg: u32| {
            if reg < 32 {
                *writes |= 1u32 << reg;
            }
        };
        let read_predicate = |read_preds: &mut u32, pred: u32| {
            if pred < 7 {
                *read_preds |= 1u32 << pred;
            }
        };
        let write_predicate = |write_preds: &mut u32, pred: u32| {
            if pred < 7 {
                *write_preds |= 1u32 << pred;
            }
        };
        let read_sources = |reads: &mut u32, has_c: bool| {
            read_register(reads, bits(index, 24, 8));
            if form == 1 {
                read_register(reads, bits(index, 32, 8));
            }
            if form == 2 || form == 3 || form == 7 {
                read_register(reads, bits(index, 64, 8));
            }
            if has_c && (form == 1 || form == 4 || form == 5 || form == 6) {
                read_register(reads, bits(index, 64, 8));
            }
        };

        read_predicate(&mut read_predicates, guard & 7);
        if is_exit(index) {
            if guard != 7 {
                return fail(index, "native instruction before exit setup state is dead");
            }
            if (live_registers & 1) != 0 || (read_predicates & live_predicates) != 0 {
                return fail(index, "native exit handler reads exit setup state");
            }
            break;
        }

        if opcode == 0x919 || opcode == 0x923 {
            if opcode == 0x923 {
                read_register(&mut reads, bits(index, 24, 8));
            }
            write_register(&mut writes, bits(index, 16, 8));
        } else if opcode == 0x805 || opcode == 0xab9 || opcode == 0x945 {
            // No GPR/predicate reads or writes
        } else if opcode == 0x381 || opcode == 0x981 {
            let address = bits(index, 24, 8);
            let size = bits(index, 73, 3);
            if address != 255 {
                read_register(&mut reads, address);
                read_register(&mut reads, address + 1);
            }
            let results = if size < 5 {
                1
            } else if size == 5 {
                2
            } else if size == 6 {
                4
            } else {
                0
            };
            for i in 0..results {
                write_register(&mut writes, bits(index, 16, 8) + i);
            }
        } else if family == 0x002 && (form == 1 || form == 4 || form == 5 || form == 6) {
            if form == 1 {
                read_register(&mut reads, bits(index, 32, 8));
            }
            write_register(&mut writes, bits(index, 16, 8));
        } else if (family == 0x024 || family == 0x016) && form != 0 {
            read_sources(&mut reads, true);
            if family == 0x024 && bits(index, 74, 1) != 0 {
                read_predicate(&mut read_predicates, bits(index, 87, 3));
            }
            write_register(&mut writes, bits(index, 16, 8));
        } else if family == 0x105 && (form == 1 || form == 5 || form == 6) {
            if form == 1 {
                read_register(&mut reads, bits(index, 32, 8));
            }
            write_register(&mut writes, bits(index, 16, 8));
        } else if family == 0x011 && form != 0 {
            read_sources(&mut reads, true);
            if bits(index, 74, 1) != 0 {
                read_predicate(&mut read_predicates, bits(index, 87, 3));
            }
            write_register(&mut writes, bits(index, 16, 8));
            write_predicate(&mut write_predicates, bits(index, 81, 3));
        } else if opcode == 0xb82 {
            if bits(index, 24, 8) != 255 {
                read_register(&mut reads, bits(index, 24, 8));
            }
            write_register(&mut writes, bits(index, 16, 8));
            if bits(index, 73, 3) == 5 {
                write_register(&mut writes, bits(index, 16, 8) + 1);
            }
        } else if family == 0x012 && form != 0 {
            read_sources(&mut reads, true);
            write_register(&mut writes, bits(index, 16, 8));
            write_predicate(&mut write_predicates, bits(index, 81, 3));
        } else if opcode == 0x321 {
            read_register(&mut reads, bits(index, 24, 8));
            read_register(&mut reads, bits(index, 32, 8));
            let components = bits(index, 74, 2) + 1;
            for i in 0..components {
                write_register(&mut writes, bits(index, 16, 8) + i);
            }
        } else if opcode == 0x322 {
            let value = bits(index, 32, 8);
            let components = bits(index, 74, 2) + 1;
            if value != 255 {
                for i in 0..components {
                    read_register(&mut reads, value + i);
                }
            }
            read_register(&mut reads, bits(index, 64, 8));
        } else if family == 0x00c && form != 0 && bits(index, 72, 1) == 0 {
            read_sources(&mut reads, false);
            read_predicate(&mut read_predicates, bits(index, 87, 3));
            write_predicate(&mut write_predicates, bits(index, 81, 3));
            write_predicate(&mut write_predicates, bits(index, 84, 3));
        } else {
            return fail(index, "native instruction before exit setup state is dead");
        }

        if (reads & live_registers) != 0 || (read_predicates & live_predicates) != 0 {
            return fail(index, "native body reads exit setup state");
        }
        if guard == 7 {
            live_registers &= !writes;
            live_predicates &= !write_predicates;
        }
        index += 1;
    }

    result.handler = target;
    result
}

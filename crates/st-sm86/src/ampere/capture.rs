//! Exact pure-Rust port of `program_capture.h`.

use crate::ampere::{Instruction, prefix::static_atexit_target};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureResult {
    Continue,
    Complete,
    InvalidTarget,
}

#[derive(Debug, Clone, Default)]
pub struct ProgramCaptureState {
    prefix: [Instruction; 5],
    atexit_target: Option<u32>,
    exit_setup: [Instruction; 5],
    last_call_target: u32,
    last_forward_target: u32,
    main_exited: bool,
    computed_branch: bool,
}

impl ProgramCaptureState {
    pub const MAXIMUM_INSTRUCTIONS: u32 = 65536;

    pub fn new() -> Self {
        Self::default()
    }

    pub fn observe(&mut self, instruction: Instruction, index: u32) -> CaptureResult {
        let idx = index as usize;
        if idx < self.prefix.len() {
            self.prefix[idx] = instruction;
            if idx + 1 == self.prefix.len()
                && self
                    .prefix
                    .iter()
                    .all(|setup| (setup.words[3] & 0xc000_01ff) == 0)
            {
                self.atexit_target = static_atexit_target(&self.prefix);
            }
        }
        let opcode = instruction.bits(0, 12);
        if idx < self.exit_setup.len() {
            self.exit_setup[idx] = instruction;
            if idx + 1 == self.exit_setup.len()
                && self
                    .exit_setup
                    .iter()
                    .all(|setup| (setup.words[3] & 0xc000_01ff) == 0)
                && self.exit_setup[0].words[0] == 0x0000_734e
                && self.exit_setup[0].words[1] == 0
                && self.exit_setup[0].words[2] == 0
                && self.exit_setup[1].words[0] == 0x0003_7802
                && self.exit_setup[1].words[2] == 0xf00
                && self.exit_setup[2].words[0] == 0x0000_7210
                && self.exit_setup[2].words[1] == 3
                && self.exit_setup[2].words[2] == 0x07f1_e0ff
                && self.exit_setup[3].words[1] == 0xff
                && ((self.exit_setup[3].words[0] == 0x0101_7210
                    && self.exit_setup[3].words[2] == 0x007f_e4ff)
                    || (self.exit_setup[3].words[0] == 0xff01_7224
                        && self.exit_setup[3].words[2] == 0x000e_0401))
                && instruction.words[0] == 0x0000_7357
                && instruction.words[1] == 0
                && instruction.words[2] == 0
            {
                let target = self.exit_setup[1].words[1];
                if target < (self.exit_setup.len() as u32) * 16
                    || target % 16 != 0
                    || target >= Self::MAXIMUM_INSTRUCTIONS * 16
                {
                    return CaptureResult::InvalidTarget;
                }
                self.last_forward_target = self.last_forward_target.max(target / 16);
            }
        }
        if opcode == 0x944 || opcode == 0x947 || opcode == 0x945 {
            let low = instruction.words[1] & if opcode == 0x947 { !3u32 } else { !0u32 };
            let raw = (low as u64) | (((instruction.words[2] & 0x3_ffff) as u64) << 32);
            let relative = if opcode == 0x945 {
                (instruction.words[1] as i32) as i64
            } else {
                ((raw << 14) as i64) >> 14
            };
            let target = (index as i64) * 16 + 16 + relative;
            if target < 0
                || target % 16 != 0
                || target >= (Self::MAXIMUM_INSTRUCTIONS as i64) * 16
            {
                return CaptureResult::InvalidTarget;
            }
            let noinc_jump = opcode == 0x944
                && (instruction.words[2] & 0x0040_0000) != 0
                && instruction.words[0] != 0x7944;
            if opcode == 0x944 && !noinc_jump {
                self.last_call_target = self.last_call_target.max((target / 16) as u32);
            } else {
                self.last_forward_target = self.last_forward_target.max((target / 16) as u32);
            }
            if opcode == 0x947
                && instruction.bits(12, 4) == 7
                && instruction.bits(87, 4) == 7
                && target == (index as i64) * 16
                && (self.computed_branch
                    || (index >= self.last_forward_target
                        && (self.last_call_target == 0
                            || (self.main_exited && index >= self.last_call_target))))
            {
                return CaptureResult::Complete;
            }
        }
        if opcode == 0x949 || opcode == 0x958 {
            self.computed_branch = true;
        }
        if self.computed_branch {
            return CaptureResult::Continue;
        }
        if opcode == 0x94d
            && let Some(atexit) = self.atexit_target
            && index * 16 < atexit
        {
            return CaptureResult::Continue;
        }
        if opcode == 0x94d
            && instruction.bits(12, 4) == 7
            && index >= self.last_forward_target
        {
            if self.last_call_target == 0 {
                return CaptureResult::Complete;
            }
            self.main_exited = true;
        }
        if opcode == 0x950
            && instruction.bits(12, 4) == 7
            && self.main_exited
            && index >= self.last_call_target
            && index >= self.last_forward_target
        {
            return CaptureResult::Complete;
        }
        CaptureResult::Continue
    }
}

//! Pure-Rust SPIR-V SSA optimizer (`mem2reg`, constant folding, round-trip bitcast elimination,
//! constant-condition selection simplification, block merging, uniform-load CSE, and DCE).
//!
//! Designed specifically for Maxwell/SM86-lifted SPIR-V modules emitted by `emit.rs`, eliminating
//! scalar `Function`-scope GPR/predicate/`pc` variables and collapsing linear state-machine blocks
//! into tight SSA matching `spirv-opt -O` with zero external binary dependencies.

use crate::spirv_writer::*;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

#[derive(Clone, Debug)]
struct Inst {
    op: u16,
    /// Full instruction words INCLUDING word 0 `(wc << 16) | op`.
    words: Vec<u32>,
}

impl Inst {
    #[inline]
    fn new(op: u16, operands: &[u32]) -> Self {
        let wc = (operands.len() + 1) as u32;
        let mut words = Vec::with_capacity(operands.len() + 1);
        words.push((wc << 16) | (op as u32));
        words.extend_from_slice(operands);
        Self { op, words }
    }

    #[inline]
    fn fix_header(&mut self) {
        self.words[0] = ((self.words.len() as u32) << 16) | (self.op as u32);
    }

    #[inline]
    fn result_id(&self) -> Option<u32> {
        inst_result_id(self.op, &self.words)
    }

    #[inline]
    fn result_type(&self) -> Option<u32> {
        inst_result_type(self.op, &self.words)
    }
}

/// Returns true if an instruction in a function body produces `(result_type, result_id)` at `words[1], words[2]`.
#[inline]
fn has_type_and_result(op: u16) -> bool {
    !matches!(
        op,
        OP_NOP
            | OP_STORE
            | OP_IMAGE_WRITE
            | OP_EMIT_VERTEX
            | OP_END_PRIMITIVE
            | OP_CONTROL_BARRIER
            | OP_MEMORY_BARRIER
            | OP_LOOP_MERGE
            | OP_SELECTION_MERGE
            | OP_LABEL
            | OP_BRANCH
            | OP_BRANCH_CONDITIONAL
            | OP_SWITCH
            | OP_KILL
            | OP_RETURN
            | OP_RETURN_VALUE
            | OP_UNREACHABLE
            | OP_FUNCTION_END
            | OP_EMIT_MESH_TASKS_EXT
            | OP_SET_MESH_OUTPUTS_EXT
            | OP_DEMOTE_TO_HELPER_INVOCATION
    )
}

#[inline]
fn inst_result_id(op: u16, words: &[u32]) -> Option<u32> {
    if op == OP_LABEL {
        words.get(1).copied()
    } else if has_type_and_result(op) {
        words.get(2).copied()
    } else {
        None
    }
}

#[inline]
fn inst_result_type(op: u16, words: &[u32]) -> Option<u32> {
    if has_type_and_result(op) {
        words.get(1).copied()
    } else {
        None
    }
}

/// Calls `f` on every mutable word index in `inst.words` that holds an SSA value/object/function/label ID operand
/// (excluding result_type `words[1]`, result_id `words[2]`, and literal immediate operands).
fn for_each_id_operand_mut(inst: &mut Inst, mut f: impl FnMut(&mut u32)) {
    let op = inst.op;
    let len = inst.words.len();
    match op {
        OP_NOP
        | OP_LABEL
        | OP_RETURN
        | OP_KILL
        | OP_UNREACHABLE
        | OP_EMIT_VERTEX
        | OP_END_PRIMITIVE
        | OP_DEMOTE_TO_HELPER_INVOCATION
        | OP_FUNCTION_END
        | OP_FUNCTION_PARAMETER => {}

        OP_VARIABLE => {
            if len >= 5 {
                f(&mut inst.words[4]);
            }
        }
        OP_LOAD | OP_ARRAY_LENGTH => {
            if len >= 4 {
                f(&mut inst.words[3]);
            }
        }
        OP_STORE => {
            if len >= 3 {
                f(&mut inst.words[1]);
                f(&mut inst.words[2]);
            }
        }
        OP_EXT_INST => {
            if len >= 4 {
                f(&mut inst.words[3]); // set
            }
            // words[4] is literal GLSL opcode
            for w in inst.words.iter_mut().skip(5) {
                f(w);
            }
        }
        OP_VECTOR_SHUFFLE => {
            if len >= 5 {
                f(&mut inst.words[3]);
                f(&mut inst.words[4]);
            }
        }
        OP_COMPOSITE_EXTRACT => {
            if len >= 4 {
                f(&mut inst.words[3]);
            }
        }
        OP_IMAGE_SAMPLE_IMPLICIT_LOD
        | OP_IMAGE_SAMPLE_EXPLICIT_LOD
        | OP_IMAGE_FETCH
        | OP_IMAGE_READ => {
            if len >= 5 {
                f(&mut inst.words[3]);
                f(&mut inst.words[4]);
            }
            // words[5] is ImageOperands mask literal
            for w in inst.words.iter_mut().skip(6) {
                f(w);
            }
        }
        OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD
        | OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD
        | OP_IMAGE_GATHER
        | OP_IMAGE_DREF_GATHER => {
            if len >= 6 {
                f(&mut inst.words[3]);
                f(&mut inst.words[4]);
                f(&mut inst.words[5]);
            }
            // words[6] is ImageOperands mask literal
            for w in inst.words.iter_mut().skip(7) {
                f(w);
            }
        }
        OP_IMAGE_WRITE => {
            if len >= 4 {
                f(&mut inst.words[1]);
                f(&mut inst.words[2]);
                f(&mut inst.words[3]);
            }
            // words[4] is ImageOperands mask literal
            for w in inst.words.iter_mut().skip(5) {
                f(w);
            }
        }
        OP_GROUP_NON_UNIFORM_I_ADD
        | OP_GROUP_NON_UNIFORM_S_MIN
        | OP_GROUP_NON_UNIFORM_U_MIN
        | OP_GROUP_NON_UNIFORM_S_MAX
        | OP_GROUP_NON_UNIFORM_U_MAX
        | OP_GROUP_NON_UNIFORM_BITWISE_AND
        | OP_GROUP_NON_UNIFORM_BITWISE_OR
        | OP_GROUP_NON_UNIFORM_BITWISE_XOR => {
            if len >= 4 {
                f(&mut inst.words[3]); // scope
            }
            // words[4] is GroupOperation literal
            for w in inst.words.iter_mut().skip(5) {
                f(w);
            }
        }
        OP_LOOP_MERGE => {
            if len >= 3 {
                f(&mut inst.words[1]);
                f(&mut inst.words[2]);
            }
        }
        OP_SELECTION_MERGE => {
            if len >= 2 {
                f(&mut inst.words[1]);
            }
        }
        OP_BRANCH | OP_RETURN_VALUE => {
            if len >= 2 {
                f(&mut inst.words[1]);
            }
        }
        OP_BRANCH_CONDITIONAL => {
            if len >= 4 {
                f(&mut inst.words[1]);
                f(&mut inst.words[2]);
                f(&mut inst.words[3]);
            }
        }
        OP_SWITCH => {
            if len >= 3 {
                f(&mut inst.words[1]);
                f(&mut inst.words[2]);
            }
            let mut idx = 4;
            while idx < len {
                f(&mut inst.words[idx]);
                idx += 2;
            }
        }
        OP_CONTROL_BARRIER | OP_MEMORY_BARRIER | OP_SET_MESH_OUTPUTS_EXT | OP_EMIT_MESH_TASKS_EXT => {
            for w in inst.words.iter_mut().skip(1) {
                f(w);
            }
        }
        _ => {
            // All remaining instructions with result_type + result_id have ID operands at 3..
            if has_type_and_result(op) {
                for w in inst.words.iter_mut().skip(3) {
                    f(w);
                }
            }
        }
    }
}

fn for_each_id_operand(inst: &Inst, mut f: impl FnMut(u32)) {
    let op = inst.op;
    let len = inst.words.len();
    match op {
        OP_NOP
        | OP_LABEL
        | OP_RETURN
        | OP_KILL
        | OP_UNREACHABLE
        | OP_EMIT_VERTEX
        | OP_END_PRIMITIVE
        | OP_DEMOTE_TO_HELPER_INVOCATION
        | OP_FUNCTION_END
        | OP_FUNCTION_PARAMETER => {}
        OP_VARIABLE => {
            if len >= 5 {
                f(inst.words[4]);
            }
        }
        OP_LOAD | OP_ARRAY_LENGTH => {
            if len >= 4 {
                f(inst.words[3]);
            }
        }
        OP_STORE => {
            if len >= 3 {
                f(inst.words[1]);
                f(inst.words[2]);
            }
        }
        OP_EXT_INST => {
            if len >= 4 {
                f(inst.words[3]);
            }
            for &w in inst.words.iter().skip(5) {
                f(w);
            }
        }
        OP_VECTOR_SHUFFLE => {
            if len >= 5 {
                f(inst.words[3]);
                f(inst.words[4]);
            }
        }
        OP_COMPOSITE_EXTRACT => {
            if len >= 4 {
                f(inst.words[3]);
            }
        }
        OP_IMAGE_SAMPLE_IMPLICIT_LOD
        | OP_IMAGE_SAMPLE_EXPLICIT_LOD
        | OP_IMAGE_FETCH
        | OP_IMAGE_READ => {
            if len >= 5 {
                f(inst.words[3]);
                f(inst.words[4]);
            }
            for &w in inst.words.iter().skip(6) {
                f(w);
            }
        }
        OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD
        | OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD
        | OP_IMAGE_GATHER
        | OP_IMAGE_DREF_GATHER => {
            if len >= 6 {
                f(inst.words[3]);
                f(inst.words[4]);
                f(inst.words[5]);
            }
            for &w in inst.words.iter().skip(7) {
                f(w);
            }
        }
        OP_IMAGE_WRITE => {
            if len >= 4 {
                f(inst.words[1]);
                f(inst.words[2]);
                f(inst.words[3]);
            }
            for &w in inst.words.iter().skip(5) {
                f(w);
            }
        }
        OP_GROUP_NON_UNIFORM_I_ADD
        | OP_GROUP_NON_UNIFORM_S_MIN
        | OP_GROUP_NON_UNIFORM_U_MIN
        | OP_GROUP_NON_UNIFORM_S_MAX
        | OP_GROUP_NON_UNIFORM_U_MAX
        | OP_GROUP_NON_UNIFORM_BITWISE_AND
        | OP_GROUP_NON_UNIFORM_BITWISE_OR
        | OP_GROUP_NON_UNIFORM_BITWISE_XOR => {
            if len >= 4 {
                f(inst.words[3]);
            }
            for &w in inst.words.iter().skip(5) {
                f(w);
            }
        }
        OP_LOOP_MERGE => {
            if len >= 3 {
                f(inst.words[1]);
                f(inst.words[2]);
            }
        }
        OP_SELECTION_MERGE => {
            if len >= 2 {
                f(inst.words[1]);
            }
        }
        OP_BRANCH | OP_RETURN_VALUE => {
            if len >= 2 {
                f(inst.words[1]);
            }
        }
        OP_BRANCH_CONDITIONAL => {
            if len >= 4 {
                f(inst.words[1]);
                f(inst.words[2]);
                f(inst.words[3]);
            }
        }
        OP_SWITCH => {
            if len >= 3 {
                f(inst.words[1]);
                f(inst.words[2]);
            }
            let mut idx = 4;
            while idx < len {
                f(inst.words[idx]);
                idx += 2;
            }
        }
        OP_CONTROL_BARRIER | OP_MEMORY_BARRIER | OP_SET_MESH_OUTPUTS_EXT | OP_EMIT_MESH_TASKS_EXT => {
            for &w in inst.words.iter().skip(1) {
                f(w);
            }
        }
        _ => {
            if has_type_and_result(op) {
                for &w in inst.words.iter().skip(3) {
                    f(w);
                }
            }
        }
    }
}

#[inline]
fn is_terminator(op: u16) -> bool {
    matches!(
        op,
        OP_BRANCH
            | OP_BRANCH_CONDITIONAL
            | OP_SWITCH
            | OP_RETURN
            | OP_RETURN_VALUE
            | OP_KILL
            | OP_UNREACHABLE
    )
}

#[inline]
fn is_side_effecting(op: u16) -> bool {
    matches!(
        op,
        OP_STORE
            | OP_IMAGE_WRITE
            | OP_FUNCTION_CALL
            | OP_EMIT_VERTEX
            | OP_END_PRIMITIVE
            | OP_CONTROL_BARRIER
            | OP_MEMORY_BARRIER
            | OP_ATOMIC_EXCHANGE
            | OP_ATOMIC_COMPARE_EXCHANGE
            | OP_ATOMIC_I_ADD
            | OP_ATOMIC_S_MIN
            | OP_ATOMIC_U_MIN
            | OP_ATOMIC_S_MAX
            | OP_ATOMIC_U_MAX
            | OP_ATOMIC_AND
            | OP_ATOMIC_OR
            | OP_ATOMIC_XOR
            | OP_LOOP_MERGE
            | OP_SELECTION_MERGE
            | OP_LABEL
            | OP_BRANCH
            | OP_BRANCH_CONDITIONAL
            | OP_SWITCH
            | OP_KILL
            | OP_RETURN
            | OP_RETURN_VALUE
            | OP_UNREACHABLE
            | OP_EMIT_MESH_TASKS_EXT
            | OP_SET_MESH_OUTPUTS_EXT
            | OP_DEMOTE_TO_HELPER_INVOCATION
            | OP_VARIABLE
            // Keep subgroup ops (cross-lane semantics depend on active mask)
            | OP_GROUP_NON_UNIFORM_ALL
            | OP_GROUP_NON_UNIFORM_ANY
            | OP_GROUP_NON_UNIFORM_ALL_EQUAL
            | OP_GROUP_NON_UNIFORM_BALLOT
            | OP_GROUP_NON_UNIFORM_SHUFFLE
            | OP_GROUP_NON_UNIFORM_SHUFFLE_XOR
            | OP_GROUP_NON_UNIFORM_SHUFFLE_UP
            | OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN
            | OP_GROUP_NON_UNIFORM_I_ADD
            | OP_GROUP_NON_UNIFORM_S_MIN
            | OP_GROUP_NON_UNIFORM_U_MIN
            | OP_GROUP_NON_UNIFORM_S_MAX
            | OP_GROUP_NON_UNIFORM_U_MAX
            | OP_GROUP_NON_UNIFORM_BITWISE_AND
            | OP_GROUP_NON_UNIFORM_BITWISE_OR
            | OP_GROUP_NON_UNIFORM_BITWISE_XOR
    )
}

struct ModuleCtx {
    next_id: u32,
    /// Prefix instructions split before and after types/constants so new OpConstants/OpUndefs
    /// can be appended directly to the types/constants/globals section.
    prefix_insts: Vec<Inst>,
    /// Pointer type id -> (storage_class, pointee_type_id)
    ptr_types: HashMap<u32, (u32, u32)>,
    /// Type id -> scalar/vector classification
    promotable_types: HashSet<u32>,
    /// Type ids for common scalar types
    ty_bool: Option<u32>,
    ty_u32: Option<u32>,
    ty_i32: Option<u32>,
    ty_f32: Option<u32>,
    /// Constant id -> (type_id, 32-bit raw bits) for OpConstant / OpConstantNull of 32-bit int/float
    const_32: HashMap<u32, (u32, u32)>,
    /// Constant id -> bool for OpConstantTrue / OpConstantFalse / OpConstantNull(bool)
    const_bool: HashMap<u32, bool>,
    /// Reverse caches for constant creation
    const_32_rev: HashMap<(u32, u32), u32>,
    const_true_id: Option<u32>,
    const_false_id: Option<u32>,
    undef_cache: HashMap<u32, u32>,
    /// Struct type ids decorated with BufferBlock (writable SSBO in SPIR-V 1.3 SC_UNIFORM)
    buffer_block_structs: HashSet<u32>,
    /// Global variables in Uniform (read-only UBOs) or Input storage class -> storage class
    global_var_sc: HashMap<u32, u32>,
    /// Global variables guaranteed read-only (UBO Block or Input, NEVER BufferBlock SSBO)
    ro_global_vars: HashSet<u32>,
    /// Known SSA id -> type id (for globals and constants)
    global_id_types: HashMap<u32, u32>,
    /// GLSL.std.450 OpExtInstImport result id (if imported)
    glsl_ext_id: Option<u32>,
}

impl ModuleCtx {
    fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn get_const_bool(&mut self, val: bool) -> Option<u32> {
        if val {
            if let Some(id) = self.const_true_id {
                return Some(id);
            }
            let ty = self.ty_bool?;
            let id = self.alloc_id();
            self.prefix_insts.push(Inst::new(OP_CONSTANT_TRUE, &[ty, id]));
            self.const_true_id = Some(id);
            self.const_bool.insert(id, true);
            self.global_id_types.insert(id, ty);
            Some(id)
        } else {
            if let Some(id) = self.const_false_id {
                return Some(id);
            }
            let ty = self.ty_bool?;
            let id = self.alloc_id();
            self.prefix_insts.push(Inst::new(OP_CONSTANT_FALSE, &[ty, id]));
            self.const_false_id = Some(id);
            self.const_bool.insert(id, false);
            self.global_id_types.insert(id, ty);
            Some(id)
        }
    }

    fn get_const_32(&mut self, ty: u32, bits: u32) -> u32 {
        if let Some(&id) = self.const_32_rev.get(&(ty, bits)) {
            return id;
        }
        let id = self.alloc_id();
        self.prefix_insts.push(Inst::new(OP_CONSTANT, &[ty, id, bits]));
        self.const_32.insert(id, (ty, bits));
        self.const_32_rev.insert((ty, bits), id);
        self.global_id_types.insert(id, ty);
        id
    }

    fn get_undef(&mut self, ty: u32) -> u32 {
        if let Some(&id) = self.undef_cache.get(&ty) {
            return id;
        }
        let id = self.alloc_id();
        self.prefix_insts.push(Inst::new(OP_UNDEF, &[ty, id]));
        self.undef_cache.insert(ty, id);
        self.global_id_types.insert(id, ty);
        id
    }

    fn is_32bit_int_ty(&self, ty: u32) -> bool {
        Some(ty) == self.ty_u32 || Some(ty) == self.ty_i32
    }

    fn is_32bit_scalar_ty(&self, ty: u32) -> bool {
        Some(ty) == self.ty_u32 || Some(ty) == self.ty_i32 || Some(ty) == self.ty_f32
    }
}

struct Block {
    label: u32,
    phis: Vec<Inst>,
    vars: Vec<Inst>,
    insts: Vec<Inst>,
    merge: Option<Inst>,
    term: Inst,
}

impl Block {
    fn succ_labels(&self) -> Vec<u32> {
        let mut out = Vec::new();
        let mut push_uniq = |l: u32| {
            if !out.contains(&l) {
                out.push(l);
            }
        };
        match self.term.op {
            OP_BRANCH => push_uniq(self.term.words[1]),
            OP_BRANCH_CONDITIONAL => {
                push_uniq(self.term.words[2]);
                push_uniq(self.term.words[3]);
            }
            OP_SWITCH => {
                push_uniq(self.term.words[2]);
                let mut idx = 4;
                while idx < self.term.words.len() {
                    push_uniq(self.term.words[idx]);
                    idx += 2;
                }
            }
            _ => {}
        }
        out
    }

    fn merge_label(&self) -> Option<u32> {
        self.merge.as_ref().map(|m| m.words[1])
    }

    fn continue_label(&self) -> Option<u32> {
        self.merge.as_ref().and_then(|m| {
            if m.op == OP_LOOP_MERGE {
                Some(m.words[2])
            } else {
                None
            }
        })
    }
}

struct Function {
    header: Vec<Inst>, // OpFunction + OpFunctionParameter*
    blocks: Vec<Block>,
    end: Inst, // OpFunctionEnd
}

/// Optimize a serialized SPIR-V binary byte buffer in Pure Rust.
pub fn optimize_spirv_bytes(bytes: &[u8]) -> Vec<u8> {
    if bytes.len() < 20 || (bytes.len() & 3) != 0 {
        return bytes.to_vec();
    }
    let mut words = Vec::with_capacity(bytes.len() / 4);
    for c in bytes.chunks_exact(4) {
        words.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
    if words[0] != SPIRV_MAGIC {
        return bytes.to_vec();
    }
    let opt_words = optimize_spirv_words(words);
    let mut out = Vec::with_capacity(opt_words.len() * 4);
    for w in opt_words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

pub fn optimize_spirv_words(words: Vec<u32>) -> Vec<u32> {
    if words.len() < 5 || words[0] != SPIRV_MAGIC {
        return words;
    }
    let header = [words[0], words[1], words[2], words[3], words[4]];
    let mut insts = Vec::new();
    let mut pos = 5usize;
    while pos < words.len() {
        let w0 = words[pos];
        let wc = (w0 >> 16) as usize;
        let op = (w0 & 0xffff) as u16;
        if wc == 0 || pos + wc > words.len() {
            return words; // malformed; bail safely
        }
        insts.push(Inst {
            op,
            words: words[pos..pos + wc].to_vec(),
        });
        pos += wc;
    }

    // Split into prefix and functions
    let first_fn = insts.iter().position(|i| i.op == OP_FUNCTION);
    let Some(first_fn_idx) = first_fn else {
        return words;
    };

    let prefix_raw = insts[..first_fn_idx].to_vec();
    let fn_raw = &insts[first_fn_idx..];

    // Parse functions
    let mut funcs = Vec::new();
    let mut i = 0usize;
    while i < fn_raw.len() {
        if fn_raw[i].op != OP_FUNCTION {
            return words;
        }
        let mut f_header = vec![fn_raw[i].clone()];
        i += 1;
        while i < fn_raw.len() && fn_raw[i].op == OP_FUNCTION_PARAMETER {
            f_header.push(fn_raw[i].clone());
            i += 1;
        }
        let mut blocks = Vec::new();
        while i < fn_raw.len() && fn_raw[i].op != OP_FUNCTION_END {
            if fn_raw[i].op != OP_LABEL {
                return words;
            }
            let label = fn_raw[i].words[1];
            i += 1;
            let mut phis = Vec::new();
            let mut vars = Vec::new();
            let mut body = Vec::new();
            let mut merge = None;
            while i < fn_raw.len() && !is_terminator(fn_raw[i].op) && fn_raw[i].op != OP_FUNCTION_END {
                let cur = &fn_raw[i];
                if cur.op == OP_PHI {
                    phis.push(cur.clone());
                } else if cur.op == OP_VARIABLE {
                    vars.push(cur.clone());
                } else if cur.op == OP_SELECTION_MERGE || cur.op == OP_LOOP_MERGE {
                    merge = Some(cur.clone());
                } else {
                    body.push(cur.clone());
                }
                i += 1;
            }
            if i >= fn_raw.len() || !is_terminator(fn_raw[i].op) {
                return words;
            }
            let term = fn_raw[i].clone();
            i += 1;
            blocks.push(Block {
                label,
                phis,
                vars,
                insts: body,
                merge,
                term,
            });
        }
        if i >= fn_raw.len() || fn_raw[i].op != OP_FUNCTION_END {
            return words;
        }
        let end = fn_raw[i].clone();
        i += 1;
        funcs.push(Function {
            header: f_header,
            blocks,
            end,
        });
    }

    // Build ModuleCtx from prefix
    let mut ctx = build_module_ctx(header[3], prefix_raw);

    // Optimize each function
    for func in &mut funcs {
        if func.blocks.is_empty() {
            continue;
        }
        optimize_function(&mut ctx, func);
    }

    // Collect all surviving defined IDs in functions + prefix (excluding OpName/OpDecorate targets)
    let mut defined_ids: HashSet<u32> = HashSet::new();
    for inst in &ctx.prefix_insts {
        match inst.op {
            OP_EXT_INST_IMPORT => {
                if inst.words.len() >= 2 {
                    defined_ids.insert(inst.words[1]);
                }
            }
            OP_TYPE_VOID
            | OP_TYPE_BOOL
            | OP_TYPE_INT
            | OP_TYPE_FLOAT
            | OP_TYPE_VECTOR
            | OP_TYPE_IMAGE
            | OP_TYPE_SAMPLER
            | OP_TYPE_SAMPLED_IMAGE
            | OP_TYPE_ARRAY
            | OP_TYPE_RUNTIME_ARRAY
            | OP_TYPE_STRUCT
            | OP_TYPE_POINTER
            | OP_TYPE_FUNCTION => {
                if inst.words.len() >= 2 {
                    defined_ids.insert(inst.words[1]);
                }
            }
            OP_CONSTANT_TRUE
            | OP_CONSTANT_FALSE
            | OP_CONSTANT
            | OP_CONSTANT_COMPOSITE
            | OP_CONSTANT_NULL
            | OP_SPEC_CONSTANT
            | OP_UNDEF
            | OP_VARIABLE => {
                if inst.words.len() >= 3 {
                    defined_ids.insert(inst.words[2]);
                }
            }
            _ => {}
        }
    }
    for func in &funcs {
        for h in &func.header {
            if let Some(id) = h.words.get(2) {
                defined_ids.insert(*id);
            }
        }
        for b in &func.blocks {
            defined_ids.insert(b.label);
            for p in &b.phis {
                if let Some(id) = p.result_id() {
                    defined_ids.insert(id);
                }
            }
            for v in &b.vars {
                if let Some(id) = v.result_id() {
                    defined_ids.insert(id);
                }
            }
            for inst in &b.insts {
                if let Some(id) = inst.result_id() {
                    defined_ids.insert(id);
                }
            }
        }
    }

    // Reassemble module, filtering out OpName / OpDecorate targeting deleted IDs
    let mut out = Vec::with_capacity(words.len());
    out.push(header[0]);
    out.push(header[1]);
    out.push(header[2]);
    out.push(ctx.next_id);
    out.push(header[4]);

    for inst in &ctx.prefix_insts {
        if matches!(inst.op, OP_NAME | OP_MEMBER_NAME | OP_DECORATE | OP_MEMBER_DECORATE) {
            if let Some(&target) = inst.words.get(1) {
                if !defined_ids.contains(&target) {
                    continue;
                }
            }
        }
        out.extend_from_slice(&inst.words);
    }

    for func in &funcs {
        for h in &func.header {
            out.extend_from_slice(&h.words);
        }
        for b in &func.blocks {
            out.push((2u32 << 16) | (OP_LABEL as u32));
            out.push(b.label);
            for p in &b.phis {
                out.extend_from_slice(&p.words);
            }
            for v in &b.vars {
                out.extend_from_slice(&v.words);
            }
            for inst in &b.insts {
                out.extend_from_slice(&inst.words);
            }
            if let Some(m) = &b.merge {
                out.extend_from_slice(&m.words);
            }
            out.extend_from_slice(&b.term.words);
        }
        out.extend_from_slice(&func.end.words);
    }

    out
}

fn build_module_ctx(bound: u32, prefix: Vec<Inst>) -> ModuleCtx {
    let mut ctx = ModuleCtx {
        next_id: bound,
        prefix_insts: prefix,
        ptr_types: HashMap::new(),
        promotable_types: HashSet::new(),
        ty_bool: None,
        ty_u32: None,
        ty_i32: None,
        ty_f32: None,
        const_32: HashMap::new(),
        const_bool: HashMap::new(),
        const_32_rev: HashMap::new(),
        const_true_id: None,
        const_false_id: None,
        undef_cache: HashMap::new(),
        buffer_block_structs: HashSet::new(),
        global_var_sc: HashMap::new(),
        ro_global_vars: HashSet::new(),
        global_id_types: HashMap::new(),
        glsl_ext_id: None,
    };

    for inst in &ctx.prefix_insts {
        if inst.op == OP_DECORATE && inst.words.len() >= 3 && inst.words[2] == DEC_BUFFER_BLOCK {
            ctx.buffer_block_structs.insert(inst.words[1]);
        } else if inst.op == OP_EXT_INST_IMPORT && inst.words.len() >= 3 {
            // "GLSL.std.450" starts with little-endian u32 "GLSL" (0x4c534c47)
            if inst.words[2] == u32::from_le_bytes(*b"GLSL") {
                ctx.glsl_ext_id = Some(inst.words[1]);
            }
        }
    }

    for inst in &ctx.prefix_insts {
        match inst.op {
            OP_TYPE_BOOL if inst.words.len() >= 2 => {
                let id = inst.words[1];
                ctx.ty_bool = Some(id);
                ctx.promotable_types.insert(id);
            }
            OP_TYPE_INT if inst.words.len() >= 4 => {
                let id = inst.words[1];
                let width = inst.words[2];
                let signed = inst.words[3];
                if width == 32 && signed == 0 {
                    ctx.ty_u32 = Some(id);
                } else if width == 32 && signed == 1 {
                    ctx.ty_i32 = Some(id);
                }
                ctx.promotable_types.insert(id);
            }
            OP_TYPE_FLOAT if inst.words.len() >= 3 => {
                let id = inst.words[1];
                let width = inst.words[2];
                if width == 32 {
                    ctx.ty_f32 = Some(id);
                }
                ctx.promotable_types.insert(id);
            }
            OP_TYPE_VECTOR if inst.words.len() >= 4 => {
                ctx.promotable_types.insert(inst.words[1]);
            }
            OP_TYPE_POINTER if inst.words.len() >= 4 => {
                ctx.ptr_types.insert(inst.words[1], (inst.words[2], inst.words[3]));
            }
            OP_CONSTANT_TRUE if inst.words.len() >= 3 => {
                let (ty, id) = (inst.words[1], inst.words[2]);
                ctx.const_bool.insert(id, true);
                ctx.const_true_id.get_or_insert(id);
                ctx.global_id_types.insert(id, ty);
            }
            OP_CONSTANT_FALSE if inst.words.len() >= 3 => {
                let (ty, id) = (inst.words[1], inst.words[2]);
                ctx.const_bool.insert(id, false);
                ctx.const_false_id.get_or_insert(id);
                ctx.global_id_types.insert(id, ty);
            }
            OP_CONSTANT if inst.words.len() == 4 => {
                let (ty, id, bits) = (inst.words[1], inst.words[2], inst.words[3]);
                ctx.const_32.insert(id, (ty, bits));
                ctx.const_32_rev.entry((ty, bits)).or_insert(id);
                ctx.global_id_types.insert(id, ty);
            }
            OP_CONSTANT_NULL if inst.words.len() >= 3 => {
                let (ty, id) = (inst.words[1], inst.words[2]);
                if Some(ty) == ctx.ty_bool {
                    ctx.const_bool.insert(id, false);
                } else if Some(ty) == ctx.ty_u32 || Some(ty) == ctx.ty_i32 || Some(ty) == ctx.ty_f32 {
                    ctx.const_32.insert(id, (ty, 0));
                    ctx.const_32_rev.entry((ty, 0)).or_insert(id);
                }
                ctx.global_id_types.insert(id, ty);
            }
            OP_CONSTANT_COMPOSITE | OP_SPEC_CONSTANT | OP_UNDEF if inst.words.len() >= 3 => {
                ctx.global_id_types.insert(inst.words[2], inst.words[1]);
            }
            OP_VARIABLE if inst.words.len() >= 4 => {
                let (ty, id, sc) = (inst.words[1], inst.words[2], inst.words[3]);
                ctx.global_var_sc.insert(id, sc);
                ctx.global_id_types.insert(id, ty);
                if sc == SC_INPUT {
                    ctx.ro_global_vars.insert(id);
                } else if sc == SC_UNIFORM {
                    let is_ssbo = ctx
                        .ptr_types
                        .get(&ty)
                        .map_or(true, |&(_, pt)| ctx.buffer_block_structs.contains(&pt));
                    if !is_ssbo {
                        ctx.ro_global_vars.insert(id);
                    }
                }
            }
            _ => {}
        }
    }

    ctx
}

fn optimize_function(ctx: &mut ModuleCtx, func: &mut Function) {
    // Pass 1: Promote scalar Function OpVariables to pruned SSA (mem2reg)
    promote_function_vars(ctx, func);

    // Pass 2: Iterative SSA fold + constant branch simplification + block merge + DCE
    for _round in 0..8 {
        let mut changed = false;
        changed |= simplify_ssa_pass(ctx, func);
        changed |= simplify_const_branches(ctx, func);
        changed |= merge_linear_blocks(func);
        changed |= eliminate_dead_code(func);
        if !changed {
            break;
        }
    }

    // Pass 3: Local read-only UBO/Input load & AccessChain CSE within basic blocks
    if local_uniform_cse(ctx, func) {
        let _ = simplify_ssa_pass(ctx, func);
        let _ = eliminate_dead_code(func);
    }

    // Pass 4: Rewrite SAbs(x) and SMax(x, -x) into sign-multiply x * ((x >> 31) | 1)
    // to prevent NVIDIA 610-621 (Turing-Blackwell) "instruction pointer invalid" GPU faults.
    if rewrite_nv_iabs_patterns(ctx, func) {
        let _ = eliminate_dead_code(func);
    }

    // Pass 5: Never leave OpKill directly as the terminator of a SelectionMerge/LoopMerge target block;
    // NVIDIA nvoglv64 (621.47+) SIGSEGVs during GPL vkCreateGraphicsPipelines when a merge block
    // inside a loop/switch terminates directly with OpKill.
    split_merge_block_kill(ctx, func);
}

/// Build label -> block index, reachability, RPO, predecessors, dominators, and dominance frontiers.
struct CfgInfo {
    label_to_idx: HashMap<u32, usize>,
    reachable: Vec<bool>,
    rpo: Vec<usize>,
    preds: Vec<Vec<usize>>,
    succs: Vec<Vec<usize>>,
    dom_children: Vec<Vec<usize>>,
    df: Vec<Vec<usize>>,
}

fn analyze_cfg(blocks: &[Block]) -> CfgInfo {
    let n = blocks.len();
    let mut label_to_idx = HashMap::with_capacity(n);
    for (idx, b) in blocks.iter().enumerate() {
        label_to_idx.insert(b.label, idx);
    }

    let mut succs = vec![Vec::new(); n];
    for (idx, b) in blocks.iter().enumerate() {
        for lbl in b.succ_labels() {
            if let Some(&s) = label_to_idx.get(&lbl) {
                succs[idx].push(s);
            }
        }
    }

    // Iterative DFS for post-order on reachable blocks from 0
    let mut visited = vec![false; n];
    let mut post = Vec::with_capacity(n);
    let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
    visited[0] = true;
    while let Some((u, si)) = stack.last_mut() {
        let u_val = *u;
        if *si < succs[u_val].len() {
            let v = succs[u_val][*si];
            *si += 1;
            if !visited[v] {
                visited[v] = true;
                stack.push((v, 0));
            }
        } else {
            post.push(u_val);
            stack.pop();
        }
    }
    post.reverse();
    let rpo = post;
    let mut rpo_pos = vec![usize::MAX; n];
    for (pos, &b) in rpo.iter().enumerate() {
        rpo_pos[b] = pos;
    }

    // Predecessors (only from reachable blocks!)
    let mut preds = vec![Vec::new(); n];
    for &u in &rpo {
        for &v in &succs[u] {
            if !preds[v].contains(&u) {
                preds[v].push(u);
            }
        }
    }

    // Cooper-Harvey-Kennedy iterative immediate dominators
    let mut idom = vec![usize::MAX; n];
    idom[0] = 0;
    let intersect = |mut b1: usize, mut b2: usize, idom: &[usize], rpo_pos: &[usize]| -> usize {
        while b1 != b2 {
            while rpo_pos[b1] > rpo_pos[b2] {
                b1 = idom[b1];
            }
            while rpo_pos[b2] > rpo_pos[b1] {
                b2 = idom[b2];
            }
        }
        b1
    };

    let mut changed = true;
    while changed {
        changed = false;
        for &b in rpo.iter().skip(1) {
            let mut new_idom = usize::MAX;
            for &p in &preds[b] {
                if idom[p] != usize::MAX {
                    new_idom = if new_idom == usize::MAX {
                        p
                    } else {
                        intersect(p, new_idom, &idom, &rpo_pos)
                    };
                }
            }
            if new_idom != usize::MAX && idom[b] != new_idom {
                idom[b] = new_idom;
                changed = true;
            }
        }
    }

    let mut dom_children = vec![Vec::new(); n];
    for &b in rpo.iter().skip(1) {
        let d = idom[b];
        if d != usize::MAX && d != b {
            dom_children[d].push(b);
        }
    }

    // Dominance frontiers
    let mut df = vec![Vec::new(); n];
    for &b in &rpo {
        if preds[b].len() >= 2 {
            for &p in &preds[b] {
                let mut runner = p;
                while runner != usize::MAX && runner != idom[b] {
                    if !df[runner].contains(&b) {
                        df[runner].push(b);
                    }
                    if runner == idom[runner] {
                        break;
                    }
                    runner = idom[runner];
                }
            }
        }
    }

    CfgInfo {
        label_to_idx,
        reachable: visited,
        rpo,
        preds,
        succs,
        dom_children,
        df,
    }
}

/// Pass 1: Promote scalar Function-scope `OpVariable`s to pruned SSA (`OpPhi` + direct SSA values).
fn promote_function_vars(ctx: &mut ModuleCtx, func: &mut Function) {
    if func.blocks.is_empty() || func.blocks[0].vars.is_empty() {
        return;
    }

    // 1. Identify candidate Function OpVariables with scalar/vector pointee type
    // var_id -> (pointee_ty, optional init_id)
    let mut candidates: BTreeMap<u32, (u32, Option<u32>)> = BTreeMap::new();
    for v in &func.blocks[0].vars {
        if v.op == OP_VARIABLE && v.words.len() >= 4 && v.words[3] == SC_FUNCTION {
            let ptr_ty = v.words[1];
            let var_id = v.words[2];
            if let Some(&(sc, pointee_ty)) = ctx.ptr_types.get(&ptr_ty) {
                if sc == SC_FUNCTION && ctx.promotable_types.contains(&pointee_ty) {
                    let init = v.words.get(4).copied();
                    candidates.insert(var_id, (pointee_ty, init));
                }
            }
        }
    }
    if candidates.is_empty() {
        return;
    }

    // 2. Disqualify any candidate used in anything other than plain OpLoad(v) or OpStore(v, val)
    let mut disqualified = HashSet::new();
    for b in &func.blocks {
        for inst in b.phis.iter().chain(b.insts.iter()).chain(std::iter::once(&b.term)) {
            match inst.op {
                OP_LOAD if inst.words.len() == 4 => {
                    // Only safe if words[3] is the pointer (plain load, no Volatile/MemoryOperands)
                }
                OP_STORE if inst.words.len() == 3 => {
                    // Safe for words[1] (dest ptr); if candidate appears as words[2] (stored value), disqualify
                    if candidates.contains_key(&inst.words[2]) {
                        disqualified.insert(inst.words[2]);
                    }
                }
                _ => {
                    for_each_id_operand(inst, |id| {
                        if candidates.contains_key(&id) {
                            disqualified.insert(id);
                        }
                    });
                }
            }
        }
    }
    for d in disqualified {
        candidates.remove(&d);
    }
    if candidates.is_empty() {
        return;
    }

    // Build compact variable index 0..num_vars
    let var_ids: Vec<u32> = candidates.keys().copied().collect();
    let num_vars = var_ids.len();
    let var_to_vi: HashMap<u32, usize> = var_ids.iter().enumerate().map(|(i, &id)| (i, id)).map(|(i, id)| (id, i)).collect();
    let mut var_ty = Vec::with_capacity(num_vars);
    let mut var_init = Vec::with_capacity(num_vars);
    for &vid in &var_ids {
        let (ty, init) = candidates[&vid];
        var_ty.push(ty);
        let init_id = init.unwrap_or_else(|| ctx.get_undef(ty));
        var_init.push(init_id);
    }

    // Prune unreachable non-merge blocks first so CFG is clean
    prune_unreachable_blocks(func);
    let cfg = analyze_cfg(&func.blocks);
    let nb = func.blocks.len();

    // 3. Per-block liveness for pruned SSA (only place OpPhis where a variable is live-in!)
    // Use bitsets packed in Vec<u64>
    let words_per_set = (num_vars + 63) / 64;
    let mut ue_var = vec![vec![0u64; words_per_set]; nb]; // upward-exposed uses
    let mut var_kill = vec![vec![0u64; words_per_set]; nb]; // killed before use
    let mut def_blocks: Vec<Vec<usize>> = vec![Vec::new(); num_vars];

    for &bi in &cfg.rpo {
        let mut defined_here = vec![false; num_vars];
        for inst in &func.blocks[bi].insts {
            if inst.op == OP_LOAD && inst.words.len() == 4 {
                if let Some(&vi) = var_to_vi.get(&inst.words[3]) {
                    if !defined_here[vi] {
                        ue_var[bi][vi >> 6] |= 1u64 << (vi & 63);
                    }
                }
            } else if inst.op == OP_STORE && inst.words.len() == 3 {
                if let Some(&vi) = var_to_vi.get(&inst.words[1]) {
                    if !defined_here[vi] {
                        defined_here[vi] = true;
                        var_kill[bi][vi >> 6] |= 1u64 << (vi & 63);
                        def_blocks[vi].push(bi);
                    }
                }
            }
        }
    }

    // Iterative backward dataflow: live_in[b] = ue_var[b] | (live_out[b] & !var_kill[b])
    let mut live_in = ue_var.clone();
    let mut live_out = vec![vec![0u64; words_per_set]; nb];
    let mut changed = true;
    while changed {
        changed = false;
        for &bi in cfg.rpo.iter().rev() {
            for w in 0..words_per_set {
                let mut out_w = 0u64;
                for &s in &cfg.succs[bi] {
                    out_w |= live_in[s][w];
                }
                live_out[bi][w] = out_w;
                let in_w = ue_var[bi][w] | (out_w & !var_kill[bi][w]);
                if in_w != live_in[bi][w] {
                    live_in[bi][w] = in_w;
                    changed = true;
                }
            }
        }
    }

    // 4. Insert pruned OpPhis via dominance frontiers
    // phi_slots[bi] = Vec<(vi, phi_result_id)>
    let mut phi_slots: Vec<Vec<(usize, u32)>> = vec![Vec::new(); nb];
    let mut phi_map: Vec<HashMap<usize, usize>> = vec![HashMap::new(); nb]; // vi -> index in phi_slots[bi]
    let mut has_phi = vec![0u32; nb];
    let mut in_work = vec![0u32; nb];
    let mut stamp = 1u32;
    let mut worklist = VecDeque::new();

    for vi in 0..num_vars {
        stamp += 1;
        worklist.clear();
        for &d in &def_blocks[vi] {
            in_work[d] = stamp;
            worklist.push_back(d);
        }
        while let Some(d) = worklist.pop_front() {
            for &y in &cfg.df[d] {
                if has_phi[y] != stamp {
                    has_phi[y] = stamp;
                    // Pruned SSA: only insert phi if var is live-in at y
                    if (live_in[y][vi >> 6] >> (vi & 63)) & 1 != 0 {
                        let phi_id = ctx.alloc_id();
                        let slot_idx = phi_slots[y].len();
                        phi_slots[y].push((vi, phi_id));
                        phi_map[y].insert(vi, slot_idx);
                    }
                    if in_work[y] != stamp {
                        in_work[y] = stamp;
                        worklist.push_back(y);
                    }
                }
            }
        }
    }

    // Incoming operands collected during rename: phi_incomings[bi][slot_idx] = Vec<(val_id, pred_label)>
    let mut phi_incomings: Vec<Vec<Vec<(u32, u32)>>> = phi_slots
        .iter()
        .map(|slots| vec![Vec::new(); slots.len()])
        .collect();

    // 5. Dominator-tree DFS renaming (iterative to avoid stack overflow on huge shaders!)
    let mut stacks: Vec<Vec<u32>> = var_init.iter().map(|&init| vec![init]).collect();
    let mut remap: HashMap<u32, u32> = HashMap::new();

    #[inline]
    fn resolve(remap: &HashMap<u32, u32>, mut id: u32) -> u32 {
        while let Some(&next) = remap.get(&id) {
            if next == id {
                break;
            }
            id = next;
        }
        id
    }

    enum RenameStep {
        Enter(usize),
        Exit(Vec<usize>), // list of vi pushed in that block
    }

    let mut dfs: Vec<RenameStep> = vec![RenameStep::Enter(0)];
    while let Some(step) = dfs.pop() {
        match step {
            RenameStep::Exit(pushed) => {
                for vi in pushed {
                    stacks[vi].pop();
                }
            }
            RenameStep::Enter(bi) => {
                let mut pushed = Vec::new();
                // Push phis defined in this block
                for &(vi, phi_id) in &phi_slots[bi] {
                    stacks[vi].push(phi_id);
                    pushed.push(vi);
                }

                // Rewrite body instructions & drop promoted loads/stores
                let old_insts = std::mem::take(&mut func.blocks[bi].insts);
                let mut new_insts = Vec::with_capacity(old_insts.len());
                for mut inst in old_insts {
                    if inst.op == OP_LOAD && inst.words.len() == 4 {
                        if let Some(&vi) = var_to_vi.get(&inst.words[3]) {
                            let res = inst.words[2];
                            let cur_val = *stacks[vi].last().unwrap();
                            remap.insert(res, cur_val);
                            continue;
                        }
                    } else if inst.op == OP_STORE && inst.words.len() == 3 {
                        if let Some(&vi) = var_to_vi.get(&inst.words[1]) {
                            let val = resolve(&remap, inst.words[2]);
                            stacks[vi].push(val);
                            pushed.push(vi);
                            continue;
                        }
                    }
                    for_each_id_operand_mut(&mut inst, |op| {
                        *op = resolve(&remap, *op);
                    });
                    new_insts.push(inst);
                }
                func.blocks[bi].insts = new_insts;

                // Rewrite existing OpPhis (if any) & terminator
                for p in &mut func.blocks[bi].phis {
                    for_each_id_operand_mut(p, |op| {
                        *op = resolve(&remap, *op);
                    });
                }
                for_each_id_operand_mut(&mut func.blocks[bi].term, |op| {
                    *op = resolve(&remap, *op);
                });

                // Populate successor OpPhi incoming operands
                let cur_label = func.blocks[bi].label;
                for &s in &cfg.succs[bi] {
                    for (slot_idx, &(vi, _)) in phi_slots[s].iter().enumerate() {
                        let cur_val = *stacks[vi].last().unwrap();
                        phi_incomings[s][slot_idx].push((cur_val, cur_label));
                    }
                }

                // Schedule Exit then dom-tree children in reverse order
                dfs.push(RenameStep::Exit(pushed));
                for &ch in cfg.dom_children[bi].iter().rev() {
                    dfs.push(RenameStep::Enter(ch));
                }
            }
        }
    }

    // 6. Materialize OpPhis into blocks and apply final remap across all instructions
    for bi in 0..nb {
        if !phi_slots[bi].is_empty() {
            let mut new_phis = Vec::with_capacity(phi_slots[bi].len() + func.blocks[bi].phis.len());
            for (slot_idx, &(vi, phi_id)) in phi_slots[bi].iter().enumerate() {
                let mut operands = Vec::with_capacity(2 + phi_incomings[bi][slot_idx].len() * 2);
                operands.push(var_ty[vi]);
                operands.push(phi_id);
                for &(val, pred_lbl) in &phi_incomings[bi][slot_idx] {
                    operands.push(resolve(&remap, val));
                    operands.push(pred_lbl);
                }
                new_phis.push(Inst::new(OP_PHI, &operands));
            }
            new_phis.extend(func.blocks[bi].phis.drain(..));
            func.blocks[bi].phis = new_phis;
        }
    }

    // Apply remap everywhere (needed for back-edge operands resolved after visit)
    if !remap.is_empty() {
        for b in &mut func.blocks {
            for p in &mut b.phis {
                let mut k = 3;
                while k < p.words.len() {
                    p.words[k] = resolve(&remap, p.words[k]);
                    k += 2;
                }
            }
            for inst in &mut b.insts {
                for_each_id_operand_mut(inst, |op| {
                    *op = resolve(&remap, *op);
                });
            }
            for_each_id_operand_mut(&mut b.term, |op| {
                *op = resolve(&remap, *op);
            });
        }
    }

    // 7. Remove promoted OpVariables from entry block
    func.blocks[0]
        .vars
        .retain(|v| !(v.op == OP_VARIABLE && v.words.len() >= 3 && var_to_vi.contains_key(&v.words[2])));
}

/// Pass 2a: Trivial Phi collapse, round-trip Bitcast elimination, constant folding, algebraic identities.
fn simplify_ssa_pass(ctx: &mut ModuleCtx, func: &mut Function) -> bool {
    // Track id -> type_id and defining instruction metadata for pattern folds
    let mut id_ty: HashMap<u32, u32> = ctx.global_id_types.clone();
    let mut bitcast_src: HashMap<u32, u32> = HashMap::new(); // res_id -> src_id
    let mut not_src: HashMap<u32, u32> = HashMap::new(); // res_id -> inner_bool_id
    let mut composite_elems: HashMap<u32, Vec<u32>> = HashMap::new(); // res_id -> elements

    for h in &func.header {
        if h.op == OP_FUNCTION_PARAMETER && h.words.len() >= 3 {
            id_ty.insert(h.words[2], h.words[1]);
        }
    }
    for b in &func.blocks {
        for v in &b.vars {
            if let (Some(ty), Some(id)) = (v.result_type(), v.result_id()) {
                id_ty.insert(id, ty);
            }
        }
        for p in &b.phis {
            if let (Some(ty), Some(id)) = (p.result_type(), p.result_id()) {
                id_ty.insert(id, ty);
            }
        }
        for inst in &b.insts {
            if let (Some(ty), Some(id)) = (inst.result_type(), inst.result_id()) {
                id_ty.insert(id, ty);
                if inst.op == OP_BITCAST && inst.words.len() == 4 {
                    bitcast_src.insert(id, inst.words[3]);
                } else if inst.op == OP_LOGICAL_NOT && inst.words.len() == 4 {
                    not_src.insert(id, inst.words[3]);
                } else if inst.op == OP_COMPOSITE_CONSTRUCT && inst.words.len() >= 4 {
                    composite_elems.insert(id, inst.words[3..].to_vec());
                }
            }
        }
    }

    let mut remap: HashMap<u32, u32> = HashMap::new();
    let mut any_changed = false;

    #[inline]
    fn resolve(remap: &HashMap<u32, u32>, mut id: u32) -> u32 {
        while let Some(&next) = remap.get(&id) {
            if next == id {
                break;
            }
            id = next;
        }
        id
    }

    // Visit blocks in RPO so definitions are simplified before uses
    let cfg = analyze_cfg(&func.blocks);
    for &bi in &cfg.rpo {
        // 1. Simplify OpPhis
        let old_phis = std::mem::take(&mut func.blocks[bi].phis);
        let mut new_phis = Vec::with_capacity(old_phis.len());
        for mut p in old_phis {
            let pid = p.words[2];
            let mut k = 3;
            let mut unique: Option<u32> = None;
            let mut trivial = true;
            while k < p.words.len() {
                let v = resolve(&remap, p.words[k]);
                p.words[k] = v;
                if v != pid {
                    match unique {
                        None => unique = Some(v),
                        Some(u) if u == v => {}
                        Some(_) => trivial = false,
                    }
                }
                k += 2;
            }
            if trivial {
                if let Some(u) = unique {
                    remap.insert(pid, u);
                    any_changed = true;
                    continue;
                }
            }
            new_phis.push(p);
        }
        func.blocks[bi].phis = new_phis;

        // 2. Simplify instructions
        let old_insts = std::mem::take(&mut func.blocks[bi].insts);
        let mut new_insts = Vec::with_capacity(old_insts.len());
        for mut inst in old_insts {
            for_each_id_operand_mut(&mut inst, |op| {
                *op = resolve(&remap, *op);
            });

            if let Some(replacement) = try_fold_inst(ctx, &mut inst, &id_ty, &bitcast_src, &not_src, &composite_elems) {
                let res = inst.words[2];
                remap.insert(res, replacement);
                any_changed = true;
                continue;
            }
            // Refresh pattern maps after operand rewrites
            if let Some(id) = inst.result_id() {
                if inst.op == OP_BITCAST && inst.words.len() == 4 {
                    bitcast_src.insert(id, inst.words[3]);
                } else if inst.op == OP_LOGICAL_NOT && inst.words.len() == 4 {
                    not_src.insert(id, inst.words[3]);
                } else if inst.op == OP_COMPOSITE_CONSTRUCT && inst.words.len() >= 4 {
                    composite_elems.insert(id, inst.words[3..].to_vec());
                }
            }
            new_insts.push(inst);
        }
        func.blocks[bi].insts = new_insts;

        // Rewrite terminator operands
        for_each_id_operand_mut(&mut func.blocks[bi].term, |op| {
            *op = resolve(&remap, *op);
        });
    }

    // Apply remap across all blocks (covers back-edge phi operands and unreachable merge blocks)
    if !remap.is_empty() {
        for b in &mut func.blocks {
            for p in &mut b.phis {
                let mut k = 3;
                while k < p.words.len() {
                    p.words[k] = resolve(&remap, p.words[k]);
                    k += 2;
                }
            }
            for inst in &mut b.insts {
                for_each_id_operand_mut(inst, |op| {
                    *op = resolve(&remap, *op);
                });
            }
            for_each_id_operand_mut(&mut b.term, |op| {
                *op = resolve(&remap, *op);
            });
        }
    }

    any_changed
}

fn try_fold_inst(
    ctx: &mut ModuleCtx,
    inst: &mut Inst,
    id_ty: &HashMap<u32, u32>,
    bitcast_src: &HashMap<u32, u32>,
    not_src: &HashMap<u32, u32>,
    composite_elems: &HashMap<u32, Vec<u32>>,
) -> Option<u32> {
    let op = inst.op;
    let ty = *inst.words.get(1)?;
    match op {
        OP_BITCAST if inst.words.len() == 4 => {
            let src = inst.words[3];
            // Identity bitcast: T -> T
            if id_ty.get(&src).copied() == Some(ty) {
                return Some(src);
            }
            // Round-trip bitcast: T1 -> T2 -> T1
            if let Some(&orig) = bitcast_src.get(&src) {
                if id_ty.get(&orig).copied() == Some(ty) {
                    return Some(orig);
                }
            }
            // Constant scalar bitcast (32-bit int <-> float)
            if ctx.is_32bit_scalar_ty(ty) {
                if let Some(&(_, bits)) = ctx.const_32.get(&src) {
                    return Some(ctx.get_const_32(ty, bits));
                }
            }
            None
        }
        OP_COMPOSITE_EXTRACT if inst.words.len() == 5 => {
            let comp = inst.words[3];
            let idx = inst.words[4] as usize;
            if let Some(elems) = composite_elems.get(&comp) {
                if idx < elems.len() && id_ty.get(&elems[idx]).copied() == Some(ty) {
                    return Some(elems[idx]);
                }
            }
            None
        }
        OP_SELECT if inst.words.len() == 6 => {
            let cond = inst.words[3];
            let t = inst.words[4];
            let f = inst.words[5];
            if t == f {
                return Some(t);
            }
            if let Some(&b) = ctx.const_bool.get(&cond) {
                return Some(if b { t } else { f });
            }
            // Select (!c) t f -> Select c f t (in-place rewrite)
            if let Some(&inner) = not_src.get(&cond) {
                inst.words[3] = inner;
                inst.words[4] = f;
                inst.words[5] = t;
            }
            None
        }
        OP_LOGICAL_NOT if inst.words.len() == 4 => {
            let x = inst.words[3];
            if let Some(&b) = ctx.const_bool.get(&x) {
                return ctx.get_const_bool(!b);
            }
            if let Some(&orig) = not_src.get(&x) {
                return Some(orig);
            }
            None
        }
        OP_LOGICAL_AND if inst.words.len() == 5 => {
            let (a, b) = (inst.words[3], inst.words[4]);
            if a == b {
                return Some(a);
            }
            match (ctx.const_bool.get(&a).copied(), ctx.const_bool.get(&b).copied()) {
                (Some(false), _) | (_, Some(false)) => ctx.get_const_bool(false),
                (Some(true), _) => Some(b),
                (_, Some(true)) => Some(a),
                _ => None,
            }
        }
        OP_LOGICAL_OR if inst.words.len() == 5 => {
            let (a, b) = (inst.words[3], inst.words[4]);
            if a == b {
                return Some(a);
            }
            match (ctx.const_bool.get(&a).copied(), ctx.const_bool.get(&b).copied()) {
                (Some(true), _) | (_, Some(true)) => ctx.get_const_bool(true),
                (Some(false), _) => Some(b),
                (_, Some(false)) => Some(a),
                _ => None,
            }
        }
        OP_NOT if inst.words.len() == 4 && ctx.is_32bit_int_ty(ty) => {
            let (_, v) = *ctx.const_32.get(&inst.words[3])?;
            Some(ctx.get_const_32(ty, !v))
        }
        OP_S_NEGATE if inst.words.len() == 4 && ctx.is_32bit_int_ty(ty) => {
            let (_, v) = *ctx.const_32.get(&inst.words[3])?;
            Some(ctx.get_const_32(ty, v.wrapping_neg()))
        }
        OP_I_ADD | OP_I_SUB | OP_I_MUL | OP_BITWISE_AND | OP_BITWISE_OR | OP_BITWISE_XOR
        | OP_SHIFT_LEFT_LOGICAL | OP_SHIFT_RIGHT_LOGICAL | OP_SHIFT_RIGHT_ARITHMETIC
            if inst.words.len() == 5 && ctx.is_32bit_int_ty(ty) =>
        {
            let (a, b) = (inst.words[3], inst.words[4]);
            let ca = ctx.const_32.get(&a).map(|&(_, v)| v);
            let cb = ctx.const_32.get(&b).map(|&(_, v)| v);
            if let (Some(va), Some(vb)) = (ca, cb) {
                let res = match op {
                    OP_I_ADD => va.wrapping_add(vb),
                    OP_I_SUB => va.wrapping_sub(vb),
                    OP_I_MUL => va.wrapping_mul(vb),
                    OP_BITWISE_AND => va & vb,
                    OP_BITWISE_OR => va | vb,
                    OP_BITWISE_XOR => va ^ vb,
                    OP_SHIFT_LEFT_LOGICAL if vb < 32 => va << vb,
                    OP_SHIFT_RIGHT_LOGICAL if vb < 32 => va >> vb,
                    OP_SHIFT_RIGHT_ARITHMETIC if vb < 32 => ((va as i32) >> vb) as u32,
                    _ => return None,
                };
                return Some(ctx.get_const_32(ty, res));
            }
            match op {
                OP_I_ADD => {
                    if cb == Some(0) {
                        return Some(a);
                    }
                    if ca == Some(0) {
                        return Some(b);
                    }
                }
                OP_I_SUB => {
                    if cb == Some(0) {
                        return Some(a);
                    }
                    if a == b {
                        return Some(ctx.get_const_32(ty, 0));
                    }
                }
                OP_I_MUL => {
                    if ca == Some(0) || cb == Some(0) {
                        return Some(ctx.get_const_32(ty, 0));
                    }
                    if cb == Some(1) {
                        return Some(a);
                    }
                    if ca == Some(1) {
                        return Some(b);
                    }
                }
                OP_BITWISE_AND => {
                    if ca == Some(0) || cb == Some(0) {
                        return Some(ctx.get_const_32(ty, 0));
                    }
                    if cb == Some(u32::MAX) || a == b {
                        return Some(a);
                    }
                    if ca == Some(u32::MAX) {
                        return Some(b);
                    }
                }
                OP_BITWISE_OR => {
                    if cb == Some(0) || a == b {
                        return Some(a);
                    }
                    if ca == Some(0) {
                        return Some(b);
                    }
                    if ca == Some(u32::MAX) || cb == Some(u32::MAX) {
                        return Some(ctx.get_const_32(ty, u32::MAX));
                    }
                }
                OP_BITWISE_XOR => {
                    if cb == Some(0) {
                        return Some(a);
                    }
                    if ca == Some(0) {
                        return Some(b);
                    }
                    if a == b {
                        return Some(ctx.get_const_32(ty, 0));
                    }
                }
                OP_SHIFT_LEFT_LOGICAL | OP_SHIFT_RIGHT_LOGICAL | OP_SHIFT_RIGHT_ARITHMETIC => {
                    if cb == Some(0) {
                        return Some(a);
                    }
                    if ca == Some(0) {
                        return Some(ctx.get_const_32(ty, 0));
                    }
                }
                _ => {}
            }
            None
        }
        OP_I_EQUAL
        | OP_I_NOT_EQUAL
        | OP_U_LESS_THAN
        | OP_U_LESS_THAN_EQUAL
        | OP_U_GREATER_THAN
        | OP_U_GREATER_THAN_EQUAL
        | OP_S_LESS_THAN
        | OP_S_LESS_THAN_EQUAL
        | OP_S_GREATER_THAN
        | OP_S_GREATER_THAN_EQUAL
            if inst.words.len() == 5 && Some(ty) == ctx.ty_bool =>
        {
            let (a, b) = (inst.words[3], inst.words[4]);
            if a == b {
                let eq_true = matches!(
                    op,
                    OP_I_EQUAL | OP_U_LESS_THAN_EQUAL | OP_U_GREATER_THAN_EQUAL | OP_S_LESS_THAN_EQUAL | OP_S_GREATER_THAN_EQUAL
                );
                return ctx.get_const_bool(eq_true);
            }
            let (_, va) = *ctx.const_32.get(&a)?;
            let (_, vb) = *ctx.const_32.get(&b)?;
            let res = match op {
                OP_I_EQUAL => va == vb,
                OP_I_NOT_EQUAL => va != vb,
                OP_U_LESS_THAN => va < vb,
                OP_U_LESS_THAN_EQUAL => va <= vb,
                OP_U_GREATER_THAN => va > vb,
                OP_U_GREATER_THAN_EQUAL => va >= vb,
                OP_S_LESS_THAN => (va as i32) < (vb as i32),
                OP_S_LESS_THAN_EQUAL => (va as i32) <= (vb as i32),
                OP_S_GREATER_THAN => (va as i32) > (vb as i32),
                OP_S_GREATER_THAN_EQUAL => (va as i32) >= (vb as i32),
                _ => return None,
            };
            ctx.get_const_bool(res)
        }
        _ => None,
    }
}

/// Pass 2b: Fold `OpSelectionMerge %M; OpBranchConditional %const %T %F` into `OpBranch %chosen`
/// whenever safe for SPIR-V structured control flow, then prune unreachable blocks and update OpPhis.
fn simplify_const_branches(ctx: &ModuleCtx, func: &mut Function) -> bool {
    // Find labels referenced as conditional/switch targets by ANY block so we never strip a
    // selection merge that an inner conditional branch breaks out to.
    let mut cond_target_counts: HashMap<u32, usize> = HashMap::new();
    for b in &func.blocks {
        if b.term.op == OP_BRANCH_CONDITIONAL {
            *cond_target_counts.entry(b.term.words[2]).or_insert(0) += 1;
            *cond_target_counts.entry(b.term.words[3]).or_insert(0) += 1;
        } else if b.term.op == OP_SWITCH {
            *cond_target_counts.entry(b.term.words[2]).or_insert(0) += 1;
            let mut idx = 4;
            while idx < b.term.words.len() {
                *cond_target_counts.entry(b.term.words[idx]).or_insert(0) += 1;
                idx += 2;
            }
        }
    }

    let mut changed = false;
    for b in &mut func.blocks {
        if b.term.op != OP_BRANCH_CONDITIONAL {
            continue;
        }
        // Only simplify SelectionMerge (never touch OpLoopMerge headers!)
        let Some(ref m) = b.merge else {
            continue;
        };
        if m.op != OP_SELECTION_MERGE {
            continue;
        }
        let merge_lbl = m.words[1];
        let cond = b.term.words[1];
        let t_lbl = b.term.words[2];
        let f_lbl = b.term.words[3];

        let chosen = if t_lbl == f_lbl {
            Some(t_lbl)
        } else if let Some(&val) = ctx.const_bool.get(&cond) {
            Some(if val { t_lbl } else { f_lbl })
        } else {
            None
        };

        let Some(target) = chosen else {
            continue;
        };

        // Case 1: Jumping straight to merge_lbl (e.g. dead `if (pc == CONST)`) -> always safe!
        // Case 2: Taking the non-merge arm -> safe when merge_lbl has at most 1 predecessor outside `b`
        // and no other conditional/switch branches target merge_lbl (prevents breaking nested structured exits).
        let safe = if target == merge_lbl {
            true
        } else {
            let self_refs = (t_lbl == merge_lbl) as usize + (f_lbl == merge_lbl) as usize;
            let no_other_cond = cond_target_counts.get(&merge_lbl).copied().unwrap_or(0) == self_refs;
            no_other_cond && (t_lbl == merge_lbl || f_lbl == merge_lbl)
        };

        if safe {
            b.merge = None;
            b.term = Inst::new(OP_BRANCH, &[target]);
            changed = true;
        }
    }

    if changed {
        prune_unreachable_blocks(func);
    }
    changed
}

/// Remove blocks unreachable from entry (unless referenced as merge/continue target of a reachable block),
/// and strip incoming entries from OpPhis for edges that no longer exist.
fn prune_unreachable_blocks(func: &mut Function) {
    if func.blocks.is_empty() {
        return;
    }
    let cfg = analyze_cfg(&func.blocks);

    // Collect merge/continue labels referenced by REACHABLE blocks (SPIR-V requires them to exist even if unreachable)
    let mut keep_labels: HashSet<u32> = HashSet::new();
    for &bi in &cfg.rpo {
        keep_labels.insert(func.blocks[bi].label);
        if let Some(ml) = func.blocks[bi].merge_label() {
            keep_labels.insert(ml);
        }
        if let Some(cl) = func.blocks[bi].continue_label() {
            keep_labels.insert(cl);
        }
    }

    // Keep blocks that are reachable OR kept as structural merge/continue labels
    let mut kept_blocks = Vec::with_capacity(func.blocks.len());
    for (idx, mut b) in func.blocks.drain(..).enumerate() {
        if !keep_labels.contains(&b.label) {
            continue;
        }
        if !cfg.reachable[idx] {
            // Unreachable structural merge block: empty it to OpUnreachable (zero stale refs/phis)
            b.phis.clear();
            b.insts.clear();
            b.merge = None;
            b.term = Inst::new(OP_UNREACHABLE, &[]);
        }
        kept_blocks.push(b);
    }
    func.blocks = kept_blocks;

    // Rebuild live predecessor label set per block and prune stale OpPhi incoming pairs
    let cfg2 = analyze_cfg(&func.blocks);
    let block_labels: Vec<u32> = func.blocks.iter().map(|b| b.label).collect();
    for (bi, b) in func.blocks.iter_mut().enumerate() {
        if b.phis.is_empty() {
            continue;
        }
        let valid_preds: HashSet<u32> = cfg2.preds[bi].iter().map(|&p| block_labels[p]).collect();
        for p in &mut b.phis {
            let mut new_w = vec![p.words[0], p.words[1], p.words[2]];
            let mut k = 3;
            while k + 1 < p.words.len() {
                let val = p.words[k];
                let pred = p.words[k + 1];
                if valid_preds.contains(&pred) {
                    new_w.push(val);
                    new_w.push(pred);
                }
                k += 2;
            }
            p.words = new_w;
            p.fix_header();
        }
    }
}

/// Pass 2c: Merge `A -> B` when `A` ends with `OpBranch B` (no merge), `B` has only 1 predecessor `A`,
/// `B` is not entry/merge/continue of any block, and `B` has no OpPhis.
fn merge_linear_blocks(func: &mut Function) -> bool {
    let cfg = analyze_cfg(&func.blocks);
    let mut protected: HashSet<u32> = HashSet::new();
    protected.insert(func.blocks[0].label);
    for b in &func.blocks {
        if let Some(m) = b.merge_label() {
            protected.insert(m);
        }
        if let Some(c) = b.continue_label() {
            protected.insert(c);
        }
    }

    // Find one mergeable edge chain at a time; also rewrite any OpPhi predecessor label `B -> A`
    let mut label_remap: HashMap<u32, u32> = HashMap::new();
    let mut absorbed = vec![false; func.blocks.len()];
    let mut changed = false;

    for &ai in &cfg.rpo {
        if absorbed[ai] {
            continue;
        }
        loop {
            if func.blocks[ai].merge.is_some() || func.blocks[ai].term.op != OP_BRANCH {
                break;
            }
            let target_lbl = func.blocks[ai].term.words[1];
            let Some(&bi) = cfg.label_to_idx.get(&target_lbl) else {
                break;
            };
            if bi == ai
                || absorbed[bi]
                || protected.contains(&target_lbl)
                || (protected.contains(&func.blocks[ai].label) && func.blocks[bi].term.op == OP_KILL)
                || cfg.preds[bi].len() != 1
                || !func.blocks[bi].phis.is_empty()
                || !func.blocks[bi].vars.is_empty()
            {
                break;
            }
            // Absorb B into A!
            let b_insts = std::mem::take(&mut func.blocks[bi].insts);
            let b_merge = func.blocks[bi].merge.take();
            let b_term = std::mem::replace(&mut func.blocks[bi].term, Inst::new(OP_UNREACHABLE, &[]));
            func.blocks[ai].insts.extend(b_insts);
            func.blocks[ai].merge = b_merge;
            func.blocks[ai].term = b_term;
            absorbed[bi] = true;
            label_remap.insert(target_lbl, func.blocks[ai].label);
            changed = true;
        }
    }

    if !changed {
        return false;
    }

    // Resolve transitive label_remap (if C -> B -> A, map C -> A)
    let resolve_lbl = |mut lbl: u32| -> u32 {
        while let Some(&next) = label_remap.get(&lbl) {
            if next == lbl {
                break;
            }
            lbl = next;
        }
        lbl
    };

    let mut kept = Vec::with_capacity(func.blocks.len());
    for (idx, b) in func.blocks.drain(..).enumerate() {
        if !absorbed[idx] {
            kept.push(b);
        }
    }
    func.blocks = kept;

    // Update OpPhi predecessor labels in successors of absorbed blocks
    for b in &mut func.blocks {
        for p in &mut b.phis {
            let mut k = 4;
            while k < p.words.len() {
                p.words[k] = resolve_lbl(p.words[k]);
                k += 2;
            }
        }
    }

    true
}

/// Pass 2d: Mark-and-sweep Dead Code Elimination over pure instructions & dead OpPhis.
fn eliminate_dead_code(func: &mut Function) -> bool {
    // Map result_id -> (block_idx, is_phi, inst_idx)
    let mut def_loc: HashMap<u32, (usize, bool, usize)> = HashMap::new();
    let mut worklist: Vec<u32> = Vec::new();
    let mut live_ids: HashSet<u32> = HashSet::new();

    for (bi, b) in func.blocks.iter().enumerate() {
        for (pi, p) in b.phis.iter().enumerate() {
            if let Some(id) = p.result_id() {
                def_loc.insert(id, (bi, true, pi));
            }
        }
        for (ii, inst) in b.insts.iter().enumerate() {
            if let Some(id) = inst.result_id() {
                def_loc.insert(id, (bi, false, ii));
            }
        }
    }

    // Seed from all side-effecting instructions, merges, and terminators
    let enqueue_operands = |inst: &Inst, live_ids: &mut HashSet<u32>, worklist: &mut Vec<u32>| {
        for_each_id_operand(inst, |op| {
            if def_loc.contains_key(&op) && live_ids.insert(op) {
                worklist.push(op);
            }
        });
    };

    for b in &func.blocks {
        for inst in &b.insts {
            if is_side_effecting(inst.op) {
                if let Some(id) = inst.result_id() {
                    live_ids.insert(id);
                }
                enqueue_operands(inst, &mut live_ids, &mut worklist);
            }
        }
        if let Some(m) = &b.merge {
            enqueue_operands(m, &mut live_ids, &mut worklist);
        }
        enqueue_operands(&b.term, &mut live_ids, &mut worklist);
    }

    // Transitively mark operands of live instructions
    while let Some(id) = worklist.pop() {
        if let Some(&(bi, is_phi, idx)) = def_loc.get(&id) {
            let inst = if is_phi {
                &func.blocks[bi].phis[idx]
            } else {
                &func.blocks[bi].insts[idx]
            };
            enqueue_operands(inst, &mut live_ids, &mut worklist);
        }
    }

    // Sweep dead pure instructions and dead phis
    let mut removed = false;
    for b in &mut func.blocks {
        let before_p = b.phis.len();
        b.phis.retain(|p| p.result_id().map_or(true, |id| live_ids.contains(&id)));
        if b.phis.len() != before_p {
            removed = true;
        }
        let before_i = b.insts.len();
        b.insts.retain(|inst| {
            is_side_effecting(inst.op) || inst.result_id().map_or(true, |id| live_ids.contains(&id))
        });
        if b.insts.len() != before_i {
            removed = true;
        }
    }
    removed
}

/// Pass 3: Local CSE for immutable `SC_UNIFORM` / `SC_INPUT` `OpAccessChain` and `OpLoad` within each block.
fn local_uniform_cse(ctx: &ModuleCtx, func: &mut Function) -> bool {
    let mut remap: HashMap<u32, u32> = HashMap::new();
    let mut changed = false;

    #[inline]
    fn resolve(remap: &HashMap<u32, u32>, mut id: u32) -> u32 {
        while let Some(&next) = remap.get(&id) {
            if next == id {
                break;
            }
            id = next;
        }
        id
    }

    // Track which pointer IDs are guaranteed immutable read-only (Uniform UBO Block or Input; never BufferBlock SSBO)
    let mut ro_ptrs: HashSet<u32> = ctx.ro_global_vars.clone();

    for b in &mut func.blocks {
        let mut ac_cache: HashMap<(u32, Vec<u32>), u32> = HashMap::new();
        let mut load_cache: HashMap<(u32, u32), u32> = HashMap::new();

        let old_insts = std::mem::take(&mut b.insts);
        let mut new_insts = Vec::with_capacity(old_insts.len());
        for mut inst in old_insts {
            for_each_id_operand_mut(&mut inst, |op| {
                *op = resolve(&remap, *op);
            });
            if inst.op == OP_ACCESS_CHAIN && inst.words.len() >= 4 {
                let base = inst.words[3];
                if ro_ptrs.contains(&base) {
                    let key = (inst.words[1], inst.words[3..].to_vec());
                    if let Some(&prev) = ac_cache.get(&key) {
                        remap.insert(inst.words[2], prev);
                        changed = true;
                        continue;
                    }
                    let id = inst.words[2];
                    ro_ptrs.insert(id);
                    ac_cache.insert(key, id);
                }
            } else if inst.op == OP_LOAD && inst.words.len() == 4 {
                let ptr = inst.words[3];
                if ro_ptrs.contains(&ptr) {
                    let key = (inst.words[1], ptr);
                    if let Some(&prev) = load_cache.get(&key) {
                        remap.insert(inst.words[2], prev);
                        changed = true;
                        continue;
                    }
                    load_cache.insert(key, inst.words[2]);
                }
            }
            new_insts.push(inst);
        }
        b.insts = new_insts;
        for_each_id_operand_mut(&mut b.term, |op| {
            *op = resolve(&remap, *op);
        });
    }

    if changed {
        for b in &mut func.blocks {
            for p in &mut b.phis {
                let mut k = 3;
                while k < p.words.len() {
                    p.words[k] = resolve(&remap, p.words[k]);
                    k += 2;
                }
            }
            for inst in &mut b.insts {
                for_each_id_operand_mut(inst, |op| {
                    *op = resolve(&remap, *op);
                });
            }
            for_each_id_operand_mut(&mut b.term, |op| {
                *op = resolve(&remap, *op);
            });
        }
    }

    changed
}

/// Pass 4: NVIDIA 610–621 (Turing through Blackwell) compiler bug workaround.
///
/// `nvgpucomp64` recognizes `GLSL.std.450 SAbs(x)` AND `SMax(x, -x)` (which `st-sm86` emits for
/// Ampere `IABS` via `IADD R250, RZ, -x; IMNMX.MAX Rd, x, R250, !PT`) as integer ABS, and
/// miscompiles small-select IABS + IADD/XOR chains (MKW particle shaders #22 & Special Cup
/// `0df786eb`, `1c7a765b`, `943e3d42`, `c74a0d4e`, `bf0e0378`, `c5d3832d`) into an invalid GPU
/// instruction pointer (`VK_ERROR_DEVICE_LOST`).
///
/// Rewriting both `SAbs(x)` and `SMax(x, -x)` to `x * ((x >> 31) | 1)` in 32-bit signed int
/// is bit-exact for all 2^32 integers (including `i32::MIN`) and is never folded into the buggy
/// NVIDIA IABS codegen.
fn rewrite_nv_iabs_patterns(ctx: &mut ModuleCtx, func: &mut Function) -> bool {
    let (Some(glsl_ext), Some(ty_i32)) = (ctx.glsl_ext_id, ctx.ty_i32) else {
        return false;
    };

    let mut bitcast_src: HashMap<u32, u32> = HashMap::new();
    let mut sneg_src: HashMap<u32, u32> = HashMap::new();
    let mut fn_vars: std::collections::HashSet<u32> = std::collections::HashSet::new();
    for b in &func.blocks {
        for v in &b.vars {
            if v.op == OP_VARIABLE && v.words.len() >= 4 && v.words[3] == SC_FUNCTION {
                fn_vars.insert(v.words[2]);
            }
        }
    }
    let mut load_key: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut cur_epoch: u32 = 1;
    for b in &func.blocks {
        let mut var_epoch: HashMap<u32, u32> = HashMap::new();
        cur_epoch += 1;
        let mut blk_epoch = cur_epoch;
        for inst in &b.insts {
            if inst.op == OP_VARIABLE && inst.words.len() >= 4 && inst.words[3] == SC_FUNCTION {
                fn_vars.insert(inst.words[2]);
            } else if inst.op == OP_FUNCTION_CALL {
                // OpFunctionCall invalidates same-block local load equivalence conservatively.
                cur_epoch += 1;
                blk_epoch = cur_epoch;
            } else if inst.op == OP_STORE && inst.words.len() >= 3 && fn_vars.contains(&inst.words[1]) {
                cur_epoch += 1;
                var_epoch.insert(inst.words[1], cur_epoch);
            } else if inst.op == OP_LOAD && inst.words.len() >= 4 && fn_vars.contains(&inst.words[3]) {
                let ve = var_epoch.get(&inst.words[3]).copied().unwrap_or(0);
                load_key.insert(inst.words[2], (inst.words[3], ve.max(blk_epoch)));
            } else if inst.op == OP_BITCAST && inst.words.len() == 4 {
                bitcast_src.insert(inst.words[2], inst.words[3]);
            } else if inst.op == OP_S_NEGATE && inst.words.len() == 4 {
                sneg_src.insert(inst.words[2], inst.words[3]);
            } else if inst.op == OP_I_SUB && inst.words.len() == 5 {
                if ctx.const_32.get(&inst.words[3]).map(|&(_, v)| v) == Some(0) {
                    sneg_src.insert(inst.words[2], inst.words[4]);
                }
            }
        }
    }

    let strip_bitcast = |mut id: u32| -> u32 {
        for _ in 0..8 {
            if let Some(&src) = bitcast_src.get(&id) {
                if src == id {
                    break;
                }
                id = src;
            } else {
                break;
            }
        }
        id
    };

    let same_val = |a: u32, b: u32| -> bool {
        if a == b {
            return true;
        }
        match (load_key.get(&a), load_key.get(&b)) {
            (Some(ka), Some(kb)) => ka == kb,
            _ => false,
        }
    };

    let is_neg_of = |neg_cand: u32, pos_cand: u32| -> bool {
        let neg_raw = strip_bitcast(neg_cand);
        let pos_raw = strip_bitcast(pos_cand);
        if let Some(&orig) = sneg_src.get(&neg_raw) {
            same_val(strip_bitcast(orig), pos_raw)
        } else {
            false
        }
    };

    let mut changed = false;
    let mut c31_id: Option<u32> = None;
    let mut c1_id: Option<u32> = None;

    for b in &mut func.blocks {
        let mut any_in_block = false;
        for inst in &b.insts {
            if inst.op == OP_EXT_INST
                && inst.words.len() >= 6
                && inst.words[1] == ty_i32
                && inst.words[3] == glsl_ext
                && ((inst.words[4] == GLSL_S_ABS && inst.words.len() == 6)
                    || (inst.words[4] == GLSL_S_MAX
                        && inst.words.len() == 7
                        && (is_neg_of(inst.words[6], inst.words[5])
                            || is_neg_of(inst.words[5], inst.words[6]))))
            {
                any_in_block = true;
                break;
            }
        }
        if !any_in_block {
            continue;
        }

        let c31 = *c31_id.get_or_insert_with(|| ctx.get_const_32(ty_i32, 31));
        let c1 = *c1_id.get_or_insert_with(|| ctx.get_const_32(ty_i32, 1));

        let old_insts = std::mem::take(&mut b.insts);
        let mut new_insts = Vec::with_capacity(old_insts.len() + 8);
        for inst in old_insts {
            let abs_arg = if inst.op == OP_EXT_INST
                && inst.words.len() >= 6
                && inst.words[1] == ty_i32
                && inst.words[3] == glsl_ext
            {
                if inst.words[4] == GLSL_S_ABS && inst.words.len() == 6 {
                    Some(inst.words[5])
                } else if inst.words[4] == GLSL_S_MAX && inst.words.len() == 7 {
                    let (a, b_arg) = (inst.words[5], inst.words[6]);
                    if is_neg_of(b_arg, a) {
                        Some(a)
                    } else if is_neg_of(a, b_arg) {
                        Some(b_arg)
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };

            if let Some(x_i32) = abs_arg {
                let res_id = inst.words[2];
                let sgn_id = ctx.alloc_id();
                let mul_sgn_id = ctx.alloc_id();
                new_insts.push(Inst::new(OP_SHIFT_RIGHT_ARITHMETIC, &[ty_i32, sgn_id, x_i32, c31]));
                new_insts.push(Inst::new(OP_BITWISE_OR, &[ty_i32, mul_sgn_id, sgn_id, c1]));
                new_insts.push(Inst::new(OP_I_MUL, &[ty_i32, res_id, x_i32, mul_sgn_id]));
                changed = true;
            } else {
                new_insts.push(inst);
            }
        }
        b.insts = new_insts;
    }

    changed
}

/// Pass 5: Split `OpKill` out of any `OpSelectionMerge`/`OpLoopMerge` merge or continue target block
/// into an immediate single-instruction successor block (`OpBranch %kill_lbl` -> `%kill_lbl: OpKill`).
/// Prevents NVIDIA `nvoglv64.dll` access violations (`0xc0000005`) during Graphics Pipeline Library
/// compilation (`vkCreateGraphicsPipelines`) on fragment shaders with discard inside structured loops.
fn split_merge_block_kill(ctx: &mut ModuleCtx, func: &mut Function) {
    let mut protected: HashSet<u32> = HashSet::new();
    for b in &func.blocks {
        if let Some(m) = b.merge_label() {
            protected.insert(m);
        }
        if let Some(c) = b.continue_label() {
            protected.insert(c);
        }
    }
    if protected.is_empty() {
        return;
    }
    let needs_split = func
        .blocks
        .iter()
        .any(|b| protected.contains(&b.label) && b.term.op == OP_KILL);
    if !needs_split {
        return;
    }
    let old_blocks = std::mem::take(&mut func.blocks);
    let mut new_blocks = Vec::with_capacity(old_blocks.len() + 4);
    for mut b in old_blocks {
        if protected.contains(&b.label) && b.term.op == OP_KILL {
            let kill_lbl = ctx.alloc_id();
            b.term = Inst::new(OP_BRANCH, &[kill_lbl]);
            new_blocks.push(b);
            new_blocks.push(Block {
                label: kill_lbl,
                phis: Vec::new(),
                vars: Vec::new(),
                insts: Vec::new(),
                merge: None,
                term: Inst::new(OP_KILL, &[]),
            });
        } else {
            new_blocks.push(b);
        }
    }
    func.blocks = new_blocks;
}

//! Zero-dependency Vulkan 1.3 SPIR-V binary word builder with automatic section ordering and type/constant deduplication.

use std::collections::{BTreeSet, HashMap};

pub const SPIRV_MAGIC: u32 = 0x0723_0203;
pub const SPIRV_VERSION_1_3: u32 = 0x0001_0300;
pub const SPIRV_VERSION_1_4: u32 = 0x0001_0400;
pub const SPIRV_VERSION_1_5: u32 = 0x0001_0500;
pub const GENERATOR_MAGIC: u32 = 0;

// SPIR-V Opcodes
pub const OP_NOP: u16 = 0;
pub const OP_UNDEF: u16 = 1;
pub const OP_NAME: u16 = 5;
pub const OP_MEMBER_NAME: u16 = 6;
pub const OP_EXTENSION: u16 = 10;
pub const OP_EXT_INST_IMPORT: u16 = 11;
pub const OP_EXT_INST: u16 = 12;
pub const OP_MEMORY_MODEL: u16 = 14;
pub const OP_ENTRY_POINT: u16 = 15;
pub const OP_EXECUTION_MODE: u16 = 16;
pub const OP_CAPABILITY: u16 = 17;
pub const OP_TYPE_VOID: u16 = 19;
pub const OP_TYPE_BOOL: u16 = 20;
pub const OP_TYPE_INT: u16 = 21;
pub const OP_TYPE_FLOAT: u16 = 22;
pub const OP_TYPE_VECTOR: u16 = 23;
pub const OP_TYPE_IMAGE: u16 = 25;
pub const OP_TYPE_SAMPLER: u16 = 26;
pub const OP_TYPE_SAMPLED_IMAGE: u16 = 27;
pub const OP_TYPE_ARRAY: u16 = 28;
pub const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
pub const OP_TYPE_STRUCT: u16 = 30;
pub const OP_TYPE_POINTER: u16 = 32;
pub const OP_TYPE_FUNCTION: u16 = 33;
pub const OP_CONSTANT_TRUE: u16 = 41;
pub const OP_CONSTANT_FALSE: u16 = 42;
pub const OP_CONSTANT: u16 = 43;
pub const OP_CONSTANT_COMPOSITE: u16 = 44;
pub const OP_CONSTANT_NULL: u16 = 46;
pub const OP_SPEC_CONSTANT: u16 = 50;
pub const OP_FUNCTION: u16 = 54;
pub const OP_FUNCTION_PARAMETER: u16 = 55;
pub const OP_FUNCTION_END: u16 = 56;
pub const OP_FUNCTION_CALL: u16 = 57;
pub const OP_VARIABLE: u16 = 59;
pub const OP_LOAD: u16 = 61;
pub const OP_STORE: u16 = 62;
pub const OP_ACCESS_CHAIN: u16 = 65;
pub const OP_DECORATE: u16 = 71;
pub const OP_MEMBER_DECORATE: u16 = 72;
pub const OP_VECTOR_EXTRACT_DYNAMIC: u16 = 77;
pub const OP_VECTOR_INSERT_DYNAMIC: u16 = 78;
pub const OP_VECTOR_SHUFFLE: u16 = 79;
pub const OP_COMPOSITE_CONSTRUCT: u16 = 80;
pub const OP_COMPOSITE_EXTRACT: u16 = 81;
pub const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
pub const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
pub const OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 89;
pub const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
pub const OP_IMAGE_FETCH: u16 = 95;
pub const OP_IMAGE_GATHER: u16 = 96;
pub const OP_IMAGE_DREF_GATHER: u16 = 97;
pub const OP_IMAGE_READ: u16 = 98;
pub const OP_IMAGE_WRITE: u16 = 99;
pub const OP_IMAGE: u16 = 100;
pub const OP_IMAGE_QUERY_SIZE_LOD: u16 = 103;
pub const OP_IMAGE_QUERY_SIZE: u16 = 104;
pub const OP_IMAGE_QUERY_LOD: u16 = 105;
pub const OP_IMAGE_QUERY_LEVELS: u16 = 106;
pub const OP_IMAGE_QUERY_SAMPLES: u16 = 107;
pub const OP_CONVERT_F_TO_U: u16 = 109;
pub const OP_CONVERT_F_TO_S: u16 = 110;
pub const OP_CONVERT_S_TO_F: u16 = 111;
pub const OP_CONVERT_U_TO_F: u16 = 112;
pub const OP_F_CONVERT: u16 = 115;
pub const OP_BITCAST: u16 = 124;
pub const OP_S_NEGATE: u16 = 126;
pub const OP_F_NEGATE: u16 = 127;
pub const OP_I_ADD: u16 = 128;
pub const OP_F_ADD: u16 = 129;
pub const OP_I_SUB: u16 = 130;
pub const OP_F_SUB: u16 = 131;
pub const OP_I_MUL: u16 = 132;
pub const OP_F_MUL: u16 = 133;
pub const OP_F_DIV: u16 = 136;
pub const OP_DOT: u16 = 148;
pub const OP_I_MUL_EXTENDED: u16 = 151; // SMulExtended = 152, UMulExtended = 151
pub const OP_S_MUL_EXTENDED: u16 = 152;
pub const OP_IS_NAN: u16 = 156;
pub const OP_LOGICAL_NOT_EQUAL: u16 = 165;
pub const OP_LOGICAL_OR: u16 = 166;
pub const OP_LOGICAL_AND: u16 = 167;
pub const OP_LOGICAL_NOT: u16 = 168;
pub const OP_SELECT: u16 = 169;
pub const OP_I_EQUAL: u16 = 170;
pub const OP_I_NOT_EQUAL: u16 = 171;
pub const OP_U_GREATER_THAN: u16 = 172;
pub const OP_S_GREATER_THAN: u16 = 173;
pub const OP_U_GREATER_THAN_EQUAL: u16 = 174;
pub const OP_S_GREATER_THAN_EQUAL: u16 = 175;
pub const OP_U_LESS_THAN: u16 = 176;
pub const OP_S_LESS_THAN: u16 = 177;
pub const OP_U_LESS_THAN_EQUAL: u16 = 178;
pub const OP_S_LESS_THAN_EQUAL: u16 = 179;
pub const OP_F_ORD_EQUAL: u16 = 180;
pub const OP_F_UNORD_EQUAL: u16 = 181;
pub const OP_F_ORD_NOT_EQUAL: u16 = 182;
pub const OP_F_UNORD_NOT_EQUAL: u16 = 183;
pub const OP_F_ORD_LESS_THAN: u16 = 184;
pub const OP_F_UNORD_LESS_THAN: u16 = 185;
pub const OP_F_ORD_GREATER_THAN: u16 = 186;
pub const OP_F_UNORD_GREATER_THAN: u16 = 187;
pub const OP_F_ORD_LESS_THAN_EQUAL: u16 = 188;
pub const OP_F_UNORD_LESS_THAN_EQUAL: u16 = 189;
pub const OP_F_ORD_GREATER_THAN_EQUAL: u16 = 190;
pub const OP_F_UNORD_GREATER_THAN_EQUAL: u16 = 191;
pub const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
pub const OP_SHIFT_RIGHT_ARITHMETIC: u16 = 195;
pub const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
pub const OP_BITWISE_OR: u16 = 197;
pub const OP_BITWISE_XOR: u16 = 198;
pub const OP_BITWISE_AND: u16 = 199;
pub const OP_NOT: u16 = 200;
pub const OP_BITFIELD_INSERT: u16 = 201;
pub const OP_BITFIELD_S_EXTRACT: u16 = 202;
pub const OP_BITFIELD_U_EXTRACT: u16 = 203;
pub const OP_BIT_REVERSE: u16 = 204;
pub const OP_BIT_COUNT: u16 = 205;
pub const OP_DPDX: u16 = 207;
pub const OP_DPDY: u16 = 208;
pub const OP_EMIT_VERTEX: u16 = 218;
pub const OP_END_PRIMITIVE: u16 = 219;
pub const OP_CONTROL_BARRIER: u16 = 224;
pub const OP_MEMORY_BARRIER: u16 = 225;
pub const OP_ATOMIC_EXCHANGE: u16 = 229;
pub const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
pub const OP_ATOMIC_I_ADD: u16 = 234;
pub const OP_ATOMIC_S_MIN: u16 = 236;
pub const OP_ATOMIC_U_MIN: u16 = 237;
pub const OP_ATOMIC_S_MAX: u16 = 238;
pub const OP_ATOMIC_U_MAX: u16 = 239;
pub const OP_ATOMIC_AND: u16 = 240;
pub const OP_ATOMIC_OR: u16 = 241;
pub const OP_ATOMIC_XOR: u16 = 242;
pub const OP_PHI: u16 = 245;
pub const OP_LOOP_MERGE: u16 = 246;
pub const OP_SELECTION_MERGE: u16 = 247;
pub const OP_LABEL: u16 = 248;
pub const OP_BRANCH: u16 = 249;
pub const OP_BRANCH_CONDITIONAL: u16 = 250;
pub const OP_SWITCH: u16 = 251;
pub const OP_KILL: u16 = 252;
pub const OP_RETURN: u16 = 253;
pub const OP_RETURN_VALUE: u16 = 254;
pub const OP_UNREACHABLE: u16 = 255;
pub const OP_ARRAY_LENGTH: u16 = 68;
pub const OP_IMAGE_TEXEL_POINTER: u16 = 60;
pub const OP_GROUP_NON_UNIFORM_ALL: u16 = 334;
pub const OP_GROUP_NON_UNIFORM_ANY: u16 = 335;
pub const OP_GROUP_NON_UNIFORM_ALL_EQUAL: u16 = 336;
pub const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
pub const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
pub const OP_GROUP_NON_UNIFORM_SHUFFLE_XOR: u16 = 346;
pub const OP_GROUP_NON_UNIFORM_SHUFFLE_UP: u16 = 347;
pub const OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN: u16 = 348;
pub const OP_GROUP_NON_UNIFORM_I_ADD: u16 = 349;
pub const OP_GROUP_NON_UNIFORM_S_MIN: u16 = 353;
pub const OP_GROUP_NON_UNIFORM_U_MIN: u16 = 354;
pub const OP_GROUP_NON_UNIFORM_S_MAX: u16 = 356;
pub const OP_GROUP_NON_UNIFORM_U_MAX: u16 = 357;
pub const OP_GROUP_NON_UNIFORM_BITWISE_AND: u16 = 359;
pub const OP_GROUP_NON_UNIFORM_BITWISE_OR: u16 = 360;
pub const OP_GROUP_NON_UNIFORM_BITWISE_XOR: u16 = 361;
pub const OP_EMIT_MESH_TASKS_EXT: u16 = 5294;
pub const OP_SET_MESH_OUTPUTS_EXT: u16 = 5295;
pub const OP_DEMOTE_TO_HELPER_INVOCATION: u16 = 5380;

// Capabilities
pub const CAP_SHADER: u32 = 1;
pub const CAP_GEOMETRY: u32 = 2;
pub const CAP_FLOAT64: u32 = 10;
pub const CAP_CLIP_DISTANCE: u32 = 32;
pub const CAP_CULL_DISTANCE: u32 = 33;
pub const CAP_DRAW_PARAMETERS: u32 = 4427;
pub const CAP_IMAGE_GATHER_EXTENDED: u32 = 25;
pub const CAP_SAMPLE_RATE_SHADING: u32 = 35;
pub const CAP_SAMPLED_1D: u32 = 43;
pub const CAP_IMAGE_1D: u32 = 44;
pub const CAP_SAMPLED_CUBE_ARRAY: u32 = 45;
pub const CAP_SAMPLED_BUFFER: u32 = 46;
pub const CAP_IMAGE_BUFFER: u32 = 47;
pub const CAP_IMAGE_QUERY: u32 = 50;
pub const CAP_DERIVATIVE_CONTROL: u32 = 51;
pub const CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT: u32 = 55;
pub const CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT: u32 = 56;
pub const CAP_MULTI_VIEWPORT: u32 = 57;
pub const CAP_GROUP_NON_UNIFORM: u32 = 61;
pub const CAP_GROUP_NON_UNIFORM_VOTE: u32 = 62;
pub const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
pub const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
pub const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
pub const CAP_GROUP_NON_UNIFORM_SHUFFLE_RELATIVE: u32 = 66;
pub const CAP_GROUP_NON_UNIFORM_CLUSTERED: u32 = 67;
pub const CAP_SHADER_LAYER: u32 = 69;
pub const CAP_SHADER_VIEWPORT_INDEX: u32 = 70;
pub const CAP_SHADER_VIEWPORT_INDEX_LAYER_EXT: u32 = 5254;
pub const CAP_MESH_SHADING_EXT: u32 = 5283;
pub const CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES: u32 = 5347;
pub const CAP_DEMOTE_TO_HELPER_INVOCATION: u32 = 5379;

// Addressing Models
pub const ADDR_MODEL_LOGICAL: u32 = 0;
pub const ADDR_MODEL_PHYSICAL_STORAGE_BUFFER_64: u32 = 5348;

// Memory Access Operands
pub const MEM_ACCESS_ALIGNED: u32 = 0x2;
pub const CAP_GEOMETRY_POINT_SIZE: u32 = 24;

// Execution Models
pub const EXEC_MODEL_VERTEX: u32 = 0;
pub const EXEC_MODEL_GEOMETRY: u32 = 3;
pub const EXEC_MODEL_FRAGMENT: u32 = 4;
pub const EXEC_MODEL_GL_COMPUTE: u32 = 5;
pub const EXEC_MODEL_TASK_EXT: u32 = 5364;
pub const EXEC_MODEL_MESH_EXT: u32 = 5365;

// Execution Modes
pub const EXEC_MODE_INVOCATIONS: u32 = 0;
pub const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
pub const EXEC_MODE_EARLY_FRAGMENT_TESTS: u32 = 9;
pub const EXEC_MODE_DEPTH_REPLACING: u32 = 12;
pub const EXEC_MODE_LOCAL_SIZE: u32 = 17;
pub const EXEC_MODE_INPUT_POINTS: u32 = 19;
pub const EXEC_MODE_INPUT_LINES: u32 = 20;
pub const EXEC_MODE_INPUT_LINES_ADJACENCY: u32 = 21;
pub const EXEC_MODE_TRIANGLES: u32 = 22;
pub const EXEC_MODE_INPUT_TRIANGLES_ADJACENCY: u32 = 23;
pub const EXEC_MODE_OUTPUT_VERTICES: u32 = 26;
pub const EXEC_MODE_OUTPUT_POINTS: u32 = 27;
pub const EXEC_MODE_OUTPUT_LINE_STRIP: u32 = 28;
pub const EXEC_MODE_OUTPUT_TRIANGLE_STRIP: u32 = 29;
pub const EXEC_MODE_OUTPUT_PRIMITIVES_EXT: u32 = 5270;
pub const EXEC_MODE_OUTPUT_TRIANGLES_EXT: u32 = 5298;

// Storage Classes
pub const SC_UNIFORM_CONSTANT: u32 = 0;
pub const SC_INPUT: u32 = 1;
pub const SC_UNIFORM: u32 = 2;
pub const SC_OUTPUT: u32 = 3;
pub const SC_WORKGROUP: u32 = 4;
pub const SC_PRIVATE: u32 = 6;
pub const SC_FUNCTION: u32 = 7;
pub const SC_PUSH_CONSTANT: u32 = 9;
pub const SC_IMAGE: u32 = 11;
pub const SC_STORAGE_BUFFER: u32 = 12;
pub const SC_PHYSICAL_STORAGE_BUFFER: u32 = 5349;
pub const SC_TASK_PAYLOAD_WORKGROUP_EXT: u32 = 5402;

// Decorations
pub const DEC_SPEC_ID: u32 = 1;
pub const DEC_BLOCK: u32 = 2;
pub const DEC_BUFFER_BLOCK: u32 = 3;
pub const DEC_ARRAY_STRIDE: u32 = 6;
pub const DEC_BUILTIN: u32 = 11;
pub const DEC_NOPERSPECTIVE: u32 = 13;
pub const DEC_FLAT: u32 = 14;
pub const DEC_INVARIANT: u32 = 18;
pub const DEC_COHERENT: u32 = 23;
pub const DEC_NON_WRITABLE: u32 = 24;
pub const DEC_LOCATION: u32 = 30;
pub const DEC_BINDING: u32 = 33;
pub const DEC_DESCRIPTOR_SET: u32 = 34;
pub const DEC_OFFSET: u32 = 35;
pub const DEC_NO_CONTRACTION: u32 = 42;

// BuiltIns
pub const BUILTIN_POSITION: u32 = 0;
pub const BUILTIN_POINT_SIZE: u32 = 1;
pub const BUILTIN_CLIP_DISTANCE: u32 = 3;
pub const BUILTIN_CULL_DISTANCE: u32 = 4;
pub const BUILTIN_PRIMITIVE_ID: u32 = 7;
pub const BUILTIN_INVOCATION_ID: u32 = 8;
pub const BUILTIN_LAYER: u32 = 9;
pub const BUILTIN_VIEWPORT_INDEX: u32 = 10;
pub const BUILTIN_FRAG_COORD: u32 = 15;
pub const BUILTIN_POINT_COORD: u32 = 16;
pub const BUILTIN_FRONT_FACING: u32 = 17;
pub const BUILTIN_SAMPLE_MASK: u32 = 20;
pub const BUILTIN_FRAG_DEPTH: u32 = 22;
pub const BUILTIN_WORKGROUP_ID: u32 = 26;
pub const BUILTIN_LOCAL_INVOCATION_ID: u32 = 27;
pub const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;
pub const BUILTIN_LOCAL_INVOCATION_INDEX: u32 = 29;
pub const BUILTIN_PRIMITIVE_TRIANGLE_INDICES_EXT: u32 = 5296;
pub const BUILTIN_VERTEX_INDEX: u32 = 42;
pub const BUILTIN_INSTANCE_INDEX: u32 = 43;
pub const BUILTIN_BASE_VERTEX: u32 = 4424;
pub const BUILTIN_BASE_INSTANCE: u32 = 4425;
pub const BUILTIN_DRAW_INDEX: u32 = 4426;
pub const BUILTIN_SUBGROUP_SIZE: u32 = 36;
pub const BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;
pub const BUILTIN_SUBGROUP_EQ_MASK: u32 = 4416;
pub const BUILTIN_SUBGROUP_GE_MASK: u32 = 4417;
pub const BUILTIN_SUBGROUP_GT_MASK: u32 = 4418;
pub const BUILTIN_SUBGROUP_LE_MASK: u32 = 4419;
pub const BUILTIN_SUBGROUP_LT_MASK: u32 = 4420;

// Dims
pub const DIM_1D: u32 = 0;
pub const DIM_2D: u32 = 1;
pub const DIM_3D: u32 = 2;
pub const DIM_CUBE: u32 = 3;
pub const DIM_BUFFER: u32 = 5;

// Image Operands
pub const IMG_OP_BIAS: u32 = 0x01;
pub const IMG_OP_LOD: u32 = 0x02;
pub const IMG_OP_GRAD: u32 = 0x04;
pub const IMG_OP_CONST_OFFSET: u32 = 0x08;
pub const IMG_OP_OFFSET: u32 = 0x10;
pub const IMG_OP_SAMPLE: u32 = 0x40;

// GLSL.std.450 opcodes
pub const GLSL_ROUND_EVEN: u32 = 2;
pub const GLSL_TRUNC: u32 = 3;
pub const GLSL_F_ABS: u32 = 4;
pub const GLSL_S_ABS: u32 = 5;
pub const GLSL_FLOOR: u32 = 8;
pub const GLSL_CEIL: u32 = 9;
pub const GLSL_SIN: u32 = 13;
pub const GLSL_COS: u32 = 14;
pub const GLSL_EXP2: u32 = 29;
pub const GLSL_LOG2: u32 = 30;
pub const GLSL_SQRT: u32 = 31;
pub const GLSL_INV_SQRT: u32 = 32;
pub const GLSL_F_MIN: u32 = 37;
pub const GLSL_U_MIN: u32 = 38;
pub const GLSL_S_MIN: u32 = 39;
pub const GLSL_F_MAX: u32 = 40;
pub const GLSL_U_MAX: u32 = 41;
pub const GLSL_S_MAX: u32 = 42;
pub const GLSL_F_CLAMP: u32 = 43;
pub const GLSL_U_CLAMP: u32 = 44;
pub const GLSL_S_CLAMP: u32 = 45;
pub const GLSL_FMA: u32 = 50;
pub const GLSL_PACK_HALF_2X16: u32 = 58;
pub const GLSL_PACK_DOUBLE_2X32: u32 = 59;
pub const GLSL_UNPACK_HALF_2X16: u32 = 62;
pub const GLSL_UNPACK_DOUBLE_2X32: u32 = 65;
pub const GLSL_FIND_S_MSB: u32 = 74;
pub const GLSL_FIND_U_MSB: u32 = 75;
pub const GLSL_N_MIN: u32 = 79;
pub const GLSL_N_MAX: u32 = 80;
pub const GLSL_N_CLAMP: u32 = 81;

// Scopes & Memory Semantics
pub const SCOPE_DEVICE: u32 = 1;
pub const SCOPE_WORKGROUP: u32 = 2;
pub const SCOPE_SUBGROUP: u32 = 3;
pub const SEM_NONE: u32 = 0;
pub const SEM_ACQ_REL: u32 = 0x8;
pub const SEM_UNIFORM: u32 = 0x40;
pub const SEM_WORKGROUP: u32 = 0x100;
pub const SEM_IMAGE: u32 = 0x800;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum TypeKey {
    Void,
    Bool,
    Int(u32, u32),
    Float(u32),
    Vec(u32, u32),
    Array(u32, u32),
    ArrayStrided(u32, u32, u32),
    RuntimeArray(u32),
    Pointer(u32, u32),
    Func(u32, Vec<u32>),
    Image(u32, u32, u32, u32, u32, u32, u32),
    SampledImage(u32),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum ConstKey {
    Bool(bool),
    U32(u32, u32), // (type_id, raw_bits)
    Composite(u32, Vec<u32>),
    Null(u32),
}

pub struct SpirvBuilder {
    version: u32,
    addressing_model: u32,
    next_id: u32,
    caps: BTreeSet<u32>,
    exts: BTreeSet<String>,
    pub glsl_ext: u32,
    entry_points: Vec<u32>,
    exec_modes: Vec<u32>,
    names: Vec<u32>,
    decorations: Vec<u32>,
    types_consts: Vec<u32>,
    finished_funcs: Vec<u32>,
    func_header: Vec<u32>,
    func_vars: Vec<u32>,
    func_body: Vec<u32>,
    type_cache: HashMap<TypeKey, u32>,
    const_cache: HashMap<ConstKey, u32>,
    array_stride_decorated: BTreeSet<u32>,
}

impl SpirvBuilder {
    pub fn new() -> Self {
        let mut b = Self {
            version: SPIRV_VERSION_1_3,
            addressing_model: ADDR_MODEL_LOGICAL,
            next_id: 1,
            caps: BTreeSet::new(),
            exts: BTreeSet::new(),
            glsl_ext: 0,
            entry_points: Vec::new(),
            exec_modes: Vec::new(),
            names: Vec::new(),
            decorations: Vec::new(),
            types_consts: Vec::new(),
            finished_funcs: Vec::new(),
            func_header: Vec::new(),
            func_vars: Vec::new(),
            func_body: Vec::new(),
            type_cache: HashMap::new(),
            const_cache: HashMap::new(),
            array_stride_decorated: BTreeSet::new(),
        };
        b.cap(CAP_SHADER);
        b.glsl_ext = b.alloc_id();
        b
    }

    pub fn set_version(&mut self, version: u32) {
        self.version = version;
    }

    pub fn set_addressing_model(&mut self, addressing_model: u32) {
        self.addressing_model = addressing_model;
    }

    #[inline]
    pub fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    pub fn cap(&mut self, c: u32) {
        self.caps.insert(c);
    }

    pub fn ext(&mut self, name: &str) {
        self.exts.insert(name.to_string());
    }

    #[inline]
    fn push_inst(buf: &mut Vec<u32>, op: u16, words: &[u32]) {
        let count = (words.len() + 1) as u32;
        buf.push((count << 16) | (op as u32));
        buf.extend_from_slice(words);
    }

    fn encode_str(s: &str) -> Vec<u32> {
        let bytes = s.as_bytes();
        let mut out = Vec::with_capacity((bytes.len() + 4) / 4);
        let mut i = 0;
        while i < bytes.len() {
            let b0 = bytes[i] as u32;
            let b1 = if i + 1 < bytes.len() { bytes[i + 1] as u32 } else { 0 };
            let b2 = if i + 2 < bytes.len() { bytes[i + 2] as u32 } else { 0 };
            let b3 = if i + 3 < bytes.len() { bytes[i + 3] as u32 } else { 0 };
            out.push(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
            i += 4;
        }
        if bytes.len() % 4 == 0 {
            out.push(0);
        }
        out
    }

    pub fn entry_point(&mut self, model: u32, func_id: u32, name: &str, interfaces: &[u32]) {
        let mut w = Vec::with_capacity(4 + interfaces.len());
        w.push(model);
        w.push(func_id);
        w.extend(Self::encode_str(name));
        w.extend_from_slice(interfaces);
        Self::push_inst(&mut self.entry_points, OP_ENTRY_POINT, &w);
    }

    pub fn exec_mode(&mut self, func_id: u32, mode: u32, literals: &[u32]) {
        let mut w = Vec::with_capacity(2 + literals.len());
        w.push(func_id);
        w.push(mode);
        w.extend_from_slice(literals);
        Self::push_inst(&mut self.exec_modes, OP_EXECUTION_MODE, &w);
    }

    pub fn name(&mut self, id: u32, name: &str) {
        let mut w = vec![id];
        w.extend(Self::encode_str(name));
        Self::push_inst(&mut self.names, OP_NAME, &w);
    }

    pub fn member_name(&mut self, struct_id: u32, member: u32, name: &str) {
        let mut w = vec![struct_id, member];
        w.extend(Self::encode_str(name));
        Self::push_inst(&mut self.names, OP_MEMBER_NAME, &w);
    }

    pub fn decorate(&mut self, target: u32, dec: u32, literals: &[u32]) {
        let mut w = Vec::with_capacity(2 + literals.len());
        w.push(target);
        w.push(dec);
        w.extend_from_slice(literals);
        Self::push_inst(&mut self.decorations, OP_DECORATE, &w);
    }

    pub fn member_decorate(&mut self, struct_id: u32, member: u32, dec: u32, literals: &[u32]) {
        let mut w = Vec::with_capacity(3 + literals.len());
        w.push(struct_id);
        w.push(member);
        w.push(dec);
        w.extend_from_slice(literals);
        Self::push_inst(&mut self.decorations, OP_MEMBER_DECORATE, &w);
    }

    pub fn decorate_array_stride_once(&mut self, arr_ty: u32, stride: u32) {
        if self.array_stride_decorated.insert(arr_ty) {
            self.decorate(arr_ty, DEC_ARRAY_STRIDE, &[stride]);
        }
    }

    // ---- Types ----

    pub fn ty_void(&mut self) -> u32 {
        if let Some(&id) = self.type_cache.get(&TypeKey::Void) {
            return id;
        }
        let id = self.alloc_id();
        Self::push_inst(&mut self.types_consts, OP_TYPE_VOID, &[id]);
        self.type_cache.insert(TypeKey::Void, id);
        id
    }

    pub fn ty_bool(&mut self) -> u32 {
        if let Some(&id) = self.type_cache.get(&TypeKey::Bool) {
            return id;
        }
        let id = self.alloc_id();
        Self::push_inst(&mut self.types_consts, OP_TYPE_BOOL, &[id]);
        self.type_cache.insert(TypeKey::Bool, id);
        id
    }

    pub fn ty_int(&mut self, width: u32, signed: u32) -> u32 {
        let k = TypeKey::Int(width, signed);
        if let Some(&id) = self.type_cache.get(&k) {
            return id;
        }
        let id = self.alloc_id();
        Self::push_inst(&mut self.types_consts, OP_TYPE_INT, &[id, width, signed]);
        self.type_cache.insert(k, id);
        id
    }

    pub fn ty_u32(&mut self) -> u32 {
        self.ty_int(32, 0)
    }

    pub fn ty_i32(&mut self) -> u32 {
        self.ty_int(32, 1)
    }

    pub fn ty_f32(&mut self) -> u32 {
        self.ty_float(32)
    }

    pub fn ty_f64(&mut self) -> u32 {
        self.cap(CAP_FLOAT64);
        self.ty_float(64)
    }

    pub fn ty_float(&mut self, width: u32) -> u32 {
        let k = TypeKey::Float(width);
        if let Some(&id) = self.type_cache.get(&k) {
            return id;
        }
        let id = self.alloc_id();
        Self::push_inst(&mut self.types_consts, OP_TYPE_FLOAT, &[id, width]);
        self.type_cache.insert(k, id);
        id
    }

    pub fn ty_vec(&mut self, elem: u32, count: u32) -> u32 {
        let k = TypeKey::Vec(elem, count);
        if let Some(&id) = self.type_cache.get(&k) {
            return id;
        }
        let id = self.alloc_id();
        Self::push_inst(&mut self.types_consts, OP_TYPE_VECTOR, &[id, elem, count]);
        self.type_cache.insert(k, id);
        id
    }

    pub fn ty_array(&mut self, elem: u32, len_const_id: u32) -> u32 {
        let k = TypeKey::Array(elem, len_const_id);
        if let Some(&id) = self.type_cache.get(&k) {
            return id;
        }
        let id = self.alloc_id();
        Self::push_inst(&mut self.types_consts, OP_TYPE_ARRAY, &[id, elem, len_const_id]);
        self.type_cache.insert(k, id);
        id
    }

    pub fn ty_array_strided(&mut self, elem: u32, len_const_id: u32, stride: u32) -> u32 {
        let k = TypeKey::ArrayStrided(elem, len_const_id, stride);
        if let Some(&id) = self.type_cache.get(&k) {
            return id;
        }
        let id = self.alloc_id();
        Self::push_inst(&mut self.types_consts, OP_TYPE_ARRAY, &[id, elem, len_const_id]);
        self.decorate(id, DEC_ARRAY_STRIDE, &[stride]);
        self.type_cache.insert(k, id);
        id
    }

    pub fn ty_runtime_array(&mut self, elem: u32) -> u32 {
        let k = TypeKey::RuntimeArray(elem);
        if let Some(&id) = self.type_cache.get(&k) {
            return id;
        }
        let id = self.alloc_id();
        Self::push_inst(&mut self.types_consts, OP_TYPE_RUNTIME_ARRAY, &[id, elem]);
        self.type_cache.insert(k, id);
        id
    }

    pub fn ty_struct(&mut self, members: &[u32]) -> u32 {
        let id = self.alloc_id();
        let mut w = Vec::with_capacity(1 + members.len());
        w.push(id);
        w.extend_from_slice(members);
        Self::push_inst(&mut self.types_consts, OP_TYPE_STRUCT, &w);
        id
    }

    pub fn ty_ptr(&mut self, sc: u32, pointee: u32) -> u32 {
        let k = TypeKey::Pointer(sc, pointee);
        if let Some(&id) = self.type_cache.get(&k) {
            return id;
        }
        let id = self.alloc_id();
        Self::push_inst(&mut self.types_consts, OP_TYPE_POINTER, &[id, sc, pointee]);
        self.type_cache.insert(k, id);
        id
    }

    pub fn ty_func(&mut self, ret: u32, params: &[u32]) -> u32 {
        let k = TypeKey::Func(ret, params.to_vec());
        if let Some(&id) = self.type_cache.get(&k) {
            return id;
        }
        let id = self.alloc_id();
        let mut w = Vec::with_capacity(2 + params.len());
        w.push(id);
        w.push(ret);
        w.extend_from_slice(params);
        Self::push_inst(&mut self.types_consts, OP_TYPE_FUNCTION, &w);
        self.type_cache.insert(k, id);
        id
    }

    pub fn ty_image(
        &mut self,
        sampled_ty: u32,
        dim: u32,
        depth: u32,
        arrayed: u32,
        ms: u32,
        sampled: u32,
        format: u32,
    ) -> u32 {
        let k = TypeKey::Image(sampled_ty, dim, depth, arrayed, ms, sampled, format);
        if let Some(&id) = self.type_cache.get(&k) {
            return id;
        }
        let id = self.alloc_id();
        Self::push_inst(
            &mut self.types_consts,
            OP_TYPE_IMAGE,
            &[id, sampled_ty, dim, depth, arrayed, ms, sampled, format],
        );
        self.type_cache.insert(k, id);
        id
    }

    pub fn ty_sampled_image(&mut self, img_ty: u32) -> u32 {
        let k = TypeKey::SampledImage(img_ty);
        if let Some(&id) = self.type_cache.get(&k) {
            return id;
        }
        let id = self.alloc_id();
        Self::push_inst(&mut self.types_consts, OP_TYPE_SAMPLED_IMAGE, &[id, img_ty]);
        self.type_cache.insert(k, id);
        id
    }

    // ---- Constants ----

    pub fn const_bool(&mut self, v: bool) -> u32 {
        let k = ConstKey::Bool(v);
        if let Some(&id) = self.const_cache.get(&k) {
            return id;
        }
        let tb = self.ty_bool();
        let id = self.alloc_id();
        Self::push_inst(
            &mut self.types_consts,
            if v { OP_CONSTANT_TRUE } else { OP_CONSTANT_FALSE },
            &[tb, id],
        );
        self.const_cache.insert(k, id);
        id
    }

    #[inline]
    pub fn const_bool_value(&self, id: u32) -> Option<bool> {
        if self.const_cache.get(&ConstKey::Bool(true)) == Some(&id) {
            Some(true)
        } else if self.const_cache.get(&ConstKey::Bool(false)) == Some(&id) {
            Some(false)
        } else {
            None
        }
    }


    pub fn const_u32(&mut self, v: u32) -> u32 {
        let tu = self.ty_u32();
        let k = ConstKey::U32(tu, v);
        if let Some(&id) = self.const_cache.get(&k) {
            return id;
        }
        let id = self.alloc_id();
        Self::push_inst(&mut self.types_consts, OP_CONSTANT, &[tu, id, v]);
        self.const_cache.insert(k, id);
        id
    }


    pub fn const_i32(&mut self, v: i32) -> u32 {
        let ti = self.ty_i32();
        let k = ConstKey::U32(ti, v as u32);
        if let Some(&id) = self.const_cache.get(&k) {
            return id;
        }
        let id = self.alloc_id();
        Self::push_inst(&mut self.types_consts, OP_CONSTANT, &[ti, id, v as u32]);
        self.const_cache.insert(k, id);
        id
    }


    pub fn const_f32(&mut self, v: f32) -> u32 {
        let tf = self.ty_f32();
        let bits = v.to_bits();
        let k = ConstKey::U32(tf, bits);
        if let Some(&id) = self.const_cache.get(&k) {
            return id;
        }
        let id = self.alloc_id();
        Self::push_inst(&mut self.types_consts, OP_CONSTANT, &[tf, id, bits]);
        self.const_cache.insert(k, id);
        id
    }


    pub fn const_f32_bits(&mut self, bits: u32) -> u32 {
        let tf = self.ty_f32();
        let k = ConstKey::U32(tf, bits);
        if let Some(&id) = self.const_cache.get(&k) {
            return id;
        }
        let id = self.alloc_id();
        Self::push_inst(&mut self.types_consts, OP_CONSTANT, &[tf, id, bits]);
        self.const_cache.insert(k, id);
        id
    }


    pub fn const_composite(&mut self, ty: u32, constituents: &[u32]) -> u32 {
        let k = ConstKey::Composite(ty, constituents.to_vec());
        if let Some(&id) = self.const_cache.get(&k) {
            return id;
        }
        let id = self.alloc_id();
        let mut w = Vec::with_capacity(2 + constituents.len());
        w.push(ty);
        w.push(id);
        w.extend_from_slice(constituents);
        Self::push_inst(&mut self.types_consts, OP_CONSTANT_COMPOSITE, &w);
        self.const_cache.insert(k, id);
        id
    }


    pub fn const_null(&mut self, ty: u32) -> u32 {
        let k = ConstKey::Null(ty);
        if let Some(&id) = self.const_cache.get(&k) {
            return id;
        }
        let id = self.alloc_id();
        Self::push_inst(&mut self.types_consts, OP_CONSTANT_NULL, &[ty, id]);
        self.const_cache.insert(k, id);
        id
    }


    pub fn spec_const_u32(&mut self, default_val: u32, spec_id: u32) -> u32 {
        let tu = self.ty_u32();
        let id = self.alloc_id();
        Self::push_inst(&mut self.types_consts, OP_SPEC_CONSTANT, &[tu, id, default_val]);
        self.decorate(id, DEC_SPEC_ID, &[spec_id]);
        id
    }

    // ---- Global & Local Variables ----

    pub fn global_var(&mut self, ptr_ty: u32, sc: u32) -> u32 {
        let id = self.alloc_id();
        Self::push_inst(&mut self.types_consts, OP_VARIABLE, &[ptr_ty, id, sc]);
        id
    }

    pub fn local_var(&mut self, ptr_ty: u32, init: Option<u32>) -> u32 {
        let id = self.alloc_id();
        if let Some(iv) = init {
            Self::push_inst(&mut self.func_vars, OP_VARIABLE, &[ptr_ty, id, SC_FUNCTION, iv]);
        } else {
            Self::push_inst(&mut self.func_vars, OP_VARIABLE, &[ptr_ty, id, SC_FUNCTION]);
        }
        id
    }

    // ---- Function & Instructions ----

    pub fn begin_func(&mut self, name: &str) -> (u32, u32) {
        let tv = self.ty_void();
        let tf = self.ty_func(tv, &[]);
        let func_id = self.alloc_id();
        let entry_lbl = self.alloc_id();
        self.name(func_id, name);
        Self::push_inst(&mut self.func_header, OP_FUNCTION, &[tv, func_id, 0, tf]);
        Self::push_inst(&mut self.func_header, OP_LABEL, &[entry_lbl]);
        (func_id, entry_lbl)
    }

    pub fn begin_typed_func(&mut self, name: &str, ret_ty: u32, param_tys: &[u32]) -> (u32, Vec<u32>, u32) {
        let tf = self.ty_func(ret_ty, param_tys);
        let func_id = self.alloc_id();
        self.name(func_id, name);
        Self::push_inst(&mut self.func_header, OP_FUNCTION, &[ret_ty, func_id, 0, tf]);
        let mut params = Vec::with_capacity(param_tys.len());
        for &pt in param_tys {
            let pid = self.alloc_id();
            Self::push_inst(&mut self.func_header, OP_FUNCTION_PARAMETER, &[pt, pid]);
            params.push(pid);
        }
        let entry_lbl = self.alloc_id();
        Self::push_inst(&mut self.func_header, OP_LABEL, &[entry_lbl]);
        (func_id, params, entry_lbl)
    }

    pub fn finish_current_func(&mut self) {
        Self::push_inst(&mut self.func_body, OP_FUNCTION_END, &[]);
        self.finished_funcs.extend_from_slice(&self.func_header);
        self.finished_funcs.extend_from_slice(&self.func_vars);
        self.finished_funcs.extend_from_slice(&self.func_body);
        self.func_header.clear();
        self.func_vars.clear();
        self.func_body.clear();
    }

    pub fn begin_main(&mut self) -> (u32, u32) {
        let tv = self.ty_void();
        let tf = self.ty_func(tv, &[]);
        let func_id = self.alloc_id();
        let entry_lbl = self.alloc_id();
        Self::push_inst(&mut self.func_header, OP_FUNCTION, &[tv, func_id, 0, tf]);
        Self::push_inst(&mut self.func_header, OP_LABEL, &[entry_lbl]);
        (func_id, entry_lbl)
    }

    pub fn end_main(&mut self) {
        Self::push_inst(&mut self.func_body, OP_FUNCTION_END, &[]);
    }

    #[inline]
    pub fn emit(&mut self, op: u16, words: &[u32]) {
        Self::push_inst(&mut self.func_body, op, words);
    }

    #[inline]
    pub fn emit_res(&mut self, op: u16, ty: u32, args: &[u32]) -> u32 {
        let id = self.alloc_id();
        let count = (args.len() + 3) as u32;
        self.func_body.push((count << 16) | (op as u32));
        self.func_body.push(ty);
        self.func_body.push(id);
        self.func_body.extend_from_slice(args);
        if matches!(op, OP_F_ADD | OP_F_SUB | OP_F_MUL | OP_F_DIV) {
            self.decorate(id, DEC_NO_CONTRACTION, &[]);
        }
        id
    }

    #[inline]
    pub fn glsl(&mut self, ty: u32, glsl_op: u32, args: &[u32]) -> u32 {
        let id = self.alloc_id();
        let count = (args.len() + 5) as u32;
        self.func_body.push((count << 16) | (OP_EXT_INST as u32));
        self.func_body.push(ty);
        self.func_body.push(id);
        self.func_body.push(self.glsl_ext);
        self.func_body.push(glsl_op);
        self.func_body.extend_from_slice(args);
        if matches!(glsl_op, GLSL_FMA | GLSL_N_MIN | GLSL_N_MAX | GLSL_N_CLAMP) {
            self.decorate(id, DEC_NO_CONTRACTION, &[]);
        }
        id
    }

    #[inline]
    pub fn label(&mut self, lbl: u32) {
        self.emit(OP_LABEL, &[lbl]);
    }

    #[inline]
    pub fn branch(&mut self, target: u32) {
        self.emit(OP_BRANCH, &[target]);
    }

    #[inline]
    pub fn branch_cond(&mut self, cond: u32, t: u32, f: u32) {
        self.emit(OP_BRANCH_CONDITIONAL, &[cond, t, f]);
    }

    #[inline]
    pub fn selection_merge(&mut self, merge: u32) {
        self.emit(OP_SELECTION_MERGE, &[merge, 0]);
    }

    #[inline]
    pub fn loop_merge(&mut self, merge: u32, cont: u32) {
        self.emit(OP_LOOP_MERGE, &[merge, cont, 0]);
    }

    #[inline]
    pub fn load(&mut self, ty: u32, ptr: u32) -> u32 {
        self.emit_res(OP_LOAD, ty, &[ptr])
    }

    #[inline]
    pub fn load_aligned(&mut self, ty: u32, ptr: u32, align: u32) -> u32 {
        self.emit_res(OP_LOAD, ty, &[ptr, MEM_ACCESS_ALIGNED, align])
    }

    #[inline]
    pub fn store(&mut self, ptr: u32, val: u32) {
        self.emit(OP_STORE, &[ptr, val]);
    }

    #[inline]
    pub fn store_aligned(&mut self, ptr: u32, val: u32, align: u32) {
        self.emit(OP_STORE, &[ptr, val, MEM_ACCESS_ALIGNED, align]);
    }

    #[inline]
    pub fn access_chain(&mut self, ptr_ty: u32, base: u32, indices: &[u32]) -> u32 {
        let mut w = Vec::with_capacity(1 + indices.len());
        w.push(base);
        w.extend_from_slice(indices);
        self.emit_res(OP_ACCESS_CHAIN, ptr_ty, &w)
    }

    #[inline]
    pub fn bitcast(&mut self, ty: u32, val: u32) -> u32 {
        self.emit_res(OP_BITCAST, ty, &[val])
    }

    #[inline]
    pub fn select(&mut self, ty: u32, cond: u32, t: u32, f: u32) -> u32 {
        self.emit_res(OP_SELECT, ty, &[cond, t, f])
    }

    /// Assemble the final SPIR-V binary bytes.
    pub fn finish(&self) -> Vec<u8> {
        let mut words = Vec::with_capacity(
            32 + self.entry_points.len()
                + self.exec_modes.len()
                + self.names.len()
                + self.decorations.len()
                + self.types_consts.len()
                + self.finished_funcs.len()
                + self.func_header.len()
                + self.func_vars.len()
                + self.func_body.len(),
        );
        // Header
        words.push(SPIRV_MAGIC);
        words.push(self.version);
        words.push(GENERATOR_MAGIC);
        words.push(self.next_id);
        words.push(0); // Schema

        // 1. Capabilities
        for &c in &self.caps {
            Self::push_inst(&mut words, OP_CAPABILITY, &[c]);
        }
        // 2. Extensions
        for e in &self.exts {
            let enc = Self::encode_str(e);
            Self::push_inst(&mut words, OP_EXTENSION, &enc);
        }
        // 3. ExtInstImport
        {
            let mut w = vec![self.glsl_ext];
            w.extend(Self::encode_str("GLSL.std.450"));
            Self::push_inst(&mut words, OP_EXT_INST_IMPORT, &w);
        }
        // 4. MemoryModel (Logical or PhysicalStorageBuffer64) GLSL450(1)
        Self::push_inst(&mut words, OP_MEMORY_MODEL, &[self.addressing_model, 1]);
        // 5. EntryPoint
        words.extend_from_slice(&self.entry_points);
        // 6. ExecutionMode
        words.extend_from_slice(&self.exec_modes);
        // 7. Debug names
        words.extend_from_slice(&self.names);
        // 8. Annotations
        words.extend_from_slice(&self.decorations);
        // 9. Types, Constants, Global Variables
        words.extend_from_slice(&self.types_consts);
        // 10. Functions
        words.extend_from_slice(&self.finished_funcs);
        words.extend_from_slice(&self.func_header);
        words.extend_from_slice(&self.func_vars);
        words.extend_from_slice(&self.func_body);

        let mut bytes = Vec::with_capacity(words.len() * 4);
        for w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        bytes
    }
}

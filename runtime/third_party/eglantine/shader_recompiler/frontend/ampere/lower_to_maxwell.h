#pragma GCC diagnostic ignored "-Wshadow"
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// Encoding reference: Mesa NAK sm70_encode.rs (MIT), Copyright 2022 Collabora, Ltd.
#pragma once

#include <cstdlib>
#include <algorithm>
#include <array>
#include <bit>
#include <span>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include "common/common_types.h"
#include "shader_recompiler/frontend/ampere/geometry_exit.h"

namespace Shader::Ampere {

struct Instruction {
    std::array<u32, 4> words;

    u32 Bits(u32 offset, u32 count) const {
        u64 bits = words[offset / 32];
        if (offset / 32 + 1 < words.size()) {
            bits |= u64{words[offset / 32 + 1]} << 32;
        }
        return static_cast<u32>((bits >> (offset % 32)) & ((u64{1} << count) - 1));
    }
};
static_assert(sizeof(Instruction) == 16);

struct LoweredProgram {
    std::vector<u64> instructions;
    std::vector<u32> source_instruction_offsets;
    u32 source_size{};
    u32 required_texture_buffer = ~0U;
    /// The constant buffer the surface stores read their descriptors from, when it differs from
    /// the textures' one (a program may address both a texture and a surface table).
    u32 required_surface_buffer = ~0U;
    u32 error_offset{};
    std::string_view error;
    bool requires_rasterizer_clip{};

    explicit operator bool() const { return error.empty(); }
};

// Lower only operations whose semantics are representable by the existing
// Maxwell frontend. These are new instructions, not reinterpretations of the
// native bytes. Scheduling/control words are added by the environment adapter.
// A constant clip batch needs no cross-invocation mapping: all seven outside
// predicates are false in every invocation. Recognize only unconditional reads
// of positive guardband factors and the corresponding zero > factor comparisons.
// EDEN_NATIVE_LOWER_DISABLE=<group>[,<group>...] switches individual lowering fixes back to the
// previous behaviour (rejecting the form) so a visual regression can be bisected.
// Groups: cube3d_lod, array2d_bias, tex_bindless.
inline bool LowerGroupDisabled(std::string_view group) {
    static const std::string list = [] {
        const char* value = std::getenv("EDEN_NATIVE_LOWER_DISABLE");
        return std::string{value ? value : ""};
    }();
    if (list.empty()) return false;
    std::string_view rest = list;
    while (!rest.empty()) {
        const size_t comma = rest.find(',');
        if (rest.substr(0, comma) == group) return true;
        if (comma == std::string_view::npos) break;
        rest.remove_prefix(comma + 1);
    }
    return false;
}

inline bool ConstantAcceptedClipPrefix(std::span<const Instruction> prefix) {
    std::array<bool, 28> positive_uniform{};
    std::array<bool, 7> false_predicates{};
    for (const auto& insn : prefix) {
        const u32 op = insn.Bits(0, 12);
        if (op == 0x9c3 && insn.words[0] == (0x79c3U | (insn.Bits(16, 8) << 16)) &&
            insn.Bits(16, 8) < positive_uniform.size() && !insn.words[1] &&
            (insn.words[2] == 0x1e00 || insn.words[2] == 0x1f00)) {
            positive_uniform[insn.Bits(16, 8)] = true;
            continue;
        }
        const u32 output = insn.Bits(81, 3);
        if (output >= false_predicates.size()) return false;
        const u32 controls = insn.words[2] & ~(7U << 17);
        const bool immediate = insn.words[0] == 0xff00780bU &&
                               insn.words[1] == 0x3f800000U && controls == 0x03f1c000U;
        const bool uniform = insn.words[0] == 0xff007c0bU && controls == 0x0bf1c000U &&
                             insn.words[1] < positive_uniform.size() &&
                             positive_uniform[insn.words[1]];
        if (!immediate && !uniform) return false;
        false_predicates[output] = true;
    }
    return std::all_of(false_predicates.begin(), false_predicates.end(), [](bool v) { return v; });
}

inline std::optional<u32> StaticAtexitTarget(std::span<const Instruction> code) {
    if (code.size() < 5) return {};
    constexpr std::array<std::array<u32, 3>, 5> prefix{{
        {{0x0000734e, 0, 0}}, {{0x00037802, 0, 0x00000f00}},
        {{0x00007210, 3, 0x07f1e0ff}}, {{0x01017210, 0xff, 0x007fe4ff}},
        {{0x00007357, 0, 0}}}};
    for (u32 i = 0; i < prefix.size(); ++i)
        for (u32 j = 0; j < 3; ++j)
            if (!(i == 1 && j == 1) && code[i].words[j] != prefix[i][j]) return {};
    const u32 target = code[1].words[1];
    if (target < 5 * 16 || target % 16 || target >= 65536 * 16) return {};
    return target;
}

// Narrow proof for the first logical vertex in a single-invocation geometry shader.
inline bool SingleInvocationRootInput(std::span<const Instruction> prefix, u32 input) {
    enum Value { Unknown, Zero, InvocationInfo };
    std::array<Value, 256> values{};
    values[255] = Zero;
    for (const auto& op : prefix) {
        const u32 opcode = op.Bits(0, 12), dest = op.Bits(16, 8);
        switch (opcode) {
        case 0x20c: case 0x210: case 0x224: case 0x34e: case 0x357:
        case 0x424: case 0x802: case 0x805: case 0x816: case 0x919: case 0x981: case 0xab9:
            break;
        default: return false;
        }
        if ((opcode & 0x1ff) == 0xb || (opcode & 0x1ff) == 0xc) continue;
        Value value = Unknown;
        if (opcode == 0x919 && !op.words[1] && op.words[2] == 0x1d00)
            value = InvocationInfo;
        if (opcode == 0x816 && op.words[1] == 0x7770 && op.words[2] == 255 &&
            values[op.Bits(24, 8)] == InvocationInfo)
            value = Zero;
        if (opcode == 0x224 && !(op.words[1] & ~255U) &&
            (op.words[2] & ~0x2ffU) == 0x078e0000 && values[op.Bits(64, 8)] == Zero &&
            (values[op.Bits(24, 8)] == Zero || values[op.Bits(32, 8)] == Zero))
            value = Zero;
        // Conservatively invalidate a full vector write; no unrelated value is inferred.
        for (u32 i = dest; i < std::min(dest + 4, 255U); ++i) values[i] = Unknown;
        if (dest != 255 && op.Bits(12, 4) == 7) values[dest] = value;
    }
    return input < 255 && values[input] == Zero;
}

// Recognize a read-only position/attribute export with only a frustum early-out.
// With no later programmable stage or transform feedback, fixed-function clipping
// rejects the same outside primitives while preserving every surviving export.
struct ClipExportRegion {
    u32 reset{}, query{}, early_exit{};
};

inline std::optional<ClipExportRegion> FrustumExportRegion(std::span<const Instruction> code) {
    constexpr u32 Missing = ~0U;
    u32 reset = Missing, query = Missing, early_exit = Missing, position_store = Missing;
    const auto pure = [](u32 op) {
        switch (op) {
        case 0x202: case 0x802: case 0xa02: case 0x20b:
        case 0x220: case 0x221: case 0x223: case 0x308:
        case 0x321: case 0x322: case 0x381: case 0x621: case 0x623:
        case 0x80d: case 0x810: case 0x811: case 0x824: case 0x94d:
        case 0x981: case 0x9c3: case 0xa10: case 0xa20: case 0xa23:
        case 0xab9: case 0xb82: case 0xc20:
            return true;
        default: return false;
        }
    };
    const auto written = [](const Instruction& op) -> u32 {
        switch (op.Bits(0, 12)) {
        case 0x20b: case 0x322: case 0x80d: case 0x94d: case 0x9c3: case 0xab9: return 0;
        case 0x321: return 1 + op.Bits(74, 2);
        case 0x381: case 0x981: return op.Bits(73, 3) < 4 ? 1 : 1U << (op.Bits(73, 3) - 4);
        case 0xb82: return op.Bits(73, 3) == 5 ? 2 : 1;
        default: return 1;
        }
    };
    for (u32 i = 0; i < code.size(); ++i) {
        const auto& op = code[i]; const u32 kind = op.Bits(0, 12);
        if (!pure(kind)) return {};
        if (kind == 0x80d) {
            if (op.words[0] != 0x780d) return {};
            if (op.words[1] == 0xc4321111 && op.words[2] == 0x03fe0000 && reset == Missing) reset = i;
            else if (op.words[1] == 0x80000000 && op.words[2] == 0x03f06000 && query == Missing) query = i;
            else return {};
        }
        if (kind == 0x94d) {
            if (op.words[0] == 0x94d && !op.words[1] && op.words[2] == 0x03800000 && early_exit == Missing)
                early_exit = i;
            else if (op.words[0] != 0x794d || op.words[1] || op.words[2] != 0x03800000 || i + 1 != code.size())
                return {};
        }
        if (kind == 0x322) {
            const u32 address = op.Bits(40, 10), count = op.Bits(74, 2) + 1;
            if (address < 0x80 && address + count * 4 > 0x70) {
                if (address != 0x70 || count != 4 || position_store != Missing) return {};
                position_store = i;
            }
        }
    }
    if (reset == Missing || query == Missing || early_exit == Missing || position_store == Missing ||
        !(reset < query && query < early_exit && early_exit < position_store)) return {};
    const u32 pos = code[position_store].Bits(32, 8);
    if (pos + 4 > 216 || code[position_store].Bits(12, 4) != 7) return {};
    // A predicate query must have no surviving users after its removed early EXIT.
    for (u32 i = query + 1; i < code.size(); ++i) {
        if (i == early_exit) continue;
        const auto& op = code[i]; const u32 kind = op.Bits(0, 12);
        if (op.Bits(12, 4) != 7 || kind == 0x20b || kind == 0x824 ||
            kind == 0x811 || kind == 0xa10 ||
            (kind == 0x810 && op.Bits(74, 1))) return {};
    }
    const auto unchanged = [&](u32 reg, u32 from, u32 to) {
        for (u32 i = from + 1; i < to; ++i) {
            const u32 first = code[i].Bits(16, 8), count = written(code[i]);
            if (reg >= first && reg < first + count) return false;
        }
        return true;
    };
    const auto definition = [&](u32 reg, u32 before) {
        for (u32 i = before; i-- > 0;) {
            const u32 first = code[i].Bits(16, 8), count = written(code[i]);
            if (reg >= first && reg < first + count) return i;
        }
        return Missing;
    };
    std::array<u32, 7> predicates; predicates.fill(Missing);
    for (u32 i = 0; i < reset; ++i) {
        const auto& op = code[i]; const u32 kind = op.Bits(0, 12);
        if (kind == 0x20b || kind == 0x810 || kind == 0xa10 || kind == 0x811) {
            const u32 p = op.Bits(81, 3);
            if (p < 7) predicates[p] = i;
            if (kind != 0x811) { const u32 q = op.Bits(84, 3); if (q < 7) predicates[q] = i; }
        }
    }
    for (u32 p = 0; p < 7; ++p) {
        const u32 index = predicates[p]; if (index == Missing) return {};
        const auto& cmp = code[index];
        const u32 rhs = p == 6 ? 255 : pos + p / 2;
        const u32 negative = p < 6 && (p & 1) ? 0x80000000U : 0U;
        if (cmp.Bits(0, 12) != 0x20b || cmp.Bits(12, 4) != 7 || cmp.Bits(81, 3) != p ||
            (cmp.words[2] & ~(7U << 17)) != 0x03f19000 || cmp.words[1] != (rhs | negative) ||
            (rhs != 255 && !unchanged(rhs, index, position_store))) return {};
        const u32 lhs = cmp.Bits(24, 8);
        if (p == 6) {
            if (lhs != pos + 3 || !unchanged(lhs, index, position_store)) return {};
            continue;
        }
        if (lhs >= pos && lhs < pos + 4) return {};
        const u32 mul_index = definition(lhs, index); if (mul_index == Missing) return {};
        const auto& mul = code[mul_index];
        if (mul.Bits(0, 12) != 0xc20 || mul.Bits(12, 4) != 7 || mul.Bits(24, 8) != pos + 3 ||
            mul.words[2] != 0x08410000 || mul.words[1] >= 28 ||
            !unchanged(pos + 3, mul_index, position_store)) return {};
        u32 uniform_definition = Missing;
        for (u32 j = mul_index; j-- > 0;) {
            const u32 kind = code[j].Bits(0, 12), first = code[j].Bits(16, 8);
            const u32 count = kind == 0x9c3 ? 1 : kind == 0xab9 ? 4 : 0;
            if (mul.words[1] >= first && mul.words[1] < first + count) { uniform_definition = j; break; }
        }
        if (uniform_definition == Missing) return {};
        const auto& sr = code[uniform_definition];
        if (sr.Bits(0, 12) != 0x9c3 || sr.Bits(12, 4) != 7 || sr.words[1] ||
            sr.words[2] != (p < 4 ? 30U : 31U) << 8) return {};
    }
    return ClipExportRegion{reset, query, early_exit};
}

inline bool PassthroughFrustumExports(std::span<const Instruction> code) {
    return FrustumExportRegion(code).has_value();
}

struct LoweringOptions {
    u64 code_address{};
    bool single_invocation_geometry{};
    bool allow_rasterizer_clip{};
    bool geometry_stage{};
    bool support_cooperative_matrix{};
    // Tessellation control or evaluation stage: per-vertex inputs are read through ISBERD-mapped
    // vertex handles the same way geometry stages read them.
    bool tessellation_stage{};
};

inline LoweredProgram LowerToMaxwell(std::span<const Instruction> code, LoweringOptions options = {}) {
    const bool geometry_stage = options.geometry_stage;
    const bool support_cooperative_matrix = options.support_cooperative_matrix;
    LoweredProgram result;
    auto atexit_target = StaticAtexitTarget(code);
    bool atexit_active = atexit_target.has_value();
    const auto deferred_clip = options.allow_rasterizer_clip ? FrustumExportRegion(code) : std::nullopt;
    result.requires_rasterizer_clip = deferred_clip.has_value();
    struct Relocation { u32 output_index; s64 target; };
    std::vector<Relocation> relocations;
    std::vector<u32> barrier_tokens;
    std::vector<u32> call_targets;
    std::vector<u32> call_links;
    bool main_exited = false;
    bool computed_branch = false; // a jump table: the program ends at its self-branch, not an EXIT
    bool uses_uniform_bank = false;
    for (const auto& instruction : code) {
        const u32 op = instruction.Bits(0, 12);

        uses_uniform_bank |= op == 0x3c4 || op == 0x2bd || op == 0xc0c || op == 0x986 ||
                             op == 0x9a8 || op == 0xc12 || op == 0xc17 || op == 0xe24 ||
                             op == 0xc24 || op == 0xd00 || op == 0xd09 || op == 0x9c3 ||
                             op == 0xc45 || op == 0x2a4 || op == 0x891 || op == 0x890 ||
                             op == 0x290 || op == 0x28c || op == 0x88c || op == 0x287 ||
                             op == 0x887 || op == 0x958 || op == 0xab9 || op == 0xabb ||
                             op == 0x899 || op == 0xc20 || op == 0xe21 || op == 0xe23 ||
                             op == 0xc02 || op == 0x886 || op == 0x3c2 || op == 0xc82 ||
                             op == 0x882 || op == 0x292 || op == 0x092 || op == 0x892 ||
                             op == 0x291 || op == 0x981 || op == 0xc13 || op == 0xc10 ||
                             op == 0xc23 || op == 0x526 || op == 0x2be || op == 0x8a4 ||
                             op == 0xd05 || ((op == 0x984 || op == 0x988) && instruction.Bits(91, 1)) ||
                             op == 0x89c || op == 0x883 || op == 0x2a5 || op == 0xd06 ||
                             op == 0xd08 || op == 0x299 || op == 0xc09 ||
                             (op == 0x81c && instruction.Bits(67, 1)) || op == 0xf60 ||
                             op == 0x987 || (op == 0x983 && instruction.Bits(91, 1)) ||
                             op == 0xc0b || op == 0xc11 || op == 0x896 || op == 0xf66 ||
                             op == 0x2bf || op == 0xf63 || op == 0xf6c || op == 0x8a5 || op == 0x4a4;

    }
    // The f32 HMMA emulation keeps its accumulators and fragments in R240-R245, which a program
    // may use itself (or hold UR22-UR27 in, with the uniform bank): take it only when no operand
    // field names R236-R245 (a wide write from R236 up reaches R240). False positives just keep
    // the HFMA2 emulation.
    const bool hmma_f32_registers_free =
        !uses_uniform_bank && std::none_of(code.begin(), code.end(), [](const Instruction& instruction) {
            for (const u32 bit : {16U, 24U, 32U, 64U}) {
                const u32 reg = instruction.Bits(bit, 8);
                if (reg >= 236 && reg < 246) return true;
            }
            return false;
        });
    const auto address_of = [](u32 index) { return 0x50U + index * 8 + ((index + 1) / 3) * 8; };
    const auto fail = [&](u32 index, std::string_view reason) {
        result.instructions.clear();
        result.source_instruction_offsets.clear();
        result.error_offset = index * sizeof(Instruction);
        result.error = reason;
        return result;
    };
    const auto finish = [&](u32 index) {
        for (const auto& relocation : relocations) {
            if (relocation.target > index) return fail(index, "native branch or call leaves captured program");
            const u32 target = result.source_instruction_offsets[static_cast<size_t>(relocation.target)];
            const s64 relative = s64{address_of(target)} - address_of(relocation.output_index) - 8;
            if (relative < -0x800000 || relative > 0x7fffff) return fail(index, "lowered branch distance");
            result.instructions[relocation.output_index] |= (static_cast<u64>(relative) & 0xffffff) << 20;
        }
        result.source_size = (index + 1) * sizeof(Instruction);
        return result;
    };
    if (code.empty() || code.size() > 65536) return fail(0, "invalid native program size");
    std::optional<GeometryExitEnvelope> geometry_exit;
    if (geometry_stage && code.front().Bits(0, 12) == 0x34e) {
        // The geometry exit envelope covers the ATEXIT registration too.
        geometry_exit = AnalyzeGeometryExit(code);
        if (!*geometry_exit)
            return fail(geometry_exit->error_offset / sizeof(Instruction), geometry_exit->error);
        atexit_target.reset();
        atexit_active = false;
    }
    if (atexit_target) {
        const u32 end = *atexit_target / 16;
        if (end + 2 >= code.size() || code[end].words[0] != 0x00ff7324 ||
            code[end].words[1] != 255 || code[end].words[2] ||
            code[end + 1].words[0] != 0x7957 || code[end + 1].words[1] || code[end + 1].words[2] ||
            code[end + 2].words[0] != 0x794d || code[end + 2].words[1] ||
            code[end + 2].words[2] != 0x03800000)
            return fail(0, "native unverified ATEXIT finalization epilogue");
    }
    struct CbufHandle {
        u8 kind = 0;       // 0: unknown, 1: c[b0][o0], 2: c[b0][o0] | c[b1][o1]
        u8 pred = 7;       // defining SM86 predicate (7 = PT) or UP when is_upred
        u8 single_def = 0; // transitioned from unknown with no prior live handle on this path
        u8 is_upred = 0;   // 1 when pred is an SM86 uniform predicate (UP0..UP6)
        u8 b0 = 0;
        u8 b1 = 0;
        u16 o0 = 0;
        u16 o1 = 0;
        bool operator==(const CbufHandle&) const = default;
    };
    struct HandleState {
        std::array<CbufHandle, 256> reg{};
        std::array<u8, 7> p_up{0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff};
        bool operator==(const HandleState&) const = default;
    };
    // UR0-UR21 live in R216-R237 and UR22-UR27 in R240-R245 (R239 holds the uniform
    // predicates), so even/odd pairs stay adjacent. Sites that still check reg < 16 rely on
    // UR0-UR15 being R216-R231.
    const auto uniform_register = [&](u32 reg) -> u32 {
        if (reg < 22) return 216 + reg;
        if (reg < 28) return 218 + reg;
        if (reg == 63) return 255;
        return ~0U;
    };
    const bool needs_handle_track = std::any_of(code.begin(), code.end(), [](const Instruction& insn) {
        const u32 op = insn.Bits(0, 12);
        return op == 0x361 || op == 0x364 || op == 0xf60 || op == 0xf63 || op == 0xf6c;
    });
    const auto step_handle = [&](HandleState& st, const Instruction& insn) {
        const u32 pg = insn.Bits(12, 4);
        if (pg == 15) return;
        const u32 op = insn.Bits(0, 12);
        const auto clear_pred = [&](u32 p) {
            if (p >= 7) return;
            st.p_up[p] = 0xff;
            for (auto& h : st.reg)
                if (h.kind != 0 && !h.is_upred && h.pred != 7 && (h.pred & 7) == p) h = {};
        };
        const auto clear_upred = [&](u32 up) {
            if (up >= 7) return;
            for (auto& h : st.reg)
                if (h.kind != 0 && h.is_upred && h.pred != 7 && (h.pred & 7) == up) h = {};
            for (u32 k = 0; k < 7; ++k)
                if (st.p_up[k] != 0xff && (st.p_up[k] & 7) == up) st.p_up[k] = 0xff;
        };
        if (op == 0x804) {
            st.p_up.fill(0xff);
            for (auto& h : st.reg)
                if (h.kind != 0 && !h.is_upred && h.pred != 7) h = {};
        } else if (op == 0x81c) {
            clear_pred(insn.Bits(81, 3));
            clear_pred(insn.Bits(84, 3));
            if (pg == 7 && insn.Bits(67, 1) && insn.Bits(81, 3) < 7 && insn.Bits(84, 3) == 7) {
                const u32 lut = insn.Bits(64, 3) | (insn.Bits(72, 5) << 3);
                const u32 a = insn.Bits(87, 4), b = insn.Bits(77, 4), c = insn.Bits(68, 4);
                if (a == 7 && b == 7 && (c & 7) < 7 && (((lut >> 7) & 1) != ((lut >> 6) & 1)))
                    st.p_up[insn.Bits(81, 3)] = static_cast<u8>((lut & 0x80) ? c : (c ^ 8));
            }
        } else if ((op & 0x1ff) == 0xb || (op & 0x1ff) == 0xc || op == 0x234 || op == 0x434 ||
                   op == 0x806) {
            clear_pred(insn.Bits(81, 3));
            clear_pred(insn.Bits(84, 3));
        } else if (op == 0x210 || op == 0x810 || op == 0xa10 || op == 0xc10 ||
                   op == 0x212 || op == 0x812 || op == 0xa12 || op == 0xc12 ||
                   op == 0x211 || op == 0x811 || op == 0xa11 || op == 0xc11 ||
                   op == 0x225 || op == 0x625 || op == 0x825 || op == 0x3a1) {
            clear_pred(insn.Bits(81, 3));
        }
        if (op == 0x28c || op == 0x88c || op == 0xa8c || op == 0x89c || op == 0x886 ||
            op == 0x2a5 || op == 0x8a5 || op == 0x9c3) {
            clear_upred(insn.Bits(81, 3));
            clear_upred(insn.Bits(84, 3));
        }
        const bool uniform_dst =
            op == 0x2a4 || op == 0x4a4 || op == 0x8a4 || op == 0x891 || op == 0x890 || op == 0x290 ||
            op == 0x292 || op == 0x092 || op == 0x892 || op == 0x291 || op == 0x896 ||
            op == 0x899 || op == 0x882 || op == 0xc82 || op == 0xab9 || op == 0xabb ||
            op == 0x883 || op == 0x3c2 || op == 0x2bd || op == 0x2be ||
            op == 0x2bf || op == 0x886 || op == 0x2a5 || op == 0x8a5 || op == 0x9c3;
        if (uniform_dst) {
            if (uses_uniform_bank) {
                const u32 ur = uniform_register(insn.Bits(16, 8));
                if (ur < 246) {
                    if (op == 0xab9 && insn.Bits(73, 3) == 4 && !insn.Bits(62, 2) &&
                        !insn.Bits(91, 1) && insn.Bits(54, 5) < 18 &&
                        (insn.Bits(38, 16) % 4) == 0 && (insn.words[2] & ~0xe00U) == 0) {
                        const u32 b = insn.Bits(54, 5) == 24 ? 17U : insn.Bits(54, 5);
                        const u16 off = static_cast<u16>(insn.Bits(38, 16) / 4);
                        st.reg[ur] = CbufHandle{1, static_cast<u8>(pg),
                                                static_cast<u8>(st.reg[ur].kind == 0 ? 1 : 0), 1,
                                                static_cast<u8>(b), 0, off, 0};
                    } else if (op == 0x292 && insn.Bits(72, 8) == 0xfc &&
                               insn.Bits(64, 8) == 63 && insn.Bits(81, 3) == 7 &&
                               !insn.Bits(80, 1)) {
                        const u32 ua = uniform_register(insn.Bits(24, 8));
                        const u32 ub = uniform_register(insn.Bits(32, 8));
                        const CbufHandle ha = ua < 246 ? st.reg[ua] : CbufHandle{};
                        const CbufHandle hb = ub < 246 ? st.reg[ub] : CbufHandle{};
                        if (ha.kind == 1 && hb.kind == 1 && ha.is_upred && hb.is_upred &&
                            (ha.pred == 7 || ha.pred == pg) && (hb.pred == 7 || hb.pred == pg)) {
                            const u8 pr = static_cast<u8>(ha.pred != 7 ? ha.pred
                                                          : hb.pred != 7 ? hb.pred : pg);
                            st.reg[ur] = CbufHandle{2, pr, 0, 1, ha.b0, hb.b0, ha.o0, hb.o0};
                        } else {
                            st.reg[ur] = {};
                        }
                    } else if (op == 0xc82 && insn.words[1] < 64 &&
                               insn.words[2] == 0x08000000) {
                        const u32 usrc = uniform_register(insn.words[1]);
                        const CbufHandle src = usrc < 246 ? st.reg[usrc] : CbufHandle{};
                        if (src.kind != 0 && src.is_upred && (src.pred == 7 || src.pred == pg)) {
                            CbufHandle copy_h = src;
                            copy_h.pred = static_cast<u8>(src.pred == 7 ? pg : src.pred);
                            copy_h.single_def = static_cast<u8>(src.single_def &&
                                                                (ur == usrc || st.reg[ur].kind == 0));
                            st.reg[ur] = copy_h;
                        } else {
                            st.reg[ur] = {};
                        }
                    } else {
                        st.reg[ur] = {};
                        if ((((op == 0xab9 || op == 0xabb) && insn.Bits(73, 3) == 5) || op == 0x2a5) &&
                            ur + 1 < 246)
                            st.reg[ur + 1] = {};
                    }
                }
            }
            return;
        }
        const bool no_gpr_dst =
            op == 0x89c || op == 0x28c || op == 0x88c || op == 0xa8c ||
            op == 0x947 || op == 0x949 || op == 0x958 || op == 0x950 ||
            op == 0x94d || op == 0x945 || op == 0x941 || op == 0x942 || op == 0x948 ||
            op == 0x348 || op == 0x918 || op == 0x91a || op == 0x927 || op == 0x324 ||
            op == 0x924 || op == 0x957 || op == 0x80d || op == 0x992 || op == 0x322 ||
            op == 0x385 || op == 0x386 || op == 0xb85 || op == 0x985 || op == 0xb9b ||
            op == 0x59f || op == 0x98e || op == 0xf8c || op == 0x804 || op == 0x81c ||
            (op & 0x1ff) == 0xb || (op & 0x1ff) == 0xc || op == 0x234 || op == 0x434;
        if (no_gpr_dst) return;
        const u32 rd = insn.Bits(16, 8);
        if (op == 0x944) {
            // Skipped-call idiom only skips 1 instruction; real CALL can clobber caller GPRs.
            const bool skipped_call = pg != 7 && insn.words[1] == 16;
            if (!skipped_call) st = {};
            return;
        }
        if (op == 0xa02 && insn.Bits(72, 4) == 15 && !insn.Bits(76, 16) && !insn.Bits(62, 2) &&
            !insn.Bits(91, 1) && insn.Bits(54, 5) < 18 && (insn.Bits(38, 16) % 4) == 0) {
            if (rd < 255) {
                const u32 b = insn.Bits(54, 5) == 24 ? 17U : insn.Bits(54, 5);
                const u16 off = static_cast<u16>(insn.Bits(38, 16) / 4);
                st.reg[rd] = CbufHandle{1, static_cast<u8>(pg), static_cast<u8>(st.reg[rd].kind == 0 ? 1 : 0),
                                        0, static_cast<u8>(b), 0, off, 0};
            }
            return;
        }
        if (op == 0xa12 && insn.Bits(72, 8) == 0xfc && insn.Bits(81, 3) == 7 &&
            !insn.Bits(80, 1) && insn.Bits(87, 4) == 15 && !insn.Bits(62, 2) &&
            !insn.Bits(91, 1) && insn.Bits(54, 5) < 18 && (insn.Bits(38, 16) % 4) == 0 &&
            insn.Bits(64, 8) == 255) {
            if (rd < 255) {
                const u32 ra = insn.Bits(24, 8);
                const CbufHandle src = ra < 255 ? st.reg[ra] : CbufHandle{};
                if (src.kind == 1 && !src.is_upred && (src.pred == 7 || src.pred == pg)) {
                    const u32 b = insn.Bits(54, 5) == 24 ? 17U : insn.Bits(54, 5);
                    const u16 off = static_cast<u16>(insn.Bits(38, 16) / 4);
                    st.reg[rd] = CbufHandle{2, static_cast<u8>(src.pred == 7 ? pg : src.pred),
                                            static_cast<u8>(src.single_def && (ra == rd || st.reg[rd].kind == 0) ? 1 : 0),
                                            0, src.b0, static_cast<u8>(b), src.o0, off};
                } else {
                    st.reg[rd] = {};
                }
            }
            return;
        }
        if (op == 0x202 && insn.Bits(72, 4) == 15 && !insn.Bits(76, 16) && !insn.Bits(40, 24)) {
            if (rd < 255) {
                const u32 rb = insn.Bits(32, 8);
                const CbufHandle src = rb < 255 ? st.reg[rb] : CbufHandle{};
                if (src.kind != 0 && !src.is_upred && (src.pred == 7 || src.pred == pg)) {
                    CbufHandle copy_h = src;
                    copy_h.pred = static_cast<u8>(src.pred == 7 ? pg : src.pred);
                    copy_h.single_def = static_cast<u8>(src.single_def && (rd == rb || st.reg[rd].kind == 0));
                    st.reg[rd] = copy_h;
                } else {
                    st.reg[rd] = {};
                }
            }
            return;
        }
        u32 kill_count = 1;
        if (op == 0x225 || op == 0x625 || op == 0x825) kill_count = 2;
        else if (op == 0x321 || op == 0x381 || op == 0x981 || op == 0xb82 ||
                 op == 0x387 || op == 0x987 || op == 0x983 || op == 0xb97 ||
                 (op & 0x3ff) == 0x360 || (op & 0x3ff) == 0x361 || (op & 0x3ff) == 0x363 ||
                 (op & 0x3ff) == 0x364 || (op & 0x3ff) == 0x366 || (op & 0x3ff) == 0x369 ||
                 (op & 0x3ff) == 0x36c || (op & 0x3ff) == 0x36f)
            kill_count = 4;
        for (u32 k = 0; k < kill_count && rd + k < 255; ++k) st.reg[rd + k] = {};
        if (kill_count == 4 && op != 0x321 && op != 0x381 && op != 0x981 && op != 0xb82 &&
            op != 0x387 && op != 0x987 && op != 0x983 && op != 0xb97) {
            const u32 sd = insn.Bits(64, 8);
            for (u32 k = 0; k < 2 && sd + k < 255; ++k) st.reg[sd + k] = {};
        }
    };
    std::vector<u32> block_of(code.size(), 0);
    std::vector<u8> block_start(code.size(), 0);
    std::vector<HandleState> block_in;
    HandleState cur_handles{};
    if (needs_handle_track) {
        const auto rel_target = [&](u32 idx) -> s64 {
            const u64 raw = code[idx].words[1] | (u64{code[idx].words[2] & 0x3ffff} << 32);
            const s64 rel = static_cast<s64>(raw << 14) >> 14;
            const s64 byte_tgt = s64{idx} * 16 + 16 + rel;
            if (byte_tgt < 0 || byte_tgt % 16) return -1;
            const s64 insn_tgt = byte_tgt / 16;
            return insn_tgt < static_cast<s64>(code.size()) ? insn_tgt : -1;
        };
        block_start[0] = 1;
        for (u32 i = 0; i < code.size(); ++i) {
            const u32 op = code[i].Bits(0, 12), pg = code[i].Bits(12, 4);
            if (pg == 15) continue;
            if (op == 0x947) {
                if ((code[i].words[2] & ~0x3ffffU) == 0x0b800000U && (code[i].words[1] & 3) == 2) continue;
                const s64 t = rel_target(i);
                if (t >= 0) block_start[static_cast<size_t>(t)] = 1;
                if (i + 1 < code.size()) block_start[i + 1] = 1;
            } else if (op == 0x944) {
                const s64 t = rel_target(i);
                if (t >= 0) block_start[static_cast<size_t>(t)] = 1;
                if (i + 1 < code.size()) block_start[i + 1] = 1;
                if (pg != 7 && code[i].words[1] == 16 && i + 2 < code.size() && code[i + 1].words[0] == 0x7947)
                    block_start[i + 2] = 1;
            } else if (op == 0x94d || op == 0x950 || op == 0x949 || op == 0x958) {
                if (op == 0x94d && atexit_target && *atexit_target / 16 < code.size())
                    block_start[*atexit_target / 16] = 1;
                if (i + 1 < code.size()) block_start[i + 1] = 1;
            }
        }
        struct BlockInfo { u32 start = 0, end = 0; std::vector<u32> preds, succs; };
        std::vector<BlockInfo> blocks;
        for (u32 i = 0; i < code.size(); ++i) {
            if (block_start[i]) blocks.push_back({i, i, {}, {}});
            block_of[i] = static_cast<u32>(blocks.size() - 1);
            blocks.back().end = i + 1;
        }
        for (u32 b = 0; b < blocks.size(); ++b) {
            const u32 last = blocks[b].end - 1;
            const u32 op = code[last].Bits(0, 12), pg = code[last].Bits(12, 4);
            const auto add_edge = [&](u32 to_insn) {
                const u32 dst = block_of[to_insn];
                blocks[b].succs.push_back(dst);
                blocks[dst].preds.push_back(b);
            };
            bool falls_through = true;
            if (pg != 15 && op == 0x947) {
                const bool div = (code[last].words[2] & ~0x3ffffU) == 0x0b800000U && (code[last].words[1] & 3) == 2;
                const bool conv = (code[last].words[2] & ~0x3ffffU) == 0x0b800000U && (code[last].words[1] & 3) == 3;
                if (!div) {
                    const s64 t = rel_target(last);
                    if (t >= 0) add_edge(static_cast<u32>(t));
                    if (conv || (pg == 7 && code[last].Bits(87, 4) == 7)) falls_through = false;
                }
            } else if (pg != 15 && op == 0x944) {
                const s64 t = rel_target(last);
                if (t >= 0) add_edge(static_cast<u32>(t));
                if (pg != 7 && code[last].words[1] == 16 && last + 2 < code.size() && code[last + 1].words[0] == 0x7947)
                    add_edge(last + 2);
            } else if (pg != 15 && (op == 0x94d || op == 0x950 || op == 0x949 || op == 0x958)) {
                if (op == 0x94d && atexit_target && *atexit_target / 16 < code.size())
                    add_edge(static_cast<u32>(*atexit_target / 16));
                if (op != 0x94d || (pg == 7 && code[last].Bits(87, 4) == 7)) falls_through = false;
            }
            if (falls_through && b + 1 < blocks.size()) add_edge(blocks[b + 1].start);
        }
        block_in.assign(blocks.size(), HandleState{});
        std::vector<HandleState> block_out(blocks.size(), HandleState{});
        std::vector<u8> visited(blocks.size(), 0);
        bool changed = true;
        for (u32 iter = 0; changed && iter < 16; ++iter) {
            changed = false;
            for (u32 b = 0; b < blocks.size(); ++b) {
                HandleState in{};
                if (b > 0) {
                    bool first_p = true;
                    for (const u32 p : blocks[b].preds) {
                        if (!visited[p]) continue;
                        if (first_p) {
                            in = block_out[p];
                            first_p = false;
                        } else {
                            for (u32 r = 0; r < 255; ++r) {
                                if (in.reg[r].kind == 0) continue;
                                const CbufHandle& a = in.reg[r], &q = block_out[p].reg[r];
                                if (a.kind != q.kind || a.pred != q.pred || a.is_upred != q.is_upred ||
                                    a.b0 != q.b0 || a.b1 != q.b1 || a.o0 != q.o0 || a.o1 != q.o1) {
                                    in.reg[r] = {};
                                } else {
                                    in.reg[r].single_def &= q.single_def;
                                }
                            }
                            for (u32 k = 0; k < 7; ++k) {
                                if (in.p_up[k] != block_out[p].p_up[k]) in.p_up[k] = 0xff;
                            }
                        }
                    }
                }
                if (visited[b] && iter > 0 && in == block_in[b]) continue;
                block_in[b] = in;
                HandleState out = in;
                for (u32 i = blocks[b].start; i < blocks[b].end; ++i) step_handle(out, code[i]);
                if (!visited[b] || out != block_out[b]) {
                    block_out[b] = out;
                    visited[b] = 1;
                    changed = true;
                }
            }
        }
        if (changed) {
            for (auto& st : block_in) st = {};
        }
    }
    for (u32 index = 0; index < code.size(); ++index) {
        if (needs_handle_track) {
            if (block_start[index]) cur_handles = block_in[block_of[index]];
        }
        struct HandleStepper {
            bool active;
            HandleState& st;
            const Instruction& orig;
            const decltype(step_handle)& fn;
            ~HandleStepper() {
                if (active) fn(st, orig);
            }
        } handle_stepper{needs_handle_track, cur_handles, code[index], step_handle};
        auto insn = code[index];
        result.source_instruction_offsets.push_back(static_cast<u32>(result.instructions.size()));
        if (geometry_exit && (index < GeometryExitSetupInstructions ||
                              index * sizeof(Instruction) == geometry_exit->handler + sizeof(Instruction)))
            continue;
        u32 opcode = insn.Bits(0, 12);
        if (deferred_clip && (index == deferred_clip->reset || index == deferred_clip->query ||
                             index == deferred_clip->early_exit)) continue;
        if (insn.Bits(12, 4) == 15) continue; // @!PT: never executes (compiler padding)
        std::optional<u32> active_link;
        u32 active_entry = 0;
        if (main_exited) {
            for (size_t call = 0; call < call_targets.size(); ++call) {
                if (call_targets[call] <= index && call_targets[call] >= active_entry) {
                    active_entry = call_targets[call];
                    active_link = call_links[call];
                }
            }
            // RET, BRA, NOP and ISETP/FSETP (predicate outputs) have no destination GPR; bits 16..23
            // are not a write to R0. IMAD.WIDE writes a register pair.
            const bool no_destination = opcode == 0x950 || opcode == 0x947 || opcode == 0x918 || opcode == 0x927 ||
                                        (opcode & 0x1ff) == 0x00c || (opcode & 0x1ff) == 0x00b;
            const bool pair = opcode == 0x225 || opcode == 0x625 || opcode == 0x825;
            if (active_link && !no_destination &&
                (insn.Bits(16, 8) == *active_link || (pair && insn.Bits(16, 8) + 1 == *active_link)))
                return fail(index, "native callee overwrites link register");
        }
        // Scratch values and emulated uniform state occupy reserved high GPRs.
        // Reject native accesses that could alias that state.
        for (u32 bit : {16U, 24U, 32U, 64U}) {
            if (bit == 32 && insn.Bits(9, 3) != 1 && opcode != 0xb60 && opcode != 0xb66 && opcode != 0xf60 && opcode != 0xf63 && opcode != 0xf66 && opcode != 0xf6c) continue;
            const u32 reg = insn.Bits(bit, 8);
            if (reg >= (uses_uniform_bank ? 216U : 246U) && reg < 255) return fail(index, "native program uses lowering scratch registers");
        }
        bool rewritten_uniform = false;
        bool uniform_guard = false;
        bool checked_guard = false;
        u32 uniform_output = 7; // ULOP3's UPn output: computed in P(6-n), then merged into R239
        // A USHF by an immediate under a UPn guard (Pokopia's night compute shaders: @UP0) becomes
        // the SHF of 0x819 on the mapped registers; unguarded ones keep their own case below.
        const bool guarded_ushf = opcode == 0x899 && insn.Bits(12, 4) != 7;
        if (opcode == 0x2a4 || opcode == 0x4a4 || opcode == 0x8a4 || opcode == 0x891 || opcode == 0x890 || opcode == 0x290 ||
            opcode == 0x292 || opcode == 0x092 || opcode == 0x892 || opcode == 0x291 || opcode == 0x896 ||
            guarded_ushf) {
            // A UPn guard is swapped into P(6-n) around the op; lowerings that would clobber the
            // saved predicate or write outside scratch unguarded are rejected after emission.
            // Any UPn/!UPn execution predicate, including the inverted ones (0xd = !UP5): the
            // guard machinery below swaps UPn into P(6-n). Only !UPT has no slot.
            if (opcode != 0x292 && opcode != 0x092 && opcode != 0x892 &&
                (insn.Bits(12, 4) & 7) == 7 && insn.Bits(12, 4) != 7)
                return fail(index, "native inverted uniform true predicate");
            uniform_guard = insn.Bits(12, 4) != 7;
            checked_guard = uniform_guard && opcode != 0x292 && opcode != 0x092 && opcode != 0x892;
            rewritten_uniform = true;
            const u32 dst = uniform_register(insn.Bits(16, 8));
            const u32 a = uniform_register(insn.Bits(24, 8));
            const u32 c = uniform_register(insn.Bits(64, 8));
            if (dst == ~0U || a == ~0U || c == ~0U) return fail(index, "native uniform arithmetic register");
            insn.words[0] = (insn.words[0] & 0xffff) | (dst << 16) | (a << 24);
            insn.words[2] = (insn.words[2] & ~0x080000ffU) | c;
            if (opcode == 0x2a4 || opcode == 0x290 || opcode == 0x292 || opcode == 0x092 || opcode == 0x291) {
                const u32 b = uniform_register(insn.Bits(32, 8));
                if (b == ~0U) return fail(index, "native uniform arithmetic second register");
                insn.words[1] = (insn.words[1] & ~0xffU) | b;
            }
            if ((opcode == 0x292 || opcode == 0x092 || opcode == 0x892) && insn.Bits(80, 4) != 0xe) {
                if (insn.Bits(80, 1)) return fail(index, "native uniform logic predicate output");
                uniform_output = insn.Bits(81, 3);
                insn.words[2] = (insn.words[2] & ~(7U << 17)) | ((6 - uniform_output) << 17);
            }
            // 0x896 UPRMT URd, URa, imm, URc becomes PRMT on the mapped registers (0x816).
            opcode = opcode == 0x899 ? 0x819 : opcode == 0x896 ? 0x816 : opcode == 0x2a4 ? 0x224 : opcode == 0x4a4 ? 0x424 : opcode == 0x8a4 ? 0x824 : opcode == 0x891 ? 0x811 : opcode == 0x890 ? 0x810
                   : opcode == 0x292 || opcode == 0x092 ? 0x212 : opcode == 0x892 ? 0x812 : opcode == 0x291 ? 0x211 : 0x210;
        }
        const bool uniform_predication = opcode == 0xabb || opcode == 0xab9 || opcode == 0xc82 || opcode == 0x882;
        const u32 native_predicate = insn.Bits(12, 4);
        const bool guarded_uniform = (uniform_predication || uniform_guard) && native_predicate != 7;
        // A uniform guard UPn lives in R239 bit 6-n and is swapped into P(6-n) for the op.
        const u32 guard_slot = 6 - (native_predicate & 7);
        u64 predicate = u64{guarded_uniform ? ((native_predicate & 8) | guard_slot) : native_predicate} << 16;
        const u64 dest = insn.Bits(16, 8);
        const auto base = [&](u64 opcode_bits) { return opcode_bits | predicate | dest; };
        // NVN2 fullscreen vertex shaders read bank 24, which the game never binds (the console reads
        // zeros from an unbound bank); Maxwell has 18, so read it from bank 17, also never bound.
        const auto bank = [&]() -> u32 {
            const u32 value = insn.Bits(54, 5);
            return value == 24 ? 17U : value;
        };
        const auto cbuf = [&]() -> u64 {
            return (u64{insn.Bits(38, 16) / 4} << 20) | (u64{bank()} << 34);
        };
        const auto valid_cbuf = [&] {
            return !insn.Bits(91, 1) && bank() < 18 &&
                   (insn.Bits(38, 16) % 4) == 0;
        };
        std::string_view operand_error;
        const auto emit = [&](u64 word) { result.instructions.push_back(word); };
        const auto emit_bindless_handle = [&](u32 dst_reg, u32 handle_reg, u32 use_pg) {
            const CbufHandle h = (needs_handle_track && handle_reg < 255) ? cur_handles.reg[handle_reg] : CbufHandle{};
            bool match = false;
            if (h.kind != 0) {
                if (h.is_upred) {
                    if (h.pred == 7) {
                        match = true;
                    } else if (use_pg != 7) {
                        const u8 mapped = cur_handles.p_up[use_pg & 7];
                        if (mapped != 0xff) {
                            const u32 up_use = (use_pg & 8) ? (mapped ^ 8U) : u32{mapped};
                            match = (h.pred == up_use);
                        }
                    }
                } else {
                    match = h.pred == 7 || h.pred == use_pg ||
                        (use_pg != 7 && h.pred != 7 && use_pg != (h.pred ^ 8) && h.single_def);
                }
            }
            if (match) {
                emit(0x4c98000000070000ULL | dst_reg | (u64{15} << 39) |
                     (u64{h.o0} << 20) | (u64{h.b0} << 34));
                if (h.kind == 2) {
                    emit(0x4c40000000070000ULL | dst_reg | (u64{dst_reg} << 8) |
                         (u64{h.o1} << 20) | (u64{h.b1} << 34) | (u64{1} << 41) | (u64{7} << 48));
                }
                return;
            }
            emit(0x5c98000000070000ULL | dst_reg | (u64{15} << 39) | (u64{handle_reg} << 20));
        };
        // P(guard slot) while a uniform guard is swapped in; P6 for lowerings that use it as
        // scratch (R2UR, MATCH, HFMA2.RELU), which save and restore it with the defaults below.
        const u32 guard_mask = guard_slot < 7 ? 1U << guard_slot : 0U;
        const auto save_predicate = [&](u32 mask = 1U << 6) {
            emit(0x38e8000000070000ULL | 253 | (u64{255} << 8) | (u64{mask} << 20));
        };
        const auto restore_predicate = [&](u32 mask = 1U << 6) {
            emit(0x38f0000000070000ULL | (u64{253} << 8) | (u64{mask} << 20));
        };
        if (guarded_uniform) {
            save_predicate(guard_mask);
            emit(0x38f0000000070000ULL | (u64{239} << 8) | (u64{guard_mask} << 20));
        }
        const size_t guarded_begin = result.instructions.size();
        const u32 output_mask = uniform_output == 7 ? 0U : 1U << (6 - uniform_output);
        if (output_mask) {
            // Keep the guest P(6-n) in R254 and start from the current UPn (a false guard keeps it).
            emit(0x38e8000000070000ULL | 254 | (u64{255} << 8) | (u64{output_mask} << 20));
            emit(0x38f0000000070000ULL | (u64{239} << 8) | (u64{output_mask} << 20));
        }
        // Pd = LUT(a, b, c) over predicate operands (index | negate << 3): each input becomes
        // 0 or ~0 (SEL), and LOP3 sets Pd when the result is nonzero.
        const auto predicate_lut = [&](u32 lut, u32 a, u32 b, u32 c, u32 target, bool uniform_c = false) {
            const u32 inputs[3]{a, b, c};
            for (u32 i = 0; i < 3; ++i) {
                if (i == 2 && uniform_c) {
                    // UPn from R239 bit 6-n as 0 or ~0 (UPT is ~0); a negation flips the table.
                    if ((c & 7) == 7) {
                        emit(0x0100000000000000ULL | predicate | 252 | (u64{15} << 12) | (u64{~0U} << 20));
                    } else {
                        emit(0x3800000000000000ULL | predicate | 252 | (u64{239} << 8) |
                             (u64{(6 - (c & 7)) | (1U << 8)} << 20));
                        emit(0x5c10000000000000ULL | predicate | 252 | (u64{255} << 8) |
                             (u64{252} << 20) | (u64{1} << 48));
                    }
                    if (c & 8) lut = ((lut & 0x55) << 1) | ((lut & 0xaa) >> 1);
                    continue;
                }
                emit(0x38a0000000000000ULL | predicate | (250 + i) | (u64{255} << 8) |
                     (u64{0x7ffff} << 20) | (u64{1} << 56) | (u64{inputs[i] ^ 8U} << 39));
            }
            emit(0x5be0000000000000ULL | predicate | 255 | (u64{250} << 8) | (u64{251} << 20) |
                 (u64{lut} << 28) | (u64{3} << 36) | (u64{252} << 39) | (u64{target} << 48));
        };
        const auto mov_imm = [&](u32 reg, u32 value) {
            emit(0x0100000000000000ULL | predicate | reg | (u64{15} << 12) | (u64{value} << 20));
        };
        const auto materialize = [&](u32 kind, u32 reg, u32 scratch, bool absolute, bool negate) -> u32 {
            if (kind == 3) {
                const u32 mapped = uniform_register(reg);
                if (mapped == ~0U) { operand_error = "native uniform source register"; return 255; }
                reg = mapped;
            } else if (kind == 1) {
                mov_imm(scratch, insn.words[1]);
                reg = scratch;
            } else if (kind == 2) {
                if (!valid_cbuf()) { operand_error = "native constant buffer address"; return 255; }
                emit(0x4c98000000000000ULL | predicate | scratch | (u64{15} << 39) | cbuf());
                reg = scratch;
            }
            if (absolute || negate) {
                if (reg != scratch) emit(0x5c98000000000000ULL | predicate | scratch | (u64{reg} << 20) | (u64{15} << 39));
                if (absolute) emit(0x0400000000000000ULL | predicate | scratch | (u64{scratch} << 8) | (u64{0x7fffffff} << 20));
                if (negate) emit(0x0400000000000000ULL | predicate | scratch | (u64{scratch} << 8) | (u64{0x80000000} << 20) | (u64{2} << 53));
                reg = scratch;
            }
            return reg;
        };
        const auto operand = [&](u32 which, bool floating = true) -> u32 {
            const u32 form = insn.Bits(9, 3);
            u32 reg{}, kind{}, abs{}, neg{};
            if (which == 0) {
                reg = insn.Bits(24, 8); abs = insn.Bits(73, 1); neg = insn.Bits(72, 1);
            } else {
                if (form != 1 && form != 2 && form != 3 && form != 4 && form != 5 && form != 6 && form != 7) {
                    operand_error = "native ALU source form"; return 255;
                }
                const bool wide = which == 1 ? (form == 4 || form == 5 || form == 6) : (form == 2 || form == 3 || form == 7);
                if (wide) {
                    kind = form == 6 || form == 7 ? 3 : (form == 4 || form == 2) ? 1 : 2;
                    if (kind == 3) reg = insn.Bits(32, 8);
                    if (kind == 2 || kind == 3) { abs = insn.Bits(62, 1); neg = insn.Bits(63, 1); }
                } else {
                    const bool upper = which == 1 ? (form == 2 || form == 3 || form == 7) : true;
                    reg = insn.Bits(upper ? 64 : 32, 8);
                    abs = insn.Bits(upper ? 74 : 62, 1); neg = insn.Bits(upper ? 75 : 63, 1);
                }
            }
            return materialize(kind, reg, 250 + which, floating && abs, floating && neg);
        };
        struct HalfSource { u32 reg, swizzle; bool absolute, negate; };
        const auto half_source = [&](u32 which) -> HalfSource {
            if (which == 0) return {insn.Bits(24, 8), insn.Bits(74, 2),
                                    insn.Bits(73, 1) != 0, insn.Bits(72, 1) != 0};
            const u32 form = insn.Bits(9, 3);
            const bool wide = which == 1 ? (form == 4 || form == 5) : (form == 2 || form == 3);
            if (wide) {
                const bool immediate = form == 2 || form == 4;
                const u32 reg = materialize(immediate ? 1 : 2, 255, 250 + which, false, false);
                return {reg, immediate ? 0U : insn.Bits(60, 2),
                        !immediate && insn.Bits(62, 1), !immediate && insn.Bits(63, 1)};
            }
            const bool upper = which == 2 || form == 2 || form == 3;
            return {insn.Bits(upper ? 64 : 32, 8), insn.Bits(upper ? 81 : 60, 2),
                    insn.Bits(upper ? 83 : 62, 1) != 0, insn.Bits(upper ? 84 : 63, 1) != 0};
        };
        const auto extract_half = [&](HalfSource source, u32 lane, u32 target) {
            const bool high = source.swizzle == 3 || (source.swizzle == 0 && lane == 1);
            emit(0x5ca8000000000000ULL | predicate | target | (u64{2} << 8) |
                 (u64{source.swizzle == 1 ? 2U : 1U} << 10) | (u64{source.reg} << 20) |
                 (u64{high} << 41) | (u64{source.negate} << 45) | (u64{source.absolute} << 49));
        };
        const auto xmad = [&](u32 target, u32 a, u32 b, u32 c, bool a_high,
                              bool b_high, u32 mode, bool immediate) {
            emit((immediate ? 0x3600000000000000ULL : 0x5b00000000000000ULL) |
                 predicate | target | (u64{a} << 8) |
                 (u64{immediate ? ((b >> (b_high ? 16 : 0)) & 0xffff) : b} << 20) |
                 (u64{!immediate && b_high} << 35) | (u64{c} << 39) |
                 (u64{mode} << 50) | (u64{a_high} << 53));
        };
        const auto multiply_low = [&](u32 a, u32 b, u32 c, bool immediate, u32 target = ~0U) {
            xmad(250, a, b, c, false, false, 0, immediate);
            xmad(251, a, b, 255, true, false, 0, immediate);
            xmad(251, a, b, 251, false, true, 0, immediate);
            emit(0x5c18000000000000ULL | predicate | (target == ~0U ? dest : target) | (u64{251} << 8) |
                 (u64{250} << 20) | (u64{16} << 39));
        };
        const auto multiply_high = [&](u32 a, u32 b, bool is_signed) {
            xmad(250, a, b, 255, false, false, 0, false);
            xmad(251, a, b, 250, true, false, 2, false);
            xmad(250, a, b, 251, false, true, 1, false);
            xmad(252, a, b, 251, true, true, 2, false);
            emit(0x3828000000000000ULL | predicate | 250 | (u64{250} << 8) | (u64{16} << 20));
            emit(0x5c10000000000000ULL | predicate | 249 | (u64{250} << 8) | (u64{252} << 20));
            if (is_signed) {
                for (const auto& [value, other] : {std::pair{a, b}, std::pair{b, a}}) {
                    emit(0x3828000000000000ULL | predicate | 246 | (u64{value} << 8) |
                         (u64{31} << 20) | (u64{1} << 48));
                    emit(0x5c40000000000000ULL | predicate | 246 | (u64{246} << 8) |
                         (u64{other} << 20) | (u64{7} << 48));
                    emit(0x5c10000000000000ULL | predicate | 249 | (u64{249} << 8) |
                         (u64{246} << 20) | (u64{1} << 48));
                }
            }
        };
        // The carry of a 64-bit add as a value: 1 when the predicate (or its negate) holds.
        // Unsigned x < y into predicate pd: the carry out of x + y
        [[maybe_unused]] const auto unsigned_less = [&](u32 pd, u32 x, u32 y) {
            emit(0x5b60000000000000ULL | predicate | 7 | (u64{pd} << 3) | (u64{x} << 8) |
                 (u64{y} << 20) | (u64{7} << 39) | (u64{1} << 49));
        };
        const auto carry_value = [&](u32 pred, u32 negate) {
            mov_imm(253, 1);
            emit(0x5ca0000000000000ULL | predicate | 253 | (u64{253} << 8) | (u64{255} << 20) |
                 (u64{pred} << 39) | (u64{negate} << 42));
        };
        switch (opcode) {
        case 0x225: case 0x625: case 0x825: {
            const u32 a = insn.Bits(24, 8);
            const u32 c = insn.Bits(64, 8);
            if ((insn.words[2] & ~0x2ffU) != 0x078e0000U || (dest & 1) || dest >= 246 ||
                (opcode == 0x225 && (insn.words[1] & ~0xffU)) ||
                (opcode == 0x625 && (!valid_cbuf() || insn.Bits(59, 5))) ||
                // The addend pair must not cross the end of the 16-bit offset range.
                (opcode == 0x625 && insn.Bits(38, 16) > 0xfff8) ||
                (opcode != 0x625 && c != 255 && ((c & 1) || c >= 246)))
                return fail(index, "native wide multiply mode");
            const u32 b = opcode == 0x625 ? c : opcode == 0x825 ? 248U : insn.Bits(32, 8);
            if (opcode == 0x825) mov_imm(b, insn.words[1]);
            multiply_high(a, b, insn.Bits(73, 1));
            multiply_low(a, b, 255, false, 247);
            if (opcode == 0x625) {
                if (insn.Bits(38, 16) >= 0x8000) {
                    // Maxwell LDC's offset is signed 16-bit: read the pair as two 32-bit
                    // constants, whose offset field is unsigned.
                    emit(0x4c98000000000000ULL | predicate | 252 | (u64{15} << 39) | cbuf());
                    emit(0x4c98000000000000ULL | predicate | 253 | (u64{15} << 39) |
                         (cbuf() + (u64{1} << 20)));
                } else {
                    emit(0xef90000000000000ULL | predicate | 252 | (u64{255} << 8) |
                         (u64{insn.Bits(38, 16)} << 20) | (u64{bank()} << 36) | (u64{5} << 48));
                }
            } else {
                emit(0x5c98000000000000ULL | predicate | 252 | (u64{c} << 20) | (u64{15} << 39));
                emit(0x5c98000000000000ULL | predicate | 253 |
                     (u64{c == 255 ? 255U : c + 1} << 20) | (u64{15} << 39));
            }
            emit(0x5c10000000000000ULL | predicate | dest | (u64{247} << 8) |
                 (u64{252} << 20) | (u64{1} << 47));
            emit(0x5c10000000000000ULL | predicate | (dest + 1) | (u64{249} << 8) |
                 (u64{253} << 20) | (u64{1} << 43));
            break;
        }
case 0x311: { // F2I.FTZ.U64.TRUNC, per nvdisasm: Maxwell's F2I gives 32 bits, so the high word is the value over 2^32, the low the rest. A 64-bit divide starts from 2^64 / x this way (the auto-exposure of 04007EF01F8AE000's Lighting.bfsha)
            const u32 source = insn.Bits(32, 8);
            if (insn.words[2] != 0x0021d800 || (insn.words[1] & 0xffffff00U) || (dest & 1) || dest >= 246) return fail(index, "native float-to-integer conversion mode");
            const auto f2i = [&](u64 target, u32 from) { emit(0x5cb0000000000000ULL | predicate | target | (u64{2} << 8) | (u64{2} << 10) | (u64{from} << 20) | (u64{3} << 39) | (u64{1} << 44)); };
            mov_imm(252, 0x2f800000);
            emit(0x5c68000000000000ULL | predicate | 250 | (u64{source} << 8) | (u64{252} << 20));
            f2i(251, 250);
            emit(0x5cb8000000000000ULL | predicate | 250 | (u64{2} << 8) | (u64{2} << 10) | (u64{251} << 20));
            mov_imm(252, 0x4f800000);
            emit(0x5c68000000000000ULL | predicate | 250 | (u64{250} << 8) | (u64{252} << 20));
            emit(0x5c58000000000000ULL | predicate | 250 | (u64{source} << 8) | (u64{250} << 20) | (u64{1} << 45));
            f2i(dest, 250);
            emit(0x5c98000000000000ULL | predicate | (dest + 1) | (u64{15} << 39) | (u64{251} << 20));
            break;
        }
        case 0x312: { // I2F.U64.F32.RN Rd, Rs: a 64-bit unsigned source pair (verified with turingas)
            const u32 source = insn.Bits(32, 8);
            // Bits 78-79 are the rounding mode, as Maxwell I2F's bits 39-40.
            if ((insn.words[2] & ~0xc000U) != 0x00301000U || (insn.words[1] & 0xffffff00U) ||
                (source & 1) || source >= 246)
                return fail(index, "native integer-to-float conversion mode");
            emit(base(0x5cb8000000000000ULL) | (u64{2} << 8) | (u64{3} << 10) | (u64{source} << 20) |
                 (u64{insn.Bits(78, 2)} << 39));
            break;
        }
        case 0x304: { // F2F.F16.F32, scalar round-to-nearest conversion.
            if (insn.words[2] != 0x00200800 || insn.Bits(24, 8) ||
                (insn.words[1] & ~0xc00000ffU))
                return fail(index, "native scalar float conversion mode");
            emit(base(0x5ca8000000000000ULL) | (u64{1} << 8) | (u64{2} << 10) |
                 (u64{insn.Bits(32, 8)} << 20) | (u64{insn.Bits(62, 1)} << 49) |
                 (u64{insn.Bits(63, 1)} << 45));
            break;
        }
        case 0x23e: case 0xa3e: { // F2FP.PACK_AB / MERGE_C, round-to-nearest
            if (insn.Bits(62, 2) || insn.Bits(73, 5) || insn.Bits(79, 2) ||
                insn.Bits(81, 10) || insn.Bits(91, 1)) {
                return fail(index, "native float packing modifiers");
            }
            const bool merge = insn.Bits(78, 1);
            if (insn.Bits(72, 1)) return fail(index, "native float packing selector");
            const u32 a = merge ? operand(2, false) : operand(0, false);
            const u32 b = operand(1, false);
            // Canonical F2F writes the converted half in its low 16 bits.
            if (merge) {
                emit(0x5c98000000000000ULL | predicate | 250 | (u64{a} << 20) | (u64{15} << 39));
            } else {
                emit(0x5ca8000000000000ULL | predicate | 250 | (u64{1} << 8) |
                     (u64{2} << 10) | (u64{a} << 20));
            }
            emit(0x5ca8000000000000ULL | predicate | 251 | (u64{1} << 8) |
                 (u64{2} << 10) | (u64{b} << 20));
            emit(base(0x5c18000000000000ULL) | (u64{250} << 8) | (u64{251} << 20) | (u64{16} << 39));
            break;
        }
        case 0x232: case 0x832: case 0xa32: { // HMUL2
            if (insn.Bits(78, 2) || insn.Bits(81, 10) || insn.Bits(91, 1))
                return fail(index, "native half multiply mode");
            const auto a = half_source(0), b = half_source(1);
            const u32 precision = insn.Bits(76, 1) ? 2 : insn.Bits(80, 1);
            emit(base(0x5d08000000000000ULL) | (u64{a.reg} << 8) | (u64{b.reg} << 20) |
                 (u64{b.swizzle} << 28) | (u64{b.absolute} << 30) | (u64{a.negate != b.negate} << 31) |
                 (u64{insn.Bits(77, 1)} << 32) | (u64{precision} << 39) |
                 (u64{a.absolute} << 44) | (u64{a.swizzle} << 47));
            break;
        }
        case 0x234: { // HSETP2, packed half comparison of two registers into two predicates.
            const u32 combine = insn.Bits(69, 2);
            if (insn.Bits(16, 8) || insn.Bits(64, 5) || combine > 2 || insn.Bits(91, 1) ||
                (insn.words[1] & 0x0fffff00U))
                return fail(index, "native packed half predicate mode");
            const auto a = half_source(0), b = half_source(1);
            emit(0x5d20000000000000ULL | predicate | (u64{insn.Bits(81, 3)} << 3) | insn.Bits(84, 3) |
                 (u64{insn.Bits(80, 1)} << 6) | (u64{a.reg} << 8) | (u64{b.reg} << 20) |
                 (u64{b.swizzle} << 28) | (u64{b.absolute} << 30) | (u64{b.negate} << 31) |
                 (u64{insn.Bits(76, 4)} << 35) | (u64{insn.Bits(87, 4)} << 39) |
                 (u64{a.negate} << 43) | (u64{a.absolute} << 44) | (u64{combine} << 45) |
                 (u64{a.swizzle} << 47) | (u64{insn.Bits(71, 1)} << 49));
            break;
        }
        case 0x230: case 0x430: case 0x630: { // HADD2
            if (insn.Bits(76, 1) || insn.Bits(79, 1) || insn.Bits(81, 10) || insn.Bits(91, 1))
                return fail(index, "native half add mode");
            const auto a = half_source(0);
            const auto b = half_source(opcode == 0x230 ? 1 : 2);
            if (insn.Bits(78, 1)) {
                if (a.reg != 255 || !a.negate || a.absolute || a.swizzle != 0 ||
                    b.swizzle < 2 || insn.Bits(77, 1) || insn.Bits(80, 1))
                    return fail(index, "native float-output half add mode");
                extract_half(b, 0, static_cast<u32>(dest));
            } else {
                emit(base(0x5d10000000000000ULL) | (u64{a.reg} << 8) | (u64{b.reg} << 20) |
                     (u64{b.swizzle} << 28) | (u64{b.absolute} << 30) | (u64{b.negate} << 31) |
                     (u64{insn.Bits(77, 1)} << 32) | (u64{insn.Bits(80, 1)} << 39) |
                     (u64{a.negate} << 43) | (u64{a.absolute} << 44) | (u64{a.swizzle} << 47));
            }
            break;
        }
        case 0x231: case 0x431: case 0x631: case 0x831: case 0xa31: { // HFMA2
            const bool relu = insn.Bits(79, 1) != 0;
            if (insn.Bits(78, 1) || insn.Bits(85, 1) || insn.Bits(91, 1) ||
                // ponytail: HFMA2.RELU's predicate output (bits 87-89) is dropped
                (relu ? insn.Bits(77, 1) : insn.Bits(87, 4) != 0))
                return fail(index, "native half fused multiply-add mode");
            if (relu && native_predicate != 7) {
                // Guard the whole expansion before its temporary P6 updates.
                relocations.push_back({static_cast<u32>(result.instructions.size()), index + 1});
                emit(0xe24000000000000fULL | (u64{native_predicate ^ 8U} << 16));
                predicate = u64{7} << 16;
            }
            auto a = half_source(0);
            auto b = half_source(1);
            const auto c = half_source(2);
            if (insn.Bits(86, 1)) {
                // .H0_NH1 names B's lanes high first, as .H1_H0 names the identity: the high lane
                // reads B's low half and the low lane B's high half, negated. Read as a negation of
                // the upper lane it crossed the two lanes of Pokemon Pokopia's sun-shadow mask
                // (no object or cloud shadows, caves lit like the outdoors); xFractals/Eden-NS2
                // 9a8a75c9.
                if (b.swizzle != 0 || b.absolute || b.reg >= 250)
                    return fail(index, "native half mixed-sign source mode");
                emit(0x3828000000000000ULL | predicate | 250 | (u64{b.reg} << 8) |
                     (u64{16} << 20));                       // SHR.U32 R250 = B >> 16: old H1 low
                emit(0x3848000000000000ULL | predicate | 251 | (u64{b.reg} << 8) |
                     (u64{16} << 20));                       // SHL R251 = B << 16: old H0 high
                emit(0x5c40000000000000ULL | predicate | 251 | (u64{251} << 8) |
                     (u64{250} << 20) | (u64{1} << 41) | (u64{7} << 48)); // LOP.OR R251 |= R250
                emit(0x0400000000000000ULL | predicate | 251 | (u64{251} << 8) |
                     (u64{0x8000} << 20) | (u64{2} << 53));  // LOP32I.XOR: negate the low half
                b.reg = 251;
            }
            if (b.absolute || c.absolute || (a.absolute && a.reg >= 248))
                return fail(index, "native half fused multiply-add absolute source");
            if (a.absolute) {
                emit(0x0400000000000000ULL | predicate | 250 | (u64{a.reg} << 8) |
                     (u64{a.swizzle == 1 ? 0x7fffffffU : 0x7fff7fffU} << 20));
                a.reg = 250;
                a.absolute = false;
            }
            const u32 precision = insn.Bits(76, 1) ? 2 : insn.Bits(80, 1);
            emit(0x5d00000000000000ULL | predicate | (relu ? 254U : dest) | (u64{a.reg} << 8) | (u64{b.reg} << 20) |
                 (u64{b.swizzle} << 28) | (u64{c.negate} << 30) | (u64{a.negate != b.negate} << 31) |
                 (u64{insn.Bits(77, 1)} << 32) | (u64{c.swizzle} << 35) |
                 (u64{precision} << 37) | (u64{c.reg} << 39) | (u64{a.swizzle} << 47));
            if (relu) {
                // Clamp the rounded binary16 lanes, preserving positive infinity
                // and canonicalizing either sign of NaN without saturating to one.
                save_predicate();
                for (u32 lane = 0; lane < 2; ++lane) {
                    emit(0x3828000000070000ULL | 251 | (u64{254} << 8) | (u64{lane * 16} << 20));
                    emit(0x0400000000070000ULL | 251 | (u64{251} << 8) | (u64{0xffff} << 20));
                    emit(0x0400000000070000ULL | 252 | (u64{251} << 8) | (u64{0x7fff} << 20));
                    mov_imm(250, 0x7c00);
                    emit(0x5b60000000070000ULL | 7 | (u64{6} << 3) | (u64{250} << 8) |
                         (u64{252} << 20) | (u64{7} << 39) | (u64{1} << 49));
                    emit(0x3828000000070000ULL | 252 | (u64{251} << 8) | (u64{15} << 20));
                    mov_imm(250, 1);
                    emit(0x5c10000000070000ULL | 252 | (u64{252} << 8) | (u64{250} << 20) | (u64{1} << 48));
                    emit(0x5c40000000070000ULL | 251 | (u64{251} << 8) | (u64{252} << 20) | (u64{7} << 48));
                    mov_imm(250, 0x7fff);
                    emit(0x5ca0000000070000ULL | 251 | (u64{250} << 8) | (u64{251} << 20) | (u64{6} << 39));
                    if (lane == 0) {
                        emit(base(0x5c98000000000000ULL) | (u64{251} << 20) | (u64{15} << 39));
                    } else {
                        emit(0x3848000000070000ULL | 251 | (u64{251} << 8) | (u64{16} << 20));
                        emit(base(0x5c40000000000000ULL) | (dest << 8) | (u64{251} << 20) |
                             (u64{1} << 41) | (u64{7} << 48));
                    }
                }
                restore_predicate();
            }
            break;
        }
        case 0x240: case 0x840: { // HMNMX2, exact half promotion for min/max
            if (insn.Bits(76, 11) || insn.Bits(91, 1))
                return fail(index, "native half min/max mode");
            const auto a = half_source(0);
            const auto b = opcode == 0x840 ? HalfSource{255, 0, false, false} : half_source(1);
            if (a.swizzle == 1 || b.swizzle == 1 || (b.reg >= 250 && b.reg != 255))
                return fail(index, "native half min/max source mode");
            for (u32 lane = 0; lane < 2; ++lane) {
                extract_half(a, lane, 250);
                if (opcode == 0x840) {
                    const u32 half = (insn.words[1] >> (lane * 16)) & 0xffff;
                    mov_imm(251, half);
                    extract_half(HalfSource{251, 2, false, false}, 0, 251);
                } else {
                    extract_half(b, lane, 251);
                }
                const u32 target = lane == 0 ? 252 : 250;
                emit(0x5c60000000000000ULL | predicate | target | (u64{250} << 8) | (u64{251} << 20) |
                     (u64{insn.Bits(87, 3)} << 39) | (u64{insn.Bits(90, 1)} << 42));
                emit(0x5ca8000000000000ULL | predicate | target | (u64{1} << 8) |
                     (u64{2} << 10) | (u64{target} << 20));
            }
            emit(base(0x5c18000000000000ULL) | (u64{250} << 8) | (u64{252} << 20) | (u64{16} << 39));
            break;
        }
        case 0xc24: case 0xe24: { // IMAD low word with a uniform multiplier or addend.
            // 0xe24 keeps the uniform addend in bits 32-37; bit 63 negates it ("RZ, RZ, -UR4").
            const bool negate_c = opcode == 0xe24 && insn.Bits(63, 1) != 0;
            if ((insn.words[2] & ~0x080002ffU) != 0x078e0000 ||
                (insn.words[1] & ~(0xffU | (negate_c ? 0x80000000U : 0U))))
                return fail(index, "native uniform-addend multiply mode");
            const u32 a = operand(0, false), b = operand(1, false);
            u32 c = operand(2, false);
            if (negate_c) {
                emit(0x5c10000000000000ULL | predicate | 252 | (u64{255} << 8) | (u64{c} << 20) |
                     (u64{1} << 48));
                c = 252;
            }
            multiply_low(a, b, c, false);
            break;
        }
        case 0x224: { // IMAD register / zero-product move
            if (insn.Bits(24, 8) == 255 && insn.words[1] == 255 && insn.Bits(75, 1) &&
                (insn.words[2] & ~0xaffU) == 0x078e0000) {
                emit(base(0x5c10000000000000ULL) | (u64{255} << 8) |
                    (u64{insn.Bits(64, 8)} << 20) | (u64{1} << 48));
                break;
            }
            if (insn.Bits(24, 8) == 255 && insn.words[1] == 255 &&
                (insn.words[2] & ~0xffU) == 0x078e0000) {
                emit(base(0x5c98000000000000ULL) | (u64{15} << 39) | (u64{insn.Bits(64, 8)} << 20));
                break;
            }
            if (insn.Bits(24, 8) == 255 && insn.words[1] == 255 && insn.Bits(74, 1) &&
                (insn.words[2] & ~0x038006ffU) == 0x000e0000 && insn.Bits(64, 8) < 250) {
                // IMAD.X RZ * RZ + c + carry: the high half of a 64-bit add with a zero addend.
                // UIMAD.X carries in UPn, swapped in from R239 bit 6-n as IADD3.X does.
                const u32 carry_in = insn.Bits(87, 3);
                const bool uniform_carry = rewritten_uniform && carry_in != 7;
                if (uniform_carry && carry_in > 1) return fail(index, "native integer carry mode");
                const u32 source = uniform_carry ? 6 - carry_in : carry_in, mask = 1U << source;
                mov_imm(250, 1);
                if (uniform_carry) {
                    emit(0x38e8000000070000ULL | 253 | (u64{255} << 8) | (u64{mask} << 20));
                    emit(0x38f0000000070000ULL | (u64{239} << 8) | (u64{mask} << 20));
                }
                emit(0x5ca0000000000000ULL | predicate | 250 | (u64{250} << 8) | (u64{255} << 20) |
                     (u64{source} << 39) | (u64{insn.Bits(90, 1)} << 42));
                if (uniform_carry) emit(0x38f0000000070000ULL | (u64{253} << 8) | (u64{mask} << 20));
                emit(base(0x5c10000000000000ULL) | (u64{insn.Bits(64, 8)} << 8) | (u64{250} << 20));
                break;
            }
            if (insn.Bits(24, 8) == 255 && insn.Bits(32, 8) == 255 && !(insn.words[1] & ~0x800000ffU) &&
                (insn.words[2] & ~0xbffU) == 0x078e0000) {
                // Both factors are RZ, so only the addend survives: a move. Word 2 may differ from the
                // plain form only where that cannot change it (72 negates the zero product, 73 makes
                // it signed) or in c's negation (75); .X, a carry input or a predicate output is not a
                // move, and is rejected below.
                emit(0x5c10000000000000ULL | predicate | dest | (u64{255} << 8) |
                     (u64{insn.Bits(64, 8)} << 20) | (u64{insn.Bits(75, 1)} << 48));
                break;
            }
            if ((insn.words[2] & ~0x2ffU) != 0x078e0000 || (insn.words[1] & ~0xffU))
                return fail(index, "native integer register multiply mode");
            multiply_low(insn.Bits(24, 8), insn.Bits(32, 8), insn.Bits(64, 8), false);
            break;
        }
        case 0x2a5: case 0x8a5: { // UIMAD.WIDE.U32 UR(d):UR(d+1) = URa * (URb|imm32) + URc:UR(c+1)
            const u32 a = uniform_register(insn.Bits(24, 8));
            const u32 b = opcode == 0x2a5 ? uniform_register(insn.Bits(32, 8)) : 248U;
            const u32 c = insn.Bits(64, 8);
            const u32 c_low = uniform_register(c), c_high = c == 63 ? 255U : uniform_register(c + 1);
            const u32 d_low = uniform_register(insn.Bits(16, 8)), d_high = uniform_register(insn.Bits(16, 8) + 1);
            if (native_predicate != 7 || (opcode == 0x2a5 && (insn.words[1] & ~0xffU)) ||
                (insn.words[2] & ~0xffU) != 0x0f8e0000 ||
                (insn.Bits(16, 8) & 1) || (c != 63 && (c & 1)) || a == ~0U || b == ~0U || c_low == ~0U ||
                c_high == ~0U || d_low == ~0U || d_high == ~0U || d_low == 255)
                return fail(index, "native uniform wide multiply mode");
            if (opcode == 0x8a5) mov_imm(248, insn.words[1]);
            // High word in R253 (base-2^16 long multiplication, as IMAD.HI), low word in R250.
            xmad(250, a, b, 255, false, false, 0, false);
            xmad(251, a, b, 250, true, false, 2, false);
            xmad(250, a, b, 251, false, true, 1, false);
            xmad(252, a, b, 251, true, true, 2, false);
            emit(0x3828000000070000ULL | 250 | (u64{250} << 8) | (u64{16} << 20));
            emit(0x5c10000000070000ULL | 253 | (u64{250} << 8) | (u64{252} << 20));
            xmad(250, a, b, 255, false, false, 0, false);
            xmad(251, a, b, 255, true, false, 0, false);
            xmad(251, a, b, 251, false, true, 0, false);
            emit(0x5c18000000070000ULL | 250 | (u64{251} << 8) | (u64{250} << 20) | (u64{16} << 39));
            emit(0x5c10000000070000ULL | 250 | (u64{250} << 8) | (u64{c_low} << 20) | (u64{1} << 47));
            emit(0x5c10000000070000ULL | d_high | (u64{253} << 8) | (u64{c_high} << 20) | (u64{1} << 43));
            emit(0x5c10000000070000ULL | d_low | (u64{250} << 8) | (u64{255} << 20));
            break;
        }
        case 0x227: case 0xa27: case 0x827: {
            if ((insn.words[2] & ~0x2ffU) != 0x078e0000U || dest >= 246 ||
                (opcode == 0x227 && (insn.words[1] & ~0xffU)) ||
                (opcode == 0xa27 && (!valid_cbuf() || insn.Bits(59, 5))))
                return fail(index, "native high multiply mode");
            const u32 a = insn.Bits(24, 8);
            const u32 b = opcode == 0x227 ? insn.Bits(32, 8) : 248U;
            if (opcode == 0x827) mov_imm(b, insn.words[1]);
            if (opcode == 0xa27) {
                emit(0x4c98000000000000ULL | predicate | b | (u64{15} << 39) | cbuf());
            }
            multiply_high(a, b, insn.Bits(73, 1));
            emit(base(0x5c10000000000000ULL) | (u64{249} << 8) |
                 (u64{insn.Bits(64, 8)} << 20));
            break;
        }
        case 0x95c:
            return fail(index, "native runtime breakpoint/trap");
        case 0xa24: { // IMAD, constant-buffer multiplier
            if ((insn.words[2] & ~0x2ffU) != 0x078e0000 || !valid_cbuf() || insn.Bits(62, 2))
                return fail(index, "native integer constant-buffer multiply mode");
            emit(0x4c98000000000000ULL | predicate | 252 | (u64{15} << 39) | cbuf());
            multiply_low(insn.Bits(24, 8), 252, insn.Bits(64, 8), false);
            break;
        }
        case 0x424: case 0x624: { // IMAD.MOV.U32: zero product plus immediate/cbuf
            if (opcode == 0x624 && insn.Bits(24, 8) == 255 &&
                (insn.words[2] & ~0x07800000U) == 0x000e06ffU) {
                const u32 source = operand(2, false);
                mov_imm(250, 1);
                emit(0x5ca0000000000000ULL | predicate | 250 | (u64{250} << 8) | (u64{255} << 20) |
                    (u64{insn.Bits(87, 3)} << 39) | (u64{insn.Bits(90, 1)} << 42));
                emit(base(0x5c10000000000000ULL) | (u64{source} << 8) | (u64{250} << 20));
                break;
            }
            if (insn.Bits(24, 8) != 255 || insn.Bits(64, 8) != 255 || insn.words[2] != 0x078e00ff) {
                const bool negate_c = opcode == 0x624 && insn.Bits(63, 1) != 0;
                if ((insn.words[2] & ~0x2ffU) != 0x078e0000 || (opcode == 0x624 && insn.Bits(62, 1)))
                    return fail(index, "native multiply wide addend mode");
                const u32 a = operand(0, false), b = operand(1, false);
                u32 c = operand(2, false);
                if (negate_c) {
                    emit(0x5c10000000000000ULL | predicate | 252 | (u64{255} << 8) | (u64{c} << 20) |
                         (u64{1} << 48));
                    c = 252;
                }
                multiply_low(a, b, c, false);
                break;
            }
            if (insn.Bits(24, 8) != 255 || insn.Bits(64, 8) != 255 ||
                insn.words[2] != 0x078e00ff)
                return fail(index, "native integer move mode");
            if (opcode == 0x624) {
                if (!valid_cbuf() || insn.Bits(62, 2))
                    return fail(index, "native integer move constant buffer");
                emit(base(0x4c98000000000000ULL) | (u64{15} << 39) | cbuf());
            } else {
                emit(base(0x0100000000000000ULL) | (u64{15} << 12) |
                     (u64{insn.words[1]} << 20));
            }
            break;
        }
        case 0x824: { // Captured low-word IMAD forms; bit 75 negates the addend.
            const bool negate_c = insn.Bits(75, 1) != 0;
            if (insn.Bits(74, 1)) { // IMAD.X with an immediate: a * imm + c + carry
                if ((insn.words[2] & ~0x07800effU) != 0x000e0000 ||
                    (negate_c && insn.words[1] != 1))
                    return fail(index, "native extended immediate multiply mode");
                const u32 a = insn.Bits(24, 8);
                u32 c = insn.Bits(64, 8);
                if (negate_c) { // ~c here: the high word of a 64-bit subtraction
                    mov_imm(251, ~0U);
                    emit(0x5c40000000000000ULL | predicate | 251 | (u64{251} << 8) | (u64{c} << 20) |
                         (u64{2} << 41) | (u64{7} << 48));
                    c = 251;
                }
                carry_value(insn.Bits(87, 3), insn.Bits(90, 1));
                if (insn.words[1] == 1)
                    emit(base(0x5c10000000000000ULL) | (u64{a} << 8) | (u64{c} << 20));
                else
                    multiply_low(a, insn.words[1], c, true);
                emit(base(0x5c10000000000000ULL) | (u64{dest} << 8) | (u64{253} << 20));
                break;
            }
            if (insn.words[1] == 1 && (insn.words[2] & 0xfffff700U) == 0x078e0200) {
                emit(base(0x5c10000000000000ULL) | (u64{insn.Bits(24, 8)} << 8) |
                     (u64{insn.Bits(64, 8)} << 20) | (u64{negate_c} << 48));
                break;
            }
            const u32 multiplier = insn.words[1];
            if (insn.Bits(64, 8) == 255 && !negate_c && multiplier > 1 && !(multiplier & (multiplier - 1)) &&
                (insn.words[2] & ~0x2ffU) == 0x078e0000) {
                // IMAD.SHL by a power of two: one shift (also the form Eden's jump-table tracking
                // expects between the clamp and the table load).
                u32 shift = 0;
                while ((1U << shift) != multiplier) ++shift;
                emit(base(0x3848000000000000ULL) | (u64{insn.Bits(24, 8)} << 8) | (u64{shift} << 20));
                break;
            }
            if (insn.words[1] != 48 || insn.words[2] != 0x078e02ff) {
                if ((insn.words[2] & ~0xaffU) != 0x078e0000)
                    return fail(index, "native integer multiply mode");
                u32 c = insn.Bits(64, 8);
                if (negate_c && c != 255) {
                    emit(0x5c10000000000000ULL | predicate | 252 | (u64{255} << 8) | (u64{c} << 20) |
                         (u64{1} << 48));
                    c = 252;
                }
                multiply_low(insn.Bits(24, 8), insn.words[1], c, true);
                break;
            }
            const u64 source = insn.Bits(24, 8);
            emit(0x5c18000000000000ULL | predicate | 250 | (source << 8) | (source << 20) | (u64{1} << 39));
            emit(base(0x3848000000000000ULL) | (u64{250} << 8) | (u64{4} << 20));
            break;
        }
        case 0x806: { // VOTE: register ballot, ordinary predicate input and output.
            if (insn.words[1] || insn.Bits(72, 2) > 2 || (insn.words[2] & ~0x078e0300U))
                return fail(index, "native vote mode");
            emit(base(0x50d8000000000000ULL) | (u64{insn.Bits(87, 4)} << 39) |
                 (u64{insn.Bits(81, 3)} << 45) | (u64{insn.Bits(72, 2)} << 48));
            break;
        }
        case 0x886: { // VOTEU ballot and independent uniform predicate output.
            const u32 output = insn.Bits(81, 3), target = insn.Bits(16, 8);
            const u32 mapped_target = uniform_register(target);
            if (mapped_target == ~0U || insn.Bits(24, 8) || insn.words[1] ||
                (insn.words[2] & ~0x078e0300U) || insn.Bits(72, 2) > 2 || native_predicate != 7)
                return fail(index, "native uniform vote mode");
            const u32 temporary = output == 7 ? 7 : 6 - output;
            const u32 mask = 1U << temporary;
            if (output != 7) emit(0x38e8000000070000ULL | 253 | (u64{255} << 8) | (u64{mask} << 20));
            emit(0x50d8000000070000ULL | mapped_target |
                (u64{insn.Bits(87, 4)} << 39) | (u64{temporary} << 45) | (u64{insn.Bits(72, 2)} << 48));
            if (output != 7) {
                emit(0x38e8000000070000ULL | 239 | (u64{239} << 8) | (u64{mask} << 20));
                emit(0x38f0000000070000ULL | (u64{253} << 8) | (u64{mask} << 20));
            }
            break;
        }
        case 0x3c2: { // R2UR: broadcast the first lane satisfying the execution predicate.
            const u32 target = uniform_register(static_cast<u32>(dest));
            if (target == ~0U || target == 255 || insn.words[1] || insn.words[2] != 0x000e0000)
                return fail(index, "native register-to-uniform mode");
            save_predicate();
            emit(0x50d8000000070000ULL | 250 | (u64{native_predicate} << 39) |
                 (u64{6} << 45) | (u64{1} << 48));
            emit(0x5c10000000070000ULL | 251 | (u64{250} << 8) | (u64{255} << 20) | (u64{1} << 49));
            emit(0x5c40000000070000ULL | 250 | (u64{250} << 8) | (u64{251} << 20) | (u64{7} << 48));
            emit(0x5c30000000070000ULL | 250 | (u64{250} << 20));
            emit(0xef10000000070000ULL | 251 | (u64{insn.Bits(24, 8)} << 8) |
                 (u64{250} << 20) | (u64{1} << 29) | (u64{31} << 34) | (u64{7} << 48));
            emit(0x5ca0000000070000ULL | target | (u64{251} << 8) |
                 (u64{target} << 20) | (u64{6} << 39));
            restore_predicate();
            break;
        }
        case 0x81c: { // PLOP3.LUT; bit 67 makes the third source a uniform predicate.
            const u32 target = insn.Bits(81, 3), target2 = insn.Bits(84, 3);
            const u32 lut = insn.Bits(64, 3) | (insn.Bits(72, 5) << 3);
            const u32 lut2 = insn.Bits(16, 8);
            if ((target == 7 && target2 == 7) || (target2 == 7 && lut2) ||
                (target == target2) || insn.words[1])
                return fail(index, "native predicate LUT mode");
            if (target2 != 7) {
                // Two-output PLOP3.LUT: materialize all three inputs into R250..R252 first so
                // neither output can clobber an input; write any output matching the guard last.
                const u32 guard = native_predicate & 7;
                const bool second_first = target == guard;
                const u32 first_dst = second_first ? target2 : target;
                const u32 first_lut = second_first ? lut2 : lut;
                const u32 second_dst = second_first ? target : target2;
                const u32 second_lut = second_first ? lut : lut2;
                const bool uc = insn.Bits(67, 1) != 0;
                const u32 c_in = insn.Bits(68, 4);
                const auto flip_c = [](u32 t) { return ((t & 0x55) << 1) | ((t & 0xaa) >> 1); };
                predicate_lut(first_lut, insn.Bits(87, 4), insn.Bits(77, 4), c_in, first_dst, uc);
                if (second_dst != 7) {
                    const u32 eff_lut2 = (uc && (c_in & 8)) ? flip_c(second_lut) : second_lut;
                    emit(0x5be0000000000000ULL | predicate | 255 | (u64{250} << 8) | (u64{251} << 20) |
                         (u64{eff_lut2} << 28) | (u64{3} << 36) | (u64{252} << 39) | (u64{second_dst} << 48));
                }
                break;
            }
            if (!insn.Bits(67, 1) && (lut == 0xfe || lut == 0xa8)) {
                emit(0x5090000000000000ULL | predicate | (u64{target} << 3) | 7 |
                     (u64{insn.Bits(87, 4)} << 12) | (u64{1} << 24) |
                     (u64{insn.Bits(77, 4)} << 29) | (u64{insn.Bits(68, 4)} << 39) |
                     (u64{lut == 0xfe} << 45));
                break;
            }
            if (!insn.Bits(67, 1) && (lut == 0x80 ||
                (lut == 8 && insn.Bits(68, 4) == 7 && insn.Bits(77, 4) == 7))) {
                emit(0x5090000000000000ULL | predicate | (u64{target} << 3) | 7 |
                     (u64{insn.Bits(87, 4) ^ (lut == 8 ? 8U : 0U)} << 12) | (u64{insn.Bits(77, 4)} << 29) |
                     (u64{insn.Bits(68, 4)} << 39));
                break;
            }
            predicate_lut(lut, insn.Bits(87, 4), insn.Bits(77, 4), insn.Bits(68, 4), target,
                          insn.Bits(67, 1) != 0);
            break;
        }
        case 0x89c: { // UPLOP3.LUT: load the uniform predicates into P0-P6, combine, merge back.
            const u32 target = insn.Bits(81, 3);
            const u32 lut = insn.Bits(64, 3) | (insn.Bits(72, 5) << 3);
            if (insn.Bits(84, 3) != 7 || insn.Bits(67, 1) || insn.Bits(16, 8) || insn.words[1])
                return fail(index, "native uniform predicate LUT mode");
            if (target == 7) break;
            const auto slot = [](u32 operand) { return (operand & 7) == 7 ? operand : (operand & 8) | (6 - (operand & 7)); };
            predicate = u64{slot(native_predicate)} << 16; // a UPn guard is loaded as well
            emit(0x38e8000000070000ULL | 254 | (u64{255} << 8) | (u64{0x7f} << 20));
            emit(0x38f0000000070000ULL | (u64{239} << 8) | (u64{0x7f} << 20));
            predicate_lut(lut, slot(insn.Bits(87, 4)), slot(insn.Bits(77, 4)), slot(insn.Bits(68, 4)), 6 - target);
            emit(0x38e8000000070000ULL | 239 | (u64{239} << 8) | (u64{1U << (6 - target)} << 20));
            emit(0x38f0000000070000ULL | (u64{254} << 8) | (u64{0x7f} << 20));
            break;
        }
        case 0x883: { // UP2UR UR, UPR, URZ, mask: bit k of the result is UPk (R239 bit 6-k).
            const u32 target = uniform_register(insn.Bits(16, 8)), mask = insn.words[1];
            if (target == ~0U || insn.Bits(24, 8) != 63 || native_predicate != 7 ||
                insn.words[2] != 0x08000000 || mask > 0x7f)
                return fail(index, "native uniform predicate move mode");
            if (target == 255) break;
            mov_imm(target, 0);
            for (u32 k = 0; k < 7; ++k) {
                if (!((mask >> k) & 1)) continue;
                emit(0x3800000000070000ULL | 250 | (u64{239} << 8) | (u64{(6 - k) | (1U << 8)} << 20));
                emit(0x36f0000000070000ULL | target | (u64{250} << 8) | (u64{k | (1U << 8)} << 20) |
                     (u64{target} << 39));
            }
            break;
        }
        case 0x882: { // UMOV immediate, into any mapped uniform register (URZ: nothing to do).
            const u32 target = uniform_register(static_cast<u32>(dest));
            if (target == ~0U || insn.words[2]) return fail(index, "native uniform immediate move mode");
            if (target != 255) mov_imm(target, insn.words[1]);
            break;
        }
        case 0xc82: { // UMOV UR, UR (or URZ), including uniform execution predicates.
            const u32 source = insn.words[1] < 64 ? uniform_register(insn.words[1]) : ~0U;
            const u32 target = uniform_register(static_cast<u32>(dest));
            if (target == ~0U || source == ~0U || insn.words[2] != 0x08000000)
                return fail(index, "native uniform move mode");
            if (target != 255)
                emit(0x5c98000000000000ULL | predicate | target | (u64{source} << 20) | (u64{15} << 39));
            break;
        }
        case 0xab9: case 0xabb: { // ULDC U32/U64 direct or indexed, U8/U16 direct.
            const u32 uniform_dest = insn.Bits(16, 8), index_reg = insn.Bits(24, 8);
            const u32 width = insn.Bits(73, 3);
            // ULDC.U8 and .U16 (Star Fox: ULDC.U16 UR4, c[6][0x20]) become Maxwell LDC.U8/.U16,
            // whose offset is signed: only offsets below 0x8000.
            const bool subword = opcode == 0xab9 && (width == 0 || width == 2);
            const u32 alignment = width == 0 ? 1U : width == 2 ? 2U : 4U;
            const u32 target = uniform_register(uniform_dest);
            const u32 index_target = opcode == 0xabb ? uniform_register(index_reg) : 255U;
            if (target == ~0U || target == 255 || (!subword && width != 4 && width != 5) ||
                (subword && insn.Bits(38, 16) >= 0x8000) ||
                // A direct 64-bit load past 0x7fff becomes two 32-bit reads; the pair must not
                // cross the end of the 16-bit offset range.
                (opcode == 0xab9 && width == 5 && insn.Bits(38, 16) > 0xfff8) ||
                (width == 5 && ((uniform_dest & 1) || uniform_register(uniform_dest + 1) != target + 1)) ||
                bank() >= 18 || insn.Bits(38, 16) % alignment || insn.Bits(62, 2) ||
                (insn.words[2] & ~0xe00U) != (opcode == 0xab9 ? 0U : 0x08000000U) ||
                index_target == ~0U)
                return fail(index, "native uniform constant load mode");
            if (opcode == 0xab9 && width == 4) {
                emit(0x4c98000000000000ULL | predicate | target | (u64{15} << 39) | cbuf());
            } else if (opcode == 0xab9 && width == 5 && insn.Bits(38, 16) >= 0x8000) {
                emit(0x4c98000000000000ULL | predicate | target | (u64{15} << 39) | cbuf());
                emit(0x4c98000000000000ULL | predicate | (target + 1) | (u64{15} << 39) |
                     (cbuf() + (u64{1} << 20)));
            } else {
                emit(0xef90000000000000ULL | predicate | target |
                     (u64{index_target} << 8) | (u64{insn.Bits(38, 16)} << 20) |
                     (u64{bank()} << 36) | (u64{width} << 48));
            }
            break;
        }
        case 0x899: { // USHF.L.U32; accept a zero word outside the selected half.
            // Any uniform register that has a home (uniform_register): Pokopia's night compute
            // shaders shift UR16, past the UR0-UR15 this first accepted.
            const u32 low = insn.Bits(24, 8), high = insn.Bits(64, 8);
            const u32 dst_reg = uniform_register(insn.Bits(16, 8));
            const u32 low_reg = uniform_register(low), high_reg = uniform_register(high);
            const bool dst_ok = dst_reg != ~0U && dst_reg != 255;
            const bool low_ok = low_reg != ~0U && low_reg != 255;
            const bool high_ok = high_reg != ~0U && high_reg != 255;
            if (insn.words[2] == (0x08011400U | high) && low == 63 && high_ok &&
                dst_ok && native_predicate == 7 && insn.words[1] <= 32) {
                emit(0x3828000000000000ULL | predicate | dst_reg |
                     (u64{high_reg} << 8) | (u64{insn.words[1]} << 20) | (u64{1} << 48));
                break;
            }
            // Logical right shifts of one register (bit 76 right, bit 80 high word, bits 73-74
            // U32): USHF.R.U32 URd, URa, n, URZ and USHF.R.U32.HI URd, URZ, n, URb.
            const bool right_low = insn.words[2] == 0x0800163f && low_ok;
            const bool right_high = insn.words[2] == (0x08011600U | high) && low == 63 && high_ok;
            if ((right_low || right_high) && dst_ok && native_predicate == 7 && insn.words[1] <= 32) {
                emit(0x3828000000000000ULL | predicate | dst_reg |
                     (u64{right_high ? high_reg : low_reg} << 8) | (u64{insn.words[1]} << 20));
                break;
            }
            const bool high_result = insn.words[2] == (0x08010600U | high) && low == 63 && high_ok;
            const bool low_result = insn.words[2] == 0x0800063f && low_ok;
            if (!dst_ok || native_predicate != 7 || insn.words[1] > 32 || (!high_result && !low_result))
                return fail(index, "native uniform shift mode");
            emit(0x3848000000000000ULL | predicate | dst_reg |
                 (u64{high_result ? high_reg : low_reg} << 8) | (u64{insn.words[1]} << 20));
            break;
        }
        case 0x957: // BMOV.64 ATEXIT_PC, 0 clears the registration after finalization.
            if (!atexit_target || index * 16 != *atexit_target + 16 ||
                insn.words[0] != 0x7957 || insn.words[1] || insn.words[2])
                return fail(index, "native ATEXIT clear mode");
            atexit_active = false;
            break;
        case 0x80d: { // Constant folding only; dynamic primitive clip state remains unsupported.
            const auto reset_accept = [](const Instruction& op) {
                return op.words[0] == 0x0000780d && op.words[1] == 0xc4321111 &&
                       op.words[2] == 0x03fe0000;
            };
            if (reset_accept(insn) && ConstantAcceptedClipPrefix(code.first(index))) break;
            if (index > 0 && insn.words[0] == 0x0000780d && insn.words[1] == 0x80000000 &&
                (insn.words[2] & ~(7U << 17)) == 0x03f06000 && reset_accept(code[index - 1]) &&
                ConstantAcceptedClipPrefix(code.first(index - 1))) {
                // Proven TA batch: its FCSM_TR query is false. Preserve both predicate outputs
                // using the existing unsigned comparison (RZ < RZ), not the legacy flow-test stub.
                emit(0x5b60000000000000ULL | predicate | insn.Bits(84, 3) |
                     (u64{insn.Bits(81, 3)} << 3) | (u64{255} << 8) | (u64{255} << 20) |
                     (u64{7} << 39) | (u64{1} << 49));
                break;
            }
            return fail(index, "native clip state machine (CSMTEST)");
        }
        case 0xb82: { // LDC, 8 to 64 bits, indexed byte offset, including segmented (.IS) addressing.
            const u32 width = insn.Bits(73, 3);
            const u32 mode = insn.Bits(78, 2);
            if (width > 5 || (mode != 0 && mode != 2) || (insn.words[2] & ~0xce00U) ||
                (insn.words[1] & 0xf800003fU) || bank() >= 18 ||
                (width == 5 && ((dest & 1) || dest >= 254))) return fail(index, "native indexed constant load mode");
            emit(base(0xef90000000000000ULL) | (u64{insn.Bits(24, 8)} << 8) |
                 (u64{insn.Bits(38, 16)} << 20) | (u64{bank()} << 36) |
                 (u64{mode} << 44) | (u64{width} << 48));
            break;
        }
        case 0xf89: { // SHFL with immediate lane and segmentation/clamp mask, any mode.
            const u32 lane = insn.Bits(53, 5), mask = insn.Bits(40, 13), mode = insn.Bits(58, 2);
            if (insn.words[2] != 0x000e0000 || insn.Bits(32, 8) || insn.Bits(60, 4))
                return fail(index, "native immediate shuffle mode");
            emit(base(0xef10000000000000ULL) | (u64{insn.Bits(24, 8)} << 8) |
                 (u64{lane} << 20) | (u64{1} << 28) | (u64{1} << 29) |
                 (u64{mode} << 30) | (u64{mask} << 34) | (u64{7} << 48));
            break;
        }
        case 0x822: { // FSWZADD: per lane 0 = a+b, 1 = a-b, 2 = b-a, 3 = b (nvdisasm PP/PN/NP/ZP).
            const u32 swizzle = insn.words[1];
            if (swizzle > 0xff || insn.words[2] > 255)
                return fail(index, "native swizzled add mode");
            // Maxwell's lane codes 1 and 2 are the other way round (1 = b-a, 2 = a-b).
            const u32 maxwell = ((swizzle & 0x55) << 1) | ((swizzle & 0xaa) >> 1);
            emit(base(0x50f8000000000000ULL) | (u64{insn.Bits(24, 8)} << 8) |
                 (u64{insn.Bits(64, 8)} << 20) | (u64{maxwell} << 28));
            break;
        }
        case 0xb6c: { // TXD 2D or ARRAY_2D, arbitrary channel mask; the two destination pairs anywhere.
            const u32 binding = insn.Bits(54, 5), offset = insn.Bits(40, 14);
            const u32 coordinates = insn.Bits(24, 8), derivatives = insn.Bits(32, 8);
            // Ampere dimensions: 1 = 2D, 5 = ARRAY_2D; Maxwell TXD's are 2 and 3. The coordinates
            // (x, y[, layer]) and the four gradients sit in the same registers for both.
            const u32 dimension = insn.Bits(61, 3);
            const u32 high = insn.Bits(64, 8); // destination of the third and fourth channels
            // Bit 90 is forwarded below (Maxwell's NODEP); Splatoon Raiders sets it. Bits 72-75 are
            // the channel mask: the first two enabled channels go to Rd, Rd+1, the others to the
            // second destination (RZ drops them; unaligned destinations stage through R248..R251).
            const u32 mask = insn.Bits(72, 4), channels = static_cast<u32>(std::popcount(mask));
            if ((insn.words[2] & ~(0xfffU | (1U << 26))) != 0x001e0000 || mask == 0 || insn.Bits(59, 2) ||
                (dimension != 1 && dimension != 5) || binding >= 18 || offset > 0x1fff ||
                (channels > 1 && (dest & 1)) || dest >= 248 || (channels <= 2 && high != 255) ||
                (high != 255 && ((channels > 3 && (high & 1)) || high >= 248)) ||
                coordinates >= 248 || derivatives >= 247)
                return fail(index, "native gradient texture mode");
            if (result.required_texture_buffer != ~0U && result.required_texture_buffer != binding)
                return fail(index, "native texture descriptor buffer conflict");
            result.required_texture_buffer = binding;
            // Maxwell writes enabled channels densely starting at Rd: when contiguous (or <=2 channels
            // with high == RZ) emit directly, otherwise write to R248..R251 and move each channel.
            const bool consecutive = channels <= 2 || high == dest + 2;
            const u64 target = consecutive ? dest : 248;
            emit(0xde00000000000000ULL | predicate | target | (u64{coordinates} << 8) |
                 (u64{derivatives} << 20) | (u64{dimension == 5 ? 3U : 2U} << 28) | (u64{mask} << 31) |
                 (u64{offset} << 36) | (u64{insn.Bits(90, 1)} << 49) | (u64{7} << 51));
            if (!consecutive) {
                for (u32 i = 0; i < channels; ++i) {
                    if (i >= 2 && high == 255) break;
                    const u32 to = i < 2 ? static_cast<u32>(dest) + i : high + (i - 2);
                    if (to != 255)
                        emit(0x5c98000000000000ULL | predicate | to | (u64{15} << 39) | (u64{248 + i} << 20));
                }
            }
            break;
        }
        case 0xf6c: { // TXD 2D or ARRAY_2D with uniform-register bindless handle (URc at bits 40-45).
            const u32 coordinates = insn.Bits(24, 8), derivatives = insn.Bits(32, 8);
            const u32 handle = uniform_register(insn.Bits(40, 6));
            const u32 dimension = insn.Bits(61, 3);
            const u32 high = insn.Bits(64, 8);
            const u32 mask = insn.Bits(72, 4), channels = static_cast<u32>(std::popcount(mask));
            const u32 coord_regs = dimension == 5 ? 3U : 2U;
            if ((insn.words[1] & 0x1fffc000U) ||
                (insn.words[2] & ~(0xfffU | (1U << 26))) != 0x081e0000U ||
                insn.Bits(96, 9) || mask == 0 ||
                (dimension != 1 && dimension != 5) || handle == ~0U || handle == 255 ||
                coordinates >= 216 || coordinates + coord_regs > 216 ||
                derivatives >= 216 || derivatives + 4 > 216 ||
                (dest != 255 && dest + std::min(channels, 2U) > 216) ||
                (channels > 2 && high != 255 && high + (channels - 2) > 216))
                return fail(index, "native uniform-handle gradient texture mode");
            const auto copy = [&](u32 target, u32 source) {
                emit(0x5c98000000000000ULL | predicate | target | (u64{15} << 39) | (u64{source} << 20));
            };
            // Maxwell TxdB takes [handle, coord.x, coord.y(, layer)] in Ra and 4 derivatives in Rb.
            emit_bindless_handle(246, handle, native_predicate);
            for (u32 i = 0; i < coord_regs; ++i) copy(247 + i, coordinates + i);
            emit(0xde40000000000000ULL | predicate | 250 | (u64{246} << 8) | (u64{derivatives} << 20) |
                 (u64{dimension == 5 ? 3U : 2U} << 28) | (u64{mask} << 31) |
                 (u64{insn.Bits(90, 1)} << 49) | (u64{7} << 51));
            for (u32 i = 0; i < channels; ++i) {
                const u32 to = i < 2 ? (dest == 255 ? 255U : static_cast<u32>(dest) + i)
                                     : (high == 255 ? 255U : high + (i - 2));
                if (to != 255) copy(to, 250 + i);
            }
            break;
        }
        case 0x989: { // SHFL, immediate lane and register clamp/segmentation mask, any mode.
            if ((insn.words[1] & 0xf01fffffU) || (insn.words[2] & ~0x000e00ffU))
                return fail(index, "native register-mask shuffle mode");
            emit(base(0xef10000000000000ULL) | (u64{insn.Bits(24, 8)} << 8) |
                 (u64{insn.Bits(53, 5)} << 20) | (u64{1} << 28) | (u64{insn.Bits(58, 2)} << 30) |
                 (u64{insn.Bits(64, 8)} << 39) | (u64{insn.Bits(81, 3)} << 48));
            break;
        }
        case 0x589: { // SHFL, register lane and immediate segmentation mask; mode (IDX, UP, DOWN,
                      // BFLY) at 58-59, as Maxwell's at 30-31.
            if ((insn.words[2] & ~0x000e0000U) || insn.Bits(53, 5) || insn.Bits(60, 4))
                return fail(index, "native shuffle mode");
            emit(0xef10000000000000ULL | predicate | dest |
                (u64{insn.Bits(24, 8)} << 8) | (u64{insn.Bits(32, 8)} << 20) |
                (u64{1} << 29) | (u64{insn.Bits(58, 2)} << 30) | (u64{insn.Bits(40, 13)} << 34) |
                (u64{insn.Bits(81, 3)} << 48));
            break;
        }
        case 0x98e: { // RED.E.{ADD..XOR}.STRONG.GPU U32 (op in bits 87-89), register address.
            if ((insn.words[2] & ~0x0380003fU) == 0x0c10e100 && insn.Bits(24, 8) == 255) {
                // [URa + offset]: a uniform 64-bit address with a signed byte offset.
                const u32 address = uniform_register(insn.Bits(64, 6));
                const s32 offset = static_cast<s32>(insn.Bits(40, 24) << 8) >> 8;
                if (address == ~0U || (address & 1) || offset < -0x80000 || offset > 0x7ffff)
                    return fail(index, "native global reduction uniform address");
                emit(0xebf8000000000000ULL | predicate | insn.Bits(32, 8) | (u64{address} << 8) |
                     (u64{insn.Bits(87, 3)} << 23) | (u64{static_cast<u32>(offset) & 0xfffff} << 28) |
                     (u64{1} << 48));
                break;
            }
            // Register address with a signed offset, any type (bits 73-75) and op (87-90); bit 72 = 64-bit address.
            const s32 offset = static_cast<s32>(insn.Bits(40, 24) << 8) >> 8;
            const u32 type = insn.Bits(73, 3), operation = insn.Bits(87, 4), address = insn.Bits(24, 8);
            if (insn.Bits(91, 1) || type > 5 || operation > 7 || offset < -0x80000 || offset > 0x7ffff ||
                insn.Bits(32, 8) >= 250 || (address != 255 && (address >= 249 || (insn.Bits(72, 1) && (address & 1)))))
                return fail(index, "native global reduction mode");
            emit(0xebf8000000000000ULL | predicate | insn.Bits(32, 8) | (u64{address} << 8) |
                 (u64{type} << 20) | (u64{operation} << 23) |
                 (u64{static_cast<u32>(offset) & 0xfffff} << 28) | (u64{insn.Bits(72, 1)} << 48));
            break;
        }
        case 0x2bd: // UFLO.U32, the highest set-bit index (.SH, bit 74: its shift amount).
            if (dest >= 16 || insn.words[1] >= 16 || (insn.words[2] & ~0x400U) != 0x080e0000 || native_predicate != 7)
                return fail(index, "native uniform leading bit mode");
            emit(0x5c30000000000000ULL | predicate | (dest + 216) | (u64{insn.words[1] + 216} << 20) |
                 (u64{insn.Bits(74, 1)} << 41));
            break;
        case 0x2be: // UBREV, as a bit-reversing zero shift like BREV.
            if (dest >= 16 || insn.words[1] >= 16 || insn.words[2] != 0x08000000 || native_predicate != 7)
                return fail(index, "native uniform bit reverse mode");
            emit(0x3828000000000000ULL | predicate | (dest + 216) | (u64{insn.words[1] + 216} << 8) |
                 (u64{1} << 39) | (u64{1} << 40));
            break;
        case 0x2bf: // UPOPC, a uniform population count (an active-lane count after VOTEU).
            if (dest >= 16 || insn.words[1] >= 16 || insn.words[2] != 0x08000000 || native_predicate != 7)
                return fail(index, "native uniform population count mode");
            emit(0x5c08000000000000ULL | predicate | (dest + 216) | (u64{insn.words[1] + 216} << 20));
            break;
        case 0x3a1: { // MATCH.ALL with only the all-equal predicate retained.
            const u32 source = insn.Bits(24, 8), target = insn.Bits(81, 3);
            const u32 words = insn.Bits(73, 1) ? 2U : 1U;
            if (dest != 255 || source >= 256 - words || (words == 2 && (source & 1)) || target >= 6 ||
                native_predicate != 7 || insn.words[1] || (insn.words[2] & ~0xe0200U))
                return fail(index, "native warp match mode");
            save_predicate();
            emit(0x50d8000000070000ULL | 250 | (u64{7} << 39) | (u64{7} << 45) | (u64{1} << 48));
            emit(0x5c10000000070000ULL | 251 | (u64{250} << 8) | (u64{255} << 20) | (u64{1} << 49));
            emit(0x5c40000000070000ULL | 250 | (u64{250} << 8) | (u64{251} << 20) | (u64{7} << 48));
            emit(0x5c30000000070000ULL | 250 | (u64{250} << 20));
            for (u32 word = 0; word < words; ++word)
                emit(0xef10000000070000ULL | (251 + word) | (u64{source + word} << 8) |
                    (u64{250} << 20) | (u64{1} << 29) | (u64{31} << 34) | (u64{7} << 48));
            emit(0x5b60000000070000ULL | 7 | (u64{6} << 3) | (u64{source} << 8) |
                (u64{251} << 20) | (u64{7} << 39) | (u64{2} << 49));
            if (words == 2)
                emit(0x5b60000000070000ULL | 7 | (u64{6} << 3) | (u64{source + 1} << 8) |
                    (u64{252} << 20) | (u64{6} << 39) | (u64{2} << 49));
            emit(0x50d8000000070000ULL | 255 | (u64{6} << 39) | (u64{target} << 45));
            restore_predicate();
            break;
        }
        case 0x3c4: { // REDUX.SUM (modulo 2^32), .MAX.U32, .MIN.U32, or .OR over the actual active lanes.
            const u32 source = insn.Bits(24, 8), target = uniform_register(static_cast<u32>(dest));
            const bool maximum = insn.words[2] == 0x14000;
            const bool minimum = insn.words[2] == 0x10000;
            const bool bitwise_or = insn.words[2] == 0x4000;
            if (target == ~0U || target == 255 || insn.words[1] ||
                (insn.words[2] != 0xc000 && !maximum && !minimum && !bitwise_or) ||
                native_predicate != 7)
                return fail(index, "native warp reduction mode");
            emit(0x50d8000000070000ULL | 250 | (u64{7} << 39) | (u64{7} << 45) | (u64{1} << 48));
            mov_imm(target, minimum ? ~0U : 0);
            for (u32 lane = 0; lane < 32; ++lane) {
                emit(0xef10000000070000ULL | 251 | (u64{source} << 8) | (u64{lane} << 20) |
                    (u64{1} << 28) | (u64{1} << 29) | (u64{31} << 34) | (u64{7} << 48));
                emit(0x3828000000070000ULL | 252 | (u64{250} << 8) | (u64{lane} << 20));
                emit(0x0400000000070000ULL | 252 | (u64{252} << 8) | (u64{1} << 20));
                emit(0x5c10000000070000ULL | 252 | (u64{255} << 8) | (u64{252} << 20) | (u64{1} << 48));
                // An inactive lane gives the operation's identity: 0, or all ones for MIN (OR
                // with the inverted mask).
                emit(0x5c40000000070000ULL | 251 | (u64{251} << 8) | (u64{252} << 20) |
                     (u64{7} << 48) | (minimum ? (u64{1} << 41) | (u64{1} << 40) : 0));
                if (maximum || minimum) {
                    emit(0x5c20000000070000ULL | target | (u64{target} << 8) | (u64{251} << 20) |
                         (u64{minimum ? 7U : 15U} << 39));
                } else if (bitwise_or) {
                    emit(0x5c40000000070000ULL | target | (u64{target} << 8) | (u64{251} << 20) |
                         (u64{1} << 41) | (u64{7} << 48));
                } else {
                    emit(0x5c10000000070000ULL | target | (u64{target} << 8) | (u64{251} << 20));
                }
            }
            break;
        }
        case 0xf8c: { // ATOMS.POPC.INC.32 with no returned value: one increment per active lane.
            const u32 stride = insn.Bits(78, 2);
            const s32 offset = static_cast<s32>(insn.Bits(40, 24) << 8) >> 8;
            if (dest != 255 || insn.Bits(32, 8) || (offset & 3) ||
                (insn.words[2] & ~0xc000U) != 0x0d00003f)
                return fail(index, "native shared increment mode");
            u32 address = insn.Bits(24, 8);
            if (stride && address != 255) {
                emit(0x3848000000000000ULL | predicate | 251 | (u64{address} << 8) |
                    (u64{stride + 1} << 20));
                address = 251;
            }
            mov_imm(250, 1);
            emit(0xec00000000000000ULL | predicate | 255 | (u64{address} << 8) | (u64{250} << 20) |
                 (u64{(static_cast<u32>(offset) >> 2) & 0x3fffffU} << 30));
            break;
        }
        case 0x38c: { // ATOMS.ADD, MIN, MAX, AND, OR, INC, DEC.U32 (the operation at 87-90,
                      // numbered as Maxwell's), naturally aligned shared byte offset.
            const u32 offset = insn.Bits(40, 24);
            const u32 operation = insn.Bits(87, 4);
            if ((insn.words[2] & ~0x07800000U) || (offset & 3) || operation > 8 ||
                operation == 3 || operation == 4)
                return fail(index, "native shared atomic mode");
            emit(0xec00000000000000ULL | predicate | dest |
                (u64{insn.Bits(24, 8)} << 8) | (u64{insn.Bits(32, 8)} << 20) |
                (u64{offset >> 2} << 30) | (u64{operation} << 52));
            break;
        }
        case 0x3a8: { // ATOMG.E.<op>.STRONG.GPU U32 at a 64-bit register address plus an offset.
            // The operation (bits 87-90: ADD, MIN, MAX, INC, DEC, AND, OR, XOR, EXCH) keeps its
            // number in Maxwell's ATOM (bits 52-55).
            const u32 address = insn.Bits(24, 8), atom_op = insn.Bits(87, 4);
            const s32 offset = static_cast<s32>(insn.Bits(40, 24) << 8) >> 8;
            if ((insn.words[2] & ~0x07800000U) != 0x001ee100 || atom_op > 8 || (address & 1) ||
                address >= 246 || offset < -0x80000 || offset > 0x7ffff)
                return fail(index, "native global atomic register mode");
            emit(0xed00000000000000ULL | predicate | dest | (u64{address} << 8) |
                (u64{insn.Bits(32, 8)} << 20) | (u64{static_cast<u32>(offset) & 0xfffff} << 28) |
                (u64{1} << 48) | (u64{atom_op} << 52));
            break;
        }
        case 0x9a8: { // ATOMG.E.ADD.STRONG.GPU U32 through a uniform pointer plus an offset.
            const u32 address = uniform_register(insn.Bits(64, 6));
            // The native offset is 24 bits signed; Maxwell ATOM keeps 20 (bits 28-47).
            const s32 offset = static_cast<s32>(insn.Bits(40, 24) << 8) >> 8;
            if (insn.Bits(24, 8) != 255 || offset < -(1 << 19) || offset >= (1 << 19) ||
                (insn.words[2] & ~0x3fU) != 0x081ee140 || address == ~0U || (address & 1))
                return fail(index, "native global atomic mode");
            emit(0xed00000000000000ULL | predicate | dest | (u64{address} << 8) |
                (u64{insn.Bits(32, 8)} << 20) | (u64{static_cast<u32>(offset) & 0xfffff} << 28) |
                (u64{1} << 48));
            break;
        }
        case 0x59f: { // SURED.D.<op>.U32, direct descriptor.
            const u32 binding = insn.Bits(54, 5), offset = insn.Bits(40, 14);
            const u32 coordinate = insn.Bits(24, 8), data = insn.Bits(32, 8);
            const u32 first_reserved = uses_uniform_bank ? 216U : 246U;
            const u32 dimension = insn.Bits(61, 3), red_op = insn.Bits(87, 3);
            const u32 coord_count = dimension >= 4 ? 3U : (dimension >= 2 ? 2U : 1U);
            if ((insn.words[2] & ~0x03800000U) != 0x0010e000U || dimension > 5 ||
                insn.Bits(59, 2) || binding >= 18 || offset > 0x1fff ||
                coordinate + coord_count > first_reserved ||
                (data >= first_reserved && data != 255))
                return fail(index, "native surface reduction mode");
            if (binding >= 3 && !LowerGroupDisabled("tex_bindless")) {
                emit(0x4c98000000070000ULL | 246 | (u64{15} << 39) | (u64{offset} << 20) | (u64{binding} << 34));
                emit(0xeb50000000000000ULL | predicate | data | (u64{coordinate} << 8) |
                     (u64{red_op} << 24) | (u64{dimension} << 33) | (u64{246} << 39));
                break;
            }
            if (result.required_surface_buffer != ~0U && result.required_surface_buffer != binding)
                return fail(index, "native surface descriptor buffer conflict");
            result.required_surface_buffer = binding;
            emit(0xeb50000000000000ULL | predicate | data | (u64{coordinate} << 8) |
                 (u64{red_op} << 24) | (u64{dimension} << 33) | (u64{offset} << 36) | (u64{1} << 51));
            break;
        }
        case 0xb97: { // SULD.P.1D/1D buffer/2D/3D.IGN, direct descriptor, channel mask at 72-75.
            const u32 binding = insn.Bits(54, 5), offset = insn.Bits(40, 14);
            const u32 coordinate = insn.Bits(24, 8);
            const u32 channels = insn.Bits(72, 4);
            const u32 dimension = insn.Bits(61, 3);
            const u32 coord_count = dimension >= 4 ? 3U : dimension == 3 ? 2U : 1U;
            const u32 first_reserved = uses_uniform_bank ? 216U : 246U;
            if ((insn.words[2] & ~0xf00U) != 0x001e0000 || channels == 0 || dimension == 2 || dimension > 5 ||
                binding >= 18 || offset > 0x1fff || insn.Bits(59, 2) || dest >= first_reserved ||
                coordinate + coord_count > first_reserved)
                return fail(index, "native formatted surface load mode");
            if (binding >= 3 && !LowerGroupDisabled("tex_bindless")) {
                emit(0x4c98000000070000ULL | 246 | (u64{15} << 39) | (u64{offset} << 20) | (u64{binding} << 34));
                emit(base(0xeb00000000000000ULL) | (u64{coordinate} << 8) |
                     (u64{channels} << 20) | (u64{7} << 30) | (u64{dimension} << 33) | (u64{246} << 39));
                break;
            }
            if (result.required_surface_buffer != ~0U && result.required_surface_buffer != binding)
                return fail(index, "native surface descriptor buffer conflict");
            result.required_surface_buffer = binding;
            emit(base(0xeb00000000000000ULL) | (u64{coordinate} << 8) |
                (u64{channels} << 20) | (u64{dimension} << 33) | (u64{offset} << 36) | (u64{1} << 51));
            break;
        }
        case 0xb9b: { // SUST.P.1D_BUFFER/2D/3D.IGN, direct descriptor, channel mask at 72-75.
            const u32 binding = insn.Bits(54, 5), offset = insn.Bits(40, 14);
            const u32 data = insn.Bits(32, 8), coordinate = insn.Bits(24, 8);
            const u32 dimension = insn.Bits(61, 3);
            // Native and Maxwell share the dimension numbering (0 = 1D, 1 = 1D buffer, 3 = 2D...).
            // Bits 72-75 carry the channel mask, as Maxwell's at 20-23: the data registers hold the
            // selected channels, and the Maxwell SUST.P keeps the texel's other channels.
            const u32 channels = insn.Bits(72, 4);
            const u32 coord_count = dimension >= 4 ? 3U : dimension == 3 ? 2U : 1U;
            const u32 data_count = static_cast<u32>(std::popcount(channels));
            const u32 first_reserved = uses_uniform_bank ? 216U : 246U;
            if ((insn.words[2] >> 16) != 0x0010 || channels == 0 || dimension == 2 || dimension > 5 ||
                binding >= 18 || offset > 0x1fff || insn.Bits(59, 2) ||
                data + data_count > first_reserved || coordinate + coord_count > first_reserved)
                return fail(index, "native formatted surface store mode");
            if (binding >= 3 && !LowerGroupDisabled("tex_bindless")) {
                emit(0x4c98000000070000ULL | 246 | (u64{15} << 39) | (u64{offset} << 20) | (u64{binding} << 34));
                emit(0xeb20000000000000ULL | predicate | data | (u64{coordinate} << 8) |
                     (u64{channels} << 20) | (u64{dimension} << 33) | (u64{246} << 39));
                break;
            }
            if (result.required_surface_buffer != ~0U && result.required_surface_buffer != binding)
                return fail(index, "native surface descriptor buffer conflict");
            result.required_surface_buffer = binding;
            emit(0xeb20000000000000ULL | predicate | data | (u64{coordinate} << 8) |
                (u64{channels} << 20) | (u64{dimension} << 33) | (u64{offset} << 36) | (u64{1} << 51));
            break;
        }
        case 0x593: { // SUATOM.D.IGN.<op>, direct descriptor.
            const u32 binding = insn.Bits(54, 5), offset = insn.Bits(40, 14);
            const u32 data = insn.Bits(32, 8), coordinate = insn.Bits(24, 8);
            const u32 dimension = insn.Bits(61, 3), atom_op = insn.Bits(87, 4);
            const u32 coord_count = dimension >= 4 ? 3U : dimension == 3 ? 2U : 1U;
            const u32 first_reserved = uses_uniform_bank ? 216U : 246U;
            if ((insn.words[2] & ~0x07800000U) != 0x001ee000 || atom_op > 8 ||
                dimension == 2 || dimension > 5 || binding >= 18 || offset > 0x1fff ||
                insn.Bits(59, 2) || coordinate + coord_count > first_reserved ||
                (data >= first_reserved && data != 255) || (dest >= first_reserved && dest != 255))
                return fail(index, "native formatted surface atomic mode");
            if (binding >= 3 && !LowerGroupDisabled("tex_bindless")) {
                emit(0x4c98000000070000ULL | 246 | (u64{15} << 39) | (u64{offset} << 20) | (u64{binding} << 34));
                emit(base(0xea70000000000000ULL) | (u64{coordinate} << 8) | (u64{data} << 20) |
                     (u64{atom_op} << 29) | (u64{dimension} << 33) | (u64{246} << 39));
                break;
            }
            if (result.required_texture_buffer != ~0U && result.required_texture_buffer != binding)
                return fail(index, "native surface descriptor buffer conflict");
            result.required_texture_buffer = binding;
            emit(base(0xea00000000000000ULL) | (u64{coordinate} << 8) | (u64{data} << 20) |
                (u64{atom_op} << 29) | (u64{dimension} << 33) | (u64{offset} << 36));
            break;
        }
        case 0x301: // BREV register.
            if (insn.words[2] || insn.words[1] > 255) return fail(index, "native bit reverse mode");
            emit(base(0x3828000000000000ULL) | (u64{insn.words[1]} << 8) |
                (u64{1} << 39) | (u64{1} << 40));
            break;
        case 0x219: case 0xa19: case 0xc19: { // U32/S32 register, constant buffer (0xa19) or uniform (0xc19) shifts with a zero word outside the selected result.
            const u32 low = insn.Bits(24, 8), high = insn.Bits(64, 8);
            const u32 shift = opcode == 0xc19 ? uniform_register(insn.Bits(32, 8)) : opcode == 0xa19 ? operand(1, false) : insn.Bits(32, 8);
            const bool right = insn.Bits(76, 1) != 0, high_result = insn.Bits(80, 1) != 0;
            const u32 fmt = insn.Bits(73, 2);
            // SHF.R.S32.HI with low == RZ: arithmetic right shift (SHR.S32 Rd, high, shift).
            if (right && high_result && low == 255 && fmt == 2 && shift != ~0U &&
                (opcode == 0xa19 ? (valid_cbuf() && !insn.Bits(62, 2) && operand_error.empty()) : insn.words[1] <= 255) &&
                (insn.words[2] & ~(0x000118ffU | (opcode == 0xc19 ? 0x08000000U : 0U))) == 0x00000400U) {
                emit(base(0x5c28000000000000ULL) | (u64{high} << 8) | (u64{shift} << 20) |
                     (u64{insn.Bits(75, 1)} << 39) | (u64{1} << 48));
                break;
            }
            // SHF.R.U32 of the low word with a zero high word: a plain logical right shift.
            if (opcode != 0xa19 && right && !high_result && high == 255 && fmt == 3 && shift != ~0U &&
                insn.words[1] <= 255 &&
                (insn.words[2] & ~(0x000118ffU | (opcode == 0xc19 ? 0x08000000U : 0U))) == 0x00000600U) {
                emit(base(0x5c28000000000000ULL) | (u64{low} << 8) | (u64{shift} << 20));
                break;
            }
            if ((opcode == 0xa19 ? (!valid_cbuf() || insn.Bits(62, 2) || !operand_error.empty()) : insn.words[1] > 255) || fmt != 3 || shift == ~0U ||
                (insn.words[2] & ~(0x000118ffU | (opcode == 0xc19 ? 0x08000000U : 0U))) != 0x00000600U ||
                (right ? (!high_result || low != 255) : (high_result ? low != 255 : high != 255)))
                return fail(index, !operand_error.empty() ? operand_error : "native register shift mode");
            emit(base(right ? 0x5cf8000000000000ULL : 0x5bf8000000000000ULL) |
                (u64{right ? high : 255U} << 8) | (u64{shift} << 20) |
                (u64{right ? 255U : (high_result ? high : low)} << 39) | (u64{insn.Bits(75, 1)} << 50));
            break;
        }
        case 0x300: case 0xd00: { // FLO, including a uniform source.
            if ((insn.words[2] & ~(0x600U | (opcode == 0xd00 ? 0x08000000U : 0U))) != 0x000e0000U)
                return fail(index, "native leading bit mode");
            const u32 source = operand(1, false);
            emit(base(0x5c30000000000000ULL) | (u64{source} << 20) |
                (u64{insn.Bits(63, 1)} << 40) | (u64{insn.Bits(74, 1)} << 41) |
                (u64{insn.Bits(73, 1)} << 48));
            break;
        }
        case 0x309: case 0xd09: { // POPC, including a uniform source.
            if (insn.words[2] != (opcode == 0xd09 ? 0x08000000U : 0U))
                return fail(index, "native population count mode");
            const u32 source = operand(1, false);
            emit(base(0x5c08000000000000ULL) | (u64{source} << 20) | (u64{insn.Bits(63, 1)} << 40));
            break;
        }
        case 0x918:
            if (insn.words[1] || insn.words[2]) return fail(index, "native NOP mode");
            emit(0x50b0000000000f00ULL | predicate);
            break;
        case 0x992: { // MEMBAR.SC: preserve workgroup/device visibility.
            const u32 scope = insn.Bits(76, 3);
            if (insn.words[1] || insn.words[2] != (scope << 12) ||
                (scope != 0 && scope != 2 && scope != 3 && scope != 5))
                return fail(index, "native memory barrier scope");
            const u32 legacy_scope = scope == 0 ? 0 : scope == 2 ? 1 : scope == 3 ? 2 : 3;
            emit(0xef98000000000000ULL | predicate | (u64{legacy_scope} << 8));
            break;
        }
        case 0x9ab: // ERRBAR: wait for prior memory operations on the host backend.
            if (insn.words[1] || insn.words[2]) return fail(index, "native error barrier mode");
            emit(0xef98000000000000ULL | predicate | (u64{1} << 8));
            break;
        case 0xb1d: // BAR.SYNC 0, full workgroup; .DEFER_BLOCKING (bit 80) is a hint only.
            if (insn.words[1] || (insn.words[2] & ~0x00010000U) || native_predicate != 7)
                return fail(index, "native workgroup barrier mode");
            emit(0xf0a8000000000000ULL | predicate | (u64{1} << 43) |
                (u64{1} << 44) | (u64{1} << 39) | (u64{7} << 39));
            break;
        case 0x388: case 0x984: case 0x988: { // Shared memory load/store with scaled register offsets.
            const u32 width = insn.Bits(73, 3), stride = insn.Bits(78, 2);
            // LDS [Ra.Xn + URb + offset]: bit 91 adds a uniform register (bits 32-39). STS's form of
            // it (0x988) keeps the data in bits 32-39 and takes the uniform register from bits 64-69.
            const bool store = opcode != 0x984;
            const bool uniform_base = opcode != 0x388 && insn.Bits(91, 1);
            const u32 base_register =
                uniform_base ? uniform_register(opcode == 0x988 ? insn.Bits(64, 6) : insn.Bits(32, 8)) : 255U;
            const u32 mode_bits = (uniform_base ? 0x08000000U : 0U) | (opcode == 0x988 ? 0x3fU : 0U);
            if (width > 6 || (insn.words[2] & ~mode_bits) != ((width << 9) | (stride << 14)) ||
                (opcode == 0x984 && !uniform_base && insn.Bits(32, 8)) || (opcode == 0x988 && !uniform_base) ||
                base_register == ~0U)
                return fail(index, "native shared memory addressing mode");
            u32 address = insn.Bits(24, 8);
            if (stride && address != 255) {
                emit(0x3848000000000000ULL | predicate | 250 |
                    (u64{address} << 8) | (u64{stride + 1} << 20));
                address = 250;
            }
            if (base_register != 255) {
                emit(0x5c10000000000000ULL | predicate | 250 | (u64{address} << 8) | (u64{base_register} << 20));
                address = 250;
            }
            const u32 data = store ? insn.Bits(32, 8) : static_cast<u32>(dest);
            emit((store ? 0xef58000000000000ULL : 0xef48000000000000ULL) |
                predicate | data | (u64{address} << 8) | (u64{insn.Bits(40, 24)} << 20) |
                (u64{width} << 48));
            break;
        }
        case 0x23a: { // MOVM.16.MT88: transpose an 8x8 16-bit matrix held one row pair per lane.
            // Lane t holds row t/4, columns 2(t%4)..+1; the result is the transposed matrix in the
            // same layout, so each half comes from lane 8(t%4) + t/8 (+4) at half (t/4)%2.
            const u32 source = insn.Bits(24, 8);
            if (insn.words[1] || insn.words[2] || source >= 246 || dest >= 246)
                return fail(index, "native matrix move mode");
            emit(0xf0c8000000000000ULL | predicate | 246);                                        // laneid
            emit(0x0400000000000000ULL | predicate | 249 | (u64{246} << 8) | (u64{3} << 20));
            emit(0x3848000000000000ULL | predicate | 249 | (u64{249} << 8) | (u64{3} << 20));     // 8(t%4)
            emit(0x3828000000000000ULL | predicate | 247 | (u64{246} << 8) | (u64{3} << 20));     // t/8
            emit(0x5c10000000000000ULL | predicate | 249 | (u64{249} << 8) | (u64{247} << 20));
            emit(0xef10000000000000ULL | predicate | 247 | (u64{source} << 8) | (u64{249} << 20) |
                 (u64{1} << 29) | (u64{31} << 34) | (u64{7} << 48));
            emit(0x1c00000000000000ULL | predicate | 249 | (u64{249} << 8) | (u64{4} << 20));
            emit(0xef10000000000000ULL | predicate | 248 | (u64{source} << 8) | (u64{249} << 20) |
                 (u64{1} << 29) | (u64{31} << 34) | (u64{7} << 48));
            emit(0x3828000000000000ULL | predicate | 249 | (u64{246} << 8) | (u64{2} << 20));
            emit(0x0400000000000000ULL | predicate | 249 | (u64{249} << 8) | (u64{1} << 20));
            emit(0x3848000000000000ULL | predicate | 249 | (u64{249} << 8) | (u64{4} << 20));     // 0 or 16
            emit(0x5c28000000000000ULL | predicate | 247 | (u64{247} << 8) | (u64{249} << 20));
            emit(0x0400000000000000ULL | predicate | 247 | (u64{247} << 8) | (u64{0xffff} << 20));
            emit(0x5c28000000000000ULL | predicate | 248 | (u64{248} << 8) | (u64{249} << 20));
            emit(0x5c18000000000000ULL | predicate | dest | (u64{248} << 8) | (u64{247} << 20) | (u64{16} << 39));
            break;
        }
        case 0x23c: { // HMMA.16816.F16: D(16x8) = A(16x16) * B(16x8) + C, f16 fragments.
            // Lane t (group g = t/4, i = t%4): A regs hold rows g / g+8 at k 2i..2i+1 (a0, a1) and
            // 8+2i.. (a2, a3); B regs hold k 2i.. (b0) / 8+2i.. (b1) of column g; D holds rows
            // g / g+8 at columns 2i, 2i+1. Rebuilt from shuffles with HFMA2, accumulating in R252/R253.
            // The expansion is correct but large: title 4's 372-HMMA network takes the host driver
            // minutes to compile, once (the pipeline is cached). Rejecting the program instead left
            // Donkey Kong Bananza's whole scene flat lilac and Splatoon Raiders washed out, because the
            // compute pass that composes it never ran, so emulation is the default on desktop. Not
            // on Android, where the expansion ran Donkey Kong at about one frame a second on Adreno.
            // EDEN_NX2_TENSOR=fast uses the cooperative-matrix path, =stub makes every HMMA D = C,
            // =emulate emulates everywhere, and any other value (off, 0) rejects the program.
            const char* env_mode = std::getenv("EDEN_NX2_TENSOR");
            const std::string_view mode = env_mode ? env_mode : "";
#ifdef __ANDROID__
            constexpr bool emulate_by_default = false;
#else
            constexpr bool emulate_by_default = true;
#endif
            const bool emulate = env_mode ? mode == "emulate" : emulate_by_default;
            const u32 a = insn.Bits(24, 8), b = insn.Bits(32, 8), c = insn.Bits(64, 8);
            if ((insn.words[1] & ~0xffU) || (insn.words[2] & ~0x8ffU) > 0x800 || dest + 2 > 246 ||
                a + 4 > 246 || b + 2 > 246 || (c != 255 && c + 2 > 246))
                return fail(index, "native matrix multiply mode");
            if (mode == "stub") {
                for (u32 row = 0; row < 2; ++row) {
                    if (c == 255) mov_imm(static_cast<u32>(dest) + row, 0);
                    else if (c != dest) emit(0x5c98000000000000ULL | predicate | (dest + row) | (u64{15} << 39) | (u64{c + row} << 20));
                }
                break;
            }
            if (mode == "fast" && support_cooperative_matrix) {
                if (insn.Bits(12, 4) != 7)
                    return fail(index, "native matrix multiply requires unconditional participation");
                const u32 register_limit = uses_uniform_bank ? 216U : 246U;
                if ((insn.words[3] & 0xc00001ffU) || dest % 2 || a % 4 || b % 2 ||
                    (c != 255 && c % 2) || dest + 2 > register_limit ||
                    a + 4 > register_limit || b + 2 > register_limit ||
                    (c != 255 && c + 2 > register_limit))
                    return fail(index, "native matrix multiply encoding or register span");
                // Emit a single TENSOR_MUL_ADD instruction. The IR/SPIR-V backend stages the
                // fragments through Workgroup memory and lowers it to OpCoopMatrixMulAddNV.
                emit((0x5D3ULL << 52) | predicate |
                     (static_cast<u64>(c) << 39) |
                     (static_cast<u64>(b) << 20) |
                     (static_cast<u64>(a) << 8) |
                     static_cast<u64>(dest));
                break;
            }
            if (!emulate)
                return fail(index, "native matrix multiply (EDEN_NX2_TENSOR is not emulate)");
            if (hmma_f32_registers_free) {
                // The unit sums the eight products of one k group in f32 and rounds the sum to f16
                // once, so this keeps four f32 accumulators and converts after every eight products.
                // Accumulating with HFMA2 (below; a rounding per product) tints Splatoon Raiders'
                // whole scene yellow: the sums sit near the top of the f16 range. Also takes the
                // plain HMMA.1688 (depth 8) form, and needs an unpredicated instruction since the
                // emulation shuffles across the warp.
                const u32 form = insn.words[2] & ~0xffU;
                const u32 depth = form == 0 ? 8U : 16U;
                const u32 a_count = depth / 4, b_count = depth / 8;
                if (native_predicate != 7 || (form != 0 && form != 0x800) || (insn.words[1] & ~0xffU) ||
                    (dest & 1) || (a & (a_count - 1)) || a + a_count > 246 ||
                    (b & (b_count - 1)) || b + b_count > 246 || (c != 255 && (c & 1)))
                    return fail(index, "native half matrix multiply mode");
                const auto add = [&](u32 target, u32 lhs, u32 rhs) {
                    emit(0x5c10000000000000ULL | predicate | target | (u64{lhs} << 8) | (u64{rhs} << 20));
                };
                const auto shuffle_lane = [&](u32 target, u32 source, u32 lane) {
                    emit(0xef10000000000000ULL | predicate | target | (u64{source} << 8) |
                         (u64{lane} << 20) | (u64{1} << 29) | (u64{0x1f} << 34) | (u64{7} << 48));
                };
                const auto round_half = [&](u32 reg) {
                    emit(0x5ca8000000000000ULL | predicate | reg | (u64{1} << 8) |
                         (u64{2} << 10) | (u64{reg} << 20));
                };
                const auto fma = [&](u32 target, u32 lhs, u32 rhs) {
                    emit(0x5980000000000000ULL | predicate | target | (u64{lhs} << 8) |
                         (u64{rhs} << 20) | (u64{target} << 39));
                };
                // R240..R243: D rows g / g+8, columns 2i (even k) and 2i+1 (odd k), in f32.
                for (u32 row = 0; row < 2; ++row) {
                    for (u32 col = 0; col < 2; ++col) {
                        extract_half({c == 255 ? 255U : c + row, 0, false, false}, col, 240 + row * 2 + col);
                    }
                }
                emit(0xf0c8000000000000ULL | predicate | 250);                                    // laneid
                emit(0x0400000000000000ULL | predicate | 251 | (u64{250} << 8) | (u64{0x1c} << 20));
                emit(0x0400000000000000ULL | predicate | 252 | (u64{250} << 8) | (u64{3} << 20));
                emit(0x3848000000000000ULL | predicate | 252 | (u64{252} << 8) | (u64{3} << 20));  // 8(t%4)
                for (u32 pair = 0; pair < depth / 2; ++pair) {
                    mov_imm(253, pair & 3);
                    add(254, 252, 253);
                    add(253, 251, 253);                                                           // A lane 4g+i
                    shuffle_lane(244, a + (pair >= 4 ? 2 : 0), 253);
                    shuffle_lane(245, a + (pair >= 4 ? 3 : 1), 253);
                    shuffle_lane(246, b + pair / 4, 254);                                         // B lane 8(t%4)+i
                    mov_imm(253, 4);
                    add(254, 254, 253);
                    shuffle_lane(247, b + pair / 4, 254);
                    for (u32 half = 0; half < 2; ++half) {
                        extract_half({246, 0, false, false}, half, 253);
                        extract_half({247, 0, false, false}, half, 254);
                        for (u32 row = 0; row < 2; ++row) {
                            extract_half({244 + row, 0, false, false}, half, 250);
                            fma(240 + row * 2, 250, 253);
                            fma(241 + row * 2, 250, 254);
                        }
                    }
                    if ((pair & 3) == 3) {
                        for (u32 reg = 240; reg < 244; ++reg) {
                            round_half(reg);
                            if (pair + 1 < depth / 2) extract_half({reg, 2, false, false}, 0, reg);
                        }
                    }
                }
                for (u32 row = 0; row < 2; ++row) {
                    emit(0x5c18000000000000ULL | predicate | (dest + row) |
                         (u64{241 + row * 2} << 8) | (u64{240 + row * 2} << 20) | (u64{16} << 39));
                }
                break;
            }
            const auto shuffle = [&](u32 target, u32 source_reg) {
                emit(0xef10000000000000ULL | predicate | target | (u64{source_reg} << 8) | (u64{246} << 20) |
                     (u64{1} << 29) | (u64{31} << 34) | (u64{7} << 48));
            };
            const auto lane_a = [&](u32 i) { // 4g + i
                emit(0xf0c8000000000000ULL | predicate | 246);
                emit(0x0400000000000000ULL | predicate | 246 | (u64{246} << 8) | (u64{0x1c} << 20));
                if (i) emit(0x1c00000000000000ULL | predicate | 246 | (u64{246} << 8) | (u64{i} << 20));
            };
            const auto lane_b = [&](u32 add) { // 8(t%4) + add: column 2(t%4) (+1 when add >= 4)
                emit(0xf0c8000000000000ULL | predicate | 246);
                emit(0x0400000000000000ULL | predicate | 246 | (u64{246} << 8) | (u64{3} << 20));
                emit(0x3848000000000000ULL | predicate | 246 | (u64{246} << 8) | (u64{3} << 20));
                if (add) emit(0x1c00000000000000ULL | predicate | 246 | (u64{246} << 8) | (u64{add} << 20));
            };
            const auto hfma2 = [&](u32 accumulator, u32 swizzle_a, u32 pair) {
                emit(0x5d00000000000000ULL | predicate | accumulator | (u64{251} << 8) | (u64{pair} << 20) |
                     (u64{accumulator} << 39) | (u64{swizzle_a} << 47));
            };
            for (u32 row = 0; row < 2; ++row) {
                if (c == 255) mov_imm(252 + row, 0);
                else emit(0x5c98000000000000ULL | predicate | (252 + row) | (u64{15} << 39) | (u64{c + row} << 20));
            }
            for (u32 i = 0; i < 4; ++i) {
                for (u32 k_block = 0; k_block < 2; ++k_block) {
                    lane_b(i);
                    shuffle(247, b + k_block);
                    lane_b(4 + i);
                    shuffle(248, b + k_block);
                    // P0 = (B[2i][2t], B[2i][2t+1]), P1 = (B[2i+1][2t], B[2i+1][2t+1])
                    emit(0x0400000000000000ULL | predicate | 249 | (u64{247} << 8) | (u64{0xffff} << 20));
                    emit(0x5c18000000000000ULL | predicate | 249 | (u64{248} << 8) | (u64{249} << 20) | (u64{16} << 39));
                    emit(0x3828000000000000ULL | predicate | 250 | (u64{247} << 8) | (u64{16} << 20));
                    emit(0x0400000000000000ULL | predicate | 248 | (u64{248} << 8) | (u64{0xffff0000} << 20));
                    emit(0x5c10000000000000ULL | predicate | 250 | (u64{250} << 8) | (u64{248} << 20));
                    for (u32 row = 0; row < 2; ++row) {
                        lane_a(i);
                        shuffle(251, a + k_block * 2 + row);
                        hfma2(252 + row, 2, 249); // A.H0 broadcast * P0
                        hfma2(252 + row, 3, 250); // A.H1 broadcast * P1
                    }
                }
            }
            for (u32 row = 0; row < 2; ++row)
                emit(0x5c98000000000000ULL | predicate | (dest + row) | (u64{15} << 39) | (u64{252 + row} << 20));
            break;
        }
        case 0x83b: { // LDSM.16.M88.{1,2,4} (ldmatrix): 8x8 16-bit matrices from shared memory.
            // Lanes 8m..8m+7 give the row addresses of matrix m; lane t receives the 32 bits at
            // row t/4, byte (t%4)*4 of each matrix in Rd+m. Emulated with SHFL.IDX + LDS.32.
            const u32 count = 1U << insn.Bits(72, 2);
            const bool transpose = insn.Bits(78, 1) != 0;
            if (insn.Bits(72, 2) == 3 || (insn.words[2] & ~0x4300U) || insn.Bits(32, 8) ||
                dest + count > 246)
                return fail(index, "native matrix load mode");
            u32 address = insn.Bits(24, 8);
            const u64 offset = insn.Bits(40, 24);
            if (address != 255 && address >= dest && address < dest + count) {
                emit(0x5c10000000000000ULL | predicate | 253 | (u64{address} << 8) | (u64{255} << 20));
                address = 253;
            }
            if (transpose) {
                // .MT88: lane t receives stored rows 2(t%4) and 2(t%4)+1 at column t/4 (16 bits each).
                emit(0xf0c8000000000000ULL | predicate | 246);                                    // laneid
                emit(0x0400000000000000ULL | predicate | 247 | (u64{246} << 8) | (u64{3} << 20));
                emit(0x3848000000000000ULL | predicate | 247 | (u64{247} << 8) | (u64{1} << 20)); // row 2(t%4)
                emit(0x3828000000000000ULL | predicate | 248 | (u64{246} << 8) | (u64{2} << 20));
                emit(0x3848000000000000ULL | predicate | 248 | (u64{248} << 8) | (u64{1} << 20)); // byte 2(t/4)
                for (u32 matrix = 0; matrix < count; ++matrix) {
                    for (u32 half = 0; half < 2; ++half) {
                        emit(0x1c00000000000000ULL | predicate | 249 | (u64{247} << 8) |
                             (u64{matrix * 8 + half} << 20));
                        emit(0xef10000000000000ULL | predicate | 250 | (u64{address} << 8) | (u64{249} << 20) |
                             (u64{1} << 29) | (u64{31} << 34) | (u64{7} << 48));
                        emit(0x5c10000000000000ULL | predicate | 250 | (u64{250} << 8) | (u64{248} << 20));
                        emit(0xef48000000000000ULL | predicate | (251 + half) | (u64{250} << 8) |
                             (offset << 20) | (u64{2} << 48));                                  // LDS.U16
                    }
                    emit(0x5c18000000000000ULL | predicate | (dest + matrix) | (u64{252} << 8) |
                         (u64{251} << 20) | (u64{16} << 39));
                }
                break;
            }
            emit(0xf0c8000000000000ULL | predicate | 250);                                    // S2R laneid
            emit(0x3828000000000000ULL | predicate | 251 | (u64{250} << 8) | (u64{2} << 20)); // row
            emit(0x0400000000000000ULL | predicate | 250 | (u64{250} << 8) | (u64{3} << 20));
            emit(0x3848000000000000ULL | predicate | 250 | (u64{250} << 8) | (u64{2} << 20)); // column bytes
            for (u32 matrix = 0; matrix < count; ++matrix) {
                u32 lane = 251;
                if (matrix) {
                    emit(0x1c00000000000000ULL | predicate | 252 | (u64{251} << 8) | (u64{matrix * 8} << 20));
                    lane = 252;
                }
                emit(0xef10000000000000ULL | predicate | 253 | (u64{address} << 8) | (u64{lane} << 20) |
                     (u64{1} << 29) | (u64{31} << 34) | (u64{7} << 48));
                emit(0x5c10000000000000ULL | predicate | 253 | (u64{253} << 8) | (u64{250} << 20));
                emit(0xef48000000000000ULL | predicate | (dest + matrix) | (u64{253} << 8) |
                     (offset << 20) | (u64{4} << 48));
            }
            break;
        }
        case 0x919: case 0x9c3: { // S2R / S2UR thread, workgroup, tessellation and geometry invocation identities.
            const u32 special = insn.Bits(72, 8);
            if (insn.words[1] || insn.words[2] != (special << 8) ||
                // 17 (SR_INVOCATION_ID) and 29 (SR_PRIMITIVE_ID) also appear in tessellation and fragment stages;
                // 19 is SR_THREAD_KILL (helper invocation), which Maxwell's S2R reads the same way.
                (special != 0 && special != 17 && special != 19 && special != 29 && special != 30 && special != 31 &&
                 special != 33 && special != 34 && special != 35 &&
                 special != 37 && special != 38 && special != 39 &&
                 special != 56 && special != 57 && special != 58 && special != 59 && special != 60))
                return fail(index, "native special register");
            const u32 target = opcode == 0x9c3 ? uniform_register(static_cast<u32>(dest)) : static_cast<u32>(dest);
            if (target == ~0U) return fail(index, "native uniform special destination");
            emit(0xf0c8000000000000ULL | predicate | target | (u64{special} << 20));
            break;
        }
        case 0x28c: case 0x88c: { // UISETP, signed (bit 73) or unsigned, combined (bits 74-75) with UPn.
            const u32 output = insn.Bits(81, 3);
            const u32 a = uniform_register(insn.Bits(24, 8)), b = opcode == 0x88c ? 252U : uniform_register(insn.Bits(32, 8));
            const u32 combine = insn.Bits(87, 3), combine_op = insn.Bits(74, 2);
            if (output > 6 || insn.Bits(84, 3) != 7 || insn.Bits(72, 1) || combine_op == 3 ||
                insn.Bits(12, 4) != 7 || a == ~0U || b == ~0U)
                return fail(index, "native uniform comparison mode");
            // The combined UPn is swapped in from R239 bit 6-n, as Maxwell ISETP's Pc (UPT stays PT).
            const u32 temporary = 6 - output, combine_slot = combine == 7 ? 7U : 6 - combine;
            const u32 combine_mask = combine == 7 ? 0U : 1U << combine_slot;
            const u32 mask = (1U << temporary) | combine_mask;
            if (opcode == 0x88c) mov_imm(252, insn.words[1]);
            emit(0x38e8000000070000ULL | 253 | (u64{255} << 8) | (u64{mask} << 20));
            if (combine_mask) emit(0x38f0000000070000ULL | (u64{239} << 8) | (u64{combine_mask} << 20));
            emit(0x5b60000000070000ULL | 7 | (u64{temporary} << 3) |
                (u64{a} << 8) | (u64{b} << 20) | (u64{combine_slot} << 39) | (u64{insn.Bits(90, 1)} << 42) |
                (u64{combine_op} << 45) | (u64{insn.Bits(73, 1)} << 48) | (u64{insn.Bits(76, 3)} << 49));
            emit(0x38e8000000070000ULL | 239 | (u64{239} << 8) | (u64{1U << temporary} << 20));
            emit(0x38f0000000070000ULL | (u64{253} << 8) | (u64{mask} << 20));
            break;
        }
        case 0x287: case 0x887: { // USEL, UP0/UP1; preserve ordinary predicates.
            const u32 condition = insn.Bits(87, 3);
            const u32 target = uniform_register(static_cast<u32>(dest));
            const u32 a = uniform_register(insn.Bits(24, 8)), b = opcode == 0x887 ? 252U : uniform_register(insn.Bits(32, 8));
            if (condition > 6 || target == ~0U || a == ~0U || b == ~0U ||
                insn.Bits(12, 4) != 7 || (insn.words[2] & ~0x07800000U) != 0x08000000U)
                return fail(index, "native uniform select mode");
            if (opcode == 0x887 && index > 0 && insn.words[1] <= 0x7ffff &&
                code[index - 1].Bits(0, 12) == 0x88c && code[index - 1].Bits(12, 4) == 7 &&
                code[index - 1].Bits(24, 8) == insn.Bits(24, 8) && code[index - 1].Bits(81, 3) == condition &&
                code[index - 1].words[1] == insn.words[1] &&
                (code[index - 1].words[2] & ~(7U << 17)) == 0x0bf01070 &&
                (insn.words[2] & ~(7U << 23)) == 0x08000000) {
                // Preserve the unsigned clamp idiom (through any UPn) for indirect-table analysis.
                emit(0x3820000000070000ULL | target | (u64{a} << 8) |
                     (u64{insn.words[1]} << 20) | (u64{7} << 39));
                break;
            }
            if (opcode == 0x887) mov_imm(252, insn.words[1]);
            const u32 temporary = 6 - condition, mask = 1U << temporary;
            emit(0x38e8000000070000ULL | 253 | (u64{255} << 8) | (u64{mask} << 20));
            emit(0x38f0000000070000ULL | (u64{239} << 8) | (u64{mask} << 20));
            emit(0x5ca0000000070000ULL | target | (u64{a} << 8) | (u64{b} << 20) |
                (u64{temporary} << 39) | (u64{insn.Bits(90, 1)} << 42));
            emit(0x38f0000000070000ULL | (u64{253} << 8) | (u64{mask} << 20));
            break;
        }
        case 0x381: case 0x981: { // LDG.E of 8 to 128 bits, register or uniform 64-bit address.
            // Sizes as Maxwell's: U8, S8, U16, S16, 32, 64, 128.
            const u32 size = insn.Bits(73, 3);
            // LDG.E.STRONG.GPU desc[URn][Ra.64]: a load other workgroups' stores must reach (one
            // workgroup reads what another published). It becomes LDG.CG, which the translator
            // turns into a Coherent storage buffer: without it, AMD read stale lines from a
            // non-coherent cache (Pokopia's photo encoder wrote bands of garbage).
            const bool scoped_descriptor = opcode == 0x981 && insn.words[2] == 0x0c1ebd00;
            u32 address = insn.Bits(24, 8);
            if (size > 6 || (opcode == 0x381 && insn.Bits(32, 8)) ||
                (size == 5 && (dest & 1)) || (size == 6 && (dest & 3)))
                return fail(index, "native global load mode");
            if (opcode == 0x381) {
                // Bits 64-67 carry the reversed zero-fill predicate (0 = PT); bits 76-79 select cache behavior and ordering.
                if ((insn.words[2] & ~0xfe0fU) != 0x001e0100 || (address & 1) || address >= 246)
                    return fail(index, "native global load mode");
            } else if ((insn.words[2] & 0xffU) == 0 && insn.Bits(76, 1) && insn.Bits(90, 1) &&
                       !insn.Bits(62, 2)) {
                // desc[URn][Ra.64]: the uniform register picks a descriptor (cache policy and, for
                // bindless, the base), the address is the register pair. Maxwell has no descriptor,
                // so it is dropped and the pair is the address.
                if ((address & 1) || address >= 246)
                    return fail(index, "native global load descriptor address pair");
            } else {
                // The uniform base sits where a register source would (bits 32-37).
                const u32 uniform_address =
                    insn.Bits(38, 2) ? ~0U : uniform_register(insn.Bits(32, 6));
                if ((insn.words[2] & ~(0x04000000U | 0x3fU | 0xe00U | 0xf000U)) != 0x081e0100 ||
                    uniform_address == ~0U || (uniform_address & 1))
                    return fail(index, "native global load uniform addressing mode");
                if (address == 255) {
                    address = uniform_address;
                } else {
                    if (insn.Bits(90, 1) && ((address & 1) || address >= 246))
                        return fail(index, "native global load register address pair");
                    emit(0x5c10000000000000ULL | predicate | 250 | (u64{uniform_address} << 8) |
                         (u64{address} << 20) | (u64{1} << 47));
                    emit(0x5c10000000000000ULL | predicate | 251 | (u64{uniform_address + 1} << 8) |
                         (u64{insn.Bits(90, 1) ? address + 1 : 255} << 20) | (u64{1} << 43));
                    address = 250;
                }
            }
            const u32 load_pred = (7U - insn.Bits(64, 3)) | (insn.Bits(67, 1) << 3);
            const u32 n_regs = size < 4 ? 1U : 1U << (size - 4);
            const u64 ldg_body = 0xeed0000000000000ULL | dest | (u64{address} << 8) |
                (u64{insn.Bits(40, 24)} << 20) | (u64{1} << 45) |
                (u64{scoped_descriptor} << 46) | (u64{size} << 48);
            if (load_pred == 7) {
                emit(ldg_body | predicate);
            } else if (load_pred == 15) {
                if (dest != 255)
                    for (u32 r = 0; r < n_regs; ++r) mov_imm(dest + r, 0);
            } else {
                const u32 outer_pred = static_cast<u32>((predicate >> 16) & 0xf);
                if (outer_pred == 7) {
                    emit(ldg_body | (u64{load_pred} << 16));
                    if (dest != 255)
                        for (u32 r = 0; r < n_regs; ++r)
                            emit(0x0100000000000000ULL | (u64{load_pred ^ 8U} << 16) | (dest + r) | (u64{15} << 12));
                } else {
                    if (guarded_uniform || output_mask)
                        return fail(index, "native predicated global load mode");
                    save_predicate(1U << 6);
                    emit(0x38a0000000070000ULL | 252 | (u64{255} << 8) | (u64{0x7ffff} << 20) |
                         (u64{1} << 56) | (u64{outer_pred ^ 8U} << 39));
                    emit(0x38a0000000070000ULL | 254 | (u64{255} << 8) | (u64{0x7ffff} << 20) |
                         (u64{1} << 56) | (u64{load_pred ^ 8U} << 39));
                    emit(0x5be0000000070000ULL | 255 | (u64{252} << 8) | (u64{254} << 20) |
                         (u64{0xc0} << 28) | (u64{3} << 36) | (u64{255} << 39) | (u64{6} << 48));
                    emit(ldg_body | (u64{6} << 16));
                    if (dest != 255) {
                        emit(0x5be0000000070000ULL | 255 | (u64{252} << 8) | (u64{254} << 20) |
                             (u64{0x30} << 28) | (u64{3} << 36) | (u64{255} << 39) | (u64{6} << 48));
                        for (u32 r = 0; r < n_regs; ++r)
                            emit(0x0100000000000000ULL | (u64{6} << 16) | (dest + r) | (u64{15} << 12));
                    }
                    restore_predicate(1U << 6);
                }
            }
            break;
        }
        case 0x386: case 0x986: { // Global store of 32/64/128 bits, 64-bit address.
            u32 data = insn.Bits(32, 8);
            const u32 size = insn.Bits(73, 3);
            if (size > 6 ||
                (data != 255 && ((size == 5 && (data & 1)) || (size == 6 && (data & 3)) ||
                                 data + (size < 4 ? 1U : 1U << (size - 4)) > 246)))
                return fail(index, "native global store size");
            if (data == 255 && size > 4) {
                // Zeros wider than one register: store from zeroed scratch registers (aligned to the
                // access: R248-R251 for 128 bits, R250-R251 for 64).
                data = size == 6 ? 248 : 250;
                for (u32 i = 0; i < (1U << (size - 4)); ++i) mov_imm(data + i, 0);
            }
            u32 address = insn.Bits(24, 8);
            bool extended = insn.Bits(72, 1) != 0;
            if (opcode == 0x986 && insn.Bits(90, 1) && insn.Bits(76, 1) && !insn.Bits(79, 1) &&
                address != 255) {
                // desc[URn][Ra.64]: as the load, the uniform register picks a descriptor and the
                // address is the register pair; Maxwell has no descriptor, so it is dropped.
                if ((address & 1) || address >= 254)
                    return fail(index, "native global store descriptor address pair");
            } else if (opcode == 0x986) {
                const u32 uniform_address = uniform_register(insn.Bits(64, 6));
                if ((insn.words[2] & ~(0x04000000U | 0x3fU | 0xe00U)) != 0x0810a100 ||
                    uniform_address == ~0U || (uniform_address & 1) || !extended)
                    return fail(index, "native global store uniform addressing mode");
                if (address == 255) address = uniform_address;
                else {
                    if (insn.Bits(90, 1) && ((address & 1) || address >= 254))
                        return fail(index, "native global store register address pair");
                    emit(0x5c10000000000000ULL | predicate | 250 | (u64{uniform_address} << 8) |
                        (u64{address} << 20) | (u64{1} << 47));
                    emit(0x5c10000000000000ULL | predicate | 251 | (u64{uniform_address + 1} << 8) |
                        (u64{insn.Bits(90, 1) ? address + 1 : 255} << 20) | (u64{1} << 43));
                    address = 250;
                }
            } else if ((insn.words[2] & ~0xe00U) != 0x0010a100) {
                return fail(index, "native global store register addressing mode");
            }
            emit(0xeed8000000000000ULL | predicate | data |
                (u64{address} << 8) | (u64{insn.Bits(40, 24)} << 20) |
                (u64{extended} << 45) | (u64{size} << 48));
            break;
        }
        case 0x95b: // Fragment discard; execution predicate is preserved.
            if (insn.words[1] || insn.words[2] != 0x03800000)
                return fail(index, "native fragment discard mode");
            emit(0xe33000000000000fULL | predicate);
            break;
        case 0x305: case 0xb05: case 0xd05: { // F2I NTZ, register/constant-buffer/uniform source
            const u32 mode = insn.words[2] & ~(opcode == 0xd05 ? 0x08000000U : 0U);
            // F16 source: bit 72 signs the result as in the other forms, bits 60-61 pick H0/H1.
            const bool half = opcode == 0x305 && (mode & ~0x100U) == 0x0010f000;
            // 16 bits, unsigned or signed (bit 72); Maxwell's F2I saturates to either range.
            const bool small = (mode & ~0xc100U) == 0x00212800;
            const bool byte = (mode & ~0x1c100U) == 0x00202000;
            const bool word = (mode & ~0x1c100U) == 0x00203000;
            const bool extended_word =
                word && (insn.Bits(78, 2) == 2 || (insn.Bits(78, 2) == 3 && !insn.Bits(80, 1)));
            // Bits 62 and 63 are the source's abs and negate, applied before the conversion.
            const bool absolute = insn.Bits(62, 1) != 0, negate = insn.Bits(63, 1) != 0;
            if ((!half && !small && !byte && !word) || (half && (absolute || negate)) ||
                ((byte || small || extended_word) &&
                 (insn.Bits(24, 8) || (insn.words[3] & 0xc00001ffU) ||
                  insn.Bits(91, 1) != static_cast<u32>(opcode == 0xd05))) ||
                (opcode != 0xb05 && (insn.words[1] & (half ? 0x2fffff00U : 0x3fffff00U))) ||
                (opcode == 0xd05 && uniform_register(insn.Bits(32, 8)) == ~0U)) {
                return fail(index, "native float-to-integer conversion mode");
            }
            const bool is_signed = insn.Bits(72, 1);
            u32 source = materialize(opcode == 0xb05 ? 2 : opcode == 0xd05 ? 3 : 0, insn.Bits(32, 8), 252,
                                     absolute, negate);
            if (half) {
                extract_half({source, insn.Bits(60, 1) ? 3U : 2U, false, false}, 0, 252);
                source = 252;
            }
            if (byte) {
                emit(0x5800000000000000ULL | predicate | 250 | (u64{source} << 8) |
                     (u64{source} << 20) | (u64{7} << 39) | (u64{7} << 48));
                emit(0x5c40000000000000ULL | predicate | 250 | (u64{source} << 8) |
                     (u64{250} << 20) | (u64{7} << 48));
                mov_imm(252, is_signed ? 0xc3000000U : 0U);
                emit(0x5c60000000000000ULL | predicate | 250 | (u64{250} << 8) |
                     (u64{252} << 20) | (u64{15} << 39));
                mov_imm(252, is_signed ? 0x42fe0000U : 0x437f0000U);
                emit(0x5c60000000000000ULL | predicate | 250 | (u64{250} << 8) |
                     (u64{252} << 20) | (u64{7} << 39));
                source = 250;
            } else if (!is_signed) {
                // Clear NaNs without consuming a guest predicate. Clamp the
                // conversion below 2^32, retaining an overflow mask for saturation.
                emit(0x5800000000000000ULL | predicate | 250 | (u64{source} << 8) |
                     (u64{source} << 20) | (u64{7} << 39) | (u64{7} << 48));
                emit(0x5c40000000000000ULL | predicate | 250 | (u64{source} << 8) |
                     (u64{250} << 20) | (u64{7} << 48));
                if (!small && !byte) {
                mov_imm(252, 0x4f800000);
                emit(0x5800000000000000ULL | predicate | 251 | (u64{250} << 8) |
                     (u64{252} << 20) | (u64{7} << 39) | (u64{6} << 48));
                mov_imm(252, 0x4f7fffff);
                emit(0x5c60000000000000ULL | predicate | 250 | (u64{250} << 8) |
                     (u64{252} << 20) | (u64{7} << 39));
                }
                source = 250;
            }
            emit(base(0x5cb0000000000000ULL) | (u64{byte ? 0U : small ? 1U : 2U} << 8) | (u64{2} << 10) |
                 (u64{is_signed} << 12) | (u64{source} << 20) |
                 (u64{insn.Bits(78, 2)} << 39) | (u64{insn.Bits(80, 1)} << 44));
            if (!is_signed && !small && !byte) {
                emit(base(0x5c40000000000000ULL) | (dest << 8) | (u64{251} << 20) |
                     (u64{1} << 41) | (u64{7} << 48));
            }
            break;
        }
        case 0x370: { // TXQ.B texture dimensions on a handle in a register (bindless).
            if (insn.Bits(72, 4) == 0 || insn.Bits(72, 4) > 3 || insn.Bits(76, 14) ||
                insn.Bits(91, 1) || dest >= 254 || (insn.Bits(72, 4) == 3 && (dest & 1)))
                return fail(index, "native texture dimension query mode");
            // Maxwell's TXQ (b) takes the handle from the register and one more for the LOD.
            emit(0xdf50000000000000ULL | predicate | dest | (u64{insn.Bits(24, 8)} << 8) |
                 (u64{1} << 22) | (u64{insn.Bits(72, 4)} << 31) | (u64{insn.Bits(90, 1)} << 49));
            break;
        }
        case 0xb6f: { // TXQ texture dimensions, one or two packed scalar pairs across Rd / Rd2.
            const u32 mask = insn.Bits(72, 4), second_dest = insn.Bits(64, 8);
            const u32 lo_mask = mask & 0x3U, hi_mask = mask & 0xcU;
            const u32 binding = insn.Bits(54, 5), offset = insn.Bits(40, 14);
            u32 src_a = insn.Bits(24, 8);
            const bool single_hi = !lo_mask && (hi_mask == 4 || hi_mask == 8) && second_dest == 255;
            if (insn.Bits(59, 5) || mask == 0 || insn.Bits(76, 14) || insn.Bits(91, 1) ||
                binding >= 18 || offset > 0x1fff)
                return fail(index, "native texture dimension query mode");
            if (single_hi) {
                if (dest >= 254) return fail(index, "native texture dimension query mode");
            } else {
                if ((hi_mask && second_dest == 255) || (!hi_mask && second_dest != 255) ||
                    (lo_mask && dest >= 255) || (lo_mask == 3 && ((dest & 1) || dest >= 254)) ||
                    (hi_mask && second_dest >= 255) || (hi_mask == 0xcU && ((second_dest & 1) || second_dest >= 254)))
                    return fail(index, "native texture dimension query mode");
            }
            if (binding >= 3 || (result.required_texture_buffer != ~0U && result.required_texture_buffer != binding)) {
                const u32 limit = uses_uniform_bank ? 216U : 246U;
                const u32 lo_count = static_cast<u32>(std::popcount(lo_mask));
                const u32 hi_count = static_cast<u32>(std::popcount(hi_mask));
                if (LowerGroupDisabled("tex_bindless") || (src_a != 255 && src_a >= limit) ||
                    (dest != 255 && dest + (single_hi ? 1U : lo_count) > limit) ||
                    (!single_hi && second_dest != 255 && second_dest + hi_count > limit))
                    return fail(index, "native texture descriptor buffer conflict");
                const auto copy = [&](u32 target, u32 source) {
                    emit(0x5c98000000000000ULL | predicate | target | (u64{15} << 39) | (u64{source} << 20));
                };
                // Load descriptor handle from c[binding][offset] into R246 and LOD into R247; emit a single TXQ.B so
                // 3D queries (mask & 4) retain full 3D type across lo/hi destinations.
                emit(0x4c98000000070000ULL | 246 | (u64{15} << 39) | (u64{offset} << 20) | (u64{binding} << 34));
                copy(247, src_a);
                emit(0xdf50000000000000ULL | predicate | 250 | (u64{246} << 8) | (u64{1} << 22) |
                     (u64{mask} << 31) | (u64{insn.Bits(90, 1)} << 49));
                if (single_hi) {
                    if (dest != 255) copy(static_cast<u32>(dest), 250);
                } else {
                    u32 out_i = 0;
                    for (u32 i = 0; i < lo_count; ++i, ++out_i)
                        if (dest != 255) copy(static_cast<u32>(dest) + i, 250 + out_i);
                    for (u32 i = 0; i < hi_count; ++i, ++out_i)
                        if (second_dest != 255) copy(second_dest + i, 250 + out_i);
                }
                break;
            }
            result.required_texture_buffer = binding;
            if (single_hi) {
                emit(0xdf48000000000000ULL | predicate | dest | (u64{src_a} << 8) |
                     (u64{1} << 22) | (u64{hi_mask} << 31) | (u64{offset} << 36) |
                     (u64{insn.Bits(90, 1)} << 49));
                break;
            }
            if (lo_mask && hi_mask && src_a != 255 && (src_a == dest || (lo_mask == 3 && src_a == dest + 1))) {
                emit(0x5c98000000000000ULL | predicate | 250 | (u64{15} << 39) | (u64{src_a} << 20));
                src_a = 250;
            }
            if (lo_mask) {
                emit(0xdf48000000000000ULL | predicate | dest | (u64{src_a} << 8) |
                     (u64{1} << 22) | (u64{lo_mask} << 31) | (u64{offset} << 36) |
                     (u64{insn.Bits(90, 1)} << 49));
            }
            if (hi_mask) {
                emit(0xdf48000000000000ULL | predicate | second_dest | (u64{src_a} << 8) |
                     (u64{1} << 22) | (u64{hi_mask} << 31) | (u64{offset} << 36) |
                     (u64{insn.Bits(90, 1)} << 49));
            }
            break;
        }
        case 0xf66: { // TLD.SCR.LZ with the handle in a uniform register (bit 91).
            // Maxwell TLD.B with the coordinates in R250.. (x | y, layer, x | y or x, y | z over Ra
            // and Rb) and the handle in R246. The uniform registers make the native limit R216.
            const u32 handle = uniform_register(insn.Bits(40, 6));
            const u32 mask = insn.Bits(72, 4), second_dest = insn.Bits(64, 8);
            const u32 source_a = insn.Bits(24, 8), source_b = insn.Bits(32, 8);
            const u32 dimension = insn.Bits(61, 3);
            const bool array = dimension == 5, volume = dimension == 2;
            const bool split = second_dest != 255;
            const u32 components = static_cast<u32>(std::popcount(mask));
            const u32 limit = uses_uniform_bank ? 216U : 246U;
            if (handle == ~0U || handle == 255 || insn.Bits(46, 13) || !insn.Bits(91, 1) ||
                !insn.Bits(60, 1) || insn.Bits(59, 1) || insn.Bits(76, 5) || insn.Bits(81, 3) != 7 ||
                insn.Bits(87, 3) != 1 || (dimension != 0 && dimension != 1 && !array && !volume) ||
                mask == 0 || ((array || volume) && source_a + 1 >= limit) ||
                (dest != 255 && dest + (split ? std::min(components, 2U) : components) > limit) ||
                (split && components > 2 && second_dest + components - 2 > limit))
                return fail(index, "native bindless texel fetch mode");
            const auto copy = [&](u32 target, u32 source) {
                emit(0x5c98000000000000ULL | predicate | target | (u64{15} << 39) | (u64{source} << 20));
            };
            copy(250, source_a);
            if (array || volume) copy(251, source_a + 1);
            if (dimension != 0) copy(array || volume ? 252 : 251, source_b);
            copy(246, handle);
            emit(0xdd00000000000000ULL | predicate | 250 | (u64{250} << 8) | (u64{246} << 20) |
                 (u64{array ? 3U : volume ? 4U : dimension == 0 ? 0U : 2U} << 28) | (u64{mask} << 31) |
                 (u64{insn.Bits(90, 1)} << 49) | (u64{7} << 51));
            for (u32 i = 0; i < components; ++i) {
                const u32 target = !split || i < 2 ? (dest == 255 ? 255U : static_cast<u32>(dest) + i)
                                                   : second_dest + (i - 2);
                if (target != 255) copy(target, 250 + i);
            }
            break;
        }
        case 0xb66: { // TLD.SCR.LZ, direct texel fetch
            if ((insn.words[2] & ~0xffU) == 0x059e8700U) {
                const u32 binding = insn.Bits(54, 5), offset = insn.Bits(40, 14);
                const u32 a = insn.Bits(24, 8), b = insn.Bits(32, 8);
                const u32 high = insn.Bits(64, 8), limit = uses_uniform_bank ? 216U : 246U;
                if (insn.Bits(59, 5) != 6 || binding >= 18 || offset > 0x1fff ||
                    a + 1 >= limit || b >= limit || (dest != 255 && dest >= limit) ||
                    (high != 255 && high >= limit) ||
                    (result.required_texture_buffer != ~0U && result.required_texture_buffer != binding))
                    return fail(index, "native half explicit texel fetch mode");
                result.required_texture_buffer = binding;
                for (u32 i = 0; i < 2; ++i)
                    emit(0x5c98000000000000ULL | predicate | (250 + i) |
                         (u64{15} << 39) | (u64{a + i} << 20));
                emit(0x5c98000000000000ULL | predicate | 246 | (u64{15} << 39) | (u64{b} << 20));
                emit(0xdc00000000000000ULL | predicate | 250 | (u64{250} << 8) | (u64{246} << 20) |
                     (u64{2} << 28) | (u64{7} << 31) | (u64{offset} << 36) |
                     (u64{1} << 49) | (u64{7} << 51) | (u64{1} << 55));
                const auto pack = [&](u32 target, u32 low, u32 upper) {
                    if (target == 255) return;
                    emit(0x5ca8000000000000ULL | predicate | 246 | (u64{1} << 8) |
                         (u64{2} << 10) | (u64{low} << 20));
                    emit(0x5ca8000000000000ULL | predicate | 247 | (u64{1} << 8) |
                         (u64{2} << 10) | (u64{upper} << 20));
                    emit(0x5c18000000000000ULL | predicate | target | (u64{247} << 8) |
                         (u64{246} << 20) | (u64{16} << 39));
                };
                pack(static_cast<u32>(dest), 250, 251);
                pack(high, 252, 255);
                break;
            }
            if (insn.Bits(87, 3) == 3) { // TLD.SCR.LL (explicit LOD), 2D or ARRAY_2D, FP32/INT32
                const u32 mask = insn.Bits(72, 4), second_dest = insn.Bits(64, 8);
                const u32 dimension = insn.Bits(61, 3);
                const bool array = dimension == 5;
                const u32 a = insn.Bits(24, 8), b = insn.Bits(32, 8);
                const u32 binding = insn.Bits(54, 5), offset = insn.Bits(40, 14);
                const u32 components = static_cast<u32>(std::popcount(mask));
                const u32 limit = uses_uniform_bank ? 216U : 246U;
                const bool split = second_dest != 255;
                if (!insn.Bits(60, 1) || insn.Bits(59, 1) || (dimension != 1 && !array) ||
                    mask == 0 || insn.Bits(76, 5) || insn.Bits(81, 3) != 7 || insn.Bits(91, 1) ||
                    binding >= 18 || offset > 0x1fff ||
                    a + 1 >= limit || (array ? b + 1 : b) >= limit ||
                    (dest != 255 && dest + (split ? std::min(components, 2U) : components) > limit) ||
                    (split && components > 2 && second_dest + (components - 2) > limit) ||
                    (result.required_texture_buffer != ~0U && result.required_texture_buffer != binding))
                    return fail(index, "native explicit-LOD texel fetch mode");
                result.required_texture_buffer = binding;
                const auto copy = [&](u32 target, u32 source) {
                    emit(0x5c98000000000000ULL | predicate | target | (u64{15} << 39) | (u64{source} << 20));
                };
                copy(250, a);
                copy(251, a + 1);
                if (array) copy(252, b);
                copy(246, array ? b + 1 : b);
                emit(0xdc00000000000000ULL | predicate | 250 | (u64{250} << 8) | (u64{246} << 20) |
                     (u64{array ? 3U : 2U} << 28) | (u64{mask} << 31) | (u64{offset} << 36) |
                     (u64{insn.Bits(90, 1)} << 49) | (u64{7} << 51) | (u64{1} << 55));
                for (u32 i = 0; i < components; ++i) {
                    const u32 target = !split || i < 2 ? (dest == 255 ? 255U : static_cast<u32>(dest) + i)
                                                       : second_dest + (i - 2);
                    if (target != 255) copy(target, 250 + i);
                }
                break;
            }
            u32 mask = insn.Bits(72, 4);
            const u32 dimension = insn.Bits(61, 3);
            const bool array = dimension == 5;
            const bool volume = dimension == 2;
            u32 source_a = insn.Bits(24, 8), source_b = insn.Bits(32, 8);
            u32 second_dest = insn.Bits(64, 8);
            // TLDS has no single-register R+B or G+B swizzle (Hyrule Warriors fetches G+B): fetch
            // alpha too, as the three-channel form, into scratch R246.
            if (second_dest == 255 && (mask == 5 || mask == 6)) {
                mask |= 8;
                second_dest = 246;
            }
            const bool split = second_dest != 255;
            constexpr std::array<u32, 8> rg_masks{1, 2, 4, 8, 3, 9, 10, 12};
            constexpr std::array<u32, 5> rgba_masks{7, 11, 13, 14, 15};
            u32 swizzle = ~0U;
            if (split) {
                for (u32 i = 0; i < rgba_masks.size(); ++i) if (rgba_masks[i] == mask) swizzle = i;
            } else {
                for (u32 i = 0; i < rg_masks.size(); ++i) if (rg_masks[i] == mask) swizzle = i;
            }
            if (!insn.Bits(60, 1) || (dimension != 0 && dimension != 1 && !array && !volume) ||
                swizzle == ~0U || insn.Bits(76, 3) || insn.Bits(80, 1) ||
                insn.Bits(81, 3) != 7 || insn.Bits(87, 3) != 1 ||
                insn.Bits(59, 1) ||
                insn.Bits(40, 14) > 0x1fff || insn.Bits(54, 5) >= 18 ||
                dest == 255 || (mask & (mask - 1) && ((dest & 1) || dest >= 254)) ||
                (split && mask == 15 && ((second_dest & 1) || second_dest >= 254)) ||
                (array && ((source_a & 1) || source_a >= 249)) ||
                (volume && ((source_a & 1) || source_a >= 254))) {
                return fail(index, "native texel fetch mode or descriptor binding");
            }
            const u32 binding = insn.Bits(54, 5);
            if (binding >= 3 || (result.required_texture_buffer != ~0U && result.required_texture_buffer != binding)) {
                if (insn.Bits(79, 1) || LowerGroupDisabled("tex_bindless"))
                    return fail(index, "native half texel fetch descriptor buffer conflict");
                const auto copy = [&](u32 target, u32 source) {
                    emit(0x5c98000000000000ULL | predicate | target | (u64{15} << 39) |
                         (u64{source} << 20));
                };
                copy(250, source_a);
                if (array || volume) {
                    copy(251, source_a + 1);
                    copy(252, source_b);
                } else if (dimension == 1) {
                    copy(251, source_b);
                }
                emit(0x4c98000000070000ULL | 246 | (u64{15} << 39) |
                     (u64{insn.Bits(40, 14)} << 20) | (u64{binding} << 34));
                emit(0xdd00000000000000ULL | predicate | 250 | (u64{250} << 8) |
                     (u64{246} << 20) | (u64{array ? 3U : volume ? 4U : dimension == 0 ? 0U : 2U} << 28) |
                     (u64{mask} << 31) | (u64{insn.Bits(90, 1)} << 49) | (u64{7} << 51));
                const u32 count = static_cast<u32>(std::popcount(mask));
                for (u32 i = 0; i < count; ++i) {
                    copy(split && i >= 2 ? second_dest + i - 2 : static_cast<u32>(dest) + i,
                         250 + i);
                }
                break;
            }
            result.required_texture_buffer = binding;
            if (array) {
                emit(0x5c98000000000000ULL | predicate | 250 | (u64{15} << 39) | (u64{source_a + 1} << 20));
                emit(0x5c98000000000000ULL | predicate | 251 | (u64{15} << 39) | (u64{source_b} << 20));
                source_b = 250;
            }
            // Native bit 79 (.F16) packs results as half2 pairs; TLDS encodes F32 as bit 59 = 1.
            emit((0xda00000000000000ULL ^ (u64{insn.Bits(79, 1)} << 59)) | predicate | dest | (u64{source_a} << 8) |
                 (u64{source_b} << 20) | (u64{second_dest} << 28) |
                 (u64{insn.Bits(40, 14)} << 36) | (u64{insn.Bits(90, 1)} << 49) |
                 (u64{swizzle} << 50) | (u64{array ? 8U : volume ? 7U : dimension == 0 ? 0U : 2U} << 53));
            break;
        }
        case 0x91a: // DEPBAR.LE SBn, count{, mask}: scoreboard waits, represented by IR data dependencies.
            // Any scoreboard (bits 44-46), count (38-43) and set of further scoreboards to wait on
            // (32-37): Pokopia's night compute shaders wait with DEPBAR.LE SB0, 0x0, {3,2,1}.
            if (insn.words[0] != 0x791a || (insn.words[1] & ~0x7fffU) != 0x8000 || insn.words[2]) {
                return fail(index, "native dependency barrier mode");
            }
            break;
        case 0xb69: { // TMML (LOD query), 2D. Results are 8.8 fixed point, as on Maxwell.
            const u32 mask = insn.Bits(72, 4), second_dest = insn.Bits(64, 8);
            const u32 source_a = insn.Bits(24, 8), source_b = insn.Bits(32, 8);
            const u32 binding = insn.Bits(54, 5);
            if (insn.Bits(61, 3) != 1 || insn.Bits(76, 4) || insn.Bits(80, 10) || insn.Bits(59, 1) ||
                insn.Bits(40, 14) > 0x1fff || binding >= 18 || mask == 0 || source_a >= 246 ||
                (result.required_texture_buffer != ~0U && result.required_texture_buffer != binding))
                return fail(index, "native texture LOD query mode");
            result.required_texture_buffer = binding;
            // Coordinates: (Ra, Ra+1) when Rb is RZ, else (Ra, Rb).
            emit(0x5c98000000000000ULL | predicate | 250 | (u64{15} << 39) | (u64{source_a} << 20));
            emit(0x5c98000000000000ULL | predicate | 251 | (u64{15} << 39) |
                 (u64{source_b == 255 ? source_a + 1 : source_b} << 20));
            emit(0xdf58000000000000ULL | predicate | 250 | (u64{250} << 8) | (u64{255} << 20) |
                 (u64{2} << 28) | (u64{mask} << 31) | (u64{insn.Bits(40, 14)} << 36) |
                 (u64{insn.Bits(90, 1)} << 49));
            const u32 components = static_cast<u32>(std::popcount(mask));
            const bool split = second_dest != 255;
            for (u32 i = 0; i < components; ++i) {
                u32 target = 255;
                if (!split || i < 2) target = dest == 255 ? 255U : static_cast<u32>(dest) + i;
                else target = second_dest + (i - 2);
                if (target != 255)
                    emit(0x5c98000000000000ULL | predicate | target | (u64{15} << 39) | (u64{250 + i} << 20));
            }
            break;
        }
        case 0xb63: { // TLD4 (gather), 2D or ARRAY_2D without depth compare; component at bits 87-88.
            const u32 mask = insn.Bits(72, 4), second_dest = insn.Bits(64, 8);
            const u32 source_a = insn.Bits(24, 8), source_b = insn.Bits(32, 8);
            const u32 binding = insn.Bits(54, 5);
            const u32 dimension = insn.Bits(61, 3);
            const bool array = dimension == 5;
            const u32 coords = array ? 3U : 2U;
            const u32 offset_mode = insn.Bits(76, 2);
            const u32 extra = offset_mode == 1 ? 1U : offset_mode == 2 ? 2U : 0U;
            const u32 operands = coords + extra;
            const u32 in_a = operands <= 4 ? (operands + 1) / 2 : coords;
            const u32 components = static_cast<u32>(std::popcount(mask));
            const bool split = second_dest != 255;
            const u32 scratch_start = uses_uniform_bank ? 216U : 246U;
            const u32 first_outputs = split ? std::min(2U, components) : components;
            // The operand split below is the .SCR packing (bit 60). Bits 78-80 are the depth
            // compare and the .F16 precision field (Mesa NAK, sm70_encode.rs); bit 91 has no
            // known meaning on this form. Anything else is rejected rather than lowered as if
            // the bits were clear.
            if ((dimension != 1 && dimension != 5) || offset_mode == 3 || !insn.Bits(60, 1) || insn.Bits(78, 3) ||
                insn.Bits(91, 1) || insn.Bits(81, 3) != 7 || insn.Bits(59, 1) ||
                insn.Bits(40, 14) > 0x1fff || binding >= 18 || insn.Bits(89, 1) || mask == 0 ||
                (source_a != 255 && source_a + in_a > scratch_start) ||
                (source_b != 255 && source_b + operands - in_a > scratch_start) ||
                (dest != 255 && dest + first_outputs > scratch_start) ||
                (split && components > 2 && second_dest + components - 2 > scratch_start) ||
                (result.required_texture_buffer != ~0U && result.required_texture_buffer != binding))
                return fail(index, "native texture gather mode");
            result.required_texture_buffer = binding;
            // Native operands split across Ra/Rb; Maxwell takes contiguous coordinates and
            // a separate register list for AOFFI's one or PTP's two packed offset words.
            for (u32 i = 0; i < operands; ++i) {
                const u32 first = i < in_a ? source_a : source_b;
                const u32 source = first == 255 ? 255U : first + (i < in_a ? i : i - in_a);
                const u32 target = i < coords ? 250 + i : 246 + (i - coords);
                emit(0x5c98000000000000ULL | predicate | target | (u64{15} << 39) |
                     (u64{source} << 20));
            }
            emit(0xc800000000000000ULL | predicate | 250 | (u64{250} << 8) |
                  (u64{offset_mode == 0 ? 255U : 246U} << 20) |
                  (u64{array ? 3U : 2U} << 28) | (u64{mask} << 31) | (u64{insn.Bits(40, 14)} << 36) |
                  (u64{insn.Bits(90, 1)} << 49) | (u64{7} << 51) |
                  (u64{offset_mode} << 54) | (u64{insn.Bits(87, 2)} << 56));
            for (u32 i = 0; i < components; ++i) {
                u32 target = 255;
                if (!split || i < 2) target = dest == 255 ? 255U : static_cast<u32>(dest) + i;
                else target = second_dest + (i - 2);
                if (target != 255)
                    emit(0x5c98000000000000ULL | predicate | target | (u64{15} << 39) | (u64{250 + i} << 20));
            }
            break;
        }

        case 0xf63: { // TLD4.SCR (gather) 2D or ARRAY_2D with uniform-register handle (bit 91),
                      // optional AOFFI/PTP offsets (bits 76-77), no depth compare: lowered to
                      // Maxwell TLD4.B (toff at 36-37, component at 38-39, handle + offsets in Rb).
            const u32 a = insn.Bits(24, 8), b = insn.Bits(32, 8);
            const bool array = insn.Bits(61, 3) == 5;
            const u32 offset_mode = insn.Bits(76, 2);
            const u32 coords = array ? 3U : 2U;
            const u32 extra = offset_mode == 1 ? 1U : offset_mode == 2 ? 2U : 0U;
            const u32 operands = coords + extra;
            const u32 in_a = operands <= 4 ? (operands + 1) / 2 : coords;
            const u32 handle = uniform_register(insn.Bits(40, 6));
            const u32 mask = insn.Bits(72, 4), second = insn.Bits(64, 8);
            const u32 count = static_cast<u32>(std::popcount(mask)), first = std::min(count, 2U);
            if ((insn.words[1] & ~0x3fffU) != (array ? 0xb0000000U : 0x30000000U) ||
                (insn.words[2] & ~0x05803fffU) != 0x081e0000U || offset_mode == 3 ||
                insn.Bits(96, 9) || handle == ~0U || handle == 255 || count == 0 ||
                (a != 255 && a + in_a > 216) ||
                (operands > in_a && b != 255 && b + (operands - in_a) > 216) ||
                (dest != 255 && dest + first > 216) ||
                (count > 2 && second != 255 && second + count - 2 > 216))
                return fail(index, "native uniform-handle texture gather mode");
            const auto copy = [&](u32 target, u32 source) {
                emit(0x5c98000000000000ULL | predicate | target | (u64{15} << 39) | (u64{source} << 20));
            };
            const auto value = [&](u32 i) -> u32 {
                if (i < in_a) return a == 255 ? 255U : a + i;
                return b == 255 ? 255U : b + (i - in_a);
            };
            for (u32 i = 0; i < coords; ++i) copy(250 + i, value(i));
            emit_bindless_handle(246, handle, native_predicate);
            for (u32 i = 0; i < extra; ++i) copy(247 + i, value(coords + i));
            emit(0xdef8000000000000ULL | predicate | 250 | (u64{250} << 8) | (u64{246} << 20) |
                 (u64{array ? 3U : 2U} << 28) | (u64{mask} << 31) | (u64{offset_mode} << 36) |
                 (u64{insn.Bits(87, 2)} << 38) | (u64{insn.Bits(90, 1)} << 49));
            for (u32 i = 0; i < count; ++i) {
                const u32 target = i < 2 ? (dest == 255 ? 255U : static_cast<u32>(dest) + i)
                                         : (second == 255 ? 255U : second + i - 2);
                if (target != 255) copy(target, 250 + i);
            }
            break;
        }
        case 0x364: { // TLD4.SCR.B (gather) 2D, CUBE, or ARRAY_2D with per-lane bindless handle
                      // (noConst), optional AOFFI/PTP offsets (bits 76-77) and depth compare
                      // (bit 78): lowered to Maxwell TLD4.B.
            const u32 a = insn.Bits(24, 8), b = insn.Bits(32, 8);
            const u32 dimension = insn.Bits(61, 3);
            const u32 coords = dimension == 1 ? 2U : (dimension == 3 || dimension == 5) ? 3U : 0U;
            const u32 maxwell_dim = dimension == 1 ? 2U : dimension == 3 ? 6U : dimension == 5 ? 3U : 0U;
            const u32 offset_mode = insn.Bits(76, 2);
            const u32 extra_off = offset_mode == 1 ? 1U : offset_mode == 2 ? 2U : 0U;
            const bool depth_compare = insn.Bits(78, 1) != 0;
            const u32 operands = coords + 1U + extra_off + (depth_compare ? 1U : 0U);
            const u32 in_a = (operands + 1U) / 2U;
            const u32 mask = insn.Bits(72, 4), second = insn.Bits(64, 8);
            const u32 count = static_cast<u32>(std::popcount(mask)), first = std::min(count, 2U);
            const u32 limit = uses_uniform_bank ? 216U : 246U;
            if (coords == 0 || !insn.Bits(59, 1) || !insn.Bits(60, 1) || insn.Bits(40, 19) ||
                offset_mode == 3 || (dimension == 3 && offset_mode != 0) || operands > 4 ||
                insn.Bits(79, 2) || insn.Bits(81, 3) != 7 || insn.Bits(84, 3) >= 6 ||
                insn.Bits(89, 1) || insn.Bits(91, 1) || insn.Bits(96, 9) ||
                mask == 0 || a == 255 || b == 255 ||
                a + in_a > limit || b + (operands - in_a) > limit ||
                (dest != 255 && dest + first > limit) ||
                (count > 2 && second != 255 && second + count - 2 > limit))
                return fail(index, "native bindless texture gather mode");
            const auto copy = [&](u32 target, u32 source) {
                emit(0x5c98000000000000ULL | predicate | target | (u64{15} << 39) | (u64{source} << 20));
            };
            const auto value = [&](u32 i) -> u32 {
                if (i < in_a) return a + i;
                return b + (i - in_a);
            };
            for (u32 i = 0; i < coords; ++i) copy(250 + i, value(i));
            u32 meta = 246;
            emit_bindless_handle(meta++, value(coords), native_predicate);
            for (u32 i = 0; i < extra_off; ++i) copy(meta++, value(coords + 1U + i));
            if (depth_compare) copy(meta++, value(coords + 1U + extra_off));
            emit(0xdef8000000000000ULL | predicate | 250 | (u64{250} << 8) | (u64{246} << 20) |
                 (u64{maxwell_dim} << 28) | (u64{mask} << 31) | (u64{offset_mode} << 36) |
                 (u64{insn.Bits(87, 2)} << 38) | (u64{insn.Bits(90, 1)} << 49) |
                 (u64{depth_compare} << 50));
            for (u32 i = 0; i < count; ++i) {
                const u32 target = i < 2 ? (dest == 255 ? 255U : static_cast<u32>(dest) + i)
                                         : (second == 255 ? 255U : second + i - 2);
                if (target != 255) copy(target, 250 + i);
            }
            break;
        }
        case 0xf60: { // TEX.SCR 2D, implicit/zero LOD, FP32, uniform bindless handle.
            const u32 a = insn.Bits(24, 8), b = insn.Bits(32, 8);
            const u32 handle = uniform_register(insn.Bits(40, 6));
            const u32 mask = insn.Bits(72, 4), second = insn.Bits(64, 8);
            const u32 count = static_cast<u32>(std::popcount(mask)), first = std::min(count, 2U);
            const u32 lod = insn.Bits(87, 1);
            if ((insn.words[1] & ~0x3fffU) != 0x30000000U ||
                (insn.words[2] & ~0x04800fffU) != 0x081e0000U || insn.Bits(96, 9) ||
                handle == ~0U || handle == 255 ||
                (a != 255 && a >= 216) || (b != 255 && b >= 216) || count == 0 ||
                (dest != 255 && (dest + first > 216 || (first > 1 && (dest & 1)))) ||
                (count > 2 && second != 255 && (second + count - 2 > 216 ||
                                                (count == 4 && (second & 1)))))
                goto native_texture_operand_list;
            const auto copy = [&](u32 target, u32 source) {
                emit(0x5c98000000000000ULL | predicate | target | (u64{15} << 39) |
                     (u64{source} << 20));
            };
            copy(250, a);
            copy(251, b);
            emit_bindless_handle(246, handle, native_predicate);
            emit(0xde80000000000000ULL | predicate | 250 | (u64{250} << 8) | (u64{246} << 20) |
                 (u64{2} << 28) | (u64{mask} << 31) | (u64{lod} << 37) |
                 (u64{insn.Bits(90, 1)} << 49) | (u64{7} << 51));
            // Components 0/1 go to the first destination, 2/3 to the second; RZ discards them.
            for (u32 i = 0; i < count; ++i) {
                const u32 target = i < 2 ? (dest == 255 ? 255U : static_cast<u32>(dest) + i)
                                         : (second == 255 ? 255U : second + i - 2);
                if (target != 255) copy(target, 250 + i);
            }
            break;
        }
        case 0x361: { // TEX.SCR.B, per-lane bindless descriptor: 2D, or a cube (from Eden-NS2).
            if ((insn.words[1] & ~0xffU) == 0x78000000U || (insn.words[1] & ~0xffU) == 0x68000000U) {
                // Cube: XY, then Z and the descriptor handle.
                const u32 a = insn.Bits(24, 8), b = insn.Bits(32, 8);
                const bool scalar = insn.Bits(60, 1);
                const u32 mask = insn.Bits(72, 4), lod = insn.Bits(87, 3);
                const u32 second = insn.Bits(64, 8), count = std::popcount(mask);
                const u32 limit = uses_uniform_bank ? 216U : 246U;
                if ((insn.words[1] & ~0xffU) != (scalar ? 0x78000000U : 0x68000000U) ||
                    (insn.words[2] & ~(0x07800fffU)) != 0x001e0000 ||
                    (mask != 1 && mask != 3 && mask != 7 && mask != 15) ||
                    (lod != 0 && lod != 1 && lod != 3) || (scalar && lod == 3) ||
                    a + (scalar ? 1 : 2) >= limit || b + (scalar || lod == 3 ? 1 : 0) >= limit ||
                    (scalar && (a & 1)) || dest >= limit ||
                    (count > 1 && ((dest & 1) || dest + 1 >= limit)) ||
                    (count <= 2 ? second != 255 : second >= limit) ||
                    (count == 4 && ((second & 1) || second + 1 >= limit)))
                    goto native_bindless_texture; // same operand order as the general form
                const auto copy = [&](u32 target, u32 source) {
                    emit(0x5c98000000000000ULL | predicate | target | (u64{15} << 39) | (u64{source} << 20));
                };
                copy(252, a); copy(253, a + 1); copy(254, scalar ? b : a + 2);
                emit_bindless_handle(250, scalar ? b + 1 : b, native_predicate);
                if (lod == 3) copy(251, b + 1);
                emit(0xde80000000000000ULL | predicate | 250 | (u64{252} << 8) |
                     (u64{250} << 20) | (u64{6} << 28) | (u64{mask} << 31) | (u64{lod} << 37) |
                     (u64{7} << 51) | (u64{insn.Bits(90, 1)} << 49));
                for (u32 component = 0; component < count; ++component)
                    copy(component < 2 ? static_cast<u32>(dest) + component : second + component - 2,
                         250 + component);
                break;
            }
            // Scalar 2D TEX.SCR.B with explicit/zero LOD, offsets, depth compare, or FP16 uses the
            // standard (u, v | handle, ...) operand layout handled by general_tex().
            if ((insn.words[1] & 0xffffff00U) == 0x38000000U &&
                (insn.Bits(87, 3) != 0 || insn.Bits(76, 5) != 0))
                goto native_bindless_texture;
            // Captured samples print `TEX.SCR.B[.NODEP] d, u, v, handle`: the descriptor is a
            // register holding the same masked texture handle the uniform form takes from UR,
            // computed under the same predicate as the sample itself.
            // This operand layout differs from the general form's (u, v | handle), so a scalar 2D
            // TEX.B this path does not take is rejected rather than read in the other layout.
            if ((insn.words[1] & 0xffffff00U) != 0x38000000U) goto native_bindless_texture;
            const u32 tex_u = insn.Bits(16, 8), tex_v = insn.Bits(24, 8);
            const u32 descriptor = insn.Bits(32, 8);
            const u32 mask = insn.Bits(72, 4), sample_dest = insn.Bits(64, 8);
            const u32 count = static_cast<u32>(std::popcount(mask));
            if ((insn.words[2] & ~0x04000fffU) != 0x001e0000U || insn.Bits(96, 9) || count == 0 ||
                (tex_u != 255 && tex_u >= 216) || (tex_v != 255 && tex_v >= 216) ||
                descriptor == 255 ||
                (sample_dest != 255 && sample_dest + count > 216))
                return fail(index, "native per-lane bindless sample mode");
            const auto copy = [&](u32 target, u32 source) {
                emit(0x5c98000000000000ULL | predicate | target | (u64{15} << 39) |
                     (u64{source} << 20));
            };
            copy(250, tex_u);
            copy(251, tex_v);
            emit_bindless_handle(246, descriptor, native_predicate);
            emit(0xde80000000000000ULL | predicate | 250 | (u64{250} << 8) | (u64{246} << 20) |
                 (u64{2} << 28) | (u64{mask} << 31) | (u64{insn.Bits(90, 1)} << 49) |
                 (u64{7} << 51));
            for (u32 i = 0; i < count; ++i) {
                if (sample_dest != 255) copy(sample_dest + i, 250 + i);

            }
            break;
        }
        native_bindless_texture: // the other TEX.B forms, through the general form below
        case 0xb60: { // TEX, scalar 2D implicit-LOD sample
            const bool half = insn.Bits(79, 1);
            const bool native_bindless = opcode == 0x361;
            const u32 mask = insn.Bits(72, 4);
            const u32 second_dest = insn.Bits(64, 8);
            constexpr std::array<u32, 8> rg_masks{1, 2, 4, 8, 3, 9, 10, 12};
            constexpr std::array<u32, 5> rgba_masks{7, 11, 13, 14, 15};
            u32 swizzle = ~0U;
            const bool split = second_dest != 255;
            const bool depth_compare = insn.Bits(78, 1);
            const u32 dimension = insn.Bits(61, 3), lod = insn.Bits(87, 3);
            const u32 source_a = insn.Bits(24, 8), source_b = insn.Bits(32, 8);
            // General form: gather the native operand list (array index first, coordinates,
            // then LOD/bias and the depth reference) into Maxwell TEX's coordinate and meta
            // registers, sample into scratch and copy the packed components out. Native packs
            // up to four values as halves of Ra and Rb (1+1, 2+1, 2+2), five or more as 4+n.
            const auto general_tex = [&]() -> bool {
                constexpr std::array<u32, 8> coordinate_count{1, 2, 3, 3, 2, 3, 0, 4};
                constexpr std::array<u32, 8> maxwell_type{0, 2, 4, 6, 1, 3, 0, 7};
                const bool offsets = insn.Bits(76, 1) != 0;
                if (dimension == 6 || insn.Bits(77, 1) || insn.Bits(80, 1) || insn.Bits(91, 1) ||
                    insn.Bits(81, 3) != 7 || insn.Bits(59, 1) != u32{native_bindless} ||
                    (native_bindless ? insn.Bits(40, 19) != 0 :
                     (insn.Bits(40, 14) > 0x1fff || insn.Bits(54, 5) >= 18)) ||
                    (lod > 3 && lod != 6 && lod != 7) ||
                    (depth_compare && mask != 1) || mask == 0)
                    return false;
                const u32 coordinates = coordinate_count[dimension];
                const bool has_lod = lod == 2 || lod == 3 || lod == 6 || lod == 7;
                const u32 count = coordinates + u32{native_bindless} + (has_lod ? 1 : 0) +
                                  (offsets ? 1 : 0) + (depth_compare ? 1 : 0);
                const u32 in_a = count <= 4 && insn.Bits(60, 1) ? (count + 1) / 2 : coordinates;
                const auto value = [&](u32 i) -> u32 {
                    if (i < in_a) return source_a == 255 ? 255U : source_a + i;
                    return source_b == 255 ? 255U : source_b + (i - in_a);
                };
                const u32 limit = uses_uniform_bank ? 216U : 246U;
                const u32 components = static_cast<u32>(std::popcount(mask));
                const u32 low_count = insn.Bits(79, 1) ? (split ? 1U : (components + 1) / 2) :
                                      split ? std::min(components, 2U) : components;
                const u32 high_count = insn.Bits(79, 1) ? 1U : components > 2 ? components - 2 : 0;
                if ((source_a != 255 && source_a + in_a > limit) ||
                    (count > in_a && source_b != 255 && source_b + (count - in_a) > limit) ||
                    (dest != 255 && dest + low_count > limit) ||
                    (split && second_dest + high_count > limit))
                    return false;
                const u32 binding = insn.Bits(54, 5);
                const bool bindless = native_bindless || binding >= 3 ||
                    (result.required_texture_buffer != ~0U && result.required_texture_buffer != binding);
                if (!bindless) result.required_texture_buffer = binding;
                const auto copy = [&](u32 target, u32 source) {
                    emit(0x5c98000000000000ULL | predicate | target | (u64{15} << 39) | (u64{source} << 20));
                };
                // Coordinates to R250.., then LOD/bias, offsets and reference to R246...
                for (u32 i = 0; i < coordinates; ++i) copy(250 + i, value(i));
                u32 meta = 246;
                u32 next = coordinates;
                if (native_bindless) emit_bindless_handle(meta++, value(next++), native_predicate);
                else if (bindless) {
                    emit(0x4c98000000070000ULL | (meta++) | (u64{15} << 39) |
                         (u64{insn.Bits(40, 14)} << 20) | (u64{binding} << 34));
                }
                if (has_lod) copy(meta++, value(next++));
                if (offsets) copy(meta++, value(next++));
                if (depth_compare) copy(meta++, value(next++));
                emit((bindless ? 0xde80000000000000ULL : 0xc000000000000000ULL) | predicate | 250 | (u64{250} << 8) |
                     (u64{meta == 246 ? 255U : 246U} << 20) | (u64{maxwell_type[dimension]} << 28) |
                     (u64{mask} << 31) | (bindless ? 0ULL : u64{insn.Bits(40, 14)} << 36) |
                     (u64{insn.Bits(90, 1)} << 49) | (u64{depth_compare} << 50) | (u64{7} << 51) |
                     (u64{offsets} << (bindless ? 36 : 54)) | (u64{lod} << (bindless ? 37 : 55)));
                if (insn.Bits(79, 1)) {
                    // FP16 results: (c0, c1) packed into the first destination, (c2, c3) into
                    // the second (F2F writes the half in the low 16 bits; ISCADD merges).
                    const auto pack = [&](u32 target, u32 low, u32 high) {
                        if (target == 255) return;
                        emit(0x5ca8000000000000ULL | predicate | 246 | (u64{1} << 8) | (u64{2} << 10) | (u64{low} << 20));
                        emit(0x5ca8000000000000ULL | predicate | 247 | (u64{1} << 8) | (u64{2} << 10) | (u64{high} << 20));
                        emit(0x5c18000000000000ULL | predicate | target | (u64{247} << 8) | (u64{246} << 20) | (u64{16} << 39));
                    };
                    pack(static_cast<u32>(dest), 250, components > 1 ? 251U : 255U);
                    if (components > 2) {
                        pack(split ? second_dest : (dest == 255 ? 255U : static_cast<u32>(dest) + 1),
                             252, components > 3 ? 253U : 255U);
                    }
                    return true;
                }
                for (u32 i = 0; i < components; ++i) {
                    u32 target = 255;
                    if (!split) target = dest == 255 ? 255U : static_cast<u32>(dest) + i;
                    else if (i < 2) target = dest == 255 ? 255U : static_cast<u32>(dest) + i;
                    else target = second_dest + (i - 2);
                    if (target != 255) copy(target, 250 + i);
                }
                return true;
            };
            // TEX.B (0x361) forms case 0x361 leaves to the general form. The handle is the value
            // right after the coordinates: Ra holds the array index and the coordinates, Rb the
            // handle, LOD/bias, offsets and depth reference (Mesa NAK, nak_nir_lower_tex.c, SM70),
            // and .SCR packs four or fewer values as halves of both. The forms below read a bound
            // descriptor from the constant buffer, so none of them applies.
            if (native_bindless) {
                if (!general_tex()) return fail(index, "native texture mode or descriptor binding");
                break;
            }
            // Register numbers from here on are scratch (uniform registers live from 216 on).
            const u32 reserved_register = uses_uniform_bank ? 216U : 246U;
            // A texture from a second descriptor bank (a native program may sample from several):
            // load its handle into R246 and sample bindless (TEX.B takes the handle first in its
            // meta registers, then LOD, offsets and depth reference).
            const u32 tex_binding = insn.Bits(54, 5);
            const bool tex_bindless = (tex_binding >= 3 ||
                                       (result.required_texture_buffer != ~0U &&
                                        result.required_texture_buffer != tex_binding)) &&
                                      tex_binding < 18 && !LowerGroupDisabled("tex_bindless");
            const auto emit_tex = [&](u64 bound) {
                if (!tex_bindless) {
                    emit(bound);
                    return true;
                }
                const u32 coords = static_cast<u32>((bound >> 8) & 0xff);
                const u32 meta = static_cast<u32>((bound >> 20) & 0xff);
                const u32 blod = static_cast<u32>((bound >> 55) & 7);
                const u32 aoffi = static_cast<u32>((bound >> 54) & 1);
                const u32 count = (blod == 2 || blod == 3 || blod == 6 || blod == 7 ? 1U : 0U) +
                                  aoffi + static_cast<u32>((bound >> 50) & 1);
                if ((bound >> 58) & 1 || (coords >= 246 && coords <= 246 + count)) return false;
                const auto move = [&](u32 target, u32 source) {
                    emit(0x5c98000000000000ULL | predicate | target | (u64{15} << 39) |
                         (u64{source} << 20));
                };
                // Shift the meta registers up by one; in reverse when that overlaps them.
                if (meta != 255 && meta < 247) {
                    for (u32 i = count; i-- > 0;) move(247 + i, meta + i);
                } else {
                    for (u32 i = 0; i < count; ++i) move(247 + i, meta == 255 ? 255 : meta + i);
                }
                emit(0x4c98000000070000ULL | 246 | (u64{15} << 39) |
                     (u64{(bound >> 36) & 0x1fff} << 20) | (u64{tex_binding} << 34));
                emit(0xde80000000000000ULL | predicate | (bound & 0xfffffffffULL & ~(u64{0xff} << 20)) |
                     (u64{246} << 20) | (bound & (u64{0x1f} << 49)) | (u64{aoffi} << 36) |
                     (u64{blod} << 37));
                return true;
            };
            if (!insn.Bits(60, 1) && dimension == 7 && lod == 3) {
                const u32 components = std::popcount(mask);
                if (depth_compare || !components || split != (components > 2) ||
                    insn.Bits(76, 1) || insn.Bits(81, 3) != 7 || insn.Bits(59, 1) ||
                    insn.Bits(40, 14) > 0x1fff || insn.Bits(54, 5) != 2 ||
                    source_a >= 246 || source_b >= 250 || dest == 255 ||
                    (components > 1 && ((dest & 1) || dest >= 254)) ||
                    (components == 4 && ((second_dest & 1) || second_dest >= 254))) {
                    if (general_tex()) break;
                    return fail(index, "native array-cube vector sample mode");
                }
                result.required_texture_buffer = 2;
                // Vector coordinates already use layer,X,Y,Z order. LOD is
                // supplied separately, matching the Maxwell TEX operand ABI.
                emit(0xc000000000000000ULL | predicate | 250 | (u64{source_a} << 8) |
                     (u64{source_b} << 20) | (u64{7} << 28) | (u64{mask} << 31) |
                     (u64{insn.Bits(77, 1)} << 35) | (u64{insn.Bits(40, 14)} << 36) |
                     (u64{insn.Bits(90, 1)} << 49) | (u64{7} << 51) | (u64{lod} << 55));
                for (u32 i = 0; i < components; ++i)
                    emit(0x5c98000000000000ULL | predicate |
                         (i < 2 ? dest + i : second_dest + i - 2) |
                         (u64{15} << 39) | (u64{250 + i} << 20));
                break;
            }
            if (half && ((dimension != 1 && dimension != 5) || depth_compare || insn.Bits(76, 2))) {
                if (general_tex()) break;
                return fail(index, "native half texture sample mode");
            }
            if (!native_bindless && dimension == 5 && depth_compare && lod <= 1 && !split && mask == 1) {
                if (!insn.Bits(60, 1) || insn.Bits(76, 2) || insn.Bits(81, 3) != 7 ||
                    insn.Bits(59, 1) || insn.Bits(40, 14) > 0x1fff || insn.Bits(54, 5) >= 18 ||
                    (source_a & 1) || (source_b & 1) || source_a >= 248 || source_b >= 248 || dest >= 248) {
                    if (general_tex()) break;
                    return fail(index, "native array depth comparison sample mode");
                }
            if (!tex_bindless) result.required_texture_buffer = tex_binding;
                for (u32 i = 0; i < 3; ++i) {
                    const u32 source = i < 2 ? source_a + i : source_b;
                    emit(0x5c98000000000000ULL | predicate | (250 + i) |
                         (u64{15} << 39) | (u64{source} << 20));
                }
                if (!emit_tex(0xc000000000000000ULL | predicate | dest | (u64{250} << 8) |
                     (u64{source_b + 1} << 20) | (u64{3} << 28) | (u64{1} << 31) |
                     (u64{insn.Bits(40, 14)} << 36) | (u64{insn.Bits(90, 1)} << 49) |
                     (u64{1} << 50) | (u64{7} << 51) | (u64{lod} << 55)))
                    return fail(index, "native texture descriptor buffer conflict");
                break;
            }
            if (dimension == 5 && lod == 3 && !depth_compare && !split && insn.Bits(60, 1)) {
                // Scalar 2D array with explicit LOD: {layer, x} and {y, lod}. TEXS has no
                // ARRAY_2D.LL form, so emit TEX ARRAY_2D.LL with {layer, x, y} and {lod}.
                const u32 components = static_cast<u32>(std::popcount(mask));
                if (components == 0 || components > 2 || insn.Bits(76, 2) || insn.Bits(79, 1) ||
                    insn.Bits(81, 3) != 7 || insn.Bits(59, 1) || insn.Bits(40, 14) > 0x1fff ||
                    insn.Bits(54, 5) >= 18 || source_a >= 249 || source_b >= 249 || dest + components > 255) {
                    if (general_tex()) break;
                    return fail(index, "native array explicit-LOD sample mode");
                }
            if (!tex_bindless) result.required_texture_buffer = tex_binding;
                const auto copy = [&](u32 target, u32 source) {
                    emit(0x5c98000000000000ULL | predicate | target | (u64{15} << 39) | (u64{source} << 20));
                };
                copy(250, source_a);
                copy(251, source_a + 1);
                copy(252, source_b);
                if (!emit_tex(0xc000000000000000ULL | predicate | dest | (u64{250} << 8) |
                     (u64{source_b + 1} << 20) | (u64{3} << 28) | (u64{mask} << 31) |
                     (u64{insn.Bits(40, 14)} << 36) | (u64{insn.Bits(90, 1)} << 49) |
                     (u64{7} << 51) | (u64{lod} << 55)))
                    return fail(index, "native texture descriptor buffer conflict");
                break;
            }
            if (dimension == 1 && lod == 3 && insn.Bits(76, 2) == 1) {
                const u32 count = static_cast<u32>(std::popcount(mask));
                if (!insn.Bits(60, 1) || depth_compare || !count ||
                    insn.Bits(81, 3) != 7 || insn.Bits(59, 1) ||
                    insn.Bits(40, 14) > 0x1fff || insn.Bits(54, 5) >= 18 ||
                    (source_a & 1) || source_a > 248 || (source_b & 1) || source_b > 248 ||
                    dest >= 250 || (count > 1 && (dest & 1)) || (count <= 2 && split) ||
                    (count > 2 && (second_dest >= 250 || (count == 4 && (second_dest & 1))))) {
                    if (general_tex()) break;
                    return fail(index, "native explicit-LOD offset sample mode");
                }
                if (!tex_bindless) result.required_texture_buffer = tex_binding;
                const auto copy = [&](u32 target, u32 source) {
                    emit(0x5c98000000000000ULL | predicate | target |
                         (u64{15} << 39) | (u64{source} << 20));
                };
                // Coordinates and metadata are vector pairs. Snapshot them
                // before packing the selected result channels over any aliases.
                copy(250, source_a); copy(251, source_a + 1);
                copy(252, source_b); copy(253, source_b + 1);
                if (!emit_tex(0xc000000000000000ULL | predicate | 250 | (u64{250} << 8) |
                     (u64{252} << 20) | (u64{2} << 28) | (u64{mask} << 31) |
                     (u64{insn.Bits(40, 14)} << 36) | (u64{insn.Bits(90, 1)} << 49) |
                     (u64{7} << 51) | (u64{1} << 54) | (u64{3} << 55)))
                    return fail(index, "native texture descriptor buffer conflict");
                for (u32 component = 0; component < count; ++component)
                    copy(component < 2 ? static_cast<u32>(dest) + component : second_dest + component - 2,
                         250 + component);
                break;
            }
            if (dimension == 7 && !depth_compare &&
                ((insn.Bits(60, 1) && lod == 0) || (!insn.Bits(60, 1) && lod == 3))) {
                const bool scalar = insn.Bits(60, 1);
                if (!mask || insn.Bits(76, 2) || insn.Bits(81, 3) != 7 ||
                    insn.Bits(59, 1) || insn.Bits(40, 14) > 0x1fff || insn.Bits(54, 5) >= 18 ||
                    (source_a & (scalar ? 1 : 3)) || (scalar && (source_b & 1)) ||
                    source_a >= (scalar ? 248U : 245U) || source_b >= 248 ||
                    dest >= 248 || (std::popcount(mask) > 1 && (dest & 1)) ||
                    (std::popcount(mask) > 2 && (!split || second_dest >= 248)) ||
                    (std::popcount(mask) > 3 && (second_dest & 1))) {
                    if (general_tex()) break;
                    return fail(index, "native scalar cube array sample mode");
                }
                if (!tex_bindless) result.required_texture_buffer = tex_binding;
                const auto copy = [&](u32 target, u32 source) {
                    emit(0x5c98000000000000ULL | predicate | target | (u64{15} << 39) | (u64{source} << 20));
                };
                copy(250, source_a);
                copy(251, source_a + 1);
                copy(252, scalar ? source_b : source_a + 2);
                copy(253, scalar ? source_b + 1 : source_a + 3);
                if (!emit_tex(0xc000000000000000ULL | predicate | 250 | (u64{250} << 8) |
                     (u64{scalar ? 255U : source_b} << 20) | (u64{7} << 28) | (u64{mask} << 31) |
                     (u64{insn.Bits(40, 14)} << 36) | (u64{insn.Bits(90, 1)} << 49) |
                     (u64{7} << 51) | (u64{lod} << 55)))
                    return fail(index, "native texture descriptor buffer conflict");
                for (u32 component = 0; component < static_cast<u32>(std::popcount(mask)); ++component)
                    copy(component < 2 ? static_cast<u32>(dest) + component : second_dest + component - 2,
                         250 + component);
                break;
            }
            if (dimension == 7 && depth_compare && lod == 0 && !split && mask == 1) {
                if (insn.Bits(60, 1) || insn.Bits(76, 2) || insn.Bits(81, 3) != 7 ||
                    insn.Bits(59, 1) || insn.Bits(40, 14) > 0x1fff || insn.Bits(54, 5) >= 18 ||
                    (source_a & 3) || source_a > 244 || source_b >= 248 || dest >= 248) {
                    if (general_tex()) break;
                    return fail(index, "native cube array depth comparison sample mode");
                }
                if (!tex_bindless) result.required_texture_buffer = tex_binding;
                if (!emit_tex(0xc000000000000000ULL | predicate | dest | (u64{source_a} << 8) |
                     (u64{source_b} << 20) | (u64{7} << 28) | (u64{1} << 31) |
                     (u64{insn.Bits(40, 14)} << 36) | (u64{insn.Bits(90, 1)} << 49) |
                     (u64{1} << 50) | (u64{7} << 51)))
                    return fail(index, "native texture descriptor buffer conflict");
                break;
            }
            const bool aoffi = insn.Bits(76, 1);
            if (dimension == 1 && (lod == 2 || (lod <= 1 && (mask == 5 || mask == 6 || aoffi)))) {
                const u32 count = std::popcount(mask), binding = insn.Bits(54, 5);
                if (half || depth_compare || !mask || !insn.Bits(60, 1) || insn.Bits(77, 1) || (aoffi && lod > 1) ||
                    insn.Bits(81, 3) != 7 || insn.Bits(59, 1) || insn.Bits(40, 14) > 0x1fff ||
                    binding >= 18 || ((lod == 2 || aoffi) && (source_a & 1)) || source_a >= 248 || source_b >= 248 ||
                    dest >= 248 || (count > 1 && ((dest & 1) || dest + 1 >= 248)) ||
                    (count <= 2 ? split : !split || second_dest >= 248) ||
                    (count == 4 && ((second_dest & 1) || second_dest + 1 >= 248))) {
                    if (general_tex()) break;
                    return fail(index, "native biased texture sample mode");
                }
                const bool bindless = binding >= 3 ||
                    (result.required_texture_buffer != ~0U && result.required_texture_buffer != binding);
                if (!bindless) result.required_texture_buffer = binding;
                const auto copy = [&](u32 target, u32 source) {
                    emit(0x5c98000000000000ULL | predicate | target | (u64{15} << 39) | (u64{source} << 20));
                };
                if (bindless) {
                    emit(0x4c98000000070000ULL | 248 | (u64{15} << 39) |
                         (u64{insn.Bits(40, 14)} << 20) | (u64{binding} << 34));
                    if (lod == 2 || aoffi) copy(249, source_b);
                }
                if (lod != 2 && !aoffi) { copy(250, source_a); copy(251, source_b); }
                emit((bindless ? 0xde80000000000000ULL : 0xc000000000000000ULL) | predicate | 250 |
                     (u64{lod == 2 || aoffi ? source_a : 250U} << 8) | (u64{bindless ? 248U : lod == 2 || aoffi ? source_b : 255U} << 20) |
                     (u64{2} << 28) | (u64{mask} << 31) | (u64{7} << 51) |
                     (u64{insn.Bits(90, 1)} << 49) | (u64{lod} << (bindless ? 37 : 55)) |
                     (u64{aoffi} << (bindless ? 36 : 54)) |
                     (bindless ? 0 : u64{insn.Bits(40, 14)} << 36));
                for (u32 component = 0; component < count; ++component)
                    copy(component < 2 ? static_cast<u32>(dest) + component : second_dest + component - 2,
                         250 + component);
                break;
            }
            if (dimension == 5 && depth_compare && lod <= 1 && !split && mask == 1) {
                if (!insn.Bits(60, 1) || insn.Bits(76, 2) || insn.Bits(81, 3) != 7 ||
                    insn.Bits(59, 1) || insn.Bits(40, 14) > 0x1fff || insn.Bits(54, 5) >= 18 ||
                    (source_a & 1) || (source_b & 1) || source_a + 1 >= reserved_register || source_b + 1 >= reserved_register || dest >= reserved_register) {
                    if (general_tex()) break;
                    return fail(index, "native array depth comparison sample mode");
                }
                if (!tex_bindless) result.required_texture_buffer = tex_binding;
                for (u32 i = 0; i < 3; ++i) {
                    const u32 source = i < 2 ? source_a + i : source_b;
                    emit(0x5c98000000000000ULL | predicate | (250 + i) |
                         (u64{15} << 39) | (u64{source} << 20));
                }
                if (!emit_tex(0xc000000000000000ULL | predicate | dest | (u64{250} << 8) |
                     (u64{source_b + 1} << 20) | (u64{3} << 28) | (u64{1} << 31) |
                     (u64{insn.Bits(40, 14)} << 36) | (u64{insn.Bits(90, 1)} << 49) |
                     (u64{1} << 50) | (u64{7} << 51) | (u64{lod} << 55)))
                    return fail(index, "native texture descriptor buffer conflict");
                break;
            }
            if (dimension == 5 && lod == 2 && !LowerGroupDisabled("array2d_bias")) {
                // Array2D bias samples split {array, x} and {y, bias} across the two sources.
                if (half || !insn.Bits(60, 1) || depth_compare || mask != 15 || !split ||
                    insn.Bits(76, 2) || insn.Bits(81, 3) != 7 || insn.Bits(59, 1) ||
                    insn.Bits(40, 14) > 0x1fff || insn.Bits(54, 5) != 2 ||
                    (source_a & 1) || (source_b & 1) || source_a >= 249 || source_b >= 249 ||
                    (dest & 1) || dest >= 254 || (second_dest & 1) || second_dest >= 254) {
                    if (general_tex()) break;
                    return fail(index, "native Array2D bias texture mode");
                }
                if (result.required_texture_buffer != ~0U && result.required_texture_buffer != 2)
                    return fail(index, "native texture descriptor buffer conflict");
                result.required_texture_buffer = 2;
                const auto copy = [&](u32 target, u32 source) {
                    emit(0x5c98000000000000ULL | predicate | target |
                         (u64{15} << 39) | (u64{source} << 20));
                };
                copy(250, source_a);
                copy(251, source_a + 1);
                copy(252, source_b);
                copy(253, source_b + 1);
                emit(0xc000000000000000ULL | predicate | 250 | (u64{250} << 8) |
                     (u64{253} << 20) | (u64{3} << 28) | (u64{mask} << 31) |
                     (u64{insn.Bits(40, 14)} << 36) | (u64{insn.Bits(90, 1)} << 49) |
                     (u64{7} << 51) | (u64{2} << 55));
                copy(static_cast<u32>(dest), 250);
                copy(static_cast<u32>(dest) + 1, 251);
                copy(second_dest, 252);
                copy(second_dest + 1, 253);
                break;
            }
            if ((dimension == 3 && (lod == 0 || lod == 1 || lod == 3)) || (dimension == 2 && (lod <= 1 || (lod == 2 && !LowerGroupDisabled("cube3d_lod"))))) {
                // 3D bias (lod 2) takes the bias value from the register after Z, like cube explicit LOD.
                const bool lod_register = (dimension == 3 && lod == 3) || (dimension == 2 && lod == 2);
                const u32 components = static_cast<u32>(std::popcount(mask));
                if (!insn.Bits(60, 1) || depth_compare || components == 0 ||
                    insn.Bits(76, 2) || insn.Bits(81, 3) != 7 ||
                    insn.Bits(59, 1) || insn.Bits(40, 14) > 0x1fff || insn.Bits(54, 5) >= 18 ||
                    (source_a & 1) || (lod_register && (source_b & 1)) || source_a >= 249 || source_b >= 249 ||
                    dest == 255 || (components > 1 && ((dest & 1) || dest >= 254)) ||
                    (components > 2 && (!split || second_dest >= 248)) ||
                    (components == 4 && (second_dest & 1))) {
                    if (general_tex()) break;
                    return fail(index, "native cube explicit-LOD sample mode");
                }
                const u32 binding = insn.Bits(54, 5);
                const bool bindless = binding >= 3 ||
                    (result.required_texture_buffer != ~0U && result.required_texture_buffer != binding);
                if (!bindless) result.required_texture_buffer = binding;
                const auto copy = [&](u32 target, u32 source) {
                    emit(0x5c98000000000000ULL | predicate | target | (u64{15} << 39) | (u64{source} << 20));
                };
                copy(bindless ? 252 : 250, source_a);
                copy(bindless ? 253 : 251, source_a + 1);
                copy(bindless ? 254 : 252, source_b);
                if (bindless) {
                    // Scratch descriptors must not merge with an unrelated value on the
                    // skipped path; only the texture operation needs predication.
                    emit(0x4c98000000070000ULL | 250 | (u64{15} << 39) |
                         (u64{insn.Bits(40, 14)} << 20) | (u64{binding} << 34));
                    if (lod_register) copy(251, source_b + 1);
                }
                emit((bindless ? 0xde80000000000000ULL : 0xc000000000000000ULL) | predicate | 250 | (u64{bindless ? 252U : 250U} << 8) |
                     (u64{bindless ? 250U : lod_register ? source_b + 1 : 255U} << 20) | (u64{dimension == 3 ? 6U : 4U} << 28) | (u64{mask} << 31) |
                     (bindless ? 0 : u64{insn.Bits(40, 14)} << 36) | (u64{insn.Bits(90, 1)} << 49) |
                     (u64{7} << 51) | (u64{lod} << (bindless ? 37 : 55)));
                for (u32 component = 0; component < components; ++component)
                    copy(component < 2 ? static_cast<u32>(dest) + component : second_dest + component - 2,
                         250 + component);
                break;
            }
            if (split) {
                for (u32 i = 0; i < rgba_masks.size(); ++i) if (rgba_masks[i] == mask) swizzle = i;
            } else {
                for (u32 i = 0; i < rg_masks.size(); ++i) if (rg_masks[i] == mask) swizzle = i;
            }
            // SM70 scalar coordinates and split RG/BA destinations match TEXS.
            // Descriptor offsets are words in both encodings, but only native
            // explicitly encodes the constant-buffer binding.
            if (native_bindless || !insn.Bits(60, 1) || (dimension != 1 && dimension != 5) ||
                swizzle == ~0U || insn.Bits(76, 2) ||
                insn.Bits(81, 3) != 7 || (lod > 1 && (lod != 3 || dimension != 1 || depth_compare)) ||
                (lod == 3 && ((source_a & 1) || source_a >= 249)) ||
                insn.Bits(59, 1) ||
                insn.Bits(40, 14) > 0x1fff || insn.Bits(54, 5) >= 18 ||
                dest == 255 || (!half && mask & (mask - 1) && ((dest & 1) || dest >= 254)) ||
                (!half && split && mask == 15 && ((second_dest & 1) || second_dest >= 254)) ||
                (depth_compare && (dimension != 1 || split || mask != 1 || (source_a & 1) || source_a >= 249)) ||
                (dimension == 5 && ((source_a & 1) || source_a >= 249))) {
                if (!general_tex()) return fail(index, "native texture mode or descriptor binding");
                break;
            }
            const u32 binding = insn.Bits(54, 5);
            if (binding >= 3 || (result.required_texture_buffer != ~0U && result.required_texture_buffer != binding)) {
                if (half || dimension != 1 || depth_compare || lod > 1) {
                    if (general_tex()) break;
                    return fail(index, "native mixed-bank texture sample mode");
                }
                const auto copy = [&](u32 target, u32 source) {
                    emit(0x5c98000000000000ULL | predicate | target | (u64{15} << 39) | (u64{source} << 20));
                };
                copy(250, source_a);
                copy(251, source_b);
                emit(0x4c98000000070000ULL | 253 | (u64{15} << 39) |
                     (u64{insn.Bits(40, 14)} << 20) | (u64{binding} << 34));
                emit(0xde80000000000000ULL | predicate | 250 | (u64{250} << 8) |
                     (u64{253} << 20) | (u64{2} << 28) | (u64{mask} << 31) |
                     (u64{lod} << 37) | (u64{7} << 51) | (u64{insn.Bits(90, 1)} << 49));
                const u32 count = std::popcount(mask);
                for (u32 component = 0; component < count; ++component)
                    copy(component < 2 ? static_cast<u32>(dest) + component : second_dest + component - 2,
                         250 + component);
                break;
            }
            result.required_texture_buffer = binding;
            emit((half ? 0xd000000000000000ULL : 0xd800000000000000ULL) | predicate | dest | (u64{insn.Bits(24, 8)} << 8) |
                 (u64{insn.Bits(32, 8)} << 20) | (u64{insn.Bits(64, 8)} << 28) |
                 (u64{insn.Bits(40, 14)} << 36) | (u64{insn.Bits(90, 1)} << 49) |
                 (u64{swizzle} << 50) | (u64{dimension == 5 ? (lod ? 8U : 7U) : depth_compare ? (lod ? 6U : 4U) : (lod == 3 ? 3U : lod ? 2U : 1U)} << 53));
            break;
        }
        // TEX (0xf60) with a uniform texture handle in URn: the forms its case above rejects.
        native_texture_operand_list: {
            const u32 mask = insn.Bits(72, 4);
            const u32 second_dest = insn.Bits(64, 8);
            const bool split = second_dest != 255;
            const bool depth_compare = insn.Bits(78, 1) != 0;
            const u32 dimension = insn.Bits(61, 3), lod = insn.Bits(87, 3);
            const u32 source_a = insn.Bits(24, 8), source_b = insn.Bits(32, 8);
            const bool offsets = insn.Bits(76, 1) != 0;
            const u32 handle_reg = uniform_register(insn.Bits(40, 6));
            constexpr std::array<u32, 8> coordinate_count{1, 2, 3, 3, 2, 3, 0, 4};
            constexpr std::array<u32, 8> maxwell_type{0, 2, 4, 6, 1, 3, 0, 7};
            const u32 reg_limit = uses_uniform_bank ? 216U : 246U;
            // The same control bits as the 2D form above (Mesa NAK, sm70_encode.rs): no .NDV (77),
            // no .F16 result (79-80), no fault predicate (81-83), the normal eviction priority
            // (84-86), the uniform handle (91), and nothing in the bits no texture form uses
            // (92-104), so no encoding is lowered as if a bit it does not check were clear.
            const u32 coordinates = coordinate_count[dimension];
            const bool has_lod = lod == 2 || lod == 3 || lod == 6 || lod == 7;
            const u32 count = coordinates + (has_lod ? 1 : 0) + (offsets ? 1 : 0) + (depth_compare ? 1 : 0);
            if (handle_reg == ~0U || handle_reg == 255 || insn.Bits(46, 14) != 0 ||
                dimension == 6 || insn.Bits(77, 1) || insn.Bits(79, 2) || insn.Bits(81, 3) != 7 ||
                insn.Bits(84, 3) != 1 || !insn.Bits(91, 1) || insn.Bits(92, 13) ||
                (lod > 3 && lod != 6 && lod != 7) || (depth_compare && mask != 1) || mask == 0 ||
                (!insn.Bits(60, 1) && count <= 4))
                return fail(index, "native uniform texture mode");
            const u32 in_a = count <= 4 ? (count + 1) / 2 : coordinates;
            const auto value = [&](u32 i) -> u32 {
                if (i < in_a) return source_a == 255 ? 255U : source_a + i;
                return source_b == 255 ? 255U : source_b + (i - in_a);
            };
            const u32 components = static_cast<u32>(std::popcount(mask));
            // Every written component must stay below the uniform/scratch registers, not only the first.
            const u32 low_count = split ? std::min(components, 2U) : components;
            const u32 high_count = components > 2 ? components - 2 : 1U;
            if ((source_a != 255 && source_a + in_a > reg_limit) ||
                (count > in_a && source_b != 255 && source_b + (count - in_a) > reg_limit) ||
                (dest != 255 && dest + low_count > reg_limit) ||
                (split && second_dest + high_count > reg_limit))
                return fail(index, "native uniform texture register overflow");
            const auto copy = [&](u32 target, u32 source) {
                emit(0x5c98000000000000ULL | predicate | target | (u64{15} << 39) | (u64{source} << 20));
            };
            for (u32 i = 0; i < coordinates; ++i) copy(250 + i, value(i));
            u32 meta = 246;
            emit_bindless_handle(meta++, handle_reg, native_predicate);
            u32 next = coordinates;
            if (has_lod) copy(meta++, value(next++));
            if (offsets) copy(meta++, value(next++));
            if (depth_compare) copy(meta++, value(next++));
            emit(0xde80000000000000ULL | predicate | 250 | (u64{250} << 8) |
                 (u64{246} << 20) | (u64{maxwell_type[dimension]} << 28) |
                 (u64{mask} << 31) | (u64{offsets} << 36) | (u64{lod} << 37) |
                 (u64{insn.Bits(90, 1)} << 49) | (u64{depth_compare} << 50) | (u64{7} << 51));
            for (u32 i = 0; i < components; ++i) {
                u32 target = 255;
                if (!split) target = dest == 255 ? 255U : static_cast<u32>(dest) + i;
                else if (i < 2) target = dest == 255 ? 255U : static_cast<u32>(dest) + i;
                else target = second_dest + (i - 2);
                if (target != 255) copy(target, 250 + i);
            }
            break;
        }
        case 0x816: { // Captured PRMT half-word concatenation
            if (insn.words[1] > 0xffff || (insn.words[2] & ~0xffU)) return fail(index, "native permutation mode");
            if (insn.words[1] != 0x5410 && insn.words[1] != 0x5432 && insn.words[1] != 0x7610 && insn.words[1] != 0x7632) {
                // Byte i of the result is byte (s & 7) of c:a, or its sign bit repeated when s & 8.
                const u32 a = insn.Bits(24, 8), c = insn.Bits(64, 8);
                if (a >= 250 && a != 255) return fail(index, "native permutation source");
                mov_imm(250, 0);
                for (u32 i = 0; i < 4; ++i) {
                    const u32 select = (insn.words[1] >> (i * 4)) & 0xf;
                    const u32 source = select & 4 ? c : a, position = (select & 3) * 8;
                    emit(0x3800000000000000ULL | predicate | 251 | (u64{source} << 8) |
                         (u64{select & 8 ? (position + 7) | (1U << 8) : position | (8U << 8)} << 20) |
                         (u64{(select >> 3) & 1} << 48));
                    emit(0x36f0000000000000ULL | predicate | 250 | (u64{251} << 8) |
                         (u64{(i * 8) | (8U << 8)} << 20) | (u64{250} << 39));
                }
                emit(base(0x5c10000000000000ULL) | (u64{250} << 8) | (u64{255} << 20));
                break;
            }
            const u32 a = insn.Bits(24, 8), b = insn.Bits(64, 8);
            if (insn.words[1] != 0x5432 && insn.words[1] != 0x7632) {
                emit(0x0400000000000000ULL | predicate | 250 | (u64{a} << 8) | (u64{0xffff} << 20));
            } else {
                emit(0x3828000000000000ULL | predicate | 250 | (u64{a} << 8) | (u64{16} << 20));
            }
            if (insn.words[1] == 0x7610 || insn.words[1] == 0x7632) {
                emit(0x0400000000000000ULL | predicate | 251 | (u64{b} << 8) | (u64{0xffff0000} << 20));
                emit(base(0x5c10000000000000ULL) | (u64{250} << 8) | (u64{251} << 20));
            } else {
                emit(base(0x5c18000000000000ULL) | (u64{b} << 8) | (u64{250} << 20) | (u64{16} << 39));
            }
            break;
        }
        case 0x307: case 0xb07: { // FRND.F32, round to an integral floating-point value (0xb07: c[] source)
            if (insn.Bits(75, 2) != 2 || insn.Bits(84, 2) != 2 || insn.Bits(81, 3) ||
                insn.Bits(86, 6) || (opcode == 0xb07 && !valid_cbuf())) return fail(index, "native floating round format");
            emit(base(opcode == 0xb07 ? 0x4ca8000000000000ULL : 0x5ca8000000000000ULL) | (u64{2} << 8) | (u64{2} << 10) |
                 (opcode == 0xb07 ? cbuf() : u64{insn.Bits(32, 8)} << 20) | (u64{8 + insn.Bits(78, 2)} << 39) |
                 (u64{insn.Bits(80, 1)} << 44) | (u64{insn.Bits(63, 1)} << 45) |
                 (u64{insn.Bits(62, 1)} << 49));
            break;
        }
        case 0x324: case 0x924: { // OUT (geometry emit/cut), register or immediate stream
            if (!geometry_stage) return fail(index, "native geometry output outside geometry stage");
            const u32 type = insn.Bits(78, 2);
            if (insn.words[2] & ~0xc000U) return fail(index, "native geometry output mode");
            if (!type) {
                // Neither emit nor cut into RZ (Kirby Air Riders closes geometry shaders with one):
                // nothing to do, the translated program ends its primitive itself.
                if (dest == 255 && (!insn.words[2] || (opcode == 0x324 && insn.words[1] == 255)))
                    break;
                return fail(index, "native geometry finalization mode");
            }
            // Maxwell: output handle at 8, stream at 20, emit at 39, cut at 40.
            const u64 handle = u64{insn.Bits(24, 8)} << 8;
            const u64 flags = u64{type} << 39;
            if (opcode == 0x324) {
                if (insn.words[1] & ~0xffU) return fail(index, "native geometry output stream");
                emit(base(0xfbe0000000000000ULL) | handle | (u64{insn.words[1]} << 20) | flags);
            } else {
                if (insn.words[1] > 0x7ffff) return fail(index, "native geometry output stream");
                emit(base(0xf6e0000000000000ULL) | handle | (u64{insn.words[1]} << 20) | flags);
            }
            break;
        }
        case 0x923: // ISBERD map read: geometry/tessellation vertex index to attribute handle. ALD takes
                    // the index itself (Maxwell ISBERD in this mode is a copy), so this is a move.
            if (!geometry_stage && !options.tessellation_stage)
                return fail(index, "native stage buffer read outside geometry stage");
            if (insn.Bits(32, 32) || insn.words[2] || insn.Bits(24, 8) == 255)
                return fail(index, "native stage buffer read mode");
            emit(base(0x5c98000000000000ULL) | (u64{15} << 39) | (u64{insn.Bits(24, 8)} << 20));
            break;
        case 0x927: // ISBEWR: stage buffer write. Maxwell AST uses direct attribute handles, so no-op.
            break;
        case 0x34e: { // LEPC: 64-bit address of the next instruction
            // Only seen in geometry shader prologues, where the address is consumed by opcode 0x357
            // and the registers are overwritten right after. Native code addresses mean nothing in
            // the lowered program, so it reads as zero.
            if (insn.Bits(24, 8) || insn.words[1] || insn.words[2] || dest >= 254)
                return fail(index, "native program counter load mode");
            mov_imm(static_cast<u32>(dest), 0);
            mov_imm(static_cast<u32>(dest) + 1, 0);
            break;
        }
        case 0x357: // Takes the LEPC-derived address in geometry shader prologues; no Maxwell counterpart.
            if (insn.Bits(16, 8) || insn.Bits(32, 32) || insn.words[2] || native_predicate != 7)
                return fail(index, "native geometry prologue mode");
            break;
        case 0x321: // ALD
        case 0x322: { // AST
            // Bits 76-77: 0 = plain, 1 = patch (.P) when Ra == RZ (Maxwell bit 46).
            // Ampere bit 79 = .O (output attributes, Maxwell bit 32).
            const u32 attr_mode = insn.Bits(76, 2);
            const bool patch = attr_mode == 1 && insn.Bits(24, 8) == 255;
            if (!patch && attr_mode) return fail(index, "native indexed/patch attribute access");
            const bool output_attr = insn.Bits(79, 1) != 0;
            const u32 address = insn.Bits(40, 10);
            const u32 components = insn.Bits(74, 2) + 1;
            if (address % 4 || address + components * 4 > 0x400 || insn.Bits(24, 8) != 255) {
                return fail(index, "native attribute address or indexing");
            }
            // a[0x5c] has no Maxwell meaning (Ampere uses it for a per-primitive hint such as the
            // shading rate). Nothing reads it back; dropping the store keeps full-rate shading.
            if (opcode == 0x322 && address == 0x5c && components == 1) break;
            u32 value_reg = opcode == 0x321 ? static_cast<u32>(dest) : insn.Bits(32, 8);
            if (value_reg == 255) {
                if (opcode == 0x321) break; // load into RZ: nothing to do
                // AST of RZ writes zeros: store them from zeroed scratch registers.
                for (u32 i = 0; i < components; ++i) mov_imm(250 + i, 0);
                value_reg = 250;
            }
            if (value_reg + components > 255) return fail(index, "native attribute register range");
            const u32 vertex = opcode == 0x321 ? insn.Bits(32, 8) : insn.Bits(64, 8);
            const u64 translated = (opcode == 0x321 ? 0xefd8000000000000ULL : 0xeff0000000000000ULL) |
                predicate | value_reg | (u64{255} << 8) | (u64{address} << 20) |
                (u64{output_attr} << 32) | (u64{vertex} << 39) | (u64{patch} << 46) |
                (u64{components - 1} << 47);
            result.instructions.push_back(translated);
            break;
        }
        case 0x387: case 0x987: case 0x983: { // Local spill loads and stores with a byte offset.
            const bool store = opcode != 0x983;
            const bool uniform = opcode == 0x987 || (!store && insn.Bits(91, 1));
            const u32 data = insn.Bits(32, 8), offset = insn.Bits(40, 24);
            u32 address = uniform ? uniform_register(store ? insn.Bits(64, 6) : data) : insn.Bits(24, 8);
            const u32 controls = uniform ? insn.words[2] & ~(0x08000000U | (store ? 0x3fU : 0U)) : insn.words[2];
            if (uniform && (address == ~0U || insn.Bits(24, 8) != 255 || !insn.Bits(91, 1)))
                return fail(index, "native local uniform address mode");
            const u32 width = insn.Bits(73, 3);
            if (width == 5 || width == 6) {
                const u32 count = 1U << (width - 4);
                const u32 first = store ? data : static_cast<u32>(dest);
                const u32 scratch = uses_uniform_bank ? 216U : 246U;
                if ((!uniform && address != 255 && address >= scratch) ||
                    (store ? insn.Bits(16, 8) != 0 : (!uniform && data != 0)) ||
                    (first == 255 ? !store : ((first & (count - 1)) || first + count > scratch)) ||
                    (offset & (count * 4 - 1)) || offset > 0x800000 - count * 4 ||
                    (store ? controls != (0x00100000U | (width << 9)) :
                             (controls != (0x00100000U | (width << 9)) &&
                              controls != (0x00300000U | (width << 9)))))
                    return fail(index, "native local vector spill mode");
                if (!store && address >= first && address < first + count) {
                    emit(0x5c98000000000000ULL | predicate | 251 | (u64{15} << 39) |
                         (u64{address} << 20));
                    address = 251;
                }
                // Private per-thread storage: preserve each word, including an all-zero RZ vector.
                for (u32 word = 0; word < count; ++word)
                    emit((store ? 0xef50000000000000ULL : 0xef40000000000000ULL) | predicate |
                         (first == 255 ? 255 : first + word) | (u64{address} << 8) |
                         (u64{offset + word * 4} << 20) | (u64{4} << 48));
                break;
            }
            const u32 scratch = uses_uniform_bank ? 216U : 246U;
            if ((!uniform && address != 255 && address >= scratch) ||
                (store && (insn.Bits(16, 8) || (data != 255 && data >= scratch))) ||
                (!store && ((!uniform && data) || dest >= scratch)) || width > 4 ||
                (store && width != 0 && width != 2 && width != 4) ||
                (offset & ((1U << (width / 2)) - 1)) ||
                offset > 0x800000 - (1U << (width / 2)) ||
                (store ? controls != (0x00100000U | (width << 9)) :
                         (controls != (0x00100000U | (width << 9)) &&
                          controls != (0x00300000U | (width << 9)))))
                return fail(index, "native local scalar spill mode");
            emit((store ? 0xef50000000000000ULL : 0xef40000000000000ULL) | predicate |
                 (store ? data : dest) | (u64{address} << 8) | (u64{offset} << 20) | (u64{width} << 48));
            break;
        }
        case 0x803: { // P2R PR, register merge source, immediate mask, byte select (76-77)
            if (insn.words[1] > 0x7f || (insn.words[2] & ~0x3000U))
                return fail(index, "native predicate-to-register mode");
            emit(base(0x38e8000000000000ULL) | (u64{insn.Bits(24, 8)} << 8) |
                 (u64{insn.words[1]} << 20) | (u64{insn.Bits(76, 2)} << 41));
            break;
        }
        case 0x804: { // R2P PR, register, immediate mask, byte select (76-77)
            if (insn.Bits(16, 8) || insn.words[1] > 0x7f || (insn.words[2] & ~0x3000U))
                return fail(index, "native register-to-predicate mode");
            emit(0x38f0000000000000ULL | predicate | (u64{insn.Bits(24, 8)} << 8) |
                 (u64{insn.words[1]} << 20) | (u64{insn.Bits(76, 2)} << 41));
            break;
        }
        case 0xc02: // MOV uniform register
        case 0x202: // MOV register
        case 0x802: // MOV immediate
        case 0xa02: { // MOV constant buffer
            if (insn.Bits(72, 4) != 15 || (insn.Bits(76, 16) & ~(opcode == 0xc02 ? 0x8000U : 0U))) return fail(index, "native MOV modifiers");
            if (opcode == 0x802) {
                result.instructions.push_back(base(0x0100000000000000ULL) | (u64{15} << 12) |
                    (u64{insn.words[1]} << 20));
            } else if (opcode == 0xc02) {
                // Any mapped uniform register, or URZ.
                const u32 source = insn.words[1] < 64 ? uniform_register(insn.words[1]) : ~0U;
                if (source == ~0U || insn.words[2] != 0x08000f00) return fail(index, "native uniform move source");
                emit(base(0x5c98000000000000ULL) | (u64{15} << 39) | (u64{source} << 20));
            } else if (opcode == 0x202) {
                if (insn.Bits(40, 24)) return fail(index, "native MOV register modifiers");
                result.instructions.push_back(base(0x5c98000000000000ULL) | (u64{15} << 39) |
                    (u64{insn.Bits(32, 8)} << 20));
            } else {
                if (!valid_cbuf() || insn.Bits(62, 2)) return fail(index, "native MOV constant buffer");
                result.instructions.push_back(base(0x4c98000000000000ULL) | (u64{15} << 39) | cbuf());
            }
            break;
        }
        case 0x223: case 0x423: case 0x623: case 0x823: case 0xa23: case 0xc23: case 0xe23: { // FFMA
            if (insn.Bits(76, 1) || (insn.Bits(81, 11) & ~(opcode == 0xe23 || opcode == 0xc23 ? 0x400U : 0U))) return fail(index, "native FFMA denormal/source mode");
            const u32 a = operand(0), b = operand(1), c = operand(2);
            emit(base(0x5980000000000000ULL) | (u64{a} << 8) | (u64{b} << 20) | (u64{c} << 39) |
                (u64{insn.Bits(77, 1)} << 50) | (u64{insn.Bits(78, 2)} << 51) | (u64{insn.Bits(80, 1)} << 53));
            break;
        }
        case 0x220: case 0x820: case 0xa20: case 0xc20: { // FMUL
            const u32 scale = insn.Bits(84, 3);
            if (insn.Bits(76, 1) || scale == 0 || insn.Bits(81, 3) ||
                insn.Bits(87, 4) || insn.Bits(91, 1) != static_cast<u32>(opcode == 0xc20) ||
                (scale != 4 && (!insn.Bits(80, 1) || insn.Bits(78, 2))))
                return fail(index, "native FMUL scale/mode");
            const u32 a = operand(0), b = operand(1);
            emit(base(0x5c68000000000000ULL) | (u64{a} << 8) | (u64{b} << 20) |
                (u64{insn.Bits(78, 2)} << 39) | (u64{std::array<u32, 8>{0, 3, 2, 1, 0, 6, 5, 4}[scale]} << 41) | (u64{insn.Bits(80, 1)} << 44) | (u64{insn.Bits(77, 1)} << 50));
            break;
        }
        case 0x221: case 0x421: case 0x621: case 0x821: case 0xa21: case 0xe21: { // FADD
            if (insn.Bits(81, 10) || insn.Bits(91, 1) != static_cast<u32>(opcode == 0xe21))
                return fail(index, "native FADD mode");
            const u32 a = operand(0), b = operand(insn.Bits(9, 3) == 2 || insn.Bits(9, 3) == 3 || insn.Bits(9, 3) == 7 ? 2 : 1);
            emit(base(0x5c58000000000000ULL) | (u64{a} << 8) | (u64{b} << 20) |
                (u64{insn.Bits(78, 2)} << 39) | (u64{insn.Bits(80, 1)} << 44) | (u64{insn.Bits(77, 1)} << 50));
            break;
        }
        case 0x209: case 0x809: case 0xa09: case 0xc09: { // FMNMX, including a uniform source
            // ponytail: a predicate output (bits 81-83) is dropped, no program has needed it yet
            if (insn.Bits(74, 6) || insn.Bits(84, 3) || (opcode != 0xc09 && insn.Bits(91, 1)))
                return fail(index, "native floating min/max mode");
            const u32 a = operand(0), b = operand(1);
            emit(base(0x5c60000000000000ULL) | (u64{a} << 8) | (u64{b} << 20) |
                 (u64{insn.Bits(87, 3)} << 39) | (u64{insn.Bits(90, 1)} << 42) |
                 (u64{insn.Bits(80, 1)} << 44));
            break;
        }
        case 0x308: case 0x908: case 0xb08: case 0xd08: { // MUFU
            const u32 operation = insn.Bits(74, 6);
            // Uniform-register sources set bit 91 as part of the operand form.
            const u32 modifiers = insn.Bits(80, 12) & ~(opcode == 0xd08 ? 0x800U : 0U);
            // Operation 9 is TANH: Maxwell has none, so it lowers to MUFU op 9, which only lowered
            // native programs emit (FPTanh). Its half-source form is not handled.
            if (operation > 9 || operation == 6 || operation == 7 || (operation == 9 && insn.Bits(73, 1)) ||
                modifiers)
                return fail(index, "native MUFU mode");
            // SM70+ MUFU.COS/SIN take the angle in turns (compilers multiply by 1/2pi first);
            // Eden's Maxwell MUFU takes radians (its RRO is a plain move), so scale by 2pi.
            const bool turns = operation == 0 || operation == 1;
            const auto to_radians = [&](u32 source) {
                emit(0x1e00000000000000ULL | predicate | 250 | (u64{source} << 8) |
                     (u64{0x40c90fdbU} << 20));
                return 250U;
            };
            if (insn.Bits(73, 1)) {
                if (opcode != 0x308 || insn.Bits(60, 2) > 1)
                    return fail(index, "native half special-function source");
                emit(0x5ca8000000000000ULL | predicate | 250 | (u64{2} << 8) | (u64{1} << 10) |
                     (u64{insn.Bits(32, 8)} << 20) | (u64{insn.Bits(60, 1)} << 41) |
                     (u64{insn.Bits(63, 1)} << 45) | (u64{insn.Bits(62, 1)} << 49));
                if (turns) to_radians(250);
                emit(0x5080000000000000ULL | predicate | 250 | (u64{250} << 8) | (u64{operation} << 20));
                emit(base(0x5ca8000000000000ULL) | (u64{1} << 8) | (u64{2} << 10) | (u64{250} << 20));
            } else {
                u32 src = operand(1);
                if (operation == 9) {
                    // Pure-Maxwell TANH: sign(x) * (1 - exp2(-2*log2(e)*|x|)) / (1 + exp2(-2*log2(e)*|x|)).
                    // Maxwell MUFU ops: Ex2 = 2, Rcp = 4. Scratch R249..R252 are above UR27 (R245).
                    emit(0x0400000000000000ULL | predicate | 249 | (u64{src} << 8) | (u64{0x80000000U} << 20));
                    emit(0x0400000000000000ULL | predicate | 250 | (u64{src} << 8) | (u64{0x7fffffffU} << 20));
                    emit(0x1e00000000000000ULL | predicate | 250 | (u64{250} << 8) | (u64{0xc038aa3bU} << 20));
                    emit(0x5080000000000000ULL | predicate | 250 | (u64{250} << 8) | (u64{2} << 20));
                    mov_imm(252, 0x3f800000U);
                    emit(0x5c58000000000000ULL | predicate | 251 | (u64{252} << 8) | (u64{250} << 20));
                    emit(0x5c58000000000000ULL | predicate | 250 | (u64{252} << 8) | (u64{250} << 20) | (u64{1} << 45));
                    emit(0x5080000000000000ULL | predicate | 251 | (u64{251} << 8) | (u64{4} << 20));
                    emit(0x5c68000000000000ULL | predicate | 250 | (u64{250} << 8) | (u64{251} << 20));
                    emit(base(0x5c40000000000000ULL) | (u64{250} << 8) | (u64{249} << 20) |
                         (u64{1} << 41) | (u64{7} << 48));
                } else {
                    if (turns) src = to_radians(src);
                    emit(base(0x5080000000000000ULL) | (u64{src} << 8) | (u64{operation} << 20));
                }
            }
            break;
        }
        case 0x526: { // IPA.PASS / CONSTANT with the attribute indexed by a uniform register
            const u32 index_register = uniform_register(insn.Bits(24, 8));
            if (index_register == ~0U || insn.Bits(32, 8) != 255 ||
                (insn.Bits(76, 4) != 0 && insn.Bits(76, 4) != 4) || insn.Bits(81, 3) != 7)
                return fail(index, "native indexed IPA mode");
            if (index_register == 255) {
                emit(base(0xe000000000000000ULL) | (u64{255} << 8) | (u64{255} << 20) |
                     (u64{insn.Bits(64, 8)} << 30) | (u64{insn.Bits(78, 1)} << 55));
                break;
            }
            // Maxwell IPA.IDX reads the whole byte address from the index register.
            emit(0x1c00000000000000ULL | predicate | 250 | (u64{index_register} << 8) |
                 (u64{insn.Bits(64, 8) * 4} << 20));
            emit(base(0xe000000000000000ULL) | (u64{250} << 8) | (u64{255} << 20) |
                 (u64{insn.Bits(64, 8)} << 30) | (u64{1} << 38) | (u64{insn.Bits(78, 1)} << 55));
            break;
        }
        case 0x326: { // IPA.PASS / CONSTANT, default or centroid sample location
            // Bits 76-77 are the sample mode (title 1 interpolates most varyings at the centroid),
            // bit 78 the constant mode; Maxwell keeps them at bits 52-53 and 55.
            if (insn.Bits(32, 8) != 255 || insn.Bits(76, 2) > 1 || insn.Bits(79, 1) ||
                insn.Bits(81, 3) != 7)
                return fail(index, "native IPA interpolation mode");
            emit(base(0xe000000000000000ULL) | (u64{255} << 8) | (u64{255} << 20) | (u64{insn.Bits(64, 8)} << 30) |
                 (u64{insn.Bits(76, 2)} << 52) | (u64{insn.Bits(78, 1)} << 55));
            break;
        }
        case 0x81a: { // SGXT Rd, Ra, n: the low n bits (BFE at position 0), sign-extended when bit 73 is set
            if ((insn.words[2] & ~0x200U) || insn.words[1] > 32 || dest >= 255)
                return fail(index, "native sign extend mode");
            emit(base(0x3800000000000000ULL) | (u64{insn.Bits(24, 8)} << 8) |
                 (u64{insn.words[1] << 8} << 20) | (u64{insn.Bits(73, 1)} << 48));
            break;
        }
        case 0x21a: { // SGXT Rd, Ra, Rb: low min(Rb, 32) bits (BFE at position 0), signed when bit 73 is set
            if ((insn.words[2] & ~0x200U) || insn.words[1] > 255 || dest >= 255)
                return fail(index, "native sign extend register mode");
            const u32 width = insn.Bits(32, 8);
            mov_imm(251, 32);
            emit(0x5c20000000000000ULL | predicate | 250 | (u64{width} << 8) | (u64{251} << 20) |
                 (u64{7} << 39));
            emit(0x3848000000000000ULL | predicate | 250 | (u64{250} << 8) | (u64{8} << 20));
            emit(base(0x5c00000000000000ULL) | (u64{insn.Bits(24, 8)} << 8) |
                 (u64{250} << 20) | (u64{insn.Bits(73, 1)} << 48));
            break;
        }
        case 0x226: {
            const u32 a = insn.Bits(24, 8), b = insn.Bits(32, 8), c = insn.Bits(64, 8);
            if ((insn.words[2] & ~0x6ffU) || (insn.words[1] & ~0xffU) || dest >= 246)
                return fail(index, "native dot product mode");
            emit(0x5c98000000000000ULL | predicate | 249 | (u64{c} << 20) | (u64{15} << 39));
            for (u32 i = 0; i < 4; ++i) {
                emit(0x3800000000000000ULL | predicate | 247 | (u64{a} << 8) |
                     (u64{i * 8} << 20) | (u64{8} << 28) | (u64{insn.Bits(73, 1)} << 48));
                emit(0x3800000000000000ULL | predicate | 248 | (u64{b} << 8) |
                     (u64{i * 8} << 20) | (u64{8} << 28) | (u64{insn.Bits(74, 1)} << 48));
                multiply_low(247, 248, 249, false, 249);
            }
            emit(base(0x5c98000000000000ULL) | (u64{249} << 20) | (u64{15} << 39));
            break;
        }
        case 0x299: { // USHF by a uniform amount, one register shifted (SHL/SHR, bit 75 wraps).
            const u32 dst = uniform_register(insn.Bits(16, 8)), low = uniform_register(insn.Bits(24, 8));
            const u32 shift = uniform_register(insn.Bits(32, 8)), high = uniform_register(insn.Bits(64, 8));
            const bool right = insn.Bits(76, 1) != 0, high_result = insn.Bits(80, 1) != 0;
            if (dst == ~0U || dst == 255 || low == ~0U || shift == ~0U || high == ~0U ||
                native_predicate != 7 || insn.Bits(73, 2) != 3 ||
                (insn.words[2] & ~0x000118ffU) != 0x08000600U)
                return fail(index, "native uniform register shift mode");
            u32 source;
            if (high_result && low == 255) source = high;        // (high:0) >> or << s, high word
            else if (!high_result && high == 255) source = low;  // (0:low) >> or << s, low word
            else return fail(index, "native uniform funnel shift");
            emit((right ? 0x5c28000000000000ULL : 0x5c48000000000000ULL) | predicate | dst |
                 (u64{source} << 8) | (u64{shift} << 20) | (u64{insn.Bits(75, 1)} << 39));
            break;
        }
        case 0x419: { // SHF.L[.W].U32.HI Rd, RZ, Rb, imm (high word of imm:0 << Rb)
            // .W (bit 75) wraps the shift (imm << (Rb & 31)); without it the shift clamps at 32,
            // which gives 0 for Rb >= 32, the same as Maxwell SHL without .W.
            if (insn.Bits(24, 8) != 255 || (insn.words[2] & ~0x8ffU) != 0x00010600)
                return fail(index, "native funnel shift immediate mode");
            mov_imm(250, insn.words[1]);
            emit(base(0x5c48000000000000ULL) | (u64{250} << 8) | (u64{insn.Bits(64, 8)} << 20) |
                 (u64{insn.Bits(75, 1)} << 39));
            break;
        }
        case 0x805: { // CS2R SRZ
            if (insn.Bits(72, 8) != 255 || !insn.Bits(80, 1) || dest >= 249) return fail(index, "native special-register read");
            mov_imm(static_cast<u32>(dest), 0);
            mov_imm(static_cast<u32>(dest) + 1, 0);
            break;
        }
        case 0x306: case 0xd06: { // I2F.{F16,F32}.{U,S}{8,16} Rd, Rs.B<n>/.H<n>, round-to-nearest
            // 0xd06 takes a uniform source (bit 91). Bit 74 signed, bits 75-76 dst fmt (1=F16, 2=F32),
            // bit 84 16-bit source, bits 60-61 byte or half selector: Maxwell I2F's bits 8-9, 10-11, 13, 41-42.
            const u32 source = opcode == 0xd06 ? uniform_register(insn.Bits(32, 8)) : insn.Bits(32, 8);
            const u32 dst_fmt = insn.Bits(75, 2);
            const u32 format = insn.words[2] & ~(0x1c00U | (opcode == 0xd06 ? 0x08000000U : 0U));
            const u32 selector = insn.Bits(60, 2);
            const bool half = format == 0x00100000U;
            if ((dst_fmt != 1 && dst_fmt != 2) || (format != 0U && !half) || (half && selector > 1) ||
                (insn.words[1] & 0xcfffff00U) || source == ~0U)
                return fail(index, "native byte-to-float conversion mode");
            emit(base(0x5cb8000000000000ULL) | (u64{dst_fmt} << 8) | (u64{half ? 1U : 0U} << 10) |
                 (u64{insn.Bits(74, 1)} << 13) | (u64{source} << 20) |
                 (u64{half ? selector * 2 : selector} << 41));
            break;
        }
        case 0x245: case 0xa45: case 0xc45: { // I2FP.F32.U32
            // Bits 78-79: rounding (RN/RM/RP/RZ), as Maxwell I2F's bits 39-40.
            if ((insn.words[2] & ~(0x400U | 0xc000U | (opcode == 0xc45 ? 0x08000000U : 0U))) != 0x00201000) return fail(index, "native packed integer-to-float format");
            const u32 src = operand(1, false);
            emit(base(0x5cb8000000000000ULL) | (u64{2} << 8) | (u64{2} << 10) | (u64{insn.Bits(74, 1)} << 13) | (u64{src} << 20) |
                 (u64{insn.Bits(78, 2)} << 39));
            break;
        }
        case 0x207: case 0x807: case 0xa07: { // Bitwise SEL
            const u32 a = operand(0, false), b = operand(1, false);
            emit(base(0x5ca0000000000000ULL) | (u64{a} << 8) | (u64{b} << 20) |
                (u64{insn.Bits(87, 3)} << 39) | (u64{insn.Bits(90, 1)} << 42));
            break;
        }
        case 0x208: case 0x808: case 0xa08: { // FSEL: the sources keep their .NEG/.ABS
            const u32 a = operand(0), b = operand(1);
            emit(base(0x5ca0000000000000ULL) | (u64{a} << 8) | (u64{b} << 20) |
                (u64{insn.Bits(87, 3)} << 39) | (u64{insn.Bits(90, 1)} << 42));
            break;
        }
        case 0x20a: case 0x80a: case 0xa0a: { // FSET.BF, combined with Pc (bits 87-90) by bits 74-75
            if (insn.Bits(64, 8) || insn.Bits(74, 2) == 3 || insn.Bits(81, 6) || insn.Bits(91, 1))
                return fail(index, "native floating comparison output mode");
            const u32 a = operand(0), b = operand(1);
            emit(base(0x5800000000000000ULL) | (u64{a} << 8) | (u64{b} << 20) |
                 (u64{insn.Bits(87, 4)} << 39) | (u64{insn.Bits(74, 2)} << 45) |
                 (u64{insn.Bits(76, 4)} << 48) | (u64{1} << 52) | (u64{insn.Bits(80, 1)} << 55));
            break;
        }
        case 0x434: { // HSETP2 with an immediate half pair: A swizzle 74-75 (neg 72, abs 73),
                      // combine 69-70, H_AND 71, compare 76-79, FTZ 80, P/Q 81-86, input 87-90.
            mov_imm(250, insn.words[1]);
            emit(0x5d20000000000000ULL | predicate | insn.Bits(84, 3) | (u64{insn.Bits(81, 3)} << 3) |
                 (u64{insn.Bits(80, 1)} << 6) | (u64{insn.Bits(24, 8)} << 8) | (u64{250} << 20) |
                 (u64{insn.Bits(76, 4)} << 35) | (u64{insn.Bits(87, 3)} << 39) |
                 (u64{insn.Bits(90, 1)} << 42) | (u64{insn.Bits(72, 1)} << 43) |
                 (u64{insn.Bits(73, 1)} << 44) | (u64{insn.Bits(69, 2)} << 45) |
                 (u64{insn.Bits(74, 2)} << 47) | (u64{insn.Bits(71, 1)} << 49));
            break;
        }
        case 0x20b: case 0x80b: case 0xa0b: case 0xc0b: // FSETP (0xc0b: uniform register b)
        case 0x20c: case 0x80c: case 0xa0c: case 0xc0c: { // ISETP
            const bool floating = (opcode & 0x1ff) == 0xb;
            if (!floating && insn.Bits(72, 1)) {
                // ISETP.EX: the high word of a 64-bit compare, the low word's result in the
                // predicate at 68-71. EQ is (a == b AND low), NE (a != b OR low), the orderings
                // (a strictly-ordered b) OR (a == b AND low); the first destination takes the
                // result and the second its complement. The instruction's own input must be PT.
                const u32 ex_compare = insn.Bits(76, 3);
                const u32 ex_combine = insn.Bits(74, 2);
                const u32 ex_pp = insn.Bits(87, 4);
                const u32 first = insn.Bits(81, 3), second = insn.Bits(84, 3);
                const u32 guard = native_predicate & 7;
                if (ex_compare == 0 || ex_compare == 7 || ex_combine > 2 ||
                    (first == second && first != 7)) {
                    return fail(index, "native extended integer comparison");
                }
                const u32 ea = operand(0, false), eb = operand(1, false);
                const u64 sign = u64{insn.Bits(73, 1)} << 48;
                const u64 low = (u64{insn.Bits(68, 3)} << 39) | (u64{insn.Bits(71, 1)} << 42);
                const auto isetp = [&](u32 target, u32 x, u32 y, u32 compare, u64 input, u32 combine) {
                    emit(0x5b60000000000000ULL | predicate | 7 | (u64{target} << 3) | (u64{x} << 8) |
                         (u64{y} << 20) | input | (u64{combine} << 45) | sign | (u64{compare} << 49));
                };
                if ((ex_compare == 2 || ex_compare == 5) && second == 7 && ex_pp == 7 && ex_combine == 0) {
                    // Maxwell's own combine with the low predicate.
                    isetp(first, ea, eb, ex_compare, low, ex_compare == 5 ? 1U : 0U);
                    break;
                }
                // The result goes through a scratch predicate, saved around it, that is neither the
                // guard nor a destination nor Pp: restoring it cannot undo an output, and the guard holds
                // for every step. The outputs copy it (RZ == RZ AND scratch, and AND !scratch), the
                // one that is also the guard last.
                u32 scratch = 6;
                while (scratch == guard || scratch == first || scratch == second ||
                       ((ex_pp & 7) != 7 && scratch == (ex_pp & 7))) --scratch;
                const u64 from_scratch = u64{scratch} << 39;
                save_predicate(1U << scratch);
                if (ex_compare == 2 || ex_compare == 5) {
                    isetp(scratch, ea, eb, ex_compare, low, ex_compare == 5 ? 1U : 0U);
                } else {
                    isetp(scratch, ea, eb, 2, low, 0);
                    isetp(scratch, ea, eb, ex_compare <= 3 ? 1U : 4U, from_scratch, 1); // LT/LE: LT, GT/GE: GT
                }
                if (ex_pp != 7 || ex_combine != 0) {
                    emit(0x5090000000000000ULL | predicate | (u64{scratch} << 3) | 7 |
                         (u64{scratch} << 12) | (u64{ex_combine} << 24) |
                         (u64{ex_pp} << 29) | (u64{7} << 39));
                }
                const bool second_first = first == guard;
                for (const u32 output : {second_first ? 1U : 0U, second_first ? 0U : 1U}) {
                    const u32 target = output ? second : first;
                    if (target != 7) isetp(target, 255, 255, 2, from_scratch | (u64{output} << 42), 0);
                }
                restore_predicate(1U << scratch);
                break;
            }
            const u32 a = operand(0, floating), b = operand(1, floating);
            const u32 combine = insn.Bits(74, 2);
            if (combine > 2) return fail(index, "native predicate combination");
            u64 out = (floating ? 0x5bb0000000000000ULL : 0x5b60000000000000ULL) | predicate |
                insn.Bits(84, 3) | (u64{insn.Bits(81, 3)} << 3) | (u64{a} << 8) | (u64{b} << 20) |
                (u64{insn.Bits(87, 3)} << 39) | (u64{insn.Bits(90, 1)} << 42) | (u64{combine} << 45);
            if (floating) out |= (u64{insn.Bits(80, 1)} << 47) | (u64{insn.Bits(76, 4)} << 48);
            else out |= (u64{insn.Bits(73, 1)} << 48) | (u64{insn.Bits(76, 3)} << 49);
            emit(out);
            break;
        }
        case 0x212: case 0x812: case 0xa12: case 0xc12: { // LOP3.LUT, any table, optional P = (result != 0) [OR/AND Pp]
            const u32 lut = insn.Bits(72, 8);
            const u32 pred_target = insn.Bits(81, 3);
            const u32 pop = insn.Bits(80, 1);
            const u32 pp = insn.Bits(87, 4);
            const bool combine_pp = pred_target != 7 && (pop != 0 || pp != 15);
            if ((opcode == 0x212 && insn.Bits(40, 24)) || (opcode == 0xa12 && insn.Bits(62, 2)))
                return fail(index, "native LUT/predicate mode");
            u32 b = 255;
            if (opcode == 0x212) {
                b = insn.Bits(32, 8);
            } else if (opcode == 0x812) {
                mov_imm(251, insn.words[1]);
                b = 251;
            } else if (opcode == 0xc12) {
                b = uniform_register(insn.Bits(32, 8));
                if (b == ~0U) return fail(index, "native uniform logic source");
            } else {
                b = operand(1, false);
            }
            const u32 a = insn.Bits(24, 8), c = insn.Bits(64, 8);
            if (!combine_pp) {
                emit(0x5be0000000000000ULL | predicate | dest | (u64{a} << 8) | (u64{b} << 20) |
                     (u64{lut} << 28) | (u64{pred_target == 7 ? 0U : 3U} << 36) | (u64{c} << 39) |
                     (u64{pred_target} << 48));
            } else {
                emit(0x5be0000000000000ULL | predicate | 250 | (u64{a} << 8) | (u64{b} << 20) |
                     (u64{lut} << 28) | (u64{c} << 39) | (u64{7} << 48));
                if (dest != 255)
                    emit(0x5c98000000000000ULL | predicate | dest | (u64{15} << 39) | (u64{250} << 20));
                // pop=0 (POR): Pu = (R250 != 0) OR Pp; pop=1 (PAND): Pu = (R250 != 0) AND Pp.
                emit(0x5b60000000000000ULL | predicate | 7 | (u64{pred_target} << 3) | (u64{250} << 8) |
                     (u64{255} << 20) | (u64{pp & 7} << 39) | (u64{(pp >> 3) & 1} << 42) |
                     (u64{pop ? 0U : 1U} << 45) | (u64{5} << 49));
            }
            break;
        }
        case 0x213: case 0xa13: case 0xc13: { // IABS: max(x, 0 - x), signed.
            if (insn.words[2] & ~(opcode == 0xc13 ? 0x08000000U : 0U))
                return fail(index, "native integer absolute mode");
            const u32 source = operand(1, false);
            emit(0x5c10000000000000ULL | predicate | 250 | (u64{255} << 8) | (u64{source} << 20) |
                 (u64{1} << 48));
            emit(base(0x5c20000000000000ULL) | (u64{source} << 8) | (u64{250} << 20) |
                 (u64{15} << 39) | (u64{1} << 48));
            break;
        }
        case 0x217: case 0x817: case 0xa17: case 0xc17: { // IMNMX register, immediate, cbuf or uniform operand.
            if ((insn.words[2] & ~(0x04000200U | (opcode == 0xc17 ? 0x08000000U : 0U))) != 0x03800000 ||
                (opcode != 0xa17 && opcode != 0x817 && insn.words[1] > 255U) ||
                (opcode == 0xa17 && (!valid_cbuf() || insn.Bits(62, 2))))
                return fail(index, "native integer min/max mode");
            // A 32-bit immediate wider than the immediate form's field goes through a register.
            const bool wide_immediate = opcode == 0x817 && insn.words[1] > 0x7ffffU;
            const u32 source = opcode == 0xc17   ? uniform_register(insn.words[1])
                               : opcode == 0xa17 ? operand(1, false)
                               : wide_immediate  ? 250U
                                                 : insn.words[1];
            if (source == ~0U) return fail(index, "native uniform min/max operand");
            if (wide_immediate) mov_imm(250, insn.words[1]);
            emit(base(opcode == 0x817 && !wide_immediate ? 0x3820000000000000ULL
                                                       : 0x5c20000000000000ULL) |
                 (u64{insn.Bits(24, 8)} << 8) | (u64{source} << 20) |
                 (u64{insn.Bits(87, 4)} << 39) | (u64{insn.Bits(73, 1)} << 48));
            break;
        }
        case 0x819: { // SHF.HI, immediate shift
            if ((insn.words[2] & ~255U) == 0x00010200U && insn.words[1] <= 32) {
                // SHF.L.U64.HI: extract the high word after shifting the actual 64-bit pair.
                mov_imm(251, insn.words[1]);
                emit(base(0x5bf8000000000000ULL) | (u64{insn.Bits(24, 8)} << 8) |
                     (u64{insn.Bits(64, 8)} << 39) | (u64{251} << 20) |
                     (u64{2} << 37));
                break;
            }
            const bool is_signed = insn.Bits(73, 2) == 2;
            if (!insn.Bits(80, 1) && !insn.Bits(76, 1) && insn.Bits(64, 8) == 255 &&
                insn.Bits(73, 2) == 3 && !insn.Bits(75, 1) && insn.words[1] <= 32) {
                emit(base(0x3848000000000000ULL) | (u64{insn.Bits(24, 8)} << 8) | (u64{insn.words[1]} << 20));
                break;
            }
            if (!insn.Bits(80, 1) && insn.Bits(76, 1) && insn.Bits(64, 8) == 255 &&
                (insn.Bits(73, 2) == 3 || is_signed) && !insn.Bits(75, 1) && insn.words[1] <= 32) {
                // SHF.R low word with a zero high word: a logical right shift.
                emit(base(0x3828000000000000ULL) | (u64{insn.Bits(24, 8)} << 8) | (u64{insn.words[1]} << 20));
                break;
            }
            if ((insn.Bits(73, 2) != 3 && !is_signed) || insn.Bits(75, 1) || !insn.Bits(80, 1) || insn.words[1] > 32) return fail(index, "native funnel-shift mode");
            const u32 low = insn.Bits(24, 8), high = insn.Bits(64, 8), shift = insn.words[1];
            if (insn.Bits(76, 1)) {
                if (low != 255) return fail(index, "native nonzero low right-shift word");
                emit(base(0x3828000000000000ULL) | (u64{high} << 8) | (u64{shift} << 20) |
                     (u64{is_signed} << 48));
            } else {
                if (is_signed) return fail(index, "native signed left funnel shift");
                emit(base(0x36f8000000000000ULL) | (u64{low} << 8) | (u64{high} << 39) | (u64{shift} << 20));
            }
            break;
        }
        case 0xc11: { // LEA Rd, Ra, URb, shift; low word with no carry output.
            const u32 b = uniform_register(insn.words[1]);
            if (insn.Bits(80, 1) && !insn.Bits(72, 1) && !insn.Bits(62, 2) &&
                insn.Bits(64, 8) == 255 && !(insn.words[1] & ~0xffU) && b != ~0U) {
                // LEA.HI.X Rd, Ra, URb, RZ, s: the high word of Ra << s plus the uniform base.
                const u64 shift = (u64{32 - insn.Bits(75, 5)} << 20) | (u64{insn.Bits(73, 1)} << 48);
                emit(0x3828000000000000ULL | predicate | 250 | (u64{insn.Bits(24, 8)} << 8) | shift);
                emit(base(0x5c10000000000000ULL) | (u64{250} << 8) | (u64{b} << 20));
                break;
            }
            if (b == ~0U || (insn.words[2] & ~0xf800U) != 0x0f8e00ffU)
                goto native_lea_low_word;
            emit(base(0x5c18000000000000ULL) | (u64{insn.Bits(24, 8)} << 8) |
                 (u64{b} << 20) | (u64{insn.Bits(75, 5)} << 39));
            break;
        }
        case 0xa11: { // LEA with constant base and carry predicate.
            if (insn.Bits(80, 1) && insn.Bits(81, 3) == 7 && insn.Bits(64, 8) == 255 && insn.Bits(75, 5) &&
                !insn.Bits(72, 1) && !insn.Bits(62, 2)) {
                // LEA.HI Rd, Ra, c[b][o], RZ, s: c[b][o] + (Ra >> (32 - s)), as 0x211's high form;
                // LEA.HI.X (bit 74) adds a carry predicate (bits 87-89, negate 90).
                const u32 b = operand(1, false);
                emit(0x3828000000000000ULL | predicate | 250 | (u64{insn.Bits(24, 8)} << 8) |
                     (u64{32 - insn.Bits(75, 5)} << 20) | (u64{insn.Bits(73, 1)} << 48));
                if (!insn.Bits(74, 1)) {
                    emit(base(0x5c10000000000000ULL) | (u64{250} << 8) | (u64{b} << 20));
                    break;
                }
                emit(0x5c10000000000000ULL | predicate | 250 | (u64{250} << 8) | (u64{b} << 20));
                const u32 condition = insn.Bits(87, 3), negate = insn.Bits(90, 1);
                if (condition != 7 || !negate) {
                    mov_imm(252, 1);
                    emit(0x5c10000000000000ULL | (u64{(negate << 3) | condition} << 16) | 250 |
                         (u64{250} << 8) | (u64{252} << 20));
                }
                emit(base(0x5c10000000000000ULL) | (u64{250} << 8) | (u64{255} << 20));
                break;
            }
            if (insn.Bits(74, 1)) {
                // LEA.HI.X with a constant base: the shifted high word plus the carry predicate.
                const u32 b = operand(1, false);
                const u64 shift = (u64{32 - insn.Bits(75, 5)} << 20) | (u64{insn.Bits(73, 1)} << 48);
                emit(0x3828000000000000ULL | predicate | 250 | (u64{insn.Bits(24, 8)} << 8) | shift);
                emit(0x5c10000000000000ULL | predicate | 250 | (u64{250} << 8) | (u64{b} << 20));
                carry_value(insn.Bits(87, 3), insn.Bits(90, 1));
                emit(base(0x5c10000000000000ULL) | (u64{250} << 8) | (u64{253} << 20));
                break;
            }
            if (insn.Bits(72, 1) || insn.Bits(80, 1) || insn.Bits(62, 2))
                return fail(index, "native constant LEA carry mode");
            const u32 b = operand(1, false);
            emit(base(0x5c18000000000000ULL) | (u64{insn.Bits(24, 8)} << 8) |
                (u64{b} << 20) | (u64{insn.Bits(75, 5)} << 39));
            if (insn.Bits(81, 3) != 7) // carry predicate is PT when the carry is unused
                emit(0x5b60000000000000ULL | predicate | 7 | (u64{insn.Bits(81, 3)} << 3) |
                (dest << 8) | (u64{b} << 20) | (u64{7} << 39) | (u64{1} << 49));
            break;
        }
        case 0x211: case 0x811: native_lea_low_word: { // LEA low word (0xc11: uniform Rb), no carry result
            if (insn.Bits(80, 1)) {
                if (opcode == 0xc11) return fail(index, "native uniform high effective address mode");
                // LEA.HI Rd, Ra, Rb (or an immediate, 0x811), RZ, s: Rb + high word of (Ra << s);
                // bit 73 sign-extends Ra. A register c (0x211) is the high word: Rb + ((Ra >> (32 - s)) | (Rc << s)).
                const u32 c = insn.Bits(64, 8);
                if (insn.Bits(72, 1) || insn.Bits(81, 3) != 7 ||
                    (c != 255 && (opcode != 0x211 || insn.Bits(73, 1) || c >= 250)) ||
                    (opcode == 0x211 && insn.Bits(62, 2)))
                    return fail(index, "native high effective address mode");
                u32 b = insn.Bits(32, 8);
                if (opcode == 0x811) {
                    b = insn.words[1] ? 251U : 255U;
                    if (b == 251) mov_imm(251, insn.words[1]);
                }
                const u64 shift = (u64{32 - insn.Bits(75, 5)} << 20) | (u64{insn.Bits(73, 1)} << 48);
                if (c != 255) {
                    emit(0x3828000000000000ULL | predicate | 250 | (u64{insn.Bits(24, 8)} << 8) | shift);
                    emit(0x3848000000000000ULL | predicate | 252 | (u64{c} << 8) | (u64{insn.Bits(75, 5)} << 20));
                    emit(0x5c40000000000000ULL | predicate | 250 | (u64{250} << 8) | (u64{252} << 20) | (u64{1} << 41));
                    emit(0x5c10000000000000ULL | predicate | 250 | (u64{250} << 8) | (u64{b} << 20));
                    if (insn.Bits(74, 1)) {
                        // LEA.HI.X: a carry predicate (bits 87-89, negate 90) on top of the sum.
                        const u32 condition = insn.Bits(87, 3), negate = insn.Bits(90, 1);
                        if (condition != 7 || !negate) {
                            mov_imm(252, 1);
                            emit(0x5c10000000000000ULL | (u64{(negate << 3) | condition} << 16) | 250 |
                                 (u64{250} << 8) | (u64{252} << 20));
                        }
                    }
                    emit(base(0x5c10000000000000ULL) | (u64{250} << 8) | (u64{255} << 20));
                } else if (b == 255) {
                    emit(base(0x3828000000000000ULL) | (u64{insn.Bits(24, 8)} << 8) | shift);
                } else {
                    emit(0x3828000000000000ULL | predicate | 250 | (u64{insn.Bits(24, 8)} << 8) | shift);
                    emit(base(0x5c10000000000000ULL) | (u64{250} << 8) | (u64{b} << 20));
                }
                break;
            }
            const u32 carry_out = insn.Bits(81, 3);
            if (opcode == 0x211 && carry_out != 7) {
                const u32 shift = insn.Bits(75, 5);
                if (native_predicate != 7 || (insn.words[1] & ~0xffU) ||
                    insn.words[2] != (0x078000ffU | (shift << 11) | (carry_out << 17)))
                    return fail(index, "native uniform LEA carry mode");
                const u32 b = insn.Bits(32, 8);
                if (!rewritten_uniform) {
                    // LEA Rd, Pp, Ra, Rb, shift: the sum, and its carry in Pp.
                    emit(base(0x5c18000000000000ULL) | (u64{insn.Bits(24, 8)} << 8) | (u64{b} << 20) |
                         (u64{shift} << 39));
                    emit(0x5b60000000000000ULL | predicate | 7 | (u64{carry_out} << 3) | (u64{dest} << 8) |
                         (u64{b} << 20) | (u64{7} << 39) | (u64{1} << 49));
                    break;
                }
                const u32 temporary = 6 - carry_out;
                const u32 mask = 1U << temporary;
                emit(0x5c18000000000000ULL | predicate | 250 | (u64{insn.Bits(24, 8)} << 8) |
                     (u64{b} << 20) | (u64{shift} << 39));
                save_predicate(mask);
                emit(0x5b60000000000000ULL | predicate | 7 | (u64{temporary} << 3) |
                     (u64{250} << 8) | (u64{b} << 20) | (u64{7} << 39) | (u64{1} << 49));
                emit(0x38e8000000070000ULL | 239 | (u64{239} << 8) | (u64{mask} << 20));
                restore_predicate(mask);
                emit(base(0x5c98000000000000ULL) | (u64{15} << 39) | (u64{250} << 20));
                break;
            }
            // Bit 72 is dropped; it only appears on addends that are already unsigned.
            if (insn.Bits(74, 1) || insn.Bits(80, 1) || insn.Bits(81, 3) != 7 ||
                (opcode == 0x211 && insn.Bits(62, 1)) || (opcode == 0xc11 && insn.Bits(62, 2)))
                return fail(index, "native LEA carry/high mode");
            // 0x211 bit 63 negates Rb (LEA Rd, Ra, -Rb, s), as Maxwell ISCADD's bit 48.
            u32 b = insn.Bits(32, 8);
            if (opcode == 0x811) { mov_imm(251, insn.words[1]); b = 251; }
            if (opcode == 0xc11) {
                b = operand(1, false);
                if (!operand_error.empty()) return fail(index, operand_error);
            }
            emit(base(0x5c18000000000000ULL) | (u64{insn.Bits(24, 8)} << 8) |
                 (u64{b} << 20) | (u64{insn.Bits(75, 5)} << 39) |
                 (u64{opcode == 0x211 ? insn.Bits(63, 1) : 0U} << 48));
            break;
        }
        case 0x210: case 0x810: case 0xa10: case 0xc10: { // IADD3 with zero third source and no carry outputs
            // 64-bit adds: IADD3 with a carry-out predicate (bits 81-83), then IADD3.X (bit 74) with
            // a carry-in predicate (bits 87-89, negate 90). Uniform forms keep UPn in R239 bit 6-n.
            // A negated b (bit 63; the immediate form has none) is left to the carry forms below.
            if ((opcode == 0x210 || opcode == 0x810 || opcode == 0xa10) && insn.Bits(64, 8) == 255 &&
                !insn.Bits(73, 1) && !insn.Bits(75, 2) && insn.Bits(84, 3) == 7 && insn.Bits(77, 4) == 15 &&
                !insn.Bits(72, 1) && (insn.Bits(81, 3) != 7 || insn.Bits(74, 1)) &&
                (opcode == 0x810 || !insn.Bits(63, 1))) {
                const bool carry_in = insn.Bits(74, 1) != 0;
                const u32 carry_out = insn.Bits(81, 3);
                const u32 a = insn.Bits(24, 8);
                if ((carry_in && carry_out != 7) || (opcode == 0x210 && (insn.words[1] & ~0xffU)) ||
                    (opcode == 0xa10 && !valid_cbuf()) ||
                    (rewritten_uniform && carry_out != 7 && carry_out > 1) ||
                    (rewritten_uniform && carry_in && insn.Bits(87, 3) > 1 && insn.Bits(87, 3) != 7))
                    return fail(index, "native integer carry mode");
                if (opcode == 0x810) {
                    emit(0x1c00000000000000ULL | predicate | 250 | (u64{a} << 8) | (u64{insn.words[1]} << 20));
                } else if (opcode == 0xa10) {
                    emit(0x5c10000000000000ULL | predicate | 250 | (u64{a} << 8) |
                         (u64{operand(1, false)} << 20)); // the constant bank through a load
                } else {
                    emit(0x5c10000000000000ULL | predicate | 250 | (u64{a} << 8) | (u64{insn.Bits(32, 8)} << 20));
                }
                const auto save = [&](u32 mask) { emit(0x38e8000000070000ULL | 253 | (u64{255} << 8) | (u64{mask} << 20)); };
                const auto restore = [&](u32 mask) { emit(0x38f0000000070000ULL | (u64{253} << 8) | (u64{mask} << 20)); };
                if (!carry_in) {
                    // carry = (a + b) < a, unsigned
                    const u32 target = rewritten_uniform ? 6 - carry_out : carry_out;
                    const u32 mask = 1U << target;
                    if (rewritten_uniform) save(mask);
                    emit(0x5b60000000000000ULL | predicate | 7 | (u64{target} << 3) | (u64{250} << 8) |
                         (u64{a} << 20) | (u64{7} << 39) | (u64{1} << 49));
                    if (rewritten_uniform) {
                        emit(0x38e8000000070000ULL | 239 | (u64{239} << 8) | (u64{mask} << 20));
                        restore(mask);
                    }
                    emit(base(0x5c98000000000000ULL) | (u64{15} << 39) | (u64{250} << 20));
                    break;
                }
                const u32 condition = insn.Bits(87, 3);
                const u32 source = rewritten_uniform && condition != 7 ? 6 - condition : condition;
                const u32 mask = 1U << source;
                mov_imm(252, 1);
                if (rewritten_uniform && condition != 7) {
                    save(mask);
                    emit(0x38f0000000070000ULL | (u64{239} << 8) | (u64{mask} << 20));
                }
                emit(0x5ca0000000000000ULL | predicate | 251 | (u64{252} << 8) | (u64{255} << 20) |
                     (u64{source} << 39) | (u64{insn.Bits(90, 1)} << 42));
                if (rewritten_uniform && condition != 7) restore(mask);
                emit(base(0x5c10000000000000ULL) | (u64{250} << 8) | (u64{251} << 20));
                break;
            }
            if (!(insn.words[1] & ~(opcode == 0x210 ? 0xffU | 0x80000000U : 0xffffffffU)) &&
                !insn.Bits(72, 2) &&
                insn.Bits(81, 3) != 7 && !insn.Bits(74, 1) && insn.Bits(77, 4) == 15 &&
                insn.Bits(87, 4) == 15) {
                // IADD3 R, P[, Q], a, [-]b, [-]c: the 34-bit sum, a negated source counting as ~x + 1
                // (Mesa NAK's IADD3 fold), built in R253 (.CC) with the carry count in R254 (.X). P is
                // set when the count reaches 1 and Q when it reaches 2; IADD3.X adds both back. The
                // uniform form keeps its predicates in R239, which this does not map.
                const u32 first_output = insn.Bits(81, 3), second_output = insn.Bits(84, 3);
                if (rewritten_uniform || first_output == second_output)
                    return fail(index, "native integer carry mode");
                const bool negate_b = opcode != 0x810 && insn.Bits(63, 1), negate_c = insn.Bits(75, 1);
                const u32 a = insn.Bits(24, 8);
                u32 b = opcode == 0x210 ? insn.Bits(32, 8) : operand(1, false), c = insn.Bits(64, 8);
                const auto invert = [&](u32& source, u32 target) {
                    emit(0x0400000000000000ULL | predicate | target | (u64{source} << 8) |
                         (u64{0xffffffffU} << 20) | (u64{2} << 53));
                    source = target;
                };
                if (negate_b) invert(b, 251);
                if (negate_c) invert(c, 252);
                const auto accumulate = [&](u32 source) {
                    emit(0x5c10000000000000ULL | predicate | 253 | (u64{253} << 8) | (u64{source} << 20) |
                         (u64{1} << 47));
                    emit(0x5c10000000000000ULL | predicate | 254 | (u64{254} << 8) | (u64{255} << 20) |
                         (u64{1} << 43));
                };
                emit(0x5c10000000000000ULL | predicate | 253 | (u64{a} << 8) | (u64{b} << 20) | (u64{1} << 47));
                emit(0x5c10000000000000ULL | predicate | 254 | (u64{255} << 8) | (u64{255} << 20) | (u64{1} << 43));
                if (c != 255) accumulate(c);
                if (negate_b || negate_c) {
                    mov_imm(250, u32{negate_b} + u32{negate_c});
                    accumulate(250);
                }
                if (dest != 255) emit(base(0x5c98000000000000ULL) | (u64{15} << 39) | (u64{253} << 20));
                // An output that is also the guard predicate is written last.
                const bool guard_first = (native_predicate & 7) != 7 && first_output == (native_predicate & 7);
                for (const u32 output : {guard_first ? 1U : 0U, guard_first ? 0U : 1U}) {
                    const u32 target = output ? second_output : first_output;
                    if (target == 7) continue;
                    mov_imm(250, output + 1);
                    emit(0x5b60000000000000ULL | predicate | 7 | (u64{target} << 3) | (u64{254} << 8) |
                         (u64{250} << 20) | (u64{7} << 39) | (u64{6} << 49));
                }
                break;
            }
            if (insn.Bits(74, 1) && !insn.Bits(72, 2)) {
                // IADD3.X R, a, [~]b, [~]c, P: a + b + c and the carry predicate of a previous add.
                // Carry outputs and a second carry input are not lowered (a + b + c + P can carry twice),
                // nor the uniform form, whose carry is in R239. The modifiers of b and c (bits 63 and
                // 75) are a bitwise NOT here: the + 1 of a negation comes in as the carry.
                if (insn.Bits(81, 3) != 7 || insn.Bits(84, 3) != 7 || insn.Bits(77, 4) != 15 ||
                    rewritten_uniform || (opcode == 0x210 && (insn.words[1] & ~0x800000ffU)))
                    return fail(index, "native integer carry mode");
                const u32 a = insn.Bits(24, 8);
                u32 b = opcode == 0x210 ? insn.Bits(32, 8) : operand(1, false), c = insn.Bits(64, 8);
                if (opcode != 0x810 && insn.Bits(63, 1)) {
                    emit(0x0400000000000000ULL | predicate | 251 | (u64{b} << 8) | (u64{0xffffffffU} << 20) |
                         (u64{2} << 53));
                    b = 251;
                }
                if (insn.Bits(75, 1)) {
                    emit(0x0400000000000000ULL | predicate | 252 | (u64{c} << 8) | (u64{0xffffffffU} << 20) |
                         (u64{2} << 53));
                    c = 252;
                }
                emit(0x5c10000000000000ULL | predicate | 250 | (u64{a} << 8) | (u64{b} << 20));
                emit(0x5c10000000000000ULL | predicate | 251 | (u64{250} << 8) | (u64{c} << 20));
                carry_value(insn.Bits(87, 3), insn.Bits(90, 1));
                emit(base(0x5c10000000000000ULL) | (u64{251} << 8) | (u64{253} << 20));
                break;
            }
            if (opcode == 0xa10 && insn.Bits(81, 3) != 7) {
                if (insn.Bits(64, 8) != 255 || insn.Bits(73, 4) || insn.Bits(84, 7) != 0x7f ||
                    insn.Bits(77, 4) != 15 || insn.Bits(63, 1) || insn.Bits(72, 1))
                    return fail(index, "native constant add carry mode");
                const u32 b = operand(1, false);
                emit(base(0x5c10000000000000ULL) | (u64{insn.Bits(24, 8)} << 8) | (u64{b} << 20));
                emit(0x5b60000000000000ULL | predicate | 7 | (u64{insn.Bits(81, 3)} << 3) |
                    (dest << 8) | (u64{b} << 20) | (u64{7} << 39) | (u64{1} << 49));
                break;
            }
            if (opcode == 0xa10 && insn.Bits(74, 1)) {
                if (insn.Bits(24, 8) != 255 || (insn.words[2] & ~0x07800000U) != 0x007fe4ffU)
                    return fail(index, "native extended constant add mode");
                const u32 b = operand(1, false);
                mov_imm(250, 1);
                emit(0x5ca0000000000000ULL | predicate | 250 | (u64{250} << 8) | (u64{255} << 20) |
                    (u64{insn.Bits(87, 3)} << 39) | (u64{insn.Bits(90, 1)} << 42));
                emit(base(0x5c10000000000000ULL) | (u64{b} << 8) | (u64{250} << 20));
                break;
            }
            // Third source, optionally negated (bit 75; 63 and 72 negate b and a). The immediate
            // form has no negation of b: bit 63 is the immediate's sign. Maxwell IADD reads both
            // negations together as .PO, and the hardware takes at most one of them.
            const bool negate_b = opcode != 0x810 && insn.Bits(63, 1);
            if (negate_b && insn.Bits(72, 1)) return fail(index, "native integer add modifiers");
            if (insn.Bits(64, 8) != 255 && (insn.Bits(73, 4) & ~4U) == 0 && insn.Bits(77, 7) == 0x7f && insn.Bits(84, 7) == 0x7f) {
                const u32 b = operand(1, false);
                emit(0x5c10000000000000ULL | predicate | 250 | (u64{insn.Bits(24, 8)} << 8) |
                    (u64{b} << 20) | (u64{negate_b} << 48) | (u64{insn.Bits(72, 1)} << 49));
                emit(base(0x5c10000000000000ULL) | (u64{250} << 8) | (u64{insn.Bits(64, 8)} << 20) |
                     (u64{insn.Bits(75, 1)} << 48));
                break;
            }
            // ponytail: bits 72, 75, 76 (operand modifiers) are dropped
            if (insn.Bits(64, 8) != 255 || insn.Bits(73, 1) || insn.Bits(77, 7) != 0x7f || insn.Bits(84, 7) != 0x7f) return fail(index, "native integer carry/third source");
            if (opcode == 0xa10 || opcode == 0xc10) {
                if (opcode == 0xc10 && (insn.words[1] & ~0x8000003fU)) return fail(index, "native uniform add operand");
                const u32 b = operand(1, false);
                emit(base(0x5c10000000000000ULL) | (u64{insn.Bits(24, 8)} << 8) | (u64{b} << 20) |
                    (u64{insn.Bits(63, 1)} << 48) | (u64{insn.Bits(72, 1)} << 49));
            } else if (opcode == 0x210) {
                if (insn.words[1] & ~0x800000ffU) return fail(index, "native integer add register modifiers");
                emit(base(0x5c10000000000000ULL) | (u64{insn.Bits(24, 8)} << 8) |
                     (u64{insn.Bits(32, 8)} << 20) | (u64{insn.Bits(63, 1)} << 48) | (u64{insn.Bits(72, 1)} << 49));
            } else {
                emit(base(0x1c00000000000000ULL) | (u64{insn.Bits(24, 8)} << 8) | (u64{insn.words[1]} << 20) | (u64{insn.Bits(72, 1)} << 56));
            }
            break;
        }
        case 0x949: case 0x958: { // Captured BRX / BRXU with absolute native-PC table values
            if (insn.Bits(12, 4) != 7 || (insn.words[2] & ~0x3ffffU) != (opcode == 0x958 ? 0x0b800000U : 0x03800000U))
                return fail(index, "native computed branch mode");
            const u64 raw = insn.words[1] | (u64{insn.words[2] & 0x3ffff} << 32);
            const s64 relative = static_cast<s64>(raw << 14) >> 14;
            if (s64{index} * 16 + 16 + relative != 0)
                return fail(index, "native computed branch relative base");
            const s64 offset = -s64{address_of(static_cast<u32>(result.instructions.size()))} - 8;
            if (offset < -0x800000) return fail(index, "native computed branch range");
            const u32 source = opcode == 0x958 ? uniform_register(insn.Bits(24, 8)) : insn.Bits(24, 8);
            if (source == ~0U) return fail(index, "native uniform computed branch source");
            emit(0xe25000000000000fULL | predicate | (u64{source} << 8) |
                 ((static_cast<u64>(offset) & 0xffffff) << 20));
            computed_branch = true;
            break;
        }
        case 0x944: { // Verified CALL.REL.NOINC with R55 holding the return PC
            const auto terminal_float_tail = [&] {
                if (index + 2 >= code.size()) return false;
                for (size_t tail = index + 2; tail < code.size(); ++tail) {
                    const auto& next = code[tail];
                    if (next.words[3] & 0xc00001ffU) return false;
                    if (next.words[0] == 0x794d && next.words[1] == 0 &&
                        next.words[2] == 0x03800000)
                        return true;
                    const u32 form = next.words[0] & 0xffffU;
                    if ((form != 0x7209 && form != 0x7809) ||
                        (next.words[2] != 0x07810000 && next.words[2] != 0x03810000) ||
                        (form == 0x7209 && next.words[1] > 255))
                        return false;
                }
                return false;
            };
            // A predicated NOINC forward transfer can terminate a loop at its
            // reconvergence point without a return-link setup or matching RET.
            if (native_predicate != 7 && (insn.words[0] & ~0xf000U) == 0x944 &&
                insn.words[1] == 16 && insn.words[2] == 0x03c00000 &&
                (insn.words[3] & 0xc00001ffU) == 0 &&
                index + 2 < code.size() && code[index + 1].words[0] == 0x7947 &&
                (code[index + 1].words[2] & ~0x3ffffU) == 0x03800000 &&
                (code[index + 1].words[3] & 0xc00001ffU) == 0 &&
                (std::none_of(code.begin(), code.end(), [](const Instruction& candidate) {
                    return candidate.Bits(0, 12) == 0x950;
                }) || terminal_float_tail() ||
                 // Transfer straight onto a BSYNC: an unrelated RET elsewhere is not this
                 // call's return (Pokopia character creator face).
                 ((code[index + 2].words[0] & 0xffffU) == 0x7941 &&
                  (code[index + 2].words[3] & 0xc00001ffU) == 0))) {
                relocations.push_back({static_cast<u32>(result.instructions.size()), index + 2});
                emit(0xe24000000000000fULL | predicate);
                break;
            }
            // The link is the register last set to the return address (MOV Rx, imm), which the
            // compiler may schedule some instructions ahead of the call: nothing between, in the
            // same straight-line code, may write it.
            u32 link = ~0U;
            std::array<bool, 256> written{};
            for (u32 prior = index; prior-- > 0 && index - prior <= 64;) {
                const Instruction& candidate = code[prior];
                const u32 prior_opcode = candidate.Bits(0, 12);
                if ((candidate.words[0] & ~0x00ff0000U) == 0x00007802 &&
                    candidate.words[1] == (index + 1) * 16 && candidate.words[2] == 0xf00) {
                    link = candidate.Bits(16, 8);
                    break;
                }
                if (prior_opcode == 0x947 || prior_opcode == 0x949 || prior_opcode == 0x958 ||
                    prior_opcode == 0x944 || prior_opcode == 0x950 || prior_opcode == 0x94d ||
                    prior_opcode == 0x945 || prior_opcode == 0x941 || prior_opcode == 0x942)
                    break;
                const u32 written_reg = candidate.Bits(16, 8);
                written[written_reg] = true;
                if (prior_opcode == 0x225 || prior_opcode == 0x625 || prior_opcode == 0x825)
                    written[(written_reg + 1) & 0xff] = true;
            }
            // ponytail: a call from the post-exit library region is lowered like a main call;
            // its return relies on the library RET.REL.NODEC base
            if (insn.words[0] != 0x7944 || (insn.words[2] & ~0x3ffffU) != 0x03c00000 ||
                link >= 250 || written[link])
                return fail(index, "native call linkage mode");
            const u64 raw = insn.words[1] | (u64{insn.words[2] & 0x3ffff} << 32);
            const s64 relative = static_cast<s64>(raw << 14) >> 14;
            const s64 target = s64{index} * 16 + 16 + relative;
            if (target < 0 || target % 16) return fail(index, "native call destination alignment");
            for (size_t call = 0; call < call_targets.size(); ++call) {
                if (call_targets[call] == target / 16 && call_links[call] != link)
                    return fail(index, "native inconsistent call linkage");
            }
            call_targets.push_back(static_cast<u32>(target / 16));
            call_links.push_back(link);
            relocations.push_back({static_cast<u32>(result.instructions.size()), target / 16});
            emit(0xe26000000007000fULL);
            break;
        }
        case 0x950: { // Verified RET.REL.NODEC epilogue restoring the call link
            const u32 return_reg = insn.Bits(24, 8);
            // The return register is the link itself, or the last write to it in this function
            // is a copy of the link (MOV or IMAD.MOV.U32 Rd, RZ, RZ, Rlink).
            const auto copies_link = [&](const Instruction& prior) {
                if (prior.Bits(16, 8) != return_reg || prior.Bits(12, 4) != 7) return false;
                if ((prior.words[0] & 0xff00ffffU) == 0x00007202U)
                    return prior.words[1] == *active_link && prior.words[2] == 0xf00;
                if ((prior.words[0] & 0xff00ffffU) == 0xff007224U)
                    return prior.words[1] == 0xff && prior.words[2] == (0x078e0000U | *active_link);
                return false;
            };
            bool linked = active_link && return_reg == *active_link;
            for (u32 prior = index; active_link && !linked && prior-- > active_entry;) {
                if (copies_link(code[prior])) linked = true;
                else if (code[prior].Bits(16, 8) == return_reg) break;
            }
            if (!main_exited || !linked ||
                (insn.words[0] & 0x00ffffffU) != 0x00007950 || return_reg >= 249 ||
                (insn.words[2] & ~0x3ffffU) != 0x03c00000 || !barrier_tokens.empty())
                return fail(index, "native return linkage mode");
            const u64 raw = insn.words[1] | (u64{insn.words[2] & 0x3ffff} << 32);
            const s64 relative = static_cast<s64>(raw << 14) >> 14;
            if (s64{index} * 16 + 16 + relative != 0)
                return fail(index, "native return relative base");
            emit(0xe32000000007000fULL);
            bool complete = !computed_branch;
            for (u32 target : call_targets) complete &= target <= index;
            if (complete) return finish(index);
            break;
        }
        case 0x945: case 0x941: case 0x942: case 0x948: case 0x348: // (+ WARPSYNC, immediate or register mask)
            // BSSY / BSYNC / BREAK only manage warp reconvergence: BSYNC waits for the other
            // threads and falls through, BREAK drops the thread from that wait. Eden runs threads
            // independently, so all three are no-ops (a SYNC would wrongly jump, and a branch
            // out of a lowered SSY region would leave its token on Eden's flow stack).
            break;
        case 0x845: case 0x906: { // I2FP.F32 / I2F.F32 of a 32-bit immediate, folded to the exact float.
            const bool is_signed = insn.Bits(74, 1);
            if ((insn.words[2] & ~(0xc000U | 0x400U)) != 0x00201000 || dest == 255)
                return fail(index, "native integer immediate conversion mode");
            const s64 value = is_signed ? s64{static_cast<s32>(insn.words[1])} : s64{insn.words[1]};
            if (value > (1 << 24) || value < -(1 << 24))
                return fail(index, "native integer immediate conversion range");
            const float fval = static_cast<float>(value);
            u32 fbits = 0;
            std::memcpy(&fbits, &fval, sizeof(fbits));
            mov_imm(static_cast<u32>(dest), fbits);
            break;
        }
        case 0x947: { // BRA
            if ((insn.words[2] & ~0x3ffffU) == 0x0b800000U) {
                // The offset's two low bits: .DIV (2) branches when the warp has diverged, .CONV (3)
                // when its active threads are the mask in the uniform register at 24-31. The
                // compiler puts warp-synchronous fast paths behind them (VOTEU, then an inline
                // SHFL or a library call). Lanes are emulated converged, so .CONV always branches
                // and .DIV never does; either path computes the same value.
                const u32 mode = insn.words[1] & 3;
                if ((insn.words[0] & 0x00ffffffU) != 0x7947U || mode < 2 ||
                    (mode == 3 && insn.Bits(24, 8) >= 63))
                    return fail(index, "native divergence branch mode");
                if (mode == 2) break;
                insn.words[0] = 0x7947;
                insn.words[1] &= ~3U;
                insn.words[2] = 0x03800000 | (insn.words[2] & 0x3ffffU);
            } else if ((insn.words[1] & 3) == 1) {
                // .U (offset bits 0-1 = 1): the whole warp branches or none of it does, as a plain
                // BRA here (DK Bananza's fragment shaders). Nothing but Pc (87-90) and the offset.
                if ((insn.words[2] & 0xf87c0000U) || (insn.words[3] & 0x1ffU))
                    return fail(index, "native branch convergence mode");
                insn.words[1] &= ~3U;
            }
            u64 branch_predicate = predicate;
            if (opcode == 0x947 && insn.Bits(87, 4) != 7) {
                if (insn.Bits(12, 4) != 7) {
                    relocations.push_back({static_cast<u32>(result.instructions.size()), index + 1});
                    emit(0xe24000000000000fULL | (u64{insn.Bits(12, 4) ^ 8U} << 16));
                }
                branch_predicate = u64{insn.Bits(87, 4)} << 16;
            } else if (insn.Bits(87, 4) != 7) {
                return fail(index, "native extra branch condition");
            }
            const u64 raw = insn.words[1] | (u64{insn.words[2] & 0x3ffff} << 32);
            const s64 relative = static_cast<s64>(raw << 14) >> 14;
            const s64 target = s64{index} * 16 + 16 + relative;
            if (target < 0 || target % 16) return fail(index, "native branch destination alignment");
            relocations.push_back({static_cast<u32>(result.instructions.size()), target / 16});
            emit(0xe24000000000000fULL | branch_predicate);
            if (target == s64{index} * 16 && branch_predicate == (u64{7} << 16)) {
                if (computed_branch) return finish(index); // the closing self-branch
                bool only_nops = true;
                for (u32 k = index + 1; k < code.size(); ++k) {
                    const u32 kop = code[k].Bits(0, 12);
                    if (kop != 0x918 && code[k].Bits(12, 4) != 15) {
                        only_nops = false;
                        break;
                    }
                }
                if (only_nops) return finish(index);
            }
            break;
        }
        case 0x94d: { // EXIT
            if (geometry_exit && index * sizeof(Instruction) < geometry_exit->handler) {
                relocations.push_back({static_cast<u32>(result.instructions.size()),
                                       static_cast<s64>(geometry_exit->handler / sizeof(Instruction))});
                emit(0xe24000000000000fULL | predicate);
                break;
            }
            if (atexit_active && atexit_target) {
                if (insn.Bits(84, 2) || insn.Bits(87, 4) != 7 ||
                    index * 16 >= *atexit_target)
                    return fail(index, "native ATEXIT transfer mode");
                relocations.push_back({static_cast<u32>(result.instructions.size()), *atexit_target / 16});
                emit(0xe24000000000000fULL | predicate);
                break;
            }
            if (insn.Bits(84, 2)) {
                return fail(index, "native conditional/special EXIT");
            }
            if (insn.Bits(87, 4) != 7) {
                // @Pg EXIT Pc: exits when both hold; skip over a Pc-predicated EXIT unless Pg.
                if (native_predicate != 7) {
                    relocations.push_back({static_cast<u32>(result.instructions.size()), index + 1});
                    emit(0xe24000000000000fULL | (u64{native_predicate ^ 8U} << 16));
                }
                emit(0xe30000000000000fULL | (u64{insn.Bits(87, 4)} << 16));
                break;
            }
            result.instructions.push_back(0xe30000000000000fULL | predicate);
            if (insn.Bits(12, 4) != 7) break;
            if (!barrier_tokens.empty()) return fail(index, "native unclosed reconvergence scope");
            if (call_targets.empty()) {
                const bool pending_branch = std::any_of(relocations.begin(), relocations.end(),
                    [&](const Relocation& relocation) { return relocation.target > index; });
                if (!pending_branch && !computed_branch) return finish(index);
                break;
            }
            if (main_exited) {
                // A library function may end the shader instead of returning (Eden inlines
                // calls, so this is an ordinary exit at that point).
                bool complete = std::none_of(relocations.begin(), relocations.end(),
                    [&](const Relocation& relocation) { return relocation.target > index; });
                for (u32 target : call_targets) complete &= target <= index;
                if (complete && !computed_branch) return finish(index);
                break;
            }
            for (u32 target : call_targets) {
                if (target <= index) return fail(index, "native call target overlaps main program");
            }
            main_exited = true;
            break;
        }
        default:
            return fail(index, "unsupported native opcode");
        }
        if (!operand_error.empty()) return fail(index, operand_error);
        if (checked_guard) {
            // R253 holds the guest predicate under the guard, and an unguarded (PT) write outside
            // the scratch registers would run when the guard is false.
            for (size_t i = guarded_begin; i < result.instructions.size(); ++i) {
                const u64 word = result.instructions[i];
                const u32 target = static_cast<u32>(word & 0xff);
                if (target == 253 || (((word >> 16) & 0xf) == 7 && target < 250))
                    return fail(index, "native uniform arithmetic predication");
            }
        }
        if (output_mask) {
            emit(0x38e8000000070000ULL | 239 | (u64{239} << 8) | (u64{output_mask} << 20));
            emit(0x38f0000000070000ULL | (u64{254} << 8) | (u64{output_mask} << 20));
        }
        if (guarded_uniform) restore_predicate(guard_mask);
    }
    return fail(static_cast<u32>(code.size()), main_exited ? "native program lacks captured library return" : "native program has no unconditional EXIT");
}

inline LoweredProgram LowerToMaxwell(std::span<const Instruction> code, bool geometry_stage,
                                     bool support_cooperative_matrix = false) {
    return LowerToMaxwell(code, LoweringOptions{.geometry_stage = geometry_stage,
                                                .support_cooperative_matrix =
                                                    support_cooperative_matrix});
}

} // namespace Shader::Ampere

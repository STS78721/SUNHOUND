//! Maxwell CFG builder: basic block discovery, BRA/CAL/SSY/PBK/PCNT/BRX jump-table resolution.

use crate::decode::{DecodedInst, OpKind, RZ};
use crate::protocol::JobConfig;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

#[derive(Debug, Clone)]
pub struct BasicBlock {
    pub id: u32,
    pub start_addr: u32,
    pub insts: Vec<DecodedInst>,
    pub fallthrough: Option<u32>,
}

#[derive(Debug, Clone)]
pub enum Region {
    Block(usize),
    Loop {
        start: usize,
        end: usize,
        body: Vec<Region>,
    },
}

#[derive(Debug, Clone)]
pub struct SubCfg {
    pub entry_addr: u32,
    pub blocks: Vec<BasicBlock>,
    pub addr_to_block: BTreeMap<u32, usize>,
    pub regions: Vec<Region>,
}

#[derive(Debug, Clone)]
pub struct StructuredProgram {
    pub main: SubCfg,
    pub callees: BTreeMap<u32, SubCfg>,
}

#[derive(Debug, Clone)]
pub struct Cfg {
    pub entry_addr: u32,
    pub blocks: Vec<BasicBlock>,
    pub addr_to_block: BTreeMap<u32, usize>,
    pub structured: Option<StructuredProgram>,
    pub has_calls: bool,
    pub has_brx: bool,
    pub has_ssy: bool,
    pub is_single_block: bool,
}

fn build_regions_for_blocks(
    blocks: &[BasicBlock],
    addr_to_block: &BTreeMap<u32, usize>,
    brx_targets: &BTreeMap<u32, Vec<u32>>,
) -> Option<Vec<Region>> {
    if blocks.is_empty() {
        return None;
    }

    // Collect all back-edge intervals [target_idx, src_idx] where target_idx <= src_idx.
    let mut intervals: Vec<(usize, usize)> = Vec::new();
    for (i, blk) in blocks.iter().enumerate() {
        if let Some(last) = blk.insts.iter().rev().find(|ins| !ins.is_always_false()) {
            if last.kind == OpKind::Bra {
                let tgt_addr = last.branch_target();
                if let Some(&t_idx) = addr_to_block.get(&tgt_addr) {
                    if t_idx <= i {
                        intervals.push((t_idx, i));
                    }
                }
            } else if last.kind == OpKind::Brx {
                if let Some(tgts) = brx_targets.get(&last.addr) {
                    for &tgt_addr in tgts {
                        if let Some(&t_idx) = addr_to_block.get(&tgt_addr) {
                            if t_idx <= i {
                                intervals.push((t_idx, i));
                            }
                        }
                    }
                }
            }
        }
        if let Some(ft_addr) = blk.fallthrough {
            if let Some(&t_idx) = addr_to_block.get(&ft_addr) {
                if t_idx <= i {
                    intervals.push((t_idx, i));
                }
            }
        }
    }

    // Normalize intervals into a strict nesting tree by merging same-header and crossing
    // intervals to fixed point.
    loop {
        intervals.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
        intervals.dedup();
        let mut merged = false;
        'outer: for i in 0..intervals.len() {
            for j in (i + 1)..intervals.len() {
                let (a1, b1) = intervals[i];
                let (a2, b2) = intervals[j];
                if a1 == a2 || (a1 < a2 && a2 <= b1 && b1 < b2) {
                    intervals[i] = (a1, b1.max(b2));
                    intervals.remove(j);
                    merged = true;
                    break 'outer;
                }
            }
        }
        if !merged {
            break;
        }
    }

    fn build_range(lo: usize, hi: usize, intervals: &[(usize, usize)]) -> Vec<Region> {
        let mut out = Vec::new();
        let mut cur = lo;
        while cur <= hi {
            let mut best: Option<(usize, usize)> = None;
            for &(s, e) in intervals {
                if s == cur && e <= hi {
                    if best.map_or(true, |(_, be)| e > be) {
                        best = Some((s, e));
                    }
                }
            }
            if let Some((s, e)) = best {
                let inner: Vec<(usize, usize)> = intervals
                    .iter()
                    .copied()
                    .filter(|&(is, ie)| is >= s && ie <= e && !(is == s && ie == e))
                    .collect();
                let body = build_range(s, e, &inner);
                out.push(Region::Loop {
                    start: s,
                    end: e,
                    body,
                });
                cur = e + 1;
            } else {
                out.push(Region::Block(cur));
                cur += 1;
            }
        }
        out
    }

    Some(build_range(0, blocks.len() - 1, &intervals))
}

fn build_subgraph(
    all_insts: &[DecodedInst],
    addr_to_idx: &BTreeMap<u32, usize>,
    entry_addr: u32,
    job: &JobConfig,
) -> Option<(SubCfg, BTreeSet<u32>)> {
    if !addr_to_idx.contains_key(&entry_addr) {
        return None;
    }

    let mut leaders: BTreeSet<u32> = BTreeSet::new();
    let mut visited_starts: BTreeSet<u32> = BTreeSet::new();
    let mut queue: VecDeque<u32> = VecDeque::new();
    let mut called_targets: BTreeSet<u32> = BTreeSet::new();
    let mut brx_targets: BTreeMap<u32, Vec<u32>> = BTreeMap::new();

    leaders.insert(entry_addr);
    queue.push_back(entry_addr);

    while let Some(start) = queue.pop_front() {
        if !visited_starts.insert(start) {
            continue;
        }
        let Some(&start_idx) = addr_to_idx.get(&start) else {
            continue;
        };
        let mut idx = start_idx;
        let mut recent_insts: Vec<DecodedInst> = Vec::new();
        while idx < all_insts.len() {
            let inst = all_insts[idx];
            if inst.is_always_false() {
                idx += 1;
                continue;
            }
            recent_insts.push(inst);
            match inst.kind {
                OpKind::Bra => {
                    let target = inst.branch_target();
                    if addr_to_idx.contains_key(&target) {
                        leaders.insert(target);
                        queue.push_back(target);
                    }
                    if !inst.is_unconditional_terminator() {
                        let fall = next_inst_addr(inst.addr);
                        if addr_to_idx.contains_key(&fall) {
                            leaders.insert(fall);
                            queue.push_back(fall);
                        }
                    }
                    break;
                }
                OpKind::Brx => {
                    let base = inst.branch_target();
                    let targets = resolve_brx_targets(&recent_insts, inst, base, job, addr_to_idx);
                    for &t in &targets {
                        leaders.insert(t);
                        queue.push_back(t);
                    }
                    brx_targets.insert(inst.addr, targets);
                    if !inst.is_unconditional_terminator() {
                        let fall = next_inst_addr(inst.addr);
                        if addr_to_idx.contains_key(&fall) {
                            leaders.insert(fall);
                            queue.push_back(fall);
                        }
                    }
                    break;
                }
                OpKind::Cal => {
                    let target = inst.branch_target();
                    if !addr_to_idx.contains_key(&target) {
                        return None;
                    }
                    called_targets.insert(target);
                    let fall = next_inst_addr(inst.addr);
                    if addr_to_idx.contains_key(&fall) {
                        leaders.insert(fall);
                        queue.push_back(fall);
                    }
                    break;
                }
                OpKind::Ssy | OpKind::Pbk | OpKind::Pcnt | OpKind::Pret | OpKind::Sync | OpKind::Brk | OpKind::Cont => {
                    return None;
                }
                OpKind::Exit | OpKind::Ret => {
                    if !inst.is_unconditional_terminator() {
                        let fall = next_inst_addr(inst.addr);
                        if addr_to_idx.contains_key(&fall) {
                            leaders.insert(fall);
                            queue.push_back(fall);
                        }
                    }
                    break;
                }
                _ => {
                    idx += 1;
                }
            }
        }
    }

    let leader_list: Vec<u32> = leaders.into_iter().collect();
    let leader_set: BTreeSet<u32> = leader_list.iter().copied().collect();
    let mut blocks = Vec::with_capacity(leader_list.len());
    let mut addr_to_block = BTreeMap::new();

    for &start in &leader_list {
        let Some(&start_idx) = addr_to_idx.get(&start) else {
            continue;
        };
        let mut insts = Vec::new();
        let mut idx = start_idx;
        let mut fallthrough = None;

        while idx < all_insts.len() {
            let inst = all_insts[idx];
            if idx != start_idx && leader_set.contains(&inst.addr) {
                fallthrough = Some(inst.addr);
                break;
            }
            insts.push(inst);
            if !inst.is_always_false() {
                if inst.is_terminator() || inst.kind == OpKind::Cal {
                    if inst.kind == OpKind::Cal || !inst.is_unconditional_terminator() {
                        let fall = next_inst_addr(inst.addr);
                        if addr_to_idx.contains_key(&fall) {
                            fallthrough = Some(fall);
                        }
                    }
                    break;
                }
            }
            idx += 1;
        }

        let block_id = blocks.len() as u32;
        addr_to_block.insert(start, block_id as usize);
        blocks.push(BasicBlock {
            id: block_id,
            start_addr: start,
            insts,
            fallthrough,
        });
    }

    let regions = build_regions_for_blocks(&blocks, &addr_to_block, &brx_targets)?;
    Some((
        SubCfg {
            entry_addr,
            blocks,
            addr_to_block,
            regions,
        },
        called_targets,
    ))
}

fn build_structured_program(
    all_insts: &[DecodedInst],
    addr_to_idx: &BTreeMap<u32, usize>,
    entry_addr: u32,
    job: &JobConfig,
) -> Option<StructuredProgram> {
    let (main, main_calls) = build_subgraph(all_insts, addr_to_idx, entry_addr, job)?;
    let mut callees: BTreeMap<u32, SubCfg> = BTreeMap::new();
    let mut call_edges: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
    call_edges.insert(entry_addr, main_calls.clone());

    let mut queue: VecDeque<u32> = main_calls.into_iter().collect();
    while let Some(target) = queue.pop_front() {
        if target == entry_addr {
            return None;
        }
        if callees.contains_key(&target) {
            continue;
        }
        let (sub, sub_calls) = build_subgraph(all_insts, addr_to_idx, target, job)?;
        for &c in &sub_calls {
            if !callees.contains_key(&c) {
                queue.push_back(c);
            }
        }
        call_edges.insert(target, sub_calls);
        callees.insert(target, sub);
    }

    fn check_acyclic(
        node: u32,
        edges: &BTreeMap<u32, BTreeSet<u32>>,
        visiting: &mut BTreeSet<u32>,
        visited: &mut BTreeSet<u32>,
    ) -> bool {
        if visiting.contains(&node) {
            return false;
        }
        if visited.contains(&node) {
            return true;
        }
        visiting.insert(node);
        if let Some(children) = edges.get(&node) {
            for &c in children {
                if !check_acyclic(c, edges, visiting, visited) {
                    return false;
                }
            }
        }
        visiting.remove(&node);
        visited.insert(node);
        true
    }
    let mut visiting = BTreeSet::new();
    let mut visited = BTreeSet::new();
    if !check_acyclic(entry_addr, &call_edges, &mut visiting, &mut visited) {
        return None;
    }

    Some(StructuredProgram { main, callees })
}

impl Cfg {
    pub fn structured_program(&self) -> Option<&StructuredProgram> {
        self.structured.as_ref()
    }
}

#[inline]
fn next_inst_addr(addr: u32) -> u32 {
    let n = addr + 8;
    if (n & 0x1f) == 0 {
        n + 8
    } else {
        n
    }
}

pub fn build_cfg(all_insts: &[DecodedInst], job: &JobConfig) -> Cfg {
    if all_insts.is_empty() {
        return Cfg {
            entry_addr: 8,
            blocks: Vec::new(),
            addr_to_block: BTreeMap::new(),
            structured: None,
            has_calls: false,
            has_brx: false,
            has_ssy: false,
            is_single_block: true,
        };
    }

    let mut addr_to_idx: BTreeMap<u32, usize> = BTreeMap::new();
    for (i, inst) in all_insts.iter().enumerate() {
        addr_to_idx.insert(inst.addr, i);
    }

    let entry_addr = all_insts[0].addr;
    let mut leaders: BTreeSet<u32> = BTreeSet::new();
    let mut visited_starts: BTreeSet<u32> = BTreeSet::new();
    let mut queue: VecDeque<u32> = VecDeque::new();

    leaders.insert(entry_addr);
    queue.push_back(entry_addr);

    let mut has_calls = false;
    let mut has_brx = false;
    let mut has_ssy = false;

    while let Some(start) = queue.pop_front() {
        if !visited_starts.insert(start) {
            continue;
        }
        let Some(&mut_idx) = addr_to_idx.get(&start) else {
            continue;
        };
        let mut idx = mut_idx;
        let mut recent_insts: Vec<DecodedInst> = Vec::new();
        while idx < all_insts.len() {
            let inst = all_insts[idx];
            if inst.is_always_false() {
                idx += 1;
                continue;
            }
            recent_insts.push(inst);
            match inst.kind {
                OpKind::Bra => {
                    let target = inst.branch_target();
                    if addr_to_idx.contains_key(&target) {
                        leaders.insert(target);
                        queue.push_back(target);
                    }
                    if !inst.is_unconditional_terminator() {
                        let fall = next_inst_addr(inst.addr);
                        if addr_to_idx.contains_key(&fall) {
                            leaders.insert(fall);
                            queue.push_back(fall);
                        }
                    }
                    break;
                }
                OpKind::Brx => {
                    has_brx = true;
                    let base = inst.branch_target();
                    let targets = resolve_brx_targets(&recent_insts, inst, base, job, &addr_to_idx);
                    for t in targets {
                        leaders.insert(t);
                        queue.push_back(t);
                    }
                    if !inst.is_unconditional_terminator() {
                        let fall = next_inst_addr(inst.addr);
                        if addr_to_idx.contains_key(&fall) {
                            leaders.insert(fall);
                            queue.push_back(fall);
                        }
                    }
                    break;
                }
                OpKind::Cal => {
                    has_calls = true;
                    let target = inst.branch_target();
                    if addr_to_idx.contains_key(&target) {
                        leaders.insert(target);
                        queue.push_back(target);
                    }
                    let fall = next_inst_addr(inst.addr);
                    if addr_to_idx.contains_key(&fall) {
                        leaders.insert(fall);
                        queue.push_back(fall);
                    }
                    break;
                }
                OpKind::Ssy | OpKind::Pbk | OpKind::Pcnt | OpKind::Pret => {
                    has_ssy = true;
                    let target = inst.branch_target();
                    if addr_to_idx.contains_key(&target) {
                        leaders.insert(target);
                        queue.push_back(target);
                    }
                    idx += 1;
                }
                OpKind::Exit | OpKind::Ret | OpKind::Sync | OpKind::Brk | OpKind::Cont => {
                    if !inst.is_unconditional_terminator() {
                        let fall = next_inst_addr(inst.addr);
                        if addr_to_idx.contains_key(&fall) {
                            leaders.insert(fall);
                            queue.push_back(fall);
                        }
                    }
                    break;
                }
                _ => {
                    idx += 1;
                }
            }
        }
    }

    // Build basic blocks from sorted leaders (only reachable leaders are in `leaders`).
    let leader_list: Vec<u32> = leaders.into_iter().collect();
    let leader_set: BTreeSet<u32> = leader_list.iter().copied().collect();
    let mut blocks = Vec::with_capacity(leader_list.len());
    let mut addr_to_block = BTreeMap::new();

    for (bi, &start) in leader_list.iter().enumerate() {
        let Some(&start_idx) = addr_to_idx.get(&start) else {
            continue;
        };
        let mut insts = Vec::new();
        let mut idx = start_idx;
        let mut fallthrough = None;

        while idx < all_insts.len() {
            let inst = all_insts[idx];
            if idx != start_idx && leader_set.contains(&inst.addr) {
                fallthrough = Some(inst.addr);
                break;
            }
            insts.push(inst);
            if !inst.is_always_false() {
                if inst.is_terminator() || inst.kind == OpKind::Cal {
                    if inst.kind == OpKind::Cal || !inst.is_unconditional_terminator() {
                        let fall = next_inst_addr(inst.addr);
                        if addr_to_idx.contains_key(&fall) {
                            fallthrough = Some(fall);
                        }
                    }
                    break;
                }
            }
            idx += 1;
        }

        let block_id = blocks.len() as u32;
        addr_to_block.insert(start, block_id as usize);
        blocks.push(BasicBlock {
            id: block_id,
            start_addr: start,
            insts,
            fallthrough,
        });
        let _ = bi;
    }

    let is_single_block = blocks.len() == 1
        && !has_calls
        && !has_brx
        && !has_ssy
        && !blocks[0].insts.iter().any(|i| {
            !i.is_always_false() && matches!(i.kind, OpKind::Bra | OpKind::Brx | OpKind::Cal | OpKind::Ret | OpKind::Sync | OpKind::Brk | OpKind::Cont)
        });

    let structured = if !has_ssy && !is_single_block {
        build_structured_program(all_insts, &addr_to_idx, entry_addr, job)
    } else {
        None
    };

    Cfg {
        entry_addr,
        blocks,
        addr_to_block,
        structured,
        has_calls,
        has_brx,
        has_ssy,
        is_single_block,
    }
}

fn resolve_brx_targets(
    recent: &[DecodedInst],
    brx: DecodedInst,
    base: u32,
    job: &JobConfig,
    addr_to_idx: &BTreeMap<u32, usize>,
) -> Vec<u32> {
    let mut targets = BTreeSet::new();
    let reg = brx.ra();
    if reg == RZ {
        if addr_to_idx.contains_key(&base) {
            targets.insert(base);
        }
        return targets.into_iter().collect();
    }

    // Look backwards in the current block for LDC c[1][Ra + offset] feeding `reg`.
    let mut tracked = reg;
    let mut table_off: Option<usize> = None;
    for inst in recent.iter().rev().skip(1) {
        if inst.is_always_false() {
            continue;
        }
        match inst.kind {
            OpKind::MovR if inst.rd() == tracked => {
                tracked = inst.rb();
            }
            OpKind::Ldc if inst.rd() == tracked => {
                let slot = ((inst.raw >> 36) & 0x1f) as u32;
                let off = ((inst.raw >> 20) & 0xffff) as usize;
                if slot == 1 {
                    table_off = Some(off);
                }
                break;
            }
            _ => {}
        }
    }

    // Read entries from c1 starting at table_off (or from 0 if table_off not found).
    if !job.c1.is_empty() {
        let start = table_off.unwrap_or(0);
        let mut off = start;
        let mut consecutive_invalid = 0;
        while off + 4 <= job.c1.len() {
            if let Some(rel) = job.c1_read_u32(off) {
                let tgt = base.wrapping_add(rel);
                if addr_to_idx.contains_key(&tgt) {
                    targets.insert(tgt);
                    consecutive_invalid = 0;
                } else if table_off.is_some() {
                    consecutive_invalid += 1;
                    if consecutive_invalid >= 2 && !targets.is_empty() {
                        break;
                    }
                }
            }
            off += 4;
        }
    }

    // Fallback: if nothing found from table_off, scan entire c1 for valid targets
    if targets.is_empty() && !job.c1.is_empty() {
        let mut off = 0;
        while off + 4 <= job.c1.len() {
            if let Some(rel) = job.c1_read_u32(off) {
                let tgt = base.wrapping_add(rel);
                if addr_to_idx.contains_key(&tgt) {
                    targets.insert(tgt);
                }
            }
            off += 4;
        }
    }

    targets.into_iter().collect()
}

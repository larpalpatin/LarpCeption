//! Title-neutral D2 lifting passes over DXIL bitcode modules (`emit::bitcode::opt`):
//!
//! - [`super::opt::BARRIER`] (D2-1, bit 256): barrier necessity and uniform-reachability
//!   refinement for compute shaders.
//! - [`super::opt::LDSRANGE`] (D2-2, bit 512): proof-based LDS index range analysis and
//!   redundant bounds-check / clamp elimination.
//! - [`super::opt::WAVESPLIT`] (D2-3, bit 1024): wave64 split-wave uniform operation
//!   specialization and uniform cross-half exchange elimination.
//! - [`super::opt::DESCHOIST`] (D2-4, bit 2048): targeted descriptor/address
//!   materialization hoisting (with occupancy cap), adjacent scalar SRV load merging,
//!   and uniform guarding of `SLOT_SHIFTS` loads for in-heap buffers.
//! - [`super::opt::MEMFENCE`] (D2-5, bit 4096): effect-aware memory-barrier coalescing.
//!
//! Every pass here is 100% title-neutral (zero shader hashes or title constants) and
//! strictly preserves exact shader semantics and DXIL validity.

use std::collections::{HashMap, HashSet};

use super::opt::{Effect, OptContext, Tree, map_operands, mask, resolve};
use super::{Bin, Cast, Const, Module, Op, Term, TypeDef, V, for_each_operand, pred, successors};
use crate::emit::shader::{ROOT_CBV_SPACE, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES};

// DXIL barrier mode bits (`dx.op.barrier`, opcode 80).
const BARRIER_SYNC: u32 = 1;
const BARRIER_UAV_GLOBAL: u32 = 2;
const BARRIER_UAV_GROUP: u32 = 4;
const BARRIER_TGSM: u32 = 8;

// DXIL opcodes referenced structurally.
const DXOP_CBUFFER_LOAD_LEGACY: u64 = 59;
const DXOP_GET_DIMENSIONS: u64 = 72;
#[allow(dead_code)]
const DXOP_BARRIER: u64 = 80;
const DXOP_GROUP_ID: u64 = 94;
const DXOP_THREAD_ID_IN_GROUP: u64 = 95;
const DXOP_FLATTENED_TID: u64 = 96;
const DXOP_WAVE_LANE_INDEX: u64 = 111;
const DXOP_WAVE_ANY_TRUE: u64 = 114;
const DXOP_WAVE_ACTIVE_BALLOT: u64 = 116;
const DXOP_WAVE_READ_LANE_AT: u64 = 117;
const DXOP_WAVE_READ_LANE_FIRST: u64 = 118;
const DXOP_WAVE_ACTIVE_OP: u64 = 119;
const DXOP_WAVE_ACTIVE_BIT: u64 = 120;
const DXOP_RAW_BUFFER_LOAD: u64 = 139;
const DXOP_ANNOTATE_HANDLE: u64 = 216;
const DXOP_CREATE_HANDLE_BINDING: u64 = 217;
const DXOP_CREATE_HANDLE_HEAP: u64 = 218;
const DXOP_COUNTBITS: u64 = 31;
const DXOP_UMAX: u64 = 39;
const DXOP_UMIN: u64 = 40;

// Occupancy-protective hoisting caps for D2-4 (`DESCHOIST`).
const MAX_LOOP_LIVE_IN: usize = 48;
const MAX_HOIST_PER_LOOP: usize = 16;

// ---- Structural classification helpers ----

impl Module {
    fn dx_name(&self, f: u32) -> &str {
        let name = self.funcs[f as usize].name.as_str();
        name.strip_prefix("dx.op.").unwrap_or(name)
    }

    fn call_opcode(&self, args: &[V]) -> Option<u64> {
        self.int_k(*args.first()?).map(|(_, k)| k)
    }

    /// Returns `(kind, components)` from `dx.op.annotateHandle`, if `h` is one.
    fn handle_annotation(&self, h: V) -> Option<(i64, i64)> {
        let V::Inst(a) = h else { return None };
        let Op::Call(f, args) = &self.insts[a as usize].op else {
            return None;
        };
        if self.funcs[*f as usize].name != "dx.op.annotateHandle" {
            return None;
        }
        let V::Const(props) = *args.get(2)? else {
            return None;
        };
        let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
            return None;
        };
        match (
            &self.consts[*fields.first()? as usize].1,
            &self.consts[*fields.get(1)? as usize].1,
        ) {
            (Const::Int(kind), Const::Int(components)) => Some((*kind, *components)),
            _ => None,
        }
    }

    fn is_uav_handle(&self, h: V) -> bool {
        // Conservative: if annotation is missing, assume it could be a UAV.
        self.handle_annotation(h)
            .is_none_or(|(kind, _)| kind & 0x1000 != 0)
    }

    fn is_rov_handle(&self, h: V) -> bool {
        self.handle_annotation(h)
            .is_some_and(|(kind, _)| kind & 0x2000 != 0)
    }

    fn base_global(&self, mut ptr: V) -> Option<u32> {
        for _ in 0..8 {
            match ptr {
                V::Global(g) => return Some(g),
                V::Inst(i) => match &self.insts[i as usize].op {
                    Op::Gep(_, base, _) => ptr = *base,
                    _ => return None,
                },
                _ => return None,
            }
        }
        None
    }

    fn is_lds_ptr(&self, ptr: V) -> bool {
        self.base_global(ptr).is_some_and(|g| {
            let gl = &self.globals[g as usize];
            gl.space == 3 && gl.init.is_none()
        })
    }

    fn is_const_global_ptr(&self, ptr: V) -> bool {
        self.base_global(ptr)
            .is_some_and(|g| self.globals[g as usize].init.is_some())
    }

    fn set_barrier_mode(&mut self, i: u32, new_mode: u32) {
        let k = self.i32(new_mode);
        if let Op::Call(_, args) = &mut self.insts[i as usize].op
            && args.len() == 2
        {
            args[1] = k;
        }
    }

    fn mem_summary(&self, reached: &[bool], effects: &[Effect]) -> MemSummary {
        let mut s = MemSummary::default();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                let eff = self.inst_mem_effect(i, effects);
                s.has_lds_read |= eff.lds_read;
                s.has_lds_write |= eff.lds_write;
                s.has_uav_read |= eff.uav_read;
                s.has_uav_write |= eff.uav_write;
                s.has_rovs |= eff.rov;
                s.has_atomics |= eff.atomic;
                s.has_other_writes |= eff.other_write;
            }
        }
        s
    }

    fn inst_mem_effect(&self, i: u32, effects: &[Effect]) -> InstMemEffect {
        let mut e = InstMemEffect::default();
        match &self.insts[i as usize].op {
            Op::Load(p) => {
                if self.is_lds_ptr(*p) {
                    e.lds_read = true;
                } else if !self.is_const_global_ptr(*p) {
                    e.uav_read = true;
                }
            }
            Op::Store(p, _) => {
                if self.is_lds_ptr(*p) {
                    e.lds_write = true;
                } else {
                    e.uav_write = true;
                }
            }
            Op::AtomicRmw(_, p, _) | Op::CmpXchg(p, _, _) => {
                e.atomic = true;
                if self.is_lds_ptr(*p) {
                    e.lds_read = true;
                    e.lds_write = true;
                } else {
                    e.uav_read = true;
                    e.uav_write = true;
                }
            }
            Op::Call(f, args) => {
                let name = self.dx_name(*f);
                if name == "barrier" {
                    return e;
                }
                if name.starts_with("atomic") {
                    e.atomic = true;
                    e.uav_read = true;
                    e.uav_write = true;
                    if args.get(1).is_some_and(|&h| self.is_rov_handle(h)) {
                        e.rov = true;
                    }
                    return e;
                }
                if name.starts_with("rawBufferStore")
                    || name.starts_with("bufferStore")
                    || name.starts_with("textureStore")
                {
                    e.uav_write = true;
                    if args.get(1).is_some_and(|&h| self.is_rov_handle(h)) {
                        e.rov = true;
                    }
                    return e;
                }
                if name.starts_with("rawBufferLoad")
                    || name.starts_with("bufferLoad")
                    || name.starts_with("textureLoad")
                    || name.starts_with("sample")
                    || name.starts_with("textureGather")
                {
                    if let Some(&h) = args.get(1) {
                        if self.is_rov_handle(h) {
                            e.rov = true;
                            e.uav_read = true;
                        } else if self.is_uav_handle(h) {
                            e.uav_read = true;
                        }
                    } else {
                        e.uav_read = true;
                    }
                    return e;
                }
                if name.starts_with("storeOutput")
                    || name.starts_with("emit")
                    || name.starts_with("cut")
                    || name == "discard"
                    || name == "setMeshOutputCounts"
                {
                    e.other_write = true;
                    return e;
                }
                if effects[*f as usize] == Effect::Writes {
                    // Conservative for any unrecognized writing call.
                    e.uav_write = true;
                    e.other_write = true;
                }
            }
            _ => {}
        }
        e
    }

    /// Computes immediate post-dominators on reachable blocks using a virtual
    /// exit node at index `n = self.blocks.len()`.
    /// Blocks that cannot reach any `Ret` (e.g. infinite loops) get `ipdom = n`.
    fn post_dominators(&self, reached: &[bool]) -> Vec<usize> {
        let n = self.blocks.len();
        let vexit = n;
        // Reverse adjacency: edges from `s` -> `b` (and `vexit` -> `b` for Ret blocks).
        let mut rsuccs: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
        let mut rpreds: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            match blk.term {
                Some(Term::Ret) | None => {
                    rsuccs[vexit].push(b);
                    rpreds[b].push(vexit);
                }
                Some(Term::Br(t)) => {
                    rsuccs[t].push(b);
                    rpreds[b].push(t);
                }
                Some(Term::CondBr(_, t, f)) => {
                    rsuccs[t].push(b);
                    rpreds[b].push(t);
                    if f != t {
                        rsuccs[f].push(b);
                        rpreds[b].push(f);
                    }
                }
            }
        }
        // Reverse postorder on the reverse CFG starting from `vexit`.
        let mut seen = vec![false; n + 1];
        let mut post = Vec::new();
        let mut stack = vec![(vexit, 0usize)];
        seen[vexit] = true;
        while let Some(top) = stack.last_mut() {
            let (u, k) = *top;
            top.1 += 1;
            match rsuccs[u].get(k) {
                Some(&v) if !seen[v] => {
                    seen[v] = true;
                    stack.push((v, 0));
                }
                Some(_) => {}
                None => {
                    post.push(u);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let mut rpo = vec![usize::MAX; n + 1];
        for (i, &u) in post.iter().enumerate() {
            rpo[u] = i;
        }
        let mut ipdom = vec![usize::MAX; n + 1];
        ipdom[vexit] = vexit;
        let mut changed = true;
        while changed {
            changed = false;
            for &u in &post[1..] {
                let mut new = usize::MAX;
                for &p in &rpreds[u] {
                    if ipdom[p] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while rpo[x] > rpo[y] {
                            x = ipdom[x];
                        }
                        while rpo[y] > rpo[x] {
                            y = ipdom[y];
                        }
                    }
                    new = x;
                }
                if ipdom[u] != new {
                    ipdom[u] = new;
                    changed = true;
                }
            }
        }
        for b in 0..n {
            if ipdom[b] == usize::MAX {
                ipdom[b] = vexit;
            }
        }
        ipdom
    }

    /// Finds natural loops from back-edges `latch -> header` where `header`
    /// dominates `latch`.
    fn d2_natural_loops(&self, tree: &Tree) -> Vec<NaturalLoop> {
        let mut by_header: HashMap<usize, Vec<usize>> = HashMap::new();
        for &b in &tree.order {
            for &s in successors(self.blocks[b].term).iter() {
                if tree.dominates(s, b) {
                    by_header.entry(s).or_default().push(b);
                }
            }
        }
        let mut headers: Vec<usize> = by_header.keys().copied().collect();
        headers.sort_by_key(|&h| tree.rpo[h]);
        let mut loops = Vec::with_capacity(headers.len());
        for header in headers {
            let latches = by_header.remove(&header).unwrap_or_default();
            let mut body = HashSet::new();
            body.insert(header);
            let mut work = Vec::new();
            for &latch in &latches {
                if body.insert(latch) {
                    work.push(latch);
                }
            }
            while let Some(u) = work.pop() {
                for &p in &tree.preds[u] {
                    if body.insert(p) {
                        work.push(p);
                    }
                }
            }
            let outside_preds: Vec<usize> = tree.preds[header]
                .iter()
                .copied()
                .filter(|p| !body.contains(p))
                .collect();
            let preheader = match outside_preds.as_slice() {
                [pre]
                    if tree.dominates(*pre, header)
                        && matches!(self.blocks[*pre].term, Some(Term::Br(h)) if h == header) =>
                {
                    Some(*pre)
                }
                _ => None,
            };
            loops.push(NaturalLoop {
                header,
                latches,
                body,
                preheader,
            });
        }
        loops
    }

    /// Conservative uniformity analysis for SSA values and basic blocks.
    fn uniformity(&self, tree: &Tree, ctx: &OptContext) -> Uniformity {
        let n_blocks = self.blocks.len();
        let n_insts = self.insts.len();
        let reached = self.reached();
        let ipdom = self.post_dominators(&reached);
        let loops = self.d2_natural_loops(tree);
        let vexit = n_blocks;

        // Single-wave thread groups make WaveUniform identical to GroupUniform.
        let threads_total = ctx
            .threads
            .map(|t| t[0].saturating_mul(t[1]).saturating_mul(t[2]))
            .unwrap_or(0);
        let guaranteed_wave = ctx.wave_size.unwrap_or(32).min(ctx.host_wave.max(32));
        let single_wave_group =
            ctx.is_compute && threads_total > 0 && threads_total <= guaranteed_wave;

        let mut val_group = vec![false; n_insts];
        let mut val_wave = vec![false; n_insts];
        let mut block_div_group = vec![false; n_blocks];
        let mut block_div_wave = vec![false; n_blocks];
        let mut block_ever_div_group = vec![false; n_blocks];
        let mut block_ever_div_wave = vec![false; n_blocks];

        let is_g = |val_group: &[bool], v: V| match v {
            V::Const(_) | V::Global(_) | V::Func(_) => true,
            V::Inst(i) => val_group[i as usize],
        };
        let is_w = |val_wave: &[bool], v: V| match v {
            V::Const(_) | V::Global(_) | V::Func(_) => true,
            V::Inst(i) => val_wave[i as usize],
        };

        // Fixed-point: start optimistic for blocks (`div = false`), refine values,
        // then mark blocks affected by non-uniform branches. Monotone: once a
        // block becomes divergent it stays divergent, and values are recomputed
        // conservatively from scratch each round.
        for _ in 0..8 {
            let mut next_g = vec![false; n_insts];
            let mut next_w = vec![false; n_insts];

            // Propagate value uniformity in RPO (up to 4 inner rounds for loops).
            for _ in 0..4 {
                let mut val_changed = false;
                for &b in &tree.order {
                    for &p in &self.blocks[b].phis {
                        let Op::Phi(inc) = &self.insts[p as usize].op else {
                            continue;
                        };
                        let g = !inc.is_empty()
                            && !block_div_group[b]
                            && inc
                                .iter()
                                .all(|&(v, from)| !block_div_group[from] && is_g(&next_g, v));
                        let w = g
                            || (!inc.is_empty()
                                && !block_div_wave[b]
                                && inc
                                    .iter()
                                    .all(|&(v, from)| !block_div_wave[from] && is_w(&next_w, v)));
                        let g = g || (single_wave_group && w);
                        if next_g[p as usize] != g {
                            next_g[p as usize] = g;
                            val_changed = true;
                        }
                        if next_w[p as usize] != w {
                            next_w[p as usize] = w;
                            val_changed = true;
                        }
                    }
                    for &i in &self.blocks[b].body {
                        let (g, w) = self.inst_uniformity(i, &next_g, &next_w, single_wave_group);
                        if next_g[i as usize] != g {
                            next_g[i as usize] = g;
                            val_changed = true;
                        }
                        if next_w[i as usize] != w {
                            next_w[i as usize] = w;
                            val_changed = true;
                        }
                    }
                }
                if !val_changed {
                    break;
                }
            }

            // Recompute divergent blocks from non-uniform branches.
            let mut next_div_g = vec![false; n_blocks];
            let mut next_div_w = vec![false; n_blocks];
            let mut next_ever_g = vec![false; n_blocks];
            let mut next_ever_w = vec![false; n_blocks];

            let mark_region = |div: &mut [bool], ever: &mut [bool], d: usize, stop: usize| {
                let mut stack: Vec<usize> = successors(self.blocks[d].term).to_vec();
                let mut seen_r = vec![false; n_blocks];
                while let Some(u) = stack.pop() {
                    if u == stop || seen_r[u] {
                        continue;
                    }
                    seen_r[u] = true;
                    div[u] = true;
                    for &s in successors(self.blocks[u].term).iter() {
                        if !seen_r[s] {
                            stack.push(s);
                        }
                    }
                }
                // `ever`: every block reachable from `d` after taking the divergent branch.
                let mut stack_e: Vec<usize> = successors(self.blocks[d].term).to_vec();
                while let Some(u) = stack_e.pop() {
                    if ever[u] {
                        continue;
                    }
                    ever[u] = true;
                    for &s in successors(self.blocks[u].term).iter() {
                        if !ever[s] {
                            stack_e.push(s);
                        }
                    }
                }
            };

            for &d in &tree.order {
                let Some(Term::CondBr(c, t, f)) = self.blocks[d].term else {
                    continue;
                };
                if t == f {
                    continue;
                }
                let stop = ipdom[d];
                if !is_g(&next_g, c) {
                    mark_region(&mut next_div_g, &mut next_ever_g, d, stop);
                }
                if !is_w(&next_w, c) {
                    mark_region(&mut next_div_w, &mut next_ever_w, d, stop);
                }
            }

            // Loops with any non-uniform latch or exiting branch mark the entire
            // loop body divergent (conservative against per-lane loop exits).
            for lp in &loops {
                let mut loop_div_g = false;
                let mut loop_div_w = false;
                for &b in &lp.body {
                    let Some(Term::CondBr(c, t, f)) = self.blocks[b].term else {
                        continue;
                    };
                    let exits_or_latches =
                        !lp.body.contains(&t) || !lp.body.contains(&f) || lp.latches.contains(&b);
                    if exits_or_latches {
                        if !is_g(&next_g, c) || next_div_g[b] {
                            loop_div_g = true;
                        }
                        if !is_w(&next_w, c) || next_div_w[b] {
                            loop_div_w = true;
                        }
                    }
                }
                if loop_div_g {
                    for &b in &lp.body {
                        next_div_g[b] = true;
                        next_ever_g[b] = true;
                    }
                }
                if loop_div_w {
                    for &b in &lp.body {
                        next_div_w[b] = true;
                        next_ever_w[b] = true;
                    }
                }
            }
            let _ = vexit;

            let same = next_div_g == block_div_group
                && next_div_w == block_div_wave
                && next_g == val_group
                && next_w == val_wave;
            val_group = next_g;
            val_wave = next_w;
            block_div_group = next_div_g;
            block_div_wave = next_div_w;
            block_ever_div_group = next_ever_g;
            block_ever_div_wave = next_ever_w;
            if same {
                break;
            }
        }

        Uniformity {
            val_group,
            val_wave,
            block_div_group,
            block_div_wave,
            block_ever_div_group,
            block_ever_div_wave,
        }
    }

    fn is_host_table_handle(&self, h: V) -> bool {
        let V::Inst(a) = h else { return false };
        let Op::Call(fa, a_args) = &self.insts[a as usize].op else {
            return false;
        };
        if self.funcs[*fa as usize].name != "dx.op.annotateHandle" {
            return false;
        }
        let Some(&V::Inst(b)) = a_args.get(1) else {
            return false;
        };
        let Op::Call(fb, b_args) = &self.insts[b as usize].op else {
            return false;
        };
        if self.funcs[*fb as usize].name != "dx.op.createHandleFromBinding" {
            return false;
        }
        let Some(&V::Const(bind)) = b_args.get(1) else {
            return false;
        };
        let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
            return false;
        };
        let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
            Const::Int(x) => Some(x as u64 & 0xffff_ffff),
            _ => None,
        };
        let tables = [SLOT_TABLES, SLOT_SHIFTS, SLOT_STRIDES].map(u64::from);
        field(0).is_some_and(|s| tables.contains(&s))
            && field(2) == Some(u64::from(ROOT_CBV_SPACE))
            && field(3) == Some(0)
    }

    fn inst_uniformity(
        &self,
        i: u32,
        g: &[bool],
        w: &[bool],
        single_wave_group: bool,
    ) -> (bool, bool) {
        let is_g = |v: V| match v {
            V::Const(_) | V::Global(_) | V::Func(_) => true,
            V::Inst(k) => g[k as usize],
        };
        let is_w = |v: V| match v {
            V::Const(_) | V::Global(_) | V::Func(_) => true,
            V::Inst(k) => w[k as usize],
        };
        let all_g = |op: &Op| {
            let mut ok = true;
            for_each_operand(op, |v| ok &= is_g(v));
            ok
        };
        let all_w = |op: &Op| {
            let mut ok = true;
            for_each_operand(op, |v| ok &= is_w(v));
            ok
        };
        let op = &self.insts[i as usize].op;
        let (ug, uw) = match op {
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => (all_g(op), all_w(op)),
            Op::Load(p) if self.is_const_global_ptr(*p) => (is_g(*p), is_w(*p)),
            Op::Call(f, args) => {
                let name = self.dx_name(*f);
                let opcode = self.call_opcode(args);
                if (name.starts_with("groupId") && opcode == Some(DXOP_GROUP_ID))
                    || name == "waveGetLaneCount"
                {
                    (true, true)
                } else if (name.starts_with("cbufferLoadLegacy")
                    && args.len() == 3
                    && opcode == Some(DXOP_CBUFFER_LOAD_LEGACY))
                    || (name == "getDimensions" && opcode == Some(DXOP_GET_DIMENSIONS))
                    || (name == "createHandleFromBinding"
                        && opcode == Some(DXOP_CREATE_HANDLE_BINDING))
                    || (name == "createHandleFromHeap" && opcode == Some(DXOP_CREATE_HANDLE_HEAP))
                    || (name == "annotateHandle" && opcode == Some(DXOP_ANNOTATE_HANDLE))
                    || ((name.starts_with("unary")
                        || name.starts_with("binary")
                        || name.starts_with("tertiary")
                        || name.starts_with("quaternary")
                        || name.starts_with("legacyF")
                        || name.starts_with("dot")
                        || name == "makeDouble.f64"
                        || name == "splitDouble.f64"
                        || name.starts_with("isSpecialFloat"))
                        && self.funcs[*f as usize].attr == Some(super::Attr::ReadNone))
                {
                    (all_g(op), all_w(op))
                } else if name.starts_with("rawBufferLoad")
                    && args.len() >= 3
                    && opcode == Some(DXOP_RAW_BUFFER_LOAD)
                    && !self.is_uav_handle(args[1])
                {
                    // Read-only SRV load at a uniform address is wave-uniform; host descriptor
                    // tables (`SLOT_TABLES`/`SLOT_SHIFTS`/`SLOT_STRIDES`) are immutable across
                    // the whole group.
                    let g_ok = self.is_host_table_handle(args[1]) && is_g(args[1]) && is_g(args[2]);
                    let w_ok = is_w(args[1]) && is_w(args[2]);
                    (g_ok, w_ok)
                } else if (name.starts_with("waveReadLaneFirst")
                    && args.len() == 2
                    && opcode == Some(DXOP_WAVE_READ_LANE_FIRST))
                    || (name == "waveActiveBallot" && opcode == Some(DXOP_WAVE_ACTIVE_BALLOT))
                    || (name == "waveAnyTrue" && opcode == Some(DXOP_WAVE_ANY_TRUE))
                    || (name.starts_with("waveActiveOp") && opcode == Some(DXOP_WAVE_ACTIVE_OP))
                    || (name.starts_with("waveActiveBit") && opcode == Some(DXOP_WAVE_ACTIVE_BIT))
                {
                    // Same across all active lanes of a wave (not necessarily across waves).
                    (false, true)
                } else if name.starts_with("waveReadLaneAt")
                    && args.len() == 3
                    && opcode == Some(DXOP_WAVE_READ_LANE_AT)
                {
                    (false, is_w(args[2]))
                } else {
                    (false, false)
                }
            }
            _ => (false, false),
        };
        (ug || (single_wave_group && uw), uw || ug)
    }

    /// Removes instructions flagged in `removed` or replaced in `repl`, and
    /// rewrites all remaining operands and branch conditions.
    fn apply_rewrites(&mut self, repl: &[Option<V>], removed: &[bool]) {
        for blk in &mut self.blocks {
            blk.phis
                .retain(|&p| repl[p as usize].is_none() && !removed[p as usize]);
            blk.body
                .retain(|&i| repl[i as usize].is_none() && !removed[i as usize]);
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(repl, v));
            }
        }
    }

    // =========================================================================
    // Pass D2-1: BARRIER (bit 128)
    // =========================================================================
    pub(super) fn pass_barrier(&mut self, ctx: &OptContext) -> bool {
        if (!ctx.is_compute && !ctx.is_mesh) || self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();
        let reached = self.reached();
        let summary = self.mem_summary(&reached, &effects);
        let unif = self.uniformity(&tree, ctx);

        let threads_total = ctx
            .threads
            .map(|t| t[0].saturating_mul(t[1]).saturating_mul(t[2]))
            .unwrap_or(0);
        let guaranteed_wave = ctx.wave_size.unwrap_or(32).min(ctx.host_wave.max(32));
        let single_wave_group = threads_total > 0 && threads_total <= guaranteed_wave;

        let mut removed = vec![false; self.insts.len()];
        let mut changed = false;

        // Forward-union reachability over the CFG: whether any UAV write (or
        // atomic/ROV) or LDS write can execute on ANY path from entry before
        // reaching each block/instruction. Loop back-edges propagate writes
        // back into loop headers, so any barrier inside a loop that writes
        // UAVs keeps its UAV fence, while barriers in pure-LDS loops before
        // exit-only UAV stores safely drop `BARRIER_UAV_GLOBAL | BARRIER_UAV_GROUP`.
        let n_blocks = self.blocks.len();
        let mut uav_in = vec![false; n_blocks];
        let mut uav_out = vec![false; n_blocks];
        let mut lds_in = vec![false; n_blocks];
        let mut lds_out = vec![false; n_blocks];
        for _ in 0..32 {
            let mut df_changed = false;
            for &b in &tree.order {
                let new_uav_in = tree.preds[b].iter().any(|&p| uav_out[p]);
                let new_lds_in = tree.preds[b].iter().any(|&p| lds_out[p]);
                let mut cur_uav = new_uav_in;
                let mut cur_lds = new_lds_in;
                for &i in &self.blocks[b].body {
                    let eff = self.inst_mem_effect(i, &effects);
                    cur_uav |= eff.uav_write || eff.atomic || eff.rov;
                    cur_lds |= eff.lds_write;
                }
                if new_uav_in != uav_in[b]
                    || cur_uav != uav_out[b]
                    || new_lds_in != lds_in[b]
                    || cur_lds != lds_out[b]
                {
                    uav_in[b] = new_uav_in;
                    uav_out[b] = cur_uav;
                    lds_in[b] = new_lds_in;
                    lds_out[b] = cur_lds;
                    df_changed = true;
                }
            }
            if !df_changed {
                break;
            }
        }

        // Step 1: Classify individual barriers by resource-class necessity and
        // single-wave lockstep guarantee.
        for &b in &tree.order {
            let body = self.blocks[b].body.clone();
            let mut cur_uav = uav_in[b];
            let mut cur_lds = lds_in[b];
            for i in body {
                let Some(mut mode) = self.barrier_mode(i) else {
                    let eff = self.inst_mem_effect(i, &effects);
                    cur_uav |= eff.uav_write || eff.atomic || eff.rov;
                    cur_lds |= eff.lds_write;
                    continue;
                };
                let orig = mode;
                // Strip fence bits for resource classes proven never written
                // on any path reaching this barrier.
                if !summary.has_lds_write || !cur_lds {
                    mode &= !BARRIER_TGSM;
                }
                if (!summary.has_uav_write || !cur_uav) && !summary.has_rovs {
                    mode &= !(BARRIER_UAV_GLOBAL | BARRIER_UAV_GROUP);
                }
                // A pure compute shader with zero LDS writes, zero UAV writes, zero
                // ROVs, and zero other writes has no inter-thread data flow to sync.
                // (On mesh shaders, keep BARRIER_SYNC intact to preserve ordering
                // around `setMeshOutputCounts` while still stripping unused UAV/TGSM
                // memory fences and redundant adjacent/dominated barriers.)
                if ctx.is_compute
                    && !summary.has_lds_write
                    && !summary.has_uav_write
                    && !summary.has_rovs
                    && !summary.has_other_writes
                    && !unif.block_div_group[b]
                {
                    mode &= !BARRIER_SYNC;
                }
                // Single-wave group with zero prior divergence: host wave width
                // guarantees execution scope without a full group sync when no
                // cross-group UAV fence is requested.
                if ctx.is_compute
                    && single_wave_group
                    && !unif.block_ever_div_group[b]
                    && (mode & BARRIER_SYNC != 0)
                    && (mode & (BARRIER_UAV_GLOBAL | BARRIER_UAV_GROUP) == 0)
                    && !summary.has_rovs
                {
                    mode &= !BARRIER_SYNC;
                }

                // DXIL forbids `dx.op.barrier(80, BARRIER_SYNC)` with zero
                // memory-fence bits (`_g` or `_u`): if execution sync must
                // remain, keep the original memory-fence bits intact.
                if mode == BARRIER_SYNC {
                    mode = orig;
                }

                if mode == 0 {
                    removed[i as usize] = true;
                    changed = true;
                } else if mode != orig {
                    self.set_barrier_mode(i, mode);
                    changed = true;
                }
            }
        }

        // Step 2: Merge strictly adjacent barriers within the same block (with
        // zero intervening memory/effect/wave ops).
        for &b in &tree.order {
            let body = self.blocks[b].body.clone();
            let mut prev_bar: Option<(u32, u32)> = None;
            for i in body {
                if removed[i as usize] {
                    continue;
                }
                if let Some(mode) = self.barrier_mode(i) {
                    if let Some((prev_i, prev_mode)) = prev_bar {
                        let combined = prev_mode | mode;
                        if combined != prev_mode {
                            self.set_barrier_mode(prev_i, combined);
                        }
                        removed[i as usize] = true;
                        prev_bar = Some((prev_i, combined));
                        changed = true;
                    } else {
                        prev_bar = Some((i, mode));
                    }
                    continue;
                }
                // Any non-pure instruction breaks strict barrier adjacency.
                let is_pure = match &self.insts[i as usize].op {
                    Op::Bin(..)
                    | Op::Cast(..)
                    | Op::Cmp(..)
                    | Op::Select(..)
                    | Op::Extract(..)
                    | Op::Gep(..) => true,
                    Op::Load(p) => self.is_const_global_ptr(*p),
                    Op::Call(f, _) => effects[*f as usize] == Effect::Pure,
                    _ => false,
                };
                if !is_pure {
                    prev_bar = None;
                }
            }
        }

        // Step 3: Forward intersection dataflow over the CFG to eliminate
        // barriers dominated on ALL incoming paths by another barrier with no
        // intervening LDS/UAV/atomic/effect dependency. Loop-carried barriers
        // stay conservative because the loop back-edge kills available bits.
        let n_blocks = self.blocks.len();
        let all_bits = BARRIER_SYNC | BARRIER_UAV_GLOBAL | BARRIER_UAV_GROUP | BARRIER_TGSM;
        let mut avail_in = vec![0u32; n_blocks];
        let mut avail_out = vec![all_bits; n_blocks];
        avail_out[0] = 0;

        let step_inst = |avail: u32, i: u32, removed: &[bool]| -> u32 {
            if removed[i as usize] {
                return avail;
            }
            if let Some(mode) = self.barrier_mode(i) {
                return avail | mode;
            }
            let eff = self.inst_mem_effect(i, &effects);
            if eff.atomic || eff.rov || eff.other_write {
                return 0;
            }
            let mut next = avail;
            if eff.lds_read || eff.lds_write {
                next &= !(BARRIER_SYNC | BARRIER_TGSM);
            }
            if eff.uav_read || eff.uav_write {
                next &= !(BARRIER_SYNC | BARRIER_UAV_GLOBAL | BARRIER_UAV_GROUP);
            }
            next
        };

        for _ in 0..16 {
            let mut df_changed = false;
            for &b in &tree.order {
                let new_in = if b == 0 || tree.preds[b].is_empty() {
                    0
                } else {
                    tree.preds[b]
                        .iter()
                        .fold(all_bits, |acc, &p| acc & avail_out[p])
                };
                let mut cur = new_in;
                for &i in &self.blocks[b].body {
                    cur = step_inst(cur, i, &removed);
                }
                if new_in != avail_in[b] || cur != avail_out[b] {
                    avail_in[b] = new_in;
                    avail_out[b] = cur;
                    df_changed = true;
                }
            }
            if !df_changed {
                break;
            }
        }

        for &b in &tree.order {
            // Keep divergent blocks conservative.
            if unif.block_div_group[b] {
                continue;
            }
            let mut cur = avail_in[b];
            let body = self.blocks[b].body.clone();
            for i in body {
                if removed[i as usize] {
                    continue;
                }
                if let Some(mode) = self.barrier_mode(i) {
                    let needed = mode & !cur;
                    if needed == 0 {
                        removed[i as usize] = true;
                        changed = true;
                        continue;
                    }
                    cur |= mode;
                } else {
                    cur = step_inst(cur, i, &removed);
                }
            }
        }

        if changed {
            let repl = vec![None; self.insts.len()];
            self.apply_rewrites(&repl, &removed);
        }
        changed
    }

    // =========================================================================
    // Pass D2-2: LDSRANGE (bit 256)
    // =========================================================================
    pub(super) fn pass_ldsrange(&mut self, ctx: &OptContext) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        let n_insts = self.insts.len();
        let mut repl: Vec<Option<V>> = vec![None; n_insts];
        let mut changed = false;

        let threads = ctx.threads;
        let max_wave = ctx.wave_size.unwrap_or(ctx.host_wave.max(32)).max(32) as u64;

        // Scoped ranges for SSA instructions during dominator-tree walk.
        let mut ranges: HashMap<V, URange> = HashMap::new();
        let yes = self.bool(true);
        let no = self.bool(false);

        enum Step {
            Enter(usize),
            Leave(Vec<(V, Option<URange>)>),
        }
        let mut steps = vec![Step::Enter(0)];

        while let Some(step) = steps.pop() {
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave(undo) => {
                    for (v, old) in undo.into_iter().rev() {
                        match old {
                            Some(r) => {
                                ranges.insert(v, r);
                            }
                            None => {
                                ranges.remove(&v);
                            }
                        }
                    }
                    continue;
                }
            };

            let mut undo: Vec<(V, Option<URange>)> = Vec::new();

            // Dominator branch-condition refinement: single predecessor with CondBr.
            if let [p] = tree.preds[b][..]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                self.refine_from_cond(c, b == t, &mut ranges, &mut undo, 4);
            }

            let mut set_range = |ranges: &mut HashMap<V, URange>, v: V, r: URange| {
                let prev = ranges.insert(v, r);
                undo.push((v, prev));
            };

            // Phis: union incoming ranges when all incoming values already have
            // known ranges (acyclic joins); loop phis stay full-width unless
            // refined by a dominating guard.
            let phis = self.blocks[b].phis.clone();
            for p in phis {
                let Some(bits) = self.int_bits(self.insts[p as usize].ty) else {
                    continue;
                };
                let Op::Phi(inc) = &self.insts[p as usize].op else {
                    continue;
                };
                let mut acc: Option<URange> = None;
                let mut all_known = !inc.is_empty();
                for &(v, _) in inc {
                    let v = resolve(&repl, v);
                    if let Some(r) = self.range_of(v, &ranges) {
                        acc = Some(match acc {
                            None => r,
                            Some(a) => a.union(r),
                        });
                    } else {
                        all_known = false;
                        break;
                    }
                }
                let r = if all_known {
                    acc.unwrap_or_else(|| URange::full(bits))
                } else {
                    URange::full(bits)
                };
                set_range(&mut ranges, V::Inst(p), r);
            }

            let body = self.blocks[b].body.clone();
            for i in body {
                let inst_ty = self.insts[i as usize].ty;
                let op = self.insts[i as usize].op.clone();
                match op {
                    Op::Cmp(p, a, b_val) if (pred::EQ..=pred::IULE).contains(&p) => {
                        let (a, b_val) = (resolve(&repl, a), resolve(&repl, b_val));
                        if let (Some(ra), Some(rb)) =
                            (self.range_of(a, &ranges), self.range_of(b_val, &ranges))
                            && let Some(holds) = eval_ucmp_range(p, ra, rb)
                        {
                            repl[i as usize] = Some(if holds { yes } else { no });
                            changed = true;
                            continue;
                        }
                    }
                    Op::Call(f, ref args) if self.dx_name(f) == "binary.i32" && args.len() == 3 => {
                        let opcode = self.call_opcode(args);
                        let a = resolve(&repl, args[1]);
                        let b_val = resolve(&repl, args[2]);
                        if let (Some(ra), Some(rb)) =
                            (self.range_of(a, &ranges), self.range_of(b_val, &ranges))
                        {
                            if opcode == Some(DXOP_UMIN) {
                                if ra.hi <= rb.lo {
                                    repl[i as usize] = Some(a);
                                    changed = true;
                                    continue;
                                }
                                if rb.hi <= ra.lo {
                                    repl[i as usize] = Some(b_val);
                                    changed = true;
                                    continue;
                                }
                            } else if opcode == Some(DXOP_UMAX) {
                                if ra.lo >= rb.hi {
                                    repl[i as usize] = Some(a);
                                    changed = true;
                                    continue;
                                }
                                if rb.lo >= ra.hi {
                                    repl[i as usize] = Some(b_val);
                                    changed = true;
                                    continue;
                                }
                            }
                        }
                    }
                    _ => {}
                }

                if let Some(bits) = self.int_bits(inst_ty) {
                    let r = self.compute_inst_range(i, bits, &repl, &ranges, threads, max_wave);
                    set_range(&mut ranges, V::Inst(i), r);
                }
            }

            steps.push(Step::Leave(undo));
            for &c in tree.children[b].iter().rev() {
                steps.push(Step::Enter(c));
            }
        }

        if changed {
            let removed = vec![false; n_insts];
            self.apply_rewrites(&repl, &removed);
        }
        changed
    }

    fn range_of(&self, v: V, ranges: &HashMap<V, URange>) -> Option<URange> {
        if let Some((bits, k)) = self.int_k(v) {
            return Some(URange::constant(bits, k));
        }
        ranges.get(&v).copied()
    }

    fn refine_from_cond(
        &self,
        cond: V,
        holds: bool,
        ranges: &mut HashMap<V, URange>,
        undo: &mut Vec<(V, Option<URange>)>,
        depth: u32,
    ) {
        if depth == 0 {
            return;
        }
        let V::Inst(i) = cond else { return };
        match self.insts[i as usize].op {
            Op::Bin(Bin::And, a, b, _) if holds => {
                self.refine_from_cond(a, true, ranges, undo, depth - 1);
                self.refine_from_cond(b, true, ranges, undo, depth - 1);
            }
            Op::Bin(Bin::Or, a, b, _) if !holds => {
                self.refine_from_cond(a, false, ranges, undo, depth - 1);
                self.refine_from_cond(b, false, ranges, undo, depth - 1);
            }
            Op::Cmp(p, a, b) if (pred::EQ..=pred::IULE).contains(&p) => {
                let eff_p = if holds { p } else { invert_ucmp(p) };
                let (var, k_bits, k, pred_eff) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((bits, k))) => (a, bits, k, eff_p),
                    (Some((bits, k)), None) => (b, bits, k, swap_ucmp(eff_p)),
                    _ => return,
                };
                let cur = self
                    .range_of(var, ranges)
                    .unwrap_or_else(|| URange::full(k_bits));
                let refined = match pred_eff {
                    pred::IULT if k > 0 => cur.intersect(URange::interval(k_bits, 0, k - 1)),
                    pred::IULE => cur.intersect(URange::interval(k_bits, 0, k)),
                    pred::IUGE => cur.intersect(URange::interval(k_bits, k, mask(k_bits))),
                    pred::IUGT if k < mask(k_bits) => {
                        cur.intersect(URange::interval(k_bits, k + 1, mask(k_bits)))
                    }
                    pred::EQ => cur.intersect(URange::constant(k_bits, k)),
                    _ => None,
                };
                if let Some(nr) = refined
                    && nr != cur
                {
                    let prev = ranges.insert(var, nr);
                    undo.push((var, prev));
                }
            }
            _ => {}
        }
    }

    fn compute_inst_range(
        &self,
        i: u32,
        bits: u32,
        repl: &[Option<V>],
        ranges: &HashMap<V, URange>,
        threads: Option<[u32; 3]>,
        max_wave: u64,
    ) -> URange {
        let full = URange::full(bits);
        let get = |v: V| -> URange {
            let v = resolve(repl, v);
            self.range_of(v, ranges)
                .unwrap_or_else(|| URange::full(self.int_bits(self.type_of(v)).unwrap_or(bits)))
        };
        let m = mask(bits);
        match &self.insts[i as usize].op {
            Op::Bin(op, a, b, _) => {
                let (ra, rb) = (get(*a), get(*b));
                match op {
                    Bin::Add => {
                        if u128::from(ra.hi) + u128::from(rb.hi) <= u128::from(m) {
                            URange::interval(bits, ra.lo + rb.lo, ra.hi + rb.hi)
                        } else {
                            full
                        }
                    }
                    Bin::Sub => {
                        if ra.lo >= rb.hi {
                            URange::interval(bits, ra.lo - rb.hi, ra.hi - rb.lo)
                        } else {
                            full
                        }
                    }
                    Bin::Mul => {
                        if u128::from(ra.hi) * u128::from(rb.hi) <= u128::from(m) {
                            URange::interval(bits, ra.lo * rb.lo, ra.hi * rb.hi)
                        } else {
                            full
                        }
                    }
                    Bin::And => {
                        let kz = (ra.known_zeros | rb.known_zeros) & m;
                        let ko = ra.known_ones & rb.known_ones & m;
                        let max_by_bits = m & !kz;
                        let hi = ra.hi.min(rb.hi).min(max_by_bits);
                        let lo = ko.min(hi);
                        URange {
                            bits,
                            lo,
                            hi,
                            known_zeros: kz | known_zeros_from_hi(bits, hi),
                            known_ones: ko,
                        }
                    }
                    Bin::Or => {
                        let pos_a = m & !ra.known_zeros;
                        let pos_b = m & !rb.known_zeros;
                        if (pos_a & pos_b) == 0 {
                            // Disjoint bits: exact sum!
                            URange {
                                bits,
                                lo: ra.lo + rb.lo,
                                hi: (ra.hi + rb.hi).min(m),
                                known_zeros: (ra.known_zeros & rb.known_zeros) & m,
                                known_ones: (ra.known_ones | rb.known_ones) & m,
                            }
                        } else {
                            let kz = (ra.known_zeros & rb.known_zeros) & m;
                            let ko = (ra.known_ones | rb.known_ones) & m;
                            let hi = (m & !kz).min(m);
                            let lo = ra.lo.max(rb.lo).max(ko).min(hi);
                            URange {
                                bits,
                                lo,
                                hi,
                                known_zeros: kz,
                                known_ones: ko,
                            }
                        }
                    }
                    Bin::Shl => {
                        if rb.lo == rb.hi && rb.lo < u64::from(bits) {
                            let s = rb.lo as u32;
                            if (u128::from(ra.hi) << s) <= u128::from(m) {
                                let lo = ra.lo << s;
                                let hi = ra.hi << s;
                                let low_zeros = if s == 0 { 0 } else { (1u64 << s) - 1 };
                                URange {
                                    bits,
                                    lo,
                                    hi,
                                    known_zeros: ((ra.known_zeros << s)
                                        | low_zeros
                                        | known_zeros_from_hi(bits, hi))
                                        & m,
                                    known_ones: (ra.known_ones << s) & m,
                                }
                            } else {
                                let low_zeros = if s == 0 { 0 } else { (1u64 << s) - 1 };
                                URange {
                                    bits,
                                    lo: 0,
                                    hi: m & !low_zeros,
                                    known_zeros: ((ra.known_zeros << s) | low_zeros) & m,
                                    known_ones: (ra.known_ones << s) & m,
                                }
                            }
                        } else {
                            full
                        }
                    }
                    Bin::LShr => {
                        if rb.lo == rb.hi && rb.lo < u64::from(bits) {
                            let s = rb.lo as u32;
                            let lo = ra.lo >> s;
                            let hi = ra.hi >> s;
                            let high_zeros = m & !(m >> s);
                            URange {
                                bits,
                                lo,
                                hi,
                                known_zeros: ((ra.known_zeros >> s)
                                    | high_zeros
                                    | known_zeros_from_hi(bits, hi))
                                    & m,
                                known_ones: (ra.known_ones >> s) & m,
                            }
                        } else {
                            URange::interval(bits, 0, ra.hi)
                        }
                    }
                    Bin::UDiv if rb.lo >= 1 => URange::interval(bits, ra.lo / rb.hi, ra.hi / rb.lo),
                    Bin::URem if rb.lo >= 1 => {
                        URange::interval(bits, 0, ra.hi.min(rb.hi.saturating_sub(1)))
                    }
                    _ => full,
                }
            }
            Op::Cast(Cast::ZExt, x) => {
                let rx = get(*x);
                URange::interval(bits, rx.lo, rx.hi)
            }
            Op::Cast(Cast::Trunc, x) => {
                let rx = get(*x);
                if rx.hi <= m {
                    URange::interval(bits, rx.lo, rx.hi)
                } else {
                    full
                }
            }
            Op::Select(c, t, f) => {
                let mut rt = get(*t);
                let mut rf = get(*f);
                // Recognize inline bounds-clamp select: `select (x < K), x, fallback`.
                let c = resolve(repl, *c);
                let (t_r, f_r) = (resolve(repl, *t), resolve(repl, *f));
                if let V::Inst(ci) = c
                    && let Op::Cmp(p, ca, cb) = self.insts[ci as usize].op
                    && (pred::IUGT..=pred::IULE).contains(&p)
                    && let Some((_, k)) = self.int_k(cb)
                {
                    if ca == t_r {
                        if p == pred::IULT && k > 0 {
                            rt.hi = rt.hi.min(k - 1);
                            rt.lo = rt.lo.min(rt.hi);
                        } else if p == pred::IULE {
                            rt.hi = rt.hi.min(k);
                            rt.lo = rt.lo.min(rt.hi);
                        }
                    }
                    if ca == f_r {
                        if p == pred::IUGE && k > 0 {
                            rf.hi = rf.hi.min(k - 1);
                            rf.lo = rf.lo.min(rf.hi);
                        } else if p == pred::IUGT {
                            rf.hi = rf.hi.min(k);
                            rf.lo = rf.lo.min(rf.hi);
                        }
                    }
                }
                rt.union(rf)
            }
            Op::Call(f, args) => {
                let name = self.dx_name(*f);
                let opcode = self.call_opcode(args);
                if name == "flattenedThreadIdInGroup.i32" && opcode == Some(DXOP_FLATTENED_TID) {
                    if let Some(t) = threads {
                        let total = u64::from(t[0]) * u64::from(t[1]) * u64::from(t[2]);
                        if total >= 1 {
                            return URange::interval(bits, 0, (total - 1).min(m));
                        }
                    }
                } else if name == "threadIdInGroup.i32"
                    && opcode == Some(DXOP_THREAD_ID_IN_GROUP)
                    && let Some(t) = threads
                    && let Some((_, comp)) = args.get(1).and_then(|&v| self.int_k(v))
                    && (comp as usize) < 3
                {
                    let dim = u64::from(t[comp as usize]);
                    if dim >= 1 {
                        return URange::interval(bits, 0, (dim - 1).min(m));
                    }
                } else if name == "waveGetLaneIndex" && opcode == Some(DXOP_WAVE_LANE_INDEX) {
                    return URange::interval(bits, 0, max_wave.saturating_sub(1).min(m));
                } else if name == "binary.i32" && args.len() == 3 {
                    let ra = get(args[1]);
                    let rb = get(args[2]);
                    if opcode == Some(DXOP_UMIN) {
                        return URange::interval(bits, ra.lo.min(rb.lo), ra.hi.min(rb.hi));
                    }
                    if opcode == Some(DXOP_UMAX) {
                        return URange::interval(bits, ra.lo.max(rb.lo), ra.hi.max(rb.hi));
                    }
                } else if name == "unaryBits.i32"
                    && args.len() == 2
                    && opcode == Some(DXOP_COUNTBITS)
                {
                    return URange::interval(bits, 0, 32);
                }
                full
            }
            _ => full,
        }
    }

    // =========================================================================
    // Pass D2-3: WAVESPLIT (bit 512)
    // =========================================================================
    pub(super) fn pass_wavesplit(&mut self, ctx: &OptContext) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        let unif = self.uniformity(&tree, ctx);
        let n_insts = self.insts.len();
        let mut repl: Vec<Option<V>> = vec![None; n_insts];
        let mut removed = vec![false; n_insts];
        let mut changed = false;

        let threads_total = ctx
            .threads
            .map(|t| t[0].saturating_mul(t[1]).saturating_mul(t[2]))
            .unwrap_or(0);
        // Exact known full-wave mask when every lane in the wave is active:
        // only when host wave size is unambiguously known and divides group size.
        let full_wave_dwords: Option<(u32, u32)> = if ctx.is_compute && threads_total > 0 {
            if (ctx.wave_size == Some(32) || (ctx.wave_size.is_none() && ctx.host_wave == 32))
                && threads_total.is_multiple_of(32)
            {
                Some((u32::MAX, 0))
            } else if ctx.wave_size == Some(64)
                && ctx.host_wave >= 64
                && threads_total.is_multiple_of(64)
            {
                Some((u32::MAX, u32::MAX))
            } else {
                None
            }
        } else {
            None
        };

        let is_wave_unif = |v: V| match v {
            V::Const(_) | V::Global(_) | V::Func(_) => true,
            V::Inst(k) => unif.val_wave[k as usize],
        };
        let is_group_unif = |v: V| match v {
            V::Const(_) | V::Global(_) | V::Func(_) => true,
            V::Inst(k) => unif.val_group[k as usize],
        };

        // Step 1: Specialize wave intrinsics on proven WaveUniform operands.
        // Track uniform ballot folds (ballot_inst -> (pred, d0, d1)) so downstream
        // `Extract(ballot, k)` instructions fold without creating invalid aggregates.
        let mut ballot_zero: HashSet<u32> = HashSet::new();
        let mut ballot_full: HashMap<u32, (V, u32, u32)> = HashMap::new();
        let mut ballot_from_live: HashMap<u32, (V, V)> = HashMap::new();

        for &b in &tree.order {
            let mut live_true_ballot: Option<V> = None;
            let body = self.blocks[b].body.clone();
            for i in body {
                let op = self.insts[i as usize].op.clone();
                match op {
                    Op::Call(f, args) => {
                        let name = self.dx_name(f);
                        let opcode = self.call_opcode(&args);
                        // Specialize uniform wave intrinsics:
                        // readfirstlane / readLaneAt / waveAnyTrue / AND|OR / MIN|MAX of uniform -> uniform.
                        if (name.starts_with("waveReadLaneFirst")
                            && args.len() == 2
                            && opcode == Some(DXOP_WAVE_READ_LANE_FIRST))
                            || (name.starts_with("waveReadLaneAt")
                                && args.len() == 3
                                && opcode == Some(DXOP_WAVE_READ_LANE_AT))
                            || (name == "waveAnyTrue"
                                && args.len() == 2
                                && opcode == Some(DXOP_WAVE_ANY_TRUE))
                            || (name.starts_with("waveActiveBit")
                                && args.len() == 3
                                && opcode == Some(DXOP_WAVE_ACTIVE_BIT)
                                && matches!(self.int_k(args[2]), Some((_, 0 | 1))))
                            || (name.starts_with("waveActiveOp")
                                && args.len() == 4
                                && opcode == Some(DXOP_WAVE_ACTIVE_OP)
                                && matches!(self.int_k(args[2]), Some((_, 2 | 3))))
                        {
                            let x = resolve(&repl, args[1]);
                            if is_wave_unif(x) {
                                repl[i as usize] = Some(x);
                                changed = true;
                            }
                        }
                        // waveActiveBallot(pred) specialization
                        else if name == "waveActiveBallot"
                            && args.len() == 2
                            && opcode == Some(DXOP_WAVE_ACTIVE_BALLOT)
                        {
                            let p = resolve(&repl, args[1]);
                            if self.int_k(p).is_some_and(|(_, k)| k == 0) {
                                ballot_zero.insert(i);
                            } else if is_wave_unif(p) {
                                if !unif.block_ever_div_wave[b]
                                    && let Some((d0, d1)) = full_wave_dwords
                                {
                                    ballot_full.insert(i, (p, d0, d1));
                                } else if self.int_k(p).is_some_and(|(_, k)| k != 0) {
                                    live_true_ballot = Some(V::Inst(i));
                                } else if let Some(live_b) = live_true_ballot {
                                    ballot_from_live.insert(i, (p, live_b));
                                }
                            }
                        }
                    }
                    Op::Extract(agg, lane) => {
                        let agg = resolve(&repl, agg);
                        if let V::Inst(bi) = agg {
                            if ballot_zero.contains(&bi) {
                                let z = self.i32(0);
                                repl[i as usize] = Some(z);
                                changed = true;
                            } else if let Some(&(p, d0, d1)) = ballot_full.get(&bi) {
                                let mask_word = match lane {
                                    0 => d0,
                                    1 => d1,
                                    _ => 0,
                                };
                                if mask_word == 0 {
                                    let z = self.i32(0);
                                    repl[i as usize] = Some(z);
                                    changed = true;
                                } else if self.int_k(p).is_some_and(|(_, k)| k != 0) {
                                    let k = self.i32(mask_word);
                                    repl[i as usize] = Some(k);
                                    changed = true;
                                } else {
                                    let k = self.i32(mask_word);
                                    let z = self.i32(0);
                                    self.insts[i as usize].op = Op::Select(p, k, z);
                                    changed = true;
                                }
                            } else if let Some(&(p, live_b)) = ballot_from_live.get(&bi) {
                                // Replace `Extract(ballot(u), lane)` in place using `live_b`:
                                // materialize `Extract(live_b, lane)` right before `i` via
                                // a new instruction inserted at `i`? Even simpler: keep `i`
                                // only if we can insert cleanly; do that in a block rewrite pass.
                                let _ = (p, live_b);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        // Handle `ballot_from_live` extractions by inserting `Extract(live_b, lane)` +
        // `Select(p, extracted, 0)` cleanly at the exact position of the original Extract.
        if !ballot_from_live.is_empty() {
            for &b in &tree.order {
                let old_body = std::mem::take(&mut self.blocks[b].body);
                let mut new_body = Vec::with_capacity(old_body.len());
                for i in old_body {
                    if let Op::Extract(agg, lane) = self.insts[i as usize].op
                        && let V::Inst(bi) = resolve(&repl, agg)
                        && let Some(&(p, live_b)) = ballot_from_live.get(&bi)
                    {
                        let ty = self.insts[i as usize].ty;
                        let ext_id = self.insts.len() as u32;
                        self.insts.push(super::Inst {
                            ty,
                            op: Op::Extract(live_b, lane),
                        });
                        repl.push(None);
                        removed.push(false);
                        let z = self.i32(0);
                        self.insts[i as usize].op = Op::Select(p, V::Inst(ext_id), z);
                        new_body.push(ext_id);
                        new_body.push(i);
                        changed = true;
                        continue;
                    }
                    new_body.push(i);
                }
                self.blocks[b].body = new_body;
            }
        }

        // Step 2: Eliminate wave64 split-wave LDS cross-half exchange sequences
        // (`exchange_halves`) when the exchanged value `mine` is proven
        // `GroupUniform` and the block is group-uniformly reached (`!div_group`).
        //
        // Exact pattern emitted by `lower.rs::exchange_halves`:
        //   store(lds[pair + half], mine)        where pair is internal exchange slot (>= title_lds_dwords)
        //   barrier(SYNC | TGSM)                 (mode == 9)
        //   lo = load(lds[pair])
        //   hi = load(lds[pair + 1])
        //   barrier(SYNC | TGSM)                 (mode == 9)
        if ctx.is_compute && ctx.total_lds_dwords > ctx.title_lds_dwords {
            for &b in &tree.order {
                if unif.block_div_group[b] {
                    continue;
                }
                let body = self.blocks[b].body.clone();
                let mut pos = 0usize;
                while pos < body.len() {
                    let st_i = body[pos];
                    let Op::Store(st_ptr, mine_raw) = self.insts[st_i as usize].op else {
                        pos += 1;
                        continue;
                    };
                    let mine = resolve(&repl, mine_raw);
                    if !self.is_lds_ptr(st_ptr) || !is_group_unif(mine) {
                        pos += 1;
                        continue;
                    }
                    let Some(pair_val) = self.exchange_store_pair(st_ptr, ctx.title_lds_dwords)
                    else {
                        pos += 1;
                        continue;
                    };
                    // Scan forward within the same block for:
                    //   bar1 (mode 9), load lo (pair_val), load hi (pair_val + 1), bar2 (mode 9)
                    // with only pure GEPs / Adds / Constants in between.
                    let mut k = pos + 1;
                    let mut bar1 = None;
                    let mut lo_load = None;
                    let mut hi_load = None;
                    let mut bar2 = None;
                    let mut aborted = false;
                    while k < body.len() && k <= pos + 16 {
                        let cur = body[k];
                        if removed[cur as usize] {
                            k += 1;
                            continue;
                        }
                        if let Some(m) = self.barrier_mode(cur) {
                            if m == (BARRIER_SYNC | BARRIER_TGSM) {
                                if bar1.is_none() {
                                    bar1 = Some(cur);
                                } else if lo_load.is_some() && hi_load.is_some() {
                                    bar2 = Some(cur);
                                    break;
                                } else {
                                    aborted = true;
                                    break;
                                }
                            } else {
                                aborted = true;
                                break;
                            }
                        } else if let Op::Load(lp) = self.insts[cur as usize].op {
                            if bar1.is_some() && self.is_lds_ptr(lp) {
                                if lo_load.is_none() && self.lds_gep_index(lp) == Some(pair_val) {
                                    lo_load = Some(cur);
                                } else if hi_load.is_none()
                                    && self.is_index_plus_one(self.lds_gep_index(lp), pair_val)
                                {
                                    hi_load = Some(cur);
                                } else {
                                    aborted = true;
                                    break;
                                }
                            } else {
                                aborted = true;
                                break;
                            }
                        } else if matches!(
                            self.insts[cur as usize].op,
                            Op::Gep(..) | Op::Bin(Bin::Add, ..)
                        ) {
                            // Pure address math for the exchange loads.
                        } else {
                            aborted = true;
                            break;
                        }
                        k += 1;
                    }
                    if !aborted
                        && let (Some(b1), Some(lo), Some(hi), Some(b2)) =
                            (bar1, lo_load, hi_load, bar2)
                    {
                        repl[lo as usize] = Some(mine);
                        repl[hi as usize] = Some(mine);
                        removed[st_i as usize] = true;
                        removed[b1 as usize] = true;
                        removed[b2 as usize] = true;
                        changed = true;
                        pos = k + 1;
                        continue;
                    }
                    pos += 1;
                }
            }
        }

        if changed {
            self.apply_rewrites(&repl, &removed);
        }
        changed
    }

    fn lds_gep_index(&self, ptr: V) -> Option<V> {
        let V::Inst(i) = ptr else { return None };
        let Op::Gep(_, base, idx) = &self.insts[i as usize].op else {
            return None;
        };
        if !self.is_lds_ptr(*base) || idx.len() != 2 {
            return None;
        }
        Some(idx[1])
    }

    /// Checks whether `st_ptr` is `gep(lds, 0, add(pair, half))` where `pair`
    /// is derived from a constant slot `>= title_lds_dwords`.
    fn exchange_store_pair(&self, st_ptr: V, title_lds_dwords: u32) -> Option<V> {
        let idx = self.lds_gep_index(st_ptr)?;
        let V::Inst(add_i) = idx else { return None };
        let Op::Bin(Bin::Add, a, b, _) = self.insts[add_i as usize].op else {
            return None;
        };
        let is_internal_pair = |p: V| -> bool {
            let V::Inst(pi) = p else { return false };
            if let Op::Bin(Bin::Add, x, y, _) = self.insts[pi as usize].op {
                self.int_k(x)
                    .is_some_and(|(_, k)| k >= u64::from(title_lds_dwords))
                    || self
                        .int_k(y)
                        .is_some_and(|(_, k)| k >= u64::from(title_lds_dwords))
            } else {
                false
            }
        };
        if is_internal_pair(a) {
            Some(a)
        } else if is_internal_pair(b) {
            Some(b)
        } else {
            None
        }
    }

    fn is_index_plus_one(&self, idx: Option<V>, base: V) -> bool {
        let Some(V::Inst(i)) = idx else { return false };
        if let Op::Bin(Bin::Add, a, b, _) = self.insts[i as usize].op {
            if (a == base && self.int_k(b).is_some_and(|(_, k)| k == 1))
                || (b == base && self.int_k(a).is_some_and(|(_, k)| k == 1))
            {
                return true;
            }
            // Match constant-folded `(x + k) + 1 -> x + (k + 1)`.
            let split_const = |x: V, y: V| -> Option<(V, u64)> {
                if let Some((_, k)) = self.int_k(y) {
                    Some((x, k))
                } else if let Some((_, k)) = self.int_k(x) {
                    Some((y, k))
                } else {
                    None
                }
            };
            if let V::Inst(bi) = base
                && let Op::Bin(Bin::Add, ba, bb, _) = self.insts[bi as usize].op
                && let (Some((iv, ik)), Some((bv, bk))) = (split_const(a, b), split_const(ba, bb))
            {
                return iv == bv && ik == bk.wrapping_add(1);
            }
        }
        false
    }

    // =========================================================================
    // Pass D2-4: DESCHOIST (bit 2048)
    // =========================================================================
    pub(super) fn pass_deschoist(&mut self, ctx: &OptContext) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let mut changed = false;
        changed |= self.deschoist_loops(ctx);
        changed |= self.deschoist_merge_srv_loads(ctx);
        changed
    }

    /// Guards unconditional `SLOT_SHIFTS` (`t253`) global loads behind a
    /// wave-uniform `!in_heap` branch when the loaded shift is only consumed by
    /// `select(in_heap, in_heap_offset, shift)`. Runs after CSE/LICM/load-merging
    /// so deduplicated and hoisted shift loads skip VRAM/L2 traffic for every
    /// `BYTES_IN_HEAP` buffer.
    #[allow(dead_code)]
    pub(super) fn pass_guard_in_heap_shifts(&mut self, ctx: &OptContext) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let mut changed = false;
        for _ in 0..64 {
            if !self.guard_one_in_heap_shift(ctx) {
                break;
            }
            changed = true;
        }
        changed
    }

    #[allow(dead_code)]
    fn is_slot_shifts_handle(&self, h: V) -> bool {
        let V::Inst(a) = h else { return false };
        let Op::Call(fa, a_args) = &self.insts[a as usize].op else {
            return false;
        };
        if self.funcs[*fa as usize].name != "dx.op.annotateHandle" {
            return false;
        }
        let Some(&V::Inst(b)) = a_args.get(1) else {
            return false;
        };
        let Op::Call(fb, b_args) = &self.insts[b as usize].op else {
            return false;
        };
        if self.funcs[*fb as usize].name != "dx.op.createHandleFromBinding" {
            return false;
        }
        let Some(&V::Const(bind)) = b_args.get(1) else {
            return false;
        };
        let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
            return false;
        };
        let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
            Const::Int(x) => Some(x as u64 & 0xffff_ffff),
            _ => None,
        };
        field(0) == Some(u64::from(SLOT_SHIFTS))
            && field(2) == Some(u64::from(ROOT_CBV_SPACE))
            && field(3) == Some(0)
    }

    #[allow(dead_code)]
    fn guard_one_in_heap_shift(&mut self, ctx: &OptContext) -> bool {
        let tree = self.dominator_tree();
        let unif = self.uniformity(&tree, ctx);
        let n_insts = self.insts.len();
        let mut use_count = vec![0u32; n_insts];
        let mut def_block = vec![usize::MAX; n_insts];
        let mut def_pos = vec![usize::MAX; n_insts];
        for &b in &tree.order {
            for &p in &self.blocks[b].phis {
                def_block[p as usize] = b;
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(u) = v {
                        use_count[u as usize] = use_count[u as usize].saturating_add(1);
                    }
                });
            }
            for (pos, &i) in self.blocks[b].body.iter().enumerate() {
                def_block[i as usize] = b;
                def_pos[i as usize] = pos;
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(u) = v {
                        use_count[u as usize] = use_count[u as usize].saturating_add(1);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(u), ..)) = self.blocks[b].term {
                use_count[u as usize] = use_count[u as usize].saturating_add(1);
            }
        }

        for &b in &tree.order {
            let body = &self.blocks[b].body;
            for (sel_pos, &sel_i) in body.iter().enumerate() {
                let Op::Select(cond, offset_v, shift_v) = self.insts[sel_i as usize].op else {
                    continue;
                };
                let cond_unif = match cond {
                    V::Inst(ci) => unif.val_wave[ci as usize],
                    _ => false,
                };
                if !cond_unif {
                    continue;
                }
                let V::Inst(bc_i) = shift_v else { continue };
                if def_block[bc_i as usize] != b || use_count[bc_i as usize] != 1 {
                    continue;
                }
                let Op::Cast(Cast::Bitcast, V::Inst(ext_i)) = self.insts[bc_i as usize].op else {
                    continue;
                };
                if def_block[ext_i as usize] != b || use_count[ext_i as usize] != 1 {
                    continue;
                }
                let Op::Extract(V::Inst(ld_i), 0) = self.insts[ext_i as usize].op else {
                    continue;
                };
                if def_block[ld_i as usize] != b || use_count[ld_i as usize] != 1 {
                    continue;
                }
                let Op::Call(f, args) = &self.insts[ld_i as usize].op else {
                    continue;
                };
                if !self.dx_name(*f).starts_with("rawBufferLoad")
                    || args.len() < 3
                    || !self.is_slot_shifts_handle(args[1])
                {
                    continue;
                }
                // Collect `ld_i`, `ext_i`, `bc_i` plus any single-use pure address
                // math in `b` that feeds only this `t253` load chain.
                let mut move_set: HashSet<u32> = HashSet::from([ld_i, ext_i, bc_i]);
                let mut work = vec![ld_i];
                while let Some(cur) = work.pop() {
                    let mut ops = Vec::new();
                    for_each_operand(&self.insts[cur as usize].op, |v| {
                        if let V::Inst(u) = v {
                            ops.push(u);
                        }
                    });
                    for u in ops {
                        if def_block[u as usize] != b
                            || def_pos[u as usize] >= sel_pos
                            || use_count[u as usize] != 1
                            || move_set.contains(&u)
                        {
                            continue;
                        }
                        let pure_addr = match &self.insts[u as usize].op {
                            Op::Bin(..) | Op::Cast(..) => true,
                            Op::Call(cf, cargs) => {
                                self.dx_name(*cf) == "binary.i32"
                                    && self.call_opcode(cargs) == Some(DXOP_UMIN)
                            }
                            _ => false,
                        };
                        if pure_addr {
                            move_set.insert(u);
                            work.push(u);
                        }
                    }
                }
                // Split block `b`:
                //   head (`b`): instructions before `sel_pos` not in `move_set`, CondBr(cond, join, slow)
                //   `slow`:     instructions in `move_set` (in original order), Br(join)
                //   `join`:     phi [ offset_v, b ], [ shift_v, slow ] replacing `sel_i`,
                //               instructions after `sel_pos`, original terminator of `b`.
                let orig_body = std::mem::take(&mut self.blocks[b].body);
                let orig_term = self.blocks[b].term.take();
                let slow = self.new_block();
                let join = self.new_block();

                let mut head_body = Vec::with_capacity(sel_pos);
                let mut slow_body = Vec::with_capacity(move_set.len());
                for &inst in &orig_body[..sel_pos] {
                    if move_set.contains(&inst) {
                        slow_body.push(inst);
                    } else {
                        head_body.push(inst);
                    }
                }
                let tail_body = orig_body[sel_pos + 1..].to_vec();

                self.blocks[b].body = head_body;
                self.terminate(b, Term::CondBr(cond, join, slow));

                self.blocks[slow].body = slow_body;
                self.terminate(slow, Term::Br(join));

                let ty = self.insts[sel_i as usize].ty;
                let phi = self.phi(join, ty);
                self.set_phi(phi, vec![(offset_v, b), (shift_v, slow)]);
                self.blocks[join].body = tail_body;
                self.blocks[join].term = orig_term;

                // Update incoming edges of original successors from `b` -> `join`.
                for &succ in successors(orig_term).iter() {
                    let phis = self.blocks[succ].phis.clone();
                    for p in phis {
                        if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                            for (_, from) in inc.iter_mut() {
                                if *from == b {
                                    *from = join;
                                }
                            }
                        }
                    }
                }
                // Replace all uses of `sel_i` with `phi`.
                let mut repl = vec![None; self.insts.len()];
                repl[sel_i as usize] = Some(phi);
                let removed = vec![false; self.insts.len()];
                self.apply_rewrites(&repl, &removed);
                return true;
            }
        }
        false
    }

    fn deschoist_loops(&mut self, ctx: &OptContext) -> bool {
        let effects = self.effects();
        let tree = self.dominator_tree();
        let unif = self.uniformity(&tree, ctx);
        let loops = self.d2_natural_loops(&tree);
        if loops.is_empty() {
            return false;
        }

        // Map each instruction to its defining block.
        let mut def_block = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                def_block[i as usize] = b;
            }
        }

        let mut changed = false;
        for lp in &loops {
            let Some(pre) = lp.preheader else {
                continue;
            };
            // Occupancy check: count distinct SSA values defined outside the loop
            // and used inside it. Skip hoisting if register pressure is already high.
            let mut live_in: HashSet<u32> = HashSet::new();
            for &b in &lp.body {
                for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                    for_each_operand(&self.insts[i as usize].op, |v| {
                        if let V::Inst(u) = v
                            && def_block[u as usize] != usize::MAX
                            && !lp.body.contains(&def_block[u as usize])
                        {
                            live_in.insert(u);
                        }
                    });
                }
                if let Some(Term::CondBr(V::Inst(u), ..)) = self.blocks[b].term
                    && def_block[u as usize] != usize::MAX
                    && !lp.body.contains(&def_block[u as usize])
                {
                    live_in.insert(u);
                }
            }
            if live_in.len() > MAX_LOOP_LIVE_IN {
                continue;
            }
            let max_hoist = MAX_HOIST_PER_LOOP;

            // Compute loop exit blocks (blocks inside the loop that have a successor outside).
            let exit_blocks: Vec<usize> = lp
                .body
                .iter()
                .copied()
                .filter(|&b| {
                    successors(self.blocks[b].term)
                        .iter()
                        .any(|s| !lp.body.contains(s))
                })
                .collect();

            // Blocks in RPO order belonging to this loop.
            let loop_blocks: Vec<usize> = tree
                .order
                .iter()
                .copied()
                .filter(|b| lp.body.contains(b))
                .collect();

            let mut hoisted_count = 0usize;
            let mut hoisted_set: HashSet<u32> = HashSet::new();

            // Iteratively hoist invariant descriptor handles, resource-size queries,
            // cbuffer loads, and uniform pure address arithmetic feeding them.
            for _ in 0..4 {
                if hoisted_count >= max_hoist {
                    break;
                }
                let mut round_hoisted = false;
                for &b in &loop_blocks {
                    if hoisted_count >= max_hoist {
                        break;
                    }
                    let guaranteed_exec =
                        b == lp.header || exit_blocks.iter().all(|&ex| tree.dominates(b, ex));
                    let old_body = std::mem::take(&mut self.blocks[b].body);
                    let mut kept = Vec::with_capacity(old_body.len());
                    for i in old_body {
                        if hoisted_count < max_hoist
                            && self.can_hoist_inst(
                                i,
                                guaranteed_exec,
                                pre,
                                &lp.body,
                                &def_block,
                                &tree,
                                &effects,
                                &unif,
                            )
                        {
                            self.blocks[pre].body.push(i);
                            def_block[i as usize] = pre;
                            hoisted_set.insert(i);
                            hoisted_count += 1;
                            round_hoisted = true;
                            changed = true;
                        } else {
                            kept.push(i);
                        }
                    }
                    self.blocks[b].body = kept;
                }
                if !round_hoisted {
                    break;
                }
            }
        }
        changed
    }

    #[allow(clippy::too_many_arguments)]
    fn can_hoist_inst(
        &self,
        i: u32,
        guaranteed_exec: bool,
        pre: usize,
        loop_body: &HashSet<usize>,
        def_block: &[usize],
        tree: &Tree,
        effects: &[Effect],
        unif: &Uniformity,
    ) -> bool {
        let inst = &self.insts[i as usize];
        // Never hoist void instructions.
        if self.types[inst.ty.0 as usize] == TypeDef::Void {
            return false;
        }
        // Categorize whether this instruction is a targeted descriptor/address/size op.
        let eligible = match &inst.op {
            Op::Call(f, args) => {
                if effects[*f as usize] != Effect::Pure {
                    return false;
                }
                let name = self.dx_name(*f);
                let opcode = self.call_opcode(args);
                if name == "createHandleFromBinding"
                    && opcode == Some(DXOP_CREATE_HANDLE_BINDING)
                {
                    true
                } else if (name == "createHandleFromHeap"
                    && opcode == Some(DXOP_CREATE_HANDLE_HEAP))
                    || (name == "annotateHandle" && opcode == Some(DXOP_ANNOTATE_HANDLE))
                    || (name == "getDimensions" && opcode == Some(DXOP_GET_DIMENSIONS))
                    || (name.starts_with("cbufferLoadLegacy")
                        && args.len() == 3
                        && opcode == Some(DXOP_CBUFFER_LOAD_LEGACY))
                {
                    guaranteed_exec
                } else {
                    false
                }
            }
            Op::Extract(agg, _) => {
                // Only hoist extracts of hoisted/invariant cbuffer or getDimensions calls.
                matches!(
                    *agg,
                    V::Inst(a) if !loop_body.contains(&def_block[a as usize])
                ) && unif.val_wave[i as usize]
            }
            Op::Bin(op, ..) => {
                // Non-trapping uniform integer address/index arithmetic.
                let safe_op = matches!(
                    op,
                    Bin::Add
                        | Bin::Sub
                        | Bin::Mul
                        | Bin::And
                        | Bin::Or
                        | Bin::Xor
                        | Bin::Shl
                        | Bin::LShr
                        | Bin::AShr
                );
                safe_op && self.int_bits(inst.ty).is_some() && unif.val_wave[i as usize]
            }
            Op::Cast(Cast::Bitcast | Cast::ZExt | Cast::SExt | Cast::Trunc, _) => {
                unif.val_wave[i as usize]
            }
            Op::Gep(..) => unif.val_wave[i as usize],
            _ => false,
        };
        if !eligible {
            return false;
        }
        // Every SSA operand must be defined outside the loop and dominate `pre`.
        let mut all_inv = true;
        for_each_operand(&inst.op, |v| {
            if let V::Inst(u) = v {
                let db = def_block[u as usize];
                if db == usize::MAX || loop_body.contains(&db) || !tree.dominates(db, pre) {
                    all_inv = false;
                }
            }
        });
        all_inv
    }

    /// Merges adjacent scalar `dx.op.rawBufferLoad.*(139, handle, off, undef, 1, 4)`
    /// loads from the same read-only SRV handle within a straight-line basic block
    /// when alignment and non-wrapping semantics are exact.
    fn deschoist_merge_srv_loads(&mut self, _ctx: &OptContext) -> bool {
        let effects = self.effects();
        let tree = self.dominator_tree();

        // Identify any `rawBufferLoad` whose tiled-status field (index 4) is extracted:
        // those must never be merged.
        let mut has_status_extract: HashSet<u32> = HashSet::new();
        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                if let Op::Extract(V::Inst(src), 4) = self.insts[i as usize].op {
                    has_status_extract.insert(src);
                }
            }
        }

        let mut changed = false;
        let mut repl_extract: HashMap<u32, (V, u32)> = HashMap::new();
        let mut removed_loads: HashSet<u32> = HashSet::new();
        // Loom C65B: `(load_inst, anchor_inst)` pairs where `load_inst` must be
        // hoisted immediately before `anchor_inst` in its block to preserve SSA
        // dominance when merging out-of-order adjacent SRV loads (`off+4` before `off+0`).
        let mut hoist_before: Vec<(usize, u32, u32)> = Vec::new();

        #[derive(Clone)]
        struct ScalarLoad {
            inst: u32,
            func: u32,
            handle: V,
            base: Option<V>,
            shift: Option<V>,
            offset: u32,
            width: u8,
            clamped: bool,
            pos: usize,
        }

        for &b in &tree.order {
            let body = self.blocks[b].body.clone();
            let mut inst_pos: HashMap<u32, usize> = HashMap::with_capacity(body.len());
            for (pos, &inst) in body.iter().enumerate() {
                inst_pos.insert(inst, pos);
            }
            // Partition the block at any call with `Effect::Writes` (barrier/UAV store/atomic).
            // Loom C65B: `Op::Store`/`Op::AtomicRmw`/`Op::CmpXchg` in DXIL only touch local
            // `alloca` or LDS (`addrspace(3)`), never read-only SRV buffers, so they do not
            // break SRV load coalescing.
            let mut segment: Vec<ScalarLoad> = Vec::new();
            let flush = |m: &mut Module,
                         seg: &mut Vec<ScalarLoad>,
                         inst_pos: &HashMap<u32, usize>,
                         repl_extract: &mut HashMap<u32, (V, u32)>,
                         removed_loads: &mut HashSet<u32>,
                         hoist_before: &mut Vec<(usize, u32, u32)>,
                         changed: &mut bool| {
                // Sort candidate order by `(offset, pos)` so ascending runs start at the
                // lowest byte offset even when the shader emitted `off+4` before `off+0`.
                let mut order: Vec<usize> = (0..seg.len()).collect();
                order.sort_by_key(|&k| (seg[k].offset, seg[k].pos));
                let mut used = vec![false; seg.len()];
                for &idx in &order {
                    if used[idx] {
                        continue;
                    }
                    let first = seg[idx].clone();
                    // Check alignment and non-wrapping guarantee:
                    // - Clamped (`UMin(..., 0x7fff_ffc0)`): `off_0 <= 0x7fff_ffc0`, so
                    //   `off_0 + 12 <= 0x7fff_ffcc < 0x8000_0000` (cannot wrap u32) and
                    //   `rawBufferLoad(..., align=4|8|16)` accepts any 4-byte-aligned offset.
                    // - Unclamped constant offset (`base == None, shift == None`):
                    //   non-wrapping if `off + 12 <= 0x7fff_ffbc`.
                    // - Unclamped dynamic base (`shift == None`): only merge within the
                    //   same 16-byte aligned window when `bv` is proven 16-byte aligned.
                    let max_n: usize = if first.clamped && first.offset.is_multiple_of(4) {
                        4
                    } else if first.shift.is_none() {
                        match first.base {
                            None if first.offset <= 0x7fff_ffb0 => 4,
                            Some(bv) if m.is_16byte_aligned(bv, 0) && first.offset.is_multiple_of(4) => {
                                let rem = 16 - (first.offset % 16);
                                (rem / 4) as usize
                            }
                            _ => 1,
                        }
                    } else {
                        1
                    };
                    if max_n <= usize::from(first.width) {
                        continue;
                    }
                    // Precompute the earliest position in block `b` to which `first.inst`
                    // can legally be hoisted without violating SSA dominance of its operands.
                    let mut min_hoist_pos = 0usize;
                    for_each_operand(&m.insts[first.inst as usize].op, |v| {
                        if let V::Inst(op_i) = v
                            && let Some(&op_pos) = inst_pos.get(&op_i)
                        {
                            min_hoist_pos = min_hoist_pos.max(op_pos + 1);
                        }
                    });
                    // Loom C64/C65B: merge adjacent scalar/vec2/vec3 SRV loads (`x1+x1`,
                    // `x2+x2 -> x4`, `x2+x1 -> x3`, `x1+x2 -> x3`, `x3+x1 -> x4`),
                    // including out-of-order adjacent loads when `first.inst` can hoist
                    // before the earliest merged load.
                    let mut group: Vec<(usize, u32)> = vec![(idx, 0)];
                    let mut cur_dwords = usize::from(first.width);
                    let mut earliest_pos = first.pos;
                    let mut earliest_inst = first.inst;
                    while cur_dwords < max_n {
                        let Some(want_off) = first.offset.checked_add((cur_dwords * 4) as u32) else {
                            break;
                        };
                        let rem_dwords = max_n - cur_dwords;
                        let found = order.iter().copied().find(|&j| {
                            !used[j]
                                && j != idx
                                && seg[j].func == first.func
                                && seg[j].handle == first.handle
                                && seg[j].base == first.base
                                && seg[j].shift == first.shift
                                && seg[j].clamped == first.clamped
                                && seg[j].offset == want_off
                                && usize::from(seg[j].width) <= rem_dwords
                                && (seg[j].pos > first.pos || seg[j].pos >= min_hoist_pos)
                        });
                        if let Some(j) = found {
                            if seg[j].pos < earliest_pos {
                                earliest_pos = seg[j].pos;
                                earliest_inst = seg[j].inst;
                            }
                            group.push((j, cur_dwords as u32));
                            cur_dwords += usize::from(seg[j].width);
                        } else {
                            break;
                        }
                    }
                    if group.len() >= 2 {
                        let width = cur_dwords as u8;
                        let new_mask = m.i8((1u8 << width) - 1);
                        if let Op::Call(_, args) = &mut m.insts[first.inst as usize].op {
                            args[4] = new_mask;
                        }
                        if earliest_pos < first.pos {
                            hoist_before.push((b, first.inst, earliest_inst));
                        }
                        used[idx] = true;
                        for &(g_idx, base_lane) in group.iter().skip(1) {
                            used[g_idx] = true;
                            let dead_load = seg[g_idx].inst;
                            repl_extract.insert(dead_load, (V::Inst(first.inst), base_lane));
                            removed_loads.insert(dead_load);
                        }
                        *changed = true;
                    }
                }
                seg.clear();
            };

            for (pos, &i) in body.iter().enumerate() {
                if let Op::Call(f, args) = &self.insts[i as usize].op {
                    if effects[*f as usize] == Effect::Writes {
                        flush(
                            self,
                            &mut segment,
                            &inst_pos,
                            &mut repl_extract,
                            &mut removed_loads,
                            &mut hoist_before,
                            &mut changed,
                        );
                        continue;
                    }
                    let name = self.dx_name(*f);
                    if name.starts_with("rawBufferLoad")
                        && args.len() == 6
                        && self.call_opcode(args) == Some(DXOP_RAW_BUFFER_LOAD)
                        && !has_status_extract.contains(&i)
                        && !self.is_uav_handle(args[1])
                        && matches!(args[3], V::Const(c) if matches!(self.consts[c as usize].1, Const::Undef))
                        && let Some(width) = self.int_k(args[4]).and_then(|(_, k)| match k {
                            1 => Some(1u8),
                            3 => Some(2u8),
                            7 => Some(3u8),
                            _ => None,
                        })
                        && self.int_k(args[5]).is_some_and(|(_, k)| matches!(k, 4 | 8 | 16))
                    {
                        let off_v = args[2];
                        let (base, shift, offset, clamped) = self.decompose_byte_offset(off_v);
                        segment.push(ScalarLoad {
                            inst: i,
                            func: *f,
                            handle: args[1],
                            base,
                            shift,
                            offset,
                            width,
                            clamped,
                            pos,
                        });
                    }
                }
            }
            flush(
                self,
                &mut segment,
                &inst_pos,
                &mut repl_extract,
                &mut removed_loads,
                &mut hoist_before,
                &mut changed,
            );
        }

        if changed {
            // Loom C65B: apply out-of-order load hoists before rewriting/dropping
            // merged loads so every `Extract` remains dominated by the wide load.
            for (b, load_inst, anchor_inst) in hoist_before {
                let body = &mut self.blocks[b].body;
                if let Some(old_pos) = body.iter().position(|&x| x == load_inst) {
                    body.remove(old_pos);
                    if let Some(anchor_pos) = body.iter().position(|&x| x == anchor_inst) {
                        body.insert(anchor_pos, load_inst);
                    } else {
                        body.insert(old_pos, load_inst);
                    }
                }
            }
            // Rewrite every `Extract(old_load, lane)` -> `Extract(wide_load, base_lane + lane)`.
            for inst in &mut self.insts {
                if let Op::Extract(V::Inst(src), lane) = inst.op
                    && lane < 4
                    && let Some(&(new_src, base_lane)) = repl_extract.get(&src)
                {
                    inst.op = Op::Extract(new_src, base_lane + lane);
                }
            }
            // Drop merged loads that no instruction references anymore.
            let mut still_used: HashSet<u32> = HashSet::new();
            for blk in &self.blocks {
                for &i in blk.phis.iter().chain(&blk.body) {
                    if removed_loads.contains(&i) {
                        continue;
                    }
                    for_each_operand(&self.insts[i as usize].op, |v| {
                        if let V::Inst(u) = v {
                            still_used.insert(u);
                        }
                    });
                }
            }
            for blk in &mut self.blocks {
                blk.body
                    .retain(|&i| !removed_loads.contains(&i) || still_used.contains(&i));
            }
        }
        changed
    }

    fn decompose_byte_offset(&self, mut v: V) -> (Option<V>, Option<V>, u32, bool) {
        let mut clamped = false;
        let mut shift = None;
        // 1. Peel `UMin(off, 0x7fff_ffc0)` clamp that `Shader::op` adds to every raw buffer offset.
        if let V::Inst(i) = v
            && let Op::Call(f, args) = &self.insts[i as usize].op
            && self.dx_name(*f) == "binary.i32"
            && self.call_opcode(args) == Some(DXOP_UMIN)
            && args.len() == 3
            && self.int_k(args[2]).is_some_and(|(_, k)| k == 0x7fff_ffc0)
        {
            clamped = true;
            v = args[1];
        }
        // 2. Peel overflow-guarded view-shift add:
        //    `sum = add(addr, s); ovf = icmp ult(sum, s); select(ovf, addr, sum)`
        if let V::Inst(i) = v
            && let Op::Select(V::Inst(ci), a_orig, V::Inst(sum_i)) = self.insts[i as usize].op
            && let Op::Bin(Bin::Add, x, y, _) = self.insts[sum_i as usize].op
            && let Op::Cmp(pred::IULT, V::Inst(sum_c), rhs) = self.insts[ci as usize].op
            && sum_c == sum_i
        {
            let matched_shift = if x == a_orig && (rhs == y || rhs == a_orig) {
                Some(y)
            } else if y == a_orig && (rhs == x || rhs == a_orig) {
                Some(x)
            } else {
                None
            };
            if let Some(s) = matched_shift {
                shift = Some(s);
                v = a_orig;
            }
        }
        // 3. Peel small positive constant offsets (`add(base, k)` or `or(aligned_base, k)`).
        let mut offset = 0u32;
        for _ in 0..4 {
            if let Some((_, k)) = self.int_k(v) {
                if k <= 0x1000_0000
                    && let Some(total) = offset.checked_add(k as u32)
                {
                    return (None, shift, total, clamped);
                }
                break;
            }
            let V::Inst(i) = v else { break };
            match self.insts[i as usize].op {
                Op::Bin(Bin::Add, a, b, _) => {
                    if let Some((_, k)) = self.int_k(b)
                        && k <= 0x1000_0000
                        && let Some(total) = offset.checked_add(k as u32)
                    {
                        offset = total;
                        v = a;
                        continue;
                    }
                    if let Some((_, k)) = self.int_k(a)
                        && k <= 0x1000_0000
                        && let Some(total) = offset.checked_add(k as u32)
                    {
                        offset = total;
                        v = b;
                        continue;
                    }
                    break;
                }
                Op::Bin(Bin::Or, a, b, _) => {
                    if let Some((_, k)) = self.int_k(b)
                        && k < 16
                        && self.is_16byte_aligned(a, 0)
                        && let Some(total) = offset.checked_add(k as u32)
                    {
                        offset = total;
                        v = a;
                        continue;
                    }
                    if let Some((_, k)) = self.int_k(a)
                        && k < 16
                        && self.is_16byte_aligned(b, 0)
                        && let Some(total) = offset.checked_add(k as u32)
                    {
                        offset = total;
                        v = b;
                        continue;
                    }
                    break;
                }
                _ => break,
            }
        }
        (Some(v), shift, offset, clamped)
    }

    fn is_16byte_aligned(&self, v: V, depth: u8) -> bool {
        if depth >= 6 {
            return false;
        }
        if let Some((_, k)) = self.int_k(v) {
            return k % 16 == 0;
        }
        let V::Inst(i) = v else { return false };
        match self.insts[i as usize].op {
            Op::Bin(Bin::Shl, _, s, _) => self.int_k(s).is_some_and(|(_, k)| k >= 4),
            Op::Bin(Bin::And, a, b, _) => {
                self.int_k(a).is_some_and(|(_, k)| k & 15 == 0)
                    || self.int_k(b).is_some_and(|(_, k)| k & 15 == 0)
            }
            Op::Bin(Bin::Mul, a, b, _) => {
                self.int_k(a).is_some_and(|(_, k)| k % 16 == 0)
                    || self.int_k(b).is_some_and(|(_, k)| k % 16 == 0)
            }
            Op::Bin(Bin::Add | Bin::Sub | Bin::Or, a, b, _) => {
                self.is_16byte_aligned(a, depth + 1) && self.is_16byte_aligned(b, depth + 1)
            }
            Op::Select(_, t, f) => {
                self.is_16byte_aligned(t, depth + 1) && self.is_16byte_aligned(f, depth + 1)
            }
            _ => false,
        }
    }

    // =========================================================================
    // Pass D2-5: MEMFENCE (bit 2048)
    // =========================================================================
    pub(super) fn pass_memfence(&mut self, _ctx: &OptContext) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();
        let reached = self.reached();
        let summary = self.mem_summary(&reached, &effects);
        let mut removed = vec![false; self.insts.len()];
        let mut changed = false;

        // Step 1: Strip read-only resource-class bits from memory-only barriers
        // (mode & BARRIER_SYNC == 0). Never modify execution syncs here.
        if !summary.has_rovs {
            for &b in &tree.order {
                let body = self.blocks[b].body.clone();
                for i in body {
                    let Some(mut mode) = self.barrier_mode(i) else {
                        continue;
                    };
                    if mode & BARRIER_SYNC != 0 {
                        continue;
                    }
                    let orig = mode;
                    if !summary.has_lds_write {
                        mode &= !BARRIER_TGSM;
                    }
                    if !summary.has_uav_write {
                        mode &= !(BARRIER_UAV_GLOBAL | BARRIER_UAV_GROUP);
                    }
                    if mode == 0 {
                        removed[i as usize] = true;
                        changed = true;
                    } else if mode != orig {
                        self.set_barrier_mode(i, mode);
                        changed = true;
                    }
                }
            }
        }

        // Step 2: Within straight-line basic blocks, coalesce adjacent
        // memory-only barriers with no intervening memory ops of their classes.
        // Never cross atomics, outputs, discard, ROVs, or external sync.
        for &b in &tree.order {
            let body = self.blocks[b].body.clone();
            // `(inst, mode, is_mem_only)`
            let mut prev: Option<(u32, u32, bool)> = None;
            let mut dirty_mask: u32 = 0;

            for i in body {
                if removed[i as usize] {
                    continue;
                }
                if let Some(mode) = self.barrier_mode(i) {
                    let is_mem_only = (mode & BARRIER_SYNC) == 0;
                    if is_mem_only {
                        if let Some((prev_i, prev_mode, prev_mem_only)) = prev {
                            let prev_fence = prev_mode & !BARRIER_SYNC;
                            if prev_mem_only
                                && (mode & dirty_mask) == 0
                                && (prev_fence & dirty_mask) == 0
                            {
                                // Neither barrier's memory class was touched between them:
                                // coalesce into `prev_i`.
                                let combined = prev_fence | mode;
                                if combined != prev_fence {
                                    self.set_barrier_mode(prev_i, combined);
                                }
                                removed[i as usize] = true;
                                prev = Some((prev_i, combined, true));
                                changed = true;
                                continue;
                            }
                            if (mode & !prev_fence) == 0 && (mode & dirty_mask) == 0 {
                                // `prev` already fenced all of `mode`'s classes and none
                                // of those classes were accessed since `prev`.
                                removed[i as usize] = true;
                                changed = true;
                                continue;
                            }
                        }
                        prev = Some((i, mode, true));
                        dirty_mask = 0;
                    } else {
                        // Execution sync barrier: never modify/coalesce it, but record
                        // its fence bits so an immediately following redundant
                        // memory-only barrier can be dropped.
                        prev = Some((i, mode, false));
                        dirty_mask = 0;
                    }
                    continue;
                }

                let eff = self.inst_mem_effect(i, &effects);
                if eff.atomic || eff.rov || eff.other_write {
                    // Hard fence boundary: NEVER coalesce across atomics, ROVs,
                    // outputs, or discard.
                    prev = None;
                    dirty_mask = 0;
                    continue;
                }
                if eff.lds_read || eff.lds_write {
                    dirty_mask |= BARRIER_TGSM;
                }
                if eff.uav_read || eff.uav_write {
                    dirty_mask |= BARRIER_UAV_GLOBAL | BARRIER_UAV_GROUP;
                }
            }
        }

        if changed {
            let repl = vec![None; self.insts.len()];
            self.apply_rewrites(&repl, &removed);
        }
        changed
    }
}

// ---- Data structures ----

#[derive(Default, Clone, Copy)]
struct MemSummary {
    has_lds_read: bool,
    has_lds_write: bool,
    has_uav_read: bool,
    has_uav_write: bool,
    has_rovs: bool,
    has_atomics: bool,
    has_other_writes: bool,
}

#[derive(Default, Clone, Copy)]
struct InstMemEffect {
    lds_read: bool,
    lds_write: bool,
    uav_read: bool,
    uav_write: bool,
    atomic: bool,
    rov: bool,
    other_write: bool,
}

struct NaturalLoop {
    header: usize,
    latches: Vec<usize>,
    body: HashSet<usize>,
    preheader: Option<usize>,
}

struct Uniformity {
    val_group: Vec<bool>,
    val_wave: Vec<bool>,
    block_div_group: Vec<bool>,
    #[allow(dead_code)]
    block_div_wave: Vec<bool>,
    block_ever_div_group: Vec<bool>,
    block_ever_div_wave: Vec<bool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct URange {
    bits: u32,
    lo: u64,
    hi: u64,
    known_zeros: u64,
    known_ones: u64,
}

impl URange {
    fn full(bits: u32) -> Self {
        let m = mask(bits);
        Self {
            bits,
            lo: 0,
            hi: m,
            known_zeros: 0,
            known_ones: 0,
        }
    }

    fn constant(bits: u32, k: u64) -> Self {
        let m = mask(bits);
        let k = k & m;
        Self {
            bits,
            lo: k,
            hi: k,
            known_zeros: m & !k,
            known_ones: k,
        }
    }

    fn interval(bits: u32, lo: u64, hi: u64) -> Self {
        let m = mask(bits);
        let lo = lo.min(m);
        let hi = hi.min(m).max(lo);
        Self {
            bits,
            lo,
            hi,
            known_zeros: known_zeros_from_hi(bits, hi),
            known_ones: if lo == hi { lo } else { 0 },
        }
    }

    fn union(self, other: Self) -> Self {
        let lo = self.lo.min(other.lo);
        let hi = self.hi.max(other.hi);
        Self {
            bits: self.bits,
            lo,
            hi,
            known_zeros: (self.known_zeros & other.known_zeros)
                | known_zeros_from_hi(self.bits, hi),
            known_ones: self.known_ones & other.known_ones,
        }
    }

    fn intersect(self, other: Self) -> Option<Self> {
        let lo = self.lo.max(other.lo);
        let hi = self.hi.min(other.hi);
        if lo > hi {
            return None;
        }
        Some(Self {
            bits: self.bits,
            lo,
            hi,
            known_zeros: (self.known_zeros
                | other.known_zeros
                | known_zeros_from_hi(self.bits, hi))
                & mask(self.bits),
            known_ones: (self.known_ones | other.known_ones) & mask(self.bits),
        })
    }
}

fn known_zeros_from_hi(bits: u32, hi: u64) -> u64 {
    let m = mask(bits);
    if hi == 0 {
        return m;
    }
    let lead = hi.leading_zeros();
    let keep = if lead == 0 {
        u64::MAX
    } else {
        u64::MAX >> lead
    };
    m & !keep
}

fn invert_ucmp(p: u8) -> u8 {
    match p {
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IUGT => pred::IULE,
        pred::IULE => pred::IUGT,
        pred::IUGE => pred::IULT,
        pred::IULT => pred::IUGE,
        _ => p,
    }
}

fn swap_ucmp(p: u8) -> u8 {
    match p {
        pred::IUGT => pred::IULT,
        pred::IULT => pred::IUGT,
        pred::IUGE => pred::IULE,
        pred::IULE => pred::IUGE,
        _ => p,
    }
}

fn eval_ucmp_range(p: u8, a: URange, b: URange) -> Option<bool> {
    match p {
        pred::IULT => {
            if a.hi < b.lo {
                Some(true)
            } else if a.lo >= b.hi {
                Some(false)
            } else {
                None
            }
        }
        pred::IULE => {
            if a.hi <= b.lo {
                Some(true)
            } else if a.lo > b.hi {
                Some(false)
            } else {
                None
            }
        }
        pred::IUGT => {
            if a.lo > b.hi {
                Some(true)
            } else if a.hi <= b.lo {
                Some(false)
            } else {
                None
            }
        }
        pred::IUGE => {
            if a.lo >= b.hi {
                Some(true)
            } else if a.hi < b.lo {
                Some(false)
            } else {
                None
            }
        }
        pred::EQ => {
            if a.hi < b.lo || b.hi < a.lo {
                Some(false)
            } else if a.lo == a.hi && b.lo == b.hi && a.lo == b.lo {
                Some(true)
            } else {
                None
            }
        }
        pred::NE => eval_ucmp_range(pred::EQ, a, b).map(|e| !e),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::opt::{
        BARRIER, DEAD, DESCHOIST, FOLD, LDSRANGE, MEMFENCE, WAVESPLIT,
    };
    use crate::emit::bitcode::{Attr, Rmw};

    const BASE_OPTS: u32 = DEAD | FOLD | crate::emit::bitcode::opt::REUSE | crate::emit::bitcode::opt::FACTS | crate::emit::bitcode::opt::LOADS | crate::emit::bitcode::opt::FIRST;

    fn compute_ctx(threads: [u32; 3], wave_size: Option<u32>, host_wave: u32) -> OptContext {
        OptContext {
            is_compute: true,
            is_mesh: false,
            threads: Some(threads),
            wave_size,
            host_wave,
            title_lds_dwords: 64,
            total_lds_dwords: 128,
        }
    }

    fn base_module() -> (Module, usize) {
        let mut m = Module::default();
        let void = m.void();
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        (m, b)
    }

    fn count_barriers(m: &Module) -> usize {
        m.blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter(|&&i| m.barrier_mode(i).is_some())
            .count()
    }

    #[test]
    fn d2_1_barrier_removes_redundant_and_preserves_lds_dataflow() {
        let (mut m, b) = base_module();
        let i32t = m.int(32);
        let void = m.void();
        let arr = m.array(64, i32t);
        let lds = m.global("lds", arr, 3);
        let bty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(bty);
        let bar = m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);

        let (op80, m_sync, zero, one) = (m.i32(80), m.i32(1 | 8), m.i32(0), m.i32(1));
        let p0 = m.element(b, lds, zero);
        m.store(b, p0, one);
        // Two consecutive barriers with nothing between them -> second is redundant!
        m.call(b, bar, vec![op80, m_sync]);
        m.call(b, bar, vec![op80, m_sync]);
        let v = m.load(b, p0);
        // Barrier after LDS read and before next write must stay!
        m.call(b, bar, vec![op80, m_sync]);
        m.store(b, p0, v);
        m.terminate(b, Term::Ret);

        let ctx = compute_ctx([64, 1, 1], Some(32), 32);
        m.optimise_with(BASE_OPTS | BARRIER, &ctx);
        assert_eq!(
            count_barriers(&m),
            2,
            "redundant barrier gone; dataflow barriers kept"
        );
        m.write();
    }

    #[test]
    fn d2_1_barrier_single_wave_downgrades_sync_to_fence() {
        let (mut m, b) = base_module();
        let i32t = m.int(32);
        let void = m.void();
        let arr = m.array(64, i32t);
        let lds = m.global("lds", arr, 3);
        let bty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(bty);
        let bar = m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);

        let (op80, m_sync, zero, one) = (m.i32(80), m.i32(1 | 8), m.i32(0), m.i32(1));
        let p0 = m.element(b, lds, zero);
        m.store(b, p0, one);
        m.call(b, bar, vec![op80, m_sync]);
        let v = m.load(b, p0);
        m.store(b, p0, v);
        m.terminate(b, Term::Ret);

        // 32-thread group on 32-lane wave with no divergence -> SYNC downgraded to TGSM fence.
        let ctx = compute_ctx([32, 1, 1], Some(32), 32);
        m.optimise_with(BASE_OPTS | BARRIER, &ctx);
        let modes: Vec<u32> = m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| m.barrier_mode(i))
            .collect();
        assert_eq!(modes, [BARRIER_TGSM]);
        m.write();
    }

    #[test]
    fn d2_2_ldsrange_eliminates_proven_bounds_check_and_keeps_dynamic() {
        let (mut m, b) = base_module();
        let i32t = m.int(32);
        let arr = m.array(64, i32t);
        let lds = m.global("lds", arr, 3);
        let fty = m.func_ty(i32t, vec![i32t]);
        m.ptr(fty);
        let flat = m.function(
            "dx.op.flattenedThreadIdInGroup.i32",
            fty,
            Some(Attr::ReadNone),
            false,
        );
        let rty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(rty);
        let dyn_load = m.function("dx.op.bufferLoad.i32", rty, Some(Attr::ReadOnly), false);

        // Proven in-bounds: tid in [0, 63] -> (tid << 2) >> 2 in [0, 63] < 64.
        let op96 = m.i32(96);
        let tid = m.call(b, flat, vec![op96]);
        let two = m.i32(2);
        let byte_off = m.bin(b, Bin::Shl, tid, two);
        let idx = m.bin(b, Bin::LShr, byte_off, two);
        let limit = m.i32(64);
        let last = m.i32(63);
        let inside = m.cmp(b, pred::IULT, idx, limit);
        let clamped = m.select(b, inside, idx, last);
        let p = m.element(b, lds, clamped);
        let loaded = m.load(b, p);
        let zero = m.i32(0);
        let guarded_read = m.select(b, inside, loaded, zero);

        // Unproven dynamic index: MUST keep clamp!
        let dyn_idx = m.call(b, dyn_load, vec![zero, zero]);
        let dyn_in = m.cmp(b, pred::IULT, dyn_idx, limit);
        let dyn_clamped = m.select(b, dyn_in, dyn_idx, last);
        let p2 = m.element(b, lds, dyn_clamped);
        m.store(b, p2, guarded_read);
        m.terminate(b, Term::Ret);

        let ctx = compute_ctx([64, 1, 1], Some(32), 32);
        m.optimise_with(BASE_OPTS | LDSRANGE, &ctx);

        let cmps = m.blocks[b]
            .body
            .iter()
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Cmp(..)))
            .count();
        let selects = m.blocks[b]
            .body
            .iter()
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
            .count();
        assert_eq!(
            cmps, 1,
            "proven LDS bounds check removed; dynamic check preserved"
        );
        assert_eq!(
            selects, 1,
            "proven clamp & zero-select removed; dynamic clamp preserved"
        );
        m.write();
    }

    #[test]
    fn d2_3_wavesplit_folds_uniform_readfirstlane_and_preserves_nonuniform() {
        let (mut m, b) = base_module();
        let i32t = m.int(32);
        let arr = m.array(64, i32t);
        let lds = m.global("lds", arr, 3);
        let gid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(gid_ty);
        let gid_fn = m.function("dx.op.groupId.i32", gid_ty, Some(Attr::ReadNone), false);
        let rfl_fn = m.function(
            "dx.op.waveReadLaneFirst.i32",
            gid_ty,
            Some(Attr::NoUnwind),
            false,
        );
        let tid_ty = m.func_ty(i32t, vec![i32t]);
        m.ptr(tid_ty);
        let tid_fn = m.function(
            "dx.op.flattenedThreadIdInGroup.i32",
            tid_ty,
            Some(Attr::ReadNone),
            false,
        );

        let (op94, op96, op118, zero, one) = (m.i32(94), m.i32(96), m.i32(118), m.i32(0), m.i32(1));
        let gid = m.call(b, gid_fn, vec![op94, zero]);
        let uniform_expr = m.bin(b, Bin::Add, gid, one);
        let rfl_uniform = m.call(b, rfl_fn, vec![op118, uniform_expr]);

        let tid = m.call(b, tid_fn, vec![op96]);
        let rfl_nonuniform = m.call(b, rfl_fn, vec![op118, tid]);

        let p0 = m.element(b, lds, zero);
        let p1 = m.element(b, lds, one);
        m.store(b, p0, rfl_uniform);
        m.store(b, p1, rfl_nonuniform);
        m.terminate(b, Term::Ret);

        let ctx = compute_ctx([64, 1, 1], Some(32), 32);
        m.optimise_with(BASE_OPTS | WAVESPLIT, &ctx);

        let rfl_left = m.blocks[b]
            .body
            .iter()
            .filter(|&&i| {
                matches!(m.insts[i as usize].op, Op::Call(f, _) if m.dx_name(f).starts_with("waveReadLaneFirst"))
            })
            .count();
        assert_eq!(
            rfl_left, 1,
            "uniform readfirstlane folded; non-uniform kept"
        );
        m.write();
    }

    #[test]
    fn d2_3_wavesplit_eliminates_uniform_split_exchange() {
        let (mut m, b) = base_module();
        let i32t = m.int(32);
        let void = m.void();
        let arr = m.array(128, i32t);
        let lds = m.global("lds", arr, 3);
        let bty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(bty);
        let bar = m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);
        let gid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(gid_ty);
        let gid_fn = m.function("dx.op.groupId.i32", gid_ty, Some(Attr::ReadNone), false);
        let tid_ty = m.func_ty(i32t, vec![i32t]);
        m.ptr(tid_ty);
        let tid_fn = m.function(
            "dx.op.flattenedThreadIdInGroup.i32",
            tid_ty,
            Some(Attr::ReadNone),
            false,
        );

        let (op80, m9, op94, op96) = (m.i32(80), m.i32(9), m.i32(94), m.i32(96));
        let (zero, one, five, six, slot) = (m.i32(0), m.i32(1), m.i32(5), m.i32(6), m.i32(64));
        let tid = m.call(b, tid_fn, vec![op96]);
        let wave = m.bin(b, Bin::LShr, tid, six);
        let twice = m.bin(b, Bin::Shl, wave, one);
        let pair = m.bin(b, Bin::Add, slot, twice);
        let half = m.bin(b, Bin::LShr, tid, five);
        let idx = m.bin(b, Bin::Add, pair, half);
        let mine = m.call(b, gid_fn, vec![op94, zero]);
        let p_st = m.element(b, lds, idx);
        m.store(b, p_st, mine);
        m.call(b, bar, vec![op80, m9]);
        let k1 = m.bin(b, Bin::Add, pair, one);
        let p0 = m.element(b, lds, pair);
        let p1 = m.element(b, lds, k1);
        let lo = m.load(b, p0);
        let hi = m.load(b, p1);
        m.call(b, bar, vec![op80, m9]);
        let sum = m.bin(b, Bin::Add, lo, hi);
        let out_p = m.element(b, lds, zero);
        m.store(b, out_p, sum);
        m.terminate(b, Term::Ret);

        let ctx = compute_ctx([64, 1, 1], Some(32), 32);
        m.optimise_with(BASE_OPTS | WAVESPLIT, &ctx);
        assert_eq!(
            count_barriers(&m),
            0,
            "uniform exchange barriers eliminated"
        );
        m.write();
    }

    #[test]
    fn d2_4_deschoist_hoists_loop_invariant_handle_and_merges_srv_loads() {
        let (mut m, pre) = base_module();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let f32t = m.float();
        let i1t = m.int(1);
        let i8p = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![i8p]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);

        let ch_ty = m.func_ty(handle_ty, vec![i32t, i32t, i1t, i1t]);
        m.ptr(ch_ty);
        let ch_fn = m.function(
            "dx.op.createHandleFromHeap",
            ch_ty,
            Some(Attr::ReadNone),
            false,
        );
        let ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(ann_ty);
        let ann_fn = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(load_ty);
        let load_fn = m.function(
            "dx.op.rawBufferLoad.f32",
            load_ty,
            Some(Attr::ReadOnly),
            false,
        );
        let arr = m.array(64, f32t);
        let lds = m.global("lds", arr, 3);

        let head = m.new_block();
        let exit = m.new_block();
        let (zero, one, four, eight) = (m.i32(0), m.i32(1), m.i32(4), m.i32(8));
        m.terminate(pre, Term::Br(head));

        let iv = m.phi(head, i32t);
        // Loop-invariant heap handle + annotation inside the loop header.
        let op218 = m.i32(218);
        let no = m.bool(false);
        let h_raw = m.call(head, ch_fn, vec![op218, zero, no, no]);
        let op216 = m.i32(216);
        let k11 = m.i32(11);
        let props = m.aggregate(props_ty, &[k11, zero]);
        let h = m.call(head, ann_fn, vec![op216, h_raw, props]);
        // Two adjacent scalar SRV loads at constant byte offsets 0 and 4.
        let op139 = m.i32(139);
        let undef = m.undef(i32t);
        let mask1 = m.i8(1);
        let l0 = m.call(head, load_fn, vec![op139, h, zero, undef, mask1, four]);
        let l1 = m.call(head, load_fn, vec![op139, h, four, undef, mask1, four]);
        let x0 = m.extract(head, l0, 0);
        let x1 = m.extract(head, l1, 0);
        let sum = m.bin(head, Bin::Add, x0, x1);
        let ptr = m.element(head, lds, iv);
        m.store(head, ptr, sum);
        let next = m.bin(head, Bin::Add, iv, one);
        let cont = m.cmp(head, pred::IULT, next, eight);
        m.terminate(head, Term::CondBr(cont, head, exit));
        m.set_phi(iv, vec![(zero, pre), (next, head)]);
        m.terminate(exit, Term::Ret);

        let ctx = compute_ctx([64, 1, 1], Some(32), 32);
        m.optimise_with(BASE_OPTS | DESCHOIST, &ctx);

        // Handle + annotation should now live in `pre`, not `head`.
        let pre_handles = m.blocks[pre]
            .body
            .iter()
            .filter(|&&i| {
                matches!(m.insts[i as usize].op, Op::Call(f, _) if m.dx_name(f) == "createHandleFromHeap" || m.dx_name(f) == "annotateHandle")
            })
            .count();
        assert_eq!(
            pre_handles, 2,
            "invariant handle + annotation hoisted to preheader"
        );

        let head_loads = m.blocks[head]
            .body
            .iter()
            .filter(|&&i| {
                matches!(m.insts[i as usize].op, Op::Call(f, _) if m.dx_name(f) == "rawBufferLoad.f32")
            })
            .count();
        assert_eq!(
            head_loads, 1,
            "two adjacent scalar SRV loads merged into one"
        );
        m.write();
    }

    #[test]
    fn d2_5_memfence_coalesces_adjacent_and_never_crosses_atomics() {
        let (mut m, b) = base_module();
        let i32t = m.int(32);
        let void = m.void();
        let arr = m.array(64, i32t);
        let lds = m.global("lds", arr, 3);
        let bty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(bty);
        let bar = m.function("dx.op.barrier", bty, Some(Attr::NoDuplicate), false);

        let (op80, m_tgsm, m_uav, zero, one) = (m.i32(80), m.i32(8), m.i32(2), m.i32(0), m.i32(1));
        let p0 = m.element(b, lds, zero);
        m.store(b, p0, one);
        // Adjacent memory-only barriers: UAV fence stripped (no UAV writes in shader),
        // and duplicate TGSM fences coalesce into one!
        m.call(b, bar, vec![op80, m_uav]);
        m.call(b, bar, vec![op80, m_tgsm]);
        m.call(b, bar, vec![op80, m_tgsm]);
        // Atomic boundary: fence after atomic MUST NOT coalesce with fence before atomic!
        let _ = m.atomic(b, Rmw::Add, p0, one);
        m.call(b, bar, vec![op80, m_tgsm]);
        m.terminate(b, Term::Ret);

        let ctx = compute_ctx([64, 1, 1], Some(32), 32);
        m.optimise_with(FOLD | DEAD | MEMFENCE, &ctx);
        assert_eq!(
            count_barriers(&m),
            2,
            "UAV fence removed, duplicate TGSM coalesced, post-atomic fence kept"
        );
        m.write();
    }

    #[test]
    fn d2_4_guard_in_heap_shifts_sinks_t253_load_behind_branch() {
        let (mut m, b) = base_module();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let f32t = m.float();
        let i1t = m.int(1);
        let i8p = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![i8p]);
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);

        let cb_ty = m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1t]);
        m.ptr(cb_ty);
        let cb_fn = m.function("dx.op.createHandleFromBinding", cb_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(ann_ty);
        let ann_fn = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(load_ty);
        let load_fn = m.function("dx.op.rawBufferLoad.f32", load_ty, Some(Attr::ReadOnly), false);
        let gid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(gid_ty);
        let gid_fn = m.function("dx.op.groupId.i32", gid_ty, Some(Attr::ReadNone), false);
        let arr = m.array(4, i32t);
        let lds = m.global("lds", arr, 3);

        let (zero, one, four, k11, k253, k94, k139, k216, k217) = (
            m.i32(0),
            m.i32(1),
            m.i32(4),
            m.i32(11),
            m.i32(u32::from(SLOT_SHIFTS)),
            m.i32(94),
            m.i32(139),
            m.i32(216),
            m.i32(217),
        );
        let (zero8, mask1, no, undef) = (m.i8(0), m.i8(1), m.bool(false), m.undef(i32t));
        let k31 = m.i32(31);
        let k2 = m.i32(2);
        let entry = m.call(b, gid_fn, vec![k94, zero]);
        let flag = m.bin(b, Bin::LShr, entry, k31);
        let in_heap = m.cmp(b, pred::NE, flag, zero);
        let offset = m.bin(b, Bin::Shl, entry, four);

        let bind = m.aggregate(bind_ty, &[k253, k253, one, zero8]);
        let h_raw = m.call(b, cb_fn, vec![k217, bind, k253, no]);
        let props = m.aggregate(props_ty, &[k11, zero]);
        let h = m.call(b, ann_fn, vec![k216, h_raw, props]);
        let byte = m.bin(b, Bin::Shl, entry, k2);
        let ret = m.call(b, load_fn, vec![k139, h, byte, undef, mask1, four]);
        let f = m.extract(b, ret, 0);
        let shift = m.cast(b, Cast::Bitcast, f, i32t);
        let chosen = m.select(b, in_heap, offset, shift);
        let p0 = m.element(b, lds, zero);
        m.store(b, p0, chosen);
        m.terminate(b, Term::Ret);

        let ctx = compute_ctx([64, 1, 1], Some(32), 32);
        assert!(m.pass_guard_in_heap_shifts(&ctx));
        assert!(
            matches!(m.blocks[b].term, Some(Term::CondBr(..))),
            "entry block split with wave-uniform CondBr"
        );
        let entry_loads = m.blocks[b]
            .body
            .iter()
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Call(f, _) if m.dx_name(f) == "rawBufferLoad.f32"))
            .count();
        assert_eq!(entry_loads, 0, "t253 load sunk out of the fast path");
        m.write();
    }

    #[test]
    fn d2_1_strips_uav_fence_on_barrier_before_exit_only_uav_store() {
        let (mut m, entry) = base_module();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let i8p = m.ptr(i8t);
        let voidt = m.void();
        let handle_ty = m.named_struct("dx.types.Handle", vec![i8p]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let bar_ty = m.func_ty(voidt, vec![i32t, i32t]);
        m.ptr(bar_ty);
        let bar_fn = m.function("dx.op.barrier", bar_ty, Some(Attr::NoDuplicate), false);
        let ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(ann_ty);
        let ann_fn = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let st_ty = m.func_ty(voidt, vec![i32t, handle_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(st_ty);
        let st_fn = m.function("dx.op.rawBufferStore.i32", st_ty, None, false);

        let arr = m.array(4, i32t);
        let lds = m.global("lds", arr, 3);
        let (zero, four, k11, k80, k140, k216) = (
            m.i32(0),
            m.i32(4),
            m.i32(11),
            m.i32(80),
            m.i32(140),
            m.i32(216),
        );
        let (k_uav_kind, mask1, undef_h, undef_i) = (
            m.i32(0x100b),
            m.i8(1),
            m.undef(handle_ty),
            m.undef(i32t),
        );
        let p0 = m.element(entry, lds, zero);
        m.store(entry, p0, zero);
        let bar = m.call(entry, bar_fn, vec![k80, k11]);
        let _ld = m.load(entry, p0);
        // Exit-only UAV store AFTER the barrier.
        let props = m.aggregate(props_ty, &[k_uav_kind, zero]);
        let h = m.call(entry, ann_fn, vec![k216, undef_h, props]);
        m.call(entry, st_fn, vec![k140, h, zero, undef_i, zero, undef_i, undef_i, undef_i, mask1, four]);
        m.terminate(entry, Term::Ret);

        let ctx = compute_ctx([256, 1, 1], Some(32), 32);
        assert!(m.pass_barrier(&ctx));
        let V::Inst(bi) = bar else { unreachable!() };
        assert_eq!(m.barrier_mode(bi), Some(BARRIER_SYNC | BARRIER_TGSM));
        m.write();
    }

    #[test]
    fn d2_4_merges_shifted_clamped_scalar_srv_loads() {
        let (mut m, b) = base_module();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let f32t = m.float();
        let i8p = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![i8p]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(ann_ty);
        let ann_fn = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(load_ty);
        let load_fn = m.function("dx.op.rawBufferLoad.f32", load_ty, Some(Attr::ReadOnly), false);
        let umin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        m.ptr(umin_ty);
        let umin_fn = m.function("dx.op.binary.i32", umin_ty, Some(Attr::ReadNone), false);
        let gid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(gid_ty);
        let gid_fn = m.function("dx.op.groupId.i32", gid_ty, Some(Attr::ReadNone), false);

        let (zero, one, four, eight, k11, k40, k94, k139, k216, clamp) = (
            m.i32(0),
            m.i32(1),
            m.i32(4),
            m.i32(8),
            m.i32(11),
            m.i32(40),
            m.i32(94),
            m.i32(139),
            m.i32(216),
            m.i32(0x7fff_ffc0),
        );
        let (mask1, undef_i, undef_h) = (m.i8(1), m.undef(i32t), m.undef(handle_ty));
        let props = m.aggregate(props_ty, &[k11, zero]);
        let h = m.call(b, ann_fn, vec![k216, undef_h, props]);
        let base = m.call(b, gid_fn, vec![k94, zero]);
        let shift = m.call(b, gid_fn, vec![k94, one]);
        let emit_shifted = |m: &mut Module, addr: V| {
            let sum = m.bin(b, Bin::Add, addr, shift);
            let ovf = m.cmp(b, pred::IULT, sum, shift);
            let grd = m.select(b, ovf, addr, sum);
            let clm = m.call(b, umin_fn, vec![k40, grd, clamp]);
            let r = m.call(b, load_fn, vec![k139, h, clm, undef_i, mask1, four]);
            m.extract(b, r, 0)
        };
        let a4 = m.bin(b, Bin::Add, base, four);
        let a8 = m.bin(b, Bin::Add, base, eight);
        let _x0 = emit_shifted(&mut m, base);
        let _x1 = emit_shifted(&mut m, a4);
        let _x2 = emit_shifted(&mut m, a8);
        m.terminate(b, Term::Ret);

        let ctx = compute_ctx([64, 1, 1], Some(32), 32);
        assert!(m.deschoist_merge_srv_loads(&ctx));
        let loads: Vec<u32> = m.blocks[b]
            .body
            .iter()
            .copied()
            .filter(|&i| matches!(m.insts[i as usize].op, Op::Call(f, _) if m.dx_name(f) == "rawBufferLoad.f32"))
            .collect();
        assert_eq!(loads.len(), 1, "three shifted scalar loads merged into one 3-wide load");
        if let Op::Call(_, args) = &m.insts[loads[0] as usize].op {
            assert_eq!(m.int_k(args[4]), Some((8, 7)));
        }
        m.write();
    }

    #[test]
    fn d2_4_c65b_merges_out_of_order_srv_loads_across_lds_store() {
        let (mut m, b) = base_module();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let f32t = m.float();
        let i8p = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![i8p]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(ann_ty);
        let ann_fn = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(load_ty);
        let load_fn = m.function("dx.op.rawBufferLoad.f32", load_ty, Some(Attr::ReadOnly), false);
        let lds_arr = m.array(64, f32t);
        let lds = m.global("lds", lds_arr, 3);

        let (zero, four, k11, k139, k216) = (m.i32(0), m.i32(4), m.i32(11), m.i32(139), m.i32(216));
        let (mask1, undef_i, undef_h) = (m.i8(1), m.undef(i32t), m.undef(handle_ty));
        let props = m.aggregate(props_ty, &[k11, zero]);
        let h = m.call(b, ann_fn, vec![k216, undef_h, props]);

        // Emit `off = 4` FIRST, then an LDS `Op::Store`, then `off = 0`.
        let r1 = m.call(b, load_fn, vec![k139, h, four, undef_i, mask1, four]);
        let x1 = m.extract(b, r1, 0);
        let slot = m.element(b, lds, zero);
        m.store(b, slot, x1);
        let r0 = m.call(b, load_fn, vec![k139, h, zero, undef_i, mask1, four]);
        let _x0 = m.extract(b, r0, 0);
        m.terminate(b, Term::Ret);

        let ctx = compute_ctx([64, 1, 1], Some(32), 32);
        assert!(m.deschoist_merge_srv_loads(&ctx));
        let loads: Vec<u32> = m.blocks[b]
            .body
            .iter()
            .copied()
            .filter(|&i| matches!(m.insts[i as usize].op, Op::Call(f, _) if m.dx_name(f) == "rawBufferLoad.f32"))
            .collect();
        assert_eq!(loads.len(), 1, "out-of-order loads across LDS store merged into one vec2 load");
        if let Op::Call(_, args) = &m.insts[loads[0] as usize].op {
            assert_eq!(m.int_k(args[4]), Some((8, 3)));
            assert_eq!(args[2], zero);
        }
        // Verify SSA dominance: wide load precedes `x1 = extract(wide_load, 1)`.
        let V::Inst(x1_i) = x1 else { unreachable!() };
        let load_pos = m.blocks[b].body.iter().position(|&i| i == loads[0]).unwrap();
        let x1_pos = m.blocks[b].body.iter().position(|&i| i == x1_i).unwrap();
        assert!(load_pos < x1_pos, "hoisted wide load must dominate its earlier extract");
        assert!(matches!(m.insts[x1_i as usize].op, Op::Extract(V::Inst(src), 1) if src == loads[0]));
        m.write();
    }
}

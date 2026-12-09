//! Provably bounded single-latch natural loop guard elimination (BOUNDED_LOOPS).
//! Ported from Native-Runtime-AMD (xlate/src/emit/bitcode/opt.rs).

use std::collections::HashMap;
use super::*;

struct BoundedLoop {
    header: usize,
    latches: Vec<usize>,
    in_loop: Vec<bool>,
    #[allow(dead_code)]
    size: usize,
}

#[derive(Clone, Copy)]
enum VerifiedLatchGuard {
    Masked {
        latch: usize,
        real_cond: V,
        stay_true: bool,
        exit: usize,
        limit: u32,
    },
    Direct {
        latch: usize,
        abort: usize,
        limit: u32,
    },
}

impl VerifiedLatchGuard {
    fn limit(self) -> u32 {
        match self {
            Self::Masked { limit, .. } | Self::Direct { limit, .. } => limit,
        }
    }
}

/// How `prove_single_latch_bound` inspects a loop latch's own terminator.
#[derive(Clone, Copy)]
enum LatchCond {
    /// Inspect `self.blocks[latch].term` as-is.
    #[allow(dead_code)]
    UseBlockTerm,
    /// Inspect the unmasked real exit condition extracted from `VerifiedLatchGuard::Masked`.
    Override(V, bool),
    /// Skip the latch's own terminator (used by `VerifiedLatchGuard::Direct`, whose `CondBr` is
    /// the synthetic `LOOP_LIMIT` guard being evaluated for removal).
    Skip,
}

fn invert_int_pred(p: u8) -> Option<u8> {
    Some(match p {
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IULT => pred::IUGE,
        pred::IUGE => pred::IULT,
        pred::IULE => pred::IUGT,
        pred::IUGT => pred::IULE,
        pred::SLT => pred::SGE,
        pred::SGE => pred::SLT,
        pred::SLE => pred::SGT,
        pred::SGT => pred::SLE,
        _ => return None,
    })
}

fn swap_int_pred(p: u8) -> Option<u8> {
    Some(match p {
        pred::EQ => pred::EQ,
        pred::NE => pred::NE,
        pred::IULT => pred::IUGT,
        pred::IUGT => pred::IULT,
        pred::IULE => pred::IUGE,
        pred::IUGE => pred::IULE,
        pred::SLT => pred::SGT,
        pred::SGT => pred::SLT,
        pred::SLE => pred::SGE,
        pred::SGE => pred::SLE,
        _ => return None,
    })
}

fn eval_i32_cmp(p: u8, lhs: u32, rhs: u32) -> bool {
    match p {
        pred::EQ => lhs == rhs,
        pred::NE => lhs != rhs,
        pred::IULT => lhs < rhs,
        pred::IULE => lhs <= rhs,
        pred::IUGT => lhs > rhs,
        pred::IUGE => lhs >= rhs,
        pred::SLT => (lhs as i32) < (rhs as i32),
        pred::SLE => (lhs as i32) <= (rhs as i32),
        pred::SGT => (lhs as i32) > (rhs as i32),
        pred::SGE => (lhs as i32) >= (rhs as i32),
        _ => true,
    }
}

fn invert_float_pred(p: u8) -> Option<u8> {
    Some(match p {
        pred::FALSE => pred::TRUE,
        pred::TRUE => pred::FALSE,
        pred::OEQ => pred::UNE,
        pred::UNE => pred::OEQ,
        pred::OGT => pred::ULE,
        pred::ULE => pred::OGT,
        pred::OGE => pred::ULT,
        pred::ULT => pred::OGE,
        pred::OLT => pred::UGE,
        pred::UGE => pred::OLT,
        pred::OLE => pred::UGT,
        pred::UGT => pred::OLE,
        pred::ONE => pred::UEQ,
        pred::UEQ => pred::ONE,
        pred::ORD => pred::UNO,
        pred::UNO => pred::ORD,
        _ => return None,
    })
}

fn swap_float_pred(p: u8) -> Option<u8> {
    Some(match p {
        pred::FALSE => pred::FALSE,
        pred::TRUE => pred::TRUE,
        pred::OEQ => pred::OEQ,
        pred::ONE => pred::ONE,
        pred::ORD => pred::ORD,
        pred::UNO => pred::UNO,
        pred::UEQ => pred::UEQ,
        pred::UNE => pred::UNE,
        pred::OGT => pred::OLT,
        pred::OLT => pred::OGT,
        pred::OGE => pred::OLE,
        pred::OLE => pred::OGE,
        pred::UGT => pred::ULT,
        pred::ULT => pred::UGT,
        pred::UGE => pred::ULE,
        pred::ULE => pred::UGE,
        _ => return None,
    })
}

fn is_normal_or_zero_f32(x: f32) -> bool {
    x.is_finite() && (x == 0.0 || x.abs() >= f32::MIN_POSITIVE)
}

fn eval_f32_cmp_finite(p: u8, lhs: f32, rhs: f32) -> bool {
    match p {
        pred::FALSE | pred::UNO => false,
        pred::TRUE | pred::ORD => true,
        pred::OEQ | pred::UEQ => lhs == rhs,
        pred::ONE | pred::UNE => lhs != rhs,
        pred::OGT | pred::UGT => lhs > rhs,
        pred::OGE | pred::UGE => lhs >= rhs,
        pred::OLT | pred::ULT => lhs < rhs,
        pred::OLE | pred::ULE => lhs <= rhs,
        _ => true,
    }
}

impl Module {
    /// Returns true iff removing all dominator back edges `(u -> v)` (`dominates(idom, v, u)`)
    /// leaves an acyclic graph (Hecht–Ullman reducibility criterion).
    fn is_reducible_cfg(&self, tree: &Tree) -> bool {
        let n = self.blocks.len();
        let mut color = vec![0u8; n]; // 0 = unvisited, 1 = on stack, 2 = done
        let mut stack: Vec<(usize, usize)> = Vec::new();
        for &start in &tree.order {
            if color[start] != 0 {
                continue;
            }
            color[start] = 1;
            stack.push((start, 0));
            while let Some((b, idx)) = stack.last_mut() {
                let u = *b;
                let succs = successors(self.blocks[u].term);
                if *idx < succs.len() {
                    let v = succs[*idx];
                    *idx += 1;
                    if dominates(&tree.idom, v, u) {
                        continue; // natural-loop back edge
                    }
                    match color[v] {
                        0 => {
                            color[v] = 1;
                            stack.push((v, 0));
                        }
                        1 => return false, // non-back-edge cycle => irreducible CFG
                        _ => {}
                    }
                } else {
                    color[u] = 2;
                    stack.pop();
                }
            }
        }
        true
    }

    fn build_def_block(&self) -> Vec<usize> {
        let mut def_block = vec![usize::MAX; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &id in blk.phis.iter().chain(&blk.body) {
                def_block[id as usize] = b;
            }
        }
        def_block
    }

    fn collect_natural_loops(&self, tree: &Tree) -> Vec<BoundedLoop> {
        let mut latches_by_header: HashMap<usize, Vec<usize>> = HashMap::new();
        for &b in &tree.order {
            for &s in successors(self.blocks[b].term).iter() {
                if dominates(&tree.idom, s, b) {
                    let v = latches_by_header.entry(s).or_default();
                    if !v.contains(&b) {
                        v.push(b);
                    }
                }
            }
        }
        let n_blocks = self.blocks.len();
        let mut loops: Vec<BoundedLoop> = Vec::with_capacity(latches_by_header.len());
        let mut headers: Vec<usize> = latches_by_header.keys().copied().collect();
        headers.sort_unstable();
        for header in headers {
            let latches = latches_by_header.remove(&header).unwrap();
            let mut in_loop = vec![false; n_blocks];
            in_loop[header] = true;
            let mut work = Vec::new();
            for &latch in &latches {
                if !in_loop[latch] {
                    in_loop[latch] = true;
                    work.push(latch);
                }
            }
            while let Some(b) = work.pop() {
                for &p in &tree.preds[b] {
                    if !in_loop[p] {
                        in_loop[p] = true;
                        work.push(p);
                    }
                }
            }
            let size = in_loop.iter().filter(|&&x| x).count();
            loops.push(BoundedLoop { header, latches, in_loop, size });
        }
        loops
    }

    /// Verifies directly in the live DXIL `Module` that `lp` has a `Tag::Counter` phi initialized
    /// to `0` on every entry edge, incremented by `+1` in every latch, and checked (`next <u limit`)
    /// on every back edge into `lp.header`. Returns the verified per-latch guards and max `limit`.
    fn verify_tag_counter_guard(
        &self,
        lp: &BoundedLoop,
        reached: &[bool],
        tree: &Tree,
        def_block: &[usize],
    ) -> Option<(u32, Vec<VerifiedLatchGuard>, Vec<u32>)> {
        let header = lp.header;
        for &phi_id in &self.blocks[header].phis {
            if self.int_bits(self.insts[phi_id as usize].ty) != Some(32) {
                continue;
            }
            let Op::Phi(incoming) = &self.insts[phi_id as usize].op else {
                continue;
            };
            let mut latch_next: HashMap<usize, u32> = HashMap::new();
            let mut ok_phi = true;
            for &(val, pred) in incoming {
                if !reached[pred] {
                    continue;
                }
                if lp.in_loop[pred] {
                    if !lp.latches.contains(&pred) {
                        ok_phi = false;
                        break;
                    }
                    let V::Inst(next_id) = val else {
                        ok_phi = false;
                        break;
                    };
                    let nb = def_block[next_id as usize];
                    if nb == usize::MAX || !lp.in_loop[nb] || !dominates(&tree.idom, nb, pred) {
                        ok_phi = false;
                        break;
                    }
                    let is_inc = match self.insts[next_id as usize].op {
                        Op::Bin(Bin::Add, a, b, _) => {
                            (a == V::Inst(phi_id) && self.int_k(b) == Some((32, 1)))
                                || (b == V::Inst(phi_id) && self.int_k(a) == Some((32, 1)))
                        }
                        _ => false,
                    };
                    if !is_inc || latch_next.insert(pred, next_id).is_some() {
                        ok_phi = false;
                        break;
                    }
                } else if self.int_k(val) != Some((32, 0)) {
                    ok_phi = false;
                    break;
                }
            }
            if !ok_phi || latch_next.len() != lp.latches.len() {
                continue;
            }
            let mut guards = Vec::with_capacity(lp.latches.len());
            let mut tag_ids = vec![phi_id];
            let mut max_limit = 0u32;
            let mut all_guarded = true;
            for &latch in &lp.latches {
                let next_id = latch_next[&latch];
                tag_ids.push(next_id);
                let Some(Term::CondBr(br_cond, t, f)) = self.blocks[latch].term else {
                    all_guarded = false;
                    break;
                };
                if t == f || (t == header) == (f == header) {
                    all_guarded = false;
                    break;
                }
                let stay_true = t == header;
                let other_succ = if stay_true { f } else { t };
                if lp.in_loop[other_succ] {
                    all_guarded = false;
                    break;
                }
                let match_cmp = |v: V| -> Option<(u32, u32)> {
                    let V::Inst(cid) = v else { return None };
                    if !self.loop_limit_guards.contains(&cid) {
                        return None;
                    }
                    let Op::Cmp(p, a, b) = self.insts[cid as usize].op else {
                        return None;
                    };
                    let lim = if stay_true {
                        if p == pred::IULT && a == V::Inst(next_id) {
                            self.int_k(b).and_then(|(bits, k)| (bits == 32).then_some(k as u32))
                        } else if p == pred::IUGT && b == V::Inst(next_id) {
                            self.int_k(a).and_then(|(bits, k)| (bits == 32).then_some(k as u32))
                        } else {
                            None
                        }
                    } else if p == pred::IUGE && a == V::Inst(next_id) {
                        self.int_k(b).and_then(|(bits, k)| (bits == 32).then_some(k as u32))
                    } else if p == pred::IULE && b == V::Inst(next_id) {
                        self.int_k(a).and_then(|(bits, k)| (bits == 32).then_some(k as u32))
                    } else {
                        None
                    };
                    lim.filter(|&k| k > 0).map(|k| (k, cid))
                };
                let parsed = if let Some((lim, cid)) = match_cmp(br_cond) {
                    tag_ids.push(cid);
                    Some(VerifiedLatchGuard::Direct {
                        latch,
                        abort: other_succ,
                        limit: lim,
                    })
                } else if let V::Inst(comb_id) = br_cond {
                    match self.insts[comb_id as usize].op {
                        Op::Bin(Bin::And, a, b, _) if stay_true => match_cmp(b)
                            .map(|(lim, cid)| (a, lim, cid))
                            .or_else(|| match_cmp(a).map(|(lim, cid)| (b, lim, cid)))
                            .map(|(real_cond, lim, cid)| {
                                tag_ids.push(cid);
                                VerifiedLatchGuard::Masked {
                                    latch,
                                    real_cond,
                                    stay_true: true,
                                    exit: other_succ,
                                    limit: lim,
                                }
                            }),
                        Op::Bin(Bin::Or, a, b, _) if !stay_true => match_cmp(b)
                            .map(|(lim, cid)| (a, lim, cid))
                            .or_else(|| match_cmp(a).map(|(lim, cid)| (b, lim, cid)))
                            .map(|(real_cond, lim, cid)| {
                                tag_ids.push(cid);
                                VerifiedLatchGuard::Masked {
                                    latch,
                                    real_cond,
                                    stay_true: false,
                                    exit: other_succ,
                                    limit: lim,
                                }
                            }),
                        _ => None,
                    }
                } else {
                    None
                };
                let Some(g) = parsed else {
                    all_guarded = false;
                    break;
                };
                max_limit = max_limit.max(g.limit());
                guards.push(g);
            }
            if all_guarded && max_limit > 0 {
                return Some((max_limit, guards, tag_ids));
            }
        }
        None
    }

    /// True if `v` is loop-invariant with respect to natural loop `lp` (either a constant/global
    /// or defined in a block outside `lp` that dominates `lp.header`).
    fn is_loop_invariant(&self, v: V, lp: &BoundedLoop, tree: &Tree, def_block: &[usize]) -> bool {
        match v {
            V::Const(_) | V::Global(_) | V::Func(_) => true,
            V::Inst(id) => {
                let db = def_block[id as usize];
                db != usize::MAX && !lp.in_loop[db] && dominates(&tree.idom, db, lp.header)
            }
        }
    }

    /// Checks whether `v_next` is a monotone 32-bit bitmask-draining update of `phi` that maps
    /// `0 -> 0` and strictly reduces the mask on every non-zero value. Returns the maximum number
    /// of iterations before reaching `0` (always `<= 32`).
    fn bitmask_drain_max_iters(&self, v_next: V, phi: V, allow_firstbitlow: bool) -> Option<u32> {
        let V::Inst(nid) = v_next else { return None };
        match self.insts[nid as usize].op {
            // m & (m - 1) or m & (m + -1) (Brian Kernighan bit-clear): <= 32 iterations.
            Op::Bin(Bin::And, a, b, _) => {
                let check_pair = |x: V, y: V| -> Option<u32> {
                    if x != phi {
                        return None;
                    }
                    let V::Inst(yid) = y else { return None };
                    match self.insts[yid as usize].op {
                        Op::Bin(Bin::Sub, p, one, _)
                            if p == phi && self.int_k(one) == Some((32, 1)) =>
                        {
                            Some(32)
                        }
                        Op::Bin(Bin::Add, p, neg1, _)
                            if (p == phi && self.int_k(neg1) == Some((32, 0xFFFF_FFFF)))
                                || (neg1 == phi && self.int_k(p) == Some((32, 0xFFFF_FFFF))) =>
                        {
                            Some(32)
                        }
                        // m & ~(1 << firstbitlow(m)): maps 0 -> 0 and clears lowest set bit.
                        // Disallowed under `waveAnyTrue` because `firstbitlow(0) == -1` makes
                        // `1 << -1` poison when a finished lane keeps iterating with the wave.
                        Op::Bin(Bin::Xor, p, all1, _) if allow_firstbitlow => {
                            let bit = if self.int_k(all1) == Some((32, 0xFFFF_FFFF)) {
                                p
                            } else if self.int_k(p) == Some((32, 0xFFFF_FFFF)) {
                                all1
                            } else {
                                return None;
                            };
                            let V::Inst(sh_id) = bit else { return None };
                            let Op::Bin(Bin::Shl, one, idx, _) = self.insts[sh_id as usize].op else {
                                return None;
                            };
                            if self.int_k(one) != Some((32, 1)) {
                                return None;
                            }
                            let V::Inst(fb_id) = idx else { return None };
                            let Op::Call(f, ref args) = self.insts[fb_id as usize].op else {
                                return None;
                            };
                            if self.funcs[f as usize].name == "dx.op.unaryBits.i32"
                                && args.len() == 2
                                && self.int_k(args[0]) == Some((32, 32))
                                && args[1] == phi
                            {
                                Some(32)
                            } else {
                                None
                            }
                        }
                        _ => None,
                    }
                };
                check_pair(a, b).or_else(|| check_pair(b, a))
            }
            // Logical shift by constant 1..=31: zero-fills and terminates in <= ceil(32 / s).
            Op::Bin(Bin::LShr | Bin::Shl, x, sh, _) if x == phi => {
                let (32, s) = self.int_k(sh)? else { return None };
                let s = s as u32;
                (1..=31).contains(&s).then(|| 32u32.div_ceil(s))
            }
            _ => None,
        }
    }

    /// Attempts to match `v` as either a header `i32` `Phi` or its unconditional back-edge update
    /// from `latch` (`(phi_id, back_edge_val, is_post_step)`).
    fn match_header_phi_i32(
        &self,
        v: V,
        lp: &BoundedLoop,
        latch: usize,
        reached: &[bool],
    ) -> Option<(u32, V, bool)> {
        let V::Inst(vid) = v else { return None };
        if self.int_bits(self.insts[vid as usize].ty) != Some(32) {
            return None;
        }
        // Direct hit: `v` is a `Phi` in `lp.header`.
        for &pid in &self.blocks[lp.header].phis {
            let Op::Phi(incoming) = &self.insts[pid as usize].op else {
                continue;
            };
            if self.int_bits(self.insts[pid as usize].ty) != Some(32) {
                continue;
            }
            let mut back_val = None;
            let mut bad = false;
            for &(iv, pred) in incoming {
                if !reached[pred] {
                    continue;
                }
                if lp.in_loop[pred] {
                    if pred != latch || back_val.replace(iv).is_some() {
                        bad = true;
                        break;
                    }
                }
            }
            if bad {
                continue;
            }
            let Some(bv) = back_val else { continue };
            if vid == pid {
                return Some((pid, bv, false));
            }
            if bv == v {
                return Some((pid, bv, true));
            }
        }
        None
    }

    fn is_undef_val(&self, v: V) -> bool {
        matches!(v, V::Const(i) if matches!(self.consts[i as usize].1, Const::Undef))
    }

    /// Proves an exact upper bound `< limit_cap` on back edges taken while `lhs <p> rhs` holds.
    /// When `under_wave_any` is true, the condition is wrapped in `dx.op.waveAnyTrue`, so the
    /// bound must guarantee that every lane is simultaneously false at iteration `max_be + 1`
    /// (preventing a lane that already crossed its exit from wrapping back to true while other
    /// lanes keep the wave in the loop, and forbidding `WaveReadLaneFirst` waterfalls).
    fn prove_cmp_bound(
        &self,
        lp: &BoundedLoop,
        latch: usize,
        reached: &[bool],
        tree: &Tree,
        def_block: &[usize],
        raw_pred: u8,
        raw_lhs: V,
        raw_rhs: V,
        stay_on_true: bool,
        limit_cap: u32,
        under_wave_any: bool,
    ) -> Option<u32> {
        let p = if stay_on_true {
            raw_pred
        } else {
            invert_int_pred(raw_pred)?
        };
        let p_swapped = swap_int_pred(p)?;
        for (pred_cur, lhs, rhs) in [(p, raw_lhs, raw_rhs), (p_swapped, raw_rhs, raw_lhs)] {
            // Family 4: Non-pixel convergent waterfall loop (`WaveReadLaneFirst(x) == x` exits).
            // Pixel shaders are excluded (`!self.pixel`) because helper lanes are not covered by
            // host `WaveReadLaneFirst`. `WaveAnyTrue(WaveReadLaneFirst(x) != x)` is also excluded
            // (`!under_wave_any`) because any disagreeing lane keeps the lowest lane in the loop,
            // preventing progress and causing an infinite loop on divergent waves.
            if !self.pixel
                && !under_wave_any
                && pred_cur == pred::NE
                && !self.is_undef_val(rhs)
                && self.is_loop_invariant(rhs, lp, tree, def_block)
                && let V::Inst(wid) = lhs
                && def_block[wid as usize] == lp.header
                && let Op::Call(f, ref args) = self.insts[wid as usize].op
                && self.funcs[f as usize].name == "dx.op.waveReadLaneFirst.i32"
                && args.len() == 2
                && self.int_k(args[0]) == Some((32, 118))
                && args[1] == rhs
                && 127 < limit_cap
            {
                return Some(127);
            }

            // Family 5: Unsigned ceil-halving loop (`next_n = n - (n >> 1)` while `(n >> 1) != 0`,
            // `n >u 1`, or `n >=u 2`, as emitted by `rt_entry`'s binary search). For any u32 `n`,
            // `ceil(n/2)` reaches `<= 1` in at most 32 back edges (`u32::MAX -> 2^31 -> ... -> 1`),
            // and `0`/`1` are absorbing fixed points (`0 - 0 = 0`, `1 - 0 = 1`), so this bound is
            // also sound under `waveAnyTrue`.
            if true {
                let halving_candidate = if self.int_k(rhs) == Some((32, 0))
                    && matches!(pred_cur, pred::NE | pred::IUGT)
                    && let V::Inst(lid) = lhs
                    && let Op::Bin(Bin::LShr, inner, sh, _) = self.insts[lid as usize].op
                    && self.int_k(sh) == Some((32, 1))
                {
                    Some((inner, Some(lhs)))
                } else if (pred_cur == pred::IUGT && self.int_k(rhs) == Some((32, 1)))
                    || (pred_cur == pred::IUGE && self.int_k(rhs) == Some((32, 2)))
                {
                    Some((lhs, None))
                } else {
                    None
                };
                if let Some((cand_v, half_opt)) = halving_candidate
                    && let Some((phi_id, back_val, is_post_step)) =
                        self.match_header_phi_i32(cand_v, lp, latch, reached)
                    && let V::Inst(bid) = back_val
                    && let Op::Bin(Bin::Sub, a, b, _) = self.insts[bid as usize].op
                    && a == V::Inst(phi_id)
                    && (half_opt == Some(b)
                        || matches!(
                            b,
                            V::Inst(sid)
                                if matches!(
                                    self.insts[sid as usize].op,
                                    Op::Bin(Bin::LShr, x, sh, _)
                                        if x == V::Inst(phi_id) && self.int_k(sh) == Some((32, 1))
                                )
                        ))
                {
                    let max_be = if is_post_step { 31u32 } else { 32u32 };
                    if max_be < limit_cap {
                        return Some(max_be);
                    }
                }
            }

            let Some((phi_id, back_val, is_post_step)) =
                self.match_header_phi_i32(lhs, lp, latch, reached)
            else {
                continue;
            };
            let phi_v = V::Inst(phi_id);

            // Family 2: Monotone 32-bit bitmask-draining loop (`m != 0` or `m >u 0`).
            // `0` is an absorbing fixed point for `m & (m - 1)` and constant shifts `1..=31`,
            // so once any lane reaches 0 it stays 0 under `waveAnyTrue`.
            if self.int_k(rhs) == Some((32, 0))
                && matches!(pred_cur, pred::NE | pred::IUGT)
                && let Some(max_iters) =
                    self.bitmask_drain_max_iters(back_val, phi_v, !under_wave_any)
            {
                let max_be = if is_post_step {
                    max_iters.saturating_sub(1)
                } else {
                    max_iters
                };
                if max_be < limit_cap {
                    return Some(max_be);
                }
            }

            // Family 1: Affine i32 induction variable (`back_val = phi + step` or `phi - step`).
            let step: i32 = match back_val {
                V::Inst(bid) => match self.insts[bid as usize].op {
                    Op::Bin(Bin::Add, a, b, _) => {
                        if a == phi_v {
                            match self.int_k(b) {
                                Some((32, k)) => k as u32 as i32,
                                _ => continue,
                            }
                        } else if b == phi_v {
                            match self.int_k(a) {
                                Some((32, k)) => k as u32 as i32,
                                _ => continue,
                            }
                        } else {
                            continue;
                        }
                    }
                    Op::Bin(Bin::Sub, a, b, _) if a == phi_v => match self.int_k(b) {
                        Some((32, k)) => (0u32.wrapping_sub(k as u32)) as i32,
                        _ => continue,
                    },
                    _ => continue,
                },
                _ => continue,
            };
            if step == 0 || !self.is_loop_invariant(rhs, lp, tree, def_block) {
                continue;
            }
            let Op::Phi(incoming) = &self.insts[phi_id as usize].op else {
                continue;
            };
            let mut init_vals: Vec<V> = Vec::new();
            for &(iv, pred) in incoming {
                if reached[pred] && !lp.in_loop[pred] {
                    init_vals.push(iv);
                }
            }
            if init_vals.is_empty() {
                continue;
            }
            let const_inits: Option<Vec<u32>> = init_vals
                .iter()
                .map(|&iv| self.int_k(iv).and_then(|(bits, k)| (bits == 32).then_some(k as u32)))
                .collect();

            // Subcase 1A: Constant initial values + constant bound -> exact 32-bit simulation.
            if let (Some(inits), Some((32, rhs_k))) = (&const_inits, self.int_k(rhs)) {
                let bound = rhs_k as u32;
                let cap = limit_cap.min(4096);
                let step_u = step as u32;
                if under_wave_any {
                    // Under `waveAnyTrue`, all lanes step together until there is a step `k`
                    // where every possible initial value simultaneously evaluates to false.
                    for k in 1..=cap {
                        let steps = if is_post_step { k } else { k - 1 };
                        let delta = step_u.wrapping_mul(steps);
                        if inits
                            .iter()
                            .all(|&init| !eval_i32_cmp(pred_cur, init.wrapping_add(delta), bound))
                        {
                            let max_be = k - 1;
                            if max_be < limit_cap {
                                return Some(max_be);
                            }
                            break;
                        }
                    }
                } else {
                    let mut max_be = 0u32;
                    let mut all_ok = true;
                    for &init in inits {
                        let mut found = None;
                        for k in 1..=cap {
                            let steps = if is_post_step { k } else { k - 1 };
                            let v_k = init.wrapping_add(step_u.wrapping_mul(steps));
                            if !eval_i32_cmp(pred_cur, v_k, bound) {
                                found = Some(k - 1);
                                break;
                            }
                        }
                        if let Some(be) = found {
                            max_be = max_be.max(be);
                        } else {
                            all_ok = false;
                            break;
                        }
                    }
                    if all_ok && max_be < limit_cap {
                        return Some(max_be);
                    }
                }
            }

            // Subcase 1B: Constant initial values + loop-invariant bounded upper limit.
            if let Some(inits) = &const_inits {
                if step > 0 && matches!(pred_cur, pred::IULT | pred::IULE) {
                    let (_, u_hi) = self.unsigned_range_i32(rhs, 6);
                    if u_hi < u32::MAX {
                        let su = step as u32;
                        let mut max_be = 0u32;
                        let mut all_ok = true;
                        for &init in inits {
                            let Some(v1) = (if is_post_step { init.checked_add(su) } else { Some(init) })
                            else {
                                all_ok = false;
                                break;
                            };
                            let be = if (pred_cur == pred::IULT && v1 >= u_hi)
                                || (pred_cur == pred::IULE && v1 > u_hi)
                            {
                                0
                            } else {
                                let span = if pred_cur == pred::IULT {
                                    u64::from(u_hi - v1)
                                } else {
                                    u64::from(u_hi - v1) + 1
                                };
                                let needed = span.div_ceil(u64::from(su));
                                // Guarantee no u32 wrap before `v` strictly passes `u_hi`.
                                if u64::from(v1).saturating_add(needed.saturating_mul(u64::from(su)))
                                    > u64::from(u32::MAX)
                                {
                                    all_ok = false;
                                    break;
                                }
                                let Ok(b) = u32::try_from(needed) else {
                                    all_ok = false;
                                    break;
                                };
                                b
                            };
                            max_be = max_be.max(be);
                        }
                        if all_ok && under_wave_any {
                            // Under `waveAnyTrue`, no init may wrap around `u32::MAX` while other
                            // lanes continue up to `max_be` back edges.
                            let total_step = u64::from(max_be).saturating_mul(u64::from(su));
                            all_ok = inits.iter().all(|&init| {
                                let v1 = if is_post_step {
                                    u64::from(init) + u64::from(su)
                                } else {
                                    u64::from(init)
                                };
                                v1.saturating_add(total_step) <= u64::from(u32::MAX)
                            });
                        }
                        if all_ok && max_be < limit_cap {
                            return Some(max_be);
                        }
                    }
                } else if step > 0 && matches!(pred_cur, pred::SLT | pred::SLE) {
                    let (_, s_hi) = self.signed_range_i32(rhs, 6);
                    if s_hi < i32::MAX {
                        let mut max_be = 0u32;
                        let mut all_ok = true;
                        for &init in inits {
                            let v1 = i64::from(init as i32)
                                + if is_post_step { i64::from(step) } else { 0 };
                            if v1 > i64::from(i32::MAX) {
                                all_ok = false;
                                break;
                            }
                            let hi64 = i64::from(s_hi);
                            let be = if (pred_cur == pred::SLT && v1 >= hi64)
                                || (pred_cur == pred::SLE && v1 > hi64)
                            {
                                0
                            } else {
                                let span = (hi64 - v1) as u64 + u64::from(pred_cur == pred::SLE);
                                let needed = span.div_ceil(step as u64);
                                if v1.saturating_add((needed as i64).saturating_mul(i64::from(step)))
                                    > i64::from(i32::MAX)
                                {
                                    all_ok = false;
                                    break;
                                }
                                let Ok(b) = u32::try_from(needed) else {
                                    all_ok = false;
                                    break;
                                };
                                b
                            };
                            max_be = max_be.max(be);
                        }
                        if all_ok && under_wave_any {
                            let total_step = i64::from(max_be).saturating_mul(i64::from(step));
                            all_ok = inits.iter().all(|&init| {
                                let v1 = i64::from(init as i32)
                                    + if is_post_step { i64::from(step) } else { 0 };
                                v1.saturating_add(total_step) <= i64::from(i32::MAX)
                            });
                        }
                        if all_ok && max_be < limit_cap {
                            return Some(max_be);
                        }
                    }
                }
            }

            // Subcase 1C: Dynamic bounded loop-invariant countdown (`step < 0`, `rhs == 0`).
            if step < 0
                && self.int_k(rhs) == Some((32, 0))
                && init_vals
                    .iter()
                    .all(|&iv| self.is_loop_invariant(iv, lp, tree, def_block))
            {
                let sd = step.unsigned_abs();
                let mut u_lo = u32::MAX;
                let mut u_hi = 0u32;
                for &iv in &init_vals {
                    let (lo, hi) = self.unsigned_range_i32(iv, 6);
                    u_lo = u_lo.min(lo);
                    u_hi = u_hi.max(hi);
                }
                let half_i32 = (i32::MAX as u32) / 2;
                let wave_no_underflow = |be: u32| -> bool {
                    !under_wave_any
                        || u64::from(be)
                            .saturating_add(u64::from(is_post_step))
                            .saturating_mul(u64::from(sd))
                            <= u64::from(i32::MAX as u32)
                };
                let proven = if pred_cur == pred::SGT && u_hi <= half_i32 && sd <= half_i32 {
                    let be = if is_post_step {
                        if u_hi == 0 { 0 } else { (u_hi - 1) / sd }
                    } else {
                        u_hi.div_ceil(sd)
                    };
                    wave_no_underflow(be).then_some(be)
                } else if pred_cur == pred::SGE && u_hi <= half_i32 && sd <= half_i32 {
                    let be = if is_post_step {
                        u_hi / sd
                    } else {
                        (u_hi / sd).saturating_add(1)
                    };
                    wave_no_underflow(be).then_some(be)
                } else if !under_wave_any && pred_cur == pred::NE && sd == 1 && u_lo >= 1 && u_hi < u32::MAX {
                    // Strictly positive init (`u_lo >= 1`) guarantees `init - 1` cannot wrap at 0.
                    // Disallowed under `waveAnyTrue` because a lane that finishes early wraps
                    // `0 -> -1 != 0` while another lane with a larger init keeps the wave looping.
                    let be = if is_post_step { u_hi - 1 } else { u_hi };
                    Some(be)
                } else {
                    None
                };
                if let Some(be) = proven
                    && be < limit_cap
                {
                    return Some(be);
                }
            }
        }
        None
    }

    fn prove_cond_bound(
        &self,
        lp: &BoundedLoop,
        latch: usize,
        reached: &[bool],
        tree: &Tree,
        def_block: &[usize],
        cond: V,
        stay_on_true: bool,
        limit_cap: u32,
        depth: u32,
        allow_loop_limit_guards: bool,
        under_wave_any: bool,
    ) -> Option<u32> {
        if depth == 0 {
            return None;
        }
        if let Some((1, k)) = self.int_k(cond) {
            return ((k != 0) != stay_on_true).then_some(0);
        }
        let V::Inst(cid) = cond else { return None };
        // Never allow a synthetic `LOOP_LIMIT` compare to prove a bound while deciding whether
        // to strip `LOOP_LIMIT` guards (defense-in-depth against self-proving deletion).
        if !allow_loop_limit_guards && self.loop_limit_guards.contains(&cid) {
            return None;
        }
        match &self.insts[cid as usize].op {
            Op::Bin(Bin::And, a, b, _) if stay_on_true => {
                let ba = self.prove_cond_bound(
                    lp,
                    latch,
                    reached,
                    tree,
                    def_block,
                    *a,
                    true,
                    limit_cap,
                    depth - 1,
                    allow_loop_limit_guards,
                    under_wave_any,
                );
                let bb = self.prove_cond_bound(
                    lp,
                    latch,
                    reached,
                    tree,
                    def_block,
                    *b,
                    true,
                    limit_cap,
                    depth - 1,
                    allow_loop_limit_guards,
                    under_wave_any,
                );
                match (ba, bb) {
                    (Some(x), Some(y)) => Some(x.min(y)),
                    (x, y) => x.or(y),
                }
            }
            Op::Bin(Bin::Or, a, b, _) if !stay_on_true => {
                let ba = self.prove_cond_bound(
                    lp,
                    latch,
                    reached,
                    tree,
                    def_block,
                    *a,
                    false,
                    limit_cap,
                    depth - 1,
                    allow_loop_limit_guards,
                    under_wave_any,
                );
                let bb = self.prove_cond_bound(
                    lp,
                    latch,
                    reached,
                    tree,
                    def_block,
                    *b,
                    false,
                    limit_cap,
                    depth - 1,
                    allow_loop_limit_guards,
                    under_wave_any,
                );
                match (ba, bb) {
                    (Some(x), Some(y)) => Some(x.min(y)),
                    (x, y) => x.or(y),
                }
            }
            Op::Bin(Bin::Xor, a, b, _) => {
                if self.int_k(*b) == Some((1, 1)) {
                    self.prove_cond_bound(
                        lp,
                        latch,
                        reached,
                        tree,
                        def_block,
                        *a,
                        !stay_on_true,
                        limit_cap,
                        depth - 1,
                        allow_loop_limit_guards,
                        under_wave_any,
                    )
                } else if self.int_k(*a) == Some((1, 1)) {
                    self.prove_cond_bound(
                        lp,
                        latch,
                        reached,
                        tree,
                        def_block,
                        *b,
                        !stay_on_true,
                        limit_cap,
                        depth - 1,
                        allow_loop_limit_guards,
                        under_wave_any,
                    )
                } else {
                    None
                }
            }
            Op::Call(f, args)
                if stay_on_true
                    && self.funcs[*f as usize].name == "dx.op.waveAnyTrue"
                    && args.len() == 2 =>
            {
                self.prove_cond_bound(
                    lp,
                    latch,
                    reached,
                    tree,
                    def_block,
                    args[1],
                    true,
                    limit_cap,
                    depth - 1,
                    allow_loop_limit_guards,
                    true,
                )
            }
            Op::Cmp(p, lhs, rhs) if self.int_bits(self.type_of(*lhs)) == Some(32) => self
                .prove_cmp_bound(
                    lp,
                    latch,
                    reached,
                    tree,
                    def_block,
                    *p,
                    *lhs,
                    *rhs,
                    stay_on_true,
                    limit_cap,
                    under_wave_any,
                ),
            Op::Cmp(p, lhs, rhs) if self.types[self.type_of(*lhs).0 as usize] == TypeDef::Float => self
                .prove_fcmp_bound(
                    lp,
                    latch,
                    reached,
                    *p,
                    *lhs,
                    *rhs,
                    stay_on_true,
                    limit_cap,
                    under_wave_any,
                ),
            _ => None,
        }
    }

    /// Family 3: Proves an exact upper bound `< limit_cap` for constant-init, constant-step `f32`
    /// loop counters (`phi float` or `phi i32` bitcast to `float`, updated by `fadd`/`fsub` with a
    /// finite constant step and tested by `fcmp` against a finite constant bound). Requires every
    /// simulated value to be normal/zero and exact in `f32` (`f64::from(next) == exact64`) so
    /// subnormal FTZ and rounding differences across GPUs cannot change the trip count.
    fn prove_fcmp_bound(
        &self,
        lp: &BoundedLoop,
        latch: usize,
        reached: &[bool],
        raw_pred: u8,
        raw_lhs: V,
        raw_rhs: V,
        stay_on_true: bool,
        limit_cap: u32,
        under_wave_any: bool,
    ) -> Option<u32> {
        let p = if stay_on_true {
            raw_pred
        } else {
            invert_float_pred(raw_pred)?
        };
        let p_swapped = swap_float_pred(p)?;
        for (pred_cur, lhs, rhs) in [(p, raw_lhs, raw_rhs), (p_swapped, raw_rhs, raw_lhs)] {
            let Some(bound) = self.float_k(rhs) else {
                continue;
            };
            if !is_normal_or_zero_f32(bound) {
                continue;
            }
            let V::Inst(lhs_id) = lhs else {
                continue;
            };
            for &pid in &self.blocks[lp.header].phis {
                let phi_ty = &self.types[self.insts[pid as usize].ty.0 as usize];
                let phi_is_i32 = *phi_ty == TypeDef::Int(32);
                let phi_is_f32 = *phi_ty == TypeDef::Float;
                if !phi_is_i32 && !phi_is_f32 {
                    continue;
                }
                let Op::Phi(incoming) = &self.insts[pid as usize].op else {
                    continue;
                };
                let mut back_val = None;
                let mut init_f32s = Vec::new();
                let mut ok = true;
                for &(iv, pred) in incoming {
                    if !reached[pred] {
                        continue;
                    }
                    if lp.in_loop[pred] {
                        if pred != latch || back_val.replace(iv).is_some() {
                            ok = false;
                            break;
                        }
                    } else {
                        let init_f = if phi_is_f32 {
                            self.float_k(iv)
                        } else {
                            self.int_k(iv)
                                .and_then(|(bits, k)| (bits == 32).then_some(f32::from_bits(k as u32)))
                        };
                        match init_f {
                            Some(f) if is_normal_or_zero_f32(f) => init_f32s.push(f),
                            _ => {
                                ok = false;
                                break;
                            }
                        }
                    }
                }
                if !ok || init_f32s.is_empty() {
                    continue;
                }
                let Some(bv) = back_val else { continue };
                // Unwrap `bitcast float -> i32` for untyped i32-register phis.
                let step_v = if phi_is_i32 {
                    let V::Inst(bid) = bv else { continue };
                    let Op::Cast(Cast::Bitcast, inner) = self.insts[bid as usize].op else {
                        continue;
                    };
                    if self.types[self.type_of(inner).0 as usize] != TypeDef::Float {
                        continue;
                    }
                    inner
                } else {
                    bv
                };
                // Check whether `lhs` is the pre-step phi (possibly bitcast) or post-step `step_v`.
                let is_phi_as_f32 = |v: V| -> bool {
                    if phi_is_f32 {
                        v == V::Inst(pid)
                    } else {
                        matches!(
                            v,
                            V::Inst(cid) if matches!(
                                self.insts[cid as usize].op,
                                Op::Cast(Cast::Bitcast, V::Inst(p0)) if p0 == pid
                            )
                        )
                    }
                };
                let is_post_step = if V::Inst(lhs_id) == step_v {
                    true
                } else if is_phi_as_f32(V::Inst(lhs_id)) {
                    false
                } else {
                    continue;
                };
                let V::Inst(sid) = step_v else { continue };
                let (step, is_sub) = match self.insts[sid as usize].op {
                    Op::Bin(Bin::Add, a, b, _) => {
                        if is_phi_as_f32(a) {
                            match self.float_k(b) {
                                Some(k) => (k, false),
                                None => continue,
                            }
                        } else if is_phi_as_f32(b) {
                            match self.float_k(a) {
                                Some(k) => (k, false),
                                None => continue,
                            }
                        } else {
                            continue;
                        }
                    }
                    Op::Bin(Bin::Sub, a, b, _) if is_phi_as_f32(a) => match self.float_k(b) {
                        Some(k) => (k, true),
                        None => continue,
                    },
                    _ => continue,
                };
                if !is_normal_or_zero_f32(step) || step == 0.0 {
                    continue;
                }
                let cap = limit_cap.min(4096);
                if under_wave_any {
                    let mut curs = init_f32s.clone();
                    for k in 1..=cap {
                        let mut step_ok = true;
                        let mut all_false = true;
                        for cur in &mut curs {
                            let next = if is_sub { *cur - step } else { *cur + step };
                            let exact64 = if is_sub {
                                f64::from(*cur) - f64::from(step)
                            } else {
                                f64::from(*cur) + f64::from(step)
                            };
                            if !is_normal_or_zero_f32(next)
                                || f64::from(next) != exact64
                                || next.to_bits() == cur.to_bits()
                            {
                                step_ok = false;
                                break;
                            }
                            let v_k = if is_post_step { next } else { *cur };
                            if eval_f32_cmp_finite(pred_cur, v_k, bound) {
                                all_false = false;
                            }
                            *cur = next;
                        }
                        if !step_ok {
                            break;
                        }
                        if all_false {
                            let max_be = k - 1;
                            if max_be < limit_cap {
                                return Some(max_be);
                            }
                            break;
                        }
                    }
                } else {
                    let mut max_be = 0u32;
                    let mut all_ok = true;
                    for &init in &init_f32s {
                        let mut cur = init;
                        let mut found = None;
                        for k in 1..=cap {
                            let next = if is_sub { cur - step } else { cur + step };
                            let exact64 = if is_sub {
                                f64::from(cur) - f64::from(step)
                            } else {
                                f64::from(cur) + f64::from(step)
                            };
                            if !is_normal_or_zero_f32(next)
                                || f64::from(next) != exact64
                                || next.to_bits() == cur.to_bits()
                            {
                                break;
                            }
                            let v_k = if is_post_step { next } else { cur };
                            if !eval_f32_cmp_finite(pred_cur, v_k, bound) {
                                found = Some(k - 1);
                                break;
                            }
                            cur = next;
                        }
                        if let Some(be) = found {
                            max_be = max_be.max(be);
                        } else {
                            all_ok = false;
                            break;
                        }
                    }
                    if all_ok && max_be < limit_cap {
                        return Some(max_be);
                    }
                }
            }
        }
        None
    }

    /// Proves an upper bound `< limit_cap` on the number of back edges a single-latch natural loop
    /// `lp` can take per entry by examining every dominating loop-exiting branch from `latch` up
    /// to `lp.header`.
    fn prove_single_latch_bound(
        &self,
        lp: &BoundedLoop,
        reached: &[bool],
        tree: &Tree,
        def_block: &[usize],
        latch_cond: LatchCond,
        allow_loop_limit_guards: bool,
        limit_cap: u32,
    ) -> Option<u32> {
        if lp.latches.len() != 1 {
            return None;
        }
        let latch = lp.latches[0];
        let mut best: Option<u32> = None;
        let mut cur = latch;
        loop {
            let cond_stay = if cur == latch {
                match latch_cond {
                    LatchCond::Override(c, stay) => Some((c, stay)),
                    LatchCond::Skip => None,
                    LatchCond::UseBlockTerm => {
                        if let Some(Term::CondBr(c, t, f)) = self.blocks[cur].term {
                            if t == lp.header && !lp.in_loop[f] {
                                Some((c, true))
                            } else if f == lp.header && !lp.in_loop[t] {
                                Some((c, false))
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                }
            } else if let Some(Term::CondBr(c, t, f)) = self.blocks[cur].term {
                if lp.in_loop[t] && !lp.in_loop[f] {
                    Some((c, true))
                } else if lp.in_loop[f] && !lp.in_loop[t] {
                    Some((c, false))
                } else {
                    None
                }
            } else {
                None
            };
            if let Some((cond, stay_true)) = cond_stay
                && let Some(bound) = self.prove_cond_bound(
                    lp,
                    latch,
                    reached,
                    tree,
                    def_block,
                    cond,
                    stay_true,
                    limit_cap,
                    4,
                    allow_loop_limit_guards,
                    false,
                )
            {
                best = Some(best.map_or(bound, |b| b.min(bound)));
            }
            if cur == lp.header {
                break;
            }
            let p = tree.idom[cur];
            if p == cur || p == usize::MAX || !lp.in_loop[p] {
                break;
            }
            cur = p;
        }
        best
    }

    /// Removes synthetic per-loop `Tag::Counter` guards (`LOOP_LIMIT`) from single-latch natural
    /// loops whose real exit condition provably takes strictly fewer back edges than `limit`.
    /// Subsequent `run_opt_fixpoint` + `drop_dead` removes the dead counter phi/add/cmp/abort.
    pub(super) fn strip_bounded_loop_guards(&mut self) -> bool {
        if self.blocks.is_empty() || self.loop_limit_guards.is_empty() {
            return false;
        }
        let reached = self.reached();
        let tree = self.dominator_tree();
        if !self.is_reducible_cfg(&tree) {
            return false;
        }
        let loops = self.collect_natural_loops(&tree);
        if loops.is_empty() {
            return false;
        }
        let def_block = self.build_def_block();
        let mut rewrites: Vec<(usize, Term, Option<usize>, Vec<u32>)> = Vec::new();
        for lp in &loops {
            if lp.latches.len() != 1 {
                continue;
            }
            let Some((limit, guards, tag_ids)) =
                self.verify_tag_counter_guard(lp, &reached, &tree, &def_block)
            else {
                continue;
            };
            let guard = guards[0];
            let latch_cond = match guard {
                VerifiedLatchGuard::Masked { real_cond, stay_true, .. } => {
                    LatchCond::Override(real_cond, stay_true)
                }
                // `Direct` latch terminator IS the synthetic `LOOP_LIMIT` guard we are trying
                // to prove redundant; skip it and rely strictly on dominating real exits.
                VerifiedLatchGuard::Direct { .. } => LatchCond::Skip,
            };
            if let Some(max_be) = self.prove_single_latch_bound(
                lp,
                &reached,
                &tree,
                &def_block,
                latch_cond,
                false,
                limit,
            ) && max_be < limit
            {
                match guard {
                    VerifiedLatchGuard::Masked { latch, real_cond, stay_true, exit, .. } => {
                        let term = if stay_true {
                            Term::CondBr(real_cond, lp.header, exit)
                        } else {
                            Term::CondBr(real_cond, exit, lp.header)
                        };
                        rewrites.push((latch, term, None, tag_ids));
                    }
                    VerifiedLatchGuard::Direct { latch, abort, .. } => {
                        rewrites.push((latch, Term::Br(lp.header), Some(abort), tag_ids));
                    }
                }
            }
        }
        if rewrites.is_empty() {
            return false;
        }
        for (latch, new_term, removed_succ, tag_ids) in rewrites {
            self.blocks[latch].term = Some(new_term);
            if let Some(dead_succ) = removed_succ {
                for &pid in &self.blocks[dead_succ].phis {
                    if let Op::Phi(incoming) = &mut self.insts[pid as usize].op {
                        incoming.retain(|&(_, from)| from != latch);
                    }
                }
            }
            for id in tag_ids {
                self.loop_limit_guards.retain(|&g| g != id);
            }
        }
        true
    }
}

//! Exception-source non-finiteness taint analysis (FLM3) and post-guard FMad fusion.
//! Ported from Native-Runtime-AMD (xlate/src/emit/bitcode/opt.rs).

use super::*;

/// Condition and polarity known to hold on the active lane for a [`Module::may_produce_nonfinite`]
/// query (`want == true` on the true arm of `Select(cond, t, f)` / EXEC-guarded writes;
/// `want == false` on the false arm). Cleared across every `Phi` and cross-lane wave/quad op.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Guard {
    cond: V,
    want: bool,
}

/// Per-query deduplication and work budget for [`Module::may_produce_nonfinite`].
///
/// Key layout (`u64`):
/// - bits `61..63`: domain kind (`0` = float, `1` = `i32` bits, `2` = `f16` low bits, `3` = `f16` high bits)
/// - bits `29..61`: guard tag (`0` = unguarded, `((gi + 1) << 1) | want` for `V::Inst(gi)`)
/// - bits `0..29`: SSA instruction index (`V::Inst(i)`)
/// - bit `63` is always `0`, so `EMPTY = u64::MAX` is disjoint from every valid key.
///
/// Backed by a fixed-size 512-slot stack open-addressed linear-probing table with a LIFO `undo`
/// stack for exact O(1) lookup and O(delta) `rollback(mark)` (LIFO rollback never breaks probe
/// chains of earlier entries inserted before `mark`).
struct NonfiniteVisit {
    slots: [u64; 512],
    undo: [u16; 256],
    len: usize,
    refines: u8,
}

enum VisitEnter {
    /// Already visited in this query — monotone `||` reachability means skipping is exact.
    AlreadySeen,
    /// Newly entered — caller should inspect the instruction's operands.
    Proceed,
    /// Work budget exhausted or instruction index exceeds 29 bits — treat conservatively as tainted.
    Exhausted,
}

impl NonfiniteVisit {
    const MAX_INST: u32 = 1 << 29;
    const MAX_REFINES: u8 = 8;
    const EMPTY: u64 = u64::MAX;
    const MASK: usize = 511;

    #[inline]
    fn new() -> Self {
        Self {
            slots: [Self::EMPTY; 512],
            undo: [0; 256],
            len: 0,
            refines: 0,
        }
    }

    #[inline]
    fn mark(&self) -> usize {
        self.len
    }

    #[inline]
    fn rollback(&mut self, mark: usize) {
        while self.len > mark {
            self.len -= 1;
            let slot = self.undo[self.len] as usize;
            self.slots[slot] = Self::EMPTY;
        }
    }

    #[inline]
    fn hash_slot(key: u64) -> usize {
        // Fibonacci / splitmix64 avalanche into 9 bits.
        let mut x = key.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        x ^= x >> 32;
        (x as usize) & Self::MASK
    }

    fn enter(&mut self, kind: u32, guard: Option<Guard>, inst: u32) -> VisitEnter {
        if inst >= Self::MAX_INST {
            return VisitEnter::Exhausted;
        }
        let guard_tag: u64 = match guard {
            None => 0,
            Some(Guard {
                cond: V::Inst(gi),
                want,
            }) => {
                if gi >= Self::MAX_INST {
                    return VisitEnter::Exhausted;
                }
                (((gi as u64) + 1) << 1) | u64::from(want)
            }
            Some(Guard { want, .. }) => u64::from(want) + 1,
        };
        let key = ((kind as u64) << 61) | (guard_tag << 29) | (inst as u64);
        debug_assert_ne!(key, Self::EMPTY);
        let mut idx = Self::hash_slot(key);
        loop {
            let cur = self.slots[idx];
            if cur == key {
                return VisitEnter::AlreadySeen;
            }
            if cur == Self::EMPTY {
                break;
            }
            idx = (idx + 1) & Self::MASK;
        }
        if self.len >= self.undo.len() {
            return VisitEnter::Exhausted;
        }
        self.slots[idx] = key;
        self.undo[self.len] = idx as u16;
        self.len += 1;
        VisitEnter::Proceed
    }
}

/// Float domain fact requested from an active lane [`Guard`].
#[derive(Clone, Copy, PartialEq, Eq)]
enum GuardReq {
    /// `x >= 0.0` (safe for `Sqrt`).
    NonNeg,
    /// `x > 0.0` (safe for `Rsqrt`).
    Pos,
    /// `x != 0.0` (safe for `FDiv` denominator and `legacy_mul` nonzero finite factor).
    NonZero,
}


impl Module {
    ///
    /// Returns `(changed, simplified_muls)` where `simplified_muls[mi]` is `true` for every
    /// `Bin::Mul` instruction `mi` exposed by eliminating a tagged `Select` guard.
    pub(super) fn simplify_legacy_mul_guards(&mut self) -> (bool, Vec<bool>) {
        if self.legacy_mul_guards.is_empty() || self.blocks.is_empty() {
            return (false, Vec::new());
        }
        let mut is_guard = vec![false; self.insts.len()];
        for &id in &self.legacy_mul_guards {
            if let Some(slot) = is_guard.get_mut(id as usize) {
                *slot = true;
            }
        }
        // CFG edges never change inside this loop, so the dominator tree is computed once.
        let tree = self.dominator_tree();
        let mut simplified_muls = vec![false; self.insts.len()];
        let mut any_changed = false;
        for _ in 0..3 {
            let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
            let mut changed = false;

            fn walk(
                m: &Module,
                tree: &Tree,
                b: usize,
                mut dom_guard: Option<Guard>,
                is_guard: &[bool],
                repl: &mut [Option<V>],
                simplified_muls: &mut [bool],
                changed: &mut bool,
            ) {
                if tree.preds[b].len() == 1 {
                    let p = tree.preds[b][0];
                    if let Some(Term::CondBr(cond, t, f)) = m.blocks[p].term
                        && t != f
                        && matches!(cond, V::Inst(_))
                    {
                        dom_guard = Some(Guard {
                            cond,
                            want: b == t,
                        });
                    }
                }
                for &i in &m.blocks[b].body {
                    if !is_guard[i as usize] {
                        continue;
                    }
                    let Op::Select(_, zero_v, mul_v) = m.insts[i as usize].op else {
                        continue;
                    };
                    if m.float_k(zero_v) != Some(0.0) {
                        continue;
                    }
                    let V::Inst(mi) = mul_v else { continue };
                    let Op::Bin(Bin::Mul, a, b_op, _) = m.insts[mi as usize].op else {
                        continue;
                    };
                    let not_zero_k = |x: V| m.float_k(x).is_some_and(|k| k != 0.0 && k.is_finite());
                    let safe = if m.same_float_val_g(a, b_op, dom_guard)
                        || not_zero_k(a)
                        || not_zero_k(b_op)
                    {
                        true
                    } else {
                        let fa = !m.may_produce_nonfinite_g(a, 64, dom_guard);
                        let fb = !m.may_produce_nonfinite_g(b_op, 64, dom_guard);
                        (fa && fb)
                            || (fa && m.is_nonzero_float_g(a, 6, dom_guard))
                            || (fb && m.is_nonzero_float_g(b_op, 6, dom_guard))
                    };
                    if safe {
                        repl[i as usize] = Some(mul_v);
                        simplified_muls[mi as usize] = true;
                        *changed = true;
                    }
                }
                for &child in &tree.children[b] {
                    walk(m, tree, child, dom_guard, is_guard, repl, simplified_muls, changed);
                }
            }

            walk(
                self,
                &tree,
                0,
                None,
                &is_guard,
                &mut repl,
                &mut simplified_muls,
                &mut changed,
            );
            if !changed {
                break;
            }
            any_changed = true;
            for blk in &mut self.blocks {
                blk.body.retain(|&i| repl[i as usize].is_none());
                if let Some(Term::CondBr(c, t, f)) = blk.term {
                    blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
            }
            let (blocks, insts) = (&self.blocks, &mut self.insts);
            for blk in blocks {
                for &i in blk.phis.iter().chain(&blk.body) {
                    map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
                }
            }
        }
        (any_changed, simplified_muls)
    }

    /// Fuses tagged `v_mad_legacy_f32`/`v_mac_legacy_f32` `Bin::Add` candidates whose `legacy_mul`
    /// guard was eliminated into a single-use `Bin::Mul(a, b)` by `simplify_legacy_mul_guards`.
    /// Replaces `Add(Mul(a, b), acc)` in-place with DXIL `FMad` (`dx.op.tertiary.f32(46)`).
    pub(super) fn fuse_fmad_candidates(&mut self, simplified_muls: &[bool]) -> bool {
        if self.fmad_candidates.is_empty() || simplified_muls.is_empty() || self.blocks.is_empty() {
            return false;
        }
        let n = self.insts.len();
        let reached = self.reached();
        let mut in_body = vec![false; n];
        let mut uses = vec![0u32; n];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.phis {
                super::super::for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize] = uses[u as usize].saturating_add(1);
                    }
                });
            }
            for &i in &blk.body {
                in_body[i as usize] = true;
                super::super::for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize] = uses[u as usize].saturating_add(1);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(u), _, _)) = blk.term {
                uses[u as usize] = uses[u as usize].saturating_add(1);
            }
        }
        let mut plan: Vec<(u32, V, V, V)> = Vec::new();
        let mut planned_add = vec![false; n];
        for &add_i in &self.fmad_candidates {
            let idx = add_i as usize;
            if idx >= n || planned_add[idx] || !in_body[idx] {
                continue;
            }
            if !matches!(self.types[self.insts[idx].ty.0 as usize], TypeDef::Float) {
                continue;
            }
            let Op::Bin(Bin::Add, lhs, rhs, _) = self.insts[idx].op else {
                continue;
            };
            let pick = |cand: V, acc: V| -> Option<(V, V, V)> {
                let V::Inst(mi) = cand else { return None };
                if mi == add_i
                    || (mi as usize) >= simplified_muls.len()
                    || !simplified_muls[mi as usize]
                    || uses[mi as usize] != 1
                {
                    return None;
                }
                let Op::Bin(Bin::Mul, a, b, _) = self.insts[mi as usize].op else {
                    return None;
                };
                Some((a, b, acc))
            };
            if let Some((a, b, acc)) = pick(lhs, rhs) {
                planned_add[idx] = true;
                plan.push((add_i, a, b, acc));
            }
        }
        if plan.is_empty() {
            return false;
        }
        let f32t = self.float();
        let i32t = self.int(32);
        let fty = self.func_ty(f32t, vec![i32t, f32t, f32t, f32t]);
        let V::Func(fmad_fn) =
            self.function("dx.op.tertiary.f32", fty, Some(Attr::ReadNone), false)
        else {
            unreachable!()
        };
        let op46 = self.i32(46);
        for (add_i, a, b, acc) in plan {
            self.insts[add_i as usize].op = Op::Call(fmad_fn, vec![op46, a, b, acc]);
        }
        true
    }

    /// Unwraps same-guard `i32` `Select`s matching `guard`.
    fn peel_guarded_bits(&self, mut v: V, guard: Option<Guard>) -> V {
        let Some(g) = guard else { return v };
        for _ in 0..4 {
            let V::Inst(i) = v else { break };
            if let Op::Select(c, a, b) = &self.insts[i as usize].op
                && *c == g.cond
            {
                v = if g.want { *a } else { *b };
                continue;
            }
            break;
        }
        v
    }

    /// Unwraps `Bitcast(Bitcast(f, i32), f32)` round-trips, same-guard float `Select`s, and
    /// `Bitcast(Select(g, Bitcast(f), ...))` when `guard` pins `g`. Sound only while `guard` has
    /// not crossed any `Phi` or cross-lane wave/quad op.
    fn peel_guarded_float(&self, mut v: V, guard: Option<Guard>) -> V {
        let tight = true;
        for _ in 0..8 {
            let V::Inst(i) = v else { break };
            match &self.insts[i as usize].op {
                Op::Select(c, a, b) if guard == Some(Guard { cond: *c, want: true }) => v = *a,
                Op::Select(c, a, b) if guard == Some(Guard { cond: *c, want: false }) => v = *b,
                Op::Cast(Cast::Bitcast, x) => {
                    let bx = self.peel_guarded_bits(*x, guard);
                    if (tight || bx != *x)
                        && let V::Inst(bi) = bx
                        && let Op::Cast(Cast::Bitcast, inner) = &self.insts[bi as usize].op
                        && self.type_of(*inner) == self.type_of(v)
                    {
                        v = *inner;
                        continue;
                    }
                    break;
                }
                _ => break,
            }
        }
        v
    }

    /// Whether `a` and `b` denote the same float value (unwrapping duplicate `Bitcast`s created by
    /// repeated `float_of` calls on the same `i32` register and same-guard `Select`s).
    pub(crate) fn same_float_val(&self, a: V, b: V, guard: Option<V>) -> bool {
        self.same_float_val_g(a, b, guard.map(|cond| Guard { cond, want: true }))
    }

    fn same_float_val_g(&self, a: V, b: V, guard: Option<Guard>) -> bool {
        let a = self.peel_guarded_float(a, guard);
        let b = self.peel_guarded_float(b, guard);
        if a == b {
            return true;
        }
        let unwrap_bc = |v: V| match v {
            V::Inst(i) => match self.insts[i as usize].op {
                Op::Cast(Cast::Bitcast, x) => Some((self.type_of(v), x)),
                _ => None,
            },
            _ => None,
        };
        unwrap_bc(a).is_some() && unwrap_bc(a) == unwrap_bc(b)
    }

    /// Walks boolean combinations in `g` (`Xor(_, true)`, `And`, `Or`, `Select` with const `i1`
    /// arms) to test whether `g.cond == g.want` implies a leaf `Op::Cmp` satisfying `check`.
    fn guard_implies_cmp(
        &self,
        g: Guard,
        depth: u32,
        check: &impl Fn(u8, V, V, bool) -> bool,
    ) -> bool {
        let Some(next) = depth.checked_sub(1) else {
            return false;
        };
        let V::Inst(i) = g.cond else { return false };
        match &self.insts[i as usize].op {
            Op::Cmp(p, lhs, rhs) => check(*p, *lhs, *rhs, g.want),
            Op::Bin(Bin::Xor, a, b, _) => {
                let (x, k) = match (self.int_k(*a), self.int_k(*b)) {
                    (None, Some((1, k))) => (*a, k),
                    (Some((1, k)), None) => (*b, k),
                    _ => return false,
                };
                self.guard_implies_cmp(
                    Guard {
                        cond: x,
                        want: g.want != (k != 0),
                    },
                    next,
                    check,
                )
            }
            Op::Bin(Bin::And, a, b, _) => {
                if g.want {
                    self.guard_implies_cmp(Guard { cond: *a, want: true }, next, check)
                        || self.guard_implies_cmp(Guard { cond: *b, want: true }, next, check)
                } else {
                    self.guard_implies_cmp(Guard { cond: *a, want: false }, next, check)
                        && self.guard_implies_cmp(Guard { cond: *b, want: false }, next, check)
                }
            }
            Op::Bin(Bin::Or, a, b, _) => {
                if g.want {
                    self.guard_implies_cmp(Guard { cond: *a, want: true }, next, check)
                        && self.guard_implies_cmp(Guard { cond: *b, want: true }, next, check)
                } else {
                    self.guard_implies_cmp(Guard { cond: *a, want: false }, next, check)
                        || self.guard_implies_cmp(Guard { cond: *b, want: false }, next, check)
                }
            }
            Op::Select(c, t, f) => {
                if g.want {
                    if self.int_k(*t) == Some((1, 0)) {
                        // `select(c, false, f) == true` iff `!c && f`.
                        return self.guard_implies_cmp(Guard { cond: *c, want: false }, next, check)
                            || self.guard_implies_cmp(Guard { cond: *f, want: true }, next, check);
                    }
                    if self.int_k(*f) == Some((1, 0)) {
                        // `select(c, t, false) == true` iff `c && t`.
                        return self.guard_implies_cmp(Guard { cond: *c, want: true }, next, check)
                            || self.guard_implies_cmp(Guard { cond: *t, want: true }, next, check);
                    }
                } else {
                    if self.int_k(*t) == Some((1, 1)) {
                        // `select(c, true, f) == false` iff `!c && !f`.
                        return self.guard_implies_cmp(Guard { cond: *c, want: false }, next, check)
                            || self.guard_implies_cmp(Guard { cond: *f, want: false }, next, check);
                    }
                    if self.int_k(*f) == Some((1, 1)) {
                        // `select(c, t, true) == false` iff `c && !t`.
                        return self.guard_implies_cmp(Guard { cond: *c, want: true }, next, check)
                            || self.guard_implies_cmp(Guard { cond: *t, want: false }, next, check);
                    }
                }
                false
            }
            _ => false,
        }
    }

    /// Whether `guard` implies `req` (`x >= 0`, `x > 0`, or `x != 0`) assuming `x` is finite.
    fn guard_implies_rel(&self, guard: Option<Guard>, x: V, req: GuardReq) -> bool {
        let Some(g) = guard else { return false };
        let px = self.peel_guarded_float(x, guard);
        let check_target = |target: V| -> bool {
            self.guard_implies_cmp(g, 8, &|p, lhs, rhs, want| {
                let (mut lt, mut eq, mut gt) = match p {
                    pred::OEQ | pred::UEQ => (false, true, false),
                    pred::ONE | pred::UNE => (true, false, true),
                    pred::OGT | pred::UGT => (false, false, true),
                    pred::OGE | pred::UGE => (false, true, true),
                    pred::OLT | pred::ULT => (true, false, false),
                    pred::OLE | pred::ULE => (true, true, false),
                    _ => return false,
                };
                let unwrap_abs = |u: V| -> (V, bool) {
                    let pu = self.peel_guarded_float(u, guard);
                    if let V::Inst(ui) = pu
                        && let Op::Call(_, a) = &self.insts[ui as usize].op
                        && a.len() == 2
                        && self.int_k(a[0]).is_some_and(|(_, c)| c == 6)
                    {
                        (a[1], true)
                    } else {
                        (u, false)
                    }
                };
                let (val, is_abs, k) = if let Some(k) = self.float_k(rhs).filter(|k| k.is_finite()) {
                    let (v, is_abs) = unwrap_abs(lhs);
                    (v, is_abs, k)
                } else if let Some(k) = self.float_k(lhs).filter(|k| k.is_finite()) {
                    std::mem::swap(&mut lt, &mut gt);
                    let (v, is_abs) = unwrap_abs(rhs);
                    (v, is_abs, k)
                } else {
                    return false;
                };
                if !self.same_float_val_g(val, target, guard) {
                    return false;
                }
                if !want {
                    lt = !lt;
                    eq = !eq;
                    gt = !gt;
                }
                match req {
                    GuardReq::NonNeg => !is_abs && k >= 0.0 && !lt,
                    GuardReq::Pos => !is_abs && !lt && (k > 0.0 || (k == 0.0 && !eq)),
                    GuardReq::NonZero => {
                        if is_abs {
                            (k == 0.0 && !eq) || (k > 0.0 && !lt)
                        } else {
                            (k == 0.0 && !eq) || (k > 0.0 && !lt) || (k < 0.0 && !gt)
                        }
                    }
                }
            })
        };
        if check_target(px) {
            return true;
        }
        // Handle simple non-underflowing multiples (`y + y`, `k * y` with `|k| >= 1`, `-y`).
        let V::Inst(xi) = px else { return false };
        match &self.insts[xi as usize].op {
            Op::Bin(Bin::Add, a, b, _) if self.same_float_val_g(*a, *b, guard) => check_target(*a),
            Op::Bin(Bin::Sub, z, y, _) if req == GuardReq::NonZero && self.float_k(*z) == Some(0.0) => {
                check_target(*y)
            }
            Op::Bin(Bin::Mul, a, b, _) => {
                let check_scale = |k: f32, y: V| {
                    if !k.is_finite() {
                        return false;
                    }
                    match req {
                        GuardReq::NonNeg | GuardReq::Pos => k >= 1.0 && check_target(y),
                        GuardReq::NonZero => k.abs() >= 1.0 && check_target(y),
                    }
                };
                self.float_k(*a).is_some_and(|k| check_scale(k, *b))
                    || self.float_k(*b).is_some_and(|k| check_scale(k, *a))
            }
            _ => false,
        }
    }

    /// Recognizes `copysign(k, x)` lowered as `select(x >= 0, +k, -k)` (float `Select` or
    /// `Bitcast(i32 Select)`) with `k_pos >= min_abs` and `k_neg <= -min_abs`, returning `Some(x)`.
    fn extract_sign_select(&self, v: V, min_abs: f32, guard: Option<Guard>) -> Option<V> {
        let pv = self.peel_guarded_float(v, guard);
        let V::Inst(vi) = pv else { return None };
        let (cond, kt, kf) = match &self.insts[vi as usize].op {
            Op::Select(c, t, f) => (*c, self.float_k(*t)?, self.float_k(*f)?),
            Op::Cast(Cast::Bitcast, bi) => {
                let V::Inst(bi_i) = self.peel_guarded_bits(*bi, guard) else {
                    return None;
                };
                let Op::Select(c, ti, fi) = &self.insts[bi_i as usize].op else {
                    return None;
                };
                let (wt, tbits) = self.int_k(*ti)?;
                let (wf, fbits) = self.int_k(*fi)?;
                if wt != 32 || wf != 32 {
                    return None;
                }
                (*c, f32::from_bits(tbits as u32), f32::from_bits(fbits as u32))
            }
            _ => return None,
        };
        if !kt.is_finite() || !kf.is_finite() {
            return None;
        }
        let V::Inst(ci) = cond else { return None };
        let Op::Cmp(p, lhs, rhs) = &self.insts[ci as usize].op else {
            return None;
        };
        let (x, true_nonneg) = if self.float_k(*rhs) == Some(0.0) {
            match *p {
                pred::OGE | pred::OGT | pred::UGE | pred::UGT => (*lhs, true),
                pred::OLE | pred::OLT | pred::ULE | pred::ULT => (*lhs, false),
                _ => return None,
            }
        } else if self.float_k(*lhs) == Some(0.0) {
            match *p {
                pred::OLE | pred::OLT | pred::ULE | pred::ULT => (*rhs, true),
                pred::OGE | pred::OGT | pred::UGE | pred::UGT => (*rhs, false),
                _ => return None,
            }
        } else {
            return None;
        };
        let ok = if true_nonneg {
            kt >= min_abs && kf <= -min_abs
        } else {
            kt <= -min_abs && kf >= min_abs
        };
        ok.then_some(x)
    }

    /// Whether `|v| >= min_abs` (assuming finite), catching strictly-positive, strictly-negative,
    /// and sign-aligned sums `copysign(k, x) + x` (e.g. orthonormal basis `sign(n.z) + n.z`).
    fn is_abs_lower_bounded_ge(&self, v: V, min_abs: f32, guard: Option<Guard>) -> bool {
        if self.is_lower_bounded_ge_g(v, min_abs, 6, guard)
            || self.is_upper_bounded_le_g(v, -min_abs, 6, guard)
        {
            return true;
        }
        let pv = self.peel_guarded_float(v, guard);
        let V::Inst(vi) = pv else { return false };
        if let Op::Bin(Bin::Add, a, b, _) = &self.insts[vi as usize].op {
            if let Some(x) = self.extract_sign_select(*a, min_abs, guard)
                && self.same_float_val_g(*b, x, guard)
            {
                return true;
            }
            if let Some(x) = self.extract_sign_select(*b, min_abs, guard)
                && self.same_float_val_g(*a, x, guard)
            {
                return true;
            }
        }
        false
    }

    /// Whether float value `v` is provably non-zero (`v != ±0.0`, assuming finite).
    pub(crate) fn is_nonzero_float(&self, v: V, depth: u32, guard: Option<V>) -> bool {
        self.is_nonzero_float_g(v, depth, guard.map(|cond| Guard { cond, want: true }))
    }

    fn is_nonzero_float_g(&self, v: V, depth: u32, guard: Option<Guard>) -> bool {
        let v = self.peel_guarded_float(v, guard);
        if let Some(k) = self.float_k(v) {
            return k.is_finite() && k.abs() >= 1e-18;
        }
        if self.is_abs_lower_bounded_ge(v, 1e-18, guard)
            || self.guard_implies_rel(guard, v, GuardReq::NonZero)
        {
            return true;
        }
        let Some(next) = depth.checked_sub(1) else {
            return false;
        };
        let V::Inst(i) = v else { return false };
        match &self.insts[i as usize].op {
            Op::Select(c, a, b) => {
                if guard == Some(Guard { cond: *c, want: true }) {
                    self.is_nonzero_float_g(*a, next, guard)
                } else if guard == Some(Guard { cond: *c, want: false }) {
                    self.is_nonzero_float_g(*b, next, guard)
                } else {
                    let ga = Some(Guard { cond: *c, want: true });
                    let gb = Some(Guard { cond: *c, want: false });
                    (self.is_nonzero_float_g(*a, next, guard) || self.is_nonzero_float_g(*a, next, ga))
                        && (self.is_nonzero_float_g(*b, next, guard)
                            || self.is_nonzero_float_g(*b, next, gb))
                }
            }
            Op::Cast(Cast::Bitcast, x) => {
                self.is_nonzero_float_bits(*x, self.type_of(v), next, guard)
            }
            Op::Bin(Bin::Sub, z, y, _) if self.float_k(*z) == Some(0.0) => {
                self.is_nonzero_float_g(*y, next, guard)
            }
            Op::Call(_, args)
                if args.len() == 2 && self.int_k(args[0]).is_some_and(|(_, c)| c == 6) =>
            {
                self.is_nonzero_float_g(args[1], next, guard)
            }
            _ => false,
        }
    }

    fn is_nonzero_float_bits(&self, bits: V, float_ty: Ty, depth: u32, guard: Option<Guard>) -> bool {
        if let Some((w, k)) = self.int_k(bits) {
            if w != 32 {
                return false;
            }
            let f = f32::from_bits(k as u32);
            return f.is_finite() && f.abs() >= 1e-18;
        }
        let Some(next) = depth.checked_sub(1) else {
            return false;
        };
        let V::Inst(j) = bits else { return false };
        match &self.insts[j as usize].op {
            Op::Cast(Cast::Bitcast, y) if self.type_of(*y) == float_ty => {
                self.is_nonzero_float_g(*y, next, guard)
            }
            Op::Select(c, a, b) => {
                if guard == Some(Guard { cond: *c, want: true }) {
                    self.is_nonzero_float_bits(*a, float_ty, next, guard)
                } else if guard == Some(Guard { cond: *c, want: false }) {
                    self.is_nonzero_float_bits(*b, float_ty, next, guard)
                } else {
                    let ga = Some(Guard { cond: *c, want: true });
                    let gb = Some(Guard { cond: *c, want: false });
                    (self.is_nonzero_float_bits(*a, float_ty, next, guard)
                        || self.is_nonzero_float_bits(*a, float_ty, next, ga))
                        && (self.is_nonzero_float_bits(*b, float_ty, next, guard)
                            || self.is_nonzero_float_bits(*b, float_ty, next, gb))
                }
            }
            Op::Bin(Bin::Xor | Bin::Or, a, b, _) => {
                let sign_only = |u: V| self.int_k(u).is_some_and(|(_, k)| k == 0 || k == 0x8000_0000);
                if sign_only(*a) {
                    self.is_nonzero_float_bits(*b, float_ty, next, guard)
                } else if sign_only(*b) {
                    self.is_nonzero_float_bits(*a, float_ty, next, guard)
                } else {
                    false
                }
            }
            Op::Bin(Bin::And, a, b, _) => {
                let abs_mask = |u: V| self.int_k(u).is_some_and(|(_, k)| k == 0x7fff_ffff);
                if abs_mask(*a) {
                    self.is_nonzero_float_bits(*b, float_ty, next, guard)
                } else if abs_mask(*b) {
                    self.is_nonzero_float_bits(*a, float_ty, next, guard)
                } else {
                    false
                }
            }
            _ => false,
        }
    }

    /// Whether `neg` is the arithmetic negation `-mag` (`Sub(±0.0, mag)`).
    fn is_negation_of(&self, neg: V, mag: V, guard: Option<Guard>) -> bool {
        let pn = self.peel_guarded_float(neg, guard);
        let V::Inst(ni) = pn else { return false };
        matches!(
            &self.insts[ni as usize].op,
            Op::Bin(Bin::Sub, z, y, _) if self.float_k(*z) == Some(0.0) && self.same_float_val_g(*y, mag, guard)
        )
    }

    /// Exact downward-rounded square root `r` of `diff = kc - min_val >= 0` in `f32` so that
    /// `|x| <= r` guarantees `kc - x * x >= min_val` without ULP rounding inversions.
    fn safe_neg_sq_radius(kc: f32, min_val: f32) -> Option<f32> {
        let diff = (kc as f64) - (min_val as f64);
        if !diff.is_finite() || diff < 0.0 {
            return None;
        }
        let mut r = diff.sqrt() as f32;
        if !r.is_finite() {
            return None;
        }
        while r > 0.0 && (r as f64) * (r as f64) > diff {
            r = f32::from_bits(r.to_bits() - 1);
        }
        Some(r)
    }

    /// Unwraps `FAbs(u)` (DXIL unary 6) or `Bitcast(And(Bitcast(u), 0x7fff_ffff))`.
    fn unwrap_fabs(&self, v: V, guard: Option<Guard>) -> Option<V> {
        let pv = self.peel_guarded_float(v, guard);
        let V::Inst(vi) = pv else { return None };
        match &self.insts[vi as usize].op {
            Op::Call(_, args)
                if args.len() == 2 && self.int_k(args[0]).is_some_and(|(_, c)| c == 6) =>
            {
                Some(args[1])
            }
            Op::Cast(Cast::Bitcast, x) => {
                let V::Inst(xi) = self.peel_guarded_bits(*x, guard) else {
                    return None;
                };
                let Op::Bin(Bin::And, a, b, _) = &self.insts[xi as usize].op else {
                    return None;
                };
                let other = if self.int_k(*a).is_some_and(|(_, k)| k == 0x7fff_ffff) {
                    *b
                } else if self.int_k(*b).is_some_and(|(_, k)| k == 0x7fff_ffff) {
                    *a
                } else {
                    return None;
                };
                let V::Inst(oi) = self.peel_guarded_bits(other, guard) else {
                    return None;
                };
                if let Op::Cast(Cast::Bitcast, inner) = &self.insts[oi as usize].op
                    && self.type_of(*inner) == self.type_of(pv)
                {
                    Some(*inner)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Collects squared terms `u` from a sum-of-squares expression `dot = sum(u_k^2) + nonneg`.
    fn collect_squared_terms(&self, v: V, depth: u32, guard: Option<Guard>, out: &mut Vec<V>) {
        if out.len() >= 8 {
            return;
        }
        let pv = self.peel_guarded_float(v, guard);
        let Some(next) = depth.checked_sub(1) else {
            return;
        };
        let V::Inst(vi) = pv else { return };
        match &self.insts[vi as usize].op {
            Op::Bin(Bin::Mul, a, b, _) if self.same_float_val_g(*a, *b, guard) => out.push(*a),
            Op::Bin(Bin::Add, a, b, _) => {
                if self.is_nonneg_float_g(*a, next, guard) && self.is_nonneg_float_g(*b, next, guard)
                {
                    self.collect_squared_terms(*a, next, guard, out);
                    self.collect_squared_terms(*b, next, guard, out);
                }
            }
            Op::Call(_, args) => {
                let Some((_, code)) = args.first().and_then(|&x| self.int_k(x)) else {
                    return;
                };
                if code == 46
                    && args.len() == 4
                    && self.same_float_val_g(args[1], args[2], guard)
                    && self.is_nonneg_float_g(args[3], next, guard)
                {
                    out.push(args[1]);
                    self.collect_squared_terms(args[3], next, guard, out);
                }
            }
            _ => {}
        }
    }

    /// Unwraps a float `Select(c, t, f)` or `Bitcast(Select(c, Bitcast(t), Bitcast(f)))` (as emitted
    /// by `v_cndmask_b32` before `opt::FOLD`), peeling same-guard `i32` `Select`s.
    fn unwrap_float_select(&self, v: V, guard: Option<Guard>) -> Option<(V, V, V)> {
        let pv = self.peel_guarded_float(v, guard);
        let V::Inst(vi) = pv else { return None };
        match &self.insts[vi as usize].op {
            Op::Select(c, t, f) => Some((*c, *t, *f)),
            Op::Cast(Cast::Bitcast, bi) => {
                let V::Inst(bi_i) = self.peel_guarded_bits(*bi, guard) else {
                    return None;
                };
                let Op::Select(c, ti, fi) = &self.insts[bi_i as usize].op else {
                    return None;
                };
                let to_float = |u: V| -> Option<V> {
                    let pu = self.peel_guarded_bits(u, guard);
                    if let V::Inst(ui) = pu
                        && let Op::Cast(Cast::Bitcast, inner) = &self.insts[ui as usize].op
                        && self.type_of(*inner) == self.type_of(pv)
                    {
                        Some(*inner)
                    } else {
                        None
                    }
                };
                Some((*c, to_float(*ti)?, to_float(*fi)?))
            }
            _ => None,
        }
    }

    /// Recognizes octahedron-encoded normal decode squared length `dot = x'^2 + y'^2 + z^2`:
    /// - `z = 1.0 - |a| - |b|`
    /// - `t = saturate(-z)` (or `max(0, -z)`)
    /// - `x' = a + (a >= 0 ? -t : t)`, `y' = b + (b >= 0 ? -t : t)`
    ///
    /// For EVERY finite pair `(a, b) in R^2` (with no range precondition on `a, b`):
    /// - `z >= 0` => `|x'| + |y'| + |z| = 1` => `dot >= 1/3` by Cauchy-Schwarz;
    /// - `-1 <= z < 0` => `|x'| >= |a| - t`, `|y'| >= |b| - t`, `|z| = t` => `|x'| + |y'| + |z| >= 1`
    ///   => `dot >= 1/3`;
    /// - `z < -1` => `z^2 > 1 > 1/3`.
    fn is_octahedron_dot(&self, dot: V, guard: Option<Guard>) -> bool {
        let mut terms = Vec::with_capacity(6);
        self.collect_squared_terms(dot, 8, guard, &mut terms);
        if terms.len() < 3 {
            return false;
        }
        let unwrap_oct_z = |zv: V| -> Option<(V, V)> {
            let pz = self.peel_guarded_float(zv, guard);
            let V::Inst(zi) = pz else { return None };
            let Op::Bin(Bin::Sub, lhs, rhs, _) = &self.insts[zi as usize].op else {
                return None;
            };
            // Form 1: `(1.0 - |a|) - |b|`.
            if let Some(b) = self.unwrap_fabs(*rhs, guard)
                && let V::Inst(li) = self.peel_guarded_float(*lhs, guard)
                && let Op::Bin(Bin::Sub, k1, fa, _) = &self.insts[li as usize].op
                && self.float_k(*k1) == Some(1.0)
                && let Some(a) = self.unwrap_fabs(*fa, guard)
            {
                return Some((a, b));
            }
            // Form 2: `1.0 - (|a| + |b|)`.
            if self.float_k(*lhs) == Some(1.0)
                && let V::Inst(ri) = self.peel_guarded_float(*rhs, guard)
                && let Op::Bin(Bin::Add, fa, fb, _) = &self.insts[ri as usize].op
                && let Some(a) = self.unwrap_fabs(*fa, guard)
                && let Some(b) = self.unwrap_fabs(*fb, guard)
            {
                return Some((a, b));
            }
            None
        };
        let is_oct_t = |tv: V, z: V| -> bool {
            let mut cur = self.peel_guarded_float(tv, guard);
            for _ in 0..4 {
                if self.is_negation_of(cur, z, guard) {
                    return true;
                }
                let V::Inst(ci) = cur else { return false };
                match &self.insts[ci as usize].op {
                    // Saturate(u) or FMax(u, u) or FMax(0.0, u) or FMax(u, 0.0) or FMin(1.0, u).
                    Op::Call(_, args) => {
                        let Some((_, code)) = args.first().and_then(|&x| self.int_k(x)) else {
                            return false;
                        };
                        match (code, &args[1..]) {
                            (7, [u]) => cur = self.peel_guarded_float(*u, guard),
                            (35, [u, v])
                                if self.same_float_val_g(*u, *v, guard)
                                    || (self.is_negation_of(*u, z, guard)
                                        && self.is_negation_of(*v, z, guard)) =>
                            {
                                cur = self.peel_guarded_float(*u, guard);
                            }
                            (35, [u, v]) if self.float_k(*u) == Some(0.0) => {
                                cur = self.peel_guarded_float(*v, guard);
                            }
                            (35, [u, v]) if self.float_k(*v) == Some(0.0) => {
                                cur = self.peel_guarded_float(*u, guard);
                            }
                            (36, [u, v]) if self.float_k(*u) == Some(1.0) => {
                                cur = self.peel_guarded_float(*v, guard);
                            }
                            (36, [u, v]) if self.float_k(*v) == Some(1.0) => {
                                cur = self.peel_guarded_float(*u, guard);
                            }
                            _ => return false,
                        }
                    }
                    _ => return false,
                }
            }
            false
        };
        let matches_fold = |coord: V, orig: V, z: V| -> bool {
            let pc = self.peel_guarded_float(coord, guard);
            let V::Inst(ci) = pc else { return false };
            let Op::Bin(Bin::Add, x, y, _) = &self.insts[ci as usize].op else {
                return false;
            };
            let sel = if self.same_float_val_g(*x, orig, guard) {
                *y
            } else if self.same_float_val_g(*y, orig, guard) {
                *x
            } else {
                return false;
            };
            let Some((cond, t_arm, f_arm)) = self.unwrap_float_select(sel, guard) else {
                return false;
            };
            let V::Inst(cond_i) = cond else { return false };
            let Op::Cmp(p, lhs, rhs) = &self.insts[cond_i as usize].op else {
                return false;
            };
            let true_nonneg = if self.float_k(*lhs) == Some(0.0)
                && self.same_float_val_g(*rhs, orig, guard)
            {
                match *p {
                    pred::OLE | pred::OLT | pred::ULE | pred::ULT => true,
                    pred::OGE | pred::OGT | pred::UGE | pred::UGT => false,
                    _ => return false,
                }
            } else if self.float_k(*rhs) == Some(0.0) && self.same_float_val_g(*lhs, orig, guard) {
                match *p {
                    pred::OGE | pred::OGT | pred::UGE | pred::UGT => true,
                    pred::OLE | pred::OLT | pred::ULE | pred::ULT => false,
                    _ => return false,
                }
            } else {
                return false;
            };
            let (neg_t, pos_t) = if true_nonneg {
                (t_arm, f_arm)
            } else {
                (f_arm, t_arm)
            };
            self.is_negation_of(neg_t, pos_t, guard) && is_oct_t(pos_t, z)
        };
        for (zi, &z) in terms.iter().enumerate() {
            let Some((a, b)) = unwrap_oct_z(z) else {
                continue;
            };
            let mut has_a = false;
            let mut has_b = false;
            for (ti, &t) in terms.iter().enumerate() {
                if ti == zi {
                    continue;
                }
                if !has_a && matches_fold(t, a, z) {
                    has_a = true;
                } else if !has_b && matches_fold(t, b, z) {
                    has_b = true;
                }
            }
            if has_a && has_b {
                return true;
            }
        }
        false
    }

    /// Whether float value `v` is provably non-negative (`>= 0.0`, assuming finite).
    fn is_nonneg_float_g(&self, v: V, depth: u32, guard: Option<Guard>) -> bool {
        let v = self.peel_guarded_float(v, guard);
        if let Some(k) = self.float_k(v) {
            return k.is_finite() && k >= 0.0;
        }
        let tight = true;
        if tight && self.guard_implies_rel(guard, v, GuardReq::NonNeg) {
            return true;
        }
        let Some(next) = depth.checked_sub(1) else {
            return false;
        };
        let V::Inst(i) = v else { return false };
        match &self.insts[i as usize].op {
            Op::Cast(Cast::UiToFp, _) => true,
            // Bitcast of `x & 0x7fff_ffff` (hardware sign-bit clear = `fabs`).
            Op::Cast(Cast::Bitcast, x) if tight => {
                let V::Inst(xi) = *x else { return false };
                match &self.insts[xi as usize].op {
                    Op::Bin(Bin::And, a, b, _) => {
                        self.int_k(*a).is_some_and(|(_, k)| (k & 0x8000_0000) == 0)
                            || self.int_k(*b).is_some_and(|(_, k)| (k & 0x8000_0000) == 0)
                    }
                    _ => false,
                }
            }
            Op::Bin(Bin::Mul, a, b, _) => {
                self.same_float_val_g(*a, *b, guard)
                    || (tight
                        && ((self.is_nonneg_float_g(*a, next, guard)
                            && self.is_nonneg_float_g(*b, next, guard))
                            || (self.is_upper_bounded_le_g(*a, 0.0, next, guard)
                                && self.is_upper_bounded_le_g(*b, 0.0, next, guard))))
            }
            Op::Bin(Bin::Add, a, b, _) => {
                self.is_nonneg_float_g(*a, next, guard) && self.is_nonneg_float_g(*b, next, guard)
            }
            Op::Bin(Bin::Sub, a, b, _) if tight => {
                if let Some(k) = self.float_k(*a).filter(|k| k.is_finite()) {
                    if self.is_upper_bounded_le_g(*b, k, next, guard) {
                        return true;
                    }
                    if k >= 0.0
                        && let V::Inst(bi) = self.peel_guarded_float(*b, guard)
                        && let Op::Bin(Bin::Mul, x, y, _) = &self.insts[bi as usize].op
                        && self.same_float_val_g(*x, *y, guard)
                        && let Some(r) = Self::safe_neg_sq_radius(k, 0.0)
                    {
                        return self.is_lower_bounded_ge_g(*x, -r, next, guard)
                            && self.is_upper_bounded_le_g(*x, r, next, guard);
                    }
                    false
                } else {
                    self.is_nonneg_float_g(*a, next, guard)
                        && self.is_upper_bounded_le_g(*b, 0.0, next, guard)
                }
            }
            Op::Bin(Bin::SDiv, a, b, _) if tight => {
                self.is_nonneg_float_g(*a, next, guard)
                    && self.is_lower_bounded_ge_g(*b, 1e-30, next, guard)
            }
            Op::Select(c, a, b) => {
                if guard == Some(Guard { cond: *c, want: true }) {
                    self.is_nonneg_float_g(*a, next, guard)
                } else if guard == Some(Guard { cond: *c, want: false }) {
                    self.is_nonneg_float_g(*b, next, guard)
                } else {
                    self.is_nonneg_float_g(*a, next, guard) && self.is_nonneg_float_g(*b, next, guard)
                }
            }
            Op::Call(_, args) => {
                let Some((_, code)) = args.first().and_then(|&x| self.int_k(x)) else {
                    return false;
                };
                match (code, &args[1..]) {
                    // FAbs (6), Saturate (7), Exp (21), Frc (22), Sqrt (24), Rsqrt (25).
                    (6 | 7 | 21 | 22 | 24 | 25, [_]) => true,
                    // FMax(a, b) where either operand is >= 0.
                    (35, [a, b]) => {
                        self.is_nonneg_float_g(*a, next, guard)
                            || self.is_nonneg_float_g(*b, next, guard)
                    }
                    // FMin(a, b) where both operands are >= 0.
                    (36, [a, b]) if tight => {
                        self.is_nonneg_float_g(*a, next, guard)
                            && self.is_nonneg_float_g(*b, next, guard)
                    }
                    // FMad(a, b, c) where a*b >= 0 and c >= 0, or `kc - x*x >= 0` for `|x| <= sqrt(kc)`.
                    (46, [a, b, c]) => {
                        let prod_nonneg = self.same_float_val_g(*a, *b, guard)
                            || (tight
                                && ((self.is_nonneg_float_g(*a, next, guard)
                                    && self.is_nonneg_float_g(*b, next, guard))
                                    || (self.is_upper_bounded_le_g(*a, 0.0, next, guard)
                                        && self.is_upper_bounded_le_g(*b, 0.0, next, guard))));
                        if prod_nonneg && self.is_nonneg_float_g(*c, next, guard) {
                            return true;
                        }
                        if tight
                            && let Some(kc) = self.float_k(*c).filter(|k| k.is_finite() && *k >= 0.0)
                            && let Some(r) = Self::safe_neg_sq_radius(kc, 0.0)
                        {
                            let mag = if self.is_negation_of(*a, *b, guard) {
                                Some(*b)
                            } else if self.is_negation_of(*b, *a, guard) {
                                Some(*a)
                            } else {
                                None
                            };
                            if let Some(m) = mag {
                                return self.is_lower_bounded_ge_g(m, -r, next, guard)
                                    && self.is_upper_bounded_le_g(m, r, next, guard);
                            }
                        }
                        false
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Whether float value `v` is provably `<= max_val` (assuming all operands are finite).
    fn is_upper_bounded_le_g(
        &self,
        v: V,
        max_val: f32,
        depth: u32,
        guard: Option<Guard>,
    ) -> bool {
        let v = self.peel_guarded_float(v, guard);
        if let Some(k) = self.float_k(v) {
            return k.is_finite() && k <= max_val;
        }
        let Some(next) = depth.checked_sub(1) else {
            return false;
        };
        let V::Inst(i) = v else { return false };
        match &self.insts[i as usize].op {
            Op::Bin(Bin::Sub, a, b, _) => {
                if let Some(kb) = self.float_k(*b).filter(|k| k.is_finite()) {
                    let lim = max_val + kb;
                    if lim.is_finite() && self.is_upper_bounded_le_g(*a, lim, next, guard) {
                        return true;
                    }
                }
                if let Some(ka) = self.float_k(*a).filter(|k| k.is_finite()) {
                    let diff = (ka as f64) - (max_val as f64);
                    if diff.is_finite() {
                        let mut lim = diff as f32;
                        if lim.is_finite() {
                            if (ka as f64) - (lim as f64) > (max_val as f64) {
                                lim = lim.next_up();
                            }
                            if lim.is_finite() && self.is_lower_bounded_ge_g(*b, lim, next, guard) {
                                return true;
                            }
                        }
                    }
                }
                self.is_upper_bounded_le_g(*a, max_val, next, guard)
                    && self.is_nonneg_float_g(*b, next, guard)
            }
            Op::Bin(Bin::Add, a, b, _) => {
                if let Some(kb) = self.float_k(*b).filter(|k| k.is_finite()) {
                    let lim = max_val - kb;
                    if lim.is_finite() && self.is_upper_bounded_le_g(*a, lim, next, guard) {
                        return true;
                    }
                }
                if let Some(ka) = self.float_k(*a).filter(|k| k.is_finite()) {
                    let lim = max_val - ka;
                    if lim.is_finite() && self.is_upper_bounded_le_g(*b, lim, next, guard) {
                        return true;
                    }
                }
                (self.is_upper_bounded_le_g(*a, max_val, next, guard)
                    && self.is_upper_bounded_le_g(*b, 0.0, next, guard))
                    || (self.is_upper_bounded_le_g(*b, max_val, next, guard)
                        && self.is_upper_bounded_le_g(*a, 0.0, next, guard))
            }
            Op::Bin(Bin::Mul, a, b, _) => {
                if let Some(ka) = self.float_k(*a).filter(|k| k.is_finite() && *k != 0.0) {
                    let lim = max_val / ka;
                    if lim.is_finite() {
                        return if ka > 0.0 {
                            self.is_upper_bounded_le_g(*b, lim, next, guard)
                        } else {
                            self.is_lower_bounded_ge_g(*b, lim, next, guard)
                        };
                    }
                }
                if let Some(kb) = self.float_k(*b).filter(|k| k.is_finite() && *k != 0.0) {
                    let lim = max_val / kb;
                    if lim.is_finite() {
                        return if kb > 0.0 {
                            self.is_upper_bounded_le_g(*a, lim, next, guard)
                        } else {
                            self.is_lower_bounded_ge_g(*a, lim, next, guard)
                        };
                    }
                }
                if max_val >= 0.0 {
                    (self.is_upper_bounded_le_g(*a, 0.0, next, guard)
                        && self.is_nonneg_float_g(*b, next, guard))
                        || (self.is_upper_bounded_le_g(*b, 0.0, next, guard)
                            && self.is_nonneg_float_g(*a, next, guard))
                } else {
                    false
                }
            }
            Op::Select(c, a, b) => {
                if guard == Some(Guard { cond: *c, want: true }) {
                    self.is_upper_bounded_le_g(*a, max_val, next, guard)
                } else if guard == Some(Guard { cond: *c, want: false }) {
                    self.is_upper_bounded_le_g(*b, max_val, next, guard)
                } else {
                    self.is_upper_bounded_le_g(*a, max_val, next, guard)
                        && self.is_upper_bounded_le_g(*b, max_val, next, guard)
                }
            }
            Op::Call(_, args) => {
                let Some((_, code)) = args.first().and_then(|&x| self.int_k(x)) else {
                    return false;
                };
                match (code, &args[1..]) {
                    // Saturate (7) <= 1.0; Frc (22) < 1.0; Cos (12) / Sin (13) <= 1.0.
                    (7 | 12 | 13 | 22, [_]) => max_val >= 1.0,
                    // FMin(a, b) <= max_val if either operand is <= max_val.
                    (36, [a, b]) => {
                        self.is_upper_bounded_le_g(*a, max_val, next, guard)
                            || self.is_upper_bounded_le_g(*b, max_val, next, guard)
                    }
                    // FMax(a, b) <= max_val if both operands are <= max_val.
                    (35, [a, b]) => {
                        self.is_upper_bounded_le_g(*a, max_val, next, guard)
                            && self.is_upper_bounded_le_g(*b, max_val, next, guard)
                    }
                    // FMad(a, b, c) <= max_val when a*b <= 0 and c <= max_val (or c is const).
                    (46, [a, b, c]) => {
                        let prod_nonpos = (self.is_upper_bounded_le_g(*a, 0.0, next, guard)
                            && self.is_nonneg_float_g(*b, next, guard))
                            || (self.is_upper_bounded_le_g(*b, 0.0, next, guard)
                                && self.is_nonneg_float_g(*a, next, guard));
                        if prod_nonpos && self.is_upper_bounded_le_g(*c, max_val, next, guard) {
                            return true;
                        }
                        if let Some(kc) = self.float_k(*c).filter(|k| k.is_finite()) {
                            let rem = max_val - kc;
                            if rem.is_finite() {
                                if let Some(ka) = self.float_k(*a).filter(|k| k.is_finite() && *k != 0.0) {
                                    let lim = rem / ka;
                                    if lim.is_finite() {
                                        return if ka > 0.0 {
                                            self.is_upper_bounded_le_g(*b, lim, next, guard)
                                        } else {
                                            self.is_lower_bounded_ge_g(*b, lim, next, guard)
                                        };
                                    }
                                }
                                if let Some(kb) = self.float_k(*b).filter(|k| k.is_finite() && *k != 0.0) {
                                    let lim = rem / kb;
                                    if lim.is_finite() {
                                        return if kb > 0.0 {
                                            self.is_upper_bounded_le_g(*a, lim, next, guard)
                                        } else {
                                            self.is_lower_bounded_ge_g(*a, lim, next, guard)
                                        };
                                    }
                                }
                            }
                        }
                        false
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Whether float value `v` is provably `>= min_val` (assuming all operands are finite).
    /// Handles recursive multi-dimensional dot-product chains `FMad(x, x, FMad(y, y, eps))`,
    /// octahedron normal decode (`>= 1/3`), `Add(nonneg, lower_bounded)`, `FMax(a, b)`, and
    /// `Select` with both arms bounded.
    fn is_lower_bounded_ge_g(
        &self,
        v: V,
        min_val: f32,
        depth: u32,
        guard: Option<Guard>,
    ) -> bool {
        let v = self.peel_guarded_float(v, guard);
        if let Some(k) = self.float_k(v) {
            return k.is_finite() && k >= min_val;
        }
        let Some(next) = depth.checked_sub(1) else {
            return false;
        };
        let tight = true;
        if tight && min_val <= 0.0 && self.is_nonneg_float_g(v, next, guard) {
            return true;
        }
        if tight && min_val <= 0.33 && self.is_octahedron_dot(v, guard) {
            return true;
        }
        let V::Inst(i) = v else { return false };
        match &self.insts[i as usize].op {
            Op::Bin(Bin::Add, a, b, _) => {
                if tight {
                    if let Some(kb) = self.float_k(*b).filter(|k| k.is_finite()) {
                        let lim = min_val - kb;
                        if lim.is_finite() && self.is_lower_bounded_ge_g(*a, lim, next, guard) {
                            return true;
                        }
                    }
                    if let Some(ka) = self.float_k(*a).filter(|k| k.is_finite()) {
                        let lim = min_val - ka;
                        if lim.is_finite() && self.is_lower_bounded_ge_g(*b, lim, next, guard) {
                            return true;
                        }
                    }
                }
                (self.is_lower_bounded_ge_g(*a, min_val, next, guard)
                    && self.is_nonneg_float_g(*b, next, guard))
                    || (self.is_lower_bounded_ge_g(*b, min_val, next, guard)
                        && self.is_nonneg_float_g(*a, next, guard))
            }
            Op::Bin(Bin::Sub, a, b, _) if tight => {
                if let Some(kb) = self.float_k(*b).filter(|k| k.is_finite()) {
                    let lim = min_val + kb;
                    if lim.is_finite() && self.is_lower_bounded_ge_g(*a, lim, next, guard) {
                        return true;
                    }
                }
                if let Some(ka) = self.float_k(*a).filter(|k| k.is_finite()) {
                    let diff = (ka as f64) - (min_val as f64);
                    if diff.is_finite() {
                        let mut lim = diff as f32;
                        if lim.is_finite() {
                            if (ka as f64) - (lim as f64) < (min_val as f64) {
                                lim = lim.next_down();
                            }
                            if lim.is_finite() && self.is_upper_bounded_le_g(*b, lim, next, guard) {
                                return true;
                            }
                        }
                    }
                    if let Some(r) = Self::safe_neg_sq_radius(ka, min_val)
                        && let V::Inst(bi) = self.peel_guarded_float(*b, guard)
                        && let Op::Bin(Bin::Mul, x, y, _) = &self.insts[bi as usize].op
                        && self.same_float_val_g(*x, *y, guard)
                        && self.is_lower_bounded_ge_g(*x, -r, next, guard)
                        && self.is_upper_bounded_le_g(*x, r, next, guard)
                    {
                        return true;
                    }
                }
                self.is_lower_bounded_ge_g(*a, min_val, next, guard)
                    && self.is_upper_bounded_le_g(*b, 0.0, next, guard)
            }
            Op::Bin(Bin::Mul, a, b, _) if tight => {
                if let Some(ka) = self.float_k(*a).filter(|k| k.is_finite() && *k != 0.0) {
                    let lim = min_val / ka;
                    if lim.is_finite() {
                        return if ka > 0.0 {
                            self.is_lower_bounded_ge_g(*b, lim, next, guard)
                        } else {
                            self.is_upper_bounded_le_g(*b, lim, next, guard)
                        };
                    }
                }
                if let Some(kb) = self.float_k(*b).filter(|k| k.is_finite() && *k != 0.0) {
                    let lim = min_val / kb;
                    if lim.is_finite() {
                        return if kb > 0.0 {
                            self.is_lower_bounded_ge_g(*a, lim, next, guard)
                        } else {
                            self.is_upper_bounded_le_g(*a, lim, next, guard)
                        };
                    }
                }
                if min_val > 0.0 {
                    let root = min_val.sqrt();
                    self.is_lower_bounded_ge_g(*a, root, next, guard)
                        && self.is_lower_bounded_ge_g(*b, root, next, guard)
                } else {
                    false
                }
            }
            Op::Bin(Bin::SDiv, a, b, _) if tight && min_val > 0.0 => {
                if let Some(ka) = self.float_k(*a).filter(|k| k.is_finite() && *k > 0.0) {
                    let max_b = ka / min_val;
                    if max_b.is_finite()
                        && max_b > 0.0
                        && self.is_lower_bounded_ge_g(*b, 1e-30, next, guard)
                        && self.is_upper_bounded_le_g(*b, max_b, next, guard)
                    {
                        return true;
                    }
                }
                false
            }
            Op::Select(c, a, b) => {
                if guard == Some(Guard { cond: *c, want: true }) {
                    self.is_lower_bounded_ge_g(*a, min_val, next, guard)
                } else if guard == Some(Guard { cond: *c, want: false }) {
                    self.is_lower_bounded_ge_g(*b, min_val, next, guard)
                } else {
                    self.is_lower_bounded_ge_g(*a, min_val, next, guard)
                        && self.is_lower_bounded_ge_g(*b, min_val, next, guard)
                }
            }
            Op::Call(_, args) => {
                let Some((_, code)) = args.first().and_then(|&x| self.int_k(x)) else {
                    return false;
                };
                match (code, &args[1..]) {
                    // Cos (12) / Sin (13) >= -1.0.
                    (12 | 13, [_]) if tight => min_val <= -1.0,
                    (35, [a, b]) => {
                        self.is_lower_bounded_ge_g(*a, min_val, next, guard)
                            || self.is_lower_bounded_ge_g(*b, min_val, next, guard)
                    }
                    (36, [a, b]) if tight => {
                        self.is_lower_bounded_ge_g(*a, min_val, next, guard)
                            && self.is_lower_bounded_ge_g(*b, min_val, next, guard)
                    }
                    (24, [x]) if tight && min_val > 0.0 => {
                        let sq = min_val * min_val;
                        sq > 0.0 && self.is_lower_bounded_ge_g(*x, sq, next, guard)
                    }
                    (46, [a, b, c]) => {
                        let prod_nonneg = self.same_float_val_g(*a, *b, guard)
                            || (tight
                                && ((self.is_nonneg_float_g(*a, next, guard)
                                    && self.is_nonneg_float_g(*b, next, guard))
                                    || (self.is_upper_bounded_le_g(*a, 0.0, next, guard)
                                        && self.is_upper_bounded_le_g(*b, 0.0, next, guard))));
                        if prod_nonneg && self.is_lower_bounded_ge_g(*c, min_val, next, guard) {
                            return true;
                        }
                        if tight && let Some(kc) = self.float_k(*c).filter(|k| k.is_finite()) {
                            if let Some(r) = Self::safe_neg_sq_radius(kc, min_val) {
                                let mag = if self.is_negation_of(*a, *b, guard) {
                                    Some(*b)
                                } else if self.is_negation_of(*b, *a, guard) {
                                    Some(*a)
                                } else {
                                    None
                                };
                                if let Some(m) = mag
                                    && self.is_lower_bounded_ge_g(m, -r, next, guard)
                                    && self.is_upper_bounded_le_g(m, r, next, guard)
                                {
                                    return true;
                                }
                            }
                            let rem = min_val - kc;
                            if rem.is_finite() {
                                if let Some(ka) = self.float_k(*a).filter(|k| k.is_finite() && *k != 0.0) {
                                    let lim = rem / ka;
                                    if lim.is_finite() {
                                        return if ka > 0.0 {
                                            self.is_lower_bounded_ge_g(*b, lim, next, guard)
                                        } else {
                                            self.is_upper_bounded_le_g(*b, lim, next, guard)
                                        };
                                    }
                                }
                                if let Some(kb) = self.float_k(*b).filter(|k| k.is_finite() && *k != 0.0) {
                                    let lim = rem / kb;
                                    if lim.is_finite() {
                                        return if kb > 0.0 {
                                            self.is_lower_bounded_ge_g(*a, lim, next, guard)
                                        } else {
                                            self.is_upper_bounded_le_g(*a, lim, next, guard)
                                        };
                                    }
                                }
                            }
                        }
                        false
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Whether `dot` is a sum of non-negative float terms containing `comp * comp` (or `(-comp)^2` / `|comp|^2`).
    fn sum_of_squares_contains(&self, dot: V, comp: V, depth: u32, guard: Option<Guard>) -> bool {
        let dot = self.peel_guarded_float(dot, guard);
        let Some(next) = depth.checked_sub(1) else {
            return false;
        };
        let same_mag = |x: V| -> bool {
            if self.same_float_val_g(x, comp, guard) {
                return true;
            }
            let px = self.peel_guarded_float(x, guard);
            let V::Inst(xi) = px else { return false };
            match &self.insts[xi as usize].op {
                Op::Bin(Bin::Sub, z, y, _) if self.float_k(*z) == Some(0.0) => {
                    self.same_float_val_g(*y, comp, guard)
                }
                Op::Call(_, a)
                    if a.first().and_then(|&c| self.int_k(c)).is_some_and(|(_, c)| c == 6)
                        && a.len() == 2 =>
                {
                    self.same_float_val_g(a[1], comp, guard)
                }
                _ => false,
            }
        };
        let V::Inst(i) = dot else { return false };
        match &self.insts[i as usize].op {
            Op::Bin(Bin::Mul, a, b, _) => self.same_float_val_g(*a, *b, guard) && same_mag(*a),
            Op::Bin(Bin::Add, a, b, _) => {
                (self.sum_of_squares_contains(*a, comp, next, guard)
                    && self.is_nonneg_float_g(*b, next, guard))
                    || (self.sum_of_squares_contains(*b, comp, next, guard)
                        && self.is_nonneg_float_g(*a, next, guard))
            }
            Op::Call(_, args) => {
                let Some((_, code)) = args.first().and_then(|&x| self.int_k(x)) else {
                    return false;
                };
                match (code, &args[1..]) {
                    (46, [a, b, c]) if self.same_float_val_g(*a, *b, guard) => {
                        (same_mag(*a) && self.is_nonneg_float_g(*c, next, guard))
                            || self.sum_of_squares_contains(*c, comp, next, guard)
                    }
                    (35, [a, b]) => {
                        (self.sum_of_squares_contains(*a, comp, next, guard)
                            && self.is_nonneg_float_g(*b, next, guard))
                            || (self.sum_of_squares_contains(*b, comp, next, guard)
                                && self.is_nonneg_float_g(*a, next, guard))
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Recognizes a legacy-mul-guarded normalized vector component:
    /// `select(comp == 0 || min(|comp|, |rsq|) == 0, 0.0, comp * rsqrt(dot))` where `dot` is a
    /// sum of non-negative terms containing `comp * comp`, returning `Some((comp, dot))`.
    fn guarded_normalize_parts(
        &self,
        cond: V,
        t_val: V,
        f_val: V,
        guard: Option<Guard>,
    ) -> Option<(V, V)> {
        if self.float_k(t_val) != Some(0.0) {
            return None;
        }
        let pf = self.peel_guarded_float(f_val, guard);
        let V::Inst(fi) = pf else { return None };
        let Op::Bin(Bin::Mul, x, y, _) = &self.insts[fi as usize].op else {
            return None;
        };
        let rsqrt_arg = |u: V| -> Option<V> {
            let pu = self.peel_guarded_float(u, guard);
            let V::Inst(ui) = pu else { return None };
            let Op::Call(_, args) = &self.insts[ui as usize].op else { return None };
            if args.len() == 2 && self.int_k(args[0]).is_some_and(|(_, c)| c == 25) {
                Some(args[1])
            } else {
                None
            }
        };
        let (comp, dot) = if let Some(dot) = rsqrt_arg(*y) {
            (*x, dot)
        } else if let Some(dot) = rsqrt_arg(*x) {
            (*y, dot)
        } else {
            return None;
        };
        // Verify `cond` forces 0.0 whenever `comp == 0.0`.
        let V::Inst(ci) = cond else { return None };
        let Op::Cmp(pred::OEQ, lhs, rhs) = &self.insts[ci as usize].op else {
            return None;
        };
        let tested = if self.float_k(*rhs) == Some(0.0) {
            *lhs
        } else if self.float_k(*lhs) == Some(0.0) {
            *rhs
        } else {
            return None;
        };
        let covers_comp = |u: V| -> bool {
            if self.same_float_val_g(u, comp, guard) {
                return true;
            }
            let pu = self.peel_guarded_float(u, guard);
            let V::Inst(ui) = pu else { return false };
            match &self.insts[ui as usize].op {
                Op::Call(_, a) if a.len() == 2 && self.int_k(a[0]).is_some_and(|(_, c)| c == 6) => {
                    self.same_float_val_g(a[1], comp, guard)
                }
                _ => false,
            }
        };
        let cond_ok = if covers_comp(tested) {
            true
        } else if let V::Inst(ti) = self.peel_guarded_float(tested, guard) {
            match &self.insts[ti as usize].op {
                Op::Call(_, a) if a.len() == 3 && self.int_k(a[0]).is_some_and(|(_, c)| c == 36) => {
                    covers_comp(a[1]) || covers_comp(a[2])
                }
                _ => false,
            }
        } else {
            false
        };
        if cond_ok && self.sum_of_squares_contains(dot, comp, 10, guard) {
            Some((comp, dot))
        } else {
            None
        }
    }

    /// True iff `OEQ(asked, 0.0)` holds whenever `target == 0.0`: matches `target`, `|target|`,
    /// or `FMin(p, q)` where one arm covers `target`/`|target|` and the other is provably
    /// non-negative (as emitted by `Lower::legacy_mul`).
    fn zero_guard_covers(&self, asked: V, target: V, guard: Option<Guard>) -> bool {
        let is_target_or_abs = |v: V| -> bool {
            let pv = self.peel_guarded_float(v, guard);
            if self.same_float_val_g(pv, target, guard) {
                return true;
            }
            let V::Inst(vi) = pv else { return false };
            matches!(
                &self.insts[vi as usize].op,
                Op::Call(_, args)
                    if args.len() == 2
                        && self.int_k(args[0]).is_some_and(|(_, c)| c == 6)
                        && self.same_float_val_g(args[1], target, guard)
            )
        };
        if is_target_or_abs(asked) {
            return true;
        }
        let pa = self.peel_guarded_float(asked, guard);
        let V::Inst(ai) = pa else { return false };
        if let Op::Call(_, args) = &self.insts[ai as usize].op
            && args.len() == 3
            && self.int_k(args[0]).is_some_and(|(_, c)| c == 36)
        {
            return (is_target_or_abs(args[1]) && self.is_nonneg_float_g(args[2], 4, guard))
                || (is_target_or_abs(args[2]) && self.is_nonneg_float_g(args[1], 4, guard));
        }
        false
    }

    /// Recognizes finite `pow(u, k)` lowered as `Exp2(Mul(Log2(u), k))` (plain or legacy-mul
    /// guarded) where `u` is clean non-negative and either:
    /// - `u <= 1.0` and `k >= 0` (guarded `0 * -Inf = 0` on `k` or `u`) or `k >= 1e-6` (plain `mul`), OR
    /// - `k` is a finite constant in `(0.0, 0.98]` (e.g. sRGB gamma `1/2.2`, `0.5`, `0.25`) so
    ///   `k * log2(u) <= 125.44 < 128` for every finite non-negative `u`.
    fn is_finite_pow_exp_arg(
        &self,
        x: V,
        depth: u32,
        guard: Option<Guard>,
        visit: &mut NonfiniteVisit,
    ) -> bool {
        let px = self.peel_guarded_float(x, guard);
        let V::Inst(xi) = px else { return false };
        let (mul_v, guarded_var) = match &self.insts[xi as usize].op {
            Op::Bin(Bin::Mul, _, _, _) => (px, None),
            Op::Select(cond, t_val, f_val) if self.float_k(*t_val) == Some(0.0) => {
                // `select(eq(asked, 0), 0.0, fmul(a, b))`
                let V::Inst(ci) = *cond else { return false };
                let Op::Cmp(pred::OEQ, lhs, rhs) = &self.insts[ci as usize].op else {
                    return false;
                };
                let asked = if self.float_k(*lhs) == Some(0.0) {
                    *rhs
                } else if self.float_k(*rhs) == Some(0.0) {
                    *lhs
                } else {
                    return false;
                };
                (self.peel_guarded_float(*f_val, guard), Some(asked))
            }
            _ => return false,
        };
        let V::Inst(mi) = mul_v else { return false };
        let Op::Bin(Bin::Mul, a, b, _) = &self.insts[mi as usize].op else {
            return false;
        };
        let log2_arg = |u: V| -> Option<V> {
            let pu = self.peel_guarded_float(u, guard);
            let V::Inst(ui) = pu else { return None };
            let Op::Call(_, args) = &self.insts[ui as usize].op else { return None };
            if args.len() == 2 && self.int_k(args[0]).is_some_and(|(_, c)| c == 23) {
                Some(args[1])
            } else {
                None
            }
        };
        let (u, k) = if let Some(u) = log2_arg(*a) {
            (u, *b)
        } else if let Some(u) = log2_arg(*b) {
            (u, *a)
        } else {
            return false;
        };
        if !self.is_nonneg_float_g(u, 6, guard) {
            return false;
        }
        let guarded_zero = guarded_var.is_some_and(|asked| {
            self.zero_guard_covers(asked, k, guard) || self.zero_guard_covers(asked, u, guard)
        });
        // Check range predicates before mutating `visit`, and rollback `visit` if speculative
        // operand checks fail so tainted nodes never leak into `visit.seen`.
        let range_ok = (self.is_upper_bounded_le_g(u, 1.0, 6, guard)
            && ((guarded_zero && self.is_nonneg_float_g(k, 6, guard))
                || self.is_lower_bounded_ge_g(k, 1e-6, 6, guard)))
            || self
                .float_k(self.peel_guarded_float(k, guard))
                .is_some_and(|kk| kk > 0.0 && kk <= 0.98);
        if !range_ok {
            return false;
        }
        let mark = visit.mark();
        if self.may_produce_nonfinite_inner(u, depth, guard, visit)
            || self.may_produce_nonfinite_inner(k, depth, guard, visit)
        {
            visit.rollback(mark);
            return false;
        }
        true
    }

    /// Exception-source non-finiteness taint for float value `v` (`VICTORY_FAST_LEGACY_MUL=3`):
    /// returns `true` when `v` may transitively derive from an IEEE exception-producing op
    /// (`fdiv`/`rcp`, `tan` 14, `acos`/`asin`/`atan` 15..=17, `hcos`/`hsin`/`htan` 18..=20,
    /// `exp` 21, `log` 23, `sqrt` 24, `rsq` 25, or a non-finite constant) or hits the search
    /// budget. Safe-domain clamped ops (`Sqrt(>=0)`, `Rsqrt(>=1e-30)`, `Exp(<=126)`,
    /// `FDiv(clean, >=1e-18)`) propagate cleanliness rather than taint. Ordinary shader inputs,
    /// CBVs, textures, and buffers are treated as finite unless combined with a tainted op;
    /// `Saturate` (7), `bounded` values, and integer-to-float casts clear taint.
    ///
    /// When `guard` is `Some(g)` (the consumer writes only lanes where `g` holds), matching
    /// `Select(g, active, _)` nodes skip the dead inactive arm within the same lane and loop
    /// iteration (`guard` is cleared across every `Phi` and cross-lane wave/quad op).
    pub(crate) fn may_produce_nonfinite(&self, v: V, depth: u32, guard: Option<V>) -> bool {
        self.may_produce_nonfinite_g(v, depth, guard.map(|cond| Guard { cond, want: true }))
    }

    fn may_produce_nonfinite_g(&self, v: V, depth: u32, guard: Option<Guard>) -> bool {
        if let Some(k) = self.float_k(v) {
            return !k.is_finite();
        }
        if !matches!(v, V::Inst(_)) {
            return false;
        }
        let mut visit = NonfiniteVisit::new();
        self.may_produce_nonfinite_inner(v, depth, guard, &mut visit)
    }

    /// Rollback-safe check of `Select(c, a, b)` arms when `guard` does not already match `c`:
    /// first checks each arm under `guard`; if `tight` and an arm appears tainted, rolls back
    /// `visit` and retries that arm once under `Guard { cond: c, want }` within `MAX_REFINES`.
    fn select_arms_tainted(
        c: V,
        a: V,
        b: V,
        next: u32,
        guard: Option<Guard>,
        tight: bool,
        visit: &mut NonfiniteVisit,
        mut check_arm: impl FnMut(V, u32, Option<Guard>, &mut NonfiniteVisit) -> bool,
    ) -> bool {
        let mut arm_ok = |arm: V, want: bool| -> bool {
            let mark = visit.mark();
            if !check_arm(arm, next, guard, visit) {
                return true;
            }
            visit.rollback(mark);
            if !tight || !matches!(c, V::Inst(_)) || visit.refines >= NonfiniteVisit::MAX_REFINES {
                return false;
            }
            let refined = Some(Guard { cond: c, want });
            if refined == guard {
                return false;
            }
            visit.refines += 1;
            let mark2 = visit.mark();
            if !check_arm(arm, next, refined, visit) {
                return true;
            }
            visit.rollback(mark2);
            false
        };
        !(arm_ok(a, true) && arm_ok(b, false))
    }

    fn may_produce_nonfinite_inner(
        &self,
        v: V,
        depth: u32,
        guard: Option<Guard>,
        visit: &mut NonfiniteVisit,
    ) -> bool {
        if let Some(k) = self.float_k(v) {
            return !k.is_finite();
        }
        let V::Inst(i) = v else { return false };
        match visit.enter(0, guard, i) {
            VisitEnter::AlreadySeen => return false,
            VisitEnter::Exhausted => return true,
            VisitEnter::Proceed => {}
        }
        let Some(next) = depth.checked_sub(1) else {
            return true;
        };
        if self.bounded(v, next.min(6)).is_some() {
            return false;
        }
        let tight = true;
        match &self.insts[i as usize].op {
            Op::Cast(Cast::UiToFp | Cast::SiToFp, _) => false,
            Op::Cast(Cast::FpTrunc, _) => true,
            Op::Cast(Cast::Bitcast, x) => {
                let d = if tight { depth } else { next };
                let ty = self.type_of(v);
                if matches!(self.types[ty.0 as usize], TypeDef::Half) {
                    self.may_produce_nonfinite_f16_bits(*x, d, guard, visit)
                } else {
                    self.may_produce_nonfinite_bits(*x, ty, d, guard, visit)
                }
            }
            Op::Bin(Bin::SDiv, a, b, _) => {
                let safe_denom = self.is_lower_bounded_ge_g(*b, 1e-18, 6, guard)
                    || (tight && self.is_nonzero_float_g(*b, 4, guard));
                if safe_denom {
                    self.may_produce_nonfinite_inner(*a, next, guard, visit)
                        || self.may_produce_nonfinite_inner(*b, next, guard, visit)
                } else {
                    true
                }
            }
            Op::Bin(Bin::UDiv | Bin::URem, _, _, _) => true,
            Op::Bin(Bin::Add | Bin::Sub | Bin::Mul, a, b, _) => {
                self.may_produce_nonfinite_inner(*a, next, guard, visit)
                    || self.may_produce_nonfinite_inner(*b, next, guard, visit)
            }
            Op::Select(c, a, b) => {
                if guard == Some(Guard { cond: *c, want: true }) {
                    let d = if tight { depth } else { next };
                    self.may_produce_nonfinite_inner(*a, d, guard, visit)
                } else if guard == Some(Guard { cond: *c, want: false }) {
                    let d = if tight { depth } else { next };
                    self.may_produce_nonfinite_inner(*b, d, guard, visit)
                } else {
                    if tight
                        && let Some((comp, dot)) = self.guarded_normalize_parts(*c, *a, *b, guard)
                    {
                        return self.may_produce_nonfinite_inner(comp, next, guard, visit)
                            || self.may_produce_nonfinite_inner(dot, next, guard, visit);
                    }
                    Self::select_arms_tainted(*c, *a, *b, next, guard, tight, visit, |arm, d, g, vis| {
                        self.may_produce_nonfinite_inner(arm, d, g, vis)
                    })
                }
            }
            // Clear `guard` across `Phi`: loop-carried incoming values may come from an earlier
            // iteration where a loop-varying guard condition held a different value.
            Op::Phi(inc) => inc
                .iter()
                .any(|&(x, _)| x != v && self.may_produce_nonfinite_inner(x, next, None, visit)),
            Op::Call(_, args) => {
                let Some((_, code)) = args.first().and_then(|&x| self.int_k(x)) else {
                    return false;
                };
                match (code, &args[1..]) {
                    // Saturate clamps NaN -> 0 and +/-Inf -> 0/1.
                    (7, [_]) => false,
                    // Sqrt(x) on provably non-negative clean input cannot produce NaN/Inf.
                    (24, [x]) => {
                        if self.is_nonneg_float_g(*x, 6, guard) {
                            self.may_produce_nonfinite_inner(*x, next, guard, visit)
                        } else {
                            true
                        }
                    }
                    // Rsqrt(x) on provably positive clean input cannot produce Inf/NaN.
                    (25, [x]) => {
                        if self.is_lower_bounded_ge_g(*x, 1e-30, 6, guard)
                            || (tight && self.guard_implies_rel(guard, *x, GuardReq::Pos))
                        {
                            self.may_produce_nonfinite_inner(*x, next, guard, visit)
                        } else {
                            true
                        }
                    }
                    // Exp2(x) when x <= 126.0 (or x = -nonneg, or bounded pow(u, k)) cannot overflow.
                    (21, [x]) => {
                        if tight {
                            if self.is_finite_pow_exp_arg(*x, next, guard, visit) {
                                return false;
                            }
                            if self.is_upper_bounded_le_g(*x, 126.0, 6, guard) {
                                return self.may_produce_nonfinite_inner(*x, next, guard, visit);
                            }
                            return true;
                        }
                        let px = self.peel_guarded_float(*x, guard);
                        let safe = match px {
                            V::Inst(xi) => match &self.insts[xi as usize].op {
                                Op::Bin(Bin::Sub, z, y, _)
                                    if self.float_k(*z) == Some(0.0)
                                        && self.is_nonneg_float_g(*y, 6, guard) =>
                                {
                                    true
                                }
                                Op::Call(_, ca)
                                    if ca.first().and_then(|&c| self.int_k(c)).is_some_and(|(_, c)| c == 36)
                                        && ca.len() == 3 =>
                                {
                                    self.float_k(ca[2]).is_some_and(|k| k.is_finite() && k <= 126.0)
                                        || self.float_k(ca[1]).is_some_and(|k| k.is_finite() && k <= 126.0)
                                }
                                _ => false,
                            },
                            _ => false,
                        };
                        if safe {
                            self.may_produce_nonfinite_inner(*x, next, guard, visit)
                        } else {
                            true
                        }
                    }
                    // Tan (14), Acos/Asin/Atan (15..=17), Hcos/Hsin/Htan (18..=20), Log (23).
                    (14..=20 | 23, _) => true,
                    // FAbs (6), Cos (12), Sin (13), Frc (22), Round* (26..=29).
                    (6 | 12 | 13 | 22 | 26..=29, [x]) => {
                        self.may_produce_nonfinite_inner(*x, next, guard, visit)
                    }
                    // FMax (35) / FMin (36).
                    (35 | 36, [a, b]) => {
                        self.may_produce_nonfinite_inner(*a, next, guard, visit)
                            || self.may_produce_nonfinite_inner(*b, next, guard, visit)
                    }
                    // FMad (46).
                    (46, [a, b, c]) => {
                        self.may_produce_nonfinite_inner(*a, next, guard, visit)
                            || self.may_produce_nonfinite_inner(*b, next, guard, visit)
                            || self.may_produce_nonfinite_inner(*c, next, guard, visit)
                    }
                    // Cross-lane derivatives (83..=86) and wave/quad ops (117..=119, 121..=123):
                    // clear `guard` because source lanes may not satisfy the consumer's EXEC guard.
                    (83..=86 | 117 | 118 | 119 | 121 | 122 | 123, [x, ..]) => {
                        self.may_produce_nonfinite_inner(*x, next, None, visit)
                    }
                    // LegacyF16ToF32 (131): preserve taint from `FpTrunc` / `LegacyF32ToF16`
                    // overflow or non-finite f16 bit literals while treating clean f16 loads as finite.
                    (131, [x]) => self.may_produce_nonfinite_f16_bits(*x, next, guard, visit),
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Exception-source non-finiteness taint carried through integer bit-representation ops
    /// (`Bitcast`, `Select` from EXEC-guarded writes / `v_cndmask_b32`, `Phi` across CFG merges,
    /// sign/abs bit masks, non-finite `i32` constants, and wave/quad lane reads).
    fn may_produce_nonfinite_bits(
        &self,
        bits: V,
        float_ty: Ty,
        depth: u32,
        guard: Option<Guard>,
        visit: &mut NonfiniteVisit,
    ) -> bool {
        if let Some((w, k)) = self.int_k(bits) {
            return w == 32 && !f32::from_bits(k as u32).is_finite();
        }
        let V::Inst(j) = bits else { return false };
        match visit.enter(1, guard, j) {
            VisitEnter::AlreadySeen => return false,
            VisitEnter::Exhausted => return true,
            VisitEnter::Proceed => {}
        }
        let Some(next) = depth.checked_sub(1) else {
            return true;
        };
        let tight = true;
        match &self.insts[j as usize].op {
            Op::Cast(Cast::Bitcast, y) if self.type_of(*y) == float_ty => {
                let d = if tight { depth } else { next };
                self.may_produce_nonfinite_inner(*y, d, guard, visit)
            }
            Op::Select(c, a, b) => {
                if guard == Some(Guard { cond: *c, want: true }) {
                    let d = if tight { depth } else { next };
                    self.may_produce_nonfinite_bits(*a, float_ty, d, guard, visit)
                } else if guard == Some(Guard { cond: *c, want: false }) {
                    let d = if tight { depth } else { next };
                    self.may_produce_nonfinite_bits(*b, float_ty, d, guard, visit)
                } else {
                    Self::select_arms_tainted(*c, *a, *b, next, guard, tight, visit, |arm, d, g, vis| {
                        self.may_produce_nonfinite_bits(arm, float_ty, d, g, vis)
                    })
                }
            }
            Op::Phi(inc) => inc.iter().any(|&(u, _)| {
                u != bits && self.may_produce_nonfinite_bits(u, float_ty, next, None, visit)
            }),
            Op::Bin(Bin::And, a, b, _) => {
                // Clearing bits via a constant mask (e.g. `0x7fff_ffff` abs) cannot synthesize Inf/NaN.
                let check = |u: V, v: &mut NonfiniteVisit| {
                    self.int_k(u).is_none()
                        && self.may_produce_nonfinite_bits(u, float_ty, next, guard, v)
                };
                check(*a, visit) || check(*b, visit)
            }
            Op::Bin(Bin::Xor | Bin::Or, a, b, _) => {
                // Only sign-bit / no-op constant masks (`0` or `0x8000_0000`) cannot synthesize
                // exponent-all-ones (Inf/NaN); propagate taint from the other operand.
                let sign_only = |u: V| self.int_k(u).is_some_and(|(_, k)| k == 0 || k == 0x8000_0000);
                if sign_only(*a) {
                    self.may_produce_nonfinite_bits(*b, float_ty, next, guard, visit)
                } else if sign_only(*b) {
                    self.may_produce_nonfinite_bits(*a, float_ty, next, guard, visit)
                } else {
                    true
                }
            }
            Op::Call(_, args) => match args.first().and_then(|&c| self.int_k(c)) {
                // Cross-lane wave/quad reads (117, 118, 119, 121, 122, 123): clear `guard` so
                // inactive-lane values cannot be pruned by the consumer's EXEC guard.
                Some((_, 117 | 118 | 119 | 121 | 122 | 123)) if args.len() >= 2 => {
                    self.may_produce_nonfinite_bits(args[1], float_ty, next, None, visit)
                }
                _ => false,
            },
            _ => false,
        }
    }

    /// Exception-source non-finiteness taint carried through low-16-bit f16 integer
    /// bit-representations into `dx.op.legacyF16ToF32` (opcode `131`) or native `half` bitcasts,
    /// catching `FpTrunc` (`v_cvt_f16_f32`) / `LegacyF32ToF16` (`130`) overflow (> 65504 -> +Inf),
    /// packed high-half reads (`LShr(_, 16)`), and non-finite f16 bit literals while keeping plain
    /// f16 loads clean. Unknown integer/bit operations default conservatively to tainted (`true`).
    fn may_produce_nonfinite_f16_bits(
        &self,
        bits: V,
        depth: u32,
        guard: Option<Guard>,
        visit: &mut NonfiniteVisit,
    ) -> bool {
        if let Some((_, k)) = self.int_k(bits) {
            return ((k as u32) & 0x7c00) == 0x7c00;
        }
        let V::Inst(j) = bits else { return false };
        match visit.enter(2, guard, j) {
            VisitEnter::AlreadySeen => return false,
            VisitEnter::Exhausted => return true,
            VisitEnter::Proceed => {}
        }
        let Some(next) = depth.checked_sub(1) else {
            return true;
        };
        let tight = true;
        match &self.insts[j as usize].op {
            Op::Cast(Cast::Bitcast, y) => match self.types[self.type_of(*y).0 as usize] {
                TypeDef::Half => self.may_produce_nonfinite_inner(*y, next, guard, visit),
                TypeDef::Float => true,
                _ => self.may_produce_nonfinite_f16_bits(*y, next, guard, visit),
            },
            Op::Cast(Cast::Trunc, inner) => {
                self.may_produce_nonfinite_f16_bits(*inner, next, guard, visit)
            }
            Op::Cast(Cast::ZExt, inner) => {
                if self.int_bits(self.type_of(*inner)).is_some_and(|w| w < 15) {
                    false
                } else {
                    self.may_produce_nonfinite_f16_bits(*inner, next, guard, visit)
                }
            }
            Op::Cast(Cast::SExt, inner) => {
                if self.int_bits(self.type_of(*inner)).is_some_and(|w| w < 16) {
                    true
                } else {
                    self.may_produce_nonfinite_f16_bits(*inner, next, guard, visit)
                }
            }
            Op::Select(c, a, b) => {
                if guard == Some(Guard { cond: *c, want: true }) {
                    let d = if tight { depth } else { next };
                    self.may_produce_nonfinite_f16_bits(*a, d, guard, visit)
                } else if guard == Some(Guard { cond: *c, want: false }) {
                    let d = if tight { depth } else { next };
                    self.may_produce_nonfinite_f16_bits(*b, d, guard, visit)
                } else {
                    Self::select_arms_tainted(*c, *a, *b, next, guard, tight, visit, |arm, d, g, vis| {
                        self.may_produce_nonfinite_f16_bits(arm, d, g, vis)
                    })
                }
            }
            Op::Phi(inc) => inc.iter().any(|&(u, _)| {
                u != bits && self.may_produce_nonfinite_f16_bits(u, next, None, visit)
            }),
            Op::Bin(Bin::And, a, b, _) => {
                let clears_exp = |u: V| self.int_k(u).is_some_and(|(_, k)| ((k as u32) & 0x7c00) != 0x7c00);
                if clears_exp(*a) || clears_exp(*b) {
                    return false;
                }
                let check = |u: V, v: &mut NonfiniteVisit| {
                    self.int_k(u).is_none()
                        && self.may_produce_nonfinite_f16_bits(u, next, guard, v)
                };
                check(*a, visit) || check(*b, visit)
            }
            Op::Bin(Bin::Or, a, b, _) => {
                // `low_half` / `write_half` packs `Or(And(prev, 0xffff_0000), low_f16)` and
                // `Or(low_f16, Shl(hi_f16, 16))`: skip whichever side has provably zero low-16
                // bits, or handle sign-only constant masks; overlapping non-zero halves stay tainted.
                let low_zero = |u: V| (self.known_zero_bits(u, 32, 4) & 0xffff) == 0xffff;
                let sign_only = |u: V| {
                    self.int_k(u)
                        .is_some_and(|(_, k)| matches!((k as u32) & 0xffff, 0 | 0x8000))
                };
                if low_zero(*a) || sign_only(*a) {
                    self.may_produce_nonfinite_f16_bits(*b, next, guard, visit)
                } else if low_zero(*b) || sign_only(*b) {
                    self.may_produce_nonfinite_f16_bits(*a, next, guard, visit)
                } else {
                    true
                }
            }
            Op::Bin(Bin::Xor, a, b, _) => {
                let sign_only = |u: V| {
                    self.int_k(u)
                        .is_some_and(|(_, k)| matches!((k as u32) & 0xffff, 0 | 0x8000))
                };
                if sign_only(*a) {
                    self.may_produce_nonfinite_f16_bits(*b, next, guard, visit)
                } else if sign_only(*b) {
                    self.may_produce_nonfinite_f16_bits(*a, next, guard, visit)
                } else {
                    true
                }
            }
            Op::Bin(Bin::LShr, x, sh, _) => match self.int_k(*sh) {
                Some((_, 16)) => self.may_produce_nonfinite_f16_high_bits(*x, next, guard, visit),
                Some((_, 0)) => self.may_produce_nonfinite_f16_bits(*x, next, guard, visit),
                Some((32, s)) if s >= 22 => false,
                _ => true,
            },
            Op::Bin(Bin::Shl, x, sh, _) => match self.int_k(*sh) {
                Some((_, 0)) => self.may_produce_nonfinite_f16_bits(*x, next, guard, visit),
                Some((_, s)) if s >= 16 => false,
                _ => true,
            },
            Op::Extract(..) | Op::Load(..) | Op::Cmp(..) => false,
            Op::Call(_, args) => match args.first().and_then(|&c| self.int_k(c)) {
                // LegacyF32ToF16 (130) can overflow > 65504 to +Inf.
                Some((_, 130)) => true,
                // Cross-lane wave/quad reads (117, 118, 119, 121, 122, 123): clear `guard`.
                Some((_, 117 | 118 | 119 | 121 | 122 | 123)) if args.len() >= 2 => {
                    self.may_produce_nonfinite_f16_bits(args[1], next, None, visit)
                }
                _ => false,
            },
            _ => true,
        }
    }

    /// Companion to [`Self::may_produce_nonfinite_f16_bits`] tracking the **high 16 bits**
    /// (`bits 16..32`) of a packed 32-bit integer register (read via `LShr(_, 16)` in `half_src`,
    /// `v_pack_b32_f16`, `v_fmac_f16`, and `d16` image stores; written via `Or(low, Shl(hi, 16))`
    /// in `write_half`, `v_fma_mixhi_f16`, `v_cvt_pkrtz_f16_f32`, and `v_pack_b32_f16`).
    fn may_produce_nonfinite_f16_high_bits(
        &self,
        bits: V,
        depth: u32,
        guard: Option<Guard>,
        visit: &mut NonfiniteVisit,
    ) -> bool {
        if let Some((_, k)) = self.int_k(bits) {
            return (((k as u32) >> 16) & 0x7c00) == 0x7c00;
        }
        let V::Inst(j) = bits else { return false };
        match visit.enter(3, guard, j) {
            VisitEnter::AlreadySeen => return false,
            VisitEnter::Exhausted => return true,
            VisitEnter::Proceed => {}
        }
        let Some(next) = depth.checked_sub(1) else {
            return true;
        };
        let tight = true;
        match &self.insts[j as usize].op {
            Op::Bin(Bin::Shl, y, sh, _) => match self.int_k(*sh) {
                Some((_, 16)) => self.may_produce_nonfinite_f16_bits(*y, next, guard, visit),
                Some((_, 0)) => self.may_produce_nonfinite_f16_high_bits(*y, next, guard, visit),
                _ => true,
            },
            Op::Bin(Bin::LShr, y, sh, _) => match self.int_k(*sh) {
                Some((_, 0)) => self.may_produce_nonfinite_f16_high_bits(*y, next, guard, visit),
                Some((32, s)) if s >= 6 => false,
                _ => true,
            },
            Op::Bin(Bin::And, a, b, _) => {
                let clears_exp =
                    |u: V| self.int_k(u).is_some_and(|(_, k)| (((k as u32) >> 16) & 0x7c00) != 0x7c00);
                if clears_exp(*a) || clears_exp(*b) {
                    return false;
                }
                let check = |u: V, v: &mut NonfiniteVisit| {
                    self.int_k(u).is_none()
                        && self.may_produce_nonfinite_f16_high_bits(u, next, guard, v)
                };
                check(*a, visit) || check(*b, visit)
            }
            Op::Bin(Bin::Or, a, b, _) => {
                let high_zero = |u: V| (self.known_zero_bits(u, 32, 4) & 0xffff_0000) == 0xffff_0000;
                let sign_only = |u: V| {
                    self.int_k(u)
                        .is_some_and(|(_, k)| matches!((k as u32) >> 16, 0 | 0x8000))
                };
                if high_zero(*a) || sign_only(*a) {
                    self.may_produce_nonfinite_f16_high_bits(*b, next, guard, visit)
                } else if high_zero(*b) || sign_only(*b) {
                    self.may_produce_nonfinite_f16_high_bits(*a, next, guard, visit)
                } else {
                    true
                }
            }
            Op::Bin(Bin::Xor, a, b, _) => {
                let sign_only = |u: V| {
                    self.int_k(u)
                        .is_some_and(|(_, k)| matches!((k as u32) >> 16, 0 | 0x8000))
                };
                if sign_only(*a) {
                    self.may_produce_nonfinite_f16_high_bits(*b, next, guard, visit)
                } else if sign_only(*b) {
                    self.may_produce_nonfinite_f16_high_bits(*a, next, guard, visit)
                } else {
                    true
                }
            }
            Op::Cast(Cast::ZExt, inner) => {
                if self.int_bits(self.type_of(*inner)).is_some_and(|w| w <= 16) {
                    false
                } else {
                    self.may_produce_nonfinite_f16_high_bits(*inner, next, guard, visit)
                }
            }
            Op::Cast(Cast::Bitcast, y) => match self.types[self.type_of(*y).0 as usize] {
                TypeDef::Float => true,
                _ => self.may_produce_nonfinite_f16_high_bits(*y, next, guard, visit),
            },
            Op::Select(c, a, b) => {
                if guard == Some(Guard { cond: *c, want: true }) {
                    let d = if tight { depth } else { next };
                    self.may_produce_nonfinite_f16_high_bits(*a, d, guard, visit)
                } else if guard == Some(Guard { cond: *c, want: false }) {
                    let d = if tight { depth } else { next };
                    self.may_produce_nonfinite_f16_high_bits(*b, d, guard, visit)
                } else {
                    Self::select_arms_tainted(*c, *a, *b, next, guard, tight, visit, |arm, d, g, vis| {
                        self.may_produce_nonfinite_f16_high_bits(arm, d, g, vis)
                    })
                }
            }
            Op::Phi(inc) => inc.iter().any(|&(u, _)| {
                u != bits && self.may_produce_nonfinite_f16_high_bits(u, next, None, visit)
            }),
            Op::Extract(..) | Op::Load(..) | Op::Cmp(..) => false,
            Op::Call(_, args) => match args.first().and_then(|&c| self.int_k(c)) {
                // LegacyF32ToF16 (130) writes only low 16 bits; high 16 bits are zero.
                Some((_, 130)) => false,
                // Cross-lane wave/quad reads (117, 118, 119, 121, 122, 123): clear `guard`.
                Some((_, 117 | 118 | 119 | 121 | 122 | 123)) if args.len() >= 2 => {
                    self.may_produce_nonfinite_f16_high_bits(args[1], next, None, visit)
                }
                _ => false,
            },
            _ => true,
        }
    }

    /// Bits within `mask(bits)` that are provably zero for integer value `v`.
    fn known_zero_bits(&self, v: V, bits: u32, depth: u32) -> u64 {
        let all = mask(bits);
        if let Some((_, k)) = self.int_k(v) {
            return (!k) & all;
        }
        let V::Inst(id) = v else { return 0 };
        let Some(next) = depth.checked_sub(1) else {
            return 0;
        };
        match self.insts[id as usize].op {
            Op::Cast(Cast::ZExt, src) => {
                let Some(sb) = self.int_bits(self.type_of(src)) else {
                    return 0;
                };
                let high_zeros = (!mask(sb)) & all;
                let low_zeros = self.known_zero_bits(src, sb, next) & mask(sb);
                (high_zeros | low_zeros) & all
            }
            Op::Bin(Bin::And, x, y, _) => {
                (self.known_zero_bits(x, bits, next) | self.known_zero_bits(y, bits, next)) & all
            }
            Op::Bin(Bin::Or, x, y, _) => {
                (self.known_zero_bits(x, bits, next) & self.known_zero_bits(y, bits, next)) & all
            }
            Op::Bin(Bin::Shl, x, sh, _) => {
                if let Some((_, s)) = self.int_k(sh)
                    && s < u64::from(bits)
                {
                    let s = s as u32;
                    let low = if s == 0 { 0 } else { mask(s) };
                    ((self.known_zero_bits(x, bits, next) << s) | low) & all
                } else {
                    0
                }
            }
            Op::Bin(Bin::LShr, x, sh, _) => {
                if let Some((_, s)) = self.int_k(sh)
                    && s < u64::from(bits)
                {
                    let s = s as u32;
                    let high = (!mask(bits - s)) & all;
                    ((self.known_zero_bits(x, bits, next) >> s) | high) & all
                } else {
                    0
                }
            }
            Op::Select(_, t, f) => {
                (self.known_zero_bits(t, bits, next) & self.known_zero_bits(f, bits, next)) & all
            }
            _ => 0,
        }
    }

    /// Sound inclusive `[lo, hi]` unsigned range for an `i32` value `v`.
    pub(super) fn unsigned_range_i32(&self, v: V, depth: u32) -> (u32, u32) {
        if let Some((32, k)) = self.int_k(v) {
            let k = k as u32;
            return (k, k);
        }
        let V::Inst(id) = v else {
            return (0, u32::MAX);
        };
        let Some(next) = depth.checked_sub(1) else {
            return (0, u32::MAX);
        };
        match &self.insts[id as usize].op {
            Op::Cast(Cast::ZExt, src) => match self.int_bits(self.type_of(*src)) {
                Some(sb) if sb < 32 => (0, mask(sb) as u32),
                _ => (0, u32::MAX),
            },
            Op::Bin(Bin::And, x, y, _) => {
                let (_, hx) = self.unsigned_range_i32(*x, next);
                let (_, hy) = self.unsigned_range_i32(*y, next);
                let kz = self.known_zero_bits(v, 32, next) as u32;
                (0, hx.min(hy).min(!kz))
            }
            Op::Bin(Bin::LShr, x, sh, _) => {
                if let Some((_, s)) = self.int_k(*sh)
                    && s < 32
                {
                    let (lx, hx) = self.unsigned_range_i32(*x, next);
                    (lx >> s, hx >> s)
                } else {
                    (0, u32::MAX)
                }
            }
            Op::Select(_, t, f) => {
                let (lt, ht) = self.unsigned_range_i32(*t, next);
                let (lf, hf) = self.unsigned_range_i32(*f, next);
                (lt.min(lf), ht.max(hf))
            }
            Op::Call(f, args)
                if self.funcs[*f as usize].name == "dx.op.binary.i32" && args.len() == 3 =>
            {
                match self.int_k(args[0]).map(|k| k.1) {
                    Some(40) => {
                        let (la, ha) = self.unsigned_range_i32(args[1], next);
                        let (lb, hb) = self.unsigned_range_i32(args[2], next);
                        (la.min(lb), ha.min(hb))
                    }
                    Some(39) => {
                        let (la, ha) = self.unsigned_range_i32(args[1], next);
                        let (lb, hb) = self.unsigned_range_i32(args[2], next);
                        (la.max(lb), ha.max(hb))
                    }
                    _ => (0, u32::MAX),
                }
            }
            _ => (0, u32::MAX),
        }
    }

    /// Sound inclusive `[lo, hi]` signed range for an `i32` value `v`.
    pub(super) fn signed_range_i32(&self, v: V, depth: u32) -> (i32, i32) {
        if let Some((32, k)) = self.int_k(v) {
            let k = k as u32 as i32;
            return (k, k);
        }
        let V::Inst(id) = v else {
            return (i32::MIN, i32::MAX);
        };
        let Some(next) = depth.checked_sub(1) else {
            return (i32::MIN, i32::MAX);
        };
        match &self.insts[id as usize].op {
            Op::Cast(Cast::ZExt, src) => match self.int_bits(self.type_of(*src)) {
                Some(sb) if sb < 31 => (0, mask(sb) as i32),
                _ => (i32::MIN, i32::MAX),
            },
            Op::Cast(Cast::SExt, src) => match self.int_bits(self.type_of(*src)) {
                Some(sb) if sb > 0 && sb < 32 => {
                    let hi = ((1i64 << (sb - 1)) - 1) as i32;
                    let lo = -(1i64 << (sb - 1)) as i32;
                    (lo, hi)
                }
                _ => (i32::MIN, i32::MAX),
            },
            Op::Bin(Bin::And, _, _, _) | Op::Bin(Bin::LShr, _, _, _) => {
                let (lo, hi) = self.unsigned_range_i32(v, next);
                if hi <= i32::MAX as u32 {
                    (lo as i32, hi as i32)
                } else {
                    (i32::MIN, i32::MAX)
                }
            }
            Op::Select(_, t, f) => {
                let (lt, ht) = self.signed_range_i32(*t, next);
                let (lf, hf) = self.signed_range_i32(*f, next);
                (lt.min(lf), ht.max(hf))
            }
            Op::Call(f, args)
                if self.funcs[*f as usize].name == "dx.op.binary.i32" && args.len() == 3 =>
            {
                match self.int_k(args[0]).map(|k| k.1) {
                    Some(38) => {
                        let (la, ha) = self.signed_range_i32(args[1], next);
                        let (lb, hb) = self.signed_range_i32(args[2], next);
                        (la.min(lb), ha.min(hb))
                    }
                    Some(37) => {
                        let (la, ha) = self.signed_range_i32(args[1], next);
                        let (lb, hb) = self.signed_range_i32(args[2], next);
                        (la.max(lb), ha.max(hb))
                    }
                    _ => (i32::MIN, i32::MAX),
                }
            }
            _ => (i32::MIN, i32::MAX),
        }
    }
}

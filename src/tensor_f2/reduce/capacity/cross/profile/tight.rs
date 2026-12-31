//! Exactly k active terms are forced when the sum of their upper bounds
//! equals the contraction rank k. For equal factors their total contribution
//! depends only on the chosen summand of the column space, not its basis.
use super::*;

impl State {
    pub(super) fn tight(
        &self,
        t: &TensorF2,
        cap: usize,
        axis: usize,
        tr: &ReductionTree,
        stop: &mut impl FnMut() -> bool,
    ) -> Option<String> {
        let (side, other) = if axis == 0 {
            (&self.a, &self.b)
        } else {
            (&self.b, &self.a)
        };
        let k_self = other.k;
        if !(1..=4).contains(&k_self) || side.upper.iter().sum::<usize>() != k_self {
            return None;
        }
        let goal = cap.checked_sub(k_self)?;
        let other_axis = 1 - axis;
        let m_other = other.mask;
        let cols = &other.cols;
        let assign: Vec<_> = side
            .keys
            .iter()
            .zip(&side.upper)
            .enumerate()
            .filter_map(|(i, (&x, &n))| (n > 0).then_some((i, x, n)))
            .collect();
        let other_vecs = &other.keys;
        let other_upper = &other.upper;
        let open_edge = |is_self: usize, jo_other: usize| -> bool {
            if axis == 0 {
                self.open_ab[is_self][jo_other]
            } else {
                self.open_ab[jo_other][is_self]
            }
        };
        let mut vec_to_other = vec![usize::MAX; 1usize << t.dims[other_axis]];
        for (idx, &v) in other_vecs.iter().enumerate() {
            vec_to_other[v as usize] = idx;
        }
        let mut span = vec![0u32];
        for &v in cols {
            if !span.contains(&v) {
                for j in 0..span.len() {
                    span.push(v ^ span[j]);
                }
            }
        }
        if span.len() != (1 << k_self) {
            return None;
        }
        let mut total_res = 0usize;
        // A distinct term with the opposite active factor requires an
        // open cell. Only a singleton can be its own exception.
        let mut block_subs = Vec::new();

        for (b_idx, &(_, _, mult)) in assign.iter().enumerate() {
            let mut allowed = 0u32;
            for (si, &v) in span.iter().enumerate().skip(1) {
                if !hits(m_other, v) {
                    allowed |= 1u32 << si;
                } else {
                    let jo = vec_to_other[v as usize];
                    if jo != usize::MAX && other_upper[jo] > 0 {
                        let ok = assign.iter().enumerate().all(|(i, &(is2, _, _))| {
                            (i == b_idx && mult == 1) || open_edge(is2, jo)
                        });
                        if ok {
                            allowed |= 1u32 << si;
                        }
                    }
                }
            }
            let subs = enumerate_subspaces(&span, mult, allowed);
            if subs.is_empty() {
                return Some(format!("tight-empty-{axis}"));
            }
            block_subs.push(subs);
        }
        let common_other: Vec<usize> = (0..other_vecs.len())
            .filter(|&jo| other_upper[jo] > 0 && assign.iter().all(|&(is, _, _)| open_edge(is, jo)))
            .collect();
        let common_vecs: Vec<u32> = common_other.iter().map(|&jo| other_vecs[jo]).collect();
        let f_common = annihilator(t.dims[other_axis], &common_vecs);
        let common_cap: usize = common_other.iter().map(|&jo| other_upper[jo]).sum();

        #[allow(clippy::too_many_arguments)]
        fn dfs(
            depth: usize,
            cur_mask: u32,
            vs: &mut Vec<u32>,
            as_v: &mut Vec<u32>,
            t: &TensorF2,
            axis: usize,
            other_axis: usize,
            m_other: u32,
            goal: usize,
            k: usize,
            span: &[u32],
            cols: &[u32],
            assign: &[(usize, u32, usize)],
            block_subs: &[Vec<(u32, Vec<u32>)>],
            f_common: &[u32],
            common_cap: usize,
            tr: &ReductionTree,
            res: &mut usize,
            stop: &mut impl FnMut() -> bool,
        ) -> bool {
            if depth == assign.len() {
                *res += 1;
                if stop() || *res > 4000 {
                    return false;
                }
                let mut ws = [0u32; 4];
                for (c_idx, &col) in cols.iter().enumerate() {
                    let Some(bits) =
                        (0..(1u32 << k)).find(|&m| ones(m).fold(0u32, |s, i| s ^ vs[i]) == col)
                    else {
                        return false;
                    };
                    for i in ones(bits) {
                        ws[i] |= 1u32 << c_idx;
                    }
                }
                let mut residual = t.clone();
                for j in 0..k {
                    let mut term = [0u32; 3];
                    term[axis] = as_v[j];
                    term[other_axis] = vs[j];
                    term[2] = ws[j];
                    residual.toggle(term);
                }
                let k_res_other = contraction_rank(&residual, other_axis, m_other);
                if k_res_other > common_cap || k_res_other > goal {
                    return true;
                }
                if !f_common.is_empty() && k_res_other > 0 {
                    let r_proj = project_axis_forms(&residual, other_axis, f_common);
                    if strictly_exceeds_cap(&r_proj, goal - k_res_other, tr) {
                        return true;
                    }
                }
                strictly_exceeds_cap(&residual, goal, tr)
            } else {
                let x = assign[depth].1;
                for (sub_mask, basis_vecs) in &block_subs[depth] {
                    if (sub_mask & cur_mask) != 1u32 {
                        continue;
                    }
                    let mut nm = cur_mask;
                    for &v in basis_vecs {
                        let prev = nm;
                        for j in 0..span.len() {
                            if (prev >> j) & 1 != 0 {
                                let pos = span.iter().position(|&s| s == (span[j] ^ v)).unwrap();
                                nm |= 1u32 << pos;
                            }
                        }
                    }
                    for &v in basis_vecs {
                        vs.push(v);
                        as_v.push(x);
                    }
                    let ok = dfs(
                        depth + 1,
                        nm,
                        vs,
                        as_v,
                        t,
                        axis,
                        other_axis,
                        m_other,
                        goal,
                        k,
                        span,
                        cols,
                        assign,
                        block_subs,
                        f_common,
                        common_cap,
                        tr,
                        res,
                        stop,
                    );
                    for _ in 0..basis_vecs.len() {
                        vs.pop();
                        as_v.pop();
                    }
                    if !ok {
                        return false;
                    }
                }
                true
            }
        }
        let mut vs = Vec::new();
        let mut as_v = Vec::new();
        if !dfs(
            0,
            1u32,
            &mut vs,
            &mut as_v,
            t,
            axis,
            other_axis,
            m_other,
            goal,
            k_self,
            &span,
            cols,
            &assign,
            &block_subs,
            &f_common,
            common_cap,
            tr,
            &mut total_res,
            stop,
        ) {
            return None;
        }
        Some(format!("tight-{axis}-{k_self}-{total_res}"))
    }
}
fn enumerate_subspaces(span: &[u32], m: usize, allowed_bits: u32) -> Vec<(u32, Vec<u32>)> {
    let mut results = Vec::new();
    let mut seen = BTreeSet::<u32>::new();
    fn dfs(
        span: &[u32],
        m: usize,
        allowed: u32,
        start: usize,
        chosen: &mut Vec<u32>,
        mask: u32,
        seen: &mut BTreeSet<u32>,
        res: &mut Vec<(u32, Vec<u32>)>,
    ) {
        if chosen.len() == m {
            if seen.insert(mask) {
                res.push((mask, chosen.clone()));
            }
            return;
        }
        for idx in start..span.len() {
            if (allowed >> idx) & 1 == 0 || (mask >> idx) & 1 != 0 {
                continue;
            }
            let v = span[idx];
            let mut nm = mask;
            for j in 0..span.len() {
                if (mask >> j) & 1 != 0 {
                    let pos = span.iter().position(|&s| s == (span[j] ^ v)).unwrap();
                    nm |= 1u32 << pos;
                }
            }
            chosen.push(v);
            dfs(span, m, allowed, idx + 1, chosen, nm, seen, res);
            chosen.pop();
        }
    }
    let mut chosen = Vec::new();
    dfs(
        span,
        m,
        allowed_bits,
        1,
        &mut chosen,
        1u32,
        &mut seen,
        &mut results,
    );
    results
}

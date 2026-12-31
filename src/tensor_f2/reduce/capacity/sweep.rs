//! Coordinate covers visit every nonzero kernel. A quotient bound depends
//! only on its kernel, so every contraction on that axis can reuse it.
use super::{Capacity, Decision, Mixed, ReductionTree, TensorF2, contraction, hits};
use crate::tensor_f2::reduce::{
    adaptive::ReductionConfig,
    family::Family,
    lift::{self, Lift},
    rank,
};

impl Capacity {
    pub(in crate::tensor_f2::reduce) fn sweep(
        t: &TensorF2,
        axis: usize,
        cap: usize,
        tree: &ReductionTree,
        infer: bool,
        stop: &mut dyn FnMut() -> bool,
    ) -> Result<Vec<u32>, Decision> {
        let n = t.dims[axis];
        if !(2..=10).contains(&n) || cap == 0 {
            return Err(Decision::Unresolved);
        }
        let cheap = ReductionTree {
            config: ReductionConfig {
                nodes: 4096,
                fail_fast: false,
            },
        };
        let mut table = Self::new(
            &Mixed::fixed(t, &[(axis, 1)]).ok_or(Decision::Unresolved)?,
            cap,
        )
        .ok_or(Decision::Unresolved)?;
        if table.root != *t {
            return Err(Decision::Unresolved);
        }
        for bit in 0..n {
            if stop() {
                return Err(Decision::Unresolved);
            }
            let plan = Mixed::fixed(t, &[(axis, 1 << bit)]).ok_or(Decision::Unresolved)?;
            let family = Family::new(&plan, cap - 1);
            // The first set bit of x identifies its unique owner.
            for i in (0..plan.branches()).step_by(1 << bit) {
                if stop() {
                    return Err(Decision::Unresolved);
                }
                let Some(child) = family.child(i) else {
                    continue;
                };
                let q = child.tensor();
                let mut d = child.inspect(&cheap).decision;
                if d == Decision::Unresolved {
                    d = tree.inspect_cosets(q, cap - 1).decision
                }
                if d == Decision::Excluded {
                    assert!(table.record(&plan, i, cap - 1));
                } else if infer {
                    if let Decision::VerifiedModel(w) = d
                        && let Lift::Verified(v) = lift::model(t, &plan, i, &w, cap, 8192)
                    {
                        assert!(v.len() <= cap && t.verified(&v));
                        return Err(Decision::VerifiedModel(v));
                    }
                    // A model or failed lift alone never lowers a multiplicity.
                    for m in 2..=cap.min(4) {
                        if stop() {
                            return Err(Decision::Unresolved);
                        }
                        if tree.inspect(q, cap - m).decision == Decision::Excluded {
                            assert!(table.record(&plan, i, cap - m));
                            break;
                        }
                    }
                }
            }
        }
        let support: Vec<_> = (1..1u32 << n).filter(|&x| table.upper(x) > 0).collect();
        if infer {
            let mut candidates = vec![];
            for h in 1..1u32 << n {
                if stop() {
                    return Err(Decision::Unresolved);
                }
                let k = contraction(t, axis, h);
                let live = support.iter().copied().filter(|&x| hits(h, x));
                let sum = live
                    .clone()
                    .fold(0usize, |s, x| s.saturating_add(table.upper(x)));
                if sum < k {
                    return Err(Decision::Excluded);
                }
                let tight = k <= 3 && k == sum && live.clone().count() == k;
                if tight || rank(live) < n {
                    candidates.push((!tight, h))
                }
            }
            candidates.sort_unstable();
            for (span, h) in candidates {
                if stop() {
                    return Err(Decision::Unresolved);
                }
                // The residual routines use only the selected form and bounds.
                table.forms[1] = h;
                if (!span && table.tight_cut_until(tree, &[], &mut *stop).is_some())
                    || table.span_cut_until(tree, false, &mut *stop).is_some()
                {
                    return Err(Decision::Excluded);
                }
            }
        }
        Ok(support)
    }
}

#[test]
fn kernel_partition() {
    for n in 2..=10 {
        let mut t = TensorF2::zero([n, n, n]);
        for i in 0..n {
            t.toggle([1 << i; 3]);
        }
        let mut seen = vec![0; 1 << n];
        for bit in 0..n {
            let p = Mixed::fixed(&t, &[(0, 1 << bit)]).unwrap();
            for i in (0..p.branches()).step_by(1 << bit) {
                seen[p.kernel(i).unwrap() as usize] += 1
            }
        }
        assert!(seen[1..].iter().all(|&x| x == 1));
    }
}

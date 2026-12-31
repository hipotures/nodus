//! Try complete single-axis covers of a difficult leaf. Masks only guide
//! the search. A failed lift is never an exclusion of the projected child.
use super::{
    TensorF2,
    adaptive::{Decision, ReductionConfig, ReductionTree},
    capacity::{Capacity, contraction},
    family::Family,
    lift::{self, Lift},
    mixed::Mixed,
};
use crate::tensor_f2::centroid::concise;

impl ReductionTree {
    /// A sparse set of masks suffices to find a proof. Every chosen mask
    /// still requires a complete cover or a certified capacity contradiction.
    pub fn deepen(
        &self,
        t: &TensorF2,
        cap: usize,
        per_axis: usize,
        mut stop: impl FnMut() -> bool,
    ) -> Decision {
        let Some(block) = concise(t) else {
            return Decision::VerifiedModel(vec![]);
        };
        if cap < 2 || stop() {
            return Decision::Unresolved;
        }
        let ct = &block.tensor;
        let cheap = ReductionTree {
            config: ReductionConfig {
                nodes: 4096,
                fail_fast: false,
            },
        };
        let mut masks = vec![];
        for (axis, &n) in ct.dims.iter().enumerate() {
            if !(2..=7).contains(&n) {
                continue;
            }
            let mut candidates = (1..1u32 << n)
                .map(|h| (n, contraction(ct, axis, h), axis, h))
                .collect::<Vec<_>>();
            candidates.sort_unstable();
            masks.extend(candidates.into_iter().take(per_axis));
        }
        masks.sort_unstable();
        'mask: for (_, _, axis, h) in masks {
            if stop() {
                return Decision::Unresolved;
            }
            let Some(plan) = Mixed::fixed(ct, &[(axis, h)]) else {
                continue;
            };
            let Some(mut bounds) = Capacity::new(&plan, cap) else {
                continue;
            };
            let family = Family::new(&plan, cap - 1);
            let mut full = true;
            for i in 0..plan.branches() {
                if stop() {
                    return Decision::Unresolved;
                }
                let Some(child) = family.child(i) else {
                    continue 'mask;
                };
                let mut d = child.inspect(&cheap).decision;
                if d == Decision::Unresolved {
                    d = self.inspect_cosets(child.tensor(), cap - 1).decision;
                }
                if d == Decision::Excluded {
                    assert!(bounds.record(&plan, i, cap - 1));
                    continue;
                }
                full = false;
                if let Decision::VerifiedModel(w) = d {
                    if let Lift::Verified(v) = lift::model(ct, &plan, i, &w, cap, 65536) {
                        let terms = v
                            .into_iter()
                            .map(|x| block.lift_term(x))
                            .collect::<Vec<_>>();
                        assert!(terms.len() <= cap && t.verified(&terms));
                        return Decision::VerifiedModel(terms);
                    }
                }
            }
            if full
                || bounds.inspect(&cheap, 0).is_some()
                || bounds.span_cut_until(&cheap, true, &mut stop).is_some()
                || bounds.tight_cut_until(&cheap, &[], &mut stop).is_some()
            {
                return Decision::Excluded;
            }
        }
        Decision::Unresolved
    }
}

#[test]
fn planted_covers_survive_deepening() {
    let tree = ReductionTree {
        config: ReductionConfig {
            nodes: 500_000,
            fail_fast: true,
        },
    };
    for seed in 1u32..=32 {
        let mut t = TensorF2::zero([4, 5, 6]);
        for i in 1..=8 {
            t.toggle([
                (i * seed) % 15 + 1,
                (i * i + seed) % 31 + 1,
                (seed * 7 + i) % 63 + 1,
            ]);
        }
        for d in [
            tree.inspect_cosets(&t, 8).decision,
            tree.deepen(&t, 8, 2, || false),
        ] {
            if let Decision::VerifiedModel(w) = &d {
                assert!(w.len() <= 8 && t.verified(w));
            }
            assert_ne!(d, Decision::Excluded);
        }
        assert_ne!(tree.deepen(&t, 8, 2, || true), Decision::Excluded);
    }
}

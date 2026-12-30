//! Lifting from a one-step mixed quotient over F2. An incompatible fixed
//! decomposition provides no negative evidence about any other model.
use super::{
    TensorF2, Triple,
    adaptive::{Decision, ReductionTree},
    mixed::{Mixed, project},
    permute, profile,
    subspace::matrix,
};
use crate::tensor_f2::centroid::{Block, concise};

#[derive(Debug, PartialEq, Eq)]
pub enum Lift {
    Verified(Vec<Triple>),
    /// No choice of kernel bits works for this fixed section of the child.
    Incompatible,
    /// Invalid input, unsupported dimensions or exhausted budget.
    Unresolved,
}

fn expand(parent: &Block, t: &TensorF2, w: Vec<Triple>) -> Vec<Triple> {
    let out: Vec<_> = w.into_iter().map(|term| parent.lift_term(term)).collect();
    assert!(t.verified(&out));
    out
}

// Split a matrix into exactly rank(M) pairs by clearing a pivot column.
fn append(mut m: Vec<u32>, kernel: u32, axis: usize, w: &mut Vec<Triple>) {
    while let Some(&v) = m.iter().find(|&&x| x != 0) {
        let bit = 1 << v.trailing_zeros();
        let mut u = 0;
        for (i, x) in m.iter_mut().enumerate() {
            if *x & bit != 0 {
                u |= 1 << i;
                *x ^= v;
            }
        }
        let mut term = [kernel, u, v];
        term.rotate_right(axis);
        w.push(term);
    }
}

#[inline]
fn fits(rows: &[u32], spare: usize) -> bool {
    if spare == 0 {
        return rows.iter().all(|&x| x == 0);
    }
    if spare == 1 {
        // A binary line has exactly one nonzero vector.
        let mut line = 0;
        for &x in rows {
            if x != 0 {
                if line != 0 && x != line {
                    return false;
                }
                line = x;
            }
        }
        return true;
    }
    let mut pivots = [0; 32];
    let mut rank = 0;
    for &row in rows {
        let mut x = row;
        while x != 0 {
            let pivot = &mut pivots[x.trailing_zeros() as usize];
            if *pivot == 0 {
                rank += 1;
                if rank > spare {
                    return false;
                }
                *pivot = x;
                break;
            }
            x ^= *pivot;
        }
    }
    true
}

/// Undo the permutation and both support compressions. With quotient terms
/// fixed, each lifted factor has one free kernel bit. In the section h=0
/// the remaining matrix starts at T(h). Gray traversal toggles one outer
/// product at a time. Any residual rank fitting the spare terms suffices.
pub fn model(
    t: &TensorF2,
    plan: &Mixed,
    index: usize,
    child: &[Triple],
    cap: usize,
    budget: usize,
) -> Lift {
    let Some(kernel) = plan.kernel(index) else {
        return Lift::Unresolved;
    };
    let (axis, h, _) = plan.stages()[0];
    let Some(parent) = concise(t) else {
        return Lift::Unresolved;
    };
    if parent.tensor != plan.root || budget == 0 || child.len() > 32 {
        return Lift::Unresolved;
    }
    let Some(block) = project(&plan.root, axis, h, index) else {
        return Lift::Unresolved;
    };
    let mut order = [0, 1, 2];
    order.sort_by_key(|&a| block.tensor.dims[a]);
    let v = permute(&block.tensor, order);
    if child.iter().any(|term| {
        term.iter()
            .zip(v.dims)
            .any(|(&x, n)| u64::from(x) >= 1u64 << n)
    }) || !v.verified(child)
    {
        return Lift::Unresolved;
    }
    let mut terms = vec![];
    let pivot = 1u32 << h.trailing_zeros();
    for &term in child {
        if term.contains(&0) {
            continue;
        }
        let mut raw = [0; 3];
        for i in 0..3 {
            raw[order[i]] = term[i]
        }
        let mut lifted = block.lift_term(raw);
        let y = lifted[axis];
        let section = (y & (pivot - 1)) | ((y & !(pivot - 1)) << 1);
        lifted[axis] = section | (((section & h).count_ones() & 1) * pivot);
        terms.push(lifted);
    }
    let Some(spare) = cap.checked_sub(terms.len()) else {
        return Lift::Incompatible;
    };
    let mut residual = matrix(
        &permute(&plan.root, [axis, (axis + 1) % 3, (axis + 2) % 3]),
        h,
    );
    for step in 0..1u64 << terms.len() {
        if step >= budget as u64 {
            return Lift::Unresolved;
        }
        if step != 0 {
            let term = &mut terms[step.trailing_zeros() as usize];
            term[axis] ^= kernel;
            for i in super::ones(term[(axis + 1) % 3]) {
                residual[i] ^= term[(axis + 2) % 3];
            }
        }
        if fits(&residual, spare) {
            append(residual, kernel, axis, &mut terms);
            assert!(terms.len() <= cap);
            return Lift::Verified(expand(&parent, t, terms));
        }
    }
    Lift::Incompatible
}

/// Test all branches of a single substitution. Failed lifts only trigger
/// exhaustive completion with one required kernel factor in the *parent*.
/// This includes nonminimal quotient expressions and repeated kernel terms.
/// Exclusion requires every branch. A limit anywhere keeps that branch open.
pub fn cover(
    t: &TensorF2,
    plan: &Mixed,
    cap: usize,
    tree: &ReductionTree,
    mut profiles: usize,
    lifts_per_model: usize,
) -> Decision {
    let Some(parent) = concise(t) else {
        return Decision::Unresolved;
    };
    let &[(axis, _, bits)] = plan.stages() else {
        return Decision::Unresolved;
    };
    if parent.tensor != plan.root || bits >= 7 || cap == 0 || cap > 32 {
        return Decision::Unresolved;
    }
    let mut open = false;
    for i in 0..plan.branches() {
        let Some(child) = plan.child(i) else {
            return Decision::Unresolved;
        };
        match tree.inspect(&child, cap - 1).decision {
            Decision::Excluded => continue,
            Decision::VerifiedModel(w) => {
                if let Lift::Verified(found) = model(t, plan, i, &w, cap, lifts_per_model) {
                    return Decision::VerifiedModel(found);
                }
            }
            Decision::Unresolved => (),
        }
        let (decision, stats) = profile::enumerate(
            &parent.tensor,
            axis,
            cap,
            profiles,
            &[],
            Some(plan.kernel(i).unwrap()),
        );
        profiles -= stats.visited;
        match decision {
            Decision::VerifiedModel(w) => return Decision::VerifiedModel(expand(&parent, t, w)),
            Decision::Unresolved => open = true,
            Decision::Excluded => (),
        }
    }
    if open {
        Decision::Unresolved
    } else {
        Decision::Excluded
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn residual_limits_match_full_rank() {
        for bits in 0..1u32 << 12 {
            let rows = [0, 1, 2, 3].map(|i| ((bits >> (3 * i)) & 7).rotate_right(1));
            let rank = super::super::rank(rows);
            for spare in 0..=4 {
                assert_eq!(fits(&rows, spare), rank <= spare);
            }
        }
        assert!(fits(&[], 0));
        assert!(fits(&[0, u32::MAX, 0, u32::MAX], 1));
        assert!(!fits(&[1, 2, 3, 4], 2));
    }
    #[test]
    fn padded_lift_and_invalid_inputs() {
        let mut t = TensorF2::zero([4, 5, 4]);
        for i in 0..3 {
            t.toggle([(1 << i) | 8, (1 << i) | 16, (1 << i) | 8]);
        }
        let tree = ReductionTree {
            config: Default::default(),
        };
        for axis in 0..3 {
            let p = Mixed::fixed(&t, &[(axis, 7)]).unwrap();
            let child = p.child(0).unwrap();
            let Decision::VerifiedModel(w) = tree.inspect(&child, 2).decision else {
                panic!()
            };
            assert_eq!(model(&t, &p, 0, &w, 3, 0), Lift::Unresolved);
            assert_eq!(model(&t, &p, 0, &[[u32::MAX; 3]], 3, 8), Lift::Unresolved);
            let Lift::Verified(terms) = model(&t, &p, 0, &w, 3, 8) else {
                panic!()
            };
            assert!(terms.len() == 3 && t.verified(&terms));
            assert!(matches!(
                cover(&t, &p, 3, &tree, 0, 8),
                Decision::VerifiedModel(_)
            ));
        }
    }

    #[test]
    fn one_failed_model_is_not_a_branch_exclusion() {
        // Slice one is the identity. Slice zero is a nilpotent. A fixed
        // diagonal decomposition of the identity cannot absorb the latter.
        let t = TensorF2 {
            dims: [2, 3, 3],
            bits: vec![4, 1, 0, 1, 2, 4],
        };
        let p = Mixed::fixed(&t, &[(0, 1)]).unwrap();
        let w = [[1, 1, 1], [1, 2, 2], [1, 4, 4]];
        assert_eq!(model(&t, &p, 0, &w, 4, 1), Lift::Unresolved);
        assert_eq!(model(&t, &p, 0, &w, 4, 8), Lift::Incompatible);
        let alternative = [[1, 1, 5], [1, 5, 4], [1, 2, 2]];
        assert!(matches!(
            model(&t, &p, 0, &alternative, 4, 8),
            Lift::Verified(_)
        ));
        let tree = ReductionTree {
            config: Default::default(),
        };
        assert_eq!(cover(&t, &p, 4, &tree, 0, 0), Decision::Unresolved);
        assert_eq!(cover(&t, &p, 3, &tree, 4096, 4), Decision::Excluded);
        assert!(matches!(
            cover(&t, &p, 4, &tree, 4096, 0),
            Decision::VerifiedModel(_)
        ));
    }
}

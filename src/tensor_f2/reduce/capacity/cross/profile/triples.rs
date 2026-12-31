//! Joint support of three distinct B-active terms. All reductions here
//! remain conditional on the parent. Never export them as grid entries.
use super::*;
use std::collections::BTreeMap;

#[derive(Default, Debug)]
pub struct TripleReport {
    pub classes: usize,
    pub triples: usize,
    pub spans: usize,
    pub rejected: usize,
    pub joint: usize,
    pub joint_rejected: usize,
    pub removed: usize,
    pub limited: bool,
    pub proof: Option<String>,
}

struct Class {
    neighbors: u32,
    members: Vec<usize>,
    capacity: usize,
}

struct Span {
    forms: Vec<u32>,
    outside: u32,
    excluded: [Option<bool>; 4],
}

impl Span {
    fn new(a: &Side, n: usize, common: u32) -> Self {
        let vectors = ones(common).map(|i| a.keys[i]).collect::<Vec<_>>();
        let forms = annihilator(n, &vectors);
        let mut outside = 0;
        for (i, &x) in a.keys.iter().enumerate() {
            if forms.iter().any(|&h| hits(h, x)) {
                outside |= 1 << i;
            }
        }
        Self {
            forms,
            outside,
            excluded: [None; 4],
        }
    }

    fn excludes(
        &mut self,
        t: &TensorF2,
        cap: usize,
        k_a: usize,
        pairs: [u32; 3],
        tr: &ReductionTree,
    ) -> bool {
        // An h-active term outside the triple is in all three neighborhoods.
        // Selected term i only needs the other two edges (same-term exception).
        let exceptions = pairs.iter().filter(|&&m| m & self.outside != 0).count();
        *self.excluded[exceptions].get_or_insert_with(|| {
            let killed = k_a.saturating_sub(exceptions);
            if killed > cap {
                return true;
            }
            !self.forms.is_empty()
                && strictly_exceeds_cap(&project_axis_forms(t, 0, &self.forms), cap - killed, tr)
        })
    }

    fn joint(
        &self,
        t: &TensorF2,
        cap: usize,
        b: &Side,
        ids: [usize; 3],
        tr: &ReductionTree,
    ) -> bool {
        // Projecting by Y deletes all three occurrences, even with repeated
        // factors. All surviving h-active terms are killed by W. Their count
        // is at least the rank of the h contraction modulo Y.
        let ys = ids.map(|i| b.keys[i]);
        let fb = annihilator(t.dims[1], &ys);
        let extra = rank(b.cols.iter().copied().chain(ys)) - (t.dims[1] - fb.len());
        let Some(goal) = cap.checked_sub(3 + extra) else {
            return true;
        };
        project_two_axes(t, &self.forms, &fb)
            .is_some_and(|q| tr.inspect(&q, goal).decision == Decision::Excluded)
    }
}

impl State {
    fn classes(&self) -> Vec<Class> {
        let mut groups = BTreeMap::new();
        for (j, &m) in self.b.upper.iter().enumerate() {
            if m == 0 {
                continue;
            }
            let neighbors = self
                .open_ab
                .iter()
                .enumerate()
                .filter(|(i, row)| self.a.upper[*i] > 0 && row[j])
                .fold(0u32, |mask, (i, _)| mask | (1 << i));
            let c = groups.entry(neighbors).or_insert_with(|| Class {
                neighbors,
                members: vec![],
                capacity: 0,
            });
            c.members.push(j);
            c.capacity += m;
        }
        groups.into_values().collect()
    }

    fn restrict_triples(
        &mut self,
        t: &TensorF2,
        cap: usize,
        tr: &ReductionTree,
        stop: &mut impl FnMut() -> bool,
        report: &mut TripleReport,
    ) -> Option<String> {
        // Side.k is the rank of the opposite contraction.
        if self.a.k < 3 {
            return None;
        }
        let classes = self.classes();
        let n = classes.len();
        report.classes = n;
        if n * (n + 1) * (n + 2) / 6 > 262_144 {
            report.limited = true;
            return None;
        }
        let mut intersections = BTreeMap::new();
        let mut spans = Vec::new();
        let mut by_forms = BTreeMap::new();
        let mut survivors = vec![];
        let mut live = vec![false; n];
        for i in 0..n {
            for j in i..n {
                if stop() {
                    return None;
                }
                for k in j..n {
                    let ids = [i, j, k];
                    if !fits(ids, |p| classes[p].capacity) {
                        continue;
                    }
                    report.triples += 1;
                    let [x, y, z] = ids.map(|p| classes[p].neighbors);
                    let common = x & y & z;
                    let index = *intersections.entry(common).or_insert_with(|| {
                        let span = Span::new(&self.a, t.dims[0], common);
                        // Different intersections can span the same subspace.
                        *by_forms.entry(span.forms.clone()).or_insert_with(|| {
                            spans.push(span);
                            spans.len() - 1
                        })
                    });
                    let span = &mut spans[index];
                    if span.excludes(t, cap, self.b.k, [y & z, x & z, x & y], tr) {
                        report.rejected += 1;
                    } else {
                        survivors.push((ids, index));
                        for p in ids {
                            live[p] = true;
                        }
                    }
                }
            }
        }
        report.spans = spans.len();
        if survivors.is_empty() {
            return Some("triple-span".into());
        }
        // Every occurring active B term can be extended to a triple. A class
        // absent from all surviving triples therefore has zero multiplicity.
        for (c, allowed) in classes.iter().zip(live) {
            if !allowed {
                for &j in &c.members {
                    self.b.upper[j] = 0;
                    report.removed += 1;
                }
            }
        }
        if report.removed > 0 {
            if let Some(reason) = self.bounds(t, cap, tr, stop) {
                return Some(format!("triple-span-{reason}"));
            }
        }
        // Classes group equal neighborhoods only. The joint quotient still
        // needs concrete y values. Skip triples only after all of their
        // members already have support. An incomplete pass removes nothing.
        let mut supported = vec![false; self.b.keys.len()];
        let mut missing = self.b.upper.iter().filter(|&&m| m > 0).count();
        for ([i, j, k], index) in survivors {
            if stop() {
                return None;
            }
            let span = &spans[index];
            for &x in &classes[i].members {
                for &y in &classes[j].members {
                    if i == j && x > y {
                        continue;
                    }
                    for &z in &classes[k].members {
                        if j == k && y > z {
                            continue;
                        }
                        let ids = [x, y, z];
                        if ids.iter().all(|&p| supported[p]) || !fits(ids, |p| self.b.upper[p]) {
                            continue;
                        }
                        if report.joint >= 16_384 {
                            report.limited = true;
                            return None;
                        }
                        if stop() {
                            return None;
                        }
                        report.joint += 1;
                        if span.joint(t, cap, &self.b, ids, tr) {
                            report.joint_rejected += 1;
                        } else {
                            for p in ids {
                                if !supported[p] {
                                    supported[p] = true;
                                    missing -= 1;
                                }
                            }
                            if missing == 0 {
                                return None;
                            }
                        }
                    }
                }
            }
        }
        for (m, ok) in self.b.upper.iter_mut().zip(supported) {
            if *m > 0 && !ok {
                *m = 0;
                report.removed += 1;
            }
        }
        self.bounds(t, cap, tr, stop)
            .map(|r| format!("triple-joint-{r}"))
    }
}

fn fits([x, y, z]: [usize; 3], upper: impl Fn(usize) -> usize) -> bool {
    upper(x) > 0
        && upper(y) > usize::from(x == y)
        && upper(z) > usize::from(z == x) + usize::from(z == y)
}

impl Mixed {
    /// Each excluded cell must prove unrestricted rank above cap - 2.
    /// Only a complete contradiction in report.proof certifies exclusion.
    pub fn triple_cut(
        &self,
        cap: usize,
        mut excluded: impl FnMut(usize, usize) -> bool,
        mut stop: impl FnMut() -> bool,
    ) -> TripleReport {
        let mut report = TripleReport::default();
        let t = &self.root;
        if !(3..=64).contains(&cap)
            || t.dims[0] > 6
            || t.dims[1] > 10
            || t.dims[2] > 20
            || !matches!(
                self.stages(),
                [(0, _, _), (1, _, _)] | [(1, _, _), (0, _, _)]
            )
        {
            return report;
        }
        let tr = ReductionTree {
            config: ReductionConfig {
                nodes: 4096,
                fail_fast: true,
            },
        };
        let Some(grid) = Grid::build_with(self, cap, &mut excluded, &mut stop, Some(&tr)) else {
            return report;
        };
        let mut state = State::new(grid);
        if state.propagate(cap).is_some() || stop() {
            return report;
        }
        let result = state.restrict_triples(t, cap, &tr, &mut stop, &mut report);
        if !stop() {
            report.proof = result;
        }
        report
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor(terms: &[[u32; 3]]) -> TensorF2 {
        let mut t = TensorF2::zero([4, 4, 4]);
        for &term in terms {
            t.toggle(term)
        }
        t
    }

    #[test]
    fn same_term_exceptions_and_repeated_directions() {
        let tr = ReductionTree {
            config: ReductionConfig::default(),
        };
        for repeated in [false, true] {
            let terms = [[1, 1, 1], [2, if repeated { 1 } else { 2 }, 2], [4, 4, 4]];
            let t = tensor(&terms);
            let g = if repeated { 3 } else { 7 };
            let plan = Mixed::fixed(&t, &[(0, 7), (1, g)]).unwrap();
            let a = plan.first().unwrap();
            let b = Mixed::fixed(&plan.root, &[(1, g)]).unwrap();
            let side_a = Side::new(&a, &b, 3).unwrap();
            let side_b = Side::new(&b, &a, 3).unwrap();
            let idx = |v: &Side, x| v.keys.iter().position(|&y| y == x).unwrap();
            let ids = [
                idx(&side_b, 1),
                idx(&side_b, if repeated { 1 } else { 2 }),
                idx(&side_b, if repeated { 2 } else { 4 }),
            ];
            let bits = terms.map(|term| 1 << idx(&side_a, term[0]));
            let common = if repeated { bits[0] | bits[1] } else { 0 };
            let mut span = Span::new(&side_a, plan.root.dims[0], common);
            assert!(!span.excludes(&plan.root, 3, side_b.k, bits, &tr));
            assert!(!span.joint(&plan.root, 3, &side_b, ids, &tr));
            if !repeated {
                assert!(span.excludes(&plan.root, 3, side_b.k, [0; 3], &tr));
            }
        }
        assert!(fits([2, 2, 2], |_| 3));
        assert!(!fits([2, 2, 2], |_| 2));
        assert!(!fits([2, 3, 2], |_| 1));
    }

    #[test]
    fn planted_both_orders_and_compressed_children() {
        let mut seed = 31u32;
        let mut draw = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            1 + (seed >> 8) % 15
        };
        let mut tested = 0;
        for i in 0..96 {
            let mut terms = vec![[1, 1, 1], [2, 2, 2], [4, 4, 4], [8, 8, 8]];
            if i % 2 == 1 {
                terms.push([draw(), draw(), draw()]);
            }
            if i % 3 == 1 {
                terms[1][1] = 1;
            }
            let t = tensor(&terms);
            let masks = [draw(), 15];
            for a in 0..=1 {
                let Some(plan) = Mixed::fixed(&t, &[(a, masks[a]), (1 - a, masks[1 - a])]) else {
                    continue;
                };
                let stride = plan.first().unwrap().branches();
                for cap in terms.len()..=terms.len() + 1 {
                    let report = plan.triple_cut(
                        cap,
                        |x, y| {
                            plan.child(x + stride * y)
                                .is_some_and(|q| flattening_lb(&q) > cap - 2)
                        },
                        || false,
                    );
                    assert!(report.proof.is_none(), "{terms:?} {report:?}");
                    tested += report.joint;
                }
            }
        }
        assert!(tested > 100);
    }

    #[test]
    fn contradictory_neighborhoods_require_complete_enumeration() {
        let t = tensor(&[[1, 1, 1], [2, 2, 2], [4, 4, 4], [8, 8, 8], [15, 15, 15]]);
        let p = Mixed::fixed(&t, &[(1, 15), (0, 15)]).unwrap();
        let stride = p.first().unwrap().branches();
        let cut = |i, j| {
            (i + 8 - j) % 8 >= 4
                && p.child(i + stride * j)
                    .is_some_and(|q| flattening_lb(&q) > 1)
        };
        let r = p.triple_cut(3, cut, || false);
        assert_eq!(r.proof.as_deref(), Some("triple-span"), "{r:?}");
        let mut calls = 0;
        assert!(
            p.triple_cut(3, cut, || {
                calls += 1;
                calls > 10
            })
            .proof
            .is_none()
        );
        assert!(p.triple_cut(3, cut, || true).proof.is_none());
    }
}

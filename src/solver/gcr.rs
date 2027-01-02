//! Flexible GCR keeping the last k directions (truncated GCR, Orthomin(k)).

use super::{
    not_finite, relative, true_residual, true_residual_met, SolveError, SolveInfo, Solver, Stop,
};
use crate::{LinearFn, Vector, C64};

/// GCR with the multigrid has stalled when the largest |r|²/|b|² has fallen by less than
/// `STALL_FACTOR` over the last `STALL_WINDOW` steps (`Gcr::stalling`), in the propagator runs with
/// `Setup.bootstrap_maximum_number_of_rounds` and in HMC. At 24⁴ L_s = 16 (8 configurations, the
/// cycle of 3 rounds) |r|²/|b|² falls by 1800 or more in every 10 steps to 1e-18; the cycles
/// known to stall (2, 4, 5, 6 rounds) level off between 1e-6 and 1e-10 and fall by less than 2.
pub(crate) const STALL_WINDOW: usize = 10;
pub(crate) const STALL_FACTOR: f64 = 10.0;

/// |A M b|²/|b|² above which HMC takes the first step of GCR in full (`Gcr::full_first_step`). At
/// 24⁴, m = 0.001 the solves that stalled had less than 10; 1.5, 2 and 4 gave the same iterations
/// within 0.2% and no stall.
pub(crate) const FULL_STEP_ABOVE: f64 = 2.0;

/// Flexible GCR(k): every step applies the preconditioner once, z = M r, makes q = A z orthogonal
/// to the q of the last `k` steps (and z alike), and minimizes the residual along q.
pub struct Gcr<V> {
    pub stop: Stop,
    pub k: usize,
    /// The pairs (z, q), q = A z normalized, oldest first; one more than `k`.
    pairs: Vec<(V, V)>,
    r: Option<V>,
    /// With `stalling(w, f)`: the solve stops as not converged once the largest |r|²/|b|² of
    /// the vectors has fallen by less than the factor f over the last w steps.
    stall: Option<(usize, f64)>,
    /// With `full_first_step(f)`: x = M b after the first step where |A M b|² > f |b|².
    full_above: Option<f64>,
    /// The last solve stopped for that.
    pub(crate) stalled: bool,
    /// |A M b|²/|b|² of the first vector in the first step of the last solve from x = 0. Far above
    /// 1, the source is near the lowest modes: the cycle solves them but leaves much of the others,
    /// and the step that minimizes the residual hardly moves.
    pub(crate) first_cycle: f64,
    /// Diagnosis: with f, the step after one that removed less than the share f of |r|² takes its
    /// direction from the last q in place of r (the step of Orthodir).
    pub(crate) from_q_below: Option<f64>,
    /// Diagnosis: with `Some`, of every step |A z|²/|v|² and |<v, A z>|²/(|v|²|A z|²) before the
    /// orthogonalization, z = M v, the share of |r|² the step removed, and whether v was q.
    pub(crate) probe: Option<Vec<(f64, f64, f64, bool)>>,
    /// Diagnosis: the number of first residuals whose products are printed, and how one is kept.
    pub(crate) ritz: Option<(usize, KeepOnHost<V>)>,
}

type KeepOnHost<V> = fn(&V) -> Box<dyn Fn() -> V>;

impl<V: Vector> Gcr<V> {
    pub fn new(stop: Stop, k: usize) -> Self {
        Self {
            stop,
            k,
            pairs: Vec::new(),
            r: None,
            stall: None,
            full_above: None,
            stalled: false,
            first_cycle: 0.0,
            from_q_below: crate::diag::from_q(),
            probe: crate::diag::gcr_probe().then(Vec::new),
            ritz: None,
        }
    }

    /// Stop as not converged when the largest |r|²/|b|² has fallen by less than `factor` over
    /// the last `window` steps (`stalled` then says so).
    pub(crate) fn stalling(mut self, window: usize, factor: f64) -> Self {
        self.stall = Some((window, factor));
        self
    }

    /// Take the first step in full, x = M b, where |A M b|² > `above` |b|². The source is then near
    /// the lowest modes. M solves those and adds an error in the higher modes, which the next steps
    /// remove, while the step that minimizes |r| is about |b|²/|A M b|² of M b and leaves the source
    /// as it was.
    pub(crate) fn full_first_step(mut self, above: f64) -> Self {
        self.full_above = Some(above);
        self
    }
}

impl<V: Vector> Solver<V> for Gcr<V> {
    fn solve(
        &mut self,
        a: &mut dyn LinearFn<V>,
        mut m: Option<&mut dyn LinearFn<V>>,
        x: &mut V,
        b: &V,
    ) -> Result<SolveInfo, SolveError> {
        assert!(x.same_shape(b));
        let nv = b.num_vectors();
        if !self.r.as_ref().is_some_and(|r| r.same_shape(b)) {
            self.r = Some(b.zeros_like());
            self.pairs = (0..=self.k)
                .map(|_| (b.zeros_like(), b.zeros_like()))
                .collect();
        }
        let r = self.r.as_mut().expect("made above");
        let minus_one = vec![C64::new(-1.0, 0.0); nv];
        let mut b_norm = vec![0.0; nv];
        b.norm_sqr(&mut b_norm);
        let tol = self.stop.tolerance_sqr;
        // The own tolerance of every vector: `tol`, lowered where the residual of D misses it.
        let check = a.has_true_residual();
        let (mut tols, mut checks) = (vec![tol; nv], 0);
        let limit = self.stop.max_iterations * (self.stop.max_restarts + 1);
        let (mut rr, mut nq, mut residual) = (vec![0.0; nv], vec![0.0; nv], vec![0.0; nv]);
        let mut dots = vec![C64::ZERO; nv];
        let (mut iterations, mut cycles) = (0, 0);
        // The largest |r|²/|b|² before every step, for `stall`.
        let mut largest: Vec<f64> = Vec::new();
        self.stalled = false;
        // Diagnosis: the first residuals, kept on the host.
        let ritz = self.ritz.map_or(0, |(n, _)| n);
        let mut residuals: Vec<Box<dyn Fn() -> V>> = Vec::new();
        loop {
            a.mult_xpay(r, x, &minus_one, b);
            // `next`: the slot of the pair made in the coming step; the kept ones are the
            // `kept` before it, cyclically.
            let (mut next, mut kept) = (0, 0);
            let mut in_cycle = 0;
            let mut from_q = false;
            while in_cycle < self.stop.max_iterations && iterations < limit {
                r.norm_sqr(&mut rr);
                if not_finite(&rr) {
                    return Err(SolveError::Breakdown {
                        iterations,
                        what: "the residual is not finite",
                    });
                }
                a.solver_step(iterations, &relative(&rr, &b_norm));
                let mut active: Vec<bool> = (0..nv).map(|j| rr[j] > tols[j] * b_norm[j]).collect();
                if !active.iter().any(|a| *a) {
                    let now: Vec<f64> = (0..nv)
                        .map(|j| rr[j] / b_norm[j].max(f64::MIN_POSITIVE))
                        .collect();
                    if !check || true_residual_met(a, x, tol, (&mut tols, &now), &mut checks) {
                        break;
                    }
                    active = (0..nv).map(|j| rr[j] > tols[j] * b_norm[j]).collect();
                }
                if let Some((window, factor)) = self.stall {
                    let now = (0..nv)
                        .map(|j| rr[j] / b_norm[j].max(f64::MIN_POSITIVE))
                        .fold(0.0_f64, f64::max);
                    largest.push(now);
                    let n = largest.len();
                    if n > window && now * factor > largest[n - 1 - window] {
                        self.stalled = true;
                        break;
                    }
                }
                if iterations < ritz {
                    let (_, keep) = self.ritz.expect("ritz is not 0");
                    residuals.push(keep(r));
                    for (i, old) in residuals.iter().enumerate() {
                        old().dot(r, &mut dots);
                        println!(
                            "ritz gram {i} {iterations} {:.17e} {:.17e}",
                            dots[0].re, dots[0].im
                        );
                    }
                }
                let slots = self.pairs.len();
                let z = next;
                let last_q = from_q.then(|| {
                    let mut q = r.zeros_like();
                    q.copy_from(&self.pairs[(z + slots - 1) % slots].1);
                    q
                });
                let mut raw = (0.0, 0.0);
                {
                    let v = last_q.as_ref().unwrap_or(r);
                    let (zv, qv) = &mut self.pairs[z];
                    match m.as_mut() {
                        Some(m) => m.mult(zv, v),
                        None => zv.copy_from(v),
                    }
                    a.mult(qv, zv);
                    if self.probe.is_some() {
                        let (mut vv, mut qq) = (vec![0.0; nv], vec![0.0; nv]);
                        v.norm_sqr(&mut vv);
                        qv.norm_sqr(&mut qq);
                        v.dot(qv, &mut dots);
                        raw = (qq[0] / vv[0], dots[0].norm_sqr() / (vv[0] * qq[0]));
                    }
                }
                drop(last_q);
                // Orthogonalize against the kept pairs.
                for back in 1..=kept {
                    let old = (next + slots - back) % slots;
                    let (left, right) = if old < z {
                        let (l, r) = self.pairs.split_at_mut(z);
                        (&l[old], &mut r[0])
                    } else {
                        let (l, r) = self.pairs.split_at_mut(old);
                        (&r[0], &mut l[z])
                    };
                    left.1.dot(&right.1, &mut dots);
                    if iterations < ritz {
                        println!(
                            "ritz h {iterations} {back} {:.17e} {:.17e}",
                            dots[0].re, dots[0].im
                        );
                    }
                    let minus: Vec<C64> = dots.iter().map(|d| -*d).collect();
                    right.1.axpy(&minus, &left.1);
                    right.0.axpy(&minus, &left.0);
                }
                let (zv, qv) = &mut self.pairs[z];
                qv.norm_sqr(&mut nq);
                if iterations == 0 {
                    self.first_cycle = nq[0] / rr[0].max(f64::MIN_POSITIVE);
                }
                if (0..nv).any(|j| active[j] && !(nq[j] > 0.0 && nq[j].is_finite())) {
                    return Err(SolveError::Breakdown {
                        iterations,
                        what: "A z vanished",
                    });
                }
                let scale: Vec<f64> = (0..nv)
                    .map(|j| if active[j] { 1.0 / nq[j].sqrt() } else { 0.0 })
                    .collect();
                qv.scale(&scale);
                zv.scale(&scale);
                qv.dot(r, &mut dots);
                let mut full = false;
                if let (0, Some(above)) = (iterations, self.full_above) {
                    for j in (0..nv).filter(|&j| active[j] && nq[j] > above * rr[j]) {
                        // q is A z divided by its norm.
                        dots[j] = C64::new(nq[j].sqrt(), 0.0);
                        full = true;
                    }
                }
                let share = dots[0].norm_sqr() / rr[0].max(f64::MIN_POSITIVE);
                if let Some(p) = &mut self.probe {
                    println!(
                        "gcr probe {iterations:4}: |A M v|^2/|v|^2 {:.3e} cos^2(v, A M v) {:.3e} share removed {share:.3e} from {}",
                        raw.0,
                        raw.1,
                        if from_q { "q" } else { "r" }
                    );
                    p.push((raw.0, raw.1, share, from_q));
                }
                if iterations < ritz {
                    println!(
                        "ritz step {iterations} {:.17e} {:.17e} {:.17e} {}",
                        nq[0].sqrt(),
                        dots[0].re,
                        dots[0].im,
                        from_q as u8
                    );
                }
                from_q = !full && self.from_q_below.is_some_and(|f| share < f);
                x.axpy(&dots, zv);
                let minus: Vec<C64> = dots.iter().map(|d| -*d).collect();
                r.axpy(&minus, qv);
                if full {
                    // r is not orthogonal to this q: the pair is not kept, and r may have grown.
                    largest.clear();
                } else {
                    next = (next + 1) % slots;
                    kept = (kept + 1).min(self.k);
                }
                iterations += 1;
                in_cycle += 1;
            }
            true_residual(a, x, b, &b_norm, r, &minus_one, &mut residual);
            let info = SolveInfo {
                iterations,
                restarts: cycles,
                residual_sqr: residual.clone(),
            };
            if residual.iter().all(|r| *r <= tol) {
                self.stalled = false;
                return Ok(info);
            }
            if residual.iter().any(|r| !r.is_finite()) {
                return Err(SolveError::Breakdown {
                    iterations,
                    what: "the solution is not finite",
                });
            }
            if self.stalled || cycles >= self.stop.max_restarts || iterations >= limit {
                return Err(SolveError::NotConverged(info));
            }
            cycles += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fermion::{FermionOp, Variant, Wilson, WilsonParams};
    use crate::gauge::random_gauge;
    use crate::{random_spinor, Boundary, Field, Lattice, Spinor};

    /// D of Wilson as a linear map.
    struct Plain(Wilson<f64>);

    impl LinearFn<Field<f64, Spinor>> for Plain {
        fn mult(&mut self, out: &mut Field<f64, Spinor>, inp: &Field<f64, Spinor>) {
            self.0.mult(&mut self.0.work(), out, inp, Variant::D);
        }
    }

    fn wilson(lat: &std::sync::Arc<Lattice>, kappa: f64) -> Plain {
        let mut op = Wilson::<f64>::new(
            lat,
            WilsonParams {
                kappa,
                boundary: [Boundary::Periodic; 4],
            },
        );
        op.set_gauge(&random_gauge(lat, 11)).unwrap();
        Plain(op)
    }

    /// Every solver reports steps numbered one by one, the last with the number of its result, and
    /// a last residual that meets the tolerance; the solution is that without the report.
    #[test]
    fn every_solver_reports_its_steps() {
        type F = Field<f64, Spinor>;
        let lat = Lattice::single_node([4, 4, 4, 4]);
        let b = random_spinor(&lat, 1, 13);
        let stop = Stop::simple(1e-16, 500);
        type Solve<'s> = &'s dyn Fn(&mut dyn LinearFn<F>, &mut F) -> SolveInfo;
        let solvers: [(&str, Solve); 4] = [
            ("GCR", &|a, x| {
                Gcr::new(stop, 4).solve(a, None, x, &b).unwrap()
            }),
            ("block GCR", &|a, x| {
                crate::solver::BlockGcr::new(stop, 4)
                    .solve(a, None, x, &b)
                    .unwrap()
            }),
            ("BiCGStab", &|a, x| {
                crate::solver::BiCgStab::new(stop)
                    .solve(a, None, x, &b)
                    .unwrap()
            }),
            ("FGMRES", &|a, x| {
                crate::solver::Fgmres::new(stop)
                    .solve(a, None, x, &b)
                    .unwrap()
            }),
        ];
        for (name, solve) in solvers {
            let mut plain = b.zeros_like();
            solve(&mut wilson(&lat, 0.11), &mut plain);
            let mut steps: Vec<(usize, f64)> = Vec::new();
            let mut x = b.zeros_like();
            let info = solve(
                &mut crate::field::linear::Watched {
                    a: &mut wilson(&lat, 0.11),
                    step: |n, r: &[f64]| steps.push((n, r[0])),
                },
                &mut x,
            );
            assert!(steps.windows(2).all(|w| w[1].0 == w[0].0 + 1), "{name}");
            let (n, last) = *steps.last().expect("steps");
            assert_eq!(n, info.iterations, "{name}");
            assert!(last <= 1e-16, "{name}: {last:e}");
            x.axpy(&[C64::new(-1.0, 0.0)], &plain);
            let mut difference = [1.0];
            x.norm_sqr(&mut difference);
            assert_eq!(difference, [0.0], "{name}: the report changed the solution");
        }
    }

    /// The identity, for a preconditioner that is the whole operator A M.
    struct Identity;

    impl LinearFn<Field<f64, Spinor>> for Identity {
        fn mult(&mut self, out: &mut Field<f64, Spinor>, inp: &Field<f64, Spinor>) {
            out.copy_from(inp);
        }
    }

    /// The model of a cycle: it solves the first number of a site (the low mode) and adds as much
    /// to each of the others, of which it solves between 0.5 and 1.
    struct SolvesLowAddsHigh;

    impl LinearFn<Field<f64, Spinor>> for SolvesLowAddsHigh {
        fn mult(&mut self, out: &mut Field<f64, Spinor>, inp: &Field<f64, Spinor>) {
            let sites = out.as_mut_slice().chunks_mut(24);
            for (o, i) in sites.zip(inp.as_slice().chunks(24)) {
                o[0] = i[0];
                for k in 1..24 {
                    o[k] = i[0] + (0.5 + 0.5 * k as f64 / 23.0) * i[k];
                }
            }
        }
    }

    /// On a source in the low mode |A M b|² = 24 |b|². Above the threshold the first step is x = M b
    /// and the solve needs fewer steps; below it nothing changes.
    #[test]
    fn a_source_near_the_low_modes_takes_the_first_step_in_full() {
        type F = Field<f64, Spinor>;
        let lat = Lattice::single_node([4, 4, 4, 4]);
        let mut b: F = random_spinor(&lat, 1, 13);
        for (n, v) in b.as_mut_slice().iter_mut().enumerate() {
            *v = if n % 24 == 0 { 1.0 } else { 0.0 };
        }
        let solve = |above: Option<f64>, steps: usize| {
            let mut g = Gcr::new(Stop::simple(1e-16, steps), 2);
            if let Some(above) = above {
                g = g.full_first_step(above);
            }
            let mut x = b.zeros_like();
            let done = g.solve(&mut Identity, Some(&mut SolvesLowAddsHigh), &mut x, &b);
            (x, done)
        };
        let mut cycle = b.zeros_like();
        SolvesLowAddsHigh.mult(&mut cycle, &b);
        let (x, _) = solve(Some(2.0), 1);
        for (x, m) in x.as_slice().iter().zip(cycle.as_slice()) {
            assert!((x - m).abs() < 1e-14, "{x} {m}");
        }
        let (plain, full) = (solve(None, 100), solve(Some(2.0), 100));
        let steps = |r: &Result<SolveInfo, SolveError>| r.as_ref().expect("converged").iterations;
        assert!(
            steps(&full.1) < steps(&plain.1),
            "{full:?} {plain:?}",
            full = full.1,
            plain = plain.1
        );
        let unchanged = solve(Some(25.0), 100);
        assert_eq!(unchanged.0.as_slice(), plain.0.as_slice());
    }

    /// Near the critical κ (0.26 on this random gauge field), GCR(2) without a preconditioner falls by less than 10 in 10 steps:
    /// `stalling(10, 10)` stops it as not converged; at κ = 0.11 it converges and has not
    /// stalled.
    #[test]
    fn stalling_stops_where_the_residual_levels_off() {
        let lat = Lattice::single_node([4, 4, 4, 4]);
        let b = random_spinor(&lat, 1, 13);
        let stop = Stop::simple(1e-20, 4000);
        let mut x = b.zeros_like();
        let mut g = Gcr::new(stop, 2).stalling(10, 10.0);
        let r = g.solve(&mut wilson(&lat, 0.26), None, &mut x, &b);
        assert!(g.stalled, "{r:?}");
        match r {
            Err(SolveError::NotConverged(info)) => assert!(info.iterations < 4000),
            other => panic!("{other:?}"),
        }
        let mut x = b.zeros_like();
        let mut g = Gcr::new(stop, 2).stalling(10, 10.0);
        assert!(g.solve(&mut wilson(&lat, 0.11), None, &mut x, &b).is_ok());
        assert!(!g.stalled);
    }
}

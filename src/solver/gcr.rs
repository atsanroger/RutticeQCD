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
    /// The last solve stopped for that.
    pub(crate) stalled: bool,
    /// |A M b|²/|b|² of the first vector in the first step of the last solve from x = 0. Far above
    /// 1, the source is near the lowest modes: the cycle solves them but leaves much of the others,
    /// and the step that minimizes the residual hardly moves.
    pub(crate) first_cycle: f64,
}

impl<V: Vector> Gcr<V> {
    pub fn new(stop: Stop, k: usize) -> Self {
        Self {
            stop,
            k,
            pairs: Vec::new(),
            r: None,
            stall: None,
            stalled: false,
            first_cycle: 0.0,
        }
    }

    /// Stop as not converged when the largest |r|²/|b|² has fallen by less than `factor` over
    /// the last `window` steps (`stalled` then says so).
    pub(crate) fn stalling(mut self, window: usize, factor: f64) -> Self {
        self.stall = Some((window, factor));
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
        loop {
            a.mult_xpay(r, x, &minus_one, b);
            // `next`: the slot of the pair made in the coming step; the kept ones are the
            // `kept` before it, cyclically.
            let (mut next, mut kept) = (0, 0);
            let mut in_cycle = 0;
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
                let slots = self.pairs.len();
                let z = next;
                {
                    let (zv, qv) = &mut self.pairs[z];
                    match m.as_mut() {
                        Some(m) => m.mult(zv, r),
                        None => zv.copy_from(r),
                    }
                    a.mult(qv, zv);
                }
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
                x.axpy(&dots, zv);
                let minus: Vec<C64> = dots.iter().map(|d| -*d).collect();
                r.axpy(&minus, qv);
                next = (next + 1) % slots;
                kept = (kept + 1).min(self.k);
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

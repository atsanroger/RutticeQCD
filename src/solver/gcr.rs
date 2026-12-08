//! Flexible GCR keeping the last k directions (truncated GCR, Orthomin(k)).

use super::{not_finite, true_residual, true_residual_met, SolveError, SolveInfo, Solver, Stop};
use crate::{LinearFn, Vector, C64};

/// Flexible GCR(k): every step applies the preconditioner once, z = M r, makes q = A z orthogonal
/// to the q of the last `k` steps (and z alike), and minimises the residual along q.
pub struct Gcr<V> {
    pub stop: Stop,
    pub k: usize,
    /// The pairs (z, q), q = A z normalised, oldest first; one more than `k`.
    pairs: Vec<(V, V)>,
    r: Option<V>,
    /// With `recording`: |r|²/|b|² of every vector before every step (the residual of the
    /// recurrence), and after the last one, of every solve.
    pub(crate) history: Option<Vec<Vec<f64>>>,
    /// With `stalling(w, f)`: the solve stops as not converged once the largest |r|²/|b|² of
    /// the vectors has fallen by less than the factor f over the last w steps.
    stall: Option<(usize, f64)>,
    /// The last solve stopped for that.
    pub(crate) stalled: bool,
}

impl<V: Vector> Gcr<V> {
    pub fn new(stop: Stop, k: usize) -> Self {
        Self {
            stop,
            k,
            pairs: Vec::new(),
            r: None,
            history: None,
            stall: None,
            stalled: false,
        }
    }

    /// Keep the residual history (`history`).
    pub(crate) fn recording(mut self) -> Self {
        self.history = Some(Vec::new());
        self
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
                // RUTTICE_DIAG=1 (exp/ls16-diag): every 10 steps |A r|/|r| of the residual, one
                // more application of A, to place it against the interval of the smoother.
                if self.history.is_some() && iterations == 0 && crate::env::switch("RUTTICE_DIAG") {
                    crate::env::DIAG_POWER.with(|p| p.set(true));
                }
                if self.history.is_some()
                    && iterations % 10 == 0
                    && crate::env::switch("RUTTICE_DIAG")
                {
                    let mut ar = r.zeros_like();
                    a.mult(&mut ar, r);
                    let mut aa = vec![0.0; nv];
                    ar.norm_sqr(&mut aa);
                    let q: Vec<String> = (0..nv)
                        .map(|j| format!("{:.4e}", (aa[j] / rr[j]).sqrt()))
                        .collect();
                    eprintln!(
                        "diag gcr step {iterations}: |r|^2/|b|^2 {:.3e} |A r|/|r| {}",
                        rr[0] / b_norm[0],
                        q.join(" ")
                    );
                }
                if let Some(h) = self.history.as_mut() {
                    h.push(
                        (0..nv)
                            .map(|j| rr[j] / b_norm[j].max(f64::MIN_POSITIVE))
                            .collect(),
                    );
                }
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
                // Orthogonalise against the kept pairs.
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

/// exp/ls16-diag: GCR(k) with the kept pairs stored as `W` (single precision), to keep more of
/// them in the memory of the device. The current pair, the residual and the solution stay `V`;
/// a kept pair is converted to `V` each time it is used.
pub struct GcrLow<V, W> {
    pub stop: Stop,
    pub k: usize,
    like: W,
    pub(crate) history: Option<Vec<Vec<f64>>>,
    _v: std::marker::PhantomData<V>,
}

impl<V, W> GcrLow<V, W>
where
    V: Vector + crate::field::vector::ConvertFrom<W>,
    W: Vector + crate::field::vector::ConvertFrom<V>,
{
    /// `like`: one vector of the shape and precision of the kept pairs.
    pub fn new(stop: Stop, k: usize, like: W) -> Self {
        Self {
            stop,
            k: k.max(1),
            like,
            history: None,
            _v: std::marker::PhantomData,
        }
    }

    /// Keep the residual history, as `Gcr::recording`.
    pub fn recording(mut self) -> Self {
        self.history = Some(Vec::new());
        self
    }

    pub fn solve(
        &mut self,
        a: &mut dyn LinearFn<V>,
        mut m: Option<&mut dyn LinearFn<V>>,
        x: &mut V,
        b: &V,
    ) -> Result<SolveInfo, SolveError> {
        assert!(x.same_shape(b));
        let nv = b.num_vectors();
        let mut pairs: Vec<(W, W)> = (0..self.k)
            .map(|_| (self.like.zeros_with(nv), self.like.zeros_with(nv)))
            .collect();
        let (mut r, mut zc, mut qc, mut zo, mut qo) = (
            b.zeros_like(),
            b.zeros_like(),
            b.zeros_like(),
            b.zeros_like(),
            b.zeros_like(),
        );
        let minus_one = vec![C64::new(-1.0, 0.0); nv];
        let mut b_norm = vec![0.0; nv];
        b.norm_sqr(&mut b_norm);
        let tol = self.stop.tolerance_sqr;
        let limit = self.stop.max_iterations * (self.stop.max_restarts + 1);
        let (mut rr, mut nq, mut residual) = (vec![0.0; nv], vec![0.0; nv], vec![0.0; nv]);
        let mut dots = vec![C64::ZERO; nv];
        let (mut iterations, mut cycles) = (0, 0);
        loop {
            a.mult_xpay(&mut r, x, &minus_one, b);
            let (mut next, mut kept, mut in_cycle) = (0, 0, 0);
            while in_cycle < self.stop.max_iterations && iterations < limit {
                r.norm_sqr(&mut rr);
                if not_finite(&rr) {
                    return Err(SolveError::Breakdown {
                        iterations,
                        what: "the residual is not finite",
                    });
                }
                if let Some(h) = self.history.as_mut() {
                    h.push(
                        (0..nv)
                            .map(|j| rr[j] / b_norm[j].max(f64::MIN_POSITIVE))
                            .collect(),
                    );
                }
                let active: Vec<bool> = (0..nv).map(|j| rr[j] > tol * b_norm[j]).collect();
                if !active.iter().any(|a| *a) {
                    break;
                }
                match m.as_mut() {
                    Some(m) => m.mult(&mut zc, &r),
                    None => zc.copy_from(&r),
                }
                a.mult(&mut qc, &zc);
                for back in 1..=kept {
                    let old = (next + self.k - back) % self.k;
                    zo.convert_from(&pairs[old].0);
                    qo.convert_from(&pairs[old].1);
                    qo.dot(&qc, &mut dots);
                    let minus: Vec<C64> = dots.iter().map(|d| -*d).collect();
                    qc.axpy(&minus, &qo);
                    zc.axpy(&minus, &zo);
                }
                qc.norm_sqr(&mut nq);
                if (0..nv).any(|j| active[j] && !(nq[j] > 0.0 && nq[j].is_finite())) {
                    return Err(SolveError::Breakdown {
                        iterations,
                        what: "A z vanished",
                    });
                }
                let scale: Vec<f64> = (0..nv)
                    .map(|j| if active[j] { 1.0 / nq[j].sqrt() } else { 0.0 })
                    .collect();
                qc.scale(&scale);
                zc.scale(&scale);
                qc.dot(&r, &mut dots);
                x.axpy(&dots, &zc);
                let minus: Vec<C64> = dots.iter().map(|d| -*d).collect();
                r.axpy(&minus, &qc);
                pairs[next].0.convert_from(&zc);
                pairs[next].1.convert_from(&qc);
                next = (next + 1) % self.k;
                kept = (kept + 1).min(self.k);
                iterations += 1;
                in_cycle += 1;
            }
            true_residual(a, x, b, &b_norm, &mut r, &minus_one, &mut residual);
            let info = SolveInfo {
                iterations,
                restarts: cycles,
                residual_sqr: residual.clone(),
            };
            if residual.iter().all(|r| *r <= tol) {
                return Ok(info);
            }
            if cycles >= self.stop.max_restarts || iterations >= limit {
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

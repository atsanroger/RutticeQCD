//! The diagnostics behind some numbers of the multigrid note (`docs/mg_background`), switched
//! on from the environment so that the runs of the note can be repeated. Each one prints or
//! checks; the algorithm and its parameter files do not know of them.
//!
//! - `RUTTICE_DAGGER_TEST=1`: in place of the sources, the solves with D and with D† of the
//!   note's Sec. IV (Table b5), in the device program of the domain-wall solves.
//! - `RUTTICE_GHOST_DIAG=k`: at the first coarse correction of the solve, the k lowest
//!   singular directions of the quark coarse operator, told into true low modes and
//!   wrong-wall ghosts (Appendix E); the correction itself is unchanged.
//! - `RUTTICE_QUARK_BASIS=s_db|s_d|st_db|st_d|s_d_pv_st|both_db|both_d|both_b5s_d|both_s_db|left_d|both_b5st_db`: with a split basis, whether P_q is made of the s lifts alone or of
//!   the s and t̂ lifts, and whether it coarsens D_B or D; `s_db` is the method.
//! - `RUTTICE_RESIDUAL_PARTS=1`: at the end of a solve the error e = D⁻¹ r and the left vector l = (D D†)⁻¹ r of its
//!   residual, how low they are, how much of them lies outside the coarse space, and where they sit in s.
//! - `RUTTICE_LEFT_MODES=1`: each time the shared P is made, how much of the left low modes
//!   Γ5 B5 s lies outside it.
//! - `RUTTICE_DROP=n`: with `RUTTICE_GHOST_DIAG`, the n directions of the largest κ (n < 0: the
//!   smallest) leave the coarse quark solves of the run.
//! - `RUTTICE_FROM_Q=f`: GCR takes its direction from the last q after a step that removed less than the share f of |r|².
//! - `RUTTICE_GCR_PROBE=1`: of every step of GCR the angle between the residual and its new direction.
//! - `RUTTICE_BASIS_LIFTS=st|sds|s`: the lifts P is made of (Table basischoice); `st`, the
//!   default, is the method of the note.

#[cfg(feature = "cuda-bridge")]
use std::cell::Cell;

#[cfg(feature = "cuda-bridge")]
/// `RUTTICE_DAGGER_TEST=1`.
pub(crate) fn dagger_test() -> bool {
    crate::env::switch("RUTTICE_DAGGER_TEST")
}

#[cfg(feature = "cuda-bridge")]
/// `RUTTICE_LEFT_MODES=1`.
pub(crate) fn left_modes() -> bool {
    crate::env::switch("RUTTICE_LEFT_MODES")
}

/// `RUTTICE_RESIDUAL_PARTS=1`.
pub(crate) fn residual_parts() -> bool {
    crate::env::switch("RUTTICE_RESIDUAL_PARTS")
}

#[cfg(feature = "cuda-bridge")]
thread_local! {
    /// The P made last, for `RUTTICE_RESIDUAL_PARTS`.
    pub(crate) static LAST_BASIS: std::cell::RefCell<Option<std::rc::Rc<crate::backend::cuda_bridge::DeviceBasis>>> =
        const { std::cell::RefCell::new(None) };
}

const QUARK_BASES: [&str; 12] = [
    "s_db",
    "s_d",
    "st_db",
    "st_d",
    "s_d_pv_st",
    "both_db",
    "both_d",
    "both_b5s_d",
    "both_s_db",
    "left_d",
    "both_b5st_db",
    "shared",
];

thread_local! {
    /// The choice of `RUTTICE_LAST_BASIS` once the last basis is made.
    static LAST_CHOICE: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// `RUTTICE_LAST_BASIS`: the basis of the solve, made of the y of a setup with another one. From
/// this call on `quark_basis` answers for it. Whether it is split, if the variable is set.
pub(crate) fn start_last_basis() -> Option<bool> {
    let last = crate::env::choice("RUTTICE_LAST_BASIS", &QUARK_BASES)?;
    LAST_CHOICE.set(Some(last));
    println!("  last basis: {}", QUARK_BASES[last]);
    Some(QUARK_BASES[last] != "shared")
}

/// `RUTTICE_QUARK_BASIS`: whether P_q holds the t̂ lifts too, and whether it coarsens D_B.
pub(crate) fn quark_basis() -> (bool, bool) {
    let choice = match LAST_CHOICE.get() {
        Some(last) => Some(last),
        None => crate::env::choice("RUTTICE_QUARK_BASIS", &QUARK_BASES[..11]),
    };
    match choice {
        Some(1) => (false, false),
        Some(2) => (true, true),
        Some(3) => (true, false),
        Some(4) => (false, false),
        Some(5 | 8 | 10) => (true, true),
        Some(6 | 7 | 9) => (true, false),
        _ => (false, true),
    }
}

/// The name of the choice of `quark_basis`, empty without one.
fn quark_basis_name() -> String {
    match LAST_CHOICE.get() {
        Some(last) => QUARK_BASES[last].to_string(),
        None => std::env::var("RUTTICE_QUARK_BASIS").unwrap_or_default(),
    }
}

/// Whether P_v holds the s and the t̂ (`s_d_pv_st`).
pub(crate) fn pv_holds_s() -> bool {
    quark_basis_name() == "s_d_pv_st"
}

/// One P for both factors, of the t̂ and of the s (`false`) or the B5 s (`true`), whichever operator
/// is coarsened. `both_d` is the shared basis; `both_db` holds the left low modes Γ5 B5 s and
/// coarsens D_B; `both_b5s_d` and `both_s_db` take these two changes apart.
pub(crate) fn both() -> Option<bool> {
    match quark_basis_name().as_str() {
        "both_db" | "both_b5s_d" | "both_b5st_db" => Some(true),
        "both_d" | "both_s_db" => Some(false),
        _ => None,
    }
}

/// `both_b5st_db`: one P of the B5 s and the B5 t̂, with D_B, so that the images D_B P are those of the
/// shared basis with D and only the test side P† differs.
pub(crate) fn both_scales_t() -> bool {
    quark_basis_name() == "both_b5st_db"
}

/// `RUTTICE_QUARK_BASIS=left_d`: P_q of the s and the B5 s, so that it holds the right and the left
/// low modes of D, which it coarsens; P_v of the t̂. Its control is `st_d`.
pub(crate) fn left_in_quark() -> bool {
    quark_basis_name() == "left_d"
}

/// `RUTTICE_MIDDLE_ON_FINE=1`: the middle factor on the fine lattice.
pub(crate) fn middle_on_fine() -> bool {
    crate::env::is_set("RUTTICE_MIDDLE_ON_FINE")
}

/// `RUTTICE_MIDDLE_THROUGH_T=1`: the shared basis with M_c Π, Π the projector on the P† t̂ of each
/// coarse site and chirality, so that the correction has the rank of a split basis.
pub(crate) fn middle_through_t() -> bool {
    crate::env::is_set("RUTTICE_MIDDLE_THROUGH_T")
}

thread_local! {
    /// P† t̂ of the P made last, [vector][coarse site][component].
    pub(crate) static T_HAT: std::cell::RefCell<Vec<Vec<crate::C64>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// `block` Π for the coarse site `x`; the first half of the `dim` components is one chirality.
pub(crate) fn through_t(block: &mut [crate::C64], x: usize, dim: usize) {
    let half = dim / 2;
    T_HAT.with(|t| {
        let t = t.borrow();
        assert_eq!(2 * t.len(), half, "as many t̂ as s in the shared basis");
        for first in [0, half] {
            // An orthonormal basis of the P† t̂ by Gram-Schmidt, twice.
            let mut q: Vec<Vec<crate::C64>> = Vec::new();
            for v in t.iter() {
                let mut u = v[x * dim + first..x * dim + first + half].to_vec();
                for _ in 0..2 {
                    for p in &q {
                        let c: crate::C64 = p
                            .iter()
                            .zip(&u)
                            .fold(crate::C64::ZERO, |z, (a, b)| z + a.conj() * *b);
                        u.iter_mut().zip(p).for_each(|(b, a)| *b = *b - c * *a);
                    }
                }
                let norm = u.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
                assert!(norm > 0.0, "a t̂ that depends on the ones before");
                u.iter_mut().for_each(|z| *z = z.scale(1.0 / norm));
                q.push(u);
            }
            for row in block.chunks_exact_mut(dim) {
                let old = row[first..first + half].to_vec();
                row[first..first + half].fill(crate::C64::ZERO);
                for p in &q {
                    let c: crate::C64 = old
                        .iter()
                        .zip(p)
                        .fold(crate::C64::ZERO, |z, (a, b)| z + *a * *b);
                    for (r, b) in row[first..first + half].iter_mut().zip(p) {
                        *r = *r + c * b.conj();
                    }
                }
            }
        }
    });
}

/// `RUTTICE_SEEN=1`: the part of the images of the lifts that the coarse spaces hold.
pub(crate) fn seen() -> bool {
    crate::env::is_set("RUTTICE_SEEN")
}

/// The first diagnostic of the device program that is set.
pub(crate) fn device_only_set() -> Option<&'static str> {
    [
        "RUTTICE_GHOST_DIAG",
        "RUTTICE_DROP",
        "RUTTICE_DROP_WATCH",
        "RUTTICE_EXACT",
        "RUTTICE_DAGGER_TEST",
        "RUTTICE_LEFT_MODES",
    ]
    .into_iter()
    .find(|name| crate::env::is_set(name))
}

/// f of `RUTTICE_FROM_Q=f`.
pub(crate) fn from_q() -> Option<f64> {
    crate::env::parsed("RUTTICE_FROM_Q", "a share of |r|^2")
}

#[cfg(feature = "cuda-bridge")]
/// `RUTTICE_SOLVE_STEPS=n`, `RUTTICE_SOLVE_RATIO=r`: the smoother of the solve in place of that of the
/// file, the setup and with it P unchanged.
pub(crate) fn solve_smoother(steps: usize, ratio: f64) -> (usize, f64) {
    let steps = crate::env::parsed("RUTTICE_SOLVE_STEPS", "a number of steps").unwrap_or(steps);
    let ratio = crate::env::parsed("RUTTICE_SOLVE_RATIO", "a ratio above 1").unwrap_or(ratio);
    println!("  smoother of the solve: {steps} steps, ratio {ratio}");
    (steps, ratio)
}

#[cfg(feature = "cuda-bridge")]
/// `RUTTICE_TOP_STEPS=n`: the steps of the power iteration for the top of the smoother.
pub(crate) fn top_steps(steps: usize) -> usize {
    crate::env::parsed("RUTTICE_TOP_STEPS", "a number of steps").unwrap_or(steps)
}

/// n of `RUTTICE_RITZ=n`: GCR prints the products of its first n residuals and its coefficients, from
/// which the eigenvalues of A M on their span follow.
pub(crate) fn ritz() -> usize {
    crate::env::parsed("RUTTICE_RITZ", "a number of residuals").unwrap_or(0)
}

/// `RUTTICE_GCR_PROBE=1`.
pub(crate) fn gcr_probe() -> bool {
    crate::env::switch("RUTTICE_GCR_PROBE")
}

/// `RUTTICE_BASIS_LIFTS`: `st`, `sds` or `s`, none when unset.
pub(crate) fn basis_lifts() -> Option<usize> {
    crate::env::choice("RUTTICE_BASIS_LIFTS", &["st", "sds", "s"])
}

#[cfg(feature = "cuda-bridge")]
thread_local! {
    /// Set by the program after the setup: the next coarse correction runs the ghost
    /// diagnostic once.
    static GHOST_ARMED: Cell<bool> = const { Cell::new(false) };
}

#[cfg(feature = "cuda-bridge")]
/// Called after the setup: with `RUTTICE_GHOST_DIAG` set, the next coarse correction runs the
/// ghost diagnostic.
pub(crate) fn arm_ghost_modes() {
    GHOST_ARMED.with(|a| a.set(true));
    SOLVING.with(|a| a.set(true));
}

#[cfg(feature = "cuda-bridge")]
thread_local! {
    /// Set once the setup is over.
    static SOLVING: Cell<bool> = const { Cell::new(false) };
}

/// `RUTTICE_EXACT=pv|quark|both`: in the solve, after the setup, these factors of the coarse
/// correction are solved on the fine lattice: D_PV^-† J h in place of P_v D_PV,c^-1 P_v† J h, and
/// D^-1 in place of P D_c^-1 P†. (Pauli-Villars factor, quark factor.)
pub(crate) fn exact_factors() -> (bool, bool) {
    match crate::env::choice("RUTTICE_EXACT", &["pv", "quark", "both"]) {
        Some(0) => (true, false),
        Some(1) => (false, true),
        Some(_) => (true, true),
        None => (false, false),
    }
}

/// Whether the setup is over.
pub(crate) fn solving() -> bool {
    #[cfg(feature = "cuda-bridge")]
    return SOLVING.with(|a| a.get());
    #[cfg(not(feature = "cuda-bridge"))]
    false
}

#[cfg(feature = "cuda-bridge")]
/// k of `RUTTICE_GHOST_DIAG=k`, once after `arm_ghost_modes`.
pub(crate) fn take_ghost_modes() -> Option<usize> {
    if !GHOST_ARMED.with(|a| a.replace(false)) {
        return None;
    }
    crate::env::parsed("RUTTICE_GHOST_DIAG", "a number of low modes")
}

#[cfg(feature = "cuda-bridge")]
pub(crate) use dagger::dagger_solves;

#[cfg(feature = "cuda-bridge")]
mod dagger {
    use crate::app::mdwf_cuda::memory;
    use crate::app::params::Params;
    use crate::app::{correction_tolerance, MAX_CORRECTIONS};
    use crate::backend::cuda_bridge::{CudaMdwf, DeviceParities, DeviceSpinor, Stashed};
    use crate::fermion::{
        adjoint_by_gamma5_even, adjoint_by_gamma5_finish, adjoint_by_gamma5_rhs, Dagger, EoForm,
        EvenOdd, FermionOp, MdwfParams, PvRatio, SplitParity, Variant,
    };
    use crate::solver::{Gcr, SolveError, SolveInfo, Solver, Stop};
    use crate::{random_fifth, Lattice, LinearFn, Parity, Vector, C64};
    use std::error::Error;
    use std::io::Write;
    use std::sync::Arc;
    use std::time::Instant;

    /// What `RUTTICE_DAGGER_TEST` runs in place of the sources (called by `app::mdwf_cuda`): the solves
    /// with D† on this lattice, with the multigrid `m` of D: a random b (seed 91) and the
    /// residual r = b − D†D x0 of one sweep of the normal equations (D† w0 = b and D x0 = w0 to 1e-10
    /// on their even-site systems), each solved with D by GCR(k) on Ã with the cycle M, and with D†
    /// by GCR(k) on K† with Γ5 M Γ5 (`adjoint_by_gamma5`, as in HMC), one cycle per step. These
    /// solves stop as the solves of the sources: |X x − b|²/|b|² of the parameter file on the
    /// whole lattice, X = D or D†, with corrections X δ = b − X x after the first solve.
    ///
    /// `(d, pv)`: the operator and its Pauli-Villars factor; `(even, odd)`: the shapes of the fields
    /// on either parity; `coarse_applications`: how many times the cycles applied the coarse
    /// operators so far.
    pub(crate) fn dagger_solves(
        params: &Params,
        lat: &Arc<Lattice>,
        (d, pv): (&CudaMdwf<f64>, &CudaMdwf<f64>),
        (even, odd): (&DeviceSpinor, &DeviceSpinor),
        m: &mut dyn LinearFn<DeviceSpinor>,
        coarse_applications: &dyn Fn() -> usize,
        out: &mut dyn Write,
    ) -> Result<(), Box<dyn Error>> {
        if params.form().0 != EoForm::Right || d.alpha() != 1.0 {
            return Err(
                "RUTTICE_DAGGER_TEST needs operator_type PV_right and neff_alpha 1.0".into(),
            );
        }
        let k = params.solver.number_of_kept_directions;
        let outcome = |info: Result<SolveInfo, SolveError>| match info {
            Ok(i) => (i.iterations, true),
            Err(SolveError::NotConverged(i)) => (i.iterations, false),
            Err(_) => (0, false),
        };
        let solve_d = |m: &mut dyn LinearFn<DeviceSpinor>,
                       x: &mut DeviceSpinor,
                       b: &DeviceSpinor,
                       max: usize,
                       tol: f64| {
            let mut a = PvRatio::new(d, pv, EoForm::Right, even, odd);
            let mut rhs = even.zeros_with(b.num_vectors());
            a.right_hand_side(&DeviceParities, &mut rhs, b);
            let mut y = rhs.zeros_like();
            // The true residual is recomputed and GCR restarted every 100 steps, as in the
            // solves of the sources (`maximum_number_of_iteration` of the files).
            let stop = Stop {
                tolerance_sqr: tol,
                max_iterations: max.min(100),
                max_restarts: max.div_ceil(100).saturating_sub(1),
            };
            let info = Solver::solve(&mut Gcr::new(stop, k), &mut a, Some(m), &mut y, &rhs);
            a.solution(&DeviceParities, x, &y, b);
            outcome(info)
        };
        let gamma5 = |o: &mut DeviceSpinor, i: &DeviceSpinor| d.mult_gamma5_on(o, i);
        // D† w = b in the three parts of `adjoint_by_gamma5`, b on the host while the even
        // sites are solved (as the solves with D keep their fields of the whole lattice there).
        let solve_dag = |m: &mut dyn LinearFn<DeviceSpinor>,
                         w: &mut DeviceSpinor,
                         b: DeviceSpinor,
                         max: usize,
                         tol: f64,
                         k: usize|
         -> Result<(DeviceSpinor, (usize, bool)), Box<dyn Error>> {
            let rhs = adjoint_by_gamma5_rhs(d, &DeviceParities, &b);
            let parked = b.stash()?;
            let mut gcr = Gcr::new(Stop::simple(tol, max), k);
            let (mut x_e, mut z) = (rhs.zeros_like(), rhs.zeros_like());
            let info = adjoint_by_gamma5_even(
                (d, pv),
                &gamma5,
                m,
                &mut gcr,
                (even, odd),
                &rhs,
                (&mut x_e, &mut z),
            );
            drop((z, rhs));
            let b = parked.restore()?;
            adjoint_by_gamma5_finish(d, &DeviceParities, &x_e, &b, w);
            Ok((b, outcome(info)))
        };
        // B5 = b − cY: the site-local part C = d+ + d- Y of the operator with d+ = b, d- = −c
        // (M5 = 3, b − 1, c + 1), so that Γ5 D† Γ5 = 1 + Y + B5 W = B5 D B5⁻¹ and
        // D† w = b is D y = B5⁻¹ Γ5 b, w = Γ5 B5 y.
        let b5 = {
            let p = *d.params();
            CudaMdwf::on_the_links_of(
                d,
                MdwfParams {
                    m5: 3.0,
                    b: p.b - 1.0,
                    c: p.c + 1.0,
                    ..p
                },
            )?
        };
        let b5_apply = |x: &DeviceSpinor, inverse: bool| {
            let mut out = x.zeros_like();
            let mut work = b5.even_odd_work();
            for parity in [Parity::Even, Parity::Odd] {
                let mut h = DeviceParities.half_like(x, parity);
                DeviceParities.extract(&mut h, x, parity);
                let mut g = h.zeros_like();
                match inverse {
                    false => b5.diag(&mut work, &mut g, &h, parity, Dagger::No),
                    true => b5.diag_inv(&mut work, &mut g, &h, parity, Dagger::No),
                }
                DeviceParities.insert(&mut out, &g);
            }
            out
        };
        let g5_of = |x: &DeviceSpinor| {
            let mut out = x.zeros_like();
            d.mult_gamma5_on(&mut out, x);
            out
        };
        // X x = b to |X x − b|²/|b|² < `tolerance` on the whole lattice, from b on the host: the
        // first solve by `step` to `tolerance` on its own system, then at most MAX_CORRECTIONS
        // corrections X δ = b − X x to `correction_tolerance`, all within `max` iterations. The
        // solution waits on the host during a solve. Returns the iterations of all the solves,
        // whether the tolerance was reached and |X x − b|²/|b|².
        let tolerance = params.solver.stop().tolerance_sqr;
        type Step<'a> = dyn FnMut(DeviceSpinor, f64, usize) -> Result<(DeviceSpinor, (usize, bool)), Box<dyn Error>>
            + 'a;
        let corrected = |variant: Variant,
                         b_host: &Stashed<f64>,
                         max: usize,
                         step: &mut Step<'_>|
         -> Result<(usize, bool, f64), Box<dyn Error>> {
            let mut bb = [0.0];
            b_host.restore()?.norm_sqr(&mut bb);
            let (mut its, mut tol, mut corrections) = (0, tolerance, 0);
            let mut target = b_host.restore()?;
            let mut x_host: Option<Stashed<f64>> = None;
            loop {
                let (delta, (it, ok)) = step(target, tol, max - its)?;
                its += it;
                let x = match x_host.take() {
                    None => delta,
                    Some(h) => {
                        let mut x = h.restore()?;
                        x.axpy(&[C64::new(1.0, 0.0)], &delta);
                        x
                    }
                };
                let b = b_host.restore()?;
                let mut r = b.zeros_like();
                d.mult(&mut d.work(), &mut r, &x, variant);
                r.aypx(&[C64::new(-1.0, 0.0)], &b);
                drop(b);
                let mut rr = [0.0];
                r.norm_sqr(&mut rr);
                let rel = rr[0] / bb[0];
                if rel <= tolerance || !ok || its >= max || corrections >= MAX_CORRECTIONS {
                    return Ok((its, rel <= tolerance, rel));
                }
                x_host = Some(x.stash()?);
                tol = correction_tolerance(tolerance, &rr, &bb);
                target = r;
                corrections += 1;
            }
        };
        let b = DeviceSpinor::from_host(&random_fifth(lat, d.params().ls, 91))?;
        let b_host = b.stash()?;
        // The sweep.
        let b = b_host.restore()?;
        let mut w0 = b.zeros_like();
        let (b, (it_w, ok_w)) = solve_dag(m, &mut w0, b, 2000, 1e-10, k)?;
        drop(b);
        let mut x0 = w0.zeros_like();
        let (it_x, ok_x) = solve_d(m, &mut x0, &w0, 2000, 1e-10);
        drop(w0);
        let mut dx = x0.zeros_like();
        d.mult(&mut d.work(), &mut dx, &x0, Variant::D);
        drop(x0);
        let b = b_host.restore()?;
        let mut r = b.zeros_like();
        d.mult(&mut d.work(), &mut r, &dx, Variant::Dagger);
        drop(dx);
        r.aypx(&[C64::new(-1.0, 0.0)], &b);
        let (mut nr, mut nb) = ([0.0], [0.0]);
        r.norm_sqr(&mut nr);
        b.norm_sqr(&mut nb);
        drop(b);
        let r_host = r.stash()?;
        writeln!(
        out,
        "  sweep: D† w0 = b by GCR({k}) with Γ5 M Γ5 {it_w} its (converged {ok_w}), D x0 = w0 {it_x} its (converged {ok_x}); |b − D†D x0|²/|b|² = {:.1e}",
        nr[0] / nb[0]
    )?;
        for (name, host) in [("random b", &b_host), ("sweep residual r", &r_host)] {
            let before = coarse_applications();
            let t = Instant::now();
            let (it, ok, rel) = corrected(Variant::D, host, 300, &mut |target, tol, max| {
                let mut x = target.zeros_like();
                let r = solve_d(&mut *m, &mut x, &target, max, tol);
                Ok((x, r))
            })?;
            let after = coarse_applications();
            writeln!(
            out,
            "  {name}: D  by GCR({k}) with M:      {it:4} its{}  |Dx − b|²/|b|² {rel:.1e}  {:.1} s  {} coarse applications",
            if ok { "" } else { " (not converged)" },
            t.elapsed().as_secs_f64(),
            after - before
        )?;
            let t = Instant::now();
            let (it, ok, rel) = corrected(Variant::Dagger, host, 300, &mut |target, tol, max| {
                let mut w = target.zeros_like();
                let (_, r) = solve_dag(&mut *m, &mut w, target, max, tol, k)?;
                Ok((w, r))
            })?;
            let later = coarse_applications();
            writeln!(
            out,
            "  {name}: D† by GCR({k}) with Γ5 M Γ5: {it:4} its{}  |D†w − b|²/|b|² {rel:.1e}  {:.1} s  {} coarse applications; {}",
            if ok { "" } else { " (not converged)" },
            t.elapsed().as_secs_f64(),
            later - after,
            memory()
        )?;
            // The same D† w = b by one solve with D.
            let t = Instant::now();
            let (it, ok, rel) = corrected(Variant::Dagger, host, 300, &mut |target, tol, max| {
                let src = b5_apply(&g5_of(&target), true);
                drop(target);
                let mut y = src.zeros_like();
                let r = solve_d(&mut *m, &mut y, &src, max, tol);
                drop(src);
                Ok((g5_of(&b5_apply(&y, false)), r))
            })?;
            let last = coarse_applications();
            writeln!(
            out,
            "  {name}: D† by D, Γ5 B5 D⁻¹ B5⁻¹ Γ5:  {it:4} its{}  |D†w − b|²/|b|² {rel:.1e}  {:.1} s  {} coarse applications",
            if ok { "" } else { " (not converged)" },
            t.elapsed().as_secs_f64(),
            last - later
        )?;
        }
        // D† with eight kept directions (a larger Krylov space against the stall of GCR(2)). It
        // comes last because it needs the most memory, too much for 24³×48 on 24 GB.
        for (name, host) in [("random b", &b_host), ("sweep residual r", &r_host)] {
            let before = coarse_applications();
            let t = Instant::now();
            let (it, ok, rel) = corrected(Variant::Dagger, host, 300, &mut |target, tol, max| {
                let mut w = target.zeros_like();
                let (_, r) = solve_dag(&mut *m, &mut w, target, max, tol, 8)?;
                Ok((w, r))
            })?;
            writeln!(
            out,
            "  {name}: D† by GCR(8) with Γ5 M Γ5: {it:4} its{}  |D†w − b|²/|b|² {rel:.1e}  {:.1} s  {} coarse applications",
            if ok { "" } else { " (not converged)" },
            t.elapsed().as_secs_f64(),
            coarse_applications() - before
        )?;
        }
        Ok(())
    }
}

/// `RUTTICE_SMEAR_LINKS=rough|random|smooth` with `RUTTICE_SMEAR_SHARE=f`: of the smeared links `v` only
/// the share f with the largest action in the links `u` (`rough`), the smallest (`smooth`) or any
/// (`random`) is kept, the others stay those of `u`. The action of a link is that of the six plaquettes
/// it is in, a gauge invariant, and a smeared link transforms as the link itself.
pub(crate) fn smeared_part(
    u: &crate::Field<f64, crate::Gauge>,
    mut v: crate::Field<f64, crate::Gauge>,
) -> crate::Field<f64, crate::Gauge> {
    use crate::gauge::{link, set_link, smearing::uniform, weighted_staples};
    let Some(kind) = crate::env::choice("RUTTICE_SMEAR_LINKS", &["rough", "random", "smooth"])
    else {
        return v;
    };
    let share: f64 = crate::env::parsed("RUTTICE_SMEAR_SHARE", "a share of the links")
        .expect("RUTTICE_SMEAR_LINKS needs RUTTICE_SMEAR_SHARE");
    let staples = weighted_staples(u, &uniform(1.0));
    let sites = u.num_sites();
    let mut order: Vec<(f64, usize, usize)> = Vec::with_capacity(4 * sites);
    for mu in 0..4 {
        for x in 0..sites {
            let loops = link(u, mu, x).mul(&link(&staples, mu, x).adj());
            let action = 1.0 - loops.trace().re / 18.0;
            let key = match kind {
                0 => -action,
                2 => action,
                _ => {
                    // splitmix64 of the number of the link.
                    let mut z = ((4 * x + mu) as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15);
                    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
                    (z ^ (z >> 31)) as f64
                }
            };
            order.push((key, mu, x));
        }
    }
    order.sort_by(|a, b| a.0.total_cmp(&b.0));
    let kept = (share * order.len() as f64).round() as usize;
    for (_, mu, x) in &order[kept..] {
        let old = link(u, *mu, *x);
        set_link(&mut v, *mu, *x, &old);
    }
    println!(
        "smeared links: {} of {}, the key of the last one {:.4}",
        kept,
        order.len(),
        order[kept.max(1) - 1].0
    );
    v
}

/// `RUTTICE_COARSE_EXCHANGE=prefix`, with `RUTTICE_GHOST_DIAG=k`: the quark coarse operator is written to
/// `prefix.links`, `.diag` and `.sites`, and the k directions of the diagnosis are read from
/// `prefix.dirs` once another program has made them.
#[cfg(feature = "cuda-bridge")]
pub(crate) fn coarse_exchange() -> Option<String> {
    crate::env::parsed("RUTTICE_COARSE_EXCHANGE", "a path")
}

/// Whether `RUTTICE_Y_SAVE` or `RUTTICE_Y_LOAD` is set.
#[cfg(feature = "cuda-bridge")]
pub(crate) fn swaps_vectors() -> bool {
    crate::env::is_set("RUTTICE_Y_SAVE") || crate::env::is_set("RUTTICE_Y_LOAD")
}

/// `RUTTICE_Y_SAVE=file` writes the test vectors y at the end of the setup, `RUTTICE_Y_LOAD=file` puts
/// those of another run in their place: vectors made on other links with the operator of this run,
/// which still makes the lifts s and t̂ of them.
#[cfg(feature = "cuda-bridge")]
pub(crate) fn swap_vectors<T: Copy>(y: &mut [T]) -> std::io::Result<()> {
    use std::io::{Read, Write as _};
    let bytes = std::mem::size_of_val(y);
    // SAFETY: the reals of `y` are plain f32 or f64 without padding, any bytes are valid values of
    // them, and the slice covers exactly their memory.
    let raw = unsafe { std::slice::from_raw_parts_mut(y.as_mut_ptr().cast::<u8>(), bytes) };
    if let Some(path) = crate::env::parsed::<String>("RUTTICE_Y_SAVE", "a file") {
        std::fs::File::create(&path)?.write_all(raw)?;
        println!("test vectors: {bytes} bytes written to {path}");
    }
    if let Some(path) = crate::env::parsed::<String>("RUTTICE_Y_LOAD", "a file") {
        let mut file = std::fs::File::open(&path)?;
        assert_eq!(file.metadata()?.len(), bytes as u64, "{path}: another size");
        file.read_exact(raw)?;
        println!("test vectors: {bytes} bytes read from {path}");
    }
    Ok(())
}

//! The coarse correction of the multigrid of domain-wall fermions on the device: the
//! `Correction` of the multigrid with the fields, P and the coarse operators of the device,
//! which are made here.

use super::levels::MatrixFreeAdjoint;
use super::*;
use crate::fermion::EoForm;
use crate::solver::preconditioner::multigrid::{
    mr_start, Adjoint, ApplyAdjoint, CoarseKrylov, CoarseSteps, Correction, FnMap, LevelBootstrap,
    Levels, LowDirections, MiddleCache, PvEoParams,
};
use crate::{LinearFn, Parity, Vector};
use std::error::Error;
use std::rc::Rc;

/// `Correction` with what is on the device.
type OnDevice<'a, F, CT> = Correction<
    'a,
    DeviceSpinor<F>,
    DeviceCoarse<F>,
    DeviceCoarse<CT>,
    CudaMdwf<F>,
    Rc<DeviceBasis>,
    Rc<DeviceCoarseOp<CT>>,
>;

/// The correction for the operator `PvRatio::new(outer.0, outer.1, form, ..)` on fields in the
/// precision `F`, the coarse solves in the precision `CT`.
pub struct DeviceCorrection<'a, F: DeviceReal = f64, CT: LevelReal = f32> {
    correction: OnDevice<'a, F, CT>,
    /// The two coarse operators and the coarse lattice, for levels below it.
    coarse_d: Rc<DeviceCoarseOp<CT>>,
    coarse_pv: Rc<DeviceCoarseOp<CT>>,
    coarse: Arc<Lattice>,
    parts: DeviceParts<CT>,
}

/// What a correction is made of on the device besides its operators: P, the coarse operators
/// and the matrices on their sites. A clone (it is all shared) makes the correction for other
/// links again without building any of it (`DeviceCorrection::from_parts`): the coarse
/// correction is then that of the links it was built for, still a fixed map.
pub struct DeviceParts<CT: LevelReal> {
    basis: Rc<DeviceBasis>,
    coarse_d: Rc<DeviceCoarseOp<CT>>,
    coarse_pv: Rc<DeviceCoarseOp<CT>>,
    /// The adjoints of the factors solved by `FactorSolve::Regularized`: (P†DP)† for the first,
    /// P†D_PV P for the second.
    coarse_pv_adj: Option<DeviceAdjoint<CT>>,
    coarse_d_adj: Option<DeviceAdjoint<CT>>,
    /// |H_xx|⁻¹ of the second factor, for MINRES.
    abs: Option<Rc<DeviceBuffer<CT>>>,
    /// The levels below the coarse lattice of either factor (`add_levels`, `add_pv_levels`).
    levels_d: Option<Rc<Levels<'static, DeviceCoarse<CT>>>>,
    levels_pv: Option<Rc<Levels<'static, DeviceCoarse<CT>>>>,
    /// The matrices M_c of the corrections made of these parts (`Correction::use_middle`).
    middles: MiddleCache<DeviceBuffer<CT>>,
    /// The directions of their least squares (`Correction::use_least_squares`).
    low_directions: LowDirections<DeviceCoarse<CT>>,
}

impl<CT: LevelReal> Clone for DeviceParts<CT> {
    fn clone(&self) -> Self {
        Self {
            basis: self.basis.clone(),
            coarse_d: self.coarse_d.clone(),
            coarse_pv: self.coarse_pv.clone(),
            coarse_pv_adj: self.coarse_pv_adj.clone(),
            coarse_d_adj: self.coarse_d_adj.clone(),
            abs: self.abs.clone(),
            levels_d: self.levels_d.clone(),
            levels_pv: self.levels_pv.clone(),
            middles: self.middles.clone(),
            low_directions: self.low_directions.clone(),
        }
    }
}

impl<CT: LevelReal> DeviceParts<CT> {
    /// The same coarse parts without the levels below the coarse lattice (for round 0 of a
    /// bootstrap when reusing parts that were built with levels).
    pub(super) fn without_levels(mut self) -> Self {
        self.levels_d = None;
        self.levels_pv = None;
        self
    }
}

impl<'a, F: DeviceReal, CT: LevelReal> DeviceCorrection<'a, F, CT> {
    /// Whether the correction with these settings is on the device: the quark factor not by
    /// MINRES, which is only for the Hermitian form of the second; that by MINRES on its
    /// Hermitian form or by another solver on its exact adjoint.
    pub(crate) fn supports(params: &PvEoParams) -> bool {
        params.d_solver != CoarseKrylov::Minres
    }

    /// With the prolongation `device`. `plain`: D and the second factor (D_PV, or D for the
    /// normal equations), which the coarse operators are built from; `outer`: the same as they
    /// are in the operator that is solved (with Neff's α); `like`: a field on the even sites.
    pub fn new(
        device: DeviceBasis,
        plain: (&'a CudaMdwf<F>, &'a CudaMdwf<F>),
        outer: (&'a CudaMdwf<F>, &'a CudaMdwf<F>),
        form: EoForm,
        params: PvEoParams,
        like: &DeviceSpinor<F>,
    ) -> Result<Self, Box<dyn Error>> {
        Self::shared(Rc::new(device), plain, outer, form, params, like)
    }

    /// `new` with a prolongation that other corrections share (that of Ã and of Ã†).
    pub fn shared(
        device: Rc<DeviceBasis>,
        plain: (&'a CudaMdwf<F>, &'a CudaMdwf<F>),
        outer: (&'a CudaMdwf<F>, &'a CudaMdwf<F>),
        form: EoForm,
        params: PvEoParams,
        like: &DeviceSpinor<F>,
    ) -> Result<Self, Box<dyn Error>> {
        assert!(Self::supports(&params));
        let parts = Self::build(device, plain, params)?;
        Self::from_parts(parts, plain, outer, form, params, like)
    }

    /// P†DP and the second factor on `device`, and the matrices on their sites.
    fn build(
        device: Rc<DeviceBasis>,
        plain: (&CudaMdwf<F>, &CudaMdwf<F>),
        params: PvEoParams,
    ) -> Result<DeviceParts<CT>, Box<dyn Error>> {
        let even_odd = params.coarse_even_odd;
        // Made on the device and kept there.
        let build = |op: &CudaMdwf<F>| -> Result<_, Box<dyn Error>> {
            let coarse = op.coarse_operator_on_device::<CT>(&device, even_odd)?;
            match params.coarse_matrices_half {
                true => coarse.in_half_precision(),
                false => Ok(coarse),
            }
        };
        let minres = params.pv_solver == CoarseKrylov::Minres;
        let coarse_d = Rc::new(build(plain.0)?);
        let coarse_d_adj = match params.d_solver.regularized() {
            Some(_) => Some(DeviceAdjoint::of(&coarse_d, None)?),
            None => None,
        };
        // The second factor: P†D_PV P for MINRES, else its exact adjoint P†D_PV†P.
        let pv_op = build(plain.1)?;
        let (coarse_pv, coarse_pv_adj) = match (minres, params.pv_solver.regularized()) {
            (true, _) => (Rc::new(pv_op), None),
            (false, None) => (Rc::new(pv_op.adjoint()?), None),
            (false, Some(_)) => {
                let adjoint = Rc::new(pv_op.adjoint()?);
                let of_it = DeviceAdjoint::of(&adjoint, Some(pv_op))?;
                (adjoint, Some(of_it))
            }
        };
        for (name, op) in [("P†DP", &coarse_d), ("P†D_PV P", &coarse_pv)] {
            trace_checksum(name, || op.checksums().map(|c| c.0));
            trace_checksum(&format!("the block inverses of {name}"), || {
                op.checksums().map(|c| c.1)
            });
        }
        let abs = match minres {
            true => {
                let abs = coarse_pv.abs_inverse_of_a_gamma5()?;
                trace_checksum("|H_xx|⁻¹", || abs.checksum());
                Some(Rc::new(abs))
            }
            false => None,
        };
        Ok(DeviceParts {
            basis: device,
            coarse_d,
            coarse_pv,
            coarse_pv_adj,
            coarse_d_adj,
            abs,
            levels_d: None,
            levels_pv: None,
            middles: Default::default(),
            low_directions: Default::default(),
        })
    }

    /// The correction of `parts` (`parts()` of a correction with the same settings) for the
    /// operators given: nothing is built.
    pub fn from_parts(
        parts: DeviceParts<CT>,
        plain: (&'a CudaMdwf<F>, &'a CudaMdwf<F>),
        outer: (&'a CudaMdwf<F>, &'a CudaMdwf<F>),
        form: EoForm,
        params: PvEoParams,
        like: &DeviceSpinor<F>,
    ) -> Result<Self, Box<dyn Error>> {
        assert!(Self::supports(&params));
        assert_eq!(like.parity(), Some(Parity::Even));
        assert_eq!(
            parts.abs.is_some(),
            params.pv_solver == CoarseKrylov::Minres,
            "parts made for another solver of the second factor"
        );
        let (coarse_d, coarse_pv) = (parts.coarse_d.clone(), parts.coarse_pv.clone());
        // The matrices on the coarse sites: the inverses of the blocks of P†DP, and of the
        // second factor |H_xx|⁻¹ for MINRES, else the inverses of the blocks of the adjoint.
        let (d, pv) = (coarse_d.clone(), coarse_pv.clone());
        let blocks_d = FnMap(move |out: &mut DeviceCoarse<CT>, inp: &DeviceCoarse<CT>| {
            d.apply_block_inverses(out, inp);
        });
        let blocks_pv: Box<dyn LinearFn<DeviceCoarse<CT>> + 'a> = match parts.abs.clone() {
            Some(abs) => Box::new(FnMap(
                move |out: &mut DeviceCoarse<CT>, inp: &DeviceCoarse<CT>| {
                    pv.apply_blocks(out, inp, &abs);
                },
            )),
            None => Box::new(FnMap(
                move |out: &mut DeviceCoarse<CT>, inp: &DeviceCoarse<CT>| {
                    pv.apply_block_inverses(out, inp);
                },
            )),
        };
        let device = parts.basis.clone();
        let coarse_like = device.coarse_field::<CT>(1);
        // The coarse fields of the second factor, on P_v of a split basis.
        let pv_like = device.pv.as_ref().map(|b| b.coarse_field::<CT>(1));
        let coarse = device.coarse.clone();
        let (levels_d, levels_pv) = (parts.levels_d.clone(), parts.levels_pv.clone());
        let mut c = Self {
            correction: Correction::new(
                plain,
                outer,
                form,
                device,
                (coarse_d.clone(), coarse_pv.clone()),
                (Box::new(blocks_d), blocks_pv),
                (
                    parts.coarse_d_adj.clone().map(DeviceAdjoint::boxed),
                    parts.coarse_pv_adj.clone().map(DeviceAdjoint::boxed),
                ),
                params,
                &like.zeros_with(1),
                &coarse_like,
            ),
            coarse_d,
            coarse_pv,
            coarse,
            parts,
        };
        if let Some(like) = &pv_like {
            c.correction.set_pv_like(like);
        }
        if let Some(l) = levels_d {
            c.correction
                .set_levels_d(Box::new(move |out, inp| l(out, inp)));
        }
        if let Some(l) = levels_pv {
            c.correction
                .set_levels_pv(Box::new(move |out, inp| l(out, inp)));
        }
        c.correction.use_middle(&c.parts.middles)?;
        if params.least_squares.directions > 0 {
            let odd = DeviceSpinor::<F>::shape_half(&like.lat, like.ls, Parity::Odd)?;
            c.correction.use_least_squares(&c.parts.low_directions, odd);
        }
        if crate::diag::exact_factors() != (false, false) {
            let odd = DeviceSpinor::<F>::shape_half(&like.lat, like.ls, Parity::Odd)?;
            c.correction.exact = Some((odd, like.zeros_with(1)));
        }
        Ok(c)
    }

    /// What the correction is made of, to make it again for other links.
    pub fn parts(&self) -> DeviceParts<CT> {
        self.parts.clone()
    }

    /// See `Correction::share_steps`.
    pub(crate) fn share_steps(&mut self, steps: &Rc<CoarseSteps>) {
        self.correction.share_steps(steps);
    }

    /// Coarse-operator applications so far (both factors).
    pub fn coarse_applications(&self) -> usize {
        self.correction.coarse_applications()
    }

    /// `e` = the coarse correction of `r`, fields on the even sites.
    pub fn correct(&mut self, e: &mut DeviceSpinor<F>, r: &DeviceSpinor<F>) {
        // The diagnostic of the paper's Appendix E (`diag::ghost_modes`): once, at the first
        // correction of the solve; the correction itself is unchanged.
        if let Some(k) = crate::diag::take_ghost_modes() {
            let found = match crate::diag::coarse_exchange() {
                Some(prefix) => self
                    .correction
                    .diag_parts()
                    .4
                    .exchange_directions(&prefix, k),
                None => self.low_modes_device(k, 8, 1e-8),
            };
            match found.and_then(|v| self.ghost_diag(&v)) {
                Ok(u) => self.correction.dropped = u,
                Err(e) => panic!("RUTTICE_GHOST_DIAG: {e}"),
            }
        }
        self.correction.correct(e, r);
        if crate::env::is_set("RUTTICE_CHAIN") && r.num_vectors() == 1 {
            if let Err(e) = self.print_chain(e, r) {
                panic!("RUTTICE_CHAIN: {e}");
            }
        }
    }

    /// Diagnosis: how much every stage of the correction lengthens: the restriction, the
    /// Pauli-Villars solve, the factors between, the quark solve, and |D P c| against the
    /// right-hand side g of that solve and against what the coarse lattice sees of it.
    fn print_chain(&self, e: &DeviceSpinor<F>, r: &DeviceSpinor<F>) -> Result<(), Box<dyn Error>> {
        let norm = |v: &DeviceSpinor<F>| {
            let mut x = [0.0];
            v.norm_sqr(&mut x);
            x[0].sqrt()
        };
        let [gpv, w, g, c, seen] = self.correction.chain_norms();
        let (fine_c, _, basis, _, _) = self.correction.diag_parts();
        let d: &CudaMdwf<F> = self.correction.plain_op();
        let mut x = basis.fine_field::<F>(1)?;
        basis.prolong(&mut x, fine_c);
        d.mult_coarsened_in_place(&mut x, basis.coarsens_d_b());
        let image = norm(&x);
        println!(
            "chain: gpv/r {:.2e} w/gpv {:.2e} g/w {:.2e} c/g {:.2e} DPc/g {:.2e} kappa(c) {:.2e} e/r {:.2e}",
            gpv / norm(r),
            w / gpv,
            g / w,
            c / g,
            image / g,
            image / seen,
            norm(e) / norm(r)
        );
        Ok(())
    }

    /// The diagnostic of the paper's Appendix E (`diag::ghost_modes`): tells the true low modes
    /// of the quark coarse operator from their wrong-wall images. Γ5 P = P σ3, so the image
    /// Γ5 (P w) of a coarse vector w is P (σ3 w). On the k orthonormal low directions V (`vz`,
    /// from `low_modes_device`) it forms three k×k matrices:
    /// H = V† σ3 D_c V (the Rayleigh–Ritz matrix of H_c = σ3 D_c), M = V† P†A†A P V (so that
    /// |A P V c|² = c†M c) and S = V† σ3 V, with K = (σ3 D_c V)†(σ3 D_c V) for residuals.
    /// For each Ritz pair H c_a = θ_a c_a, w_a = V c_a, it prints θ_a, η_a = |A P w_a|,
    /// r_a = η_a/|θ_a|, ⟨σ3⟩_a = c_a† S c_a, the coarse residual |H_c w_a − θ_a w_a|² =
    /// c_a†K c_a − θ_a², the length |S c_a| of the part of σ3 w_a inside V, η of that part
    /// (normalized), their ratio to η_a, and the Ritz vector b with the largest |c_b† S c_a|.
    /// A true mode has a small η and an image with a large one (ratio ≫ 1); a ghost the reverse.
    /// Then the eigenvectors y_b of M (the combinations of V with the smallest |A P y|): η_b,
    /// θ_b = y_b† H y_b and |(H − θ_b) y_b|, which separate a true mode from a ghost it is
    /// mixed with when the two θ nearly coincide.
    fn ghost_diag(
        &self,
        vz: &[crate::C64],
    ) -> Result<Option<(DeviceCoarse<CT>, DeviceCoarse<CT>)>, Box<dyn Error>> {
        use crate::solver::preconditioner::multigrid::CoarseOperator;
        use crate::{ConvertFrom, C64};
        let (_, _, basis, _, coarse_d) = self.correction.diag_parts();
        let d: &CudaMdwf<F> = self.correction.plain_op();
        let (sites, dim) = (coarse_d.sites(), coarse_d.dim());
        let n = sites * dim;
        let k = vz.len() / n;
        if k == 0 || vz.len() != k * n {
            return Err(format!("{} values for vectors of {n}", vz.len()).into());
        }
        let v = DeviceCoarse::<CT>::from_complex(sites, dim, vz)?;
        let all: Vec<usize> = (0..k).collect();
        let gram = |a: &DeviceCoarse<CT>, b: &DeviceCoarse<CT>| -> Vec<C64> {
            let mut out = vec![C64::new(0.0, 0.0); k * k];
            for i in 0..k {
                let ai = a.select(&[i]);
                for j in 0..k {
                    let mut x = [C64::new(0.0, 0.0)];
                    ai.dot(&b.select(&[j]), &mut x);
                    out[i * k + j] = x[0];
                }
            }
            out
        };
        let mut hv = v.zeros_like();
        coarse_d.mult(&mut hv, &v);
        coarse_d.gamma5(&mut hv);
        let mut sv = v.select(&all);
        coarse_d.gamma5(&mut sv);
        // P†A†A P V, one fine field at a time.
        let vf = DeviceCoarse::<F>::from_complex(sites, dim, vz)?;
        let mut gf = vf.zeros_like();
        for j in 0..k {
            let mut x = basis.fine_field::<F>(1)?;
            basis.prolong(&mut x, &vf.select(&[j]));
            d.mult_coarsened_in_place(&mut x, basis.coarsens_d_b());
            d.mult_coarsened_dagger_in_place(&mut x, basis.coarsens_d_b());
            let mut gc = vf.select(&[j]);
            basis.restrict(&mut gc, &x);
            gf.assign(&[j], &gc);
        }
        let mut g = v.zeros_like();
        g.convert_from(&gf);
        let (h, m, s, kk) = (gram(&v, &hv), gram(&v, &g), gram(&v, &sv), gram(&hv, &hv));
        // c†A c and A c for k×k matrices stored by rows.
        let quad = |a: &[C64], c: &[C64]| -> f64 {
            let mut t = C64::new(0.0, 0.0);
            for i in 0..k {
                for j in 0..k {
                    t += c[i].conj() * a[i * k + j] * c[j];
                }
            }
            t.re
        };
        let apply = |a: &[C64], c: &[C64]| -> Vec<C64> {
            (0..k)
                .map(|i| {
                    let mut t = C64::new(0.0, 0.0);
                    for j in 0..k {
                        t += a[i * k + j] * c[j];
                    }
                    t
                })
                .collect()
        };
        let col = |w: &[C64], a: usize| -> Vec<C64> { (0..k).map(|l| w[l * k + a]).collect() };
        let len = |c: &[C64]| c.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt();
        let (theta, wh) = crate::numerics::hermitian_eigen(k, &h);
        let mut order: Vec<usize> = (0..k).collect();
        order.sort_by(|&a, &b| theta[a].abs().total_cmp(&theta[b].abs()));
        let ritz: Vec<Vec<C64>> = order.iter().map(|&a| col(&wh, a)).collect();
        let th: Vec<f64> = order.iter().map(|&a| theta[a]).collect();
        let eta: Vec<f64> = ritz.iter().map(|c| quad(&m, c).max(0.0).sqrt()).collect();
        let (mut net, mut count) = (0i64, 0usize);
        for a in 0..k {
            let c = &ritz[a];
            let res = (quad(&kk, c) - th[a] * th[a]).max(0.0).sqrt();
            let p = apply(&s, c);
            let plen = len(&p);
            let eta_img = (quad(&m, &p).max(0.0)).sqrt() / plen.max(1e-300);
            let ratio = eta_img / eta[a].max(1e-300);
            let (mut best, mut bval) = (0usize, 0.0);
            for (b, cb) in ritz.iter().enumerate() {
                let mut t = C64::new(0.0, 0.0);
                for i in 0..k {
                    t += cb[i].conj() * p[i];
                }
                if t.norm_sqr().sqrt() > bval {
                    (best, bval) = (b, t.norm_sqr().sqrt());
                }
            }
            if ratio > 1.0 {
                count += 1;
                net += if th[a] > 0.0 { 1 } else { -1 };
            }
            eprintln!(
                "ghost w{a}: theta {:+.4e} eta {:.3e} r {:.3e} <s3> {:+.3} |(H_c-theta)w| {res:.2e} | s3 w: in V {plen:.3} eta {eta_img:.3e} ratio {ratio:.2e} nearest w{best} ({bval:.2})",
                th[a],
                eta[a],
                eta[a] / th[a].abs(),
                quad(&s, c),
            );
        }
        eprintln!("ghost: {count} of {k} with ratio > 1; their #(theta>0) - #(theta<0) = {net:+}");
        let (mu, wm) = crate::numerics::hermitian_eigen(k, &m);
        let mut order: Vec<usize> = (0..k).collect();
        order.sort_by(|&a, &b| mu[a].total_cmp(&mu[b]));
        for (b, &bi) in order.iter().enumerate() {
            let y = col(&wm, bi);
            let tb = quad(&h, &y);
            let hy = apply(&h, &y);
            let res: f64 = (0..k)
                .map(|i| (hy[i] - y[i].scale(tb)).norm_sqr())
                .sum::<f64>()
                .sqrt();
            eprintln!(
                "ghost y{b}: eta {:.3e} theta {tb:+.4e} <s3> {:+.3} |(H-theta)y| in V {res:.2e}",
                mu[bi].max(0.0).sqrt(),
                quad(&s, &y)
            );
        }
        // κ(w) = |A P w| / |P†A P w| = |A P w| / |D_c w|: how much longer the image is than what
        // the coarse lattice sees of it. A P D_c⁻¹ P† r is longer than P† r by up to the largest κ.
        // On the span of V its square is the largest eigenvalue of L⁻¹ M L⁻†, K = L L†.
        let (ks, kw) = crate::numerics::hermitian_eigen(k, &kk);
        let mut scaled = vec![C64::new(0.0, 0.0); k * k];
        for i in 0..k {
            for j in 0..k {
                let (ci, cj) = (col(&kw, i), col(&kw, j));
                let mut t = C64::new(0.0, 0.0);
                for (l, x) in apply(&m, &cj).iter().enumerate() {
                    t += ci[l].conj() * *x;
                }
                scaled[i * k + j] = t.scale(1.0 / (ks[i].max(1e-30) * ks[j].max(1e-30)).sqrt());
            }
        }
        let (kappa2, u) = crate::numerics::hermitian_eigen(k, &scaled);
        let mut order: Vec<usize> = (0..k).collect();
        order.sort_by(|&a, &b| kappa2[b].total_cmp(&kappa2[a]));
        println!(
            "kappa: {}",
            order
                .iter()
                .map(|&a| format!("{:.2}", kappa2[a].max(0.0).sqrt()))
                .collect::<Vec<_>>()
                .join(" ")
        );
        for (rank, &a) in order.iter().take(4).enumerate() {
            let mut c = vec![C64::new(0.0, 0.0); k];
            for i in 0..k {
                let f = u[i * k + a].scale(1.0 / ks[i].max(1e-30).sqrt());
                for (l, x) in col(&kw, i).iter().enumerate() {
                    c[l] += *x * f;
                }
            }
            let norm = len(&c);
            c.iter_mut().for_each(|x| *x = x.scale(1.0 / norm));
            println!(
                "kappa w{rank}: kappa {:.2} |A P w| {:.3e} |D_c w| {:.3e}",
                kappa2[a].max(0.0).sqrt(),
                quad(&m, &c).max(0.0).sqrt(),
                quad(&kk, &c).max(0.0).sqrt()
            );
            let mut wide = vec![C64::new(0.0, 0.0); n];
            for (l, x) in c.iter().enumerate() {
                for (o, y) in wide.iter_mut().zip(&vz[l * n..(l + 1) * n]) {
                    *o += *y * *x;
                }
            }
            let mut x = basis.fine_field::<F>(1)?;
            basis.prolong(&mut x, &DeviceCoarse::<F>::from_complex(sites, dim, &wide)?);
            print_profile(&format!("kappa w{rank}: P w  "), &x)?;
            d.mult_coarsened_in_place(&mut x, basis.coarsens_d_b());
            print_profile(&format!("kappa w{rank}: A P w"), &x)?;
        }
        // What coarsening D instead of D_B = D B5⁻¹ changes. With B5 P w = P a + z and P† z = 0,
        // D_c w = P† D_B P a + P† D_B z. The last term is absent where B5 leaves the span of P
        // invariant; it matters for w once it is as large as σ = |D_c w|.
        if !basis.coarsens_d_b() {
            let norm = |v: &DeviceSpinor<F>| {
                let mut x = [0.0];
                v.norm_sqr(&mut x);
                x[0].sqrt()
            };
            let size = |c: &DeviceCoarse<F>| -> Result<f64, Box<dyn Error>> {
                Ok(c.to_complex()?
                    .iter()
                    .map(|z| z.norm_sqr())
                    .sum::<f64>()
                    .sqrt())
            };
            for (l, w) in vz.chunks_exact(n).enumerate() {
                let mut x = basis.fine_field::<F>(1)?;
                basis.prolong(&mut x, &DeviceCoarse::<F>::from_complex(sites, dim, w)?);
                let mut z = x.zeros_like();
                d.apply_b5(&mut z, &x);
                let length = norm(&z);
                let mut a = basis.coarse_field::<F>(1);
                basis.restrict(&mut a, &z);
                basis.prolong(&mut x, &a);
                z.axpy(&[C64::new(-1.0, 0.0)], &x);
                let outside = norm(&z);
                d.mult_coarsened_in_place(&mut z, true);
                basis.restrict(&mut a, &z);
                let term = size(&a)?;
                d.mult_coarsened_in_place(&mut x, true);
                basis.restrict(&mut a, &x);
                let mut one = vec![C64::new(0.0, 0.0); k];
                one[l] = C64::new(1.0, 0.0);
                println!(
                    "leak v{l}: outside P {:.3e} |P†D_B z| {term:.3e} |P†D_B P a| {:.3e} sigma {:.3e}",
                    outside / length,
                    size(&a)?,
                    quad(&kk, &one).max(0.0).sqrt()
                );
            }
        }
        // RUTTICE_DROP=n: D_c w of the n directions of the largest κ (n < 0: of the smallest)
        // leaves the right-hand side of the quark solve.
        let Some(drop) =
            crate::env::parsed::<i64>("RUTTICE_DROP", "a number of directions").filter(|n| *n != 0)
        else {
            return Ok(None);
        };
        if drop < 0 {
            order.reverse();
        }
        let count = (drop.unsigned_abs() as usize).min(k);
        let mut wide = vec![C64::new(0.0, 0.0); count * n];
        for (o, &a) in wide.chunks_exact_mut(n).zip(&order) {
            for (l, x) in vz.chunks_exact(n).enumerate() {
                let c: C64 = (0..k)
                    .map(|i| kw[l * k + i] * u[i * k + a].scale(1.0 / ks[i].max(1e-30).sqrt()))
                    .fold(C64::new(0.0, 0.0), |t, y| t + y);
                for (o, y) in o.iter_mut().zip(x) {
                    *o += *y * c;
                }
            }
        }
        let w = DeviceCoarse::<CT>::from_complex(sites, dim, &wide)?;
        let mut dropped = w.zeros_like();
        coarse_d.mult(&mut dropped, &w);
        // W is orthonormal for D_c†D_c already; the products show how well.
        let mut worst = 0.0f64;
        for i in 0..count {
            for j in 0..=i {
                let mut d = [C64::new(0.0, 0.0)];
                dropped.select(&[i]).dot(&dropped.select(&[j]), &mut d);
                let one = C64::new(if i == j { 1.0 } else { 0.0 }, 0.0);
                worst = worst.max((d[0] - one).norm_sqr().sqrt());
            }
        }
        println!("drop: |U†U - 1| at most {worst:.1e}");
        println!(
            "drop: {count} directions, kappa {}",
            order[..count]
                .iter()
                .map(|&a| format!("{:.1}", kappa2[a].max(0.0).sqrt()))
                .collect::<Vec<_>>()
                .join(" ")
        );
        Ok(Some((w, dropped)))
    }

    /// For `ghost_diag`: the right singular vectors V of the k smallest singular values of the
    /// quark coarse operator D_c, by subspace iteration with D_c⁻¹ on 2k vectors (`iters`
    /// rounds, each a solve of the cycle's coarse solver to |r|²/|b|² < `tol`, then
    /// Gram–Schmidt), and the Rayleigh–Ritz step for D_c†D_c on their span.
    fn low_modes_device(
        &mut self,
        k: usize,
        iters: usize,
        tol: f64,
    ) -> Result<Vec<crate::C64>, Box<dyn Error>> {
        let start = std::time::Instant::now();
        let (sites, dim) = {
            let coarse_d = self.correction.diag_parts().4;
            (coarse_d.sites(), coarse_d.dim())
        };
        let m = 2 * k;
        let x = DeviceCoarse::<CT>::from_complex(sites, dim, &mr_start(sites * dim, m))?;
        let adjoint = Rc::new(self.correction.diag_parts().4.adjoint()?);
        let of_it = adjoint.clone();
        let blocks = FnMap(move |out: &mut DeviceCoarse<CT>, inp: &DeviceCoarse<CT>| {
            of_it.apply_block_inverses(out, inp);
        });
        let (v, _, sigma, applications) = self.correction.quark_low_singular(
            x,
            k,
            iters,
            tol,
            Some((&adjoint, Box::new(blocks))),
        );
        eprintln!(
            "mr: {k} of {m} vectors, {iters} rounds, |r|^2/|b|^2 < {tol:.0e}: {applications} coarse applications, {:.1} s; sigma {}",
            start.elapsed().as_secs_f64(),
            sigma.iter().map(|x| format!("{x:.3e}")).collect::<Vec<_>>().join(" ")
        );
        Ok(v.to_complex()?)
    }
}

impl<F: DeviceReal, CT: LevelReal> DeviceCorrection<'_, F, CT> {
    /// Add levels below the coarse lattice to the solves of P†DP, on the device as on the CPU
    /// (`PvEoCycle::add_levels_with`): from the test vectors `vectors` on the coarse lattice
    /// (`DeviceBasis::pv_eo_coarse_vectors`), with super-blocks of `super_blocks[ℓ]` sites per
    /// direction on level ℓ + 2 refined by `bootstrap[ℓ]`. Returns the applications of P†DP the
    /// setup took.
    pub fn add_levels<U: DeviceReal>(
        &mut self,
        vectors: &DeviceCoarse<U>,
        super_blocks: &[usize],
        bootstrap: &[LevelBootstrap],
    ) -> Result<usize, Box<dyn Error>> {
        let v = vectors.to_precision::<CT>()?;
        let levels =
            DeviceMultilevel::build(&self.coarse_d, &self.coarse, &v, super_blocks, bootstrap)?;
        let applications = levels.setup_applications;
        let levels: Rc<Levels<'static, DeviceCoarse<CT>>> =
            Rc::new(move |out: &mut DeviceCoarse<CT>, inp: &DeviceCoarse<CT>| {
                levels.apply(out, inp)
            });
        let l = levels.clone();
        self.correction
            .set_levels_d(Box::new(move |out, inp| l(out, inp)));
        self.parts.levels_d = Some(levels);
        Ok(applications)
    }

    /// The same levels for the solves of the Pauli-Villars factor, by MINRES on its Hermitian
    /// form, as the CPU has them (`PvEoCycle::add_pv_levels`, `AbsMultilevel`), from the same
    /// test vectors. Returns the applications of the coarse operator the setup took.
    pub fn add_pv_levels<U: DeviceReal>(
        &mut self,
        vectors: &DeviceCoarse<U>,
        super_blocks: &[usize],
    ) -> Result<usize, Box<dyn Error>> {
        if self.correction.params().pv_solver != CoarseKrylov::Minres {
            return Err("MultiGrid.levels_for_pauli_villars needs MINRES for the Pauli-Villars factor (Coarse_Solver_PV)".into());
        }
        let v = vectors.to_precision::<CT>()?;
        let levels = DeviceAbsMultilevel::build(&self.coarse_pv, &self.coarse, &v, super_blocks)?;
        let applications = levels.setup_applications;
        let levels: Rc<Levels<'static, DeviceCoarse<CT>>> =
            Rc::new(move |out: &mut DeviceCoarse<CT>, inp: &DeviceCoarse<CT>| levels.add(out, inp));
        let l = levels.clone();
        self.correction
            .set_levels_pv(Box::new(move |out, inp| l(out, inp)));
        self.parts.levels_pv = Some(levels);
        Ok(applications)
    }
}

/// The adjoint A† of a coarse factor A of the device for its regularized solve: applied from the
/// blocks of A by `coarse_adjoint_apply_kernel` (one process, unless `RUTTICE_COARSE_ADJOINT=copy`),
/// or a copy of it, a second coarse operator.
pub(crate) enum DeviceAdjoint<CT: LevelReal> {
    MatrixFree(Rc<MatrixFreeAdjoint<CT>>),
    Copy(Rc<DeviceCoarseOp<CT>>),
}

impl<CT: LevelReal> Clone for DeviceAdjoint<CT> {
    fn clone(&self) -> Self {
        match self {
            DeviceAdjoint::MatrixFree(p) => DeviceAdjoint::MatrixFree(p.clone()),
            DeviceAdjoint::Copy(c) => DeviceAdjoint::Copy(c.clone()),
        }
    }
}

impl<CT: LevelReal> DeviceAdjoint<CT> {
    /// The adjoint of `a`; `copy` is A† where it has been made anyway (else `a.adjoint()` is
    /// made when a copy is needed).
    fn of(
        a: &Rc<DeviceCoarseOp<CT>>,
        copy: Option<DeviceCoarseOp<CT>>,
    ) -> Result<Self, Box<dyn Error>> {
        // Read once: it changes the rounding of the coarse solves and their memory, so the run
        // says so on stderr.
        static WANTS_COPY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let wants_copy = *WANTS_COPY.get_or_init(|| {
            let copy =
                crate::env::choice("RUTTICE_COARSE_ADJOINT", &["kernel", "copy"]) == Some(1);
            if copy {
                eprintln!(
                    "RUTTICE_COARSE_ADJOINT=copy: the adjoint coarse operators are stored copies (another rounding, more memory)"
                );
            }
            copy
        });
        if !wants_copy {
            if let Some(adjoint) = a.matrix_free_adjoint()? {
                return Ok(DeviceAdjoint::MatrixFree(Rc::new(adjoint)));
            }
        }
        Ok(DeviceAdjoint::Copy(Rc::new(match copy {
            Some(c) => c,
            None => a.adjoint()?,
        })))
    }

    fn boxed<'a>(self) -> Adjoint<'a, DeviceCoarse<CT>>
    where
        CT: 'a,
    {
        match self {
            DeviceAdjoint::MatrixFree(p) => Box::new(SharedMatrixFree(p)),
            DeviceAdjoint::Copy(c) => Box::new(c),
        }
    }
}

/// A `MatrixFreeAdjoint` shared by the corrections of the same parts.
struct SharedMatrixFree<CT: LevelReal>(Rc<MatrixFreeAdjoint<CT>>);

impl<CT: LevelReal> ApplyAdjoint<DeviceCoarse<CT>> for SharedMatrixFree<CT> {
    fn apply_adjoint(&self, out: &mut DeviceCoarse<CT>, inp: &DeviceCoarse<CT>) {
        self.0.apply(out, inp);
    }
}

impl<CT: LevelReal> DeviceParts<CT> {
    /// The prolongation the parts were made on.
    pub(crate) fn basis(&self) -> &DeviceBasis {
        &self.basis
    }
}

/// The share of |x|² on each s of the fifth dimension, one line for each γ5, and the share of the
/// 1 % of the sites of the four-dimensional lattice that hold the most of it.
fn print_profile<F: DeviceReal>(name: &str, x: &DeviceSpinor<F>) -> Result<(), Box<dyn Error>> {
    let ls = x.ls;
    let host = x.to_host()?;
    let mut profile = vec![[0.0f64; 2]; ls];
    let mut sites = Vec::new();
    for spinor in host.as_slice().chunks_exact(24 * ls) {
        let mut site = 0.0;
        for (s_5th, w) in spinor.chunks_exact(24).enumerate() {
            for c in 0..12 {
                let plus = (w[c] + w[12 + c]).powi(2) / 2.0;
                let minus = (w[c] - w[12 + c]).powi(2) / 2.0;
                profile[s_5th][0] += plus;
                profile[s_5th][1] += minus;
                site += plus + minus;
            }
        }
        sites.push(site);
    }
    let total: f64 = sites.iter().sum();
    sites.sort_by(|a, b| b.total_cmp(a));
    let top: f64 = sites.iter().take(sites.len() / 100).sum();
    for (k, sign) in ["+", "-"].iter().enumerate() {
        let line: Vec<String> = profile
            .iter()
            .map(|p| format!("{:.1e}", p[k] / total))
            .collect();
        println!("{name} g5{sign} {}", line.join(" "));
    }
    println!("{name} on the top 1 % of the sites {:.3}", top / total);
    Ok(())
}

//! Eigenvalues of fermion operators from an eigensolver file (`params::EigenParams`): Lanczos
//! (`eigen::lanczos`) for the Hermitian modes, Krylov-Schur Arnoldi (`eigen::arnoldi`) for any,
//! on Wilson, clover and domain-wall fermions, printed as a table.

use super::log::{block, item, scientific, signed};
use super::params::{Backend, EigenParams, EigensolverType, FermionType, MultMode, OperatorType};
use super::CliError;
use crate::eigen::{arnoldi, lanczos, resolvent_norms, Resolvent};
use crate::fermion::{
    Bound, Clover, CloverParams, EoForm, FermionOp, Mdwf, MdwfParams, PvEvenOdd, Variant, Wilson,
    WilsonParams,
};
use crate::kernel::Dirac;
use crate::solver::preconditioner::multigrid::random_even;
use crate::{
    random_fifth, random_spinor, Adjoint, Comm, Field, Gauge, Half, HermitianPart, Lattice,
    LinearFn, LinearOp, NDim, Normal, Parity, Spinor, Vector, C64,
};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// An operator with its adjoint.
type Dyn<'a, V> = Box<dyn LinearOp<V> + 'a>;

/// The operator of the mode made of `d` (`h`: γ5 D, when the mode is H).
fn of_mode<'a, V: Vector + 'a>(
    mode: MultMode,
    d: impl LinearOp<V> + 'a,
    h: Option<Box<dyn LinearOp<V> + 'a>>,
    like: &V,
) -> Dyn<'a, V> {
    match mode {
        MultMode::D => Box::new(d),
        MultMode::Ddag => Box::new(Adjoint(d)),
        MultMode::DdagD => Box::new(Normal::new(d, like)),
        MultMode::DDdag => Box::new(Normal::new(Adjoint(d), like)),
        MultMode::H => h.expect("H is refused where it is not defined"),
        MultMode::ReD => Box::new(HermitianPart::new(d, like)),
        MultMode::Hsym => unreachable!("Hsym has its own run (`EigenBackend::hsym`)"),
    }
}

/// One eigenpair as printed.
struct Row {
    value: C64,
    residual: f64,
}

/// What a run found.
struct Found {
    rows: Vec<Row>,
    within: usize,
    converged: bool,
    restarts: usize,
    applications: usize,
    /// σ_min(z − A) at the points of `Pseudospectrum`.
    resolvents: Vec<Resolvent>,
    /// The seconds of the eigenpairs; those of the resolvents.
    seconds: [f64; 2],
    /// Lines printed after the table (the pairing of `Hsym`).
    notes: Vec<String>,
}

fn solve<V: Vector>(p: &EigenParams, a: &mut Dyn<'_, V>, start: &V) -> Found {
    let mut a: &mut dyn LinearOp<V> = a.as_mut();
    let e = &p.eigensolver;
    let start_eigen = Instant::now();
    let found = match e.eigensolver_type {
        EigensolverType::Lanczos => {
            let r = lanczos(&mut a, start, e.lanczos());
            Found {
                rows: r
                    .values
                    .iter()
                    .zip(&r.residuals)
                    .map(|(l, res)| Row {
                        value: C64::new(*l, 0.0),
                        residual: *res,
                    })
                    .collect(),
                within: r.within_threshold,
                converged: r.converged,
                restarts: r.restarts,
                applications: r.applications,
                resolvents: Vec::new(),
                seconds: [0.0; 2],
                notes: Vec::new(),
            }
        }
        EigensolverType::Arnoldi => {
            let r = arnoldi(&mut a, start, e.arnoldi());
            Found {
                rows: r
                    .values
                    .iter()
                    .zip(&r.residuals)
                    .map(|(l, res)| Row {
                        value: *l,
                        residual: *res,
                    })
                    .collect(),
                within: r.within_threshold,
                converged: r.converged,
                restarts: r.restarts,
                applications: r.applications,
                resolvents: Vec::new(),
                seconds: [0.0; 2],
                notes: Vec::new(),
            }
        }
    };
    let eigen_seconds = start_eigen.elapsed().as_secs_f64();
    let start_resolvents = Instant::now();
    let resolvents = p.pseudospectrum.as_ref().map_or(Vec::new(), |ps| {
        resolvent_norms(&mut a, &ps.all_points(), start, e.lanczos_singular())
    });
    Found {
        resolvents,
        seconds: [eigen_seconds, start_resolvents.elapsed().as_secs_f64()],
        ..found
    }
}

/// What a backend supplies to an eigensolver run: its operators, and the starting vectors (made
/// on the host, the same on every backend) moved to it. The choice of the operator of the mode
/// and the solve (`found`) are the same for all.
trait EigenBackend {
    /// Fields on all sites, four- or five-dimensional.
    type Whole: Vector;
    /// Fields on the even sites.
    type Half: Vector;
    type Wilson: FermionOp<Self::Whole>;
    type Clover: FermionOp<Self::Whole>;
    type Mdwf: FermionOp<Self::Whole>;

    fn lattice(&self) -> &Arc<Lattice>;
    fn wilson(&self, params: WilsonParams) -> Result<Self::Wilson, CliError>;
    fn clover(&self, params: CloverParams) -> Result<Self::Clover, CliError>;
    /// The domain-wall operator with Neff's `alpha`.
    fn mdwf(&self, params: MdwfParams, alpha: f64) -> Result<Self::Mdwf, CliError>;
    fn whole(&self, x: Field<f64, Spinor>) -> Result<Self::Whole, CliError>;
    /// A random field on the even sites of `d`.
    fn even(&self, d: &Self::Mdwf, seed: u64) -> Result<Self::Half, CliError>;
    /// The Pauli-Villars preconditioned operator of `d` and `pv` on the even sites.
    fn pv_even<'a>(
        &self,
        d: &'a Self::Mdwf,
        pv: &'a Self::Mdwf,
        form: EoForm,
        like: &Self::Half,
    ) -> Dyn<'a, Self::Half>;
    /// exp/hsym: B5⁻¹ of `d` (B5 = b − cY at its mass) on fields of all sites.
    fn b5_inv<'a>(
        &self,
        d: &'a Self::Mdwf,
    ) -> Result<Box<dyn LinearFn<Self::Whole> + 'a>, CliError>;
    /// exp/hsym: `out = Γ5 inp`.
    fn gamma5(d: &Self::Mdwf, out: &mut Self::Whole, inp: &Self::Whole);
    /// exp/hsym: |x|² of a single field on each s, summed over the processes.
    fn by_s(x: &Self::Whole) -> Vec<f64>;
}

/// The operator the file names, on the backend `b`, its eigenpairs.
fn found<B: EigenBackend>(p: &EigenParams, b: &B) -> Result<Found, CliError> {
    let e = &p.eigensolver;
    let f = &p.fopr;
    let mode = e.fermion_mult_mode;
    Ok(match f.fermion_type {
        FermionType::DomainWall => {
            let d = b.mdwf(f.mdwf(f.mass()), f.neff_alpha)?;
            match e.operator() {
                OperatorType::Lexical if mode == MultMode::Hsym => hsym(p, b, &d)?,
                OperatorType::Lexical => {
                    let x0 = b.whole(random_fifth(b.lattice(), f.ls(), e.seed))?;
                    let h: Dyn<'_, _> = Box::new(Bound::new(&d, Variant::Gamma5D));
                    let mut a = of_mode(mode, Bound::new(&d, Variant::D), Some(h), &x0);
                    solve(p, &mut a, &x0)
                }
                o => {
                    let pv = b.mdwf(
                        f.mdwf(f.quark_mass_pauli_villars),
                        f.neff_alpha_pauli_villars,
                    )?;
                    let form = if o == OperatorType::PvLeft {
                        EoForm::Left
                    } else {
                        EoForm::Right
                    };
                    let x0 = b.even(&d, e.seed)?;
                    let mut a = of_mode(mode, b.pv_even(&d, &pv, form, &x0), None, &x0);
                    solve(p, &mut a, &x0)
                }
            }
        }
        FermionType::Wilson | FermionType::Clover => {
            let boundary = f.boundary_config().map(Into::into);
            let kappa = f.hopping_parameter.expect("checked");
            let x0 = b.whole(random_spinor(b.lattice(), 1, e.seed))?;
            match f
                .clover_coefficient
                .filter(|_| f.fermion_type == FermionType::Clover)
            {
                Some(csw) => {
                    let op = b.clover(CloverParams {
                        kappa,
                        csw,
                        boundary,
                    })?;
                    let h: Dyn<'_, _> = Box::new(Bound::new(&op, Variant::Gamma5D));
                    let mut a = of_mode(mode, Bound::new(&op, Variant::D), Some(h), &x0);
                    solve(p, &mut a, &x0)
                }
                None => {
                    let op = b.wilson(WilsonParams { kappa, boundary })?;
                    let h: Dyn<'_, _> = Box::new(Bound::new(&op, Variant::Gamma5D));
                    let mut a = of_mode(mode, Bound::new(&op, Variant::D), Some(h), &x0);
                    solve(p, &mut a, &x0)
                }
            }
        }
    })
}
/// The CPU: the fields in the usual layout, the Pauli-Villars operator with its blocks fused
/// (`PvEvenOdd`).
struct OnCpu<'a> {
    lat: &'a Arc<Lattice>,
    u: &'a Field<f64, Gauge>,
}

fn operator_error(e: crate::fermion::GaugeError) -> CliError {
    CliError::Operator {
        quark: 1,
        source: e,
    }
}

impl EigenBackend for OnCpu<'_> {
    type Whole = Field<f64, Spinor>;
    type Half = Field<f64, Spinor, Half>;
    type Wilson = Wilson<f64>;
    type Clover = Clover<f64>;
    type Mdwf = Mdwf<f64, Dirac>;

    fn lattice(&self) -> &Arc<Lattice> {
        self.lat
    }

    fn wilson(&self, params: WilsonParams) -> Result<Wilson<f64>, CliError> {
        let mut op = Wilson::<f64>::new(self.lat, params);
        op.set_gauge(self.u).map_err(operator_error)?;
        Ok(op)
    }

    fn clover(&self, params: CloverParams) -> Result<Clover<f64>, CliError> {
        let mut op = Clover::<f64>::new(self.lat, params);
        op.set_gauge(self.u).map_err(operator_error)?;
        Ok(op)
    }

    fn mdwf(&self, params: MdwfParams, alpha: f64) -> Result<Mdwf<f64, Dirac>, CliError> {
        let mut op = Mdwf::<f64, Dirac>::new(self.lat, params);
        op.set_gauge(self.u).map_err(operator_error)?;
        op.set_alpha(alpha);
        Ok(op)
    }

    fn whole(&self, x: Field<f64, Spinor>) -> Result<Field<f64, Spinor>, CliError> {
        Ok(x)
    }

    fn even(&self, d: &Mdwf<f64, Dirac>, seed: u64) -> Result<Field<f64, Spinor, Half>, CliError> {
        let index = d
            .even_odd_index()
            .ok_or_else(|| CliError::Run("no even-odd decomposition".into()))?;
        let mut x = random_even::<f64>(self.lat, index, d.params().ls, 1, seed);
        x.set_parity(Parity::Even);
        Ok(x)
    }

    fn pv_even<'a>(
        &self,
        d: &'a Mdwf<f64, Dirac>,
        pv: &'a Mdwf<f64, Dirac>,
        form: EoForm,
        like: &Field<f64, Spinor, Half>,
    ) -> Dyn<'a, Field<f64, Spinor, Half>> {
        Box::new(PvEvenOdd::new(d, pv, form, like))
    }

    fn b5_inv<'a>(
        &self,
        d: &'a Mdwf<f64, Dirac>,
    ) -> Result<Box<dyn LinearFn<Field<f64, Spinor>> + 'a>, CliError> {
        Ok(Box::new(CpuB5Inv(d)))
    }

    fn gamma5(d: &Mdwf<f64, Dirac>, out: &mut Field<f64, Spinor>, inp: &Field<f64, Spinor>) {
        d.mult_gamma5_on(out, inp);
    }

    fn by_s(x: &Field<f64, Spinor>) -> Vec<f64> {
        by_s(x)
    }
}

/// exp/hsym: B5⁻¹ of the CPU operator.
struct CpuB5Inv<'a>(&'a Mdwf<f64, Dirac>);

impl LinearFn<Field<f64, Spinor>> for CpuB5Inv<'_> {
    fn mult(&mut self, out: &mut Field<f64, Spinor>, inp: &Field<f64, Spinor>) {
        crate::fit(out, inp);
        self.0.mult_b5(out, inp, true);
    }
}

/// exp/hsym: the eigenpairs of smallest (or largest) |λ| of H = Γ5 D B5⁻¹ and how Γ5 pairs
/// them, on the backend `b`.
fn hsym<B: EigenBackend>(p: &EigenParams, b: &B, d: &B::Mdwf) -> Result<Found, CliError> {
    let e = &p.eigensolver;
    let x0 = b.whole(random_fifth(b.lattice(), p.fopr.ls(), e.seed))?;
    let mut h = HsymOp {
        b5_inv: b.b5_inv(d)?,
        g5d: Bound::new(d, Variant::Gamma5D),
        tmp: x0.zeros_like(),
    };
    let start = Instant::now();
    let r = lanczos(&mut h, &x0, e.lanczos());
    let seconds = start.elapsed().as_secs_f64();
    let notes = hsym_pairing::<B>(d, &mut h, &r.values, &r.vectors);
    Ok(Found {
        rows: r
            .values
            .iter()
            .zip(&r.residuals)
            .map(|(l, res)| Row {
                value: C64::new(*l, 0.0),
                residual: *res,
            })
            .collect(),
        within: r.within_threshold,
        converged: r.converged,
        restarts: r.restarts,
        applications: r.applications,
        resolvents: Vec::new(),
        seconds: [seconds, 0.0],
        notes,
    })
}

/// exp/hsym: H = Γ5 D B5⁻¹ on the whole lattice (α = 1). D B5⁻¹ is Γ5-Hermitian
/// (Γ5 D† Γ5 = B5 D B5⁻¹, Γ5 B5† Γ5 = B5), so H is Hermitian for any c.
struct HsymOp<'a, O: FermionOp<V>, V> {
    b5_inv: Box<dyn LinearFn<V> + 'a>,
    g5d: Bound<'a, O, V>,
    tmp: V,
}

impl<O: FermionOp<V>, V: Vector> LinearFn<V> for HsymOp<'_, O, V> {
    fn mult(&mut self, out: &mut V, inp: &V) {
        self.b5_inv.mult(&mut self.tmp, inp);
        self.g5d.mult(out, &self.tmp);
    }
}

impl<O: FermionOp<V>, V: Vector> LinearOp<V> for HsymOp<'_, O, V> {
    fn mult_dag(&mut self, out: &mut V, inp: &V) {
        self.mult(out, inp);
    }
}

/// exp/hsym: for the eigenpairs H φ_i = λ_i φ_i, how Γ5 maps them. Γ5 φ_i is a unit vector.
/// If the modes pair (Γ5 φ_i ≈ φ_j with λ_j ≈ −λ_i), its weight Σ_j |G_ij|² on the found modes,
/// G_ij = <φ_j|Γ5 φ_i>, is near 1 on one mode and |H Γ5 φ_i| ≈ |λ_i|; if Γ5 φ_i lies outside the
/// low spectrum, the weight is small and |H Γ5 φ_i| is of order one. Also |φ_i|² on each s.
fn hsym_pairing<B: EigenBackend>(
    d: &B::Mdwf,
    h: &mut HsymOp<'_, B::Mdwf, B::Whole>,
    values: &[f64],
    vectors: &[B::Whole],
) -> Vec<String> {
    let k = vectors.len();
    let mut lines = vec![format!(
        "  {} modes, {} with lambda > 0 and {} with lambda < 0",
        k,
        values.iter().filter(|l| **l > 0.0).count(),
        values.iter().filter(|l| **l < 0.0).count()
    )];
    lines.push(
        "     i  lambda_i       partner j  lambda_j       |G_ij|^2  weight in span  |H G5 phi_i|  |phi_i|^2 on s < Ls/2, s >= Ls/2".into(),
    );
    let mut profiles = Vec::new();
    for (i, phi) in vectors.iter().enumerate() {
        let mut g = phi.zeros_like();
        B::gamma5(d, &mut g, phi);
        let overlaps: Vec<f64> = vectors
            .iter()
            .map(|psi| {
                let mut z = [C64::ZERO];
                psi.dot(&g, &mut z);
                z[0].norm_sqr()
            })
            .collect();
        let weight: f64 = overlaps.iter().sum();
        let (j, best) =
            overlaps.iter().enumerate().fold(
                (0, -1.0),
                |(bj, b), (j, o)| if *o > b { (j, *o) } else { (bj, b) },
            );
        let mut hg = g.zeros_like();
        h.mult(&mut hg, &g);
        let mut n = [0.0];
        hg.norm_sqr(&mut n);
        let profile = B::by_s(phi);
        let ls = profile.len();
        let low: f64 = profile[..ls / 2].iter().sum();
        let high: f64 = profile[ls / 2..].iter().sum();
        lines.push(format!(
            "  {i:4}  {:+.6e}  {j:9}  {:+.6e}  {best:.4}    {weight:.4}          {:.4e}    {low:.4} {high:.4}",
            values[i],
            values[j],
            n[0].sqrt()
        ));
        profiles.push(profile);
    }
    lines.push("  |phi_i|^2 by s = 0 .. Ls-1".into());
    for (i, p) in profiles.iter().enumerate() {
        let s: Vec<String> = p.iter().map(|x| format!("{x:.4}")).collect();
        lines.push(format!("  {i:4}  {}", s.join(" ")));
    }
    lines
}

/// |x|² of a single five-dimensional field on each s, summed over the processes.
fn by_s(x: &Field<f64, Spinor>) -> Vec<f64> {
    assert_eq!(x.num_vectors(), 1);
    let ls = x.ls();
    let spinor = x.site_len() / ls;
    let mut p = vec![0.0; ls];
    for site in 0..x.num_sites() {
        for (s, chunk) in x.site(0, site).chunks(spinor).enumerate() {
            p[s] += chunk.iter().map(|v| v * v).sum::<f64>();
        }
    }
    x.lattice().comm.sum(&mut p);
    p
}

/// The device (`Main.backend : cuda_bridge`): every field on it, the Pauli-Villars operator made
/// of the even-odd blocks (`PvRatio`).
#[cfg(feature = "cuda-bridge")]
mod device {
    use super::{CliError, Dyn, EigenBackend};
    use crate::backend::cuda_bridge::{
        CudaClover, CudaError, CudaMdwf, CudaWilson, DeviceParities, DeviceSpinor,
    };
    use crate::fermion::{CloverParams, EoForm, FermionOp, MdwfParams, PvRatio, WilsonParams};
    use crate::fermion::{Dagger, EvenOdd, SplitParity};
    use crate::solver::preconditioner::multigrid::random_even;
    use crate::LinearFn;
    use crate::{EvenOddIndex, Field, Gauge, Lattice, Parity, Spinor};
    use std::sync::Arc;

    fn device(e: CudaError) -> CliError {
        CliError::Run(format!("Main.backend cuda_bridge: {e}"))
    }

    pub(super) struct OnDevice<'a> {
        lat: &'a Arc<Lattice>,
        u: &'a Field<f64, Gauge>,
    }

    impl<'a> OnDevice<'a> {
        pub(super) fn new(lat: &'a Arc<Lattice>, u: &'a Field<f64, Gauge>) -> Self {
            Self { lat, u }
        }

        fn gauged<O: FermionOp<DeviceSpinor>>(&self, mut op: O) -> Result<O, CliError> {
            op.set_gauge(self.u).map_err(super::operator_error)?;
            Ok(op)
        }
    }

    impl EigenBackend for OnDevice<'_> {
        type Whole = DeviceSpinor;
        type Half = DeviceSpinor;
        type Wilson = CudaWilson;
        type Clover = CudaClover;
        type Mdwf = CudaMdwf;

        fn lattice(&self) -> &Arc<Lattice> {
            self.lat
        }

        fn wilson(&self, params: WilsonParams) -> Result<CudaWilson, CliError> {
            self.gauged(CudaWilson::new(self.lat, params).map_err(device)?)
        }

        fn clover(&self, params: CloverParams) -> Result<CudaClover, CliError> {
            self.gauged(CudaClover::new(self.lat, params).map_err(device)?)
        }

        fn mdwf(&self, params: MdwfParams, alpha: f64) -> Result<CudaMdwf, CliError> {
            let mut op = self.gauged(CudaMdwf::new(self.lat, params).map_err(device)?)?;
            op.set_alpha(alpha);
            Ok(op)
        }

        fn whole(&self, x: Field<f64, Spinor>) -> Result<DeviceSpinor, CliError> {
            DeviceSpinor::from_host(&x).map_err(device)
        }

        fn even(&self, d: &CudaMdwf, seed: u64) -> Result<DeviceSpinor, CliError> {
            let index = EvenOddIndex::new(self.lat);
            let mut x = random_even::<f64>(self.lat, &index, d.params().ls, 1, seed);
            x.set_parity(Parity::Even);
            DeviceSpinor::from_host_half(&x, &index).map_err(device)
        }

        fn pv_even<'b>(
            &self,
            d: &'b CudaMdwf,
            pv: &'b CudaMdwf,
            form: EoForm,
            like: &DeviceSpinor,
        ) -> Dyn<'b, DeviceSpinor> {
            let odd = DeviceSpinor::zeros_half(self.lat, d.params().ls, Parity::Odd)
                .expect("fields on the device");
            Box::new(PvRatio::new(d, pv, form, like, &odd))
        }

        fn b5_inv<'b>(
            &self,
            d: &'b CudaMdwf,
        ) -> Result<Box<dyn LinearFn<DeviceSpinor> + 'b>, CliError> {
            let b5 = CudaMdwf::on_the_links_of(d, d.params().b5_site()).map_err(device)?;
            let half =
                |parity| DeviceSpinor::zeros_half(self.lat, d.params().ls, parity).map_err(device);
            Ok(Box::new(DeviceB5Inv {
                work: b5.even_odd_work(),
                b5,
                halves: [half(Parity::Even)?, half(Parity::Odd)?],
                out: [half(Parity::Even)?, half(Parity::Odd)?],
            }))
        }

        fn gamma5(d: &CudaMdwf, out: &mut DeviceSpinor, inp: &DeviceSpinor) {
            d.mult_gamma5_on(out, inp);
        }

        fn by_s(x: &DeviceSpinor) -> Vec<f64> {
            super::by_s(&x.to_host().expect("a field from the device"))
        }
    }

    /// exp/hsym: B5⁻¹ on the device, the site part of an operator whose C is B5, applied to
    /// the two parities of a field in turn.
    struct DeviceB5Inv {
        b5: CudaMdwf,
        work: <CudaMdwf as EvenOdd<DeviceSpinor>>::Work,
        halves: [DeviceSpinor; 2],
        out: [DeviceSpinor; 2],
    }

    impl LinearFn<DeviceSpinor> for DeviceB5Inv {
        fn mult(&mut self, out: &mut DeviceSpinor, inp: &DeviceSpinor) {
            crate::fit(out, inp);
            for (k, parity) in [Parity::Even, Parity::Odd].into_iter().enumerate() {
                DeviceParities.extract(&mut self.halves[k], inp, parity);
                self.b5.diag_inv(
                    &mut self.work,
                    &mut self.out[k],
                    &self.halves[k],
                    parity,
                    Dagger::No,
                );
                DeviceParities.insert(out, &self.out[k]);
            }
        }
    }
}

/// The eigenvalues, the pairing of `Hsym` and σ_min(z − A) in the log; returned: their rows as
/// `Output.file` has them, numbers only.
fn write_eigenvalues(
    p: &EigenParams,
    found: &Found,
    out: &mut dyn Write,
) -> std::io::Result<String> {
    let e = &p.eigensolver;
    let complex = e.eigensolver_type == EigensolverType::Arnoldi;
    let value = |z: &C64| match complex {
        true => format!("{}  {}", signed(z.re, 16), signed(z.im, 16)),
        false => signed(z.re, 16),
    };
    let small = |x: f64| scientific(x, 6);
    let names = match complex {
        true => format!("{:<23}  {:<23}", "Re lambda", "Im lambda"),
        false => format!("{:<23}", "lambda"),
    };
    let head = format!("{names}  |A x - lambda x|^2");
    let mut table = format!("#    k  {head}\n");
    block(out, "Eigenvalues")?;
    writeln!(out, "     k  {head}   Status")?;
    for (k, r) in found.rows.iter().enumerate() {
        let residual = r.residual * r.residual;
        let row = format!("  {k:4}  {}  {:>18}", value(&r.value), small(residual));
        // With a threshold the solver stops once the eigenvalue at it has converged: those past
        // it are not asked for.
        let status = match (
            residual < e.convergence_criterion_squared,
            k == found.within,
        ) {
            (true, true) if e.threshold_value.is_some() => "OK (threshold)",
            (true, _) => "OK",
            (false, _) if e.threshold_value.is_some() && k > found.within && found.converged => {
                "past threshold"
            }
            _ => "NOT CONVERGED",
        };
        writeln!(out, "{row}   {status}")?;
        table.push_str(&row);
        table.push('\n');
    }
    let how = match found.converged {
        true => "converged in",
        false => "NOT CONVERGED after",
    };
    let (n, applications) = (found.restarts, found.applications);
    let within = e.threshold_value.map_or(String::new(), |t| {
        format!(" | {} eigenvalues before the threshold {t}", found.within)
    });
    item(
        out,
        "Solver",
        format_args!("{how} {n} restarts | {applications} applications of the operator{within}"),
    )?;
    if !found.notes.is_empty() {
        block(out, "Gamma5 pairing")?;
        for line in &found.notes {
            writeln!(out, "{line}")?;
        }
    }
    if !found.resolvents.is_empty() {
        block(out, "Pseudospectrum")?;
        let head = format!(
            "{:<23}  {:<23}  {:<22}  applications",
            "Re z", "Im z", "sigma_min(z - A)"
        );
        writeln!(out, "     {head}   Status")?;
        table.push_str(&format!("#    {head}\n"));
        for r in &found.resolvents {
            let row = format!(
                "  z  {}  {}  {:>22}  {:>12}",
                signed(r.z.re, 16),
                signed(r.z.im, 16),
                scientific(r.sigma_min, 16),
                r.applications
            );
            let status = if r.converged { "OK" } else { "NOT CONVERGED" };
            writeln!(out, "{row}   {status}")?;
            table.push_str(&row);
            table.push('\n');
        }
    }
    Ok(table)
}

/// The block of the times and the work.
fn write_work(
    p: &EigenParams,
    found: &Found,
    work: &crate::meter::Counts,
    start: Instant,
    out: &mut dyn Write,
    comm: &dyn Comm,
) -> std::io::Result<()> {
    let total = start.elapsed().as_secs_f64();
    let [eigen, resolvents] = found.seconds;
    let mut timing = vec![("Eigensolver".to_string(), eigen)];
    if !found.resolvents.is_empty() {
        timing.push(("Resolvents".to_string(), resolvents));
    }
    timing.push(("Setup / IO".to_string(), total - eigen - resolvents));
    #[cfg(feature = "cuda-bridge")]
    let device = (p.main.backend == Backend::CudaBridge).then(|| {
        let whole = crate::backend::cuda_bridge::device_info().map(|d| d.memory);
        (crate::backend::cuda_bridge::device_memory().1, whole)
    });
    #[cfg(not(feature = "cuda-bridge"))]
    let device = {
        let _ = p;
        None
    };
    super::log::Performance {
        timing,
        total,
        part: "Eigensolver",
        seconds: eigen + resolvents,
        work,
        sweeps: None,
        device,
    }
    .write(out, comm)
}

/// Run an eigensolver file on the processes of `comm`; only rank 0 should be given a real
/// `out`.
pub fn run_on(
    p: &EigenParams,
    file: &Path,
    out: &mut dyn Write,
    comm: Arc<dyn Comm>,
) -> Result<(), CliError> {
    let run = |e: std::io::Error| CliError::Run(e.to_string());
    let relative = |q: &PathBuf| file.parent().map_or(q.clone(), |d| d.join(q));
    let size = p.main.lattice_size;
    let requested = (p.main.grid_size != [1; NDim]).then_some(p.main.grid_size);
    let grid = super::grid_for(size, requested, comm.size())?;
    let start = Instant::now();
    p.write_main(out, file, grid).map_err(run)?;
    let lat = Lattice::new(size, grid, comm);
    // Stout smearing on the device for `cuda_bridge`, as for the propagators.
    let smearing = p.gauge_smearing.as_ref();
    let u = match p.main.backend {
        #[cfg(feature = "cuda-bridge")]
        Backend::CudaBridge => super::load_links_on_device(&lat, &p.gauge, smearing, file, out)
            .map_err(|e| CliError::Run(e.to_string()))?,
        #[cfg(not(feature = "cuda-bridge"))]
        Backend::CudaBridge => unreachable!("refused when the file is read"),
        _ => super::load_links(&lat, &p.gauge, smearing, file, out)?,
    };
    p.write_solver(out).map_err(run)?;
    let e = &p.eigensolver;
    let counted = crate::meter::Counts::now();
    let found = match p.main.backend {
        #[cfg(feature = "cuda-bridge")]
        Backend::CudaBridge => found(p, &device::OnDevice::new(&lat, &u)),
        #[cfg(not(feature = "cuda-bridge"))]
        Backend::CudaBridge => unreachable!("refused when the file is read"),
        _ => found(p, &OnCpu { lat: &lat, u: &u }),
    }?;
    let work = crate::meter::Counts::now().since(&counted);
    let table = write_eigenvalues(p, &found, out).map_err(run)?;
    write_work(p, &found, &work, start, out, lat.comm.as_ref()).map_err(run)?;
    if let Some(path) = p.output.file.as_ref().filter(|_| lat.comm.rank() == 0) {
        let path = relative(path);
        std::fs::write(&path, &table).map_err(|e| CliError::Io { path, source: e })?;
    }
    if let Some(r) = found.resolvents.iter().find(|r| !r.converged) {
        return Err(CliError::NotConverged(format!(
            "sigma_min(z - A) at z = {:+e} {:+e} i did not converge in {} restarts (Eigensolver.maximum_number_of_iteration)",
            r.z.re, r.z.im, e.maximum_number_of_iteration
        )));
    }
    if !found.converged {
        return Err(CliError::NotConverged(format!(
            "the eigensolver did not converge in {} restarts (Eigensolver.maximum_number_of_iteration)",
            found.restarts
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SingleComm;

    fn conf() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/conf_04040408.txt")
    }

    /// The eigenvalues the run of `text` prints.
    fn eigenvalues(text: &str) -> Vec<f64> {
        let p = EigenParams::from_yaml(text).unwrap();
        let mut out = Vec::new();
        run_on(&p, &conf(), &mut out, Arc::new(SingleComm)).unwrap();
        let out = String::from_utf8(out).unwrap();
        let values: Vec<f64> = out
            .lines()
            .filter(|l| {
                l.split_whitespace()
                    .next()
                    .is_some_and(|k| k.parse::<usize>().is_ok())
            })
            .filter_map(|l| l.split_whitespace().nth(1)?.parse().ok())
            .collect();
        assert!(!values.is_empty(), "no eigenvalue in\n{out}");
        values
    }

    /// Bridge++'s test `Eigensolver` (clover, κ 0.12, c_SW 1, H = γ5 D, abs_ascending on the
    /// 4³×8 configuration) on `backend`: its `expected_result`, the eigenvalue of smallest
    /// magnitude, is 0.15203194923405. Fewer vectors than Bridge++'s 20 + 50 keep the test short.
    /// With `Pseudospectrum`, σ_min(0 − H) is the same number.
    fn bridge_eigensolver_test_on(backend: &str) {
        let text = format!(
            "Main:\n  lattice_size : [4, 4, 4, 8]\n  backend : {backend}\nGauge:\n  config_filename_input : {}\nFopr:\n  fermion_type : Clover\n  hopping_parameter : 0.12\n  clover_coefficient : 1.0\nEigensolver:\n  eigensolver_type : IRLanczos\n  fermion_mult_mode : H\n  eigensolver_mode : abs_ascending\n  number_of_wanted_eigenvectors : 4\n  number_of_working_eigenvectors : 24\n  convergence_criterion_squared : 1.0e-24\n  maximum_number_of_iteration : 500\n",
            conf().display()
        );
        let first = eigenvalues(&text)[0];
        assert!((first - 0.15203194923405).abs() < 1e-12, "{first}");
        // H is Hermitian: σ_min(z − H) is the distance from z to its spectrum, at z = 0 the
        // eigenvalue of smallest magnitude.
        let text = format!("{text}Pseudospectrum:\n  points : [[0.0, 0.0]]\n");
        let p = EigenParams::from_yaml(&text).unwrap();
        let mut out = Vec::new();
        run_on(&p, &conf(), &mut out, Arc::new(SingleComm)).unwrap();
        let out = String::from_utf8(out).unwrap();
        let sigma: f64 = out
            .lines()
            .find(|l| l.trim_start().starts_with("z "))
            .and_then(|l| l.split_whitespace().nth(3)?.parse().ok())
            .unwrap_or_else(|| panic!("no sigma_min in\n{out}"));
        assert!((sigma - 0.15203194923405).abs() < 1e-12, "{out}");
    }

    #[test]
    fn bridge_eigensolver_test() {
        bridge_eigensolver_test_on("cpu");
    }

    #[cfg(feature = "cuda-bridge")]
    #[test]
    fn bridge_eigensolver_test_on_the_device() {
        bridge_eigensolver_test_on("cuda_bridge");
    }

    /// The lowest singular values squared of the Pauli-Villars operator in the left form, with
    /// Neff's α, the same on the device as on the CPU.
    #[cfg(feature = "cuda-bridge")]
    #[test]
    fn pauli_villars_modes_on_the_device_are_those_on_the_cpu() {
        let text = |backend: &str| {
            format!(
                "Main:\n  lattice_size : [4, 4, 4, 8]\n  backend : {backend}\nGauge:\n  config_filename_input : {}\nFopr:\n  fermion_type : Mobius\n  quark_mass : 0.01\n  domain_wall_height : 1.8\n  extent_of_5th_dimension : 8\n  coefficient_b : 1.5\n  coefficient_c : 0.5\n  boundary_condition : [1, 1, 1, -1]\n  neff_alpha : 1.3\n  neff_alpha_pauli_villars : 1.3\nEigensolver:\n  eigensolver_type : IRLanczos\n  fermion_mult_mode : DdagD\n  operator_type : PV_left\n  eigensolver_mode : ascending\n  number_of_wanted_eigenvectors : 2\n  number_of_working_eigenvectors : 16\n  convergence_criterion_squared : 1.0e-20\n  maximum_number_of_iteration : 1000\n",
                conf().display()
            )
        };
        let (cpu, device) = (eigenvalues(&text("cpu")), eigenvalues(&text("cuda_bridge")));
        assert_eq!(cpu.len(), device.len());
        for (c, d) in cpu.iter().zip(&device) {
            assert!(
                (c - d).abs() < 1e-12 * c.abs(),
                "cpu {cpu:?}, device {device:?}"
            );
        }
    }
}

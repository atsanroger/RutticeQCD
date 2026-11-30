//! Eigenvalues of fermion operators from an eigensolver file (`params::EigenParams`): Lanczos
//! (`eigen::lanczos`) for the Hermitian modes, Krylov-Schur Arnoldi (`eigen::arnoldi`) for any,
//! on Wilson, clover and domain-wall fermions, printed as a table.

use super::params::{Backend, EigenParams, EigensolverType, FermionType, MultMode, OperatorType};
use super::CliError;
use crate::eigen::{arnoldi, lanczos, resolvent_norms, Resolvent};
use crate::fermion::{
    Bound, Clover, CloverParams, EoForm, FermionOp, Mdwf, MdwfParams, PvEvenOdd, Variant, Wilson,
    WilsonParams,
};
use crate::kernel::Dirac;
use crate::numerics::hermitian_eigen;
use crate::solver::preconditioner::multigrid::random_even;
use crate::{
    random_fifth, random_spinor, Adjoint, Comm, Field, Gauge, Half, HermitianPart, Lattice,
    LinearFn, LinearOp, Normal, Parity, Spinor, Vector, C64, ND,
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
    /// exp/hsym: a copy of `x` on the host.
    fn host(x: &Self::Whole) -> Field<f64, Spinor>;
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

    fn host(x: &Field<f64, Spinor>) -> Field<f64, Spinor> {
        let mut y = x.zeros_like();
        y.copy_from(x);
        y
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
    let mut notes = hsym_pairing::<B>(d, &mut h, &r.values, &r.vectors);
    if let Ok(s) = std::env::var("RUTTICE_SIGN_BLOCKS") {
        let blocks: Vec<usize> = s.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        let blocks: [usize; 4] = blocks.try_into().map_err(|_| {
            CliError::Invalid("RUTTICE_SIGN_BLOCKS: four block sizes, e.g. 2,2,2,2".into())
        })?;
        notes.extend(sign_basis_check::<B>(
            b, d, &mut h, &r.values, &r.vectors, blocks,
        )?);
    }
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
        "# Hsym pairing: {} modes, {} with lambda > 0 and {} with lambda < 0",
        k,
        values.iter().filter(|l| **l > 0.0).count(),
        values.iter().filter(|l| **l < 0.0).count()
    )];
    lines.push(
        "#    i  lambda_i       partner j  lambda_j       |G_ij|^2  weight in span  |H G5 phi_i|  |phi_i|^2 on s < Ls/2, s >= Ls/2".into(),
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
    lines.push("# |phi_i|^2 by s = 0 .. Ls-1".into());
    for (i, p) in profiles.iter().enumerate() {
        let s: Vec<String> = p.iter().map(|x| format!("{x:.4}")).collect();
        lines.push(format!("  {i:4}  {}", s.join(" ")));
    }
    lines
}

/// exp/hsym (test C1 of the sign basis): the coarse matrices of the found modes restricted to
/// blocks of `blocks` sites (all s). The sign basis: on each block, the restricted modes of
/// λ > 0 orthonormalized (P₊) and those of λ < 0 (P₋). The chirality basis, for comparison: on
/// each block, (1 ± Γ5)/2 of the restricted modes of smallest |λ|, half as many modes, the
/// same number of columns. For each, H_c = P† H P and its smallest |μ|. For the sign basis also
/// a₊ = λ_min(P₊† H P₊) and a₋ = λ_max(P₋† H P₋): if a₊ > 0 > a₋, the Schur complement of
/// either block shows that H_c has no eigenvalue in (−a, a), a = min(a₊, −a₋).
fn sign_basis_check<B: EigenBackend>(
    b: &B,
    d: &B::Mdwf,
    h: &mut HsymOp<'_, B::Mdwf, B::Whole>,
    values: &[f64],
    vectors: &[B::Whole],
    blocks: [usize; 4],
) -> Result<Vec<String>, CliError> {
    let lat = b.lattice().clone();
    for mu in 0..4 {
        if blocks[mu] == 0 || !lat.local[mu].is_multiple_of(blocks[mu]) {
            return Err(CliError::Invalid(format!(
                "RUTTICE_SIGN_BLOCKS: {blocks:?} does not divide the local lattice {:?}",
                lat.local
            )));
        }
    }
    let per: [usize; 4] = core::array::from_fn(|mu| lat.global[mu] / blocks[mu]);
    let block_coords = |site: usize| -> [usize; 4] {
        let x = lat.global_coords(site);
        core::array::from_fn(|mu| x[mu] / blocks[mu])
    };
    let index = |c: [usize; 4]| c[0] + per[0] * (c[1] + per[1] * (c[2] + per[2] * c[3]));
    let n_blocks: usize = per.iter().product();
    let site_block: Vec<usize> = (0..lat.num_sites())
        .map(|s| index(block_coords(s)))
        .collect();
    let coords_of = |mut i: usize| -> [usize; 4] {
        core::array::from_fn(|mu| {
            let c = i % per[mu];
            i /= per[mu];
            c
        })
    };
    // Blocks whose sites H can connect: at most one block apart in every direction.
    let near = |p: usize, q: usize| -> bool {
        let (a, c) = (coords_of(p), coords_of(q));
        (0..4).all(|mu| {
            let dist = a[mu].abs_diff(c[mu]);
            dist.min(per[mu] - dist) <= 1
        })
    };
    let hosts: Vec<Field<f64, Spinor>> = vectors.iter().map(|v| B::host(v)).collect();
    let restrict = |x: &Field<f64, Spinor>, blk: usize| -> Result<B::Whole, CliError> {
        let mut y = x.zeros_like();
        y.copy_from(x);
        for (site, &sb) in site_block.iter().enumerate() {
            if sb != blk {
                y.site_mut(0, site).fill(0.0);
            }
        }
        b.whole(y)
    };
    // Gram-Schmidt twice; a column whose norm falls below 1e-8 of its own is dropped.
    let orthonormalize = |cols: Vec<B::Whole>| -> Vec<B::Whole> {
        let mut q: Vec<B::Whole> = Vec::new();
        for mut c in cols {
            let mut n0 = [0.0];
            c.norm_sqr(&mut n0);
            for _ in 0..2 {
                for e in &q {
                    let mut z = [C64::ZERO];
                    e.dot(&c, &mut z);
                    c.axpy(&[-z[0]], e);
                }
            }
            let mut n = [0.0];
            c.norm_sqr(&mut n);
            if n[0] > 1e-16 * n0[0] && n[0] > 0.0 {
                let mut u = c.zeros_like();
                u.axpy(&[C64::new(1.0 / n[0].sqrt(), 0.0)], &c);
                q.push(u);
            }
        }
        q
    };
    // H_c = P† H P on the columns `cols` (block of each in `owner`), zero between far blocks.
    let mut coarse = |cols: &[B::Whole], owner: &[usize]| -> (Vec<C64>, f64) {
        let n = cols.len();
        let mut hc = vec![C64::ZERO; n * n];
        let mut hx = cols[0].zeros_like();
        for j in 0..n {
            h.mult(&mut hx, &cols[j]);
            for i in 0..n {
                if near(owner[i], owner[j]) {
                    let mut z = [C64::ZERO];
                    cols[i].dot(&hx, &mut z);
                    hc[i * n + j] = z[0];
                }
            }
        }
        let mut asym: f64 = 0.0;
        for i in 0..n {
            for j in 0..n {
                asym = asym.max((hc[i * n + j] - hc[j * n + i].conj()).norm_sqr().sqrt());
            }
        }
        (hc, asym)
    };
    let sub = |hc: &[C64], n: usize, idx: &[usize]| -> Vec<C64> {
        let m = idx.len();
        let mut s = vec![C64::ZERO; m * m];
        for (a, &i) in idx.iter().enumerate() {
            for (c, &j) in idx.iter().enumerate() {
                s[a * m + c] = hc[i * n + j];
            }
        }
        s
    };
    let lowest_abs = |mu: &[f64]| -> Vec<f64> {
        let mut a: Vec<f64> = mu.to_vec();
        a.sort_by(|x, y| x.abs().total_cmp(&y.abs()));
        a.truncate(8);
        a
    };
    let fmt = |v: &[f64]| -> String {
        v.iter()
            .map(|x| format!("{x:+.4e}"))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let lambda_min = values.iter().map(|l| l.abs()).fold(f64::INFINITY, f64::min);
    let mut lines = vec![format!(
        "# sign basis check (C1): blocks {blocks:?} of all s, {n_blocks} blocks; fine min |lambda| = {lambda_min:.4e}"
    )];

    // The sign basis, columns ordered P₊ (all blocks) then P₋.
    let (mut cols, mut owner, mut plus) = (Vec::new(), Vec::new(), Vec::new());
    for sign in [1.0, -1.0] {
        for blk in 0..n_blocks {
            let cand: Vec<B::Whole> = hosts
                .iter()
                .zip(values)
                .filter(|(_, l)| **l * sign > 0.0)
                .map(|(x, _)| restrict(x, blk))
                .collect::<Result<_, _>>()?;
            for c in orthonormalize(cand) {
                cols.push(c);
                owner.push(blk);
                plus.push(sign > 0.0);
            }
        }
    }
    let n = cols.len();
    let (hc, asym) = coarse(&cols, &owner);
    let ip: Vec<usize> = (0..n).filter(|&i| plus[i]).collect();
    let im: Vec<usize> = (0..n).filter(|&i| !plus[i]).collect();
    let (ev_p, _) = hermitian_eigen(ip.len(), &sub(&hc, n, &ip));
    let (ev_m, _) = hermitian_eigen(im.len(), &sub(&hc, n, &im));
    let (ev, _) = hermitian_eigen(n, &hc);
    let a_plus = ev_p.iter().copied().fold(f64::INFINITY, f64::min);
    let a_minus = ev_m.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let a = a_plus.min(-a_minus);
    let mut gram = vec![C64::ZERO; n * n];
    for i in 0..n {
        for j in 0..n {
            if near(owner[i], owner[j]) {
                let mut z = [C64::ZERO];
                cols[i].dot(&cols[j], &mut z);
                gram[i * n + j] = z[0];
            }
        }
    }
    let (ev_g, _) = hermitian_eigen(n, &gram);
    let inside = ev.iter().filter(|m| m.abs() < a).count();
    lines.push(format!(
        "# sign basis: {} + {} columns; a+ = {a_plus:+.4e}, a- = {a_minus:+.4e}, a = {a:+.4e}; eigenvalues of H_c with |mu| < a: {inside}; max |H_c - H_c^dag| = {asym:.1e}; min eigenvalue of P^dag P = {:.3e}",
        ip.len(),
        im.len(),
        ev_g.iter().copied().fold(f64::INFINITY, f64::min)
    ));
    lines.push(format!("#   H_c, smallest |mu|: {}", fmt(&lowest_abs(&ev))));
    lines.push(format!(
        "#   P+^dag H P+, lowest: {}",
        fmt(&{
            let mut v = ev_p.clone();
            v.sort_by(f64::total_cmp);
            v.truncate(8);
            v
        })
    ));
    lines.push(format!(
        "#   P-^dag H P-, highest: {}",
        fmt(&{
            let mut v = ev_m.clone();
            v.sort_by(|x, y| y.total_cmp(x));
            v.truncate(8);
            v
        })
    ));

    // The chirality basis from the modes of smallest |λ|, as many columns per block.
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&i, &j| values[i].abs().total_cmp(&values[j].abs()));
    order.truncate(values.len() / 2);
    let (mut cols, mut owner) = (Vec::new(), Vec::new());
    for chir in [1.0, -1.0] {
        for blk in 0..n_blocks {
            let mut cand = Vec::new();
            for &i in &order {
                let r = restrict(&hosts[i], blk)?;
                let mut g = r.zeros_like();
                B::gamma5(d, &mut g, &r);
                let mut c = r.zeros_like();
                c.axpy(&[C64::new(0.5, 0.0)], &r);
                c.axpy(&[C64::new(0.5 * chir, 0.0)], &g);
                cand.push(c);
            }
            for c in orthonormalize(cand) {
                cols.push(c);
                owner.push(blk);
            }
        }
    }
    let (hc, asym) = coarse(&cols, &owner);
    let (ev, _) = hermitian_eigen(cols.len(), &hc);
    lines.push(format!(
        "# chirality basis: {} columns from the {} modes of smallest |lambda|; eigenvalues of H_c with |mu| < fine min |lambda|: {}; max |H_c - H_c^dag| = {asym:.1e}",
        cols.len(),
        order.len(),
        ev.iter().filter(|m| m.abs() < lambda_min).count()
    ));
    lines.push(format!("#   H_c, smallest |mu|: {}", fmt(&lowest_abs(&ev))));
    Ok(lines)
}

/// |x|² of a single five-dimensional field on each s, summed over the processes.
pub(super) fn by_s(x: &Field<f64, Spinor>) -> Vec<f64> {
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

        fn host(x: &DeviceSpinor) -> Field<f64, Spinor> {
            x.to_host().expect("a field from the device")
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
    let requested = (p.main.grid_size != [1; ND]).then_some(p.main.grid_size);
    let grid = super::grid_for(size, requested, comm.size())?;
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
    let e = &p.eigensolver;
    let found = match p.main.backend {
        #[cfg(feature = "cuda-bridge")]
        Backend::CudaBridge => found(p, &device::OnDevice::new(&lat, &u)),
        #[cfg(not(feature = "cuda-bridge"))]
        Backend::CudaBridge => unreachable!("refused when the file is read"),
        _ => found(p, &OnCpu { lat: &lat, u: &u }),
    }?;
    let mut table = String::new();
    let complex = e.eigensolver_type == EigensolverType::Arnoldi;
    table.push_str(if complex {
        "#    k  Re lambda               Im lambda               |A x - lambda x|^2\n"
    } else {
        "#    k  lambda                  |A x - lambda x|^2\n"
    });
    for (k, r) in found.rows.iter().enumerate() {
        let mark = match (
            k == found.within,
            r.residual * r.residual < e.convergence_criterion_squared,
        ) {
            (true, true) => "  (first at the threshold)",
            (true, false) => "  (first at the threshold; not converged)",
            (false, true) => "",
            (false, false) => "  (not converged)",
        };
        if complex {
            table.push_str(&format!(
                "  {k:4}  {:+.16e}  {:+.16e}  {:.6e}{mark}\n",
                r.value.re,
                r.value.im,
                r.residual * r.residual
            ));
        } else {
            table.push_str(&format!(
                "  {k:4}  {:+.16e}  {:.6e}{mark}\n",
                r.value.re,
                r.residual * r.residual
            ));
        }
    }
    write!(out, "{table}").map_err(run)?;
    for line in &found.notes {
        writeln!(out, "{line}").map_err(run)?;
    }
    writeln!(
        out,
        "{} {} restarts, {} applications of the operator, {:.1} s{}",
        if found.converged {
            "converged in"
        } else {
            "NOT converged after"
        },
        found.restarts,
        found.applications,
        found.seconds[0],
        e.threshold_value.map_or(String::new(), |t| format!(
            "; {} eigenvalues before the threshold {t}",
            found.within
        ))
    )
    .map_err(run)?;
    if !found.resolvents.is_empty() {
        let mut ps = String::from(
            "#    Re z                     Im z                     sigma_min(z - A)         applications\n",
        );
        for r in &found.resolvents {
            ps.push_str(&format!(
                "  z  {:+.16e}  {:+.16e}  {:.16e}  {:6}{}\n",
                r.z.re,
                r.z.im,
                r.sigma_min,
                r.applications,
                if r.converged { "" } else { "  (not converged)" }
            ));
        }
        write!(out, "{ps}").map_err(run)?;
        writeln!(
            out,
            "pseudospectrum: {} points, {} applications of (z - A)^dag (z - A), {:.1} s",
            found.resolvents.len(),
            found
                .resolvents
                .iter()
                .map(|r| r.applications)
                .sum::<usize>(),
            found.seconds[1]
        )
        .map_err(run)?;
        table.push_str(&ps);
    }
    if let Some(path) = &p.output.file {
        let path = relative(path);
        std::fs::write(&path, &table).map_err(|e| CliError::Io { path, source: e })?;
    }
    if let Some(r) = found.resolvents.iter().find(|r| !r.converged) {
        return Err(CliError::Run(format!(
            "sigma_min(z - A) at z = {:+e} {:+e} i did not converge in {} restarts (Eigensolver.maximum_number_of_iteration)",
            r.z.re, r.z.im, e.maximum_number_of_iteration
        )));
    }
    if !found.converged {
        return Err(CliError::Run(format!(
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

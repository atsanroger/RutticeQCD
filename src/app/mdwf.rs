//! Möbius domain-wall solves on the even sites, with or without the even-odd
//! Pauli-Villars multigrid (`pv_eo`), from a parameter file in the style of Bridge++
//! (`params`): what `ruttice` runs for `fermion_type: Mobius` (and the example
//! `mdwf_pv_eo_mg`, which can choose the seeds of random right-hand sides).

use super::memory_line;
use super::params::{
    Backend, MultigridBlock, Params, PrecisionType, PreconditionerType, SolverType, VerboseLevel,
};
use crate::fermion::{
    EoForm, FermionOp, Mdwf, MdwfLayout, PvEvenOdd, SingleEven, SingleOperator, Variant,
};
use crate::kernel::{Dirac, GammaRepre, NColorSpinorReals};
use crate::measure::{
    channel, meson_correlator, pion_correlator, point_source, CHANNELS, NUM_SOURCES,
};
use crate::meter::Counts;
use crate::solver::preconditioner::multigrid::{
    random_even, AnyParts, CpuParts, CycleLayout, MdwfBackend, MdwfMultigridSettings, OnCpu,
    PartsIn, PvEoCycle, PvEoParams, SetupStage, SharedOperator,
};
use crate::solver::{
    largest_magnitude, Chebyshev, Convert, Gcr, SolveError, SolveInfo, Solver, Stop,
};
use crate::{
    random_spinor, Aos, Aosoa, Comm, ConvertFrom, EvenOddIndex, Field, Gauge, Half, Lattice,
    Lexical, LinearFn, NDim, Parity, SingleComm, Spinor, Storage, Vector, C64,
};
use std::cell::Cell;
use std::error::Error;
use std::io::{Read, Write};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

type H<L = Aos, T = f64> = Field<T, Spinor, Half, L>;
type Smoother<'a, L, T> = Chebyshev<PvEvenOdd<'a, T, Dirac, L>, H<L, T>>;
/// A cycle in single precision as a preconditioner of fields in double precision.
type SinglePre<'a, L> = Convert<MapIn<'a, L, f32>, H<L, f32>>;
type F<L = Aos> = Field<f64, Spinor, Lexical, L>;

/// The first `count` vectors of a low-mode checkpoint, read site by site. The file holds the
/// even sites of the whole lattice in the order of one process; every process reads it and
/// keeps its sites.
pub(super) fn load(path: &Path, like: &H, count: usize) -> Result<H, Box<dyn Error>> {
    let mut f = std::io::BufReader::new(std::fs::File::open(path)?);
    let mut word = [0u8; 8];
    let mut next = |f: &mut std::io::BufReader<std::fs::File>| -> std::io::Result<u64> {
        f.read_exact(&mut word)?;
        Ok(u64::from_le_bytes(word))
    };
    let _ = next(&mut f)?;
    let m = next(&mut f)? as usize;
    let len = next(&mut f)? as usize;
    let c = count.min(m);
    let mut x = like.zeros_with(c);
    let lat = like.lattice().clone();
    let (whole, mine) = (
        EvenOddIndex::of_extents(lat.global),
        EvenOddIndex::new(&lat),
    );
    let sites = whole.num_half_sites();
    let reals = like.site_len() / like.num_vectors();
    if sites * m * reals != len {
        return Err("checkpoint for another shape".into());
    }
    for _ in 0..m {
        let _ = next(&mut f)?;
    }
    let mut buf = vec![0u8; 8 * m * reals];
    for site in 0..sites {
        f.read_exact(&mut buf)?;
        let coords = lat.global_site_coords(whole.full_site(Parity::Even, site));
        let Some(local) = lat.local_site(coords) else {
            continue;
        };
        let (parity, half) = mine.half_site(local);
        debug_assert!(parity == Parity::Even);
        for (k, v) in x.site_mut(0, half).iter_mut().enumerate() {
            *v = f64::from_le_bytes(buf[8 * k..8 * k + 8].try_into().expect("8 bytes"));
        }
    }
    Ok(x)
}

/// The map of a preconditioner in the layout `L` of the fine fields, stored as `T`.
enum MapIn<'a, L: CycleLayout<T>, T: Storage = f64> {
    None,
    Chebyshev(Box<Smoother<'a, L, T>>),
    Single(Box<PvEoCycle<'a, Dirac, f32, L, T>>),
    Double(Box<PvEoCycle<'a, Dirac, f64, L, T>>),
}

impl<L: CycleLayout<T>, T: Storage> MapIn<'_, L, T> {
    fn coarse_applications(&self) -> usize {
        match self {
            MapIn::Single(c) => c.coarse_applications(),
            MapIn::Double(c) => c.coarse_applications(),
            _ => 0,
        }
    }

    /// Applications of the operator inside one application of the preconditioner.
    fn inner_applications(&self, steps: usize) -> usize {
        match self {
            MapIn::None => 0,
            MapIn::Chebyshev(_) => steps - 1,
            // Two smoother applications of steps − 1 each, two residuals.
            _ => 2 * (steps - 1) + 2,
        }
    }

    fn as_fn(&mut self) -> Option<&mut dyn LinearFn<H<L, T>>> {
        match self {
            MapIn::None => None,
            MapIn::Chebyshev(c) => Some(c.as_mut()),
            MapIn::Single(c) => Some(c.as_mut()),
            MapIn::Double(c) => Some(c.as_mut()),
        }
    }
}

/// As a map: for `Convert`, around a preconditioner stored otherwise than the solver's fields.
impl<L: CycleLayout<T>, T: Storage> LinearFn<H<L, T>> for MapIn<'_, L, T> {
    fn mult(&mut self, out: &mut H<L, T>, inp: &H<L, T>) {
        self.as_fn().expect("a preconditioner").mult(out, inp);
    }
}

/// The cycle of `parts` for `plain` and the operator `outer`, its smoother on the operators
/// `layout` in the layout `L` (`map`).
fn cycle_of<'a, L: CycleLayout<T>, T: Storage>(
    plain: (&'a Mdwf<T>, &'a Mdwf<T>),
    outer: (&'a Mdwf<T>, &'a Mdwf<T>, EoForm),
    layout: (&'a Mdwf<T, Dirac, L>, &'a Mdwf<T, Dirac, L>),
    map: L::Map,
    p: &'a PartsIn<T>,
    params: PvEoParams,
) -> MapIn<'a, L, T> {
    let (op, pv) = plain;
    let hi = p.tops[0];
    match &p.coarse {
        AnyParts::Single(c) => MapIn::Single(Box::new(PvEoCycle::from_parts_in_layout(
            op,
            pv,
            outer,
            layout,
            map,
            &p.basis,
            params,
            c.clone().with_top(hi),
        ))),
        AnyParts::Double(c) => MapIn::Double(Box::new(PvEoCycle::from_parts_in_layout(
            op,
            pv,
            outer,
            layout,
            map,
            &p.basis,
            params,
            c.clone().with_top(hi),
        ))),
    }
}

/// Counts the applications of the map it wraps.
struct Counted<'a, V> {
    a: &'a mut dyn LinearFn<V>,
    n: &'a Cell<usize>,
}

impl<V: Vector> LinearFn<V> for Counted<'_, V> {
    fn mult(&mut self, out: &mut V, inp: &V) {
        self.n.set(self.n.get() + inp.num_vectors());
        self.a.mult(out, inp);
    }
    fn has_true_residual(&self) -> bool {
        self.a.has_true_residual()
    }
    fn true_residual(&mut self, x: &V) -> Option<Vec<f64>> {
        self.a.true_residual(x)
    }
}

/// Run what a domain-wall parameter file (`Params`) describes: random right-hand sides with seeds
/// `seeds` (inclusive) without a `Source` block, the propagator, the meson correlators and the
/// residual mass with one.
pub fn run(
    params: &Params,
    file: &Path,
    seeds: (u64, u64),
    out: &mut dyn Write,
) -> Result<(), Box<dyn Error>> {
    run_on(params, file, seeds, out, Arc::new(SingleComm))
}

/// `run` on the processes of `comm`, split as `Main.grid_size` asks (or as chosen here when it is
/// left at one process).
pub fn run_on(
    params: &Params,
    file: &Path,
    seeds: (u64, u64),
    out: &mut dyn Write,
    comm: Arc<dyn Comm>,
) -> Result<(), Box<dyn Error>> {
    // The diagnostics of the note run in the device program only; the CPU would run without
    // them, so a run asking for them is refused.
    if params.main.backend != Backend::CudaBridge {
        if let Some(v) = crate::diag::device_only_set() {
            return Err(format!(
                "{v} is set, but it acts only in the device program (Main.backend: cuda_bridge); \
                 the {:?} backend would ignore it. Unset {v} or run on the device.",
                params.main.backend
            )
            .into());
        }
    }
    let size = params.main.lattice_size;
    let requested = (params.main.grid_size != [1; NDim]).then_some(params.main.grid_size);
    let grid = super::grid_for(size, requested, comm.size())?;
    let lat = Lattice::new(size, grid, comm);
    // Gauge smearing: the operators are made of the smeared links (stout on the device for
    // `cuda_bridge`).
    let smearing = params.gauge_smearing.as_ref();
    let u = match params.main.backend {
        #[cfg(feature = "cuda-bridge")]
        Backend::CudaBridge => {
            super::load_links_on_device(&lat, &params.gauge, smearing, file, out)?
        }
        _ => super::load_links(&lat, &params.gauge, smearing, file, out)?,
    };
    match (params.main.backend, params.main.simd_lanes) {
        (Backend::Simd, 2) => run_in::<Aosoa<2>>(params, file, &lat, &u, seeds, out),
        (Backend::Simd, 4) => run_in::<Aosoa<4>>(params, file, &lat, &u, seeds, out),
        (Backend::Simd, 8) => run_in::<Aosoa<8>>(params, file, &lat, &u, seeds, out),
        (Backend::Cpu, _) => run_in::<Aos>(params, file, &lat, &u, seeds, out),
        #[cfg(feature = "cuda-bridge")]
        (Backend::CudaBridge, _) => super::mdwf_cuda::run(params, file, &lat, &u, seeds, out),
        _ => unreachable!("refused when the file is read"),
    }
}

/// The operator stored as `T` in the layout `L`, at a mass and with Neff's α.
/// The operator with `mass` and `alpha` on the links of `u`; with `links`, an operator already
/// set from `u`, sharing its links instead of keeping a copy of its own.
fn operator<T: Storage, L: MdwfLayout<T>>(
    params: &Params,
    lat: &Arc<Lattice>,
    u: &Field<f64, Gauge>,
    mass: f64,
    alpha: f64,
    links: Option<&Mdwf<T, Dirac, L>>,
) -> Result<Mdwf<T, Dirac, L>, Box<dyn Error>> {
    let mut op = Mdwf::<T, Dirac, L>::in_layout(lat, params.mdwf_params(mass))
        .ok_or("the lattice cannot be cut for the SIMD layout")?;
    match links {
        Some(other) => op.share_gauge_of(other, u)?,
        None => op.set_gauge(u)?,
    }
    op.set_alpha(alpha);
    Ok(op)
}

/// D and the second operator of the preconditioned one (the Pauli-Villars operator, or D itself
/// for the normal equations), stored as `T` in the layout `L`.
struct Pair<T: Storage, L: MdwfLayout<T>> {
    d: Mdwf<T, Dirac, L>,
    other: Option<Mdwf<T, Dirac, L>>,
}

impl<T: Storage, L: MdwfLayout<T>> Pair<T, L> {
    /// With the α of the file if `alpha`, else the plain operators; on the links of `links`
    /// if given (`operator`), the second operator always on those of the first.
    fn new(
        params: &Params,
        lat: &Arc<Lattice>,
        u: &Field<f64, Gauge>,
        alpha: bool,
        links: Option<&Mdwf<T, Dirac, L>>,
    ) -> Result<Self, Box<dyn Error>> {
        let fo = &params.fopr;
        let of = |a: f64| if alpha { a } else { 1.0 };
        let (_, normal) = params.form();
        let d = operator(params, lat, u, fo.mass(), of(fo.neff_alpha), links)?;
        let other = if normal {
            None
        } else {
            Some(operator(
                params,
                lat,
                u,
                fo.quark_mass_pauli_villars,
                of(fo.neff_alpha_pauli_villars),
                Some(&d),
            )?)
        };
        Ok(Self { d, other })
    }

    fn both(&self) -> (&Mdwf<T, Dirac, L>, &Mdwf<T, Dirac, L>) {
        (&self.d, self.other.as_ref().unwrap_or(&self.d))
    }
}

/// The operators of a multigrid stored as `T`: those of its coarse correction, which is in the
/// usual layout, plain and with α, and those of its smoother, in the layout `L`.
struct CycleOperators<T: Storage, L: MdwfLayout<T>> {
    plain: Pair<T, Aos>,
    alpha: Pair<T, Aos>,
    smoother: Option<Pair<T, L>>,
}

impl<T: Storage, L: MdwfLayout<T>> CycleOperators<T, L> {
    /// `smoother`: with its own operators (else those of the outer solver serve).
    fn new(
        params: &Params,
        lat: &Arc<Lattice>,
        u: &Field<f64, Gauge>,
        smoother: bool,
    ) -> Result<Self, Box<dyn Error>> {
        let plain = Pair::new(params, lat, u, false, None)?;
        let alpha = Pair::new(params, lat, u, true, Some(&plain.d))?;
        Ok(Self {
            plain,
            alpha,
            smoother: if smoother {
                Some(Pair::new(params, lat, u, true, None)?)
            } else {
                None
            },
        })
    }
}

/// The preconditioner of the outer solver, whose fields are in double precision: a map of these,
/// or one in single precision, converted from and to them.
enum Map<'a, L: CycleLayout<f64> + CycleLayout<f32>> {
    Double(MapIn<'a, L>),
    Single(SinglePre<'a, L>),
}

impl<'a, L: CycleLayout<f64> + CycleLayout<f32>> Map<'a, L>
where
    Mdwf<f32, Dirac, L>: SingleOperator<Half = H<L, f32>>,
    H<L>: ConvertFrom<H<L, f32>>,
    H<L, f32>: ConvertFrom<H<L>>,
{
    fn coarse_applications(&self) -> usize {
        match self {
            Map::Double(m) => m.coarse_applications(),
            Map::Single(m) => m.inner().coarse_applications(),
        }
    }

    fn inner_applications(&self, steps: usize) -> usize {
        match self {
            Map::Double(m) => m.inner_applications(steps),
            Map::Single(m) => m.inner().inner_applications(steps),
        }
    }

    /// The operator of a cycle in double precision.
    fn operator(&mut self) -> Option<SharedOperator<'a, Dirac, L>> {
        match self {
            Map::Double(MapIn::Single(c)) => Some(c.operator()),
            Map::Double(MapIn::Double(c)) => Some(c.operator()),
            _ => None,
        }
    }

    /// `solve` with this map, its applications and those of its coarse operators counted;
    /// `steps`: `chebyshev_steps`.
    fn counted<R>(
        &mut self,
        steps: usize,
        applications: &Applications,
        record: &mut SolveRecord,
        solve: impl FnOnce(Option<&mut dyn LinearFn<H<L>>>) -> R,
    ) -> R {
        applications.inside.set(self.inner_applications(steps));
        let coarse_before = self.coarse_applications();
        let mut counted = self.as_fn().map(|a| Counted {
            a,
            n: &applications.preconditioner,
        });
        let result = solve(counted.as_mut().map(|m| m as &mut dyn LinearFn<H<L>>));
        record.coarse_applications += self.coarse_applications() - coarse_before;
        result
    }

    fn as_fn(&mut self) -> Option<&mut dyn LinearFn<H<L>>> {
        match self {
            Map::Double(m) => m.as_fn(),
            Map::Single(m) => Some(m),
        }
    }
}

/// The operators of a run.
struct Operators<L: CycleLayout<f64> + CycleLayout<f32>> {
    /// That of the outer solver, with the Pauli-Villars one (the normal equations are the
    /// operator with D in place of D_PV).
    outer: Pair<f64, L>,
    /// The plain D for the check of the solution, when the operator carries α.
    plain: Option<Mdwf<f64, Dirac, L>>,
    /// The operators the parts of the multigrid are made for, in the usual layout: plain, with α.
    multigrid: Option<(Pair<f64, Aos>, Pair<f64, Aos>)>,
    /// Those of a cycle in single precision.
    single: Option<CycleOperators<f32, L>>,
    /// The shape of the fields on the even sites.
    even: H<L>,
    /// The even-odd form of the operator that is solved.
    form: EoForm,
}

impl<L: CycleLayout<f64> + CycleLayout<f32>> Operators<L>
where
    Mdwf<f32, Dirac, L>: SingleOperator<Half = H<L, f32>>,
    H<L>: ConvertFrom<H<L, f32>>,
    H<L, f32>: ConvertFrom<H<L>>,
{
    fn new(
        params: &Params,
        lat: &Arc<Lattice>,
        u: &Field<f64, Gauge>,
        settings: Option<&MdwfMultigridSettings>,
    ) -> Result<Self, Box<dyn Error>> {
        let fo = &params.fopr;
        let outer = Pair::<f64, L>::new(params, lat, u, true, None)?;
        let plain = match fo.neff_alpha != 1.0 {
            true => Some(operator(params, lat, u, fo.mass(), 1.0, Some(&outer.d))?),
            false => None,
        };
        let multigrid = match settings {
            Some(_) => {
                let plain = Pair::<f64, Aos>::new(params, lat, u, false, None)?;
                let alpha = Pair::<f64, Aos>::new(params, lat, u, true, Some(&plain.d))?;
                Some((plain, alpha))
            }
            None => None,
        };
        let single = match settings.is_some_and(|m| m.fine_single) {
            true => Some(CycleOperators::<f32, L>::new(params, lat, u, true)?),
            false => None,
        };
        let mut even = H::<L>::with_shape(lat, NColorSpinorReals, fo.ls(), 1, 1);
        even.set_parity(Parity::Even);
        Ok(Self {
            outer,
            plain,
            multigrid,
            single,
            even,
            form: params.form().0,
        })
    }

    fn check(&self) -> &Mdwf<f64, Dirac, L> {
        self.plain.as_ref().unwrap_or(&self.outer.d)
    }

    fn pv_ratio(&self) -> PvEvenOdd<'_, f64, Dirac, L> {
        let (d, pv) = self.outer.both();
        PvEvenOdd::new(d, pv, self.form, &self.even)
    }

    /// The cycle made of `built`: in double precision with the operators `multigrid`, or in
    /// single precision with the operators `single`; its smoother in the layout `L`.
    fn cycle<'p>(
        &'p self,
        lat: &Arc<Lattice>,
        built: &'p Built<OnCpu<Dirac>>,
    ) -> Result<Map<'p, L>, Box<dyn Error>> {
        const NO_LAYOUT: &str = "the lattice cannot be cut for the SIMD layout";
        let params = built.settings.cycle;
        Ok(match (&built.parts, &self.multigrid, &self.single) {
            (CpuParts::Double(p), Some((plain, alpha)), _) => {
                let (d, pv) = alpha.both();
                let map = <L as CycleLayout<f64>>::map(lat).ok_or(NO_LAYOUT)?;
                let (outer, layout) = ((d, pv, self.form), self.outer.both());
                Map::Double(cycle_of(plain.both(), outer, layout, map, p, params))
            }
            (CpuParts::Single(p), _, Some(o)) => {
                let (d, pv) = o.alpha.both();
                let smoother = o.smoother.as_ref().expect("made with them");
                let map = <L as CycleLayout<f32>>::map(lat).ok_or(NO_LAYOUT)?;
                let outer = (d, pv, self.form);
                let cycle = cycle_of(o.plain.both(), outer, smoother.both(), map, p, params);
                let ls = self.outer.d.params().ls;
                let mut like = H::<L, f32>::with_shape(lat, NColorSpinorReals, ls, 1, 1);
                like.set_parity(Parity::Even);
                Map::Single(Convert::new(cycle, &like))
            }
            _ => unreachable!("the parts are made in the precision of the cycle"),
        })
    }
}

/// A propagator run on the CPU, with the fine fields in the layout `L`: the setup, then the
/// solves of the sources. `mdwf_cuda::run` is the same on the device, step by step.
fn run_in<L: CycleLayout<f64> + CycleLayout<f32>>(
    params: &Params,
    file: &Path,
    lat: &Arc<Lattice>,
    u: &Field<f64, Gauge>,
    seeds: (u64, u64),
    out: &mut dyn Write,
) -> Result<(), Box<dyn Error>>
where
    F<L>: ConvertFrom<F>,
    F: ConvertFrom<F<L>>,
    Mdwf<f32, Dirac, L>: SingleOperator<Half = H<L, f32>>,
    H<L>: ConvertFrom<H<L, f32>>,
    H<L, f32>: ConvertFrom<H<L>>,
{
    let start = Instant::now();
    let settings = match (params.multigrid(), &params.multigrid) {
        (Some(_), Some(mg)) => Some(mg.mdwf_settings(PrecisionType::Single)),
        _ => None,
    };
    let mut ops = Operators::<L>::new(params, lat, u, settings.as_ref())?;
    let mut built = match &settings {
        Some(m) => Some(setup_multigrid(params, file, lat, &ops, m, start, out)?),
        None => None,
    };

    // The cycle: one for all solves, or with stall rounds made for every solve.
    let stall_rounds = stall_rounds(params, built.as_ref().map(|b| &b.settings));
    let in_single = |b: &Built<OnCpu<Dirac>>| matches!(b.parts, CpuParts::Single(_));
    if stall_rounds.is_none() && built.as_ref().is_some_and(in_single) {
        // The double-precision operators the parts were made for are not used again: their
        // links (a field of the whole lattice) go now.
        ops.multigrid = None;
    }
    let ops = ops;
    let preconditioner = match stall_rounds {
        Some(max_rounds) => {
            let built = built.take().ok_or("the multigrid was not made")?;
            Preconditioner::Stalling(Box::new(StallRounds::new(&ops, lat, built, max_rounds)?))
        }
        None => fixed_preconditioner(params, lat, &ops, built.as_ref())?,
    };
    writeln!(
        out,
        "  setup: {:.0} s; {}",
        start.elapsed().as_secs_f64(),
        memory_line()
    )?;

    let mut solver = CpuSolver::new(params, lat, u, &ops, preconditioner)?;
    let mut fields = CpuFields {
        lat,
        op: ops.check(),
        ls: params.fopr.ls(),
    };
    solve_sources(
        params,
        lat,
        seeds,
        &mut fields,
        |b, label, out| solver.solve(b, label, out),
        out,
    )
}

// ---------------------------------------------------------------------------------------------
// The setup
// ---------------------------------------------------------------------------------------------

/// The multigrid of a propagator run as its setup, or the last bootstrap round, left it, on
/// either backend.
pub(super) struct Built<B: MdwfBackend> {
    vectors: B::Vectors,
    /// P, the coarse operators and the levels below them.
    pub(super) parts: B::Parts,
    pub(super) settings: MdwfMultigridSettings,
}

impl<B: MdwfBackend> Built<B> {
    /// The test vectors from the checkpoint of the file, or filtered; improved by the bootstrap,
    /// P, the levels and the coarse parts made of them for the operators `plain` and `outers`;
    /// `write` reports the stages.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn setup(
        backend: &B,
        params: &Params,
        file: &Path,
        lat: &Arc<Lattice>,
        plain: (&B::Op, &B::Op),
        outers: &[(&B::Op, &B::Op, EoForm)],
        m: &MdwfMultigridSettings,
        write: &mut dyn FnMut(SetupStage<'_>) -> std::io::Result<()>,
    ) -> Result<Self, Box<dyn Error>> {
        let checkpoint = params
            .multigrid
            .as_ref()
            .and_then(|mg| mg.setup.checkpoint.as_ref());
        let kept = match checkpoint {
            Some(path) => {
                let mut like = H::with_shape(lat, NColorSpinorReals, params.fopr.ls(), 1, 1);
                like.set_parity(Parity::Even);
                let path = file.parent().map_or(path.clone(), |dir| dir.join(path));
                Some(backend.vectors_from_host(&load(&path, &like, m.test_vectors)?, m)?)
            }
            None => None,
        };
        let mut failed: Option<std::io::Error> = None;
        let mut ended = None;
        let mut report = |stage: SetupStage<'_>| {
            if let SetupStage::Ended { round, .. } = stage {
                ended = Some(round);
            }
            if let Err(e) = write(stage) {
                failed.get_or_insert(e);
            }
        };
        let (vectors, parts, _) =
            backend.rebuild(plain, outers, lat, m, kept, true, None, &mut report)?;
        if let Some(e) = failed {
            return Err(e.into());
        }
        Ok(Self {
            vectors,
            parts,
            settings: super::rounds_done(m, ended),
        })
    }

    /// The bootstrap rounds done so far.
    pub(super) fn rounds(&self) -> usize {
        self.settings.bootstrap.rounds
    }

    /// One more round of the kept vectors, as the run with that many rounds would do it: its
    /// cycle is made of the parts of now (the P of the same vectors), then P and the coarse
    /// parts of the new vectors. Also the lowest Ritz value of Ã†Ã on the new vectors, where
    /// the backend reports it.
    pub(super) fn one_more_round(
        self,
        backend: &B,
        lat: &Arc<Lattice>,
        plain: (&B::Op, &B::Op),
        outers: &[(&B::Op, &B::Op, EoForm)],
    ) -> Result<(Self, Option<f64>), Box<dyn Error>> {
        let done = self.rounds();
        let mut settings = self.settings;
        settings.bootstrap.first_round = done;
        settings.bootstrap.rounds = done + 1;
        let mut lowest = None;
        let mut report = |stage: SetupStage<'_>| {
            if let SetupStage::Round { lowest: l, .. } = stage {
                lowest = Some(l);
            }
        };
        let (vectors, parts, _) = backend.rebuild(
            plain,
            outers,
            lat,
            &settings,
            Some(self.vectors),
            true,
            Some(self.parts),
            &mut report,
        )?;
        let built = Self {
            vectors,
            parts,
            settings,
        };
        Ok((built, lowest))
    }
}

/// `Setup.bootstrap_maximum_number_of_rounds`, where it applies: GCR with the multigrid.
pub(super) fn stall_rounds(
    params: &Params,
    settings: Option<&MdwfMultigridSettings>,
) -> Option<usize> {
    let s = &params.solver;
    settings.and_then(|m| m.bootstrap.max_rounds).filter(|_| {
        s.preconditioner_type == PreconditionerType::Multigrid && s.solver_type == SolverType::Gcr
    })
}

/// The multigrid the file asks for, by the CPU's backend (`OnCpu`, as in HMC); reported as it is
/// made. `start`: when the run began.
fn setup_multigrid<L: CycleLayout<f64> + CycleLayout<f32>>(
    params: &Params,
    file: &Path,
    lat: &Arc<Lattice>,
    ops: &Operators<L>,
    m: &MdwfMultigridSettings,
    start: Instant,
    out: &mut dyn Write,
) -> Result<Built<OnCpu<Dirac>>, Box<dyn Error>> {
    let mg = params
        .multigrid
        .as_ref()
        .ok_or("the file has no MultiGrid block")?;
    let (plain, alpha) = ops.multigrid.as_ref().expect("made with the settings");
    if crate::env::switch("RUTTICE_MEMDIAG") {
        eprintln!("memdiag operators built: {}", super::memory_line());
    }
    let (d, pv) = alpha.both();
    Built::setup(
        &OnCpu::<Dirac>::new(&plain.d),
        params,
        file,
        lat,
        plain.both(),
        &[(d, pv, ops.form)],
        m,
        &mut |stage| write_setup_stage(out, stage, mg, start),
    )
}

/// The line of the report for a stage of the setup.
fn write_setup_stage(
    out: &mut dyn Write,
    stage: SetupStage<'_>,
    mg: &MultigridBlock,
    start: Instant,
) -> std::io::Result<()> {
    match stage {
                    SetupStage::Filtered(theta) => writeln!(
                        out,
                        "  filter: Ritz values of Ã†Ã {:.3e} .. {:.3e} ({:.0} s)",
                        theta[0],
                        theta[theta.len() - 1],
                        start.elapsed().as_secs_f64()
                    ),
                    SetupStage::Levels {
                        pauli_villars: false,
                        applications,
                        seconds,
                    } => writeln!(
                        out,
                        "  levels below the coarse lattice {:?} (refinement {:?}): {applications} coarse applications ({seconds:.0} s)",
                        mg.super_blocks(),
                        mg.level_bootstrap().iter().map(|b| (b.rounds, b.iterations)).collect::<Vec<_>>(),
                    ),
                    SetupStage::Levels {
                        pauli_villars: true,
                        applications,
                        seconds,
                    } => writeln!(
                        out,
                        "  the same levels for the Pauli-Villars factor: {applications} coarse applications ({seconds:.0} s)"
                    ),
                    SetupStage::Round { round, lowest } => writeln!(
                        out,
                        "  bootstrap round {}: lowest Ritz value of Ã†Ã {lowest:.3e}; {:.0} s",
                        round + 1,
                        start.elapsed().as_secs_f64()
                    ),
                    SetupStage::Ended {
                        round,
                        lowest,
                        probed,
                    } => writeln!(
                        out,
                        "  bootstrap round {} not needed: its cycle lowers {lowest:.3e} to {probed:.3e}; {:.0} s",
                        round + 1,
                        start.elapsed().as_secs_f64()
                    ),
                    SetupStage::Kept | SetupStage::Checksum(..) => Ok(()),
    }
}

/// The preconditioner of the file, the same for all solves; `built`: the multigrid.
fn fixed_preconditioner<'a, L: CycleLayout<f64> + CycleLayout<f32>>(
    params: &Params,
    lat: &Arc<Lattice>,
    ops: &'a Operators<L>,
    built: Option<&'a Built<OnCpu<Dirac>>>,
) -> Result<Preconditioner<'a, L>, Box<dyn Error>>
where
    Mdwf<f32, Dirac, L>: SingleOperator<Half = H<L, f32>>,
    H<L>: ConvertFrom<H<L, f32>>,
    H<L, f32>: ConvertFrom<H<L>>,
{
    let map = match params.solver.preconditioner_type {
        PreconditionerType::None => Map::Double(MapIn::None),
        PreconditionerType::Chebyshev => {
            let c = params.solver.chebyshev_settings();
            let map = <L as CycleLayout<f64>>::map(lat)
                .ok_or("the lattice cannot be cut for the SIMD layout")?;
            let index = ops
                .outer
                .d
                .even_odd_index()
                .ok_or("no even-odd decomposition")?;
            let mut start_vector = ops.even.zeros_like();
            <L as CycleLayout<f64>>::from_sites(
                &map,
                &mut start_vector,
                &random_even(lat, index, params.fopr.ls(), 1, 5),
            );
            let hi = 1.1 * largest_magnitude(&mut ops.pv_ratio(), &mut start_vector, 50);
            Map::Double(MapIn::Chebyshev(Box::new(Chebyshev::new(
                ops.pv_ratio(),
                c.number_of_steps,
                hi / c.interval_ratio,
                hi,
                &ops.even,
            ))))
        }
        PreconditionerType::Multigrid => {
            ops.cycle(lat, built.ok_or("the multigrid was not made")?)?
        }
    };
    Ok(Preconditioner::Fixed(Box::new(map)))
}

/// The steps of the Chebyshev polynomial in the preconditioner, or in the smoother of the cycle.
fn chebyshev_steps(params: &Params) -> usize {
    match (params.solver.preconditioner_type, params.multigrid()) {
        (PreconditionerType::Multigrid, Some((cycle, _, _))) => cycle.chebyshev_steps,
        (PreconditionerType::Chebyshev, _) => params.solver.chebyshev_settings().number_of_steps,
        _ => 1,
    }
}

// ---------------------------------------------------------------------------------------------
// The solves
// ---------------------------------------------------------------------------------------------

/// What preconditions the solves.
enum Preconditioner<'a, L: CycleLayout<f64> + CycleLayout<f32>> {
    /// The same map for all of them, or none.
    Fixed(Box<Map<'a, L>>),
    /// The multigrid, improved where GCR stalls.
    Stalling(Box<StallRounds<'a, L>>),
}

/// `Setup.bootstrap_maximum_number_of_rounds`: where GCR stalls, one more bootstrap round of
/// the kept test vectors, P and the coarse parts made again, and the solve goes on from the
/// solution so far, up to `max_rounds` rounds in all (as on the device). The cycle is made for
/// every solve from the parts of now.
struct StallRounds<'a, L: CycleLayout<f64> + CycleLayout<f32>> {
    ops: &'a Operators<L>,
    lat: &'a Arc<Lattice>,
    max_rounds: usize,
    /// There except while `add` replaces it.
    built: Option<Built<OnCpu<Dirac>>>,
}

impl<'a, L: CycleLayout<f64> + CycleLayout<f32>> StallRounds<'a, L>
where
    Mdwf<f32, Dirac, L>: SingleOperator<Half = H<L, f32>>,
    H<L>: ConvertFrom<H<L, f32>>,
    H<L, f32>: ConvertFrom<H<L>>,
{
    fn new(
        ops: &'a Operators<L>,
        lat: &'a Arc<Lattice>,
        built: Built<OnCpu<Dirac>>,
        max_rounds: usize,
    ) -> Result<Self, Box<dyn Error>> {
        let mut rounds = Self {
            ops,
            lat,
            max_rounds,
            built: None,
        };
        rounds.take(built)?;
        Ok(rounds)
    }

    /// Goes on with `built`. Making the cycle once now puts M_c (made with the first cycle,
    /// then kept with the parts) into the time of the setup or of the round.
    fn take(&mut self, built: Built<OnCpu<Dirac>>) -> Result<(), Box<dyn Error>> {
        drop(self.ops.cycle(self.lat, &built)?);
        self.built = Some(built);
        Ok(())
    }

    fn built(&self) -> &Built<OnCpu<Dirac>> {
        self.built.as_ref().expect("there between rounds")
    }

    /// One more round (`Built::one_more_round`).
    fn add(&mut self) -> Result<Option<f64>, Box<dyn Error>> {
        let (plain, alpha) = self.ops.multigrid.as_ref().expect("kept for the rounds");
        let (d, pv) = alpha.both();
        let built = self.built.take().expect("there between rounds");
        let (built, lowest) = built.one_more_round(
            &OnCpu::<Dirac>::new(&plain.d),
            self.lat,
            plain.both(),
            &[(d, pv, self.ops.form)],
        )?;
        self.take(built)?;
        Ok(lowest)
    }
}

/// |r|²/|b|² of every right-hand side at every step of a solver.
pub(super) type History = Vec<Vec<f64>>;

/// How one run of the solver ended.
pub(super) struct Attempt {
    pub(super) result: Result<SolveInfo, SolveError>,
    pub(super) history: Option<History>,
    /// GCR made no more progress (`STALL_WINDOW`, `STALL_FACTOR`).
    pub(super) stalled: bool,
}

/// What the solves of one right-hand side took, for the line of the report.
pub(super) struct SolveRecord {
    pub(super) results: Vec<Result<SolveInfo, SolveError>>,
    pub(super) history: Option<History>,
    /// The largest |D x − b|²/|b|² over the right-hand sides, by the plain operator.
    pub(super) worst: f64,
    /// The time of the solves themselves, as without corrections: not the right-hand sides, the
    /// solutions, the residuals of D or the copies to the host between them.
    pub(super) solving: Duration,
    pub(super) coarse_applications: usize,
    /// The bootstrap rounds added after a stall, and their seconds.
    pub(super) added: usize,
    pub(super) adding: f64,
    pub(super) start: Instant,
    pub(super) counted: Counts,
}

impl SolveRecord {
    pub(super) fn begin() -> Self {
        Self {
            results: Vec::new(),
            history: None,
            worst: f64::INFINITY,
            solving: Duration::ZERO,
            coarse_applications: 0,
            added: 0,
            adding: 0.0,
            counted: Counts::now(),
            start: Instant::now(),
        }
    }

    pub(super) fn keep_history(&mut self, recorded: Option<History>) {
        match (&mut self.history, recorded) {
            (None, r) => self.history = r,
            // After an added round: the steps of the solve that goes on, after those before.
            (Some(h), Some(r)) if self.added > 0 => h.extend(r),
            _ => {}
        }
    }

    /// The corrections so far reach `MAX_CORRECTIONS`; the solves after an added round go on
    /// and do not count.
    pub(super) fn out_of_corrections(&self) -> bool {
        self.results.len() - self.added > super::MAX_CORRECTIONS
    }
}

/// Applications of the operator and of the preconditioner in the solves of one right-hand side,
/// each counted once per vector.
#[derive(Default)]
struct Applications {
    operator: Cell<usize>,
    preconditioner: Cell<usize>,
    /// Applications of the operator inside one application of the preconditioner.
    inside: Cell<usize>,
}

type SingleSolver<L> = SingleEven<Mdwf<f32, Dirac, L>>;

/// Solves D ψ = b on the CPU for `solve_sources`.
struct CpuSolver<'a, L: CycleLayout<f64> + CycleLayout<f32>> {
    params: &'a Params,
    lat: &'a Arc<Lattice>,
    ops: &'a Operators<L>,
    /// The operator the solver works on.
    a: SharedOperator<'a, Dirac, L>,
    preconditioner: Preconditioner<'a, L>,
    /// Mixed precision (CGNE only): CG in single precision on K†K, K the left Schur factor of
    /// the operator in single precision, with reliable updates in double precision each time
    /// |r|² has fallen by the second member (`SingleEven::reliable_normal`, as on the device).
    single: Option<(SingleSolver<L>, f64)>,
    /// Whether the residuals of every step are printed.
    detailed: bool,
}

impl<'a, L: CycleLayout<f64> + CycleLayout<f32>> CpuSolver<'a, L>
where
    Mdwf<f32, Dirac, L>: SingleOperator<Half = H<L, f32>>,
    H<L>: ConvertFrom<H<L, f32>>,
    H<L, f32>: ConvertFrom<H<L>>,
{
    fn new(
        params: &'a Params,
        lat: &'a Arc<Lattice>,
        u: &Field<f64, Gauge>,
        ops: &'a Operators<L>,
        mut preconditioner: Preconditioner<'a, L>,
    ) -> Result<Self, Box<dyn Error>> {
        // With the multigrid in double precision the outer solver uses the cycle's own
        // operator: one set of its work fields for both.
        let shared = match &mut preconditioner {
            Preconditioner::Fixed(map) => map.operator(),
            Preconditioner::Stalling(_) => None,
        };
        let a = shared.unwrap_or_else(|| SharedOperator::new(ops.pv_ratio()));
        // The solvers stop on |D x − b|²/|b|², as on the device (one more field on the even
        // sites).
        a.keep_true_residual();
        let single = match params.solver.mixed() {
            Some(drop_sqr) => {
                let fo = &params.fopr;
                let op32 = operator::<f32, L>(params, lat, u, fo.mass(), fo.neff_alpha, None)?;
                Some((SingleEven::new(op32, lat, drop_sqr), drop_sqr))
            }
            None => None,
        };
        Ok(Self {
            params,
            lat,
            ops,
            a,
            preconditioner,
            single,
            detailed: matches!(
                params.main.verbose_level,
                VerboseLevel::Detailed | VerboseLevel::Paranoiac
            ),
        })
    }

    /// Solves D ψ = b (any number of vectors) and reports it in one line, under `label`.
    ///
    /// The tolerance of the parameter file is on |D x − b|²/|b|²: after the first solve,
    /// corrections D δ = b − D x until it is reached.
    fn solve(&mut self, b: F<L>, label: &str, out: &mut dyn Write) -> Result<F<L>, Box<dyn Error>> {
        let nv = b.num_vectors();
        let stop = self.params.solver.stop();
        let tolerance = stop.tolerance_sqr;
        let mut rhs = self.ops.even.zeros_with(nv);
        self.a.right_hand_side(&mut rhs, &b);
        let mut record = SolveRecord::begin();
        let applications = Applications::default();
        let mut bb = vec![0.0; nv];
        b.norm_sqr(&mut bb);
        // The solution and the right-hand side of the next correction, made when needed: on a
        // large lattice each is a field of the whole lattice in double precision, and the first
        // solve needs neither (its right-hand side is b, its solution the first δ).
        let mut x: Option<F<L>> = None;
        let mut target: Option<F<L>> = None;
        let x = loop {
            let stop = match &target {
                None => stop,
                Some(target) => {
                    let mut rr = vec![0.0; nv];
                    target.norm_sqr(&mut rr);
                    self.a.right_hand_side(&mut rhs, target);
                    Stop {
                        tolerance_sqr: super::correction_tolerance(tolerance, &rr, &bb),
                        ..stop
                    }
                }
            };
            let of = target.as_ref().unwrap_or(&b);
            let (delta, attempt) = self.solve_once(of, &rhs, stop, &mut record, &applications)?;
            let now = match x.take() {
                None => delta,
                Some(mut x) => {
                    x.axpy(&vec![C64::new(1.0, 0.0); nv], &delta);
                    drop(delta);
                    x
                }
            };
            let r = self.residual(&now, &b);
            let mut rr = vec![0.0; nv];
            r.norm_sqr(&mut rr);
            record.worst = rr.iter().zip(&bb).fold(0.0_f64, |m, (r, b)| m.max(r / b));

            let reached = record.worst <= tolerance;
            let failed = attempt.result.is_err();
            let steps = match &attempt.result {
                Ok(i) | Err(SolveError::NotConverged(i)) => i.iterations,
                _ => 0,
            };
            record.results.push(attempt.result);
            let more = !reached && attempt.stalled && self.may_add_round();
            if !more && (failed || reached || record.out_of_corrections()) {
                break now;
            }
            x = Some(now);
            target = Some(r);
            if more {
                self.add_round(&mut record, steps, label, out)?;
            }
        };
        self.report(record, &applications, label, tolerance, nv, out)?;
        Ok(x)
    }

    /// One run of the solver on D δ = `target`, `rhs` the right-hand side of its system: δ, and
    /// how it ended.
    fn solve_once(
        &mut self,
        target: &F<L>,
        rhs: &H<L>,
        stop: Stop,
        record: &mut SolveRecord,
        applications: &Applications,
    ) -> Result<(F<L>, Attempt), Box<dyn Error>> {
        let mut sol = rhs.zeros_like();
        let began = Instant::now();
        let mut attempt = self.krylov(stop, &mut sol, rhs, record, applications)?;
        record.solving += began.elapsed();
        record.keep_history(attempt.history.take());
        let mut delta = target.zeros_like();
        self.a.solution(&mut delta, &sol, target);
        Ok((delta, attempt))
    }

    /// The solver of the file on Ã `sol` = `rhs`, with its preconditioner.
    fn krylov(
        &mut self,
        stop: Stop,
        sol: &mut H<L>,
        rhs: &H<L>,
        record: &mut SolveRecord,
        applications: &Applications,
    ) -> Result<Attempt, Box<dyn Error>> {
        let s = &self.params.solver;
        let steps = chebyshev_steps(self.params);
        let mut a = Counted {
            a: &mut self.a,
            n: &applications.operator,
        };
        Ok(match (&mut self.preconditioner, &mut self.single) {
            (Preconditioner::Stalling(rounds), _) => {
                let mut cycle = self.ops.cycle(self.lat, rounds.built())?;
                let mut gcr = Gcr::new(stop, s.number_of_kept_directions)
                    .stalling(super::STALL_WINDOW, super::STALL_FACTOR);
                if self.detailed {
                    gcr = gcr.recording();
                }
                let result = cycle.counted(steps, applications, record, |m| {
                    gcr.solve(&mut a, m, sol, rhs)
                });
                Attempt {
                    result,
                    stalled: gcr.stalled,
                    history: gcr.history.take(),
                }
            }
            (_, Some((single, drop_sqr))) if s.solver_type == SolverType::Cg => Attempt {
                result: single.reliable_normal(&mut a, sol, rhs, stop, *drop_sqr),
                history: None,
                stalled: false,
            },
            (Preconditioner::Fixed(map), _) => {
                let (result, history) = map.counted(steps, applications, record, |m| {
                    s.solve_with(stop, &mut a, m, sol, rhs, self.detailed)
                });
                Attempt {
                    result,
                    history,
                    stalled: false,
                }
            }
        })
    }

    /// b − D x by the plain operator on the whole lattice.
    fn residual(&self, x: &F<L>, b: &F<L>) -> F<L> {
        let op = self.ops.check();
        let mut r = b.zeros_like();
        op.mult(&mut op.work(), &mut r, x, Variant::D);
        r.aypx(&vec![C64::new(-1.0, 0.0); b.num_vectors()], b);
        r
    }

    fn may_add_round(&self) -> bool {
        match &self.preconditioner {
            Preconditioner::Fixed(_) => false,
            Preconditioner::Stalling(rounds) => rounds.built().rounds() < rounds.max_rounds,
        }
    }

    /// One more bootstrap round after a solve that stalled at step `steps`, and its line.
    fn add_round(
        &mut self,
        record: &mut SolveRecord,
        steps: usize,
        label: &str,
        out: &mut dyn Write,
    ) -> Result<(), Box<dyn Error>> {
        let Preconditioner::Stalling(rounds) = &mut self.preconditioner else {
            return Ok(());
        };
        let t = Instant::now();
        let lowest = rounds.add()?;
        record.added += 1;
        record.adding += t.elapsed().as_secs_f64();
        // The CPU's bootstrap reports no Ritz values.
        let ritz = lowest.map_or(String::new(), |l| {
            format!(", lowest Ritz value of Ã†Ã {l:.3e}")
        });
        writeln!(
            out,
            "  {label}: GCR stalled after {steps} iterations at |Dx−b|²/|b|² {:.1e}: bootstrap round {}{ritz}; {:.0} s",
            record.worst,
            rounds.built().rounds(),
            t.elapsed().as_secs_f64()
        )?;
        Ok(())
    }

    /// The line of a solve of `nv` right-hand sides, with the residuals of its steps where they
    /// were kept; an error for a solution far from the tolerance that the solver reported
    /// reached.
    fn report(
        &self,
        record: SolveRecord,
        applications: &Applications,
        label: &str,
        tolerance: f64,
        nv: usize,
        out: &mut dyn Write,
    ) -> Result<(), Box<dyn Error>> {
        let (seconds, all) = (
            record.solving.as_secs_f64(),
            record.start.elapsed().as_secs_f64(),
        );
        let work = Counts::now().since(&record.counted);
        let preconditioner = applications.preconditioner.get();
        // Applications of the operator, per right-hand side.
        let operator =
            (applications.operator.get() + preconditioner * applications.inside.get()) / nv;
        let coarse = record.coarse_applications / nv;
        let added = match &self.preconditioner {
            Preconditioner::Fixed(_) => String::new(),
            Preconditioner::Stalling(_) => format!(
                "; bootstrap rounds added {} ({:.0} s)",
                record.added, record.adding
            ),
        };
        let (results, worst) = (&record.results, record.worst);
        writeln!(
            out,
            "  {label}: {}{} {} iterations; per right-hand side {} preconditioner applications, {operator} applications of the operator = {} Wilson sweeps, {coarse} coarse{added}; worst |Dx−b|² {worst:.0e}; {seconds:.1} s, {}; {}; corrections {}",
            self.params.solver.solver_type,
            if self.single.is_some() { " (mixed precision)" } else { "" },
            super::rounds_text(results),
            preconditioner / nv,
            2 * operator,
            work.line(all),
            memory_line(),
            results.len() - 1
        )?;
        super::history_lines(out, label, record.history);
        if results.last().is_some_and(|r| r.is_ok()) {
            super::check_solution(label, worst, tolerance)?;
        }
        Ok(())
    }
}

/// Where a backend keeps the five-dimensional fields of a propagator run, and how it makes
/// them: the right-hand sides and the four-dimensional fields of the solutions, which the
/// host collects (`solve_sources`).
pub(super) trait SourceFields {
    /// A five-dimensional field of right-hand sides or solutions.
    type Fifth;
    /// The random right-hand side of `seed`.
    fn random(&mut self, seed: u64) -> Result<Self::Fifth, Box<dyn Error>>;
    /// The five-dimensional source of the four-dimensional columns `eta`.
    fn source(&mut self, eta: &F) -> Result<Self::Fifth, Box<dyn Error>>;
    /// The four-dimensional quark field and the midpoint field of `psi`, shaped like `eta`.
    fn project(&mut self, psi: &Self::Fifth, eta: &F) -> Result<(F, F), Box<dyn Error>>;
}

/// What a propagator run does once its operators and preconditioner are made, on any backend:
/// without a `Source` block, `solve` (which solves D ψ = b and reports it in one line under its
/// label) on the random right-hand sides of the seeds `seeds` (inclusive); with one, on the
/// point source, `number_of_rhs_per_solve` columns at a time, and the meson correlators and
/// the residual mass of the propagator.
pub(super) fn solve_sources<S: SourceFields>(
    params: &Params,
    lat: &Arc<Lattice>,
    (seed_lo, seed_hi): (u64, u64),
    fields: &mut S,
    mut solve: impl FnMut(S::Fifth, &str, &mut dyn Write) -> Result<S::Fifth, Box<dyn Error>>,
    out: &mut dyn Write,
) -> Result<(), Box<dyn Error>> {
    let Some(src) = &params.source else {
        for seed in seed_lo..=seed_hi {
            let b = fields.random(seed)?;
            solve(b, &format!("seed {seed}"), out)?;
        }
        return Ok(());
    };
    let eta = point_source::<f64>(lat, src.source_position);
    let (mut prop, mut mid) = (eta.zeros_like(), eta.zeros_like());
    let columns: Vec<usize> = (0..NUM_SOURCES).collect();
    for chunk in columns.chunks(src.number_of_rhs_per_solve) {
        let eta_c = eta.select(chunk);
        let b = fields.source(&eta_c)?;
        let psi = solve(b, &format!("columns {chunk:?}"), out)?;
        let (q, m) = fields.project(&psi, &eta_c)?;
        prop.assign(chunk, &q);
        mid.assign(chunk, &m);
    }
    write_measurements(
        src.source_position,
        params.main.lattice_size[3],
        &prop,
        &mid,
        out,
    )
}

/// The fields of a run on the CPU, in the layout `L`, made with the plain operator `op`.
struct CpuFields<'a, L: MdwfLayout<f64>> {
    lat: &'a Arc<Lattice>,
    op: &'a Mdwf<f64, Dirac, L>,
    ls: usize,
}

impl<L: MdwfLayout<f64>> SourceFields for CpuFields<'_, L>
where
    F<L>: ConvertFrom<F>,
    F: ConvertFrom<F<L>>,
{
    type Fifth = F<L>;

    fn random(&mut self, seed: u64) -> Result<F<L>, Box<dyn Error>> {
        let mut b = F::with_shape(self.lat, NColorSpinorReals, self.ls, 1, 1);
        b.as_mut_slice()
            .copy_from_slice(random_spinor(self.lat, self.ls, seed).as_slice());
        let mut b_l = F::<L>::with_shape(self.lat, NColorSpinorReals, self.ls, 1, 1);
        b_l.convert_from(&b);
        Ok(b_l)
    }

    fn source(&mut self, eta: &F) -> Result<F<L>, Box<dyn Error>> {
        let n = eta.num_vectors();
        let mut eta_l = F::<L>::with_shape(self.lat, NColorSpinorReals, 1, n, 1);
        eta_l.convert_from(eta);
        let mut b = F::<L>::with_shape(self.lat, NColorSpinorReals, self.ls, n, 1);
        self.op.source_5d(&mut self.op.work(), &mut b, &eta_l);
        Ok(b)
    }

    fn project(&mut self, psi: &F<L>, eta: &F) -> Result<(F, F), Box<dyn Error>> {
        let like = F::<L>::with_shape(self.lat, NColorSpinorReals, 1, eta.num_vectors(), 1);
        let (mut q_l, mut m_l) = (like.zeros_like(), like);
        self.op.propagator_4d(&mut q_l, psi);
        self.op.midpoint_4d(&mut m_l, psi);
        let (mut q, mut m) = (eta.zeros_like(), eta.zeros_like());
        q.convert_from(&q_l);
        m.convert_from(&m_l);
        Ok((q, m))
    }
}

/// The meson correlators of the propagator `prop` from a source at `position`, and the residual
/// mass from it and the field at the middle of the fifth dimension `mid`.
pub(super) fn write_measurements(
    position: [usize; NDim],
    nt: usize,
    prop: &F,
    mid: &F,
    out: &mut dyn Write,
) -> Result<(), Box<dyn Error>> {
    // Bridge++'s layout of the output: one block per channel, t from the source.
    let t0 = position[3];
    let shift = |c: &[C64]| -> Vec<C64> { (0..nt).map(|t| c[(t + t0) % nt]).collect() };
    for name in CHANNELS {
        let (sink, source) = channel::<Dirac>(name).expect("a channel of the list");
        let c = shift(&meson_correlator(
            prop,
            prop,
            &sink,
            &source,
            &Dirac::GAMMA5,
        ));
        writeln!(out, "  {name}:")?;
        for (t, z) in c.iter().enumerate() {
            writeln!(out, "    {t:3}  {:+.15e}  {:+.15e}", z.re, z.im)?;
        }
    }
    let (pp, j5q) = (pion_correlator(prop), pion_correlator(mid));
    writeln!(out, "  residual mass m_res(t) = C_J5q(t) / C_PS(t):")?;
    for t in 0..nt {
        let at = (t + t0) % nt;
        writeln!(
            out,
            "    {t:3}  {:.6e}   (C_J5q {:.6e}, C_PS {:.6e})",
            j5q[at] / pp[at],
            j5q[at],
            pp[at]
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{local_part, LocalComm};

    /// A checkpoint written on one process is read on several: every process gets its sites.
    #[test]
    fn checkpoint_is_read_on_several_processes() {
        let global = [4, 4, 4, 8];
        let (ls, m, keep) = (2, 3, 2);
        let whole_lat = Lattice::single_node(global);
        let index = EvenOddIndex::new(&whole_lat);
        // Vectors on all sites, so that the parts of the processes can be cut out of them.
        let full = random_spinor(&whole_lat, ls * m, 77);
        let mut like = H::with_shape(&whole_lat, NColorSpinorReals, ls, 1, 1);
        like.set_parity(Parity::Even);
        let reals = NColorSpinorReals * ls;
        let mut bytes = Vec::new();
        for word in [0u64, m as u64, (index.num_half_sites() * m * reals) as u64] {
            bytes.extend(word.to_le_bytes());
        }
        bytes.extend((0..m).flat_map(|_| 0u64.to_le_bytes()));
        // The file: per even site, the m vectors one after the other.
        for half in 0..index.num_half_sites() {
            let site = full.site(0, index.full_site(Parity::Even, half));
            bytes.extend(site.iter().flat_map(|v| v.to_le_bytes()));
        }
        let path = std::env::temp_dir().join(format!("ruttice_ckpt_{}.bin", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();

        let one = load(&path, &like, keep).unwrap();
        for grid in [[1, 1, 1, 2], [2, 1, 2, 2], [2, 2, 2, 2]] {
            let worst = LocalComm::run(global, grid, |lat| {
                let mut like = H::with_shape(&lat, NColorSpinorReals, ls, 1, 1);
                like.set_parity(Parity::Even);
                let got = load(&path, &like, keep).unwrap();
                // The same from the vectors on all sites: this process's part, its even sites.
                let part = local_part(&full, &lat);
                let mine = EvenOddIndex::new(&lat);
                let mut worst = 0.0f64;
                for half in 0..mine.num_half_sites() {
                    let want = &part.site(0, mine.full_site(Parity::Even, half))[..keep * reals];
                    for (a, b) in got.site(0, half).iter().zip(want) {
                        worst = worst.max((a - b).abs());
                    }
                }
                worst
            });
            assert!(worst.iter().all(|w| *w == 0.0), "{grid:?}: {worst:?}");
        }
        assert_eq!(one.num_vectors(), keep);
        let _ = std::fs::remove_file(path);
    }
}

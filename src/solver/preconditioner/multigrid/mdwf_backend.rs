//! The domain-wall multigrid of the even sites (`mdwf_even_odd`) as the propagator runs and HMC
//! set it up, the same on every backend: the settings a parameter file gives
//! (`MdwfMultigridSettings`), what a backend supplies (`MdwfBackend`: the test vectors, P, the
//! coarse parts with their levels, the cycles made of them), and the CPU as one (`OnCpu`). The
//! device is another (`backend::cuda_bridge::multigrid::OnDevice`).

use super::{
    pv_eo_basis_stored, pv_eo_bootstrap_rounds, pv_eo_coarse_vectors, pv_eo_low_modes, random_even,
    Aggregation, BasisKind, BasisStorage, BootstrapParams, CoarseParts, CoarseSteps,
    LevelBootstrap, LowModeParams, PvEoBasis, PvEoCycle, PvEoParams,
};
use crate::fermion::{EoForm, EvenOdd, Mdwf, PvEvenOdd, SplitParity};
use crate::kernel::{GammaRepre, NColorSpinorReals};
use crate::solver::{largest_magnitude, Convert};
use crate::{
    ConvertFrom, EvenOddIndex, Field, Half, Lattice, LinearFn, NDim, Parity, Spinor, Storage,
    Vector,
};
use std::cell::Cell;
use std::error::Error;
use std::rc::Rc;
use std::sync::Arc;

/// The levels below the coarse lattice, as the parameter files give them:
/// the first `count` super-blocks and refinements, and whether the Pauli-Villars factor has
/// them too.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CoarseLevels {
    pub count: usize,
    pub super_blocks: [usize; 3],
    pub bootstrap: [LevelBootstrap; 3],
    pub(crate) for_pauli_villars: bool,
}

impl CoarseLevels {
    /// From the lists of the file (at most three levels below the coarse one).
    pub fn new(super_blocks: &[usize], bootstrap: &[LevelBootstrap], for_pv: bool) -> Self {
        assert!(super_blocks.len() <= 3 && bootstrap.len() == super_blocks.len());
        let mut l = Self {
            count: super_blocks.len(),
            for_pauli_villars: for_pv,
            ..Self::default()
        };
        l.super_blocks[..l.count].copy_from_slice(super_blocks);
        l.bootstrap[..l.count].copy_from_slice(bootstrap);
        l
    }
}

/// What a parameter file asks of the domain-wall multigrid, the same for the propagator runs
/// and HMC, on every backend.
#[derive(Clone, Copy, Debug)]
pub struct MdwfMultigridSettings {
    /// Aggregates of the coarse lattice.
    pub block: [usize; NDim],
    /// Test vectors kept (P has twice as many columns).
    pub test_vectors: usize,
    pub(crate) low_modes: LowModeParams,
    pub bootstrap: BootstrapParams,
    /// The cycle of Ã.
    pub cycle: PvEoParams,
    /// The coarse solves in double precision; false: in single precision.
    pub(crate) coarse_double: bool,
    /// The setup and the cycle above the coarse lattice in single precision (on the operators
    /// converted to it), the outer solver in double.
    pub(crate) fine_single: bool,
    /// P kept in single precision; false: in half precision.
    pub(crate) basis_single: bool,
    /// One P for both factors, or P_q and P_v (`BasisKind`).
    pub basis: BasisKind,
    /// Levels below the coarse lattice for the coarse solves.
    pub levels: CoarseLevels,
}

impl MdwfMultigridSettings {
    /// Why these settings cannot run on several processes on the device, if they cannot: an
    /// aggregate, and a super-block of every level below, must lie within the local lattice
    /// `local` of a process.
    pub(crate) fn refused_on_several(&self, local: [usize; NDim]) -> Option<String> {
        if (0..NDim).any(|mu| !local[mu].is_multiple_of(self.block[mu])) {
            return Some(format!(
                "MultiGrid_Level1.block_size {:?} must divide the local lattice {local:?} of a process",
                self.block
            ));
        }
        let mut extent: [usize; NDim] =
            core::array::from_fn(|mu| local[mu] / self.block[mu].max(1));
        for (l, &sb) in self.levels.super_blocks[..self.levels.count]
            .iter()
            .enumerate()
        {
            if extent.iter().any(|e| !e.is_multiple_of(sb)) {
                return Some(format!(
                    "MultiGrid_Level{}.super_block_size {sb} must divide the extent {extent:?} of the level above on a process",
                    l + 2
                ));
            }
            extent = extent.map(|e| e / sb);
        }
        None
    }

    /// The settings of `cycle`, the cycle in double precision, P in half precision and shared, no levels.
    pub fn new(block: [usize; NDim], test_vectors: usize, cycle: PvEoParams) -> Self {
        Self {
            block,
            test_vectors,
            low_modes: LowModeParams::default(),
            bootstrap: BootstrapParams {
                cycle,
                ..BootstrapParams::default()
            },
            cycle,
            coarse_double: false,
            fine_single: false,
            basis_single: false,
            basis: BasisKind::Shared,
            levels: CoarseLevels::default(),
        }
    }

    /// The super-blocks and refinements of the levels below the coarse lattice.
    pub(crate) fn level_lists(&self) -> (&[usize], &[LevelBootstrap]) {
        let l = &self.levels;
        (&l.super_blocks[..l.count], &l.bootstrap[..l.count])
    }

    /// The levels below the coarse lattice as the cycles take them.
    pub(crate) fn levels(&self) -> super::LevelLists<'_> {
        let (super_blocks, refine) = self.level_lists();
        (super_blocks, refine, self.levels.for_pauli_villars)
    }

    fn storage(&self) -> BasisStorage {
        match self.basis_single {
            true => BasisStorage::Single,
            false => BasisStorage::Half,
        }
    }
}

/// What the setup has done, for the report of a run.
pub enum SetupStage<'s> {
    /// The filter: the Ritz values of Ã†Ã of the test vectors.
    Filtered(&'s [f64]),
    /// A round of the bootstrap, and the lowest Ritz value of Ã†Ã on the test vectors after it
    /// (on the CPU only with the automatic rule, which computes it).
    Round { round: usize, lowest: f64 },
    /// The bootstrap ended before round `round`: its cycle lowers the lowest Ritz value `lowest`
    /// only to `probed`.
    Ended {
        round: usize,
        lowest: f64,
        probed: f64,
    },
    /// The levels below the coarse lattice made, for the quark factor or the Pauli-Villars one:
    /// the applications of the coarse operator that took, and the seconds.
    Levels {
        pauli_villars: bool,
        applications: usize,
        seconds: f64,
    },
    /// The bootstrap ended on the probe, and its cycle (P, the coarse operators, the levels) is
    /// that of the solve: it is kept, not made again (reported by the device).
    #[cfg_attr(not(feature = "cuda-bridge"), allow(dead_code))]
    Kept,
    /// A checksum of what a stage made, computed when asked (on the device, to compare runs bit
    /// by bit).
    #[cfg_attr(not(feature = "cuda-bridge"), allow(dead_code))]
    Checksum(&'s str, &'s dyn Fn() -> u64),
}

/// The operators a cycle is for: Ã of the first over the second, in the form given.
pub type Outer<'a, O> = (&'a O, &'a O, EoForm);

/// What a backend supplies to the domain-wall multigrid of the even sites; the rest (the
/// propagator runs, `hmc::dwf_multigrid`) is written once.
pub trait MdwfBackend {
    /// D (and D_PV) in double precision.
    type Op: EvenOdd<Self::Half>;
    /// Fields on all sites and on the sites of one parity.
    type Field: Vector;
    type Half: Vector;
    type Split: SplitParity<Self::Field, Self::Half>;
    /// The test vectors as the backend keeps them.
    type Vectors: 'static;
    /// What the cycles are made of: P, the coarse parts with their levels, the tops of the
    /// smoothers of the outer operators. Kept from solve to solve by the cache of HMC.
    type Parts: 'static;

    fn split(&self) -> &Self::Split;
    /// Zero fields of one vector on the even and on the odd sites, for `op`.
    fn halves(&self, op: &Self::Op, lat: &Arc<Lattice>) -> (Self::Half, Self::Half);
    fn gamma5(op: &Self::Op, out: &mut Self::Half, inp: &Self::Half);
    /// `out = Q inp` on all sites, Q at the α of `op`.
    fn mult_q(op: &Self::Op, out: &mut Self::Field, inp: &Self::Field);
    /// The same on the sites of one parity (Q acts within a site).
    fn mult_q_half(op: &Self::Op, out: &mut Self::Half, inp: &Self::Half);
    /// D^(α) on the links of `op`.
    fn with_alpha(op: &Self::Op, alpha: f64) -> Result<Self::Op, Box<dyn Error>>;
    /// An operator whose site-local part C = d+ + d- Y is B5 = b − cY of `op`
    /// (d+ = b, d- = −c: M5 = 3, b − 1, c + 1), for its `diag` and `diag_inv`; `None` where B5
    /// is singular (`MdwfParams::b5_invertible`).
    fn b5_of(op: &Self::Op) -> Result<Option<Self::Op>, Box<dyn Error>>;
    /// Test vectors given on the host in double precision (a checkpoint), kept as the backend
    /// keeps them.
    fn vectors_from_host(
        &self,
        y: &Field<f64, Spinor, Half>,
        settings: &MdwfMultigridSettings,
    ) -> Result<Self::Vectors, Box<dyn Error>>;
    /// The test vectors for the plain operators from those `kept` (a full setup without any,
    /// improved by a bootstrap when `due`, else as they are), and from them P, the coarse parts
    /// with the levels the settings ask for, and the tops of the smoothers of `outers`; with the
    /// seconds the vectors took.
    ///
    /// `from`: the parts an earlier `rebuild` made of `kept` on the same links and operators
    /// (more rounds after a stalled solve). Their tops are kept, and when the bootstrap's cycle
    /// is the solve's, their P and coarse parts are the cycle of the first round, which would
    /// make the same of the same vectors.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn rebuild(
        &self,
        plain: (&Self::Op, &Self::Op),
        outers: &[Outer<'_, Self::Op>],
        lat: &Arc<Lattice>,
        settings: &MdwfMultigridSettings,
        kept: Option<Self::Vectors>,
        due: bool,
        from: Option<Self::Parts>,
        report: &mut dyn FnMut(SetupStage<'_>),
    ) -> Result<(Self::Vectors, Self::Parts, f64), Box<dyn Error>>;
    /// The cycles of `outers` (those `rebuild` made the parts for), made of `parts` for the
    /// operators on the links of now.
    fn cycles<'a>(
        &'a self,
        plain: (&'a Self::Op, &'a Self::Op),
        outers: &[Outer<'a, Self::Op>],
        lat: &Arc<Lattice>,
        settings: &MdwfMultigridSettings,
        parts: &Self::Parts,
    ) -> Result<Box<dyn Cycles<Self::Half> + 'a>, Box<dyn Error>>;
}

/// The cycles of `MdwfBackend::cycles`.
pub trait Cycles<H> {
    /// The cycle of the `which`-th outer operator.
    fn cycle(&self, which: usize) -> Box<dyn LinearFn<H> + '_>;
    /// The steps of the coarse solves of the cycles, for the log; none where they are asked of
    /// the cycle itself (`PvEoCycle::coarse_steps`).
    #[cfg_attr(not(feature = "cuda-bridge"), allow(dead_code))]
    fn coarse_steps(&self) -> Option<Rc<CoarseSteps>> {
        None
    }
    /// Applications of the coarse operators by the cycles so far (the device's report).
    #[cfg_attr(not(feature = "cuda-bridge"), allow(dead_code))]
    fn coarse_applications(&self) -> usize;
}

/// The CPU as an `MdwfBackend`: the cycles of `PvEoCycle`, in double precision or
/// (`fine_single`) on the operators converted to single precision.
pub struct OnCpu<G: GammaRepre> {
    index: Arc<EvenOddIndex>,
    _gamma: std::marker::PhantomData<G>,
}

impl<G: GammaRepre> OnCpu<G> {
    pub fn new(op: &Mdwf<f64, G>) -> Self {
        Self {
            index: op.even_odd_index().expect("even extents").clone(),
            _gamma: std::marker::PhantomData,
        }
    }
}

type HalfOf<F> = Field<F, Spinor, Half>;

/// The test vectors of the CPU, in the precision of the cycle.
pub enum CpuVectors {
    Double(HalfOf<f64>),
    Single(HalfOf<f32>),
}

/// The coarse parts in the precision of the coarse solves.
#[derive(Clone)]
pub enum AnyParts {
    Single(CoarseParts<f32>),
    Double(CoarseParts<f64>),
}

/// What the cycles of the CPU are made of, in the precision `F` of the cycle.
pub struct PartsIn<F: Storage> {
    pub basis: Rc<PvEoBasis<F>>,
    pub coarse: AnyParts,
    /// The tops of the smoothers of the outer operators.
    pub(crate) tops: Vec<f64>,
}

impl<F: Storage> Clone for PartsIn<F> {
    fn clone(&self) -> Self {
        Self {
            basis: self.basis.clone(),
            coarse: self.coarse.clone(),
            tops: self.tops.clone(),
        }
    }
}

#[derive(Clone)]
pub enum CpuParts {
    Double(PartsIn<f64>),
    Single(PartsIn<f32>),
}

/// The test vectors for `ops` stored as `F` (`MdwfBackend::rebuild`); `bootstrap_top` holds
/// the top of the bootstrap's smoother from round to round.
#[allow(clippy::too_many_arguments)]
fn vectors_in<F: Storage, G: GammaRepre>(
    (op, pv): (&Mdwf<F, G>, &Mdwf<F, G>),
    lat: &Arc<Lattice>,
    settings: &MdwfMultigridSettings,
    kept: Option<HalfOf<F>>,
    due: bool,
    starting: Option<(Rc<PvEoBasis<F>>, CoarseParts<f32>)>,
    bootstrap_top: &mut Option<f64>,
    report: &mut dyn FnMut(SetupStage<'_>),
) -> Result<HalfOf<F>, Box<dyn Error>> {
    let agg = Aggregation::new(lat, settings.block);
    Ok(match kept {
        None => {
            let (filtered, theta) = pv_eo_low_modes(op, pv, lat, settings.low_modes);
            report(SetupStage::Filtered(&theta));
            // The filtered vectors are dropped here, not at the end of the bootstrap: kept, they
            // hold a second copy of the test vectors through it.
            let mut y = filtered.select(&(0..settings.test_vectors).collect::<Vec<_>>());
            drop(filtered);
            pv_eo_bootstrap_rounds(
                op,
                pv,
                &agg,
                &mut y,
                settings.bootstrap,
                (settings.storage(), settings.basis),
                settings.levels(),
                starting,
                bootstrap_top,
                report,
            )?;
            y
        }
        Some(mut y) if due => {
            pv_eo_bootstrap_rounds(
                op,
                pv,
                &agg,
                &mut y,
                settings.bootstrap,
                (settings.storage(), settings.basis),
                settings.levels(),
                starting,
                bootstrap_top,
                report,
            )?;
            y
        }
        Some(y) => y,
    })
}

/// 1.1 |λ_max| of Ã of `op` over `pv` in `form`: the top of a smoother's interval, as
/// `PvEoCycle` takes it.
pub fn top_of<F: Storage, G: GammaRepre>(
    (op, pv, form): Outer<'_, Mdwf<F, G>>,
    lat: &Arc<Lattice>,
    index: &EvenOddIndex,
    params: PvEoParams,
) -> f64 {
    let mut start = random_even::<F>(lat, index, op.params().ls, 1, params.seed);
    let like = start.zeros_like();
    1.1 * largest_magnitude(
        &mut PvEvenOdd::new(op, pv, form, &like),
        &mut start,
        params.power_steps,
    )
}

/// P and the coarse parts with their levels for `ops` stored as `F` (`MdwfBackend::rebuild`),
/// the tops given.
fn parts_in<F: Storage, G: GammaRepre>(
    (op, pv): (&Mdwf<F, G>, &Mdwf<F, G>),
    lat: &Arc<Lattice>,
    settings: &MdwfMultigridSettings,
    y: &HalfOf<F>,
    tops: Vec<f64>,
    plain_top: Option<f64>,
    report: &mut dyn FnMut(SetupStage<'_>),
) -> Result<PartsIn<F>, Box<dyn Error>> {
    if settings.levels.for_pauli_villars && settings.cycle.pv_solver != super::CoarseKrylov::Minres
    {
        return Err("MultiGrid.levels_for_pauli_villars needs MINRES for the Pauli-Villars factor (Coarse_Solver_PV)".into());
    }
    let agg = Aggregation::new(lat, settings.block);
    super::mdwf_vectors::memdiag("parts start");
    let basis = Rc::new(pv_eo_basis_stored(
        op,
        pv,
        &agg,
        y,
        settings.storage(),
        settings.basis,
    )?);
    super::mdwf_vectors::memdiag("parts basis");
    let (super_blocks, refine) = settings.level_lists();
    let vectors = (!super_blocks.is_empty()).then(|| pv_eo_coarse_vectors(op, pv, &basis, y));
    let outer = (op, pv, EoForm::Right);
    macro_rules! made {
        ($ct:ty, $variant:ident) => {{
            let mut c = PvEoCycle::<G, $ct, crate::Aos, F>::with_coarse_storage_top(
                op,
                pv,
                outer,
                &basis,
                settings.cycle,
                plain_top,
            )?;
            super::mdwf_vectors::memdiag("parts coarse");
            if let Some(v) = &vectors {
                let start = std::time::Instant::now();
                let applications = c.add_levels_with(v, super_blocks, refine)?;
                report(SetupStage::Levels {
                    pauli_villars: false,
                    applications,
                    seconds: start.elapsed().as_secs_f64(),
                });
                if settings.levels.for_pauli_villars {
                    let start = std::time::Instant::now();
                    let applications = c.add_pv_levels(v, super_blocks)?;
                    report(SetupStage::Levels {
                        pauli_villars: true,
                        applications,
                        seconds: start.elapsed().as_secs_f64(),
                    });
                }
            }
            super::mdwf_vectors::memdiag("parts levels");
            AnyParts::$variant(c.into_parts())
        }};
    }
    let coarse = match settings.coarse_double {
        false => made!(f32, Single),
        true => made!(f64, Double),
    };
    Ok(PartsIn {
        basis,
        coarse,
        tops,
    })
}

/// The cycle of `parts` for `plain` and the outer operator `outer` with the top `hi`, acting
/// on fields stored as `F`.
fn cycle_in<'a, F: Storage, G: GammaRepre>(
    (d, pv): (&'a Mdwf<F, G>, &'a Mdwf<F, G>),
    outer: Outer<'a, Mdwf<F, G>>,
    hi: f64,
    parts: &'a PartsIn<F>,
    params: PvEoParams,
    count: &'a Cell<usize>,
) -> Box<dyn LinearFn<HalfOf<F>> + 'a> {
    macro_rules! counted {
        ($p:expr) => {{
            let c =
                PvEoCycle::from_parts(d, pv, outer, &parts.basis, params, $p.clone().with_top(hi));
            Box::new(CountedCycle {
                cycle: c,
                count,
                before: 0,
            })
        }};
    }
    match &parts.coarse {
        AnyParts::Single(p) => counted!(p),
        AnyParts::Double(p) => counted!(p),
    }
}

/// A cycle that adds its applications of the coarse operators to `count`.
struct CountedCycle<'a, C> {
    cycle: C,
    count: &'a Cell<usize>,
    before: usize,
}

impl<'a, G: GammaRepre, CT: Storage, F: Storage> LinearFn<HalfOf<F>>
    for CountedCycle<'a, PvEoCycle<'a, G, CT, crate::Aos, F>>
{
    fn mult(&mut self, out: &mut HalfOf<F>, inp: &HalfOf<F>) {
        self.cycle.mult(out, inp);
        let now = self.cycle.coarse_applications();
        self.count.set(self.count.get() + now - self.before);
        self.before = now;
    }
}

/// D, D_PV and the outer operators in single precision, on the links of now.
type SingleOps<G> = (
    Mdwf<f32, G>,
    Mdwf<f32, G>,
    Vec<(Mdwf<f32, G>, Mdwf<f32, G>, EoForm)>,
);

/// The cycles of one solve on the CPU: the operators of the cycle (converted to single
/// precision with `fine_single`) and the parts.
struct CpuCycles<'a, G: GammaRepre> {
    plain: (&'a Mdwf<f64, G>, &'a Mdwf<f64, G>),
    outers: Vec<Outer<'a, Mdwf<f64, G>>>,
    single: Option<SingleOps<G>>,
    parts: CpuParts,
    params: PvEoParams,
    like: HalfOf<f32>,
    count: Cell<usize>,
}

impl<G: GammaRepre> Cycles<HalfOf<f64>> for CpuCycles<'_, G> {
    fn cycle(&self, which: usize) -> Box<dyn LinearFn<HalfOf<f64>> + '_> {
        match (&self.parts, &self.single) {
            (CpuParts::Double(p), _) => {
                let hi = p.tops[which];
                cycle_in(
                    self.plain,
                    self.outers[which],
                    hi,
                    p,
                    self.params,
                    &self.count,
                )
            }
            (CpuParts::Single(p), Some((d, pv, outers))) => {
                let (od, opv, form) = &outers[which];
                let hi = p.tops[which];
                let m = cycle_in((d, pv), (od, opv, *form), hi, p, self.params, &self.count);
                Box::new(Convert::new(m, &self.like))
            }
            (CpuParts::Single(_), None) => unreachable!("made with fine_single"),
        }
    }

    fn coarse_applications(&self) -> usize {
        self.count.get()
    }
}

impl<G: GammaRepre> MdwfBackend for OnCpu<G> {
    type Op = Mdwf<f64, G>;
    type Field = Field<f64, Spinor>;
    type Half = HalfOf<f64>;
    type Split = EvenOddIndex;
    type Vectors = CpuVectors;
    type Parts = CpuParts;

    fn split(&self) -> &EvenOddIndex {
        &self.index
    }

    fn halves(&self, op: &Mdwf<f64, G>, lat: &Arc<Lattice>) -> (HalfOf<f64>, HalfOf<f64>) {
        let half = |parity| {
            let mut h = HalfOf::<f64>::with_shape(lat, NColorSpinorReals, op.params().ls, 1, 1);
            h.set_parity(parity);
            h
        };
        (half(Parity::Even), half(Parity::Odd))
    }

    fn gamma5(op: &Mdwf<f64, G>, out: &mut HalfOf<f64>, inp: &HalfOf<f64>) {
        op.mult_gamma5_on(out, inp);
    }

    fn mult_q(op: &Mdwf<f64, G>, out: &mut Field<f64, Spinor>, inp: &Field<f64, Spinor>) {
        op.mult_q(out, inp, false);
    }

    fn mult_q_half(op: &Mdwf<f64, G>, out: &mut HalfOf<f64>, inp: &HalfOf<f64>) {
        op.mult_q(out, inp, false);
    }

    fn with_alpha(op: &Mdwf<f64, G>, alpha: f64) -> Result<Mdwf<f64, G>, Box<dyn Error>> {
        let mut a = Mdwf::converted_from(op);
        a.set_alpha(alpha);
        Ok(a)
    }

    fn b5_of(op: &Mdwf<f64, G>) -> Result<Option<Mdwf<f64, G>>, Box<dyn Error>> {
        debug_assert_eq!(op.alpha(), 1.0, "B5 of the plain operator");
        let p = op.params();
        Ok(p.b5_invertible().then(|| Mdwf::site_only(op, p.b5_site())))
    }

    fn vectors_from_host(
        &self,
        y: &HalfOf<f64>,
        settings: &MdwfMultigridSettings,
    ) -> Result<CpuVectors, Box<dyn Error>> {
        Ok(match settings.fine_single {
            false => CpuVectors::Double(y.select(&(0..y.num_vectors()).collect::<Vec<_>>())),
            true => {
                let mut y32 = HalfOf::<f32>::with_shape(
                    y.lattice(),
                    NColorSpinorReals,
                    y.ls(),
                    y.num_vectors(),
                    1,
                );
                y32.set_parity(Parity::Even);
                y32.convert_from(y);
                CpuVectors::Single(y32)
            }
        })
    }

    fn rebuild(
        &self,
        (d, pv): (&Mdwf<f64, G>, &Mdwf<f64, G>),
        outers: &[Outer<'_, Mdwf<f64, G>>],
        lat: &Arc<Lattice>,
        settings: &MdwfMultigridSettings,
        kept: Option<CpuVectors>,
        due: bool,
        from: Option<CpuParts>,
        report: &mut dyn FnMut(SetupStage<'_>),
    ) -> Result<(CpuVectors, CpuParts, f64), Box<dyn Error>> {
        assert!(
            from.is_none() || (kept.is_some() && due),
            "parts to start from are those of kept vectors, for more rounds"
        );
        let start = std::time::Instant::now();
        let index = &self.index;
        let reuse = settings.bootstrap.cycle == settings.cycle && !settings.coarse_double;
        // The tops of the smoothers of `outers`, in double precision for either cycle.
        let tops = || -> Vec<f64> {
            outers
                .iter()
                .map(|o| top_of(*o, lat, index, settings.cycle))
                .collect()
        };
        // The vectors and the parts in the precision of the cycle; `$tops` (the power
        // iterations) is evaluated only when the tops are not kept.
        macro_rules! made {
            ($ops:expr, $tops:expr, $kept:expr, $from:expr, $vectors:path, $parts:path) => {{
                let ops = $ops;
                // The tops of the smoothers, the top of the bootstrap's operator (that of the
                // plain right form, as the final parts have it) and the cycle of the first round.
                let (tops, mut plain_top, starting) = match $from {
                    Some(p) => {
                        let top = match &p.coarse {
                            AnyParts::Single(c) => c.top(),
                            AnyParts::Double(c) => c.top(),
                        };
                        let starting = match (reuse, p.coarse) {
                            (true, AnyParts::Single(c)) => Some((p.basis, c)),
                            _ => None,
                        };
                        (Some(p.tops), Some(top), starting)
                    }
                    None => (None, None, None),
                };
                let y = vectors_in(
                    ops,
                    lat,
                    settings,
                    $kept,
                    due,
                    starting,
                    &mut plain_top,
                    report,
                )?;
                let seconds = start.elapsed().as_secs_f64();
                let tops = match tops {
                    Some(t) => t,
                    None => $tops,
                };
                let parts = parts_in(ops, lat, settings, &y, tops, plain_top, report)?;
                ($vectors(y), $parts(parts), seconds)
            }};
        }
        Ok(match settings.fine_single {
            false => {
                let kept = match kept {
                    Some(CpuVectors::Double(y)) => Some(y),
                    _ => None,
                };
                let from = match from {
                    Some(CpuParts::Double(p)) => Some(p),
                    _ => None,
                };
                made!(
                    (d, pv),
                    tops(),
                    kept,
                    from,
                    CpuVectors::Double,
                    CpuParts::Double
                )
            }
            true => {
                // One conversion of the links, which the Pauli-Villars operator shares.
                let d32 = Mdwf::converted_from(d);
                let pv32 = Mdwf::converted_sharing(pv, &d32);
                let kept = match kept {
                    Some(CpuVectors::Single(y)) => Some(y),
                    _ => None,
                };
                let from = match from {
                    Some(CpuParts::Single(p)) => Some(p),
                    _ => None,
                };
                made!(
                    (&d32, &pv32),
                    tops(),
                    kept,
                    from,
                    CpuVectors::Single,
                    CpuParts::Single
                )
            }
        })
    }

    fn cycles<'a>(
        &'a self,
        plain: (&'a Mdwf<f64, G>, &'a Mdwf<f64, G>),
        outers: &[Outer<'a, Mdwf<f64, G>>],
        lat: &Arc<Lattice>,
        settings: &MdwfMultigridSettings,
        parts: &CpuParts,
    ) -> Result<Box<dyn Cycles<HalfOf<f64>> + 'a>, Box<dyn Error>> {
        let single = match parts {
            CpuParts::Single(_) => Some((
                Mdwf::converted_from(plain.0),
                Mdwf::converted_from(plain.1),
                outers
                    .iter()
                    .map(|(a, b, form)| (Mdwf::converted_from(*a), Mdwf::converted_from(*b), *form))
                    .collect(),
            )),
            CpuParts::Double(_) => None,
        };
        let mut like = HalfOf::<f32>::with_shape(lat, NColorSpinorReals, plain.0.params().ls, 1, 1);
        like.set_parity(Parity::Even);
        Ok(Box::new(CpuCycles {
            plain,
            outers: outers.to_vec(),
            single,
            parts: parts.clone(),
            params: settings.cycle,
            like,
            count: Cell::new(0),
        }))
    }
}

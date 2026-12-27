//! The test vectors of the even-odd domain-wall multigrid (`mdwf_even_odd`): the
//! Chebyshev-filtered subspace iteration for the low modes, and the rounds of the bootstrap.

use super::mdwf_backend::SetupStage;
use super::mdwf_cycle::{CoarseParts, PvEoCycle};
use super::mdwf_even_odd::{
    pv_eo_basis_stored, pv_eo_coarse_vectors, BasisKind, BasisStorage, CoarseKrylov, PvEoBasis,
    PvEoParams,
};
use super::{Aggregation, LevelBootstrap, MultigridError};
use crate::fermion::{EoForm, Mdwf, PvEvenOdd};
use crate::kernel::{GammaRepre, NColorSpinorReals, Number, Real};
use crate::numerics::hermitian_eigen;
use crate::solver::{largest_magnitude, Solver, Stop};
use crate::{
    Aos, EvenOddIndex, Field, Half, Lattice, LinearFn, Parity, Spinor, Storage, Subspace, TestRng,
    Vector, C64,
};
use rayon::prelude::*;
use std::rc::Rc;
use std::sync::Arc;

type HalfField<L = Aos, F = f64> = Field<F, Spinor, Half, L>;

/// Settings of the Chebyshev-filtered subspace iteration for the test vectors.
#[derive(Clone, Copy, Debug)]
pub struct LowModeParams {
    /// Vectors iterated (M).
    pub vectors: usize,
    /// Rounds of filtering and Rayleigh-Ritz.
    pub rounds: usize,
    /// Vectors filtered at a time (memory: the work fields of Ã are this large).
    pub chunk: usize,
    pub seed: u64,
}

impl Default for LowModeParams {
    /// The cheap setup of the log: M = 16, two rounds (with a bootstrap after them).
    fn default() -> Self {
        Self {
            vectors: 16,
            rounds: 2,
            chunk: 4,
            seed: 21,
        }
    }
}

/// `out = Σ_i x_i c[i n + j]` for every j, in place, site by site (no copy of x).
fn rotate<F: Storage>(x: &mut HalfField<Aos, F>, c: &[C64]) {
    let n = x.num_vectors();
    let site_len = x.site_len();
    let reals = site_len / n;
    crate::for_sites(x.slab_mut(0), site_len, |_, s| {
        let old: Vec<C64> = s
            .as_chunks::<2>()
            .0
            .iter()
            .map(|z| C64::new(z[0].load().to_f64(), z[1].load().to_f64()))
            .collect();
        for j in 0..n {
            for d in 0..reals / 2 {
                let mut z = C64::ZERO;
                for i in 0..n {
                    z += old[i * reals / 2 + d] * c[i * n + j];
                }
                s[j * reals + 2 * d] = F::store(Number::from_f64(z.re));
                s[j * reals + 2 * d + 1] = F::store(Number::from_f64(z.im));
            }
        }
    });
}

/// ⟨x_i, y_j⟩ for all i, j (row-major, x rows) in one sweep over the sites: a site holds its
/// part of every vector of a set, so each vector is read once (instead of a copy and a dot
/// product for every pair).
fn gram<F: Storage>(x: &HalfField<Aos, F>, y: &HalfField<Aos, F>) -> Vec<C64> {
    let (nx, ny) = (x.num_vectors(), y.num_vectors());
    let reals = x.site_len() / nx;
    assert!(x.num_sites() == y.num_sites() && y.site_len() / ny == reals);
    assert!(x.outer() == 1 && y.outer() == 1);
    let mut sums = crate::reduce_sites_dyn(x.num_sites(), 2 * nx * ny, |site, acc| {
        let (a, b) = (x.site(0, site), y.site(0, site));
        for (i, ai) in a.chunks_exact(reals).enumerate() {
            for (j, bj) in b.chunks_exact(reals).enumerate() {
                let (mut re, mut im) = (0.0, 0.0);
                for (p, q) in ai.as_chunks::<2>().0.iter().zip(bj.as_chunks::<2>().0) {
                    let (pr, pi) = (p[0].load().to_f64(), p[1].load().to_f64());
                    let (qr, qi) = (q[0].load().to_f64(), q[1].load().to_f64());
                    re += pr * qr + pi * qi;
                    im += pr * qi - pi * qr;
                }
                acc[2 * (i * ny + j)] += re;
                acc[2 * (i * ny + j) + 1] += im;
            }
        }
    });
    x.lattice().comm.sum(&mut sums);
    sums.as_chunks::<2>()
        .0
        .iter()
        .map(|[re, im]| C64::new(*re, *im))
        .collect()
}

impl<F: Storage> Subspace for HalfField<Aos, F> {
    fn rotate(&mut self, c: &[C64]) {
        rotate(self, c);
    }

    fn gram(&self, y: &Self) -> Vec<C64> {
        gram(self, y)
    }
}

/// Eigenvalues ascending, with the eigenvectors (columns) in the same order.
fn sorted_eigen(n: usize, a: &[C64]) -> (Vec<f64>, Vec<C64>) {
    let (values, v) = hermitian_eigen(n, a);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|i, j| values[*i].total_cmp(&values[*j]));
    let mut vectors = vec![C64::ZERO; n * n];
    for (j, o) in order.iter().enumerate() {
        for i in 0..n {
            vectors[i * n + j] = v[i * n + o];
        }
    }
    (order.iter().map(|o| values[*o]).collect(), vectors)
}

/// Orthonormalize the vectors of x through their Gram matrix (Löwdin, x ← x G^-1/2 V).
pub fn orthonormalize_all<V: Subspace>(x: &mut V) {
    let n = x.num_vectors();
    let (values, mut c) = sorted_eigen(n, &x.gram(x));
    for (j, l) in values.iter().enumerate() {
        assert!(*l > 1e-13 * values[n - 1], "the subspace lost rank");
        for i in 0..n {
            c[i * n + j] = c[i * n + j].scale(1.0 / l.sqrt());
        }
    }
    x.rotate(&c);
}

/// `vectors` random vectors with `ls` spinors per site on the even sites, from `seed`: the
/// even sites of `random_spinor(lat, ls * vectors, seed)`, each site from its own draw of the
/// generator, without that field on the whole lattice.
pub fn random_even<F: Storage>(
    lat: &Arc<Lattice>,
    index: &EvenOddIndex,
    ls: usize,
    vectors: usize,
    seed: u64,
) -> HalfField<Aos, F> {
    let mut x = HalfField::<Aos, F>::with_shape(lat, NColorSpinorReals, ls, vectors, 1);
    x.set_parity(Parity::Even);
    let n = x.site_len();
    let globals: Vec<usize> = (0..x.num_sites())
        .map(|half| lat.global_site_index(lat.global_coords(index.full_site(Parity::Even, half))))
        .collect();
    x.as_mut_slice()
        .par_chunks_mut(n)
        .zip(&globals)
        .for_each(|(d, &global)| {
            let mut rng = TestRng::skipped(seed, (global * n) as u64);
            for d in d {
                *d = F::store(Number::from_f64(rng.uniform()));
            }
        });
    x
}

/// The random vectors on the even sites that `pv_eo_low_modes` starts from.
pub fn pv_eo_start<F: Storage, G: GammaRepre>(
    op: &Mdwf<F, G>,
    lat: &Arc<Lattice>,
    params: LowModeParams,
) -> HalfField<Aos, F> {
    let index = op.even_odd_index().expect("an even-odd decomposition");
    random_even(lat, index, op.params().ls, params.vectors, params.seed)
}

/// Approximate eigenvectors of the smallest eigenvalues of a Hermitian positive operator, from
/// the vectors `x`: Chebyshev-filtered subspace iteration with Rayleigh-Ritz, the degree
/// following √(hi/lo) (at least 40), lo the largest Ritz value of the round before (hi/1000 at
/// first). `normal(like)` is the operator for sets of as many vectors as `like`. With the
/// vectors, their Ritz values.
pub fn low_modes<V: Subspace, N: LinearFn<V>>(
    mut normal: impl FnMut(&V) -> N,
    mut x: V,
    params: LowModeParams,
) -> (V, Vec<f64>) {
    let m = x.num_vectors();
    let like = x.select(&[0]);
    let mut start = x.select(&[0]);
    let hi = 1.1 * largest_magnitude(&mut normal(&like), &mut start, 50);
    memdiag("filter start");
    let mut lo = hi / 1000.0;
    let mut theta = vec![0.0; m];
    let chunks: Vec<Vec<usize>> = (0..m)
        .collect::<Vec<_>>()
        .chunks(params.chunk.max(1))
        .map(<[usize]>::to_vec)
        .collect();
    for _ in 0..params.rounds {
        let degree = ((1.5 * (hi / lo).sqrt()).ceil() as usize).clamp(40, 1000);
        for c in &chunks {
            let xc = x.select(c);
            let mut y = xc.zeros_like();
            crate::solver::ChebyshevFilter::new(normal(&xc), degree, lo, hi, &xc).mult(&mut y, &xc);
            x.assign(c, &y);
        }
        orthonormalize_all(&mut x);
        // G = X† A X, a chunk of columns at a time.
        let mut g = vec![C64::ZERO; m * m];
        for c in &chunks {
            let xc = x.select(c);
            let mut w = xc.zeros_like();
            normal(&xc).mult(&mut w, &xc);
            let part = x.gram(&w);
            for i in 0..m {
                for (k, j) in c.iter().enumerate() {
                    g[i * m + j] = part[i * c.len() + k];
                }
            }
        }
        let (values, v) = sorted_eigen(m, &g);
        x.rotate(&v);
        theta = values;
        lo = theta[m - 1];
        memdiag("filter round");
    }
    (x, theta)
}

/// Approximate low modes of Ã (the right singular vectors of its smallest singular values,
/// eigenvectors of Ã†Ã) for the basis: `low_modes` on `params.vectors` random vectors on the
/// even sites.
pub fn pv_eo_low_modes<F: Storage, G: GammaRepre>(
    op: &Mdwf<F, G>,
    pv: &Mdwf<F, G>,
    lat: &Arc<Lattice>,
    params: LowModeParams,
) -> (HalfField<Aos, F>, Vec<f64>) {
    low_modes(
        |c: &HalfField<Aos, F>| crate::Normal::new(PvEvenOdd::new(op, pv, EoForm::Right, c), c),
        pv_eo_start(op, lat, params),
        params,
    )
}

/// Diagnostic (RUTTICE_MEMDIAG=1): the memory of the process at a step of the setup.
pub(crate) fn memdiag(step: &str) {
    if crate::env::switch("RUTTICE_MEMDIAG") {
        #[cfg(feature = "cuda-bridge")]
        let device = {
            let (now, peak) = crate::backend::cuda_bridge::device_memory();
            format!(
                "; device {:.2} GB, peak {:.2} GB; held {}",
                now as f64 / 1e9,
                peak as f64 / 1e9,
                crate::backend::cuda_bridge::live_buffers()
            )
        };
        #[cfg(not(feature = "cuda-bridge"))]
        let device = "";
        eprintln!("memdiag {step}: {}{device}", crate::app::memory_line());
        // Each step's own peak (the device's), from here on.
        #[cfg(feature = "cuda-bridge")]
        crate::backend::cuda_bridge::reset_device_peak();
    }
}

/// Settings of the multigrid-accelerated improvement of the test vectors.
#[derive(Clone, Copy, Debug)]
pub struct BootstrapParams {
    /// The rounds: exactly this many without `probe_tolerance_sqr`, at most this many with it.
    pub rounds: usize,
    /// The rounds end once `steps` steps with the cycle of the next solve Ã x = y, y the lowest
    /// Ritz vector of Ã†Ã on the vectors, to this |y − Ã x|²/|y|² (`bootstrap_rounds`): the cycle
    /// is then good on the modes that are hardest for it. `None`: all `rounds` are done.
    pub probe_tolerance_sqr: Option<f64>,
    /// Rounds done before the probe can end them. HMC sets 1 when it bootstraps again after a
    /// stalled solve: the stall shows that the vectors are not good enough, whatever the probe
    /// on the lowest Ritz vector says.
    pub min_rounds: usize,
    /// Rounds the vectors have had already: the bootstrap goes on with round `first_round`
    /// (counted from 0) up to `rounds`, as the run that did those rounds would have. A round's
    /// cycle has the levels below the coarse lattice from round 1 on.
    pub first_round: usize,
    /// The propagator solves add a round where GCR stalls, up to this many rounds in all
    /// (`Setup.bootstrap_maximum_number_of_rounds`); `None`: they add none.
    pub max_rounds: Option<usize>,
    /// Steps of FGMRES on Ã x = y with the cycle, per vector and round.
    pub steps: usize,
    /// Settings of the cycle used (its coarse tolerance, smoother).
    pub cycle: PvEoParams,
}

impl Default for BootstrapParams {
    /// Two rounds of four steps, without the gain; the parameter files use `automatic`.
    fn default() -> Self {
        Self {
            rounds: 2,
            probe_tolerance_sqr: None,
            min_rounds: 0,
            first_round: 0,
            max_rounds: None,
            steps: 4,
            cycle: PvEoParams::default(),
        }
    }
}

impl BootstrapParams {
    /// Rounds of four steps until those with the cycle of the next leave at most 0.03 of the
    /// lowest Ritz vector (`probe_tolerance_sqr`), at least 2 and at most 8: what a parameter file without `bootstrap_number_of_rounds` asks. Two rounds leave
    /// the vectors a factor 60 above the lowest modes on 24⁴ at m = 0.001, where the solves with D
    /// of HMC then stall; the third round gains 20-31, a fourth less than 2. After the first round
    /// a weak cycle (few vectors or smoother steps) can gain less than 4 on vectors still far
    /// from the lowest modes, so the probe begins before the third.
    pub fn automatic() -> Self {
        Self {
            rounds: 8,
            probe_tolerance_sqr: Some(0.03),
            min_rounds: 2,
            ..Self::default()
        }
    }
}

/// A test vector improved by the multigrid built on the test vectors, `cycle`: `steps` steps of
/// FGMRES on A x = y_j from x = 0, preconditioned by the cycle.
pub fn bootstrap_vector<V: Vector>(
    a: &mut dyn LinearFn<V>,
    cycle: &mut dyn LinearFn<V>,
    yj: &V,
    steps: usize,
) -> V {
    let mut fgmres = crate::solver::Fgmres::new(Stop {
        tolerance_sqr: 1e-30,
        max_iterations: steps,
        max_restarts: 0,
    });
    let mut x = yj.zeros_like();
    let _ = fgmres.solve(a, Some(cycle), &mut x, yj);
    x
}

/// The lowest Ritz pair of A†A on the vectors y, which are orthonormal: the lowest eigenvalue θ
/// of (A y)†(A y) and its vector u in the span of y. θ measures how near the vectors are to the
/// lowest modes of A; it costs one application of A per vector. (The residual |A†A u − θ u|
/// does not measure it: on 24⁴ at m = 0.001, θ is 1.4e-8 of the largest eigenvalue, below
/// single precision, and the residual stays at 400 θ from the third round on.)
pub(crate) fn lowest_ritz_pair<H: Subspace>(a: &mut dyn LinearFn<H>, y: &H) -> (f64, H) {
    let n = y.num_vectors();
    let mut ay = y.zeros_like();
    for j in 0..n {
        let yj = y.select(&[j]);
        let mut t = yj.zeros_like();
        a.mult(&mut t, &yj);
        ay.assign(&[j], &t);
    }
    let (theta, v) = sorted_eigen(n, &ay.gram(&ay));
    let mut u = y.select(&[0]).zeros_like();
    for j in 0..n {
        u.axpy(&[v[j * n]], &y.select(&[j]));
    }
    (theta[0], u)
}

/// What the probe of a round of the bootstrap found (`bootstrap_rounds`): x improves the lowest
/// Ritz vector y with the cycle of the round.
#[derive(Clone, Copy, Debug)]
pub struct Probe {
    /// |A y|²/|y|², the lowest Ritz value of A†A on the vectors.
    pub lowest: f64,
    /// |A x|²/|x|².
    pub probed: f64,
    /// |y − A x|²/|y|².
    pub left: f64,
}

impl Probe {
    fn of<H: Vector>(a: &mut dyn LinearFn<H>, lowest: f64, y: &H, x: &H) -> Self {
        let norm_sqr = |v: &H| {
            let mut n = [0.0];
            v.norm_sqr(&mut n);
            n[0]
        };
        let mut ax = x.zeros_like();
        a.mult(&mut ax, x);
        let probed = norm_sqr(&ax) / norm_sqr(x);
        ax.axpy(&[C64::new(-1.0, 0.0)], y);
        Self {
            lowest,
            probed,
            left: norm_sqr(&ax) / norm_sqr(y),
        }
    }
}

/// Two probes in a row that lower the lowest Ritz value by less than this factor end the
/// bootstrap, however much of the residual is left: more rounds then do not help.
const WEAK_GAIN: f64 = 1.5;

/// The levels below the coarse lattice of a cycle: the super-blocks of each level, how each is
/// bootstrapped, and whether the solves of the Pauli-Villars factor have them too.
pub type LevelLists<'l> = (&'l [usize], &'l [LevelBootstrap], bool);

/// Where the test vectors wait while a round of the bootstrap improves them one at a time: on
/// the CPU where they are (`InPlace`), on the device on the host (`DeviceSpinor::stash`, from
/// before P is made of them), so that the device holds only the vector worked on besides the
/// cycle.
pub(crate) trait Waiting<H, E>: Sized {
    fn num_vectors(&self) -> usize;
    fn vector(&self, j: usize) -> Result<H, E>;
    fn set_vector(&mut self, j: usize, x: &H) -> Result<(), E>;
    /// All the vectors as one set again.
    fn back(self) -> Result<H, E>;
}

/// Test vectors waiting where they are.
pub(crate) struct InPlace<H>(H);

impl<H: Vector, E> Waiting<H, E> for InPlace<H> {
    fn num_vectors(&self) -> usize {
        self.0.num_vectors()
    }
    fn vector(&self, j: usize) -> Result<H, E> {
        Ok(self.0.select(&[j]))
    }
    fn set_vector(&mut self, j: usize, x: &H) -> Result<(), E> {
        self.0.assign(&[j], x);
        Ok(())
    }
    fn back(self) -> Result<H, E> {
        Ok(self.0)
    }
}

/// What a round of the bootstrap does with Ã and the cycle of the current vectors, given the
/// vectors waiting in `W` (on the device, on the host since P was made of them):
/// `bootstrap_vector` for each.
pub(crate) type RoundWork<'r, H, W, E> =
    dyn FnMut(&mut dyn LinearFn<H>, &mut dyn LinearFn<H>, W) -> Result<(W, bool), E> + 'r;

/// How a backend makes the cycle of a round of the bootstrap: `with_cycle(y, levels, work)`
/// makes P and the coarse correction of the vectors y (with the levels below the coarse lattice
/// of its settings when `levels`) and the smoother, hands them with Ã and y to `work`, and gives
/// the vectors back once its cycle is gone. `work` also says whether the bootstrap ends on this
/// cycle (the probe found the round not needed): its P and coarse operators are then those of
/// the vectors returned, and a backend may keep them for the solve.
pub(crate) type WithCycle<'w, H, W, E> =
    dyn FnMut(H, bool, &mut RoundWork<'_, H, W, E>) -> Result<H, E> + 'w;

/// The lowest Ritz pair of Ã†Ã on the vectors (`bootstrap_rounds`).
pub(crate) type LowestPair<'l, H> = dyn FnMut(&H) -> (f64, H) + 'l;

/// The bootstrap, the same on every backend: rounds, each improving every test vector with the
/// cycle made of the vectors of the round before (`with_cycle`), then the vectors
/// orthonormalized. `lowest(y)` is the lowest Ritz pair of Ã†Ã on them (`lowest_ritz_pair` with
/// the backend's Ã); it is needed for the probe of `params.probe_tolerance_sqr`, and without it the rounds
/// have no Ritz values to report.
///
/// Without `params.probe_tolerance_sqr` all `params.rounds` are done. With it a round begins with
/// a probe. Its cycle improves the lowest Ritz vector y alone, by a few steps on Ã x = y, and the
/// bootstrap ends with the vectors unchanged when |y − Ã x|²/|y|² is at most the tolerance. The
/// first `params.min_rounds` rounds have no probe.
///
/// How much |Ã x|²/|x|² falls does not tell. It falls little when the vectors have reached the
/// lowest modes, and also while the cycle is too weak to solve for them. On 24³×48 at m 0.001 a
/// probe that gained 2.7 left 0.90 of |y|², the solves of HMC stalled, and two more rounds lowered
/// the Ritz value by 76. A gain below `WEAK_GAIN` twice in a row still ends the rounds.
///
/// The probe needs the cycle of the round, that of the current vectors: the cycle of the round
/// before, made of the vectors before it, does not tell. So ending costs one cycle made and one
/// vector improved, about half a round.
///
/// `on_vector(round, j, x)`, `on_round(round, y, lowest)` and, when the probe ends the rounds,
/// `on_end(round, probe)` report.
///
/// The cycles have the levels below the coarse lattice from the second round on. In the first,
/// on the filtered vectors, the coarse solves were as fast without them (24⁴, m 0.001, on the
/// device: 19.8 s with, 19.7 s without, and 7 s to make them); in the second they took 26 s
/// against 45 s.
pub(crate) fn bootstrap_rounds<H: Subspace, W: Waiting<H, E>, E>(
    mut y: H,
    params: BootstrapParams,
    with_cycle: &mut WithCycle<'_, H, W, E>,
    mut lowest: Option<&mut LowestPair<'_, H>>,
    on_vector: &mut dyn FnMut(usize, usize, &H),
    on_round: &mut dyn FnMut(usize, &H, f64),
    on_end: &mut dyn FnMut(usize, Probe),
) -> Result<H, E> {
    assert!(
        params.probe_tolerance_sqr.is_none() || lowest.is_some(),
        "the probe of the bootstrap needs the lowest Ritz pair"
    );
    // The lowest Ritz pair of the current vectors, for the probe: of the vectors given when the
    // first round probes, else of those of the round before.
    let mut best = match lowest.as_mut() {
        Some(l)
            if params.probe_tolerance_sqr.is_some() && params.first_round >= params.min_rounds =>
        {
            Some(l(&y))
        }
        _ => None,
    };
    let mut weak_before = false;
    for round in params.first_round..params.rounds {
        let mut ended = None;
        {
            let mut work = |a: &mut dyn LinearFn<H>,
                            cycle: &mut dyn LinearFn<H>,
                            mut waiting: W| {
                memdiag("bootstrap vectors waiting");
                let tolerance = params.probe_tolerance_sqr;
                if let Some(tolerance) = tolerance.filter(|_| round >= params.min_rounds) {
                    let (value, vector) = best.as_ref().expect("computed before probing");
                    let x = bootstrap_vector(&mut *a, &mut *cycle, vector, params.steps);
                    let probe = Probe::of(&mut *a, *value, vector, &x);
                    let weak = probe.lowest < WEAK_GAIN * probe.probed;
                    if probe.left <= tolerance || (weak && weak_before) {
                        ended = Some(probe);
                        return Ok((waiting, true));
                    }
                    weak_before = weak;
                }
                for j in 0..waiting.num_vectors() {
                    let x =
                        bootstrap_vector(&mut *a, &mut *cycle, &waiting.vector(j)?, params.steps);
                    on_vector(round, j, &x);
                    waiting.set_vector(j, &x)?;
                }
                Ok((waiting, false))
            };
            y = with_cycle(y, round > 0, &mut work)?;
        }
        if let Some(probe) = ended {
            on_end(round, probe);
            break;
        }
        memdiag("bootstrap vectors back");
        orthonormalize_all(&mut y);
        if let Some(l) = lowest.as_mut() {
            let (value, vector) = l(&y);
            on_round(round, &y, value);
            best = Some((value, vector));
        }
    }
    Ok(y)
}

/// Improve the test vectors y with the multigrid built on them: every round, the basis and the
/// cycle (right form) from the current y, then every vector by `bootstrap_vector`.
pub fn pv_eo_bootstrap<F: Storage, G: GammaRepre>(
    op: &Mdwf<F, G>,
    pv: &Mdwf<F, G>,
    agg: &Arc<Aggregation>,
    y: &mut HalfField<Aos, F>,
    params: BootstrapParams,
) -> Result<PvEoBasis<F>, MultigridError> {
    pv_eo_bootstrap_stored(
        op,
        pv,
        agg,
        y,
        params,
        BasisStorage::Half,
        (&[], &[], false),
    )
}

/// The bootstrap rounds on the CPU, the vectors left in `y` without their P (`OnCpu::rebuild`
/// makes P with the coarse parts of the solve). With `starting` (the P and coarse parts the solve
/// has of the same vectors) the first round takes those, without the levels when it has none;
/// `top` holds the top of the smoother (1.1 |λ_max| of Ã) from call to call. The rounds with a
/// Ritz value (those of the automatic rule) and the end on the probe are reported.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pv_eo_bootstrap_rounds<F: Storage, G: GammaRepre>(
    op: &Mdwf<F, G>,
    pv: &Mdwf<F, G>,
    agg: &Arc<Aggregation>,
    y: &mut HalfField<Aos, F>,
    params: BootstrapParams,
    (storage, kind): (BasisStorage, BasisKind),
    (super_blocks, refine, for_pv): LevelLists<'_>,
    mut starting: Option<(Rc<PvEoBasis<F>>, CoarseParts<f32>)>,
    top: &mut Option<f64>,
    report: &mut dyn FnMut(SetupStage<'_>),
) -> Result<(), MultigridError> {
    let like = y.select(&[0]);
    // The vectors go through the rounds by value; one vector stands in for them meanwhile.
    let taken = std::mem::replace(y, like.zeros_like());
    let report = std::cell::RefCell::new(report);
    // The lowest Ritz pair only for the probe (the rule of `probe_tolerance_sqr`).
    let mut ritz = |y: &HalfField<Aos, F>| {
        lowest_ritz_pair(&mut PvEvenOdd::new(op, pv, EoForm::Right, &like), y)
    };
    *y = bootstrap_rounds::<_, InPlace<_>, _>(
        taken,
        params,
        &mut |y, with_levels, work| {
            memdiag("bootstrap round start");
            let mut a = PvEvenOdd::new(op, pv, EoForm::Right, &like);
            if let Some((basis, parts)) = starting.take() {
                let parts = match with_levels {
                    true => parts,
                    false => parts.without_levels(),
                };
                *top = Some(parts.top());
                let mut cycle = PvEoCycle::from_parts(
                    op,
                    pv,
                    (op, pv, EoForm::Right),
                    &basis,
                    params.cycle,
                    parts,
                );
                let (waiting, _) = work(&mut a, &mut cycle, InPlace(y))?;
                drop(cycle);
                return waiting.back();
            }
            let basis = pv_eo_basis_stored(op, pv, agg, &y, storage, kind)?;
            memdiag("bootstrap basis");
            let mut cycle = PvEoCycle::<G, f32, Aos, F>::with_coarse_storage_top(
                op,
                pv,
                (op, pv, EoForm::Right),
                &basis,
                params.cycle,
                *top,
            )?;
            *top = Some(cycle.top());
            memdiag("bootstrap cycle");
            if with_levels && !super_blocks.is_empty() {
                let v = pv_eo_coarse_vectors(op, pv, &basis, &y);
                cycle.add_levels_with(&v, super_blocks, refine)?;
                if for_pv {
                    if params.cycle.pv_solver != CoarseKrylov::Minres {
                        return Err(MultigridError::Backend("MultiGrid.levels_for_pauli_villars needs MINRES for the Pauli-Villars factor (Coarse_Solver_PV)".into()));
                    }
                    cycle.add_pv_levels(&v, super_blocks)?;
                }
                memdiag("bootstrap levels");
            }
            let (waiting, _) = work(&mut a, &mut cycle, InPlace(y))?;
            memdiag("bootstrap vectors");
            drop(cycle);
            waiting.back()
        },
        params
            .probe_tolerance_sqr
            .map(|_| &mut ritz as &mut dyn FnMut(&_) -> _),
        &mut |_, _, _| {},
        &mut |round, _, lowest| (report.borrow_mut())(SetupStage::Round { round, lowest }),
        &mut |round, probe| (report.borrow_mut())(SetupStage::Ended { round, probe }),
    )?;
    Ok(())
}

/// `pv_eo_bootstrap` with P kept as `storage` says, in its rounds too, and the cycles of the
/// rounds after the first with the levels below the coarse lattice `levels`.
pub fn pv_eo_bootstrap_stored<F: Storage, G: GammaRepre>(
    op: &Mdwf<F, G>,
    pv: &Mdwf<F, G>,
    agg: &Arc<Aggregation>,
    y: &mut HalfField<Aos, F>,
    params: BootstrapParams,
    storage: BasisStorage,
    levels: LevelLists<'_>,
) -> Result<PvEoBasis<F>, MultigridError> {
    let kind = BasisKind::Shared;
    let mut top = None;
    pv_eo_bootstrap_rounds(
        op,
        pv,
        agg,
        y,
        params,
        (storage, kind),
        levels,
        None,
        &mut top,
        &mut |_| {},
    )?;
    pv_eo_basis_stored(op, pv, agg, y, storage, kind)
}

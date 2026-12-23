use super::{Basis, MultigridError};
use crate::fermion::{HopTerms, Variant};
use crate::kernel::{Cplx, Lane, LaneOf, Number, Real};
use crate::numerics::invert_complex;
use crate::{
    fit, for_sites, Boundary, Coarse, CommBuffers, Direction, Field, Lattice, LinearFn, LinearOp,
    NDim, Source, Spinor, Stencil, Storage, Vector, C64, FACES,
};
use std::sync::{Arc, Mutex, OnceLock};

/// The eight hopping directions, in the order the coarse links are stored (the order of the
/// faces and neighbor terms of `Stencil`: forward 0..4, backward 4..8).
const DIRECTIONS: [(usize, Direction); 2 * NDim] = [
    (0, Direction::Forward),
    (1, Direction::Forward),
    (2, Direction::Forward),
    (3, Direction::Forward),
    (0, Direction::Backward),
    (1, Direction::Backward),
    (2, Direction::Backward),
    (3, Direction::Backward),
];

/// The sites the eight hops of every site of the coarse lattice `lat` come from, in the order of
/// the links (`CoarseOp::neighbors` without an operator, for coarse operators made elsewhere);
/// on one process.
#[cfg(feature = "cuda-bridge")]
pub(crate) fn coarse_neighbors(lat: &Lattice) -> Vec<[usize; 2 * NDim]> {
    let stencil = Stencil::nearest(lat, [Boundary::Periodic; NDim]);
    (0..lat.num_sites())
        .map(|x| {
            DIRECTIONS.map(|(mu, dir)| match stencil.source(x, mu, dir) {
                Source::Local { site, .. } => site,
                _ => panic!("a coarse lattice on one process"),
            })
        })
        .collect()
}

/// The Galerkin coarse operator `P† D P` for a nearest-neighbor fine operator D.
///
/// The hops join coarse sites of opposite parity (when every extent of the coarse lattice is even),
/// so with D_c = [[A_ee, B_eo], [B_oe, A_oo]] a solve of D_c c = g is one of the Schur complement
/// on the even sites,
///
///   S c_e = g_e − B_eo A_oo⁻¹ g_o,    S = A_ee − B_eo A_oo⁻¹ B_oe,
///
/// followed by c_o = A_oo⁻¹ (g_o − B_oe c_e) (`schur`, `schur_source`, `schur_solution`, after
/// `prepare_even_odd`).
pub struct CoarseOp<T: Storage> {
    lat: Arc<Lattice>,
    stencil: Stencil,
    /// Complex numbers per coarse site.
    dim: usize,
    /// `[coarse site][row][column]`, row-major (re, im).
    diag: Vec<T>,
    /// `[direction][coarse site][row][column]`.
    links: Vec<T>,
    /// The inverse of `diag` when the operator is preconditioned by it: the operator is
    /// then A^{-1} D_c (see `build_with`).
    diag_inv: Option<Vec<T>>,
    scratch: Option<Field<T, Coarse>>,
    /// Whether `D_c† = Γ5 D_c Γ5`: true for an operator built from the parts of a fine
    /// operator with that property, not for a probed one or one with a right factor.
    adjoint_from_gamma5: bool,
    /// The buffers of the face exchange, for fields of this many reals per site.
    exchange: Mutex<Option<Exchange<T>>>,
    /// The links B_dir(Y) of the neighbors Y on other processes, by the face they arrive
    /// on (the hop from here to Y), for `mult_adjoint`.
    neighbor_copy_links: OnceLock<[Vec<T>; FACES]>,
    /// What the even-odd form needs (`prepare_even_odd`).
    even_odd: Option<EvenOdd<T>>,
}

/// What the even-odd form of a coarse operator needs besides the operator.
struct EvenOdd<T> {
    /// Whether each coarse site is odd, by its coordinates on the global coarse lattice.
    odd: Vec<bool>,
    /// The inverses of the diagonal blocks, `[coarse site][row][column]`.
    inverse: Vec<T>,
}

/// Lanes of the sums of `two_dots`.
const LANES: usize = 8;

/// `(Σ_k m_k a_k, Σ_k m_k b_k)` of real numbers, each in two registers of partial sums. The order
/// of the additions depends on the length only. `load` takes a stored m_k to the arithmetic.
#[inline(always)]
pub(super) fn two_dots<S: Copy, C: Real + LaneOf<LANES>>(
    m: &[S],
    load: impl Fn(S) -> C + Copy,
    a: &[C],
    b: &[C],
) -> (C, C) {
    type Sum<C> = <C as LaneOf<LANES>>::Lane;
    let ((m, m_rest), (a, a_rest), (b, b_rest)) = (
        m.as_chunks::<LANES>(),
        a.as_chunks::<LANES>(),
        b.as_chunks::<LANES>(),
    );
    let mut sum_a = [Sum::<C>::ZERO; 2];
    let mut sum_b = [Sum::<C>::ZERO; 2];
    for ((m, a), b) in m.chunks(2).zip(a.chunks(2)).zip(b.chunks(2)) {
        for (k, ((m, a), b)) in m.iter().zip(a).zip(b).enumerate() {
            let m = Sum::<C>::from_array(m.map(load));
            sum_a[k] += m * Lane::from_array(*a);
            sum_b[k] += m * Lane::from_array(*b);
        }
    }
    let total = |sum: [Sum<C>; 2]| {
        let s = (sum[0] + sum[1]).to_array();
        ((s[0] + s[4]) + (s[2] + s[6])) + ((s[1] + s[5]) + (s[3] + s[7]))
    };
    let (mut total_a, mut total_b) = (total(sum_a), total(sum_b));
    for ((m, a), b) in m_rest.iter().zip(a_rest).zip(b_rest) {
        total_a += load(*m) * *a;
        total_b += load(*m) * *b;
    }
    (total_a, total_b)
}

/// The vectors a block is applied to, in the two forms that make a complex product real sums:
/// with m = (re, im) of each element of a row as it is stored,
///
///   Re Σ m x = Σ (m_re, m_im) · (x_re, −x_im),    Im Σ m x = Σ (m_re, m_im) · (x_im, x_re).
struct BlockInput<C> {
    for_re: Vec<C>,
    for_im: Vec<C>,
}

impl<C: Real> BlockInput<C> {
    /// Room for `n` complex numbers.
    fn new(n: usize) -> Self {
        Self {
            for_re: vec![C::ZERO; 2 * n],
            for_im: vec![C::ZERO; 2 * n],
        }
    }

    /// Set x_j = `at(j)`, given as (re, im).
    #[inline(always)]
    fn set(&mut self, at: impl Fn(usize) -> (C, C)) {
        let for_re = self.for_re.as_chunks_mut::<2>().0;
        let for_im = self.for_im.as_chunks_mut::<2>().0;
        for (j, (for_re, for_im)) in for_re.iter_mut().zip(for_im).enumerate() {
            let (re, im) = at(j);
            *for_re = [re, -im];
            *for_im = [im, re];
        }
    }
}

/// `acc += M x` for one dense block M (`dim × dim`, row-major, (re, im) pairs) and every vector of
/// `x`, `acc` complex numbers as (re, im). A row of the block is read once and used for all the
/// vectors.
#[inline(always)]
fn add_block<T: Storage>(dim: usize, m: &[T], x: &BlockInput<T::Compute>, acc: &mut [T::Compute]) {
    for (row, m) in m.chunks_exact(2 * dim).enumerate() {
        let vectors = x
            .for_re
            .chunks_exact(2 * dim)
            .zip(x.for_im.chunks_exact(2 * dim));
        for ((for_re, for_im), acc) in vectors.zip(acc.chunks_exact_mut(2 * dim)) {
            let (re, im) = two_dots(m, T::load, for_re, for_im);
            acc[2 * row] += re;
            acc[2 * row + 1] += im;
        }
    }
}

/// Exchange buffers for fields of this many reals per site.
type Exchange<T> = (usize, Box<dyn CommBuffers<T>>);

/// The inverses of the diagonal blocks of a coarse operator.
fn invert_blocks<T: Storage>(
    diag: &[T],
    dim: usize,
    n_coarse: usize,
) -> Result<Vec<T>, MultigridError> {
    super::count::invert_blocks(n_coarse, dim);
    let matrix = 2 * dim * dim;
    let mut inv = vec![T::default(); n_coarse * matrix];
    let mut a = vec![0.0; matrix];
    let mut a_inv = vec![0.0; matrix];
    for site in 0..n_coarse {
        let block = site * matrix..(site + 1) * matrix;
        for (x, d) in a.iter_mut().zip(&diag[block.clone()]) {
            *x = d.load().to_f64();
        }
        invert_complex(dim, &mut a, &mut a_inv)
            .map_err(|_| MultigridError::SingularCoarseDiagonal { coarse_site: site })?;
        for (o, x) in inv[block].iter_mut().zip(&a_inv) {
            *o = T::store(Number::from_f64(*x));
        }
    }
    Ok(inv)
}

/// Counts a pass of a coarse operator (`meter`), as on the device: on `sites` sites, `matrices`
/// dim × dim complex matrices a site (8 dim² flops each on a vector, read once), `read` vectors
/// read and one written for every vector.
fn count<T: Storage>(dim: usize, sites: usize, vectors: usize, matrices: usize, read: usize) {
    let (d, v, m, size) = (
        dim as f64,
        vectors as f64,
        matrices as f64,
        std::mem::size_of::<T>(),
    );
    let flops = 8.0 * d * d * m * sites as f64 * v;
    let reals = (2.0 * d * d * m + 2.0 * d * (read as f64 + 1.0) * v) * sites as f64;
    crate::meter::add(crate::meter::Work::Coarse, size, flops, reals * size as f64);
}

impl<T: Storage> CoarseOp<T> {
    /// Build `P† D P`, a few columns at a time as the vectors of the fields: P of the coarse
    /// unit vectors of one component on every coarse site at once, and of that
    ///
    /// - each of the eight hops of `HopTerms`, for the links: P† of it where it comes from
    ///   another block (the face of the block it arrives on) times the coefficient of the hops.
    /// - D of all of φ: P† of it less the eight links is the block within the coarse site.
    pub fn build<F, S: Storage>(op: &F, work: &mut F::Work, basis: &Basis<T, S>) -> Self
    where
        F: HopTerms<Field<T, Spinor>>,
    {
        Self::build_with(op, work, basis, None, false)
            .expect("nothing is inverted without diagonal preconditioning")
    }

    /// `build` with the two options of the domain-wall multigrid (the design notes, §7.6.2, after
    /// `AFopr_Domainwall_coarse::generate_coarse_op` of the CUDA version): `right`, a factor R
    /// on the right (P† D R P), and `precondition_diagonal`, the operator A⁻¹ D_c with A its
    /// diagonal blocks. With R the adjoint P† R† D† P is not Γ5 D_c Γ5, so `mult_dag` panics, as
    /// for a probed operator.
    pub fn build_with<F, S: Storage>(
        op: &F,
        work: &mut F::Work,
        basis: &Basis<T, S>,
        mut right: Option<&mut dyn LinearFn<Field<T, Spinor>>>,
        precondition_diagonal: bool,
    ) -> Result<Self, MultigridError>
    where
        F: HopTerms<Field<T, Spinor>>,
    {
        let agg = basis.aggregation();
        let lat = agg.coarse_lattice().clone();
        let dim = basis.coarse_dim();
        let n_coarse = lat.num_sites();
        let matrix = 2 * dim * dim;
        let mut diag = vec![T::default(); n_coarse * matrix];
        let mut links = vec![T::default(); 2 * NDim * n_coarse * matrix];
        let one = T::store(T::Compute::ONE);
        let adjoint_from_gamma5 = right.is_none();

        // As many columns at a time as keep five fine fields (two here, the rest in the
        // operator) within about a GB, eight at most (P is read once for all of them).
        let reals = basis.fine_field(1).as_slice().len();
        let batch = ((1usize << 30) / (5 * reals * size_of::<T>())).clamp(1, 8.min(dim));
        // Write the columns `first`, `first + 1`, ... of every site's matrix from the vectors
        // of a coarse field.
        let store_columns = |target: &mut [T], first: usize, values: &Field<T, Coarse>| {
            for site in 0..n_coarse {
                for (v, part) in values.site(0, site).chunks_exact(2 * dim).enumerate() {
                    for row in 0..dim {
                        let at = site * matrix + 2 * (dim * row + first + v);
                        target[at] = part[2 * row];
                        target[at + 1] = part[2 * row + 1];
                    }
                }
            }
        };

        for first in (0..dim).step_by(batch) {
            let nv = batch.min(dim - first);
            let mut unit = basis.coarse_field(nv);
            for site in 0..n_coarse {
                for (v, part) in unit.site_mut(0, site).chunks_exact_mut(2 * dim).enumerate() {
                    part[2 * (first + v)] = one;
                }
            }
            let mut phi = basis.fine_field(nv);
            basis.prolong(&mut phi, &unit);
            if let Some(r) = right.as_mut() {
                let mut phi_right = phi.zeros_like();
                r.mult(&mut phi_right, &phi);
                phi = phi_right;
            }
            let mut out = phi.zeros_like();
            let mut inside = unit.zeros_like();

            op.mult(work, &mut out, &phi, Variant::D);
            basis.restrict(&mut inside, &out);
            // P† of each hop where it comes from another block, in the order of DIRECTIONS
            // whatever order `each_hop` takes them in.
            let mut neighbors: Vec<Field<T, Coarse>> =
                (0..2 * NDim).map(|_| unit.zeros_like()).collect();
            let coefficient = vec![op.hop_coefficient(); nv];
            let faces = |mu: usize, dir: Direction, x: usize| agg.crosses(x, mu, dir);
            op.each_hop(work, &mut out, &phi, &faces, &mut |mu, dir, hop| {
                let d = DIRECTIONS
                    .iter()
                    .position(|&neighbor| neighbor == (mu, dir))
                    .expect("one of the eight hops");
                basis.restrict_where(&mut neighbors[d], hop, |x| agg.crosses(x, mu, dir));
                neighbors[d].scale(&coefficient);
            });
            for (d, restricted) in neighbors.iter().enumerate() {
                let range = d * n_coarse * matrix..(d + 1) * n_coarse * matrix;
                store_columns(&mut links[range], first, restricted);
                inside.axpy(&vec![C64::new(-1.0, 0.0); nv], restricted);
            }
            store_columns(&mut diag, first, &inside);
        }

        let diag_inv = if precondition_diagonal {
            Some(invert_blocks(&diag, dim, n_coarse)?)
        } else {
            None
        };

        Ok(Self {
            stencil: Stencil::nearest(&lat, [Boundary::Periodic; NDim]),
            lat,
            dim,
            diag,
            links,
            diag_inv,
            scratch: None,
            adjoint_from_gamma5,
            exchange: Mutex::new(None),
            neighbor_copy_links: OnceLock::new(),
            even_odd: None,
        })
    }

    /// The adjoint from Γ5 again, for P† A R P with A R Γ5-Hermitian (D B5⁻¹), which
    /// `build_with` with R cannot know.
    pub(crate) fn with_gamma5_adjoint(mut self) -> Self {
        self.adjoint_from_gamma5 = true;
        self
    }

    /// The operator from its blocks and links as `blocks` gives them, made elsewhere (on a
    /// device), for a fine operator with `D† = γ5 D γ5`.
    pub fn from_parts(lat: &Arc<Lattice>, dim: usize, diag: Vec<T>, links: Vec<T>) -> Self {
        let matrix = 2 * dim * dim;
        assert_eq!(diag.len(), lat.num_sites() * matrix);
        assert_eq!(links.len(), 2 * NDim * lat.num_sites() * matrix);
        Self {
            stencil: Stencil::nearest(lat, [Boundary::Periodic; NDim]),
            lat: lat.clone(),
            dim,
            diag,
            links,
            diag_inv: None,
            scratch: None,
            adjoint_from_gamma5: true,
            exchange: Mutex::new(None),
            neighbor_copy_links: OnceLock::new(),
            even_odd: None,
        }
    }

    /// The coarse operator `R A P` of any map A on the fine lattice, cut down to the couplings of a
    /// coarse site with itself and its eight neighbors.
    ///
    /// The adjoint of such an operator is not available (`mult_dag` panics): it does not
    /// follow from Γ5 as it does for `build`.
    pub fn probe<S: Storage, R: Storage>(
        a: &mut dyn LinearFn<Field<T, Spinor>>,
        basis: &Basis<T, S>,
        restriction: &Basis<T, R>,
        precondition_diagonal: bool,
    ) -> Result<Self, MultigridError> {
        assert_eq!(basis.coarse_dim(), restriction.coarse_dim());
        let agg = basis.aggregation();
        let lat = agg.coarse_lattice().clone();
        assert_eq!(
            lat.grid, [1; NDim],
            "probing a coarse operator on more than one process is not implemented"
        );
        let stencil = Stencil::nearest(&lat, [Boundary::Periodic; NDim]);
        let dim = basis.coarse_dim();
        let n_coarse = lat.num_sites();
        let matrix = 2 * dim * dim;
        let mut diag = vec![T::default(); n_coarse * matrix];
        let mut links = vec![T::default(); 2 * NDim * n_coarse * matrix];
        let one = T::store(T::Compute::ONE);
        // Sources of one color are `colors[mu]` apart in direction mu: three, or a
        // divisor of the extent above that, or the whole extent when it is small.
        let colors = lat.local.map(|l| {
            if l <= 4 {
                l
            } else {
                (3..=l).find(|k| l.is_multiple_of(*k)).unwrap_or(l)
            }
        });

        let mut unit = basis.coarse_field(1);
        let mut restricted = basis.coarse_field(1);
        let mut phi = basis.fine_field(1);
        let mut a_phi = basis.fine_field(1);
        let column_of = |target: &mut [T], site: usize, column: usize, values: &[T]| {
            for row in 0..dim {
                let at = site * matrix + 2 * (dim * row + column);
                target[at] = values[2 * row];
                target[at + 1] = values[2 * row + 1];
            }
        };

        for color in 0..colors.iter().product::<usize>() {
            let mut rest = color;
            let want = colors.map(|k| {
                let c = rest % k;
                rest /= k;
                c
            });
            let sources: Vec<usize> = (0..n_coarse)
                .filter(|site| {
                    let x = lat.coords(*site);
                    (0..NDim).all(|mu| x[mu] % colors[mu] == want[mu])
                })
                .collect();
            for column in 0..dim {
                unit.as_mut_slice().fill(T::default());
                for site in &sources {
                    unit.site_mut(0, *site)[2 * column] = one;
                }
                basis.prolong(&mut phi, &unit);
                a.mult(&mut a_phi, &phi);
                restriction.restrict(&mut restricted, &a_phi);
                for source in &sources {
                    column_of(&mut diag, *source, column, restricted.site(0, *source));
                    for (d, (mu, dir)) in DIRECTIONS.into_iter().enumerate() {
                        // The link in direction `dir` at X multiplies the field at X + dir, so the
                        // source is X + dir.
                        let extent = lat.local[mu];
                        if extent == 1 || (extent == 2 && dir == Direction::Backward) {
                            continue;
                        }
                        let back = match dir {
                            Direction::Forward => Direction::Backward,
                            Direction::Backward => Direction::Forward,
                        };
                        let Source::Local { site: x, .. } = stencil.source(*source, mu, back)
                        else {
                            unreachable!("probing is on one process");
                        };
                        let range = d * n_coarse * matrix..(d + 1) * n_coarse * matrix;
                        column_of(&mut links[range], x, column, restricted.site(0, x));
                    }
                }
            }
        }

        let diag_inv = if precondition_diagonal {
            Some(invert_blocks(&diag, dim, n_coarse)?)
        } else {
            None
        };
        Ok(Self {
            stencil,
            lat,
            dim,
            diag,
            links,
            diag_inv,
            scratch: None,
            adjoint_from_gamma5: false,
            exchange: Mutex::new(None),
            neighbor_copy_links: OnceLock::new(),
            even_odd: None,
        })
    }

    /// Whether the operator is A^{-1} D_c rather than D_c.
    pub fn is_diagonal_preconditioned(&self) -> bool {
        self.diag_inv.is_some()
    }

    /// `out = A^{-1} inp` with A the diagonal block at every coarse site. Only for an
    /// operator built with `precondition_diagonal`.
    pub fn apply_diagonal_inverse(&self, out: &mut Field<T, Coarse>, inp: &Field<T, Coarse>) {
        let inv = self
            .diag_inv
            .as_ref()
            .expect("the coarse operator was built without diagonal preconditioning");
        let (dim, matrix) = (self.dim, 2 * self.dim * self.dim);
        let site_len = inp.site_len();
        for_sites(out.slab_mut(0), site_len, |x, out| {
            let v = inp.site(0, x);
            let mut input = BlockInput::new(v.len() / 2);
            input.set(|j| (v[2 * j].load(), v[2 * j + 1].load()));
            let mut acc = vec![T::Compute::ZERO; v.len()];
            add_block::<T>(dim, &inv[x * matrix..(x + 1) * matrix], &input, &mut acc);
            for (o, a) in out.iter_mut().zip(&acc) {
                *o = T::store(*a);
            }
        });
    }

    /// Γ5 on the coarse lattice: +1 on the first half of the components, -1 on the second.
    pub fn gamma5(&self, v: &mut Field<T, Coarse>) {
        let dim = self.dim;
        let site_len = v.site_len();
        for_sites(v.slab_mut(0), site_len, |_, s| {
            for chunk in s.chunks_exact_mut(2 * dim) {
                for r in &mut chunk[dim..] {
                    *r = T::store(-r.load());
                }
            }
        });
    }

    fn scratch_like(&mut self, like: &Field<T, Coarse>) -> Field<T, Coarse> {
        match self.scratch.take() {
            Some(s) if s.same_shape(like) => s,
            _ => like.zeros_like(),
        }
    }

    pub fn lattice(&self) -> &Arc<Lattice> {
        &self.lat
    }

    /// The neighbors of `inp` on other processes, by the face they arrive on, `site_len`
    /// reals each in the order of `Source::Buffer`; empty on one process.
    fn exchanged_faces(&self, inp: &Field<T, Coarse>) -> [Vec<T>; FACES] {
        if !self.stencil.has_buffers() {
            return Default::default();
        }
        let site_len = inp.site_len();
        let mut slot = self.exchange.lock().unwrap_or_else(|e| e.into_inner());
        if slot.as_ref().is_none_or(|(len, _)| *len != site_len) {
            let spec = self.stencil.exchange_spec(site_len);
            *slot = Some((site_len, T::comm_buffers(&*self.lat.comm, &spec)));
        }
        let ex = &mut slot.as_mut().expect("just set").1;
        for (face, (mu, dir)) in DIRECTIONS.into_iter().enumerate() {
            let buffer = ex.send_buffer(face);
            for (k, s) in self.stencil.send_sites(mu, dir).iter().enumerate() {
                buffer[k * site_len..(k + 1) * site_len].copy_from_slice(inp.site(0, *s as usize));
            }
        }
        ex.start();
        ex.wait();
        core::array::from_fn(|face| ex.recv_buffer(face).to_vec())
    }

    /// The links of the neighbors on other processes that `mult_adjoint` needs: for the
    /// hop from X to Y = X + dir, B_-dir(Y). Every process sends, through each face, the
    /// links in the direction of that face of the sites on it.
    fn exchange_links(&self) -> [Vec<T>; FACES] {
        if !self.stencil.has_buffers() {
            return Default::default();
        }
        let (matrix, n_coarse) = (2 * self.dim * self.dim, self.lat.num_sites());
        let mut ex = T::comm_buffers(&*self.lat.comm, &self.stencil.exchange_spec(matrix));
        for (face, (mu, dir)) in DIRECTIONS.into_iter().enumerate() {
            let buffer = ex.send_buffer(face);
            for (k, s) in self.stencil.send_sites(mu, dir).iter().enumerate() {
                let at = (face * n_coarse + *s as usize) * matrix;
                buffer[k * matrix..(k + 1) * matrix].copy_from_slice(&self.links[at..at + matrix]);
            }
        }
        ex.start();
        ex.wait();
        core::array::from_fn(|face| ex.recv_buffer(face).to_vec())
    }

    /// The same operator stored as `U`, for example single precision: the coarse operator
    /// is limited by memory bandwidth, so half the bytes is nearly twice the speed.
    pub fn to_storage<U: Storage>(&self) -> CoarseOp<U> {
        let convert = |v: &[T]| -> Vec<U> {
            v.iter()
                .map(|x| U::store(Number::from_f64(x.load().to_f64())))
                .collect()
        };
        CoarseOp {
            stencil: Stencil::nearest(&self.lat, [Boundary::Periodic; NDim]),
            lat: self.lat.clone(),
            dim: self.dim,
            diag: convert(&self.diag),
            links: convert(&self.links),
            diag_inv: self.diag_inv.as_deref().map(convert),
            scratch: None,
            adjoint_from_gamma5: self.adjoint_from_gamma5,
            exchange: Mutex::new(None),
            neighbor_copy_links: OnceLock::new(),
            even_odd: self.even_odd.as_ref().map(|eo| EvenOdd {
                odd: eo.odd.clone(),
                inverse: convert(&eo.inverse),
            }),
        }
    }

    /// `out = D_c† inp` exactly, the conjugate transpose of the stored matrix: `(D_c† ψ)(X) = A(X)†
    /// ψ(X) + Σ_dir B_-dir(X + dir)† ψ(X + dir)`. For a Galerkin operator this is P† D† P, whether
    /// or not D† = γ5 D γ5 (`mult_dag` assumes it: for Möbius domain-wall fermions with c ≠ 0 it
    /// holds only approximately). Not for an operator preconditioned by its diagonal blocks.
    pub fn mult_adjoint(&self, out: &mut Field<T, Coarse>, inp: &Field<T, Coarse>) {
        assert!(
            self.diag_inv.is_none(),
            "the exact adjoint of a diagonally preconditioned coarse operator"
        );
        let (dim, matrix) = (self.dim, 2 * self.dim * self.dim);
        let n_coarse = self.lat.num_sites();
        let site_len = inp.site_len();
        let neighbor_copies = self.exchanged_faces(inp);
        let neighbor_copy_links = self
            .neighbor_copy_links
            .get_or_init(|| self.exchange_links());
        for_sites(out.slab_mut(0), site_len, |x, out| {
            out.fill(T::default());
            // (the block applied as its conjugate transpose, the field it multiplies)
            let mut terms: [(&[T], &[T]); 2 * NDim + 1] =
                [(&self.diag[x * matrix..(x + 1) * matrix], inp.site(0, x)); 2 * NDim + 1];
            for (d, (mu, dir)) in DIRECTIONS.into_iter().enumerate() {
                let back = (d + NDim) % (2 * NDim);
                terms[d + 1] = match self.stencil.source(x, mu, dir) {
                    Source::Local { site, .. } => {
                        let at = (back * n_coarse + site) * matrix;
                        (&self.links[at..at + matrix], inp.site(0, site))
                    }
                    Source::Buffer { index, .. } => (
                        &neighbor_copy_links[d][index * matrix..(index + 1) * matrix],
                        &neighbor_copies[d][index * site_len..(index + 1) * site_len],
                    ),
                    Source::Zero => unreachable!("the coarse stencil is periodic"),
                };
            }
            for (m, v) in terms {
                for (out, v) in out.chunks_exact_mut(2 * dim).zip(v.chunks_exact(2 * dim)) {
                    for row in 0..dim {
                        // (M†)_{row, col} = conj(M_{col, row})
                        let mut s = Cplx::<T::Compute>::ZERO;
                        for col in 0..dim {
                            let k = 2 * (dim * col + row);
                            s += Cplx::new(m[k].load(), -m[k + 1].load())
                                * Cplx::new(v[2 * col].load(), v[2 * col + 1].load());
                        }
                        out[2 * row] = T::store(out[2 * row].load() + s.re);
                        out[2 * row + 1] = T::store(out[2 * row + 1].load() + s.im);
                    }
                }
            }
        });
    }

    /// The exact adjoint D_c† as an operator of its own, the conjugate transposes of the blocks
    /// of `mult_adjoint`: A(X)† and, for the hop from X to X + dir, B_-dir(X + dir)† (from
    /// another process where X + dir is there). Its hops join the same sites, so it has the
    /// even-odd form where D_c has it (`prepare_even_odd`), and the inverses of its blocks are
    /// (A(X)⁻¹)†. Not for an operator preconditioned by its diagonal blocks.
    pub fn adjoint(&self) -> Self {
        assert!(
            self.diag_inv.is_none(),
            "the exact adjoint of a diagonally preconditioned coarse operator"
        );
        let (dim, matrix) = (self.dim, 2 * self.dim * self.dim);
        let n_coarse = self.lat.num_sites();
        // (M†)_{row, col} = conj(M_{col, row})
        let dagger = |m: &[T], out: &mut [T]| {
            for row in 0..dim {
                for col in 0..dim {
                    let k = 2 * (dim * col + row);
                    out[2 * (dim * row + col)] = m[k];
                    out[2 * (dim * row + col) + 1] = T::store(T::Compute::ZERO - m[k + 1].load());
                }
            }
        };
        let mut diag = vec![T::default(); self.diag.len()];
        for x in 0..n_coarse {
            let at = x * matrix..(x + 1) * matrix;
            dagger(&self.diag[at.clone()], &mut diag[at]);
        }
        let neighbor_copy_links = self.exchange_links();
        let mut links = vec![T::default(); self.links.len()];
        for (d, (mu, dir)) in DIRECTIONS.into_iter().enumerate() {
            let back = (d + NDim) % (2 * NDim);
            for x in 0..n_coarse {
                let from = match self.stencil.source(x, mu, dir) {
                    Source::Local { site, .. } => {
                        let at = (back * n_coarse + site) * matrix;
                        &self.links[at..at + matrix]
                    }
                    Source::Buffer { index, .. } => {
                        &neighbor_copy_links[d][index * matrix..(index + 1) * matrix]
                    }
                    Source::Zero => unreachable!("the coarse stencil is periodic"),
                };
                let at = (d * n_coarse + x) * matrix;
                dagger(from, &mut links[at..at + matrix]);
            }
        }
        Self {
            stencil: Stencil::nearest(&self.lat, [Boundary::Periodic; NDim]),
            lat: self.lat.clone(),
            dim,
            diag,
            links,
            diag_inv: None,
            scratch: None,
            adjoint_from_gamma5: self.adjoint_from_gamma5,
            exchange: Mutex::new(None),
            neighbor_copy_links: OnceLock::new(),
            even_odd: None,
        }
    }

    /// The diagonal block of D_c at coarse site `x` (of the operator as built, before any
    /// diagonal preconditioning), row-major `dim × dim`.
    pub(crate) fn diagonal_block(&self, x: usize) -> Vec<C64> {
        let matrix = 2 * self.dim * self.dim;
        self.diag[x * matrix..(x + 1) * matrix]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|z| C64::new(z[0].load().to_f64(), z[1].load().to_f64()))
            .collect()
    }

    /// Complex numbers per coarse site.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Make the even-odd form available (see the type): the parity of the coarse sites and
    /// the inverses of the diagonal blocks. `false`, and nothing done, where it does not
    /// exist: a coarse lattice with an odd extent (its hops then join sites of the same
    /// parity across the boundary), or an operator preconditioned by its diagonal blocks.
    pub fn prepare_even_odd(&mut self) -> Result<bool, MultigridError> {
        if self.diag_inv.is_some() || self.lat.global.iter().any(|l| l % 2 != 0) {
            return Ok(false);
        }
        let n_coarse = self.lat.num_sites();
        let odd = (0..n_coarse)
            .map(|x| self.lat.global_coords(x).iter().sum::<usize>() % 2 == 1)
            .collect();
        let inverse = invert_blocks(&self.diag, self.dim, n_coarse)?;
        self.even_odd = Some(EvenOdd { odd, inverse });
        Ok(true)
    }

    /// The operator as it is stored: the diagonal blocks `[site][row][column]` and the links
    /// `[direction][site][row][column]`, complex numbers as (re, im).
    pub fn blocks(&self) -> (&[T], &[T]) {
        (&self.diag, &self.links)
    }

    /// The sites the eight hops of site `x` come from, in the order of the links; on one
    /// process.
    pub fn neighbor_sites(&self, x: usize) -> [usize; 2 * NDim] {
        DIRECTIONS.map(|(mu, dir)| match self.stencil.source(x, mu, dir) {
            Source::Local { site, .. } => site,
            _ => panic!("a coarse lattice on one process"),
        })
    }

    /// Whether `prepare_even_odd` has made the even-odd form available.
    pub fn has_even_odd(&self) -> bool {
        self.even_odd.is_some()
    }

    /// One pass of the even-odd form, over the coarse sites of one parity (the others are
    /// set to zero):
    ///
    ///   out(X) = [A(X)⁻¹] ( base(X) + A(X) d(X) ± Σ_dir B_dir(X) h(X + dir) ),
    ///
    /// every part optional: `diag_of` is d, `hops_of` is h and whether its sum is
    /// subtracted, `inverse` the factor in front.
    fn pass(
        &self,
        out: &mut Field<T, Coarse>,
        odd: bool,
        base: Option<&Field<T, Coarse>>,
        diag_of: Option<&Field<T, Coarse>>,
        hops_of: Option<(&Field<T, Coarse>, bool)>,
        inverse: bool,
    ) {
        let eo = self
            .even_odd
            .as_ref()
            .expect("prepare_even_odd comes first");
        let (dim, matrix) = (self.dim, 2 * self.dim * self.dim);
        let n_coarse = self.lat.num_sites();
        let matrices = usize::from(diag_of.is_some()) + usize::from(inverse);
        let matrices = matrices + if hops_of.is_some() { 8 } else { 0 };
        let read = usize::from(base.is_some()) + usize::from(diag_of.is_some());
        let read = read + if hops_of.is_some() { 8 } else { 0 };
        count::<T>(self.dim, n_coarse / 2, out.num_vectors(), matrices, read);
        let site_len = out.site_len();
        let neighbor_copies = hops_of.map(|(h, _)| self.exchanged_faces(h));
        for_sites(out.slab_mut(0), site_len, |x, out| {
            if eo.odd[x] != odd {
                out.fill(T::default());
                return;
            }
            let n = out.len() / 2;
            let zero = T::Compute::ZERO;
            let mut acc = vec![zero; 2 * n];
            let mut input = BlockInput::new(n);
            let mut add = |m: &[T], v: &[T], minus: bool| {
                input.set(|j| {
                    let (re, im) = (v[2 * j].load(), v[2 * j + 1].load());
                    if minus {
                        (-re, -im)
                    } else {
                        (re, im)
                    }
                });
                add_block::<T>(dim, m, &input, &mut acc);
            };
            if let Some(d) = diag_of {
                add(
                    &self.diag[x * matrix..(x + 1) * matrix],
                    d.site(0, x),
                    false,
                );
            }
            if let (Some((h, minus)), Some(neighbor_copies)) = (hops_of, neighbor_copies.as_ref()) {
                for (d, (mu, dir)) in DIRECTIONS.into_iter().enumerate() {
                    let v = match self.stencil.source(x, mu, dir) {
                        Source::Local { site, .. } => h.site(0, site),
                        Source::Buffer { index, .. } => {
                            &neighbor_copies[d][index * site_len..(index + 1) * site_len]
                        }
                        Source::Zero => unreachable!("the coarse stencil is periodic"),
                    };
                    let at = (d * n_coarse + x) * matrix;
                    add(&self.links[at..at + matrix], v, minus);
                }
            }
            if let Some(b) = base {
                for (a, b) in acc.iter_mut().zip(b.site(0, x)) {
                    *a += b.load();
                }
            }
            if inverse {
                input.set(|j| (acc[2 * j], acc[2 * j + 1]));
                acc.fill(zero);
                let m = &eo.inverse[x * matrix..(x + 1) * matrix];
                add_block::<T>(dim, m, &input, &mut acc);
            }
            for (o, a) in out.iter_mut().zip(&acc) {
                *o = T::store(*a);
            }
        });
    }

    /// `out = S inp`, the Schur complement on the even coarse sites (see the type); `inp` is
    /// zero on the odd sites and so is `out`. `odd` is scratch.
    pub fn schur(
        &self,
        out: &mut Field<T, Coarse>,
        inp: &Field<T, Coarse>,
        odd: &mut Field<T, Coarse>,
    ) {
        fit(odd, inp);
        self.pass(odd, true, None, None, Some((inp, false)), true);
        self.pass(out, false, None, Some(inp), Some((odd, true)), false);
    }

    /// The right-hand side of the Schur system for `D_c c = g`: `out = g_e − B_eo A_oo⁻¹ g_o`.
    pub fn schur_source(
        &self,
        out: &mut Field<T, Coarse>,
        g: &Field<T, Coarse>,
        odd: &mut Field<T, Coarse>,
    ) {
        fit(odd, g);
        self.pass(odd, true, Some(g), None, None, true);
        self.pass(out, false, Some(g), None, Some((odd, true)), false);
    }

    /// The solution of `D_c c = g` on all sites from that of the Schur system: `c` holds c_e
    /// (zero on the odd sites) and gets `c_o = A_oo⁻¹ (g_o − B_oe c_e)` added.
    pub fn schur_solution(
        &self,
        c: &mut Field<T, Coarse>,
        g: &Field<T, Coarse>,
        odd: &mut Field<T, Coarse>,
    ) {
        fit(odd, g);
        self.pass(odd, true, Some(g), None, Some((c, true)), true);
        c.axpy(&vec![C64::new(1.0, 0.0); c.num_vectors()], odd);
    }

    /// `out = inp` on the even sites, zero on the odd ones.
    pub(crate) fn even_part(&self, out: &mut Field<T, Coarse>, inp: &Field<T, Coarse>) {
        self.pass(out, false, Some(inp), None, None, false);
    }

    /// `out = A_ee⁻¹ inp` on the even sites, zero on the odd ones: the block-Jacobi
    /// preconditioner of the Schur complement.
    pub fn even_block_inverse(&self, out: &mut Field<T, Coarse>, inp: &Field<T, Coarse>) {
        self.pass(out, false, Some(inp), None, None, true);
    }

    /// `out = D_c inp`, or `Γ5 D_c Γ5 inp` when `gamma5` is set, where Γ5 is +1 on the first
    /// half of the components (positive chirality) and -1 on the second.
    fn apply(&self, out: &mut Field<T, Coarse>, inp: &Field<T, Coarse>, gamma5: bool) {
        let (dim, matrix) = (self.dim, 2 * self.dim * self.dim);
        assert!(out.num_sites() == self.lat.num_sites() && inp.num_sites() == self.lat.num_sites());
        assert_eq!(inp.internal_dof(), 2 * dim);
        assert_eq!(out.as_slice().len(), inp.as_slice().len());
        let n_coarse = self.lat.num_sites();
        count::<T>(dim, n_coarse, inp.num_vectors(), 9, 9);
        let site_len = inp.site_len();
        let half = dim / 2;

        let neighbor_copies = self.exchanged_faces(inp);

        for_sites(out.slab_mut(0), site_len, |x, out| {
            // (matrix, the field it multiplies)
            let mut terms: [(&[T], &[T]); 2 * NDim + 1] =
                [(&self.diag[x * matrix..(x + 1) * matrix], inp.site(0, x)); 2 * NDim + 1];
            for (d, (mu, dir)) in DIRECTIONS.into_iter().enumerate() {
                let at = (d * n_coarse + x) * matrix;
                let v = match self.stencil.source(x, mu, dir) {
                    Source::Local { site, .. } => inp.site(0, site),
                    Source::Buffer { index, .. } => {
                        &neighbor_copies[d][index * site_len..(index + 1) * site_len]
                    }
                    Source::Zero => unreachable!("the coarse stencil is periodic"),
                };
                terms[d + 1] = (&self.links[at..at + matrix], v);
            }

            // The sums of the nine terms for every vector, in the compute type; the inputs are
            // loaded once per term with Γ5 already applied.
            let n = out.len() / 2;
            let mut acc = vec![T::Compute::ZERO; 2 * n];
            let mut input = BlockInput::new(n);
            let negate = |j: usize| gamma5 && j % dim >= half;
            for (m, v) in terms {
                input.set(|j| {
                    let (re, im) = (v[2 * j].load(), v[2 * j + 1].load());
                    if negate(j) {
                        (-re, -im)
                    } else {
                        (re, im)
                    }
                });
                add_block::<T>(dim, m, &input, &mut acc);
            }
            for (j, (o, a)) in out
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(acc.as_chunks::<2>().0)
                .enumerate()
            {
                *o = a.map(|x| T::store(if negate(j) { -x } else { x }));
            }
        });
    }
}

impl<T: Storage> LinearFn<Field<T, Coarse>> for CoarseOp<T> {
    fn mult(&mut self, out: &mut Field<T, Coarse>, inp: &Field<T, Coarse>) {
        if self.diag_inv.is_none() {
            self.apply(out, inp, false);
            return;
        }
        let mut t = self.scratch_like(inp);
        self.apply(&mut t, inp, false);
        self.apply_diagonal_inverse(out, &t);
        self.scratch = Some(t);
    }
}

/// The prolongation commutes with γ5, so `D_c† = Γ5 D_c Γ5` whenever the fine operator
/// satisfies `D† = γ5 D γ5`.
impl<T: Storage> LinearOp<Field<T, Coarse>> for CoarseOp<T> {
    fn mult_dag(&mut self, out: &mut Field<T, Coarse>, inp: &Field<T, Coarse>) {
        assert!(
            self.adjoint_from_gamma5,
            "the adjoint of a probed coarse operator, or of one with a right factor, is not implemented"
        );
        if self.diag_inv.is_none() {
            self.apply(out, inp, true);
            return;
        }
        // The diagonal block inherits γ5-hermiticity, A^† = Γ5 A Γ5, so
        // (A^{-1} D_c)^† = Γ5 D_c Γ5 (Γ5 A^{-1} Γ5).
        let mut t = self.scratch_like(inp);
        t.copy_from(inp);
        self.gamma5(&mut t);
        self.apply_diagonal_inverse(out, &t);
        self.gamma5(out);
        t.copy_from(out);
        self.apply(out, &t, true);
        self.scratch = Some(t);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `add_block` against the complex product written out, for sizes that fill the registers and
    /// sizes that leave a rest, on two vectors.
    fn check<T: Storage>(dim: usize, tolerance: f64) {
        let number = |k: usize| T::Compute::from_f64(((k * 37 + 11) % 101) as f64 / 50.0 - 1.0);
        let m: Vec<T> = (0..2 * dim * dim).map(|k| T::store(number(k))).collect();
        let x: Vec<T::Compute> = (0..4 * dim).map(|k| number(3 * k + 5)).collect();
        let mut input = BlockInput::new(2 * dim);
        input.set(|j| (x[2 * j], x[2 * j + 1]));
        let mut acc = vec![T::Compute::ONE; 4 * dim];
        add_block::<T>(dim, &m, &input, &mut acc);
        let c64 = |re: T::Compute, im: T::Compute| C64::new(re.to_f64(), im.to_f64());
        for vector in 0..2 {
            for row in 0..dim {
                let mut want = C64::new(1.0, 1.0);
                for col in 0..dim {
                    let (k, j) = (2 * (dim * row + col), 2 * (vector * dim + col));
                    want += c64(m[k].load(), m[k + 1].load()) * c64(x[j], x[j + 1]);
                }
                let at = 2 * (vector * dim + row);
                let got = c64(acc[at], acc[at + 1]);
                assert!(
                    (got - want).norm_sqr().sqrt() < tolerance * dim as f64,
                    "dim {dim}, vector {vector}, row {row}"
                );
            }
        }
    }

    #[test]
    fn a_block_times_vectors_is_the_complex_product() {
        for dim in [1, 3, 4, 8, 10, 13, 20, 64] {
            check::<f64>(dim, 1e-14);
            check::<f32>(dim, 1e-6);
        }
    }
}

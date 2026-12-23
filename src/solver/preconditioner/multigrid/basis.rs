use super::coarse::two_dots;
use super::{Aggregation, MultigridError};
use crate::kernel::{
    Cplx, Gamma, NColor, NColorSpinorReals, NHalfColorSpinorReals, NSpin, Number, Real,
};
use crate::{
    for_sites, Coarse, EvenOddIndex, Field, Half, Sites, Spinor, Storage, Vector, C64, F16,
};
use std::marker::PhantomData;
use std::sync::Arc;

/// The prolongation P between a coarse lattice and the fine one, and the restriction P†.
pub struct Basis<T: Storage, S: Storage = T> {
    agg: Arc<Aggregation>,
    n: usize,
    /// Reals of one vector at one site: `24 * ls`.
    reals: usize,
    /// Reals kept of one chirality part at one site: `reals`, or `reals / 2` when folded.
    kept: usize,
    fold: Option<Gamma>,
    /// `[fine site][vector][chirality][kept]`, orthonormal over every aggregate.
    data: Vec<S>,
    fields: PhantomData<T>,
    /// P_v, the basis of the Pauli-Villars factor, when the basis is split; this one is then
    /// P_q. The Pauli-Villars step of the correction restricts and prolongs with it
    /// (`Transfer::restrict_pv`, `prolong_pv`).
    pub(crate) pv: Option<Box<Basis<T, S>>>,
}

/// Γ5 = R ⊗ g for fields with a fifth dimension of even extent: R reverses it, s → Ls − 1 − s, and
/// g is a spin matrix with g² = 1 (γ5 of the representation), the color untouched.
#[derive(Clone, Copy, Debug)]
pub struct Reflection(pub Gamma);

/// What P† multiplies at one fine site, in the two forms that make a complex product real sums:
/// with b = (re, im) of each element of P as it is stored,
///
///   Re Σ b* f = Σ (b_re, b_im) · (f_re, f_im),    Im Σ b* f = Σ (b_re, b_im) · (f_im, −f_re).
///
/// Folded, one for either chirality; unfolded, the first serves both.
struct RestrictInput<C> {
    for_re: [Vec<C>; 2],
    for_im: [Vec<C>; 2],
}

impl<C: Real> RestrictInput<C> {
    fn new(reals: usize) -> Self {
        let zeros = || [vec![C::ZERO; reals], vec![C::ZERO; reals]];
        Self {
            for_re: zeros(),
            for_im: zeros(),
        }
    }

    #[inline(always)]
    fn set(&mut self, form: usize, k: usize, f: Cplx<C>) {
        self.for_re[form][2 * k] = f.re;
        self.for_re[form][2 * k + 1] = f.im;
        self.for_im[form][2 * k] = f.im;
        self.for_im[form][2 * k + 1] = -f.re;
    }
}

/// `out = g inp` on one spinor (24 reals, the layout of [`crate::kernel::Spinor`]).
#[inline(always)]
fn spin_apply<C: Number>(g: &Gamma, inp: &[C], out: &mut [C]) {
    for a in 0..NSpin {
        for c in 0..NColor {
            let k = 2 * (c + NColor * g.col[a]);
            let z = g.val[a].times(Cplx::new(inp[k], inp[k + 1]));
            let o = 2 * (c + NColor * a);
            out[o] = z.re;
            out[o + 1] = z.im;
        }
    }
}

/// A stored value of P in the arithmetic of the fields.
#[inline(always)]
fn widen<S: Storage, T: Storage>(x: S) -> T::Compute {
    Number::from_f64(x.load().to_f64())
}

/// The largest `12 * ls` the prolongation keeps on the stack (Ls up to 64).
const MAX_HALF_REALS: usize = NHalfColorSpinorReals * 64;

/// P between fine fields on the whole lattice and coarse fields, as the multigrid of the CPU
/// takes it (`WilsonMultigrid`).
impl<T: Storage, S: Storage> super::Transfer<Field<T, Spinor>, Field<T, Coarse>> for Basis<T, S> {
    fn coarse_field(&self, vectors: usize) -> Field<T, Coarse> {
        Basis::coarse_field(self, vectors)
    }
    fn restrict(&self, coarse: &mut Field<T, Coarse>, fine: &Field<T, Spinor>) {
        Basis::restrict(self, coarse, fine);
    }
    fn prolong(&self, fine: &mut Field<T, Spinor>, coarse: &Field<T, Coarse>) {
        Basis::prolong(self, fine, coarse);
    }
}

impl<T: Storage, S: Storage> Basis<T, S> {
    /// Counts a restriction or a prolongation over `sites` fine sites (`meter`), as on the
    /// device: 96 Ls n flops a spinor and vector; P read once, the fields once a vector.
    fn count(&self, sites: usize, vectors: usize) {
        let (n, fine) = (self.num_test_vectors(), self.reals);
        let flops = 4.0 * (fine * n * sites * vectors) as f64;
        let size = std::mem::size_of::<T>();
        let p = (fine * 2 * n * sites * std::mem::size_of::<S>()) as f64;
        let fields = ((fine + 4 * n) * sites * vectors * size) as f64;
        crate::meter::add(crate::meter::Work::Transfer, size, flops, p + fields);
    }

    /// Build P from test vectors `x` (one field holding `n` vectors) and `g5x` = Γ5 x, the
    /// operator's Γ5 applied to them. Works in double precision and stores the result as
    /// `T`.
    pub fn from_vectors(
        agg: &Arc<Aggregation>,
        x: &Field<f64, Spinor>,
        g5x: &Field<f64, Spinor>,
    ) -> Result<Self, MultigridError> {
        assert!(x.outer() == 1 && x.same_shape(g5x));
        let n = x.num_vectors();
        let mut builder = BasisBuilder::<T, S>::new(agg, n);
        for i in 0..n {
            builder.add(i, &x.select(&[i]), &g5x.select(&[i]));
        }
        builder.finish()
    }

    /// The basis the Pauli-Villars coarse operator is built on: P_v when split, else this one.
    pub(crate) fn pv_basis(&self) -> &Self {
        self.pv.as_deref().unwrap_or(self)
    }

    pub fn aggregation(&self) -> &Arc<Aggregation> {
        &self.agg
    }

    /// Number of test vectors.
    pub fn num_test_vectors(&self) -> usize {
        self.n
    }

    /// Complex numbers per coarse site.
    pub fn coarse_dim(&self) -> usize {
        2 * self.n
    }

    /// A zero field on the coarse lattice holding `num_vectors` vectors.
    pub fn coarse_field(&self, num_vectors: usize) -> Field<T, Coarse> {
        Field::with_shape(
            self.agg.coarse_lattice(),
            2 * self.coarse_dim(),
            1,
            num_vectors,
            1,
        )
    }

    /// A zero field on the fine lattice of the shape the test vectors have (`ls` included),
    /// holding `num_vectors` vectors.
    pub(crate) fn fine_field(&self, num_vectors: usize) -> Field<T, Spinor> {
        Field::with_shape(
            self.agg.fine_lattice(),
            NColorSpinorReals,
            self.reals / NColorSpinorReals,
            num_vectors,
            1,
        )
    }

    /// The reals of one vector at one site of the fine fields: 24 Ls.
    #[cfg(feature = "cuda-bridge")]
    pub(crate) fn fine_reals(&self) -> usize {
        self.reals
    }

    /// The spin matrix of the reflection P is folded by, if it is.
    pub fn reflection(&self) -> Option<Gamma> {
        self.fold
    }

    /// P as it is stored: `[fine site][vector][chirality]`, the kept reals of each.
    pub fn stored(&self) -> &[S] {
        &self.data
    }

    /// Whether P keeps only half of the fifth dimension (see [`Reflection`]).
    pub fn is_folded(&self) -> bool {
        self.fold.is_some()
    }

    /// P at fine site `x` in the arithmetic of the fields, `[vector][chirality][kept]`: read
    /// and widened once for all the vectors of a field.
    #[inline(always)]
    fn widen_site(&self, x: usize, site_p: &mut Vec<T::Compute>) {
        let len = self.n * 2 * self.kept;
        let stored = &self.data[x * len..(x + 1) * len];
        use std::any::TypeId;
        if TypeId::of::<S>() == TypeId::of::<F16>()
            && TypeId::of::<T::Compute>() == TypeId::of::<f32>()
        {
            site_p.resize(len, T::Compute::ZERO);
            // SAFETY: `S` is `F16` and `T::Compute` is `f32`, checked just above; both slices
            // hold `len` values.
            let (from, to) = unsafe {
                (
                    std::slice::from_raw_parts(stored.as_ptr().cast::<F16>(), len),
                    std::slice::from_raw_parts_mut(site_p.as_mut_ptr().cast::<f32>(), len),
                )
            };
            crate::widen_halves(from, to);
            return;
        }
        site_p.clear();
        site_p.extend(
            self.data[x * len..(x + 1) * len]
                .iter()
                .map(|v| widen::<S, T>(*v)),
        );
    }

    fn check<X: Sites>(&self, coarse: &Field<T, Coarse>, fine: &Field<T, Spinor, X>) {
        assert!(
            self.reals / 2 <= MAX_HALF_REALS,
            "Ls too large for restriction and prolongation"
        );
        assert_eq!(coarse.num_sites(), self.agg.coarse_lattice().num_sites());
        assert_eq!(coarse.internal_dof(), 2 * self.coarse_dim());
        assert_eq!(coarse.ls(), 1);
        assert_eq!(coarse.num_vectors(), fine.num_vectors());
        assert_eq!(
            fine.site_len() / fine.num_vectors(),
            self.reals,
            "the fine field has another number of reals per vector than the test vectors"
        );
    }

    /// `coarse = P† fine`.
    pub fn restrict(&self, coarse: &mut Field<T, Coarse>, fine: &Field<T, Spinor>) {
        self.restrict_where(coarse, fine, |_| true);
    }

    /// `coarse = P† fine` for a field that is zero but on the fine sites x with `keep(x)`:
    /// only those are read.
    pub(crate) fn restrict_where(
        &self,
        coarse: &mut Field<T, Coarse>,
        fine: &Field<T, Spinor>,
        keep: impl Fn(usize) -> bool + Sync,
    ) {
        self.check(coarse, fine);
        assert_eq!(fine.num_sites(), self.agg.fine_lattice().num_sites());
        self.count(fine.num_sites(), fine.num_vectors());
        let (dim, reals) = (self.coarse_dim(), self.reals);
        let site_len = coarse.site_len();
        for_sites(coarse.slab_mut(0), site_len, |coarse_site, out| {
            out.fill(T::default());
            let mut input = RestrictInput::new(self.kept);
            let mut site_p = Vec::new();
            for x in self.agg.fine_sites(coarse_site) {
                let x = *x as usize;
                if !keep(x) {
                    continue;
                }
                self.widen_site(x, &mut site_p);
                for (out, f) in out
                    .chunks_exact_mut(2 * dim)
                    .zip(fine.site(0, x).chunks_exact(reals))
                {
                    self.restrict_site(&site_p, f, out, &mut input);
                }
            }
        });
    }

    /// `coarse = P† J half`, J putting a field on the sites of one parity onto the whole
    /// lattice (zero on the others): only the fine sites of that parity contribute.
    /// `index` is the even-odd decomposition of the fine lattice.
    pub fn restrict_half(
        &self,
        coarse: &mut Field<T, Coarse>,
        half: &Field<T, Spinor, Half>,
        index: &EvenOddIndex,
    ) {
        self.check(coarse, half);
        assert_eq!(half.num_sites(), index.num_half_sites());
        self.count(half.num_sites(), half.num_vectors());
        let (dim, reals, parity) = (self.coarse_dim(), self.reals, half.parity());
        let site_len = coarse.site_len();
        for_sites(coarse.slab_mut(0), site_len, |coarse_site, out| {
            out.fill(T::default());
            let mut input = RestrictInput::new(self.kept);
            let mut site_p = Vec::new();
            for x in self.agg.fine_sites(coarse_site) {
                let x = *x as usize;
                let (p, h) = index.half_site(x);
                if p != parity {
                    continue;
                }
                self.widen_site(x, &mut site_p);
                for (out, f) in out
                    .chunks_exact_mut(2 * dim)
                    .zip(half.site(0, h).chunks_exact(reals))
                {
                    self.restrict_site(&site_p, f, out, &mut input);
                }
            }
        });
    }

    /// Add P† restricted to fine site `x` of one vector `f` to `out` (that vector's part of
    /// the coarse site); `input` is scratch.
    #[inline(always)]
    fn restrict_site(
        &self,
        site_p: &[T::Compute],
        f: &[T],
        out: &mut [T],
        input: &mut RestrictInput<T::Compute>,
    ) {
        let (n, kept) = (self.n, self.kept);
        match &self.fold {
            None => {
                for (k, f) in f.as_chunks::<2>().0.iter().enumerate() {
                    input.set(0, k, Cplx::new(f[0].load(), f[1].load()));
                }
            }
            // f_s ± g f_(Ls−1−s) for s < Ls/2, one for either chirality.
            Some(g) => {
                let ls = self.reals / NColorSpinorReals;
                let mut gf = [T::Compute::ZERO; NColorSpinorReals];
                let mut far = [T::Compute::ZERO; NColorSpinorReals];
                for s_5th in 0..ls / 2 {
                    let mirror = (ls - 1 - s_5th) * NColorSpinorReals;
                    for (d, v) in far.iter_mut().zip(&f[mirror..mirror + NColorSpinorReals]) {
                        *d = v.load();
                    }
                    spin_apply(g, &far, &mut gf);
                    let near = &f[s_5th * NColorSpinorReals..(s_5th + 1) * NColorSpinorReals];
                    let pairs = near.as_chunks::<2>().0.iter().zip(gf.as_chunks::<2>().0);
                    for (k, (v, w)) in pairs.enumerate() {
                        let at = s_5th * (NColorSpinorReals / 2) + k;
                        let v = Cplx::new(v[0].load(), v[1].load());
                        let w = Cplx::new(w[0], w[1]);
                        input.set(0, at, v + w);
                        input.set(1, at, v - w);
                    }
                }
            }
        }
        for i in 0..n {
            for c in 0..2 {
                let b = &site_p[(i * 2 + c) * kept..][..kept];
                let form = if self.fold.is_some() { c } else { 0 };
                let (re, im) = two_dots(b, |b| b, &input.for_re[form], &input.for_im[form]);
                let k = 2 * (c * n + i);
                add(&mut out[k..k + 2], Cplx::new(re, im));
            }
        }
    }

    /// `fine = P coarse`.
    pub fn prolong(&self, fine: &mut Field<T, Spinor>, coarse: &Field<T, Coarse>) {
        self.check(coarse, fine);
        assert_eq!(fine.num_sites(), self.agg.fine_lattice().num_sites());
        self.count(fine.num_sites(), fine.num_vectors());
        let (dim, reals) = (self.coarse_dim(), self.reals);
        let site_len = fine.site_len();
        for_sites(fine.slab_mut(0), site_len, |x, out| {
            let coarse_site = coarse.site(0, self.agg.coarse_site(x));
            let mut site_p = Vec::new();
            self.widen_site(x, &mut site_p);
            for (out, c) in out
                .chunks_exact_mut(reals)
                .zip(coarse_site.chunks_exact(2 * dim))
            {
                self.prolong_site(&site_p, c, out);
            }
        });
    }

    /// `half = J† P coarse`, J† taking the sites of the parity of `half`. `index` is the
    /// even-odd decomposition of the fine lattice.
    pub fn prolong_half(
        &self,
        half: &mut Field<T, Spinor, Half>,
        coarse: &Field<T, Coarse>,
        index: &EvenOddIndex,
    ) {
        self.check(coarse, half);
        assert_eq!(half.num_sites(), index.num_half_sites());
        self.count(half.num_sites(), half.num_vectors());
        let (dim, reals, parity) = (self.coarse_dim(), self.reals, half.parity());
        let site_len = half.site_len();
        for_sites(half.slab_mut(0), site_len, |h, out| {
            let x = index.full_site(parity, h);
            let coarse_site = coarse.site(0, self.agg.coarse_site(x));
            let mut site_p = Vec::new();
            self.widen_site(x, &mut site_p);
            for (out, c) in out
                .chunks_exact_mut(reals)
                .zip(coarse_site.chunks_exact(2 * dim))
            {
                self.prolong_site(&site_p, c, out);
            }
        });
    }

    /// P at fine site `x` for one vector: `out` from that vector's part `c` of the coarse
    /// site.
    #[inline(always)]
    fn prolong_site(&self, site_p: &[T::Compute], c: &[T], out: &mut [T]) {
        let (n, reals) = (self.n, self.reals);
        // On the stack: this runs once per fine site and vector. Unfolded, one sum over
        // both chiralities; folded, a₊ and a₋ over half the fifth dimension.
        let mut acc_store = [Cplx::<T::Compute>::ZERO; MAX_HALF_REALS];
        let half = self.kept / 2;
        for i in 0..n {
            for ch in 0..2 {
                let k = 2 * (ch * n + i);
                let coef = Cplx::new(c[k].load(), c[k + 1].load());
                let acc = match self.fold {
                    Some(_) => &mut acc_store[ch * half..(ch + 1) * half],
                    None => &mut acc_store[..half],
                };
                let part = &site_p[(i * 2 + ch) * self.kept..][..self.kept];
                for (a, b) in acc.iter_mut().zip(part.as_chunks::<2>().0) {
                    *a += coef * Cplx::new(b[0], b[1]);
                }
            }
        }
        let store = |o: &mut [T], a: Cplx<T::Compute>| {
            o[0] = T::store(a.re);
            o[1] = T::store(a.im);
        };
        match &self.fold {
            None => {
                for (o, a) in out
                    .as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .zip(&acc_store[..half])
                {
                    store(o, *a);
                }
            }
            Some(g) => {
                let ls = reals / NColorSpinorReals;
                let (plus, minus) = acc_store[..2 * half].split_at(half);
                let per_slice = NColorSpinorReals / 2;
                for s_5th in 0..ls / 2 {
                    let mut diff = [T::Compute::ZERO; NColorSpinorReals];
                    for d in 0..per_slice {
                        let (p, m) = (plus[s_5th * per_slice + d], minus[s_5th * per_slice + d]);
                        let at = s_5th * NColorSpinorReals + 2 * d;
                        store(&mut out[at..at + 2], p + m);
                        let q = p - m;
                        diff[2 * d] = q.re;
                        diff[2 * d + 1] = q.im;
                    }
                    let mut mirrored = [T::Compute::ZERO; NColorSpinorReals];
                    spin_apply(g, &diff, &mut mirrored);
                    let at = (ls - 1 - s_5th) * NColorSpinorReals;
                    for (o, v) in out[at..at + NColorSpinorReals].iter_mut().zip(&mirrored) {
                        *o = T::store(*v);
                    }
                }
            }
        }
    }
}

/// Builds a [`Basis`] from test vectors given one at a time, so that a caller never needs all of
/// them, or all their Γ5 images, at once: the chirality parts (1 ± Γ5) v_i / 2 go straight into the
/// basis storage and are orthonormalized aggregate by aggregate in [`finish`](Self::finish).
pub struct BasisBuilder<T: Storage, S: Storage = T> {
    agg: Arc<Aggregation>,
    n: usize,
    /// Reals of one vector at one site, known from the first vector.
    reals: usize,
    /// Reals kept of a chirality part at one site (`reals`, or `reals / 2` folded).
    kept: usize,
    fold: Option<Gamma>,
    data: Vec<S>,
    added: Vec<bool>,
    fields: PhantomData<T>,
}

impl<T: Storage, S: Storage> BasisBuilder<T, S> {
    /// A builder for `n` test vectors on the aggregation `agg`.
    pub fn new(agg: &Arc<Aggregation>, n: usize) -> Self {
        Self {
            agg: agg.clone(),
            n,
            reals: 0,
            kept: 0,
            fold: None,
            data: Vec::new(),
            added: vec![false; n],
            fields: PhantomData,
        }
    }

    /// Keep only half of the fifth dimension: Γ5 is of the form of `reflection`, which
    /// [`add`](Self::add) checks on every test vector.
    pub fn folded(mut self, reflection: Reflection) -> Self {
        assert!(self.data.is_empty(), "fold before the first test vector");
        self.fold = Some(reflection.0);
        self
    }

    /// Test vector `i`: `x` holds one vector and `g5x` = Γ5 x, the operator's Γ5 applied
    /// to it.
    pub fn add<U: Storage>(&mut self, i: usize, x: &Field<U, Spinor>, g5x: &Field<U, Spinor>) {
        let fine = self.agg.fine_lattice();
        // The vector scaled to |x|² = the number of sites, which leaves P as it is (it is
        // orthonormalized aggregate by aggregate) and keeps the parts far from the smallest
        // numbers of a storage in half precision.
        let mut norm = [0.0];
        x.norm_sqr(&mut norm);
        let scale = match norm[0] > 0.0 {
            true => (fine.num_global_sites() as f64 / norm[0]).sqrt(),
            false => 1.0,
        };
        let value = |v: &U| v.load().to_f64();
        assert_eq!(x.num_sites(), fine.num_sites());
        assert!(x.outer() == 1 && x.same_shape(g5x) && x.num_vectors() == 1);
        assert!(
            i < self.n && !self.added[i],
            "test vector {i} given twice or out of range"
        );
        let reals = x.site_len();
        if self.data.is_empty() {
            self.reals = reals;
            self.kept = match self.fold {
                Some(_) => {
                    let ls = reals / NColorSpinorReals;
                    assert!(
                        ls * NColorSpinorReals == reals && ls.is_multiple_of(2),
                        "folding needs spinors with an even fifth dimension"
                    );
                    reals / 2
                }
                None => reals,
            };
            self.data = vec![S::default(); fine.num_sites() * self.n * 2 * self.kept];
        }
        assert_eq!(reals, self.reals, "test vectors of different shapes");
        let (n, kept) = (self.n, self.kept);
        // Folded: the far half must be ± g times the near one, (x ± Γ5 x)_(Ls−1−s) =
        // ± g (x ± Γ5 x)_s; the largest deviation against the size of x.
        let (mut deviation, mut size) = (0.0_f64, 0.0_f64);
        for site in 0..fine.num_sites() {
            let (xs, gs) = (x.site(0, site), g5x.site(0, site));
            for c in 0..2 {
                let sign = if c == 0 { 1.0 } else { -1.0 };
                let base = ((site * n + i) * 2 + c) * kept;
                for (d, (v, g)) in xs.iter().zip(gs).take(kept).enumerate() {
                    self.data[base + d] =
                        S::store(Number::from_f64(0.5 * scale * (value(v) + sign * value(g))));
                }
                if let Some(gamma) = &self.fold {
                    let ls = reals / NColorSpinorReals;
                    for s_5th in 0..ls / 2 {
                        let part = |slice: usize| -> [f64; NColorSpinorReals] {
                            let at = slice * NColorSpinorReals;
                            core::array::from_fn(|k| {
                                0.5 * (value(&xs[at + k]) + sign * value(&gs[at + k]))
                            })
                        };
                        let (near, far) = (part(s_5th), part(ls - 1 - s_5th));
                        let mut mirrored = [0.0; NColorSpinorReals];
                        spin_apply(gamma, &near, &mut mirrored);
                        for (m, f) in mirrored.iter().zip(&far) {
                            deviation = deviation.max((sign * m - f).abs());
                        }
                    }
                }
            }
            size = xs.iter().fold(size, |m, v| m.max(value(v).abs()));
        }
        assert!(
            deviation <= 1e-10 * size,
            "Γ5 is not R ⊗ g for the folding given: deviation {deviation:e} against {size:e}"
        );
        self.added[i] = true;
    }

    /// Orthonormalize every chirality part over every aggregate and return P.
    pub fn finish(mut self) -> Result<Basis<T, S>, MultigridError> {
        assert!(
            self.added.iter().all(|a| *a),
            "not every test vector was given"
        );
        let (n, reals) = (self.n, self.kept);
        let volume = self.agg.block_volume();
        // Complex numbers of one vector on one aggregate (both chiralities stored).
        let dim = volume * reals / 2;
        // Folded, the stored half carries half of every inner product (|g v| = |v|): the parts are
        // orthonormalized on it and scaled by 1/√2 to be orthonormal on all of the fifth dimension.
        let (fit, scale) = match self.fold {
            Some(_) => (dim, core::f64::consts::FRAC_1_SQRT_2),
            None => (dim / 2, 1.0),
        };
        assert!(
            n <= fit,
            "{n} test vectors do not fit into aggregates of dimension {fit}"
        );
        // Each chirality of every aggregate (counted as the device's CholeskyQR2 is, as
        // Gram–Schmidt: `count::gram_schmidt`).
        super::count::gram_schmidt(2 * self.agg.coarse_lattice().num_sites(), dim, n, 8);
        // w[chirality][vector][site in block * reals/2 + component]
        let mut w = [vec![C64::ZERO; n * dim], vec![C64::ZERO; n * dim]];
        for coarse_site in 0..self.agg.coarse_lattice().num_sites() {
            let sites = self.agg.fine_sites(coarse_site);
            for (k, site) in sites.iter().enumerate() {
                for i in 0..n {
                    for (c, chirality) in w.iter_mut().enumerate() {
                        let base = ((*site as usize * n + i) * 2 + c) * reals;
                        let at = i * dim + k * reals / 2;
                        for d in 0..reals / 2 {
                            chirality[at + d] = C64::new(
                                self.data[base + 2 * d].load().to_f64(),
                                self.data[base + 2 * d + 1].load().to_f64(),
                            );
                        }
                    }
                }
            }
            for chirality in w.iter_mut() {
                orthonormalize(chirality, n, dim).map_err(|vector| {
                    MultigridError::DependentTestVectors {
                        coarse_site,
                        vector,
                    }
                })?;
            }
            for (k, site) in sites.iter().enumerate() {
                for i in 0..n {
                    for (c, chirality) in w.iter().enumerate() {
                        let base = ((*site as usize * n + i) * 2 + c) * reals;
                        for d in 0..reals / 2 {
                            let z = chirality[i * dim + k * reals / 2 + d].scale(scale);
                            self.data[base + 2 * d] = S::store(Number::from_f64(z.re));
                            self.data[base + 2 * d + 1] = S::store(Number::from_f64(z.im));
                        }
                    }
                }
            }
        }
        Ok(Basis {
            agg: self.agg,
            n,
            reals: self.reals,
            kept: self.kept,
            fold: self.fold,
            data: self.data,
            fields: PhantomData,
            pv: None,
        })
    }
}

#[inline(always)]
fn add<T: Storage>(slot: &mut [T], z: Cplx<T::Compute>) {
    slot[0] = T::store(slot[0].load() + z.re);
    slot[1] = T::store(slot[1].load() + z.im);
}

/// Modified Gram-Schmidt on `n` vectors of length `dim` stored one after another. Returns
/// the index of the first vector that is (numerically) in the span of the earlier ones.
fn orthonormalize(w: &mut [C64], n: usize, dim: usize) -> Result<(), usize> {
    for i in 0..n {
        let (done, rest) = w.split_at_mut(i * dim);
        let wi = &mut rest[..dim];
        let before: f64 = wi.iter().map(|z| z.norm_sqr()).sum();
        for j in 0..i {
            let wj = &done[j * dim..(j + 1) * dim];
            let mut overlap = C64::ZERO;
            for (a, b) in wj.iter().zip(wi.iter()) {
                overlap += a.conj() * *b;
            }
            for (a, b) in wj.iter().zip(wi.iter_mut()) {
                *b = *b - overlap * *a;
            }
        }
        let after: f64 = wi.iter().map(|z| z.norm_sqr()).sum();
        if after.is_nan() || after <= 1e-24 * before {
            return Err(i);
        }
        let scale = 1.0 / after.sqrt();
        for z in wi.iter_mut() {
            *z = z.scale(scale);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gram_schmidt_gives_an_orthonormal_set_and_detects_dependence() {
        let (n, dim) = (4, 9);
        let mut w: Vec<C64> = (0..n * dim)
            .map(|k| {
                C64::new(
                    ((k * 7 + 1) as f64 * 0.37).sin(),
                    ((k * 5 + 2) as f64 * 0.53).cos(),
                )
            })
            .collect();
        orthonormalize(&mut w, n, dim).unwrap();
        for i in 0..n {
            for j in 0..n {
                let mut s = C64::ZERO;
                for d in 0..dim {
                    s += w[i * dim + d].conj() * w[j * dim + d];
                }
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((s.re - want).abs() < 1e-13 && s.im.abs() < 1e-13);
            }
        }

        let mut dependent = w.clone();
        for d in 0..dim {
            dependent[2 * dim + d] = dependent[d].scale(2.0) - dependent[dim + d];
        }
        assert_eq!(orthonormalize(&mut dependent, n, dim), Err(2));
    }
}

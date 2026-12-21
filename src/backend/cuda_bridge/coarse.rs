//! The coarse lattice of the multigrid of domain-wall fermions on the device: its fields, the
//! prolongation P and the coarse operators (`multigrid/interpolation.cuh`, `multigrid/coarse_op.cuh`).

use super::exchange::{CommExchange, Faces};
use super::*;
use crate::kernel::{Dirac, Gamma, GammaRepre, Number, Real, Unit};
use crate::solver::preconditioner::multigrid::{
    lifted_vectors, Aggregation, Basis, CoarseOp, CoarseOperator, LiftSource, Lifts,
    MultigridError, Transfer,
};
use crate::Parity;
use crate::{Coarse, ConvertFrom, Storage, Vector, C64, F16};
use std::cell::RefCell;
use std::rc::Rc;

/// Whole numbers on the device.
pub(super) struct DeviceTable {
    pub(super) ptr: *mut u32,
    bytes: usize,
}

impl DeviceTable {
    pub(super) fn from_host(host: &[u32]) -> Result<Self, CudaError> {
        let bytes = std::mem::size_of_val(host);
        let ptr = device_alloc(bytes)?;
        // SAFETY: two ranges of `bytes` bytes.
        check(unsafe { cudaMemcpy(ptr, host.as_ptr().cast(), bytes, HOST_TO_DEVICE) })?;
        Ok(Self {
            ptr: ptr.cast(),
            bytes,
        })
    }

    /// The first `len` numbers.
    pub(super) fn download(&self, len: usize) -> Result<Vec<u32>, CudaError> {
        let mut host = vec![0u32; len];
        // SAFETY: two ranges of `len` numbers; the table has at least as many.
        check(unsafe {
            cudaMemcpy(
                host.as_mut_ptr().cast(),
                self.ptr.cast_const().cast(),
                4 * len,
                DEVICE_TO_HOST,
            )
        })?;
        Ok(host)
    }
}

impl Drop for DeviceTable {
    fn drop(&mut self) {
        // SAFETY: the pointer came from `device_alloc` with this size and is freed once.
        unsafe { device_free(self.ptr.cast(), self.bytes) }
    }
}

/// P as it is stored on the device: reals in single or in half precision.
struct Stored {
    ptr: *mut c_void,
    bytes: usize,
    half: bool,
}

impl Stored {
    /// `reals` zeros.
    fn zeros(reals: usize, half: bool) -> Result<Self, CudaError> {
        let bytes = reals * if half { 2 } else { 4 };
        let ptr = device_alloc(bytes)?;
        // SAFETY: the range it was given. All bits zero is the real 0 in either precision.
        check(unsafe { cudaMemset(ptr, 0, bytes) })?;
        Ok(Self { ptr, bytes, half })
    }

    /// `host`, in single precision.
    fn upload(host: &[f32]) -> Result<Self, CudaError> {
        let stored = Self::zeros(host.len(), false)?;
        // SAFETY: two ranges of as many bytes.
        check(unsafe {
            cudaMemcpy(
                stored.ptr,
                host.as_ptr().cast(),
                stored.bytes,
                HOST_TO_DEVICE,
            )
        })?;
        Ok(stored)
    }

    /// `host`, the bits of numbers in half precision.
    fn upload_half(host: &[u16]) -> Result<Self, CudaError> {
        let stored = Self::zeros(host.len(), true)?;
        // SAFETY: two ranges of as many bytes.
        check(unsafe {
            cudaMemcpy(
                stored.ptr,
                host.as_ptr().cast(),
                stored.bytes,
                HOST_TO_DEVICE,
            )
        })?;
        Ok(stored)
    }

    /// The reals, if they are in single precision.
    fn download(&self) -> Result<Vec<f32>, CudaError> {
        assert!(!self.half, "P in half precision is not read back");
        let mut host = vec![0.0f32; self.bytes / 4];
        // SAFETY: two ranges of as many bytes.
        check(unsafe {
            cudaMemcpy(
                host.as_mut_ptr().cast(),
                self.ptr.cast_const(),
                self.bytes,
                DEVICE_TO_HOST,
            )
        })?;
        Ok(host)
    }
}

impl Drop for Stored {
    fn drop(&mut self) {
        // SAFETY: the pointer came from `device_alloc` with this size and is freed once.
        unsafe { device_free(self.ptr, self.bytes) }
    }
}

/// Fields on a coarse lattice on the device: `dim` complex numbers per site, `vectors` of
/// them one after the other. Complex number q = x dim + k of a vector is at `at(0, q, 2)`
/// (real part) and `at(1, q, 2)`: the layout the linear algebra takes.
pub struct DeviceCoarse<T = f64> {
    pub(super) data: DeviceBuffer<T>,
    pub(super) sites: usize,
    pub(super) dim: usize,
    pub(super) vectors: usize,
    /// The processes the coarse lattice is cut between, whose sums the reductions take; none on
    /// one process.
    pub(super) comm: Option<Arc<dyn crate::Comm>>,
}

impl<T: DeviceReal> DeviceCoarse<T> {
    /// Reals of one vector.
    /// Reals of the lattice in one vector, the padding left out (what the work report counts).
    fn lattice(&self) -> usize {
        2 * self.sites * self.dim
    }

    fn reals_of(sites: usize, dim: usize) -> usize {
        2 * padded(sites * dim)
    }

    pub fn zeros(sites: usize, dim: usize, vectors: usize) -> Result<Self, CudaError> {
        assert!(sites > 0 && dim > 0 && vectors > 0);
        Ok(Self {
            data: DeviceBuffer::zeros(vectors * Self::reals_of(sites, dim))?,
            sites,
            dim,
            vectors,
            comm: None,
        })
    }

    /// The field on the coarse lattice of `lat`: its sums over the processes of `lat`.
    pub(super) fn on(mut self, lat: &Lattice) -> Self {
        self.comm = (lat.comm.size() > 1).then(|| lat.comm.clone());
        self
    }

    /// The local sums of a reduction summed over the processes (nothing on one).
    fn sum(&self, x: &mut [f64]) {
        if let Some(comm) = &self.comm {
            comm.sum(x);
        }
    }

    fn sum_complex(&self, x: &mut [C64]) {
        if let Some(comm) = &self.comm {
            let mut reals: Vec<f64> = x.iter().flat_map(|z| [z.re, z.im]).collect();
            comm.sum(&mut reals);
            for (z, r) in x.iter_mut().zip(reals.as_chunks::<2>().0) {
                *z = C64::new(r[0], r[1]);
            }
        }
    }

    pub fn from_host<S: Storage>(f: &Field<S, Coarse>) -> Result<Self, CudaError> {
        let (sites, dim, vectors) = (f.num_sites(), f.internal_dof() / 2, f.num_vectors());
        let one = Self::reals_of(sites, dim);
        let mut host = vec![0.0; vectors * one];
        for x in 0..sites {
            for (v, part) in f.site(0, x).chunks_exact(2 * dim).enumerate() {
                for k in 0..dim {
                    let q = x * dim + k;
                    host[v * one + at(0, q, 2)] = part[2 * k].load().to_f64();
                    host[v * one + at(1, q, 2)] = part[2 * k + 1].load().to_f64();
                }
            }
        }
        Ok(Self {
            data: DeviceBuffer::from_host(&host)?,
            sites,
            dim,
            vectors,
            comm: None,
        })
    }

    /// exp/ls16-diag (RUTTICE_DUMP_QUARK): `values.len() / (sites dim)` vectors from the host,
    /// vector v at `values[v sites dim + q]`, q = site · dim + component.
    pub(crate) fn from_complex(
        sites: usize,
        dim: usize,
        values: &[C64],
    ) -> Result<Self, CudaError> {
        let n = sites * dim;
        assert!(n > 0 && values.len().is_multiple_of(n));
        let (vectors, one) = (values.len() / n, Self::reals_of(sites, dim));
        let mut host = vec![0.0; vectors * one];
        for (i, z) in values.iter().enumerate() {
            let (v, q) = (i / n, i % n);
            host[v * one + at(0, q, 2)] = z.re;
            host[v * one + at(1, q, 2)] = z.im;
        }
        Ok(Self {
            data: DeviceBuffer::from_host(&host)?,
            sites,
            dim,
            vectors,
            comm: None,
        })
    }

    /// exp/ls16-diag: the vectors on the host in the order of `from_complex`.
    pub(crate) fn to_complex(&self) -> Result<Vec<C64>, CudaError> {
        let (n, one) = (self.sites * self.dim, Self::reals_of(self.sites, self.dim));
        let host = self.data.download()?;
        Ok((0..self.vectors * n)
            .map(|i| {
                let (v, q) = (i / n, i % n);
                C64::new(host[v * one + at(0, q, 2)], host[v * one + at(1, q, 2)])
            })
            .collect())
    }

    /// Vectors that are 1 in component `first + v` of every site (vector v) and zero elsewhere.
    pub(super) fn units(
        sites: usize,
        dim: usize,
        first: usize,
        vectors: usize,
    ) -> Result<Self, CudaError> {
        assert!(first + vectors <= dim);
        let units = Self::zeros(sites, dim, vectors)?;
        crate::solver::preconditioner::multigrid::count::copy(
            2 * sites * dim * vectors,
            std::mem::size_of::<T>(),
        );
        // SAFETY: a zero field of `vectors` vectors of `sites` sites of `dim` components, and
        // components `first ..first + vectors` of a site.
        unsafe {
            T::coarse_unit_vectors(
                units.data.ptr,
                sites as i32,
                dim as i32,
                first as i32,
                vectors as i32,
            );
        }
        Ok(units)
    }

    /// The field in the precision `U`.
    pub(crate) fn to_precision<U: DeviceReal>(&self) -> Result<DeviceCoarse<U>, CudaError> {
        let mut out = DeviceCoarse::<U>::zeros(self.sites, self.dim, self.vectors)?;
        out.comm = self.comm.clone();
        crate::solver::preconditioner::multigrid::count::copy(
            self.lattice() * self.vectors,
            std::mem::size_of::<U>(),
        );
        cast(&mut out.data, &self.data);
        Ok(out)
    }

    /// The field on the host, in the shape of `like` but for the number of vectors.
    pub fn to_host<S: Storage>(
        &self,
        like: &Field<S, Coarse>,
    ) -> Result<Field<S, Coarse>, CudaError> {
        let (sites, dim) = (self.sites, self.dim);
        assert!(like.num_sites() == sites && like.internal_dof() == 2 * dim);
        let mut f = like.zeros_with(self.vectors);
        let one = Self::reals_of(sites, dim);
        let host = self.data.download()?;
        for x in 0..sites {
            for (v, part) in f.site_mut(0, x).chunks_exact_mut(2 * dim).enumerate() {
                for k in 0..dim {
                    let q = x * dim + k;
                    part[2 * k] = S::store(Number::from_f64(host[v * one + at(0, q, 2)]));
                    part[2 * k + 1] = S::store(Number::from_f64(host[v * one + at(1, q, 2)]));
                }
            }
        }
        Ok(f)
    }
}

/// The padding of a field is zero and stays zero under these operations.
impl<T: DeviceReal> Vector for DeviceCoarse<T> {
    fn num_vectors(&self) -> usize {
        self.vectors
    }

    fn zeros_like(&self) -> Self {
        self.zeros_with(self.vectors)
    }

    fn zeros_with(&self, num_vectors: usize) -> Self {
        let mut out = must(Self::zeros(self.sites, self.dim, num_vectors));
        out.comm = self.comm.clone();
        out
    }

    fn select(&self, which: &[usize]) -> Self {
        let out = self.zeros_with(which.len());
        columns::select(&out.data, &self.data, self.vectors, which, self.lattice());
        out
    }

    fn assign(&mut self, which: &[usize], from: &Self) {
        assert!(from.vectors == which.len() && (self.sites, self.dim) == (from.sites, from.dim));
        columns::assign(&self.data, self.vectors, which, &from.data, self.lattice());
    }

    fn same_shape(&self, x: &Self) -> bool {
        (self.sites, self.dim, self.vectors) == (x.sites, x.dim, x.vectors)
    }

    fn copy_from(&mut self, x: &Self) {
        assert!(self.same_shape(x));
        let (vectors, lattice) = (self.vectors, self.lattice());
        columns::copy(&mut self.data, &x.data, vectors, lattice);
    }

    fn set_zero(&mut self) {
        let (vectors, lattice) = (self.vectors, self.lattice());
        columns::zero(&mut self.data, vectors, lattice);
    }

    fn scale(&mut self, a: &[f64]) {
        columns::scale(&self.data, self.vectors, a, self.lattice());
    }

    fn axpy(&mut self, a: &[C64], x: &Self) {
        assert!(self.same_shape(x));
        columns::axpy(&self.data, &x.data, self.vectors, a, self.lattice());
    }

    fn aypx(&mut self, a: &[C64], x: &Self) {
        assert!(self.same_shape(x));
        columns::aypx(&self.data, &x.data, self.vectors, a, self.lattice());
    }

    fn dot(&self, x: &Self, out: &mut [C64]) {
        assert!(self.same_shape(x));
        columns::dot(&self.data, &x.data, self.vectors, out, self.lattice());
        self.sum_complex(out);
    }

    fn norm_sqr(&self, out: &mut [f64]) {
        columns::norm_sqr(&self.data, self.vectors, out, self.lattice());
        self.sum(out);
    }

    fn axpy_norm_sqr(&mut self, a: &[C64], x: &Self, out: &mut [f64]) {
        assert!(self.same_shape(x));
        columns::axpy_norm_sqr(&self.data, &x.data, self.vectors, a, out, self.lattice());
        self.sum(out);
    }

    fn xpay(&mut self, x: &Self, a: &[C64], y: &Self) {
        assert!(self.same_shape(x) && self.same_shape(y));
        columns::xpay(
            &self.data,
            &x.data,
            a,
            &y.data,
            self.vectors,
            self.lattice(),
        );
    }

    fn xpay_norm_sqr_dot(
        &mut self,
        x: &Self,
        a: &[C64],
        y: &Self,
        norm: &mut [f64],
        z: &Self,
        dot: &mut [C64],
    ) {
        assert!(self.same_shape(x) && self.same_shape(y) && self.same_shape(z));
        columns::xpay_norm_sqr_dot(
            &self.data,
            &x.data,
            a,
            &y.data,
            &z.data,
            self.vectors,
            norm,
            dot,
            self.lattice(),
        );
        self.sum(norm);
        self.sum_complex(dot);
    }

    fn axpy2(&mut self, a: &[C64], x: &Self, b: &[C64], y: &Self) {
        assert!(self.same_shape(x) && self.same_shape(y));
        columns::axpy2(
            &self.data,
            a,
            &x.data,
            b,
            &y.data,
            self.vectors,
            self.lattice(),
        );
    }

    fn scale_axpy2_norm_sqr(
        &mut self,
        c: &[f64],
        a: &[C64],
        x: &Self,
        b: &[C64],
        y: &Self,
        out: &mut [f64],
    ) {
        assert!(self.same_shape(x) && self.same_shape(y));
        let v = self.vectors;
        columns::scale_axpy2_norm_sqr(
            &self.data,
            c,
            a,
            &x.data,
            b,
            &y.data,
            v,
            out,
            self.lattice(),
        );
        self.sum(out);
    }

    fn axpy_aypx(&mut self, a: &[C64], x: &Self, b: &[C64], y: &Self) {
        assert!(self.same_shape(x) && self.same_shape(y));
        columns::axpy_aypx(
            &self.data,
            a,
            &x.data,
            b,
            &y.data,
            self.vectors,
            self.lattice(),
        );
    }

    fn chebyshev_step(&mut self, d: &mut Self, r: &mut Self, ad: &Self, c: &[f64], a: &[C64]) {
        assert!(self.same_shape(d) && self.same_shape(r) && self.same_shape(ad));
        columns::chebyshev_step(
            &self.data,
            &d.data,
            &r.data,
            &ad.data,
            c,
            a,
            self.vectors,
            self.lattice(),
        );
    }

    fn dot_norms(&self, x: &Self, dot: &mut [C64], norm: &mut [f64], norm_x: &mut [f64]) {
        assert!(self.same_shape(x));
        columns::dot_norms(
            &self.data,
            &x.data,
            self.vectors,
            dot,
            norm,
            norm_x,
            self.lattice(),
        );
        self.sum_complex(dot);
        self.sum(norm);
        self.sum(norm_x);
    }
}

/// From one precision to another, on the device.
impl<T: DeviceReal, U: DeviceReal> ConvertFrom<DeviceCoarse<U>> for DeviceCoarse<T> {
    fn convert_from(&mut self, src: &DeviceCoarse<U>) {
        assert!((self.sites, self.dim, self.vectors) == (src.sites, src.dim, src.vectors));
        crate::solver::preconditioner::multigrid::count::copy(
            self.lattice() * self.vectors,
            std::mem::size_of::<T>(),
        );
        cast(&mut self.data, &src.data);
    }
}

/// The prolongation P of the multigrid of domain-wall fermions on the device, folded on the
/// fifth dimension as the one of the CPU (`PvEoBasis`), and kept in single precision as that
/// one or, made here, in half precision; between fields in either precision.
pub struct DeviceBasis {
    p: Stored,
    /// The fine sites of every coarse site, and the coarse site of every fine one.
    fine_sites: DeviceTable,
    coarse_of: DeviceTable,
    lat: Arc<Lattice>,
    ls: usize,
    /// Test vectors: a coarse site has twice as many complex numbers.
    n: usize,
    pub(super) coarse_sites: usize,
    block_volume: usize,
    /// Sites of an aggregate in every direction.
    pub(super) block: [i32; ND],
    /// The coarse lattice.
    pub(super) coarse: Arc<Lattice>,
    dims: [i32; ND],
    /// γ5 of the fold and whether P is in half precision.
    fold: FoldSpec,
    /// exp/ls16-diag (RUTTICE_SPLIT): P_v, the basis of the Pauli-Villars factor; this one
    /// is then P_q. Restrict and prolong use P_v while `env::PV_TRANSFER` is set.
    pub(super) pv: Option<Box<DeviceBasis>>,
}

impl DeviceBasis {
    /// The P of the CPU's domain-wall multigrid, kept as it is there.
    pub fn from_pv_eo<T: Storage>(
        basis: &crate::solver::preconditioner::multigrid::PvEoBasis<T>,
    ) -> Result<Self, CudaError> {
        use crate::solver::preconditioner::multigrid::PvEoBasis;
        match basis {
            PvEoBasis::Half(b) => Self::new(b),
            PvEoBasis::Single(b) => Self::new(b),
        }
    }

    /// The P of the CPU, `basis`, kept as it is there: in half (`F16`) or single precision. A
    /// four-dimensional one (the Wilson and clover multigrid) is folded in spin for the device
    /// (`multigrid/interpolation.cuh`): `four_d`.
    pub fn new<T: Storage, S: Storage>(basis: &Basis<T, S>) -> Result<Self, CudaError> {
        let Some(g) = basis.reflection() else {
            return Self::four_d(basis);
        };
        let data = basis.stored();
        let stored = if std::any::TypeId::of::<S>() == std::any::TypeId::of::<F16>() {
            // SAFETY: `F16` is a `u16` (`repr(transparent)`), the bits of a binary16 number.
            Stored::upload_half(unsafe {
                std::slice::from_raw_parts(data.as_ptr().cast::<u16>(), data.len())
            })?
        } else {
            assert_eq!(
                std::any::TypeId::of::<S>(),
                std::any::TypeId::of::<f32>(),
                "P is kept in half or single precision"
            );
            // SAFETY: `S` is `f32`.
            Stored::upload(unsafe {
                std::slice::from_raw_parts(data.as_ptr().cast::<f32>(), data.len())
            })?
        };
        Self::with(
            basis.aggregation(),
            basis.fine_reals() / SPINOR,
            basis.num_test_vectors(),
            g,
            stored,
        )
    }

    /// The P of a four-dimensional `basis` (one spinor a site, chirality by γ5): of each test
    /// vector and chirality, (1 ± γ5) v, whose spins 2 and 3 are ± its spins 0 and 1 (γ5 =
    /// [[0, 1], [1, 0]]), the 12 reals of spins 0 and 1, in single precision. That the others
    /// follow is checked.
    fn four_d<T: Storage, S: Storage>(basis: &Basis<T, S>) -> Result<Self, CudaError> {
        assert_eq!(basis.fine_reals(), SPINOR, "one spinor a site");
        let (data, half) = (basis.stored(), SPINOR / 2);
        let mut kept = Vec::with_capacity(data.len() / 2);
        let mut defect = 0.0f64;
        for (k, v) in data.as_chunks::<SPINOR>().0.iter().enumerate() {
            // [fine site][vector][chirality]: chirality + first, − second.
            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            for e in 0..half {
                let (upper, lower) = (v[e].load().to_f64(), v[half + e].load().to_f64());
                defect = defect.max((lower - sign * upper).abs());
                kept.push(upper as f32);
            }
        }
        assert!(
            defect <= 1e-6,
            "a test vector of one chirality has spins 2, 3 off ± spins 0, 1 by {defect:e}"
        );
        Self::with(
            basis.aggregation(),
            1,
            basis.num_test_vectors(),
            Dirac::GAMMA5,
            Stored::upload(&kept)?,
        )
    }

    /// A P to be made on the device, for `n` test vectors with `ls` spinors per site on the
    /// aggregates `agg`: zero until every test vector was given (`add`) and `finish` called.
    /// `half`: kept in half precision, half the memory of what is the largest thing of a
    /// multigrid. The coarse operators are built from P as it is kept.
    pub fn empty(
        agg: &Arc<Aggregation>,
        ls: usize,
        n: usize,
        half: bool,
    ) -> Result<Self, CudaError> {
        assert!(
            ls.is_multiple_of(2),
            "folding needs an even fifth dimension"
        );
        let reals = agg.fine_lattice().num_sites() * n * 2 * 12 * ls;
        Self::with(agg, ls, n, Dirac::GAMMA5, Stored::zeros(reals, half)?)
    }

    fn with(
        agg: &Arc<Aggregation>,
        ls: usize,
        n: usize,
        g: Gamma,
        p: Stored,
    ) -> Result<Self, CudaError> {
        let lat = agg.fine_lattice().clone();
        let coarse_sites = agg.coarse_lattice().num_sites();
        let fold = FoldSpec {
            gamma5_col: g.col.map(|c| c as i32),
            gamma5_sign: g.val.map(|v| match v {
                Unit::One => 1,
                Unit::MinusOne => -1,
                _ => panic!("a γ5 with real entries"),
            }),
            half_precision: i32::from(p.half),
        };
        let fine_sites: Vec<u32> = (0..coarse_sites)
            .flat_map(|c| agg.fine_sites(c).iter().copied())
            .collect();
        let coarse_of: Vec<u32> = (0..lat.num_sites())
            .map(|x| agg.coarse_site(x) as u32)
            .collect();
        Ok(Self {
            p,
            fine_sites: DeviceTable::from_host(&fine_sites)?,
            coarse_of: DeviceTable::from_host(&coarse_of)?,
            ls,
            n,
            coarse_sites,
            block_volume: agg.block_volume(),
            block: agg.block().map(|b| b as i32),
            coarse: agg.coarse_lattice().clone(),
            dims: lat.local.map(|l| l as i32),
            lat,
            fold,
            pv: None,
        })
    }

    /// The vectors of `v`, a field on the whole lattice, as the test vectors `first`,
    /// `first + 1`, ...: their chirality parts (1 ± Γ5) v / 2, not yet orthonormal.
    pub fn add<T: DeviceReal>(&mut self, first: usize, v: &DeviceSpinor<T>) {
        assert!(Arc::ptr_eq(&self.lat, &v.lat) && v.ls == self.ls && v.parity.is_none());
        assert!(first + v.vectors <= self.n, "more test vectors than P has");
        // The two chirality parts of every test vector into P.
        crate::solver::preconditioner::multigrid::count::copy(
            v.lattice() * v.vectors,
            std::mem::size_of::<T>(),
        );
        // SAFETY: a field on the whole lattice of this basis, and its P; the small arrays are
        // copied by the call.
        unsafe {
            T::fold_fill(
                self.p.ptr,
                v.data.ptr,
                self.n as i32,
                first as i32,
                self.dims.as_ptr(),
                self.ls as i32,
                &self.fold,
                v.vectors as i32,
            );
        }
    }

    /// The chirality parts made orthonormal over every aggregate: P. As `BasisBuilder::finish`
    /// on the CPU (modified Gram-Schmidt in double precision on the parts as they are kept), by
    /// CholeskyQR2 where the vectors are far enough from dependent (the same Q, one sweep over
    /// them a pass instead of one for each pair), else by Gram-Schmidt.
    pub fn finish(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        let (n, kept) = (self.n, 12 * self.ls);
        let dim = self.block_volume * kept / 2;
        if n > dim {
            return Err(
                format!("{n} test vectors do not fit into aggregates of dimension {dim}").into(),
            );
        }
        // The vectors of an aggregate and chirality in double precision: as many coarse sites
        // at a time as an eighth of the room on the device holds, between a quarter of a GB and
        // 2 GB (a quarter of a GB was 34 blocks a launch on 24⁴ with 20 test vectors, too few
        // for CholeskyQR2 on the SMs of the GPU: P 2.9 s, against 1.8 s with 2 GB).
        let per_site = 2 * n * dim * 2;
        let budget = (super::device_room() / 8).clamp(1 << 28, 1 << 31) / 8;
        let count = (budget / per_site).clamp(1, self.coarse_sites);
        let scratch = DeviceBuffer::<f64>::uninitialized(count * per_site)?;
        let fail = DeviceTable::from_host(&vec![0; 2 * count])?;
        for first in (0..self.coarse_sites).step_by(count) {
            let sites = count.min(self.coarse_sites - first);
            // SAFETY: P and the sites of this basis, scratch and places for the results of
            // `sites` coarse sites.
            let run = |kernel: unsafe extern "C" fn(
                *mut c_void,
                i32,
                *mut f64,
                *const u32,
                *mut u32,
                i32,
                i32,
                i32,
                i32,
                i32,
                f64,
                *mut c_void,
            )| unsafe {
                kernel(
                    self.p.ptr,
                    i32::from(self.p.half),
                    scratch.ptr,
                    self.fine_sites.ptr,
                    fail.ptr,
                    first as i32,
                    sites as i32,
                    self.block_volume as i32,
                    n as i32,
                    kept as i32,
                    std::f64::consts::FRAC_1_SQRT_2,
                    STREAM,
                );
                launched();
            };
            let mut gram_schmidt = n > 48;
            if !gram_schmidt {
                run(bridge_cuda_fold_orthonormalize_cholesky);
                // Where a block fell back, it left P alone: all of them again by Gram-Schmidt.
                gram_schmidt = fail.download(2 * sites)?.contains(&u32::MAX);
            }
            if gram_schmidt {
                if crate::env::switch("RUTTICE_REPAIR") && n <= 48 {
                    eprintln!(
                        "repair: CholeskyQR fell back to Gram-Schmidt at coarse sites from {first}"
                    );
                }
                run(bridge_cuda_fold_orthonormalize);
            }
            if let Some((k, vector)) = fail
                .download(2 * sites)?
                .into_iter()
                .enumerate()
                .find(|(_, f)| *f != 0)
            {
                return Err(Box::new(MultigridError::DependentTestVectors {
                    coarse_site: first + k / 2,
                    vector: vector as usize - 1,
                }));
            }
        }
        Ok(())
    }

    /// The P of the even-odd Pauli-Villars multigrid from the vectors `y` on the even sites,
    /// kept on the host and brought to the device two at a time (P itself is the largest thing
    /// of the setup), as `pv_eo_basis` makes it on the CPU: for every y, s = (C_e⁻¹ y, −C_o⁻¹ D_oe C_e⁻¹ y)
    /// and t̂ = (J† D s, −(D_PV†)_oo⁻¹ (D_PV†)_oe J† D s) (see the top of
    /// `multigrid::mdwf_even_odd`); `op` and `pv` the plain operators.
    pub fn pv_eo<T: DeviceReal>(
        op: &CudaMdwf<T>,
        pv: &CudaMdwf<T>,
        agg: &Arc<Aggregation>,
        y: &DeviceSpinor<T>,
        half: bool,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        assert_eq!(y.parity, Some(Parity::Even));
        Self::pv_eo_of(op, pv, agg, y, (y.ls, &y.lat), half)
    }

    /// `pv_eo` of the vectors waiting on the host (`DeviceSpinor::stash`): two of them on the
    /// device at a time.
    pub(crate) fn pv_eo_stashed<T: DeviceReal>(
        op: &CudaMdwf<T>,
        pv: &CudaMdwf<T>,
        agg: &Arc<Aggregation>,
        y: &Stashed<T>,
        half: bool,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        assert_eq!(y.parity(), Some(Parity::Even));
        Self::pv_eo_of(op, pv, agg, y, (y.ls(), y.lattice()), half)
    }

    fn pv_eo_of<T: DeviceReal, Y: LiftSource<DeviceSpinor<T>>>(
        op: &CudaMdwf<T>,
        pv: &CudaMdwf<T>,
        agg: &Arc<Aggregation>,
        y: &Y,
        (ls, lat): (usize, &Arc<Lattice>),
        half: bool,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let n = y.count();
        let split = crate::env::split();
        let columns = match split && !crate::env::split_qt() {
            true => n,
            false => Lifts::from_env().columns(n),
        };
        let mut basis = Self::empty(agg, ls, columns, half)?;
        crate::solver::preconditioner::multigrid::memdiag(&format!(
            "device P allocated ({columns} columns, half {half}; y {n} vectors of {} bytes, {:.2} GB on the host)",
            std::mem::size_of::<T>(),
            (n * lat.num_sites() / 2 * 24 * ls * std::mem::size_of::<T>()) as f64 / (1u64 << 30) as f64
        ));
        // exp/ls16-diag (RUTTICE_SPLIT): P_v of the t̂ lifts.
        let mut basis_v = match split {
            true => Some(Self::empty(agg, ls, n, half)?),
            false => None,
        };
        let whole = DeviceSpinor::<T>::zeros_fifth(lat, ls)?.zeros_with(0);
        let sites = Some(lat.num_global_sites() as f64);
        // Two vectors at a time: the fields on the whole lattice are large.
        // exp/ls16-diag (RUTTICE_REPAIR): the k-th pair (v, w) replaces, on the (block,
        // chirality) pieces that hold the fraction 0.99 of |w|², column 2n − 1 − k (the t̂ lift
        // of test vector n − 1 − k); elsewhere that column keeps its lift.
        let pairs =
            super::correction::REPAIR_COLUMNS.with(|c| std::mem::take(&mut *c.borrow_mut()));
        let cols = basis.n;
        // RUTTICE_REPAIR_COL=slift: the s lift of test vector n − 1 − k (column n − 1 − k)
        // in place of its t̂ lift, so that with one test vector more than before P keeps every
        // column it had and gains w.
        let first_half = std::env::var("RUTTICE_REPAIR_COL").as_deref() == Ok("slift");
        let targets: Vec<usize> = (0..pairs.len())
            .map(|k| {
                if first_half {
                    cols / 2 - 1 - k
                } else {
                    cols - 1 - k
                }
            })
            .collect();
        let mut originals: Vec<Option<Field<f64, crate::Spinor>>> =
            (0..pairs.len()).map(|_| None).collect();
        let mut failed: Option<CudaError> = None;
        lifted_vectors((op, pv), &DeviceParities, &whole, y, 2, sites, |i, s| {
            // RUTTICE_DSYM: B s in place of the s lifts (columns 0 .. n); with RUTTICE_DSYM_T=1
            // also B t̂ in place of the t̂ lifts (diagnostic: then B⁻¹P holds t̂ itself).
            let t_too = crate::env::switch("RUTTICE_DSYM_T");
            if let Some(bv) = basis_v.as_mut() {
                assert!(i + s.vectors <= n || i >= n, "a chunk of lifts of one kind");
                if i < n || crate::env::split_qt() {
                    let mut bs = s.zeros_like();
                    op.dsym_lift(&mut bs, s);
                    basis.add(i, &bs);
                }
                if i >= n {
                    bv.add(i - n, s);
                }
            } else if op.dsym() && (i < n || t_too) {
                assert!(i + s.vectors <= n || i >= n, "a chunk of lifts of one kind");
                let mut bs = s.zeros_like();
                op.dsym_lift(&mut bs, s);
                basis.add(i, &bs);
            } else {
                basis.add(i, s);
            }
            for (k, &col) in targets.iter().enumerate() {
                if (i..i + s.vectors).contains(&col) {
                    match s.to_host() {
                        Ok(h) => originals[k] = Some(one_vector(&h, col - i, ls)),
                        Err(e) => {
                            failed.get_or_insert(e);
                        }
                    }
                }
            }
        });
        if let Some(e) = failed {
            return Err(e.into());
        }
        // RUTTICE_REPAIR_F: the fraction of |w|² (0: nothing replaced, P as before bit for
        // bit); RUTTICE_REPAIR_PIECES: at most that many pieces; RUTTICE_REPAIR_KIND=slift:
        // in place of w the s lift of its even part, (w_e, −C_o⁻¹ D_oe w_e).
        let env_f = |k: &str, d: f64| {
            std::env::var(k)
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(d)
        };
        let fraction = env_f("RUTTICE_REPAIR_F", 0.99);
        let pieces = env_f("RUTTICE_REPAIR_PIECES", f64::INFINITY);
        let slift = std::env::var("RUTTICE_REPAIR_KIND").as_deref() == Ok("slift");
        for (k, (_, w)) in pairs.iter().enumerate() {
            let orig = originals[k]
                .as_ref()
                .expect("the lift of the replaced column");
            let lifted;
            let w = match slift {
                false => w,
                true => {
                    use crate::fermion::{Dagger, EvenOdd, SplitParity};
                    let mut wt = DeviceSpinor::<T>::zeros_fifth(lat, ls)?.zeros_with(1);
                    ConvertFrom::convert_from(&mut wt, &DeviceSpinor::<f64>::from_host(w)?);
                    let mut x_e = DeviceParities.half_like(&wt, Parity::Even);
                    DeviceParities.extract(&mut x_e, &wt, Parity::Even);
                    let mut t = DeviceParities.half_like(&wt, Parity::Odd);
                    let mut x_o = t.zeros_like();
                    let mut work = op.even_odd_work();
                    op.hop(&mut work, &mut t, &x_e, Parity::Odd, Dagger::No);
                    op.diag_inv(&mut work, &mut x_o, &t, Parity::Odd, Dagger::No);
                    x_o.scale(&[-1.0]);
                    let mut s = wt.zeros_like();
                    DeviceParities.insert(&mut s, &x_e);
                    DeviceParities.insert(&mut s, &x_o);
                    lifted = s.to_host()?;
                    &lifted
                }
            };
            let mixed = repair_mix(agg, ls, orig, w, fraction, pieces, k);
            let mut g = DeviceSpinor::<T>::zeros_fifth(lat, ls)?.zeros_with(1);
            ConvertFrom::convert_from(&mut g, &DeviceSpinor::<f64>::from_host(&mixed)?);
            basis.add(targets[k], &g);
        }
        basis.finish()?;
        if let Some(mut bv) = basis_v {
            bv.finish()?;
            basis.pv = Some(Box::new(bv));
        }
        if crate::env::switch("RUTTICE_REPAIR") {
            eprintln!("repair P checksum {:016x}", basis.checksum()?);
        }
        for (k, (v, w)) in pairs.iter().enumerate() {
            for (name, f) in [("w", w), ("v", v)] {
                let f = DeviceSpinor::<f64>::from_host(f)?;
                let mut c = basis.coarse_field::<f64>(1);
                basis.restrict(&mut c, &f);
                let (mut a, mut b) = (vec![0.0], vec![0.0]);
                c.norm_sqr(&mut a);
                f.norm_sqr(&mut b);
                eprintln!(
                    "repair check {k}: |P†{name}|/|{name}| {:.6e}",
                    (a[0] / b[0]).sqrt()
                );
            }
        }
        super::correction::REPAIR_COLUMNS.with(|c| *c.borrow_mut() = pairs);
        trace_checksum("P made on the device", || basis.checksum());
        Ok(basis)
    }

    /// The test vectors of the levels below the coarse lattice, as `pv_eo_coarse_vectors` of
    /// the CPU: P† of the 2 n vectors on the whole lattice that `pv_eo` made P of, from the
    /// same `op`, `pv` and `y`, as they are (not scaled), in the order of the columns of P.
    pub fn pv_eo_coarse_vectors<T: DeviceReal>(
        &self,
        op: &CudaMdwf<T>,
        pv: &CudaMdwf<T>,
        y: &DeviceSpinor<T>,
    ) -> Result<DeviceCoarse<T>, CudaError> {
        assert_eq!(y.parity, Some(Parity::Even));
        self.pv_eo_coarse_vectors_of(op, pv, y, (y.ls, &y.lat))
    }

    /// `pv_eo_coarse_vectors` of the vectors waiting on the host, two on the device at a time.
    pub(crate) fn pv_eo_coarse_vectors_stashed<T: DeviceReal>(
        &self,
        op: &CudaMdwf<T>,
        pv: &CudaMdwf<T>,
        y: &Stashed<T>,
    ) -> Result<DeviceCoarse<T>, CudaError> {
        assert_eq!(y.parity(), Some(Parity::Even));
        self.pv_eo_coarse_vectors_of(op, pv, y, (y.ls(), y.lattice()))
    }

    fn pv_eo_coarse_vectors_of<T: DeviceReal, Y: LiftSource<DeviceSpinor<T>>>(
        &self,
        op: &CudaMdwf<T>,
        pv: &CudaMdwf<T>,
        y: &Y,
        (ls, lat): (usize, &Arc<Lattice>),
    ) -> Result<DeviceCoarse<T>, CudaError> {
        let n = y.count();
        let split = self.pv.is_some() && !crate::env::split_qt();
        let qt = self.pv.is_some() && crate::env::split_qt();
        let columns = match split {
            true => n,
            false => Lifts::from_env().columns(n),
        };
        let mut out = DeviceCoarse::<T>::zeros(self.coarse_sites, self.coarse_dim(), columns)?
            .on(&self.coarse);
        let whole = DeviceSpinor::<T>::zeros_fifth(lat, ls)?.zeros_with(0);
        let both = op.dsym() && crate::env::switch("RUTTICE_DSYM_T");
        lifted_vectors((op, pv), &DeviceParities, &whole, y, 2, None, |i, s| {
            if split && i >= n {
                // exp/ls16-diag (RUTTICE_SPLIT): the levels of the quark factor from P_q† B s.
                return;
            }
            let mut c = self.coarse_field::<T>(s.vectors);
            if both || split || qt {
                // exp/ls16-diag (RUTTICE_DSYM_T): P† B s and P† B t̂, as P holds B s and B t̂.
                let mut bs = s.zeros_like();
                op.dsym_lift(&mut bs, s);
                self.restrict(&mut c, &bs);
            } else {
                self.restrict(&mut c, s);
            }
            out.assign(&(i..i + s.vectors).collect::<Vec<_>>(), &c);
        });
        Ok(out)
    }

    /// A checksum of P as it is kept, to compare runs bit by bit.
    pub fn checksum(&self) -> Result<u64, CudaError> {
        let mut host = vec![0u8; self.p.bytes];
        // SAFETY: two ranges of as many bytes.
        check(unsafe {
            cudaMemcpy(
                host.as_mut_ptr().cast(),
                self.p.ptr.cast_const(),
                self.p.bytes,
                DEVICE_TO_HOST,
            )
        })?;
        Ok(checksum_of(&host))
    }

    /// P as it is kept (`Basis::stored`), from the device; not in half precision.
    pub fn stored(&self) -> Result<Vec<f32>, CudaError> {
        self.p.download()
    }

    /// Complex numbers of a coarse site.
    /// The test vectors P is made of.
    pub fn num_test_vectors(&self) -> usize {
        self.n
    }

    /// exp/ls16-diag (RUTTICE_SPLIT): P_v while the correction is in its Pauli-Villars step.
    fn pv_now(&self) -> Option<&DeviceBasis> {
        self.pv
            .as_deref()
            .filter(|_| crate::env::PV_TRANSFER.with(|f| f.get()))
    }

    /// exp/ls16-diag (RUTTICE_SPLIT): the basis the Pauli-Villars coarse operator is built on.
    pub(super) fn pv_basis(&self) -> &DeviceBasis {
        self.pv.as_deref().unwrap_or(self)
    }

    pub fn coarse_dim(&self) -> usize {
        2 * self.n
    }

    /// A zero field on the whole fine lattice.
    pub(crate) fn fine_field<T: DeviceReal>(
        &self,
        vectors: usize,
    ) -> Result<DeviceSpinor<T>, CudaError> {
        Ok(DeviceSpinor::zeros_fifth(&self.lat, self.ls)?.zeros_with(vectors))
    }

    /// A zero field on the coarse lattice.
    pub fn coarse_field<T: DeviceReal>(&self, vectors: usize) -> DeviceCoarse<T> {
        if let Some(pv) = self.pv_now() {
            return pv.coarse_field(vectors);
        }
        must(DeviceCoarse::zeros(self.coarse_sites, 2 * self.n, vectors)).on(&self.coarse)
    }

    fn check<T: DeviceReal>(&self, coarse: &DeviceCoarse<T>, fine: &DeviceSpinor<T>) {
        assert!(Arc::ptr_eq(&self.lat, &fine.lat) && fine.ls == self.ls);
        assert!((coarse.sites, coarse.dim) == (self.coarse_sites, 2 * self.n));
        assert_eq!(coarse.vectors, fine.vectors, "another number of vectors");
    }

    /// `coarse = P† fine`, or `P† J fine` for a field on the sites of one parity (J puts it
    /// onto the whole lattice, zero on the other sites).
    pub fn restrict<T: DeviceReal>(&self, coarse: &mut DeviceCoarse<T>, fine: &DeviceSpinor<T>) {
        if let Some(pv) = self.pv_now() {
            return pv.restrict(coarse, fine);
        }
        self.check(coarse, fine);
        let sites = fine.sites();
        self.count(coarse, sites, fine.vectors, fine.data.len, 1.0);
        // SAFETY: the field is one of this basis (checked), on `sites` sites.
        unsafe { self.fold_restrict(coarse, fine.data.ptr, parity_number(fine.parity), -1) }
    }

    /// `restrict` of the field on the whole lattice that is neighbor term `neighbor` of the hops where it comes
    /// from another aggregate and zero elsewhere, given as its face (`AggregateFaces`): only
    /// the sites of the face are read.
    pub(super) fn restrict_face<T: DeviceReal>(
        &self,
        coarse: &mut DeviceCoarse<T>,
        faces: &AggregateFaces<T>,
        neighbor: usize,
    ) {
        assert!(Arc::ptr_eq(&self.lat, &faces.lat) && faces.ls == self.ls && neighbor < 2 * ND);
        assert!((coarse.sites, coarse.dim) == (self.coarse_sites, 2 * self.n));
        assert_eq!(coarse.vectors, faces.vectors, "another number of vectors");
        let len = faces.offsets[neighbor + 1] - faces.offsets[neighbor];
        // P is read on the sites of the face only.
        let p_read = faces.sites[neighbor] as f64 / self.lat.num_sites() as f64;
        self.count(coarse, faces.sites[neighbor], faces.vectors, len, p_read);
        // SAFETY: the faces are those of this basis's lattice and blocks (asserted; `new` made
        // them with `block`), neighbor term `neighbor` from `offsets[neighbor]` on.
        unsafe {
            let at = faces.data.ptr.add(faces.offsets[neighbor]);
            self.fold_restrict(coarse, at, -1, neighbor as i32);
        }
    }

    /// `bridge_cuda_fold_restrict` of the field at `fine`.
    ///
    /// # Safety
    /// `fine` holds `coarse.vectors` fields of the basis's lattice: on the whole lattice
    /// (`parity` -1), on the sites of one parity, or the face of `neighbor` (>= 0, parity -1).
    unsafe fn fold_restrict<T: DeviceReal>(
        &self,
        coarse: &mut DeviceCoarse<T>,
        fine: *const T,
        parity: i32,
        neighbor: i32,
    ) {
        T::fold_restrict(
            coarse.data.ptr,
            fine,
            self.p.ptr,
            self.fine_sites.ptr,
            self.coarse_sites as i32,
            self.block_volume as i32,
            self.n as i32,
            self.dims.as_ptr(),
            self.ls as i32,
            parity,
            &self.fold,
            neighbor,
            self.block.as_ptr(),
            coarse.vectors as i32,
        );
    }

    /// Counts a restriction or a prolongation (`meter`): for every fine spinor and test vector
    /// 6 Ls complex products in each chirality, 96 Ls n flops; P read once (the part `p_read`
    /// of it that the sites read take), the fine and the coarse field once a vector.
    fn count<T: DeviceReal>(
        &self,
        coarse: &DeviceCoarse<T>,
        sites: usize,
        vectors: usize,
        fine_len: usize,
        p_read: f64,
    ) {
        let (sites, v) = (sites as f64, vectors as f64);
        let flops = 96.0 * (self.ls * self.n) as f64 * sites * v;
        let size = std::mem::size_of::<T>();
        let fields = (fine_len + coarse.data.len) * size;
        let bytes = p_read * self.p.bytes as f64 + fields as f64;
        crate::meter::add(crate::meter::Work::Transfer, size, flops, bytes);
    }

    /// `fine = P coarse`, or `J† P coarse` on the sites of the parity `fine` is on.
    pub fn prolong<T: DeviceReal>(&self, fine: &mut DeviceSpinor<T>, coarse: &DeviceCoarse<T>) {
        if let Some(pv) = self.pv_now() {
            return pv.prolong(fine, coarse);
        }
        self.check(coarse, fine);
        self.count(coarse, fine.sites(), fine.vectors, fine.data.len, 1.0);
        // SAFETY: as in `restrict`.
        unsafe {
            T::fold_prolong(
                fine.data.ptr,
                coarse.data.ptr,
                self.p.ptr,
                self.coarse_of.ptr,
                self.coarse_sites as i32,
                self.n as i32,
                self.dims.as_ptr(),
                self.ls as i32,
                parity_number(fine.parity),
                &self.fold,
                fine.vectors as i32,
            );
        }
    }
}

/// The faces of the aggregates (`fermion/hops.cuh`, `index_in_aggregate_face`) of the 8 neighbor terms of the
/// hops of `vectors` fields, one neighbor term after the other (`bridge_cuda_hop_aggregate_faces`): the face of
/// neighbor term mu (forward; 4 + mu backward) has a quarter of the sites with blocks of 4 in mu.
pub(super) struct AggregateFaces<T> {
    data: DeviceBuffer<T>,
    /// Where the faces of each neighbor term start; the last entry the length.
    offsets: [usize; 2 * ND + 1],
    /// Sites of the face of each neighbor term.
    sites: [usize; 2 * ND],
    lat: Arc<Lattice>,
    ls: usize,
    vectors: usize,
}

impl<T: DeviceReal> AggregateFaces<T> {
    /// The faces of `vectors` fields of `basis`'s lattice and blocks, not yet written.
    pub(super) fn new(basis: &DeviceBasis, vectors: usize) -> Result<Self, CudaError> {
        let (whole, ls) = (basis.lat.num_sites(), basis.ls);
        let sites: [usize; 2 * ND] = std::array::from_fn(|neighbor| {
            let b = basis.block[neighbor % ND] as usize;
            assert!(b > 0 && whole.is_multiple_of(b));
            whole / b
        });
        let mut offsets = [0; 2 * ND + 1];
        for neighbor in 0..2 * ND {
            offsets[neighbor + 1] =
                offsets[neighbor] + vectors * super::padded(sites[neighbor]) * ls * SPINOR;
        }
        Ok(Self {
            data: DeviceBuffer::uninitialized(offsets[2 * ND])?,
            offsets,
            sites,
            lat: basis.lat.clone(),
            ls,
            vectors,
        })
    }

    /// Bytes of the faces of one field.
    pub(super) fn bytes_per_vector(basis: &DeviceBasis) -> usize {
        let whole = basis.lat.num_sites();
        (0..2 * ND)
            .map(|neighbor| super::padded(whole / basis.block[neighbor % ND] as usize))
            .sum::<usize>()
            * basis.ls
            * SPINOR
            * std::mem::size_of::<T>()
    }
}

/// The blocks (double precision) and the links (in the precision `L` they are kept in) of the
/// coarse operator P† D P on the device, in the layout of `coarse_apply_kernel`, for an operator
/// D = (its part within a site, `site`) + (the hops of `gauge`, `[κ, mass, b, c]` as the hop
/// kernel takes them): for every component of a coarse site, P of the unit vectors of that
/// component, the part within a site and each of the eight hops, sorted by whether the hop stays
/// inside its aggregate, and P† of each, written into the matrices as they are made
/// (`coarse_store_columns_kernel`). Several components at a time, as the vectors of the fields. The
/// domain-wall operator (C, the hops of b − c Y at 1/2), the Wilson (1, at κ) and the clover
/// operator (T, at κ). On several processes (`exchange`) the neighbor terms across a cut read the faces of P
/// of the unit vectors.
pub(super) fn coarse_blocks<T: DeviceReal, L: DeviceReal>(
    basis: &DeviceBasis,
    links3: (&DeviceGauge<T>, &Geometry, Option<&CommExchange<T>>),
    coefficients: [f64; 4],
    site: &dyn Fn(&mut DeviceSpinor<T>, &DeviceSpinor<T>),
) -> Result<(DeviceBuffer<f64>, DeviceBuffer<L>), CudaError> {
    coarse_blocks_pre(basis, links3, coefficients, site, None, None)
}

/// An operator on a fine field, `out = op(inp)`.
type SiteOp<'a, T> = &'a dyn Fn(&mut DeviceSpinor<T>, &DeviceSpinor<T>);

/// exp/ls16-diag (RUTTICE_DSYM_PV): `coarse_blocks` of the operator times `pre` on the right,
/// a matrix within a site: P† F R P, R applied to each prolonged unit vector.
pub(super) fn coarse_blocks_pre<T: DeviceReal, L: DeviceReal>(
    basis: &DeviceBasis,
    (gauge, geometry, exchange): (&DeviceGauge<T>, &Geometry, Option<&CommExchange<T>>),
    [kappa, mass, b, c]: [f64; 4],
    site: SiteOp<'_, T>,
    pre: Option<SiteOp<'_, T>>,
    post: Option<&DeviceBuffer<T>>,
) -> Result<(DeviceBuffer<f64>, DeviceBuffer<L>), CudaError> {
    // exp/ls16-diag (RUTTICE_DL): `post`, a padded Ls × Ls matrix within a site (B5), applied
    // to the operator's image before P†: P† B5 D P. The faces have the layout of a field on
    // their sites, so the fifth-dimension gemm runs on them neighbor term by neighbor term.
    let (sites, dim) = (basis.coarse_sites, basis.coarse_dim());
    let matrix = 2 * dim * dim;
    let diag = DeviceBuffer::<f64>::zeros(sites * matrix)?;
    let links = DeviceBuffer::<L>::zeros(8 * sites * matrix)?;
    let links_single = std::any::TypeId::of::<L>() == std::any::TypeId::of::<f32>();
    // As many components at a time as keep their fields (phi, inside and the faces of the 8
    // neighbor terms) within 3/4 of the room on the device, between half a GB and 8 GB: P is read once
    // for all of them (24⁴, Ls 8, 40 components in single precision: one at a time 6.5 s, four
    // 4.4 s). On 24³×48 a quarter of the room, at most 3 GB, held one component.
    // Whole groups of the vectors P is read once for, if that is several.
    let mut phi: DeviceSpinor<T> = basis.fine_field(1)?;
    let budget = (super::device_room() / 4 * 3).clamp(1 << 29, 8 << 30);
    let per_component = (2 + usize::from(post.is_some())) * phi.data.bytes()
        + (1 + usize::from(post.is_some())) * AggregateFaces::<T>::bytes_per_vector(basis);
    let fit = (budget / per_component).clamp(1, dim);
    let batch = if fit >= 8 { fit / 8 * 8 } else { fit };
    // Columns `first ..` of the matrices from `target` on (f32 with `single`, else f64) from
    // the vectors of a coarse field.
    let columns = |to: *mut c_void, single: bool, first: usize, v: &DeviceCoarse<T>| {
        // SAFETY: `to` has the matrices of `sites` sites of `dim` x `dim` complex numbers in
        // that precision; `v` is a coarse field of as many sites and components, whose
        // vectors are columns `first ..` of those (`first + vectors <= dim`).
        unsafe {
            T::coarse_store_columns(
                to,
                i32::from(single),
                v.data.ptr,
                sites as i32,
                dim as i32,
                first as i32,
                v.vectors as i32,
            );
        }
    };
    let mut faces: Option<AggregateFaces<T>> = None;
    let mut faces_post: Option<AggregateFaces<T>> = None;
    for first in (0..dim).step_by(batch) {
        let nv = batch.min(dim - first);
        let unit = DeviceCoarse::<T>::units(sites, dim, first, nv)?;
        if phi.vectors != nv {
            phi = phi.zeros_with(nv);
        }
        if faces.as_ref().is_none_or(|f| f.vectors != nv) {
            // The old faces are freed before the new ones are made.
            drop(faces.take());
            faces = Some(AggregateFaces::new(basis, nv)?);
        }
        let faces = faces.as_mut().expect("made above");
        let mut inside = phi.zeros_like();
        let mut restricted = unit.zeros_like();
        basis.prolong(&mut phi, &unit);
        if let Some(pre) = pre {
            let mut t = phi.zeros_like();
            pre(&mut t, &phi);
            phi = t;
        }
        site(&mut inside, &phi);
        // The 8 neighbor terms of the hops H (b − c Y) in one pass: inside += those within an aggregate,
        // the others into their faces. On several processes the neighbor terms across a cut read the
        // faces of phi.
        let links_ptr = gauge.links.ptr.cast_const();
        match exchange.map(|h| h.exchanged(geometry, links_ptr, &phi, [mass, b, c], 3)) {
            // SAFETY: as below; the faces of the exchange are those of phi.
            Some(info) => unsafe {
                T::hop_aggregate_faces_comm(
                    faces.data.ptr,
                    inside.data.ptr,
                    phi.data.ptr,
                    links_ptr,
                    geometry,
                    [kappa, mass, b, c],
                    basis.block.as_ptr(),
                    nv as i32,
                    &info,
                );
            },
            // SAFETY: phi and inside are fields on the whole lattice with `ls` spinors per site
            // and `nv` vectors, the faces those of as many fields of this lattice and these
            // blocks (`AggregateFaces::new`), the links those of the lattice; `block` is copied.
            None => unsafe {
                T::hop_aggregate_faces(
                    faces.data.ptr,
                    inside.data.ptr,
                    phi.data.ptr,
                    gauge.links.ptr,
                    geometry,
                    kappa,
                    mass,
                    b,
                    c,
                    basis.block.as_ptr(),
                    nv as i32,
                );
            },
        }
        let faces: &AggregateFaces<T> = match post {
            Some(m) => {
                if faces_post.as_ref().is_none_or(|f| f.vectors != nv) {
                    drop(faces_post.take());
                    faces_post = Some(AggregateFaces::new(basis, nv)?);
                }
                let out = faces_post.as_mut().expect("made above");
                for neighbor in 0..8 {
                    // SAFETY: neighbor term `neighbor` of both buffers from `offsets[neighbor]` on holds `nv`
                    // fields of `sites[neighbor]` sites (padded) with `ls` spinors each; the two
                    // buffers are distinct; the matrix is padded for this `ls`.
                    unsafe {
                        T::fifth_gemm(
                            out.data.ptr.add(out.offsets[neighbor]),
                            faces.data.ptr.add(faces.offsets[neighbor]).cast_const(),
                            std::ptr::null(),
                            m.ptr.cast_const(),
                            (nv * super::padded(faces.sites[neighbor])) as i32,
                            basis.ls as i32,
                        );
                    }
                }
                let t = inside.zeros_like();
                // SAFETY: inside and t are fields of the whole lattice, `nv` vectors, `ls`
                // spinors per site; distinct.
                unsafe {
                    T::fifth_gemm(
                        t.data.ptr,
                        inside.data.ptr.cast_const(),
                        std::ptr::null(),
                        m.ptr.cast_const(),
                        (nv * super::padded(inside.sites())) as i32,
                        basis.ls as i32,
                    );
                }
                inside = t;
                faces_post.as_ref().expect("made above")
            }
            None => faces,
        };
        for neighbor in 0..8 {
            basis.restrict_face(&mut restricted, faces, neighbor);
            // SAFETY: the links of `neighbor` are those from `neighbor sites matrix` on.
            let at = unsafe { links.ptr.add(neighbor * sites * matrix) };
            columns(at.cast(), links_single, first, &restricted);
        }
        basis.restrict(&mut restricted, &inside);
        columns(diag.ptr.cast(), false, first, &restricted);
    }
    Ok((diag, links))
}

/// A coarse operator `P† D P` on the device, from its blocks and links (`CoarseOp`): with the
/// inverses of the blocks, which are made on the device, and so the even-odd form where the
/// coarse lattice has it.
pub struct DeviceCoarseOp<T = f64> {
    diag: DeviceBuffer<T>,
    links: DeviceBuffer<T>,
    inverse: DeviceBuffer<T>,
    /// The blocks in double precision, for what is made of them.
    diag_f64: DeviceBuffer<f64>,
    even_odd: bool,
    /// The site every hop of every site comes from, and whether each site is odd.
    neighbor_sites: DeviceTable,
    odd: DeviceTable,
    /// The same on the host, for what is made of this operator (`adjoint`) without reading
    /// them back from the device.
    tables: (Vec<u32>, Vec<u32>),
    sites: usize,
    dim: usize,
    /// On several processes, the sites of the neighboring processes the hops read.
    neighbor_copies: Option<Rc<CoarseNeighborCopies>>,
}

/// The precision and the number of vectors of the fields whose exchanges `CoarseNeighborCopies` keeps.
type KeptKey = (std::any::TypeId, usize);

/// The neighbor copies of a coarse lattice cut between processes: for the hops of its sites on a face,
/// the sites of the neighboring process across it, numbered from `sites` on in the tables of
/// the operator (`coarse_apply_kernel` reads them from a field of their own). A face's sites
/// are numbered by their three other coordinates (as the faces of the fine lattice), the same
/// on both sides: what arrives on face f is placed from `first[f]` on in that order.
pub(super) struct CoarseNeighborCopies {
    lat: Arc<Lattice>,
    /// The local sites sent through each face, in the order of the face; none where the
    /// direction is not cut. The same on the host.
    send: Vec<Option<(DeviceTable, usize)>>,
    send_host: Vec<Vec<u32>>,
    first: [usize; 2 * ND],
    count: [usize; 2 * ND],
    pub(super) neighbor_copy_sites: usize,
    /// The global coordinates of every neighbor copy.
    pub(super) neighbor_copy_coords: Vec<[usize; ND]>,
    /// The buffers of the exchanges and the neighbor copies, for each precision and number of vectors.
    kept: RefCell<Vec<(KeptKey, Box<dyn std::any::Any>)>>,
}

impl CoarseNeighborCopies {
    /// The site every hop of every local site comes from (`[direction][site]`, directions as
    /// `comm::FACES`: forward 0..3, backward 0..3), neighbor copies from `sites` on, and the neighbor copies; no
    /// neighbor copies on one process.
    pub(super) fn tables(lat: &Arc<Lattice>) -> Result<(Vec<u32>, Option<Self>), CudaError> {
        let sites = lat.num_sites();
        let local = lat.local;
        let do_comm: [bool; ND] = core::array::from_fn(|mu| lat.grid[mu] > 1);
        let index = |c: [usize; ND]| c[0] + local[0] * (c[1] + local[1] * (c[2] + local[2] * c[3]));
        let face = |c: [usize; ND], mu: usize| {
            let d: Vec<usize> = (0..ND).filter(|&n| n != mu).collect();
            c[d[0]] + local[d[0]] * (c[d[1]] + local[d[1]] * c[d[2]])
        };
        let count: [usize; 2 * ND] = core::array::from_fn(|f| {
            if do_comm[f % ND] {
                sites / local[f % ND]
            } else {
                0
            }
        });
        let mut first = [0; 2 * ND];
        for f in 1..2 * ND {
            first[f] = first[f - 1] + count[f - 1];
        }
        let mut neighbor_sites = vec![0u32; 2 * ND * sites];
        let mut send: Vec<Vec<u32>> = count.iter().map(|&n| vec![0; n]).collect();
        let mut neighbor_copy_coords = vec![[0; ND]; count.iter().sum()];
        for x in 0..sites {
            let c = lat.coords(x);
            for f in 0..2 * ND {
                let (mu, forward) = (f % ND, f < ND);
                let edge = if forward {
                    c[mu] + 1 == local[mu]
                } else {
                    c[mu] == 0
                };
                let y = if do_comm[mu] && edge {
                    let mut g = lat.global_coords(x);
                    g[mu] = if forward {
                        (g[mu] + 1) % lat.global[mu]
                    } else {
                        (g[mu] + lat.global[mu] - 1) % lat.global[mu]
                    };
                    neighbor_copy_coords[first[f] + face(c, mu)] = g;
                    sites + first[f] + face(c, mu)
                } else {
                    let mut n = c;
                    n[mu] = if forward {
                        (c[mu] + 1) % local[mu]
                    } else {
                        (c[mu] + local[mu] - 1) % local[mu]
                    };
                    index(n)
                };
                neighbor_sites[f * sites + x] = y as u32;
                // The sites on a face go to the process across it.
                if do_comm[mu] && edge {
                    send[f][face(c, mu)] = x as u32;
                }
            }
        }
        if lat.comm.size() == 1 {
            return Ok((neighbor_sites, None));
        }
        let send_host = send.clone();
        let send = send
            .iter()
            .map(|s| {
                (!s.is_empty())
                    .then(|| DeviceTable::from_host(s).map(|t| (t, s.len())))
                    .transpose()
            })
            .collect::<Result<_, _>>()?;
        Ok((
            neighbor_sites,
            Some(Self {
                lat: lat.clone(),
                send,
                send_host,
                first,
                count,
                neighbor_copy_sites: count.iter().sum(),
                neighbor_copy_coords,
                kept: RefCell::new(Vec::new()),
            }),
        ))
    }

    /// `per_site` reals of every local site (site after site), for the neighbor copies: what the
    /// neighboring processes have at the sites the neighbor copies stand for, copy after copy.
    pub(super) fn of_host(&self, local: &[f64], per_site: usize) -> Vec<f64> {
        let neighbor_ranks = super::exchange::neighbor_ranks(&self.lat);
        let spec = crate::comm::ExchangeSpec {
            neighbor_ranks,
            len: self.count.map(|n| n * per_site),
        };
        let mut ex = self.lat.comm.comm_buffers_f64(&spec);
        for (f, sites) in self.send_host.iter().enumerate() {
            let buf = ex.send_buffer(f);
            for (i, &x) in sites.iter().enumerate() {
                let x = x as usize;
                buf[i * per_site..(i + 1) * per_site]
                    .copy_from_slice(&local[x * per_site..(x + 1) * per_site]);
            }
        }
        ex.start();
        ex.wait();
        let mut copies = vec![0.0; self.neighbor_copy_sites * per_site];
        for f in 0..2 * ND {
            let n = self.count[f] * per_site;
            let at = self.first[f] * per_site;
            copies[at..at + n].copy_from_slice(ex.recv_buffer(f));
        }
        copies
    }

    /// The neighbor copies of `field`: its faces gathered, exchanged with the neighboring processes,
    /// and placed, a coarse field of `neighbor_copy_sites` sites. The buffers are kept for each number of
    /// vectors and precision (a coarse solve exchanges hundreds of times).
    fn of<T: DeviceReal>(&self, field: &DeviceCoarse<T>) -> std::cell::RefMut<'_, DeviceBuffer<T>> {
        let (dim, vectors) = (field.dim, field.vectors);
        let reals = |n: usize| vectors * DeviceCoarse::<T>::reals_of(n.max(1), dim);
        let key = (std::any::TypeId::of::<T>(), vectors);
        let mut kept = self.kept.borrow_mut();
        let at = match kept.iter().position(|(k, _)| *k == key) {
            Some(at) => at,
            None => {
                let len = self.count.map(|n| if n > 0 { reals(n) } else { 0 });
                let made: (Faces<T>, DeviceBuffer<T>) = (
                    Faces::new(&self.lat, len),
                    must(DeviceBuffer::zeros(reals(self.neighbor_copy_sites))),
                );
                kept.push((key, Box::new(made)));
                kept.len() - 1
            }
        };
        let (faces, copies) = kept[at]
            .1
            .downcast_mut::<(Faces<T>, DeviceBuffer<T>)>()
            .expect("kept for this precision");
        for (f, s) in self.send.iter().enumerate() {
            if let (Some((table, n)), Some(buf)) = (s, &faces.send[f]) {
                // SAFETY: the buffer is a coarse field of `n` sites of this dim and vectors,
                // the table `n` sites of `field`.
                unsafe {
                    T::coarse_gather(
                        buf.ptr,
                        field.data.ptr,
                        table.ptr,
                        *n as i32,
                        field.sites as i32,
                        dim as i32,
                        vectors as i32,
                    );
                }
            }
        }
        faces.exchange();
        for (f, buf) in faces.recv.iter().enumerate() {
            if let Some(buf) = buf {
                // SAFETY: what arrived is a coarse field of `count[f]` sites; the neighbor copies one of
                // `neighbor_copy_sites` sites, which places them from `first[f]` on.
                unsafe {
                    T::coarse_place(
                        copies.ptr,
                        buf.ptr,
                        self.first[f] as i32,
                        self.count[f] as i32,
                        self.neighbor_copy_sites as i32,
                        dim as i32,
                        vectors as i32,
                    );
                }
            }
        }
        std::cell::RefMut::map(kept, |k| {
            &mut k[at]
                .1
                .downcast_mut::<(Faces<T>, DeviceBuffer<T>)>()
                .expect("kept for this precision")
                .1
        })
    }
}

/// The parities of the sites a pass acts on.
const ALL: i32 = -1;
const EVEN: i32 = 0;
const ODD: i32 = 1;

/// `src` in the precision `T`.
fn in_precision<T: DeviceReal>(src: &DeviceBuffer<f64>) -> Result<DeviceBuffer<T>, CudaError> {
    let mut dst = DeviceBuffer::<T>::uninitialized(src.len)?;
    convert(&mut dst, src);
    Ok(dst)
}

impl<T: DeviceReal> DeviceCoarseOp<T> {
    /// The operator `a` on the device. `even_odd`: with the even-odd form (`schur` and the
    /// like) if the coarse lattice has one: no odd extent.
    pub fn new<S: Storage>(
        a: &CoarseOp<S>,
        even_odd: bool,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let (sites, dim) = (a.lattice().num_sites(), a.dim());
        assert!(
            dim <= 1024,
            "a coarse site has at most 1024 complex numbers on the device"
        );
        let reals = |m: &[S]| -> Vec<f64> { m.iter().map(|x| x.load().to_f64()).collect() };
        let (diag, links) = a.blocks();
        debug_assert!({
            let table = crate::solver::preconditioner::multigrid::coarse_neighbors(a.lattice());
            (0..sites).all(|x| table[x] == a.neighbor_sites(x))
        });
        Self::on_lattice(
            a.lattice(),
            DeviceBuffer::<f64>::from_host(&reals(diag))?,
            in_precision(&DeviceBuffer::<f64>::from_host(&reals(links))?)?,
            dim,
            even_odd,
        )
    }

    /// The operator of the blocks (double precision) and links (in the precision `T`), on the
    /// device in the layout of `coarse_apply_kernel`, of the coarse lattice `lat`, with its
    /// tables: the site every hop comes from and the parity of every site. `even_odd` as in
    /// `new`.
    pub(super) fn on_lattice(
        lat: &Arc<Lattice>,
        diag_f64: DeviceBuffer<f64>,
        links: DeviceBuffer<T>,
        dim: usize,
        even_odd: bool,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let sites = lat.num_sites();
        let (neighbor_sites, copies) = if lat.comm.size() == 1 {
            let mut neighbor_sites = vec![0u32; 8 * sites];
            let table = crate::solver::preconditioner::multigrid::coarse_neighbors(lat);
            for (x, hops) in table.iter().enumerate() {
                for (d, y) in hops.iter().enumerate() {
                    neighbor_sites[d * sites + x] = *y as u32;
                }
            }
            (neighbor_sites, None)
        } else {
            CoarseNeighborCopies::tables(lat)?
        };
        let odd: Vec<u32> = (0..sites)
            .map(|x| (lat.global_coords(x).iter().sum::<usize>() % 2) as u32)
            .collect();
        let mut op = Self::from_device_links(
            diag_f64,
            links,
            &neighbor_sites,
            &odd,
            dim,
            even_odd && lat.global.iter().all(|l| l % 2 == 0),
        )?;
        op.neighbor_copies = copies.map(Rc::new);
        Ok(op)
    }

    /// The operator of the blocks `diag_f64` and the links `links_f64` on the device, in the
    /// layout of `coarse_apply_kernel` (`multigrid/coarse_op.cuh`), with the site every hop comes
    /// from (`[direction][site]`) and the parity of every site (1 odd), which is used if
    /// `even_odd`.
    pub(super) fn from_parts(
        diag_f64: DeviceBuffer<f64>,
        links_f64: &DeviceBuffer<f64>,
        neighbor_sites: &[u32],
        odd: &[u32],
        dim: usize,
        even_odd: bool,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        assert!(links_f64.len == 8 * diag_f64.len);
        Self::from_device_links(
            diag_f64,
            in_precision(links_f64)?,
            neighbor_sites,
            odd,
            dim,
            even_odd,
        )
    }

    /// `from_parts` with the links in the precision `T`.
    pub(super) fn from_device_links(
        diag_f64: DeviceBuffer<f64>,
        links: DeviceBuffer<T>,
        neighbor_sites: &[u32],
        odd: &[u32],
        dim: usize,
        even_odd: bool,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let sites = odd.len();
        assert!(diag_f64.len == 2 * sites * dim * dim && links.len == 8 * diag_f64.len);
        assert_eq!(neighbor_sites.len(), 8 * sites);
        // The inverses of the blocks, by Gauss-Jordan elimination in double precision.
        crate::solver::preconditioner::multigrid::count::invert_blocks(sites, dim);
        let inverse = DeviceBuffer::<f64>::uninitialized(diag_f64.len)?;
        let scratch = DeviceBuffer::<f64>::uninitialized(2 * diag_f64.len)?;
        let fail = DeviceTable::from_host(&vec![0; sites])?;
        assert!(dim <= 1024, "blocks_inverse_kernel: dim {dim} above 1024");
        // SAFETY: the blocks of `sites` sites, as many places for the inverses and for the
        // failures, and the scratch the kernel asks for.
        unsafe {
            bridge_cuda_blocks_inverse(
                inverse.ptr,
                diag_f64.ptr,
                scratch.ptr,
                fail.ptr,
                sites as i32,
                dim as i32,
                STREAM,
            );
        }
        launched();
        if let Some(coarse_site) = fail.download(sites)?.into_iter().position(|f| f != 0) {
            return Err(Box::new(MultigridError::SingularCoarseDiagonal {
                coarse_site,
            }));
        }
        // exp/ls16-diag (RUTTICE_REPAIR): the largest |A_xx|_F |A_xx⁻¹|_F over the coarse
        // sites (a bound on the condition number of a block) and the largest |A_xx⁻¹|_F.
        // RUTTICE_BLOCKCOND: the same numbers without the repair.
        if crate::env::switch("RUTTICE_REPAIR") || crate::env::switch("RUTTICE_BLOCKCOND") {
            let (a, b) = (diag_f64.download_raw()?, inverse.download_raw()?);
            let block = 2 * dim * dim;
            let fro = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
            let (mut worst, mut at, mut inv_max) = (0.0f64, 0, 0.0f64);
            for x in 0..sites {
                let (na, nb) = (
                    fro(&a[x * block..(x + 1) * block]),
                    fro(&b[x * block..(x + 1) * block]),
                );
                if na * nb > worst {
                    (worst, at) = (na * nb, x);
                }
                inv_max = inv_max.max(nb);
            }
            eprintln!("repair blocks: {sites} sites of dimension {dim}; largest |A_xx| |A_xx^-1| {worst:.3e} at {at}; largest |A_xx^-1| {inv_max:.3e}");
        }
        Ok(Self {
            diag: in_precision(&diag_f64)?,
            links,
            inverse: in_precision(&inverse)?,
            diag_f64,
            even_odd,
            neighbor_sites: DeviceTable::from_host(neighbor_sites)?,
            odd: DeviceTable::from_host(odd)?,
            tables: (neighbor_sites.to_vec(), odd.to_vec()),
            sites,
            dim,
            neighbor_copies: None,
        })
    }

    pub(super) fn links(&self) -> &DeviceBuffer<T> {
        &self.links
    }

    /// The blocks in the precision `T`, as `coarse_apply_kernel` reads them.
    pub(super) fn diag_in_precision(&self) -> &DeviceBuffer<T> {
        &self.diag
    }

    /// The site every hop of every site comes from (`[direction][site]`), and whether each site
    /// is odd: the tables the device has, as they were made on the host.
    pub(super) fn tables(&self) -> (&[u32], &[u32]) {
        (&self.tables.0, &self.tables.1)
    }

    /// Complex numbers per site.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// The neighbor copies of the lattice, if it is cut between processes.
    pub(super) fn neighbor_copies(&self) -> Option<&Rc<CoarseNeighborCopies>> {
        self.neighbor_copies.as_ref()
    }

    /// The operator with the neighbor copies of its lattice (`CoarseNeighborCopies::tables`, whose table it was
    /// made with).
    pub(super) fn with_neighbor_copies(mut self, copies: Option<Rc<CoarseNeighborCopies>>) -> Self {
        self.neighbor_copies = copies;
        self
    }

    /// Sites of the lattice.
    pub fn sites(&self) -> usize {
        self.sites
    }

    /// The blocks in double precision.
    pub(super) fn diag_f64(&self) -> &DeviceBuffer<f64> {
        &self.diag_f64
    }

    /// Whether the even-odd form is there (`schur` and the like).
    pub fn has_even_odd(&self) -> bool {
        self.even_odd
    }

    /// The inverses of the blocks, for `apply_blocks`.
    pub(crate) fn block_inverses(&self) -> &DeviceBuffer<T> {
        &self.inverse
    }

    /// Checksums of the blocks with the links, and of the inverses of the blocks.
    pub fn checksums(&self) -> Result<(u64, u64), CudaError> {
        let parts = [self.diag.checksum()?, self.links.checksum()?];
        Ok((checksum_of(&parts), self.inverse.checksum()?))
    }

    /// |H_xx|⁻¹ = V |Λ|⁻¹ V† of H = A Γ5, the form of the operator MINRES works on, for
    /// `apply_blocks` (`BlockMap::abs_inverse_of_a_gamma5` on the CPU): by the Jacobi method
    /// in double precision.
    pub fn abs_inverse_of_a_gamma5(&self) -> Result<DeviceBuffer<T>, CudaError> {
        crate::solver::preconditioner::multigrid::count::abs_inverse_blocks(self.sites, self.dim);
        let out = DeviceBuffer::<f64>::uninitialized(self.diag_f64.len)?;
        let scratch = DeviceBuffer::<f64>::uninitialized(2 * self.diag_f64.len)?;
        assert!(
            self.dim <= 1024,
            "the |H|⁻¹ kernels: dim {} above 1024",
            self.dim
        );
        // SAFETY: the blocks of the sites, as many places for the results, and the scratch the
        // kernel asks for.
        unsafe {
            bridge_cuda_blocks_abs_inverse_gamma5(
                out.ptr,
                self.diag_f64.ptr,
                scratch.ptr,
                self.sites as i32,
                self.dim as i32,
                STREAM,
            );
        }
        launched();
        in_precision(&out)
    }

    /// Matrices on the coarse sites, `[site][row][column]`, for `apply_blocks`.
    pub fn blocks(&self, blocks: &[Vec<C64>]) -> Result<DeviceBuffer<T>, CudaError> {
        assert!(
            blocks.len() == self.sites && blocks.iter().all(|b| b.len() == self.dim * self.dim)
        );
        let reals: Vec<f64> = blocks.iter().flatten().flat_map(|z| [z.re, z.im]).collect();
        DeviceBuffer::from_host(&reals)
    }

    /// One pass (`coarse_apply_kernel`): on the sites of `parity`,
    /// `out = [M] (base + A d ± Σ B h)`, the other sites zero.
    #[allow(clippy::too_many_arguments)]
    fn pass(
        &self,
        out: &mut DeviceCoarse<T>,
        parity: i32,
        base: Option<&DeviceCoarse<T>>,
        diag_of: Option<&DeviceCoarse<T>>,
        hops_of: Option<(&DeviceCoarse<T>, bool)>,
        matrices: Option<&DeviceBuffer<T>>,
        gamma5: bool,
    ) {
        assert!((out.sites, out.dim) == (self.sites, self.dim));
        // The kernel reads the matrices two columns at a time.
        assert!(
            self.dim.is_multiple_of(2),
            "coarse_apply needs an even dimension"
        );
        let field = |f: Option<&DeviceCoarse<T>>| match f {
            Some(f) => {
                assert!(f.same_shape(out));
                f.data.ptr.cast_const()
            }
            None => std::ptr::null(),
        };
        // `meter`: a dim × dim complex matrix on a vector is 8 dim² flops; every matrix of a
        // site read once, each vector it acts on (eight neighbors for the hops) and the result.
        let sites = if parity == ALL {
            self.sites
        } else {
            self.sites / 2
        } as f64;
        let n_matrices = [diag_of.is_some(), matrices.is_some()]
            .iter()
            .filter(|m| **m)
            .count() as f64
            + if hops_of.is_some() { 8.0 } else { 0.0 };
        let read = [base.is_some(), diag_of.is_some()]
            .iter()
            .filter(|f| **f)
            .count() as f64
            + if hops_of.is_some() { 8.0 } else { 0.0 };
        let (d, v, size) = (
            self.dim as f64,
            out.vectors as f64,
            std::mem::size_of::<T>(),
        );
        let flops = 8.0 * d * d * n_matrices * sites * v;
        let bytes = (2.0 * d * d * n_matrices + 2.0 * d * (read + 1.0) * v) * sites * size as f64;
        crate::meter::add(crate::meter::Work::Coarse, size, flops, bytes);
        // On several processes the hops read the neighbor copies of the field they act on.
        if let (Some(copies), Some((h, minus))) = (&self.neighbor_copies, hops_of) {
            let received = copies.of(h);
            let sizes = [
                self.sites as i32,
                self.dim as i32,
                parity,
                i32::from(minus),
                i32::from(gamma5),
                out.vectors as i32,
            ];
            // SAFETY: as below; the neighbor copies a coarse field of `neighbor_copy_sites` sites with the vectors of
            // `h`, which the tables index from `sites` on.
            unsafe {
                T::coarse_apply_comm(
                    out.data.ptr,
                    field(base),
                    field(diag_of),
                    h.data.ptr.cast_const(),
                    self.diag.ptr,
                    self.links.ptr,
                    matrices.map_or(std::ptr::null(), |m| m.ptr.cast_const()),
                    self.neighbor_sites.ptr,
                    self.odd.ptr,
                    sizes,
                    received.ptr.cast_const(),
                    copies.neighbor_copy_sites as i32,
                );
            }
            return;
        }
        // SAFETY: fields of the shape of `out`, which is none of them (it is borrowed
        // mutably), the matrices and tables of this lattice; null pointers are not read.
        unsafe {
            T::coarse_apply(
                out.data.ptr,
                field(base),
                field(diag_of),
                field(hops_of.map(|(h, _)| h)),
                self.diag.ptr,
                self.links.ptr,
                matrices.map_or(std::ptr::null(), |m| m.ptr.cast_const()),
                self.neighbor_sites.ptr,
                self.odd.ptr,
                self.sites as i32,
                self.dim as i32,
                parity,
                i32::from(hops_of.is_some_and(|(_, minus)| minus)),
                i32::from(gamma5),
                out.vectors as i32,
            );
        }
    }

    /// `out = D_c inp`, or `Γ5 D_c Γ5 inp`, its adjoint.
    pub fn apply(&self, out: &mut DeviceCoarse<T>, inp: &DeviceCoarse<T>, gamma5: bool) {
        self.pass(out, ALL, None, Some(inp), Some((inp, false)), None, gamma5);
    }

    /// `out = M inp` site by site, for matrices of `blocks`.
    pub fn apply_blocks(
        &self,
        out: &mut DeviceCoarse<T>,
        inp: &DeviceCoarse<T>,
        blocks: &DeviceBuffer<T>,
    ) {
        self.pass(out, ALL, Some(inp), None, None, Some(blocks), false);
    }

    /// `v = Γ5 v`: −1 on the second half of the components of a site.
    pub fn gamma5(&self, v: &mut DeviceCoarse<T>) {
        assert!((v.sites, v.dim) == (self.sites, self.dim));
        crate::solver::preconditioner::multigrid::count::copy(
            v.lattice() * v.vectors / 2,
            std::mem::size_of::<T>(),
        );
        // SAFETY: a field of this lattice.
        unsafe {
            T::coarse_gamma5(
                v.data.ptr,
                self.sites as i32,
                self.dim as i32,
                v.vectors as i32,
            )
        };
    }

    /// `out = S inp`, the Schur complement on the even sites (`CoarseOp::schur`); `odd` is
    /// scratch.
    pub fn schur(
        &self,
        out: &mut DeviceCoarse<T>,
        inp: &DeviceCoarse<T>,
        odd: &mut DeviceCoarse<T>,
    ) {
        crate::fit(odd, inp);
        self.pass(
            odd,
            ODD,
            None,
            None,
            Some((inp, false)),
            Some(&self.inverse),
            false,
        );
        self.pass(out, EVEN, None, Some(inp), Some((odd, true)), None, false);
    }

    /// `out = g_e − B_eo A_oo⁻¹ g_o`, the right-hand side of the Schur system for `D_c c = g`.
    pub fn schur_source(
        &self,
        out: &mut DeviceCoarse<T>,
        g: &DeviceCoarse<T>,
        odd: &mut DeviceCoarse<T>,
    ) {
        crate::fit(odd, g);
        self.pass(odd, ODD, Some(g), None, None, Some(&self.inverse), false);
        self.pass(out, EVEN, Some(g), None, Some((odd, true)), None, false);
    }

    /// `c` holds c_e and gets `c_o = A_oo⁻¹ (g_o − B_oe c_e)` added.
    pub fn schur_solution(
        &self,
        c: &mut DeviceCoarse<T>,
        g: &DeviceCoarse<T>,
        odd: &mut DeviceCoarse<T>,
    ) {
        crate::fit(odd, g);
        self.pass(
            odd,
            ODD,
            Some(g),
            None,
            Some((c, true)),
            Some(&self.inverse),
            false,
        );
        c.axpy(&vec![C64::new(1.0, 0.0); c.vectors], odd);
    }

    /// `out = A_ee⁻¹ inp` on the even sites, zero on the odd ones.
    pub fn even_block_inverse(&self, out: &mut DeviceCoarse<T>, inp: &DeviceCoarse<T>) {
        self.pass(out, EVEN, Some(inp), None, None, Some(&self.inverse), false);
    }
}

impl<T: DeviceReal> CoarseOperator<DeviceCoarse<T>> for DeviceCoarseOp<T> {
    fn has_even_odd(&self) -> bool {
        DeviceCoarseOp::has_even_odd(self)
    }
    fn mult(&self, out: &mut DeviceCoarse<T>, inp: &DeviceCoarse<T>) {
        self.apply(out, inp, false);
    }
    fn mult_hermitian(&self, out: &mut DeviceCoarse<T>, inp: &DeviceCoarse<T>) {
        self.apply(out, inp, true);
        DeviceCoarseOp::gamma5(self, out);
    }
    fn gamma5(&self, v: &mut DeviceCoarse<T>) {
        DeviceCoarseOp::gamma5(self, v);
    }
    fn schur(&self, out: &mut DeviceCoarse<T>, inp: &DeviceCoarse<T>, odd: &mut DeviceCoarse<T>) {
        DeviceCoarseOp::schur(self, out, inp, odd);
    }
    fn schur_source(
        &self,
        out: &mut DeviceCoarse<T>,
        g: &DeviceCoarse<T>,
        odd: &mut DeviceCoarse<T>,
    ) {
        DeviceCoarseOp::schur_source(self, out, g, odd);
    }
    fn schur_solution(
        &self,
        c: &mut DeviceCoarse<T>,
        g: &DeviceCoarse<T>,
        odd: &mut DeviceCoarse<T>,
    ) {
        DeviceCoarseOp::schur_solution(self, c, g, odd);
    }
    fn even_part(&self, out: &mut DeviceCoarse<T>, inp: &DeviceCoarse<T>) {
        self.pass(out, EVEN, Some(inp), None, None, None, false);
    }
    fn even_block_inverse(&self, out: &mut DeviceCoarse<T>, inp: &DeviceCoarse<T>) {
        DeviceCoarseOp::even_block_inverse(self, out, inp);
    }
    type SiteBlocks = DeviceBuffer<T>;
    fn shape(&self) -> (usize, usize) {
        (self.sites, self.dim)
    }
    fn field_from(
        &self,
        vectors: usize,
        value: &dyn Fn(usize, usize, usize) -> C64,
    ) -> Result<DeviceCoarse<T>, MultigridError> {
        let (sites, dim) = (self.sites, self.dim);
        let values: Vec<C64> = (0..vectors * sites * dim)
            .map(|i| value(i / (sites * dim), i / dim % sites, i % dim))
            .collect();
        let f64s = DeviceCoarse::<f64>::from_complex(sites, dim, &values).map_err(backend)?;
        let mut out = DeviceCoarse::<T>::zeros(sites, dim, vectors).map_err(backend)?;
        out.convert_from(&f64s);
        Ok(out)
    }
    fn values_of(&self, c: &DeviceCoarse<T>) -> Result<Vec<C64>, MultigridError> {
        assert!((c.sites, c.dim) == (self.sites, self.dim));
        let mut f64s = DeviceCoarse::<f64>::zeros(c.sites, c.dim, c.vectors).map_err(backend)?;
        f64s.convert_from(c);
        f64s.to_complex().map_err(backend)
    }
    fn site_blocks(&self, blocks: Vec<Vec<C64>>) -> Result<DeviceBuffer<T>, MultigridError> {
        self.blocks(&blocks).map_err(backend)
    }
    fn apply_site_blocks(
        &self,
        out: &mut DeviceCoarse<T>,
        inp: &DeviceCoarse<T>,
        blocks: &DeviceBuffer<T>,
    ) {
        self.apply_blocks(out, inp, blocks);
    }
}

/// A device error as an error of the multigrid.
fn backend(e: CudaError) -> MultigridError {
    MultigridError::Backend(e.to_string())
}

impl<T: DeviceReal> Transfer<DeviceSpinor<T>, DeviceCoarse<T>> for DeviceBasis {
    fn coarse_field(&self, vectors: usize) -> DeviceCoarse<T> {
        DeviceBasis::coarse_field(self, vectors)
    }
    fn restrict(&self, coarse: &mut DeviceCoarse<T>, fine: &DeviceSpinor<T>) {
        DeviceBasis::restrict(self, coarse, fine);
    }
    fn prolong(&self, fine: &mut DeviceSpinor<T>, coarse: &DeviceCoarse<T>) {
        DeviceBasis::prolong(self, fine, coarse);
    }
}

/// exp/ls16-diag: vector `v` of a host field of several, as a field of one.
fn one_vector(h: &Field<f64, crate::Spinor>, v: usize, ls: usize) -> Field<f64, crate::Spinor> {
    let mut out = Field::<f64, crate::Spinor>::with_shape(h.lattice(), SPINOR, ls, 1, 1);
    let len = SPINOR * ls;
    for x in 0..h.num_sites() {
        out.site_mut(0, x)
            .copy_from_slice(&h.site(0, x)[v * len..(v + 1) * len]);
    }
    out
}

/// exp/ls16-diag: `orig` with its (block, chirality) pieces replaced by those of `w` on the
/// pieces that hold the fraction `f` of |w|², the largest first; chirality by Γ5 = R ⊗ γ5.
fn repair_mix(
    agg: &Aggregation,
    ls: usize,
    orig: &Field<f64, crate::Spinor>,
    w: &Field<f64, crate::Spinor>,
    f: f64,
    pieces: f64,
    k: usize,
) -> Field<f64, crate::Spinor> {
    let g5 = Dirac::GAMMA5;
    // The ± chirality part of the spinor at (x, s): ½ (ψ(s) ± γ5 ψ(Ls − 1 − s)).
    let part = |h: &Field<f64, crate::Spinor>, x: usize, s: usize, sign: f64| -> [f64; SPINOR] {
        let site = h.site(0, x);
        let (a, b) = (
            &site[s * SPINOR..(s + 1) * SPINOR],
            &site[(ls - 1 - s) * SPINOR..(ls - s) * SPINOR],
        );
        let mut out = [0.0; SPINOR];
        for spin in 0..4 {
            for c in 0..3 {
                let kk = 2 * (c + 3 * g5.col[spin]);
                let z = g5.val[spin].times(crate::kernel::Cplx::new(b[kk], b[kk + 1]));
                let o = 2 * (c + 3 * spin);
                out[o] = 0.5 * (a[o] + sign * z.re);
                out[o + 1] = 0.5 * (a[o + 1] + sign * z.im);
            }
        }
        out
    };
    let blocks = agg.coarse_lattice().num_sites();
    let mut energy = vec![0.0f64; 2 * blocks];
    for x in 0..w.num_sites() {
        let b = agg.coarse_site(x);
        for s in 0..ls {
            for (ci, sign) in [(0, 1.0), (1, -1.0)] {
                energy[2 * b + ci] += part(w, x, s, sign).iter().map(|v| v * v).sum::<f64>();
            }
        }
    }
    let total: f64 = energy.iter().sum();
    let mut order: Vec<usize> = (0..energy.len()).collect();
    order.sort_by(|&a, &b| energy[b].total_cmp(&energy[a]).then(a.cmp(&b)));
    let mut chosen = vec![false; energy.len()];
    let (mut acc, mut count) = (0.0, 0);
    for &p in &order {
        if acc >= f * total || count as f64 >= pieces {
            break;
        }
        chosen[p] = true;
        acc += energy[p];
        count += 1;
    }
    let last = match count {
        0 => 0.0,
        _ => energy[order[count - 1]],
    };
    eprintln!(
        "repair mix {k}: {count} of {} (block, chirality) pieces replaced; their |w|² from {:.3e} to {:.3e} of the total",
        energy.len(),
        last / total,
        energy[order[0]] / total
    );
    let mut out = one_vector(orig, 0, ls);
    for x in 0..w.num_sites() {
        let b = agg.coarse_site(x);
        for s in 0..ls {
            let mut spinor = [0.0; SPINOR];
            for (ci, sign) in [(0, 1.0), (1, -1.0)] {
                let from = if chosen[2 * b + ci] { w } else { orig };
                let p = part(from, x, s, sign);
                for (o, v) in spinor.iter_mut().zip(p) {
                    *o += v;
                }
            }
            out.site_mut(0, x)[s * SPINOR..(s + 1) * SPINOR].copy_from_slice(&spinor);
        }
    }
    out
}

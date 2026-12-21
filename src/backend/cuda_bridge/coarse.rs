//! The fields of the coarse lattice of the multigrid on the device. The prolongation P is in
//! `interpolation.rs`, the coarse operators in `coarse_op.rs` and the copies of the neighbors'
//! sites of a cut coarse lattice in `coarse_neighbor_copies.rs`.

use super::*;
use crate::kernel::{Number, Real};
use crate::solver::preconditioner::multigrid::MultigridError;
use crate::{Coarse, ConvertFrom, Storage, Vector, C64};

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
    pub(super) fn lattice(&self) -> usize {
        2 * self.sites * self.dim
    }

    pub(super) fn reals_of(sites: usize, dim: usize) -> usize {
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

    /// `values.len() / (sites dim)` vectors from the host,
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

    /// The vectors on the host in the order of `from_complex`.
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

/// A device error as an error of the multigrid.
pub(super) fn backend(e: CudaError) -> MultigridError {
    MultigridError::Backend(e.to_string())
}

//! Spinor fields on the device.

use super::*;
use crate::fermion::SplitParity;
use crate::{ConvertFrom, EvenOddIndex, Half, Parity, Sites, Spinor, Vector, C64};

/// Where component `c` of the spinor at `s` of site `x` is, with `ls` spinors per site: the
/// `ls` spinors of a block of sites are one after the other.
#[inline]
fn at_fifth(c: usize, s: usize, x: usize, ls: usize) -> usize {
    (((x / W) * ls + s) * SPINOR + c) * W + x % W
}

/// The reals of a host buffer that the threads of a loop write, each its own (`upload`).
struct Scatter<T>(*mut T);

// SAFETY: the threads write different reals of one buffer (see `upload`).
unsafe impl<T: Send> Sync for Scatter<T> {}

impl<T> Scatter<T> {
    /// # Safety
    /// `i` is in the buffer, and no other thread writes or reads real `i` meanwhile.
    unsafe fn put(&self, i: usize, value: T) {
        self.0.add(i).write(value);
    }
}

/// Where the site `full` of the whole lattice is in the field of its parity.
fn in_half(full: usize, nx: usize) -> usize {
    (full % nx) / 2 + (nx / 2) * (full / nx)
}

/// Spinor fields of reals `T` on the device, `vectors` of them one after the other, each with
/// `ls` spinors per site: on the whole lattice, or on the sites of one parity, site
/// (x, y, z, t) of it at x/2 + (nx/2)(y + ny (z + nz t)).
pub struct DeviceSpinor<T = f64> {
    pub(super) data: DeviceBuffer<T>,
    pub(super) lat: Arc<Lattice>,
    pub(super) ls: usize,
    pub(super) parity: Option<Parity>,
    pub(super) vectors: usize,
}

impl<T: DeviceReal> DeviceSpinor<T> {
    /// The local sums of a reduction summed over the processes (nothing on one).
    fn sum(&self, x: &mut [f64]) {
        if self.lat.comm.size() > 1 {
            self.lat.comm.sum(x);
        }
    }

    fn sum_complex(&self, x: &mut [C64]) {
        if self.lat.comm.size() > 1 {
            let mut reals: Vec<f64> = x.iter().flat_map(|z| [z.re, z.im]).collect();
            self.lat.comm.sum(&mut reals);
            for (z, r) in x.iter_mut().zip(reals.as_chunks::<2>().0) {
                *z = C64::new(r[0], r[1]);
            }
        }
    }

    /// Zero fields on the whole lattice (`parity` none) or on one parity.
    fn new(
        lat: &Arc<Lattice>,
        ls: usize,
        parity: Option<Parity>,
        vectors: usize,
    ) -> Result<Self, CudaError> {
        assert!(ls > 0);
        let sites = match parity {
            None => lat.num_sites(),
            Some(_) => {
                assert!(lat.local[0].is_multiple_of(2), "an odd extent in x");
                lat.num_sites() / 2
            }
        };
        // The kernels index a vector with an int (field_layout.cuh).
        let floats = padded(sites) * ls * SPINOR;
        assert!(
            floats <= i32::MAX as usize,
            "one vector of {floats} reals ({sites} sites, Ls {ls}) is past the 2^31 the device \
             kernels index; split the lattice over more processes"
        );
        Ok(Self {
            data: DeviceBuffer::zeros(vectors * padded(sites) * ls * SPINOR)?,
            lat: lat.clone(),
            ls,
            parity,
            vectors,
        })
    }

    /// A field of four-dimensional spinors.
    pub fn zeros(lat: &Arc<Lattice>) -> Result<Self, CudaError> {
        Self::new(lat, 1, None, 1)
    }

    /// A field with `ls` spinors per site.
    pub fn zeros_fifth(lat: &Arc<Lattice>, ls: usize) -> Result<Self, CudaError> {
        Self::new(lat, ls, None, 1)
    }

    /// A field with `ls` spinors per site on the sites of `parity`.
    pub fn zeros_half(lat: &Arc<Lattice>, ls: usize, parity: Parity) -> Result<Self, CudaError> {
        Self::new(lat, ls, Some(parity), 1)
    }

    /// The shape of fields with `ls` spinors per site on the sites of `parity`: a set of no
    /// vectors, which takes no memory on the device. For `zeros_with`, and as the `like` of
    /// work fields that fit themselves to what they are given.
    pub fn shape_half(lat: &Arc<Lattice>, ls: usize, parity: Parity) -> Result<Self, CudaError> {
        Self::new(lat, ls, Some(parity), 0)
    }

    /// exp/ls16-diag: the shape of this field (no vectors) in the precision `U`.
    pub(crate) fn shape_in<U: DeviceReal>(&self) -> Result<DeviceSpinor<U>, CudaError> {
        DeviceSpinor::<U>::new(&self.lat, self.ls, self.parity, 0)
    }

    /// The fields of `psi` on the device, the host site `sites[x]` at `place(x)` there.
    fn upload<S: Sites>(
        psi: &Field<f64, Spinor, S>,
        parity: Option<Parity>,
        place: impl Fn(usize) -> usize + Sync,
    ) -> Result<Self, CudaError> {
        use rayon::prelude::*;
        let (lat, ls, vectors) = (psi.lattice(), psi.ls(), psi.num_vectors());
        let mut out = Self::new(lat, ls, parity, vectors)?;
        let one = out.reals();
        // The reals in the order of the device and its precision, the padding zero; the sites
        // in parallel (16 vectors on 24³×48, Ls 8: 10⁹ reals, 9.5 s on one thread).
        let mut host = vec![T::default(); out.data.len];
        let len = host.len();
        let to = Scatter(host.as_mut_ptr());
        (0..psi.num_sites()).into_par_iter().for_each(|h| {
            let x = place(h);
            // A site of the host field: its vectors one after the other, the `ls` spinors of
            // each together.
            for (k, spinor) in psi.site(0, h).as_chunks::<SPINOR>().0.iter().enumerate() {
                let (v, s) = (k / ls, k % ls);
                for (c, value) in spinor.iter().enumerate() {
                    let i = v * one + at_fifth(c, s, x, ls);
                    assert!(i < len);
                    // SAFETY: `i` is in `host` (asserted), which lives until after the loop;
                    // `place` is one to one and so is `at_fifth` over (c, s, x), so no two
                    // sites write the same real and nothing reads `host` during the loop.
                    unsafe { to.put(i, T::from_f64(*value)) };
                }
            }
        });
        out.data = DeviceBuffer::upload(&host)?;
        Ok(out)
    }

    /// The fields back on the host, as `upload` took them.
    fn download<S: Sites>(
        &self,
        psi: &mut Field<f64, Spinor, S>,
        place: impl Fn(usize) -> usize,
    ) -> Result<(), CudaError> {
        let host = self.data.download()?;
        let (ls, one) = (self.ls, self.reals());
        for h in 0..psi.num_sites() {
            let x = place(h);
            let site = psi.site_mut(0, h).as_chunks_mut::<SPINOR>().0;
            for (k, spinor) in site.iter_mut().enumerate() {
                let (v, s) = (k / ls, k % ls);
                for (c, value) in spinor.iter_mut().enumerate() {
                    *value = host[v * one + at_fifth(c, s, x, ls)];
                }
            }
        }
        Ok(())
    }

    /// The fields of `psi` (the usual layout) on the device.
    pub fn from_host(psi: &Field<f64, Spinor>) -> Result<Self, CudaError> {
        Self::upload(psi, None, |x| x)
    }

    /// The fields back on the host.
    pub fn to_host(&self) -> Result<Field<f64, Spinor>, CudaError> {
        assert!(self.parity.is_none(), "a field on one parity");
        let mut psi = Field::<f64, Spinor>::with_shape(&self.lat, SPINOR, self.ls, self.vectors, 1);
        self.download(&mut psi, |x| x)?;
        Ok(psi)
    }

    /// The fields of `psi` on the sites of one parity, numbered by `index`, on the device.
    pub fn from_host_half(
        psi: &Field<f64, Spinor, Half>,
        index: &EvenOddIndex,
    ) -> Result<Self, CudaError> {
        let (parity, nx) = (psi.parity(), psi.lattice().local[0]);
        let full = index.full_sites(parity);
        Self::upload(psi, Some(parity), |h| in_half(full[h] as usize, nx))
    }

    /// Fields on one parity back on the host, numbered by `index`.
    pub fn to_host_half(
        &self,
        index: &EvenOddIndex,
    ) -> Result<Field<f64, Spinor, Half>, CudaError> {
        let parity = self.parity.expect("a field on one parity");
        let mut psi =
            Field::<f64, Spinor, Half>::with_shape(&self.lat, SPINOR, self.ls, self.vectors, 1);
        psi.set_parity(parity);
        let (full, nx) = (index.full_sites(parity), self.lat.local[0]);
        self.download(&mut psi, |h| in_half(full[h] as usize, nx))?;
        Ok(psi)
    }

    /// exp/ls16-diag: of the first vector, the share of |ψ|² at each s, the largest |ψ_x|²
    /// of a site over the mean, and the participation ratio (Σ_x n_x)² / (N Σ_x n_x²) of the
    /// N sites (1 for a field spread evenly, about k/N for one on k sites).
    pub(crate) fn diag_profile(&self) -> Result<(Vec<f64>, f64, f64), CudaError> {
        let host = self.data.download()?;
        let (ls, n) = (self.ls, self.sites());
        let mut by_s = vec![0.0; ls];
        let mut by_site = vec![0.0; n];
        for x in 0..n {
            for s in 0..ls {
                for c in 0..SPINOR {
                    let v = host[at_fifth(c, s, x, ls)];
                    by_s[s] += v * v;
                    by_site[x] += v * v;
                }
            }
        }
        let total: f64 = by_s.iter().sum();
        by_s.iter_mut().for_each(|v| *v /= total);
        let mean = total / n as f64;
        let max = by_site.iter().cloned().fold(0.0, f64::max);
        let sq: f64 = by_site.iter().map(|v| v * v).sum();
        Ok((by_s, max / mean, total * total / (n as f64 * sq)))
    }

    /// exp/ls16-diag: a copy with the spinors of the slices s with `!keep(s)` set to zero.
    pub(crate) fn only_slices(&self, keep: impl Fn(usize) -> bool) -> Result<Self, CudaError> {
        let mut host = self.data.download()?;
        let (ls, n, one) = (self.ls, self.sites(), self.reals());
        for v in 0..self.vectors {
            for x in 0..n {
                for s in (0..ls).filter(|&s| !keep(s)) {
                    for c in 0..SPINOR {
                        host[v * one + at_fifth(c, s, x, ls)] = 0.0;
                    }
                }
            }
        }
        let mut out = Self::new(&self.lat, ls, self.parity, self.vectors)?;
        out.data = DeviceBuffer::from_host(&host)?;
        Ok(out)
    }

    /// Spinors per site.
    pub fn ls(&self) -> usize {
        self.ls
    }

    /// The parity of the sites of the field; `None` on the whole lattice.
    pub fn parity(&self) -> Option<Parity> {
        self.parity
    }

    /// Sites of the field (not counting the padding).
    pub(super) fn sites(&self) -> usize {
        self.lat.num_sites() / if self.parity.is_some() { 2 } else { 1 }
    }

    /// Reals of the lattice in one vector: 24 a spinor, the padding of the last block left out
    /// (what the work report counts).
    pub(super) fn lattice(&self) -> usize {
        self.sites() * 24 * self.ls
    }

    /// Reals of one vector on the device.
    fn reals(&self) -> usize {
        self.data.len / self.vectors
    }

    /// Whether the field is on the lattice of `like`, with `ls` spinors per site, on the
    /// whole lattice (`None`) or on `parity`.
    pub(super) fn is(&self, like: &Self, ls: usize, parity: Option<Parity>) -> bool {
        Arc::ptr_eq(&self.lat, &like.lat) && self.ls == ls && self.parity == parity
    }
}

impl<T: DeviceReal> DeviceSpinor<T> {
    /// A checksum of the reals of the fields, padding included, to compare runs bit by bit.
    pub fn checksum(&self) -> Result<u64, CudaError> {
        self.data.checksum()
    }

    /// The fields to the host, to make room on the device.
    pub(crate) fn stash(self) -> Result<Stashed<T>, CudaError> {
        let mut host = PinnedHost::new(self.data.len)?;
        self.data.download_into(&mut host)?;
        Ok(Stashed {
            host,
            lat: self.lat.clone(),
            ls: self.ls,
            parity: self.parity,
            vectors: self.vectors,
        })
    }
}

/// A field of the device parks on the host (`DeviceSpinor::stash`).
impl<T: DeviceReal> crate::field::park::Park for DeviceSpinor<T> {
    type Parked = Stashed<T>;
    fn park(self) -> Result<Stashed<T>, Box<dyn std::error::Error>> {
        Ok(self.stash()?)
    }
    fn restore(parked: &Stashed<T>) -> Result<Self, Box<dyn std::error::Error>> {
        Ok(parked.restore()?)
    }
    fn unpark(parked: Stashed<T>) -> Result<Self, Box<dyn std::error::Error>> {
        Ok(parked.restore()?)
    }
}

/// Fields kept on the host as they are on the device, while the device needs the room
/// (`DeviceSpinor::stash`): back all at once or one vector at a time. The bootstrap moves its
/// vectors through here every round, so they wait in pinned memory (`PinnedHost`).
pub struct Stashed<T> {
    host: PinnedHost<T>,
    lat: Arc<Lattice>,
    ls: usize,
    parity: Option<Parity>,
    vectors: usize,
}

impl<T: DeviceReal> Stashed<T> {
    pub fn num_vectors(&self) -> usize {
        self.vectors
    }

    /// Reals of one vector.
    fn one(&self) -> usize {
        self.host.len() / self.vectors
    }

    pub(crate) fn ls(&self) -> usize {
        self.ls
    }

    pub(crate) fn parity(&self) -> Option<Parity> {
        self.parity
    }

    pub(crate) fn lattice(&self) -> &Arc<Lattice> {
        &self.lat
    }

    /// The vectors `range` on the device.
    pub(crate) fn part(&self, range: std::ops::Range<usize>) -> Result<DeviceSpinor<T>, CudaError> {
        let one = self.one();
        Ok(DeviceSpinor {
            data: DeviceBuffer::upload(&self.host[range.start * one..range.end * one])?,
            lat: self.lat.clone(),
            ls: self.ls,
            parity: self.parity,
            vectors: range.len(),
        })
    }

    /// All the fields on the device again.
    pub(crate) fn restore(&self) -> Result<DeviceSpinor<T>, CudaError> {
        self.part(0..self.vectors)
    }

    /// Vector `j` on the device.
    pub fn vector(&self, j: usize) -> Result<DeviceSpinor<T>, CudaError> {
        self.part(j..j + 1)
    }

    /// Vector `j` = the one vector of `v`.
    pub(crate) fn set_vector(&mut self, j: usize, v: &DeviceSpinor<T>) -> Result<(), CudaError> {
        let one = self.one();
        assert!(v.vectors == 1 && v.data.len == one && v.parity == self.parity);
        v.data
            .download_into(&mut self.host[j * one..(j + 1) * one])?;
        Ok(())
    }
}

/// The padding of a field is zero and stays zero under these operations.
impl<T: DeviceReal> Vector for DeviceSpinor<T> {
    fn num_vectors(&self) -> usize {
        self.vectors
    }

    fn zeros_like(&self) -> Self {
        self.zeros_with(self.vectors)
    }

    fn zeros_with(&self, num_vectors: usize) -> Self {
        must(Self::new(&self.lat, self.ls, self.parity, num_vectors))
    }

    fn select(&self, which: &[usize]) -> Self {
        let out = self.zeros_with(which.len());
        columns::select(&out.data, &self.data, self.vectors, which, self.lattice());
        out
    }

    fn assign(&mut self, which: &[usize], from: &Self) {
        assert!(from.vectors == which.len() && self.reals() == from.reals());
        columns::assign(&self.data, self.vectors, which, &from.data, self.lattice());
    }

    fn same_shape(&self, x: &Self) -> bool {
        Arc::ptr_eq(&self.lat, &x.lat) && self.ls == x.ls && self.data.len == x.data.len
    }

    fn copy_from(&mut self, x: &Self) {
        assert!(self.same_shape(x));
        let (vectors, lattice) = (self.vectors, self.lattice());
        columns::copy(&mut self.data, &x.data, vectors, lattice);
        self.parity = x.parity;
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
        self.parity = x.parity;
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
        self.parity = x.parity;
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

impl<T: DeviceReal> crate::Subspace for DeviceSpinor<T> {
    /// In place; for more vectors than the kernel takes, into a second set (one more set on
    /// the device while it runs).
    fn rotate(&mut self, c: &[C64]) {
        let n = self.vectors;
        assert_eq!(c.len(), n * n);
        if n <= columns::ROTATE_VECTORS {
            return columns::rotate(&self.data, n, c, self.lattice());
        }
        let out = self.zeros_like();
        columns::combine(&out.data, &self.data, n, c, self.lattice());
        *self = out;
    }

    /// All the pairs in one reduction (`columns::gram`), no vector copied.
    fn gram(&self, y: &Self) -> Vec<C64> {
        assert!(Arc::ptr_eq(&self.lat, &y.lat) && self.ls == y.ls && self.parity == y.parity);
        let mut g = columns::gram(&self.data, self.vectors, &y.data, y.vectors, self.lattice());
        self.sum_complex(&mut g);
        g
    }
}

/// From one precision to another, on the device.
impl<T: DeviceReal, U: DeviceReal> ConvertFrom<DeviceSpinor<U>> for DeviceSpinor<T> {
    fn convert_from(&mut self, src: &DeviceSpinor<U>) {
        assert!(Arc::ptr_eq(&self.lat, &src.lat) && self.ls == src.ls);
        crate::solver::preconditioner::multigrid::count::copy(
            self.lattice() * self.vectors,
            std::mem::size_of::<T>(),
        );
        cast(&mut self.data, &src.data);
        self.parity = src.parity;
    }
}

/// How a field on the device splits into its two parities (for `solve_even_odd`).
pub struct DeviceParities;

impl DeviceParities {
    /// Copies the part of `full` on the parity of `half` out of it (`to_half`), or into it.
    fn copy<T: DeviceReal>(half: &DeviceSpinor<T>, full: &DeviceSpinor<T>, to_half: bool) {
        let parity = half.parity.expect("a field on one parity");
        assert!(full.is(half, half.ls, None), "not the same lattice and Ls");
        assert_eq!(half.vectors, full.vectors, "another number of vectors");
        let geometry = geometry(&full.lat, [Boundary::Periodic; ND], full.ls);
        crate::solver::preconditioner::multigrid::count::copy(
            half.lattice() * half.vectors,
            std::mem::size_of::<T>(),
        );
        // SAFETY: the fields hold the sites of one parity and of the whole lattice with the same
        // `ls` and as many vectors; the kernel writes one of them and reads the other.
        unsafe {
            T::even_odd_copy(
                half.data.ptr,
                full.data.ptr,
                &geometry,
                parity.index() as i32,
                i32::from(to_half),
                full.vectors as i32,
            );
        }
    }
}

impl<T: DeviceReal> SplitParity<DeviceSpinor<T>, DeviceSpinor<T>> for DeviceParities {
    fn half_like(&self, like: &DeviceSpinor<T>, parity: Parity) -> DeviceSpinor<T> {
        must(DeviceSpinor::new(
            &like.lat,
            like.ls,
            Some(parity),
            like.vectors,
        ))
    }

    fn extract(&self, half: &mut DeviceSpinor<T>, full: &DeviceSpinor<T>, parity: Parity) {
        half.parity = Some(parity);
        Self::copy(half, full, true);
    }

    fn insert(&self, full: &mut DeviceSpinor<T>, half: &DeviceSpinor<T>) {
        Self::copy(half, full, false);
    }
}

/// `lifted_vectors` from the copy on the host: a chunk of the vectors on the device at a time.
impl<T: DeviceReal> crate::solver::preconditioner::multigrid::LiftSource<DeviceSpinor<T>>
    for Stashed<T>
{
    fn count(&self) -> usize {
        self.vectors
    }
    fn chunk(&self, range: std::ops::Range<usize>) -> DeviceSpinor<T> {
        must(self.part(range))
    }
}

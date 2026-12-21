//! The Möbius domain-wall operator on the device.
//!
//! In the notation of `fermion::mdwf`, with H the hops of the Wilson kernel times (4 − M5),
//! the plain operator is `D = C + H B`, `D† = C† + B† H†`, with the part within a site
//! `C = d+ + d− Y` and `B = b − c Y`. With Neff's α (`set_alpha`) the operator is `D Q`.
//!
//! C, B, Q, their inverses, adjoints and products act within a site, on the fifth dimension
//! and the chirality only: each is a matrix (`FifthMatrix`), the products are made on the
//! host, and one matrix product on the device applies any of them (`gemm`; in double precision
//! on the tensor cores). So `(C Q)⁻¹` is one pass, and so is `(C Q)†⁻¹ (B Q)†` after the
//! adjoint hops.

use super::exchange::CommExchange;
use super::wilson::{gamma5, scratch};
use super::*;
use crate::fermion::{
    inverse_hops_twice_of, Dagger, EvenOdd, FermionOp, MdwfParams, Then, Variant,
};
use crate::kernel::NC;
use crate::solver::preconditioner::multigrid::{CoarseOp, NeffQ};
use crate::{Parity, Vector};
use std::rc::Rc;

extern "C" {
    fn bridge_cuda_fifth_gemm_tf32_f32(
        out: *mut f32,
        inp: *const f32,
        from: *const f32,
        matrix: *const f32,
        sites: i32,
        ls: i32,
        stream: *mut c_void,
    );
}

thread_local! {
    /// exp/ls16-diag (RUTTICE_DSYM_PV): the quark mass of the last quark coarse operator built.
    static QUARK_MASS: std::cell::Cell<f64> = const { std::cell::Cell::new(f64::NAN) };
}

/// An operator within a site that acts on the fifth dimension and the chirality:
/// `Σ_s' (plus_ss' P+ + minus_ss' P−)`, the two Ls × Ls matrices row after row. P± are
/// orthogonal projectors that commute with the fifth dimension, so such operators multiply,
/// invert and take adjoints matrix by matrix.
#[derive(Clone)]
struct FifthMatrix {
    ls: usize,
    plus: Vec<f64>,
    minus: Vec<f64>,
}

impl FifthMatrix {
    /// `a + y Y` at mass `mass`: `(Y ψ)_s = −P− ψ_{s+1} − P+ ψ_{s−1}`, with +m in the place of
    /// −1 across the walls. Y takes P+ from below and P− from above.
    fn linear(ls: usize, a: f64, y: f64, mass: f64) -> Self {
        let (mut plus, mut minus) = (vec![0.0; ls * ls], vec![0.0; ls * ls]);
        for s in 0..ls {
            plus[s * ls + s] = a;
            minus[s * ls + s] = a;
            let (below, above) = ((s + ls - 1) % ls, (s + 1) % ls);
            plus[s * ls + below] += y * if s == 0 { mass } else { -1.0 };
            minus[s * ls + above] += y * if s == ls - 1 { mass } else { -1.0 };
        }
        Self { ls, plus, minus }
    }

    /// Neff's Q: Q_0 = P− + α P+, Q_s = α inside, Q_(Ls−1) = P+ + α P−.
    fn q(ls: usize, alpha: f64) -> Self {
        let (mut plus, mut minus) = (vec![0.0; ls * ls], vec![0.0; ls * ls]);
        for s in 0..ls {
            plus[s * ls + s] = if s == ls - 1 { 1.0 } else { alpha };
            minus[s * ls + s] = if s == 0 { 1.0 } else { alpha };
        }
        Self { ls, plus, minus }
    }

    /// `self · other`.
    fn times(&self, other: &Self) -> Self {
        let ls = self.ls;
        let product = |a: &[f64], b: &[f64]| {
            let mut c = vec![0.0; ls * ls];
            for i in 0..ls {
                for k in 0..ls {
                    for j in 0..ls {
                        c[i * ls + j] += a[i * ls + k] * b[k * ls + j];
                    }
                }
            }
            c
        };
        Self {
            ls,
            plus: product(&self.plus, &other.plus),
            minus: product(&self.minus, &other.minus),
        }
    }

    fn adjoint(&self) -> Self {
        let ls = self.ls;
        let transpose =
            |a: &[f64]| -> Vec<f64> { (0..ls * ls).map(|k| a[(k % ls) * ls + k / ls]).collect() };
        Self {
            ls,
            plus: transpose(&self.plus),
            minus: transpose(&self.minus),
        }
    }

    /// The inverse, by Gauss-Jordan elimination with pivoting; a zero pivot is an operator
    /// that is singular within a site.
    fn inverse(&self) -> Self {
        let ls = self.ls;
        let invert = |a: &[f64]| {
            let mut a = a.to_vec();
            let mut inv = vec![0.0; ls * ls];
            for i in 0..ls {
                inv[i * ls + i] = 1.0;
            }
            for k in 0..ls {
                let pivot = (k..ls)
                    .max_by(|&i, &j| a[i * ls + k].abs().total_cmp(&a[j * ls + k].abs()))
                    .expect("at least one row");
                assert!(
                    a[pivot * ls + k] != 0.0,
                    "the part of the operator within a site is singular"
                );
                for j in 0..ls {
                    a.swap(k * ls + j, pivot * ls + j);
                    inv.swap(k * ls + j, pivot * ls + j);
                }
                let scale = 1.0 / a[k * ls + k];
                for j in 0..ls {
                    a[k * ls + j] *= scale;
                    inv[k * ls + j] *= scale;
                }
                for i in (0..ls).filter(|&i| i != k) {
                    let factor = a[i * ls + k];
                    for j in 0..ls {
                        a[i * ls + j] -= factor * a[k * ls + j];
                        inv[i * ls + j] -= factor * inv[k * ls + j];
                    }
                }
            }
            inv
        };
        Self {
            ls,
            plus: invert(&self.plus),
            minus: invert(&self.minus),
        }
    }

    /// The matrix the kernel takes (`fifth_gemm.cuh`), on the device: on the rows 2 s + h of a
    /// block, h = 0 the upper and 1 the lower spin components. γ5 exchanges the two, so
    /// P± = (1 ± γ5)/2 give (plus + minus)/2 between rows of the same h and (plus − minus)/2
    /// between the others. Rows padded to a multiple of 8, columns to a multiple of 4.
    fn on_device<T: DeviceReal>(&self) -> Result<DeviceBuffer<T>, CudaError> {
        let ls = self.ls;
        let (rows, columns) = ((2 * ls).div_ceil(8) * 8, (2 * ls).div_ceil(4) * 4);
        let mut m = vec![0.0; rows * columns];
        for i in 0..ls {
            for j in 0..ls {
                let (p, q) = (self.plus[i * ls + j], self.minus[i * ls + j]);
                for (h, k) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    m[(2 * i + h) * columns + 2 * j + k] = 0.5 * if h == k { p + q } else { p - q };
                }
            }
        }
        DeviceBuffer::from_host(&m)
    }
}

/// The matrices of an operator with Neff's α, on the device. `[_; 2]`: the operator and its
/// adjoint (`Dagger::No`, `Dagger::Yes`).
struct Matrices<T> {
    /// The part within a site, `C Q`.
    diag: [DeviceBuffer<T>; 2],
    /// Its inverse.
    inv: [DeviceBuffer<T>; 2],
    /// `B Q`, what the hops act on. Without α the hop kernel makes `B ψ` as it reads.
    pre: Option<DeviceBuffer<T>>,
    /// `B Q (C Q)⁻¹ = B C⁻¹`: the inverse within a site followed by what the next hops act on,
    /// for two hops of `D^(α)` in a row (`inverse_hops_twice`), with or without α.
    pre_inv: DeviceBuffer<T>,
    /// `(B Q)†`, what follows the adjoint hops.
    post: DeviceBuffer<T>,
    /// `(C Q)†⁻¹ (B Q)†`: the adjoint hop followed by the inverse within the site.
    inv_post: DeviceBuffer<T>,
    /// Q and Q⁻¹.
    q: [DeviceBuffer<T>; 2],
    /// The unit matrix: hops with nothing after them through the kernel of `hops_then` (two
    /// blocks an SM, the field subtracted from read early) rather than the plain hop kernel.
    unit: DeviceBuffer<T>,
}

impl<T: DeviceReal> Matrices<T> {
    fn new(params: &MdwfParams, alpha: f64) -> Result<Self, CudaError> {
        let MdwfParams {
            ls, m5, mass, b, c, ..
        } = *params;
        let height = 4.0 - m5;
        let q = FifthMatrix::q(ls, alpha);
        let diag = FifthMatrix::linear(ls, 1.0 + b * height, 1.0 - c * height, mass).times(&q);
        let pre = FifthMatrix::linear(ls, b, -c, mass).times(&q);
        let (inv, post) = (diag.inverse(), pre.adjoint());
        Ok(Self {
            diag: [diag.on_device()?, diag.adjoint().on_device()?],
            inv: [inv.on_device()?, inv.adjoint().on_device()?],
            pre: if alpha == 1.0 {
                None
            } else {
                Some(pre.on_device()?)
            },
            pre_inv: pre.times(&inv).on_device()?,
            inv_post: inv.adjoint().times(&post).on_device()?,
            post: post.on_device()?,
            q: [q.on_device()?, q.inverse().on_device()?],
            unit: FifthMatrix::linear(ls, 1.0, 0.0, mass).on_device()?,
        })
    }
}

pub struct CudaMdwf<T = f64> {
    params: MdwfParams,
    geometry: Geometry,
    /// Shared by the operators made with `on_the_links_of`.
    gauge: Rc<DeviceGauge<T>>,
    /// Neff's α (1: the plain operator).
    alpha: f64,
    matrices: Matrices<T>,
    /// The matrix products in TF32 (`set_tf32`); single precision only.
    tf32: bool,
    /// The exchanges of the hops on several processes; none on one.
    exchange: Option<Rc<CommExchange<T>>>,
}

impl CudaMdwf<f32> {
    /// The matrix products of the fifth dimension on the tensor cores, which in single
    /// precision is TF32: the matrix and the field rounded to ten bits of mantissa, a relative
    /// error of 1e-3. For an operator whose result is corrected afterwards (a smoother, the
    /// inner solve of a mixed-precision one), never for one whose result is kept. The hops
    /// with a product in the same pass (`EvenOdd::hop_then`) stay exact.
    pub fn set_tf32(&mut self, on: bool) {
        self.tf32 = on;
    }
}

impl<T> CudaMdwf<T> {
    /// The parameters of the operator, as `Mdwf::params`.
    pub fn params(&self) -> &MdwfParams {
        &self.params
    }
}

/// Scratch fields of `CudaMdwf`, made on first use.
pub type Work<T> = [Option<DeviceSpinor<T>>; 2];

impl<T: DeviceReal> CudaMdwf<T> {
    /// `out = Γ5 inp`, Γ5 = γ5 R, on the sites `inp` has (as `Mdwf::mult_gamma5_on`).
    pub fn mult_gamma5_on(&self, out: &mut DeviceSpinor<T>, inp: &DeviceSpinor<T>) {
        assert_eq!(inp.ls, self.params.ls, "the field has another Ls");
        gamma5(out, inp, true);
    }

    pub fn new(lat: &Arc<Lattice>, params: MdwfParams) -> Result<Self, CudaError> {
        assert!(
            (2..=MAX_LS).contains(&params.ls),
            "the fifth dimension must have between 2 and {MAX_LS} sites"
        );
        Ok(Self {
            params,
            geometry: geometry(lat, params.boundary, params.ls),
            gauge: Rc::new(DeviceGauge::new(lat)?),
            alpha: 1.0,
            matrices: Matrices::new(&params, 1.0)?,
            tf32: false,
            exchange: CommExchange::of(lat, params.boundary),
        })
    }

    /// The operator of the parameters `params` on the links of `other`, which the two share on
    /// the device from then on (until `set_gauge` gives one of them links of its own).
    pub fn on_the_links_of(other: &Self, params: MdwfParams) -> Result<Self, CudaError> {
        assert!(
            (2..=MAX_LS).contains(&params.ls),
            "the fifth dimension must have between 2 and {MAX_LS} sites"
        );
        let mut geometry = geometry(&other.gauge.lat, params.boundary, params.ls);
        geometry.link_rows = other.geometry.link_rows;
        Ok(Self {
            params,
            geometry,
            gauge: other.gauge.clone(),
            alpha: 1.0,
            matrices: Matrices::new(&params, 1.0)?,
            tf32: false,
            exchange: CommExchange::of(&other.gauge.lat, params.boundary),
        })
    }

    /// The operator of `params` on the links of `other` in the precision `T` (converted on the
    /// device, into links of its own): the single-precision operator of a cycle whose outer
    /// solver is in double precision.
    pub(crate) fn converted_from<U: DeviceReal>(
        other: &CudaMdwf<U>,
        params: MdwfParams,
    ) -> Result<Self, CudaError> {
        assert!(
            (2..=MAX_LS).contains(&params.ls),
            "the fifth dimension must have between 2 and {MAX_LS} sites"
        );
        let mut geometry = geometry(&other.gauge.lat, params.boundary, params.ls);
        geometry.link_rows = other.geometry.link_rows;
        let mut links = DeviceBuffer::<T>::uninitialized(other.gauge.links.len)?;
        // Storing the links of an operator is not counted (nor on the CPU).
        super::cast(&mut links, &other.gauge.links);
        Ok(Self {
            params,
            geometry,
            gauge: Rc::new(DeviceGauge {
                lat: other.gauge.lat.clone(),
                links,
                rows: other.gauge.rows,
            }),
            alpha: 1.0,
            matrices: Matrices::new(&params, 1.0)?,
            tf32: false,
            exchange: CommExchange::of(&other.gauge.lat, params.boundary),
        })
    }

    /// `set_gauge` with links that are on the device already (smeared there, say), kept whole.
    pub fn set_gauge_on_device(&mut self, u: &DeviceLinks) -> Result<(), GaugeError> {
        if Rc::get_mut(&mut self.gauge).is_none() {
            self.gauge = Rc::new(must(DeviceGauge::new(&self.gauge.lat)));
        }
        let gauge = Rc::get_mut(&mut self.gauge).expect("its own links");
        gauge.set_on_device(u, &mut self.geometry)
    }

    /// Whether `self` and `other` share the same gauge links on the device.
    pub(super) fn shares_links(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.gauge, &other.gauge)
    }

    /// Neff's form D^(α) = D Q; 1 is the plain operator.
    pub fn set_alpha(&mut self, alpha: f64) {
        assert!(alpha > 0.0, "α must be positive");
        if self.alpha == alpha {
            return;
        }
        self.alpha = alpha;
        self.matrices = must(Matrices::new(&self.params, alpha));
    }

    pub fn alpha(&self) -> f64 {
        self.alpha
    }

    /// `out = M inp`, or `from − M inp`, for a matrix of `Matrices`: one pass, on the whole
    /// lattice or on one parity, of all the vectors (which are whole blocks of the device
    /// layout one after the other, so the kernel sees more blocks).
    fn gemm(
        &self,
        out: &mut DeviceSpinor<T>,
        inp: &DeviceSpinor<T>,
        matrix: &DeviceBuffer<T>,
        from: Option<&DeviceSpinor<T>>,
    ) {
        assert!(out.same_shape(inp) && inp.ls == self.params.ls);
        out.parity = inp.parity;
        let from = match from {
            Some(f) => {
                assert!(f.same_shape(inp) && f.parity == inp.parity);
                f.data.ptr.cast_const()
            }
            None => std::ptr::null(),
        };
        // An Ls × Ls matrix on the 12 complex numbers of every spinor of the fifth dimension.
        let ls = inp.ls as f64;
        let spinors = if from.is_null() { 2.0 } else { 3.0 };
        count_fine::<T>(inp.sites(), inp.ls * inp.vectors, 96.0 * ls, spinors, 0.0);
        let sites = (inp.vectors * padded(inp.sites())) as i32;
        if self.tf32 {
            // SAFETY: as below; `tf32` is set on an operator in single precision only, so the
            // reals are `f32`.
            unsafe {
                bridge_cuda_fifth_gemm_tf32_f32(
                    out.data.ptr.cast(),
                    inp.data.ptr.cast(),
                    from.cast(),
                    matrix.ptr.cast_const().cast(),
                    sites,
                    inp.ls as i32,
                    STREAM,
                );
            }
            return;
        }
        // SAFETY: the buffers hold the same sites with `ls` spinors each (padded to blocks),
        // `out` is none of the inputs (it is borrowed mutably), the matrix is the padded one
        // of this `ls`, and a null `from` is not read.
        unsafe {
            T::fifth_gemm(
                out.data.ptr,
                inp.data.ptr,
                from,
                matrix.ptr,
                sites,
                inp.ls as i32,
            );
        }
    }

    /// `out = Q inp`, or `Q⁻¹ inp`: Q_0 = P− + α P+, Q_s = α inside, Q_(Ls−1) = P+ + α P−.
    /// The solution of D x = b is x = Q x^(α) for D^(α) x^(α) = b.
    pub fn mult_q(&self, out: &mut DeviceSpinor<T>, inp: &DeviceSpinor<T>, inverse: bool) {
        self.gemm(out, inp, &self.matrices.q[usize::from(inverse)], None);
    }

    /// `out = [from −] H (b − c Y) inp`, or with `H†`, for the given b and c: on the whole
    /// lattice, or `out` on the sites of parity `to` and `inp` on the others.
    fn hops(
        &self,
        out: &mut DeviceSpinor<T>,
        inp: &DeviceSpinor<T>,
        from: Option<&DeviceSpinor<T>>,
        (b, c): (f64, f64),
        dagger: bool,
        to: Option<Parity>,
    ) {
        let fifth = FifthInHops {
            mass: self.params.mass,
            b,
            c,
        };
        hops(
            (&*self.gauge, &self.geometry, self.exchange.as_deref()),
            out,
            inp,
            from,
            None,
            0.5,
            fifth,
            dagger,
            to,
        );
    }

    /// `out = [from −] M H (b − c Y) inp`, or with `H†`, M a matrix of `Matrices`: the hops and
    /// the product in one pass, the result of the hops in the shared memory of the kernel;
    /// through `scratch` in two if the spinors of a block do not fit there.
    #[allow(clippy::too_many_arguments)]
    fn hops_then(
        &self,
        scratch: &mut DeviceSpinor<T>,
        out: &mut DeviceSpinor<T>,
        inp: &DeviceSpinor<T>,
        from: Option<&DeviceSpinor<T>>,
        (b, c): (f64, f64),
        dagger: bool,
        to: Parity,
        matrix: &DeviceBuffer<T>,
    ) {
        let ls = self.params.ls;
        assert!(inp.is(out, ls, Some(to.flip())) && out.ls == ls);
        assert_eq!(out.data.len, inp.data.len);
        out.parity = Some(to);
        let from_ptr = match from {
            Some(f) => {
                assert!(f.is(out, ls, Some(to)) && f.data.len == out.data.len);
                f.data.ptr.cast_const()
            }
            None => std::ptr::null(),
        };
        if let Some(exchange) = self.exchange.as_deref() {
            if T::hop_gemm_fits(ls) {
                count_hops(&self.geometry, inp, from.is_some(), 96.0 * ls as f64, 0.0);
                let gauge = self.gauge.links.ptr.cast_const();
                let fifth = [self.params.mass, b, c];
                // The faces of `inp` travel while the bulk is computed, then the boundary.
                exchange.around(
                    &self.geometry,
                    gauge,
                    inp,
                    Some(to),
                    fifth,
                    dagger,
                    |info, part| {
                        // SAFETY: as for `hop_gemm` below, which this shape fits; the buffers of
                        // `info` are those of this output.
                        unsafe {
                            T::hop_gemm_comm(
                                out.data.ptr,
                                inp.data.ptr,
                                gauge,
                                from_ptr,
                                matrix.ptr,
                                &self.geometry,
                                fifth,
                                i32::from(dagger),
                                to.index() as i32,
                                inp.vectors as i32,
                                info,
                                part,
                            );
                        }
                    },
                );
            } else {
                self.hops(scratch, inp, None, (b, c), dagger, Some(to));
                self.gemm(out, scratch, matrix, from);
            }
            return;
        }
        // SAFETY: the spinor buffers hold the sites of one parity each, as the kernel is told;
        // the links are those of the whole lattice; `out` is not `inp`; the matrix is the
        // padded one of this `ls`; a null `from` is not read.
        let done = unsafe {
            T::hop_gemm(
                out.data.ptr,
                inp.data.ptr,
                self.gauge.links.ptr,
                from_ptr,
                matrix.ptr,
                &self.geometry,
                self.params.mass,
                b,
                c,
                i32::from(dagger),
                to.index() as i32,
                inp.vectors as i32,
            )
        };
        if done {
            count_hops(&self.geometry, inp, from.is_some(), 96.0 * ls as f64, 0.0);
        } else {
            self.hops(scratch, inp, None, (b, c), dagger, Some(to));
            self.gemm(out, scratch, matrix, from);
        }
    }

    /// `out = [from −] H B Q inp`: the hops of the operator onto `to` (the whole lattice for
    /// `None`). Without α one pass, B made as the hops read; with α through `t`.
    fn hop_forward(
        &self,
        t: &mut Option<DeviceSpinor<T>>,
        out: &mut DeviceSpinor<T>,
        inp: &DeviceSpinor<T>,
        from: Option<&DeviceSpinor<T>>,
        to: Option<Parity>,
    ) {
        match &self.matrices.pre {
            None => self.hops(out, inp, from, (self.params.b, self.params.c), false, to),
            Some(pre) => {
                let t = scratch(t, inp);
                self.gemm(t, inp, pre, None);
                self.hops(out, t, from, (1.0, 0.0), false, to);
            }
        }
    }

    /// The five-dimensional right-hand side for a four-dimensional source η (`eta`, one spinor
    /// per site): `out = D₋ b`, b = P+ η at s = 0 and P− η at s = Ls−1, D₋ = 1 − c W (minus
    /// the D₋ of Brower, Neff and Orginos), as `Mdwf::source_5d`. With H the hops, `D₋ b = (1 − c (4 − M5)) b − c H b`.
    pub fn source_5d(&self, work: &mut Work<T>, out: &mut DeviceSpinor<T>, eta: &DeviceSpinor<T>) {
        let MdwfParams { ls, m5, c, .. } = self.params;
        assert!(eta.is(out, 1, None) && out.ls == ls && out.vectors == eta.vectors);
        out.parity = None;
        let [b, from] = work;
        let (b, from) = (scratch(b, out), scratch(from, out));
        b.set_zero();
        b.parity = None;
        // The projections P± η onto the two walls.
        crate::solver::preconditioner::multigrid::count::copy(
            eta.lattice() * eta.vectors,
            std::mem::size_of::<T>(),
        );
        // SAFETY: a field of one spinor per site and one of `ls`, on the same lattice with as
        // many vectors.
        unsafe {
            T::mdwf_walls(
                b.data.ptr,
                eta.data.ptr,
                eta.sites() as i32,
                ls as i32,
                ls as i32 - 1,
                0,
                0,
                eta.vectors as i32,
            );
        }
        from.copy_from(b);
        from.scale(&vec![1.0 - c * (4.0 - m5); from.vectors]);
        self.hops(out, b, Some(from), (c, 0.0), false, None);
    }

    /// `out = P− ψ_minus + P+ ψ_plus`, a field of one spinor per site.
    fn walls_to_4d(
        &self,
        out: &mut DeviceSpinor<T>,
        psi: &DeviceSpinor<T>,
        (minus, plus): (usize, usize),
    ) {
        let ls = self.params.ls;
        assert!(psi.is(out, ls, None) && out.is(psi, 1, None) && out.vectors == psi.vectors);
        crate::solver::preconditioner::multigrid::count::copy(
            out.lattice() * out.vectors,
            std::mem::size_of::<T>(),
        );
        // SAFETY: as in `source_5d`.
        unsafe {
            T::mdwf_walls(
                out.data.ptr,
                psi.data.ptr,
                psi.sites() as i32,
                ls as i32,
                minus as i32,
                plus as i32,
                1,
                psi.vectors as i32,
            );
        }
    }

    /// The four-dimensional quark field `q = P− ψ_0 + P+ ψ_(Ls−1)` of a solution ψ of the plain
    /// operator (`x = Q x^(α)` for D^(α)).
    pub fn propagator_4d(&self, out: &mut DeviceSpinor<T>, psi: &DeviceSpinor<T>) {
        self.walls_to_4d(out, psi, (0, self.params.ls - 1));
    }

    /// The field at the middle of the fifth dimension, `P− ψ_(Ls/2) + P+ ψ_(Ls/2−1)`.
    pub fn midpoint_4d(&self, out: &mut DeviceSpinor<T>, psi: &DeviceSpinor<T>) {
        let ls = self.params.ls;
        assert!(ls.is_multiple_of(2), "the midpoint needs an even Ls");
        self.walls_to_4d(out, psi, (ls / 2, ls / 2 - 1));
    }

    /// The coarse operator `P† D P` of this operator (plain: without Neff's α) on the host, as
    /// `CoarseOp::build` makes it on the CPU: `coarse_blocks`, brought to the host once.
    pub fn coarse_operator(&self, basis: &DeviceBasis) -> Result<CoarseOp<f64>, CudaError> {
        let basis = match crate::env::split() && self.params.mass == 1.0 {
            true => basis.pv_basis(),
            false => basis,
        };
        let (diag, links) = self.coarse_blocks::<f64>(basis)?;
        Ok(CoarseOp::from_parts(
            &basis.coarse,
            basis.coarse_dim(),
            diag.download()?,
            links.download()?,
        ))
    }

    /// The same coarse operator as it is used, on the device in the precision `CT`: made there
    /// and kept there (what `DeviceCoarseOp::new` of `coarse_operator` gives, without bringing
    /// the matrices to the host and back). `even_odd` as in `DeviceCoarseOp::new`.
    pub fn coarse_operator_on_device<CT: DeviceReal>(
        &self,
        basis: &DeviceBasis,
        even_odd: bool,
    ) -> Result<DeviceCoarseOp<CT>, Box<dyn std::error::Error>> {
        // exp/ls16-diag (RUTTICE_SPLIT): the Pauli-Villars operator on P_v, of its dimension.
        let basis = match crate::env::split() && self.params.mass == 1.0 {
            true => basis.pv_basis(),
            false => basis,
        };
        let (diag, links) = self.coarse_blocks::<CT>(basis)?;
        DeviceCoarseOp::on_lattice(&basis.coarse, diag, links, basis.coarse_dim(), even_odd)
    }

    /// The blocks (double precision) and the links (in the precision `L`) of P† D P on the
    /// device (`coarse::coarse_blocks`): the part of D within a site is C, the hops those of
    /// `b − c Y`.
    fn coarse_blocks<L: DeviceReal>(
        &self,
        basis: &DeviceBasis,
    ) -> Result<(DeviceBuffer<f64>, DeviceBuffer<L>), CudaError> {
        assert!(
            self.alpha == 1.0,
            "the coarse operator is that of the plain operator"
        );
        let MdwfParams {
            ls, m5, mass, b, c, ..
        } = self.params;
        // exp/ls16-diag (RUTTICE_SPLIT): the Pauli-Villars coarse operator on P_v.
        let basis = match crate::env::split() && mass == 1.0 {
            true => basis.pv_basis(),
            false => basis,
        };
        if self.dsym() {
            // D_sym = [(1 + Y) B⁻¹ + (4 − M5)] − ½ K: the hop with b = 1, c = 0.
            let mut site = FifthMatrix::linear(ls, 1.0, 1.0, mass).times(&self.dsym_b().inverse());
            for s in 0..ls {
                site.plus[s * ls + s] += 4.0 - m5;
                site.minus[s * ls + s] += 4.0 - m5;
            }
            let site = site.on_device::<T>()?;
            QUARK_MASS.with(|m| m.set(mass));
            return super::coarse::coarse_blocks(
                basis,
                (&*self.gauge, &self.geometry, self.exchange.as_deref()),
                [0.5, mass, 1.0, 0.0],
                &|out: &mut DeviceSpinor<T>, inp: &DeviceSpinor<T>| {
                    self.gemm(out, inp, &site, None)
                },
            );
        }
        // exp/ls16-diag (RUTTICE_DSYM_PV): for the Pauli-Villars operator B = P† D_PV R P with
        // R = B_PV⁻¹ B⁻† (B of the quark mass), so that σ3 B σ3 = P† D_PV,sym† B⁻¹ P.
        let pre = match self.dsym_pv() {
            true => {
                let quark = QUARK_MASS.with(|m| m.get());
                assert!(
                    quark.is_finite(),
                    "the quark coarse operator is built first"
                );
                let r = FifthMatrix::linear(ls, b, -c, mass)
                    .inverse()
                    .times(&FifthMatrix::linear(ls, b, -c, quark).inverse().adjoint());
                Some(r.on_device::<T>()?)
            }
            false => None,
        };
        // exp/ls16-diag (RUTTICE_DL): the quark coarse operator P† B5 D P.
        let post = match self.dl() {
            true => Some(self.dsym_b().on_device::<T>()?),
            false => None,
        };
        let pre_fn = pre.as_ref().map(|r| {
            move |out: &mut DeviceSpinor<T>, inp: &DeviceSpinor<T>| self.gemm(out, inp, r, None)
        });
        super::coarse::coarse_blocks_pre(
            basis,
            (&*self.gauge, &self.geometry, self.exchange.as_deref()),
            [0.5, mass, b, c],
            &|out: &mut DeviceSpinor<T>, inp: &DeviceSpinor<T>| {
                self.gemm(out, inp, &self.matrices.diag[0], None)
            },
            pre_fn
                .as_ref()
                .map(|f| f as &dyn Fn(&mut DeviceSpinor<T>, &DeviceSpinor<T>)),
            post.as_ref(),
        )
    }

    /// `out = D inp` of the plain operator, without Neff's Q whatever α is, on the whole lattice
    /// in one pass and with no field besides the two.
    pub(crate) fn mult_plain(&self, out: &mut DeviceSpinor<T>, inp: &DeviceSpinor<T>) {
        self.one_pass(out, inp);
    }

    /// `out = D inp` of the plain operator on the whole lattice, in one pass.
    fn one_pass(&self, out: &mut DeviceSpinor<T>, inp: &DeviceSpinor<T>) {
        let ls = self.params.ls;
        assert!(inp.is(out, ls, None) && out.is(inp, ls, None) && out.same_shape(inp));
        let params = MdwfKernelParams {
            m5: self.params.m5,
            mass: self.params.mass,
            alpha: 1.0,
            b5: self.params.b,
            c5: self.params.c,
        };
        let gauge = self.gauge.links.ptr.cast_const();
        // Bridge++'s count of the operator; eight neighbors, the spinor itself and the result.
        let flops = (464 * NC + 240) as f64;
        count_fine::<T>(
            inp.sites(),
            ls * inp.vectors,
            flops,
            10.0,
            hop_link_reals(&self.geometry),
        );
        let Some(exchange) = &self.exchange else {
            // SAFETY: as in `CudaWilson::apply`, the spinor buffers holding `ls` spinors per site.
            unsafe {
                T::mdwf_dslash(
                    out.data.ptr,
                    inp.data.ptr,
                    gauge,
                    &self.geometry,
                    &params,
                    inp.vectors as i32,
                );
            }
            return;
        };
        let fifth = [self.params.mass, self.params.b, self.params.c];
        exchange.around(
            &self.geometry,
            gauge,
            inp,
            None,
            fifth,
            false,
            |info, computed_sites| {
                // SAFETY: as above; the buffers of `info` are those of this output.
                unsafe {
                    T::dslash_comm(
                        out.data.ptr,
                        inp.data.ptr,
                        gauge,
                        &self.geometry,
                        &params,
                        inp.vectors as i32,
                        info,
                        computed_sites,
                    );
                }
            },
        );
    }
}

/// The even-odd blocks of D Q, in four dimensions (all `ls` spinors of a site have its
/// parity): the hops `H_pq B Q` and the part within a site `C Q`.
impl<T: DeviceReal> EvenOdd<DeviceSpinor<T>> for CudaMdwf<T> {
    type Work = Work<T>;

    fn even_odd_work(&self) -> Self::Work {
        [None, None]
    }

    fn hop(
        &self,
        work: &mut Self::Work,
        out: &mut DeviceSpinor<T>,
        inp: &DeviceSpinor<T>,
        to: Parity,
        dagger: Dagger,
    ) {
        let [h, t] = work;
        match dagger {
            Dagger::No => self.hop_forward(t, out, inp, None, Some(to)),
            // ((B Q)†) H†
            Dagger::Yes => {
                let h = scratch(h, out);
                self.hops_then(h, out, inp, None, (1.0, 0.0), true, to, &self.matrices.post);
            }
        }
    }

    fn diag(
        &self,
        _work: &mut Self::Work,
        out: &mut DeviceSpinor<T>,
        inp: &DeviceSpinor<T>,
        parity: Parity,
        dagger: Dagger,
    ) {
        assert_eq!(inp.parity, Some(parity));
        let m = &self.matrices.diag[usize::from(dagger == Dagger::Yes)];
        self.gemm(out, inp, m, None);
    }

    /// Exactly: the inverse of `C Q` in the fifth dimension is a matrix.
    fn diag_inv(
        &self,
        _work: &mut Self::Work,
        out: &mut DeviceSpinor<T>,
        inp: &DeviceSpinor<T>,
        parity: Parity,
        dagger: Dagger,
    ) {
        assert_eq!(inp.parity, Some(parity));
        let m = &self.matrices.inv[usize::from(dagger == Dagger::Yes)];
        self.gemm(out, inp, m, None);
    }

    /// The hops, then one matrix product for all that follows them within the site: `(C Q)⁻¹`,
    /// or after the adjoint hops `(B Q)†` and `(C Q)†⁻¹` as one matrix, with the subtraction.
    fn hop_then(
        &self,
        work: &mut Self::Work,
        out: &mut DeviceSpinor<T>,
        inp: &DeviceSpinor<T>,
        to: Parity,
        dagger: Dagger,
        then: Then<'_, DeviceSpinor<T>>,
        scratch: &mut DeviceSpinor<T>,
    ) {
        let [_, t] = work;
        scratch.parity = Some(to);
        match (dagger, then.site_inv) {
            // Without C⁻¹ after the hops the unit matrix: the kernel of `hops_then`, not the
            // plain hop kernel.
            (Dagger::No, site_inv) => {
                let m = if site_inv {
                    &self.matrices.inv[0]
                } else {
                    &self.matrices.unit
                };
                match &self.matrices.pre {
                    None => {
                        let bc = (self.params.b, self.params.c);
                        self.hops_then(scratch, out, inp, then.from, bc, false, to, m);
                    }
                    Some(pre) => {
                        let t = super::wilson::scratch(t, inp);
                        self.gemm(t, inp, pre, None);
                        self.hops_then(scratch, out, t, then.from, (1.0, 0.0), false, to, m);
                    }
                }
            }
            (Dagger::Yes, site_inv) => {
                let m = if site_inv {
                    &self.matrices.inv_post
                } else {
                    &self.matrices.post
                };
                self.hops_then(scratch, out, inp, then.from, (1.0, 0.0), true, to, m);
            }
        }
    }

    /// `B Q (C Q)_o⁻¹ = B C_o⁻¹`, so the matrix the second hops act on goes into the product
    /// after the first, `inp − (C Q)_e⁻¹ H B C_o⁻¹ H B Q inp`. With α one pass over the fields
    /// fewer than two `hop_then` (each with `B Q` before its hops); without, the second hops
    /// read one spinor of a neighbor instead of three (B made as they read: s and s ± 1).
    /// The adjoint: two `hop_then`, which have B† in their products already.
    fn inverse_hops_twice(
        &self,
        work: &mut Self::Work,
        (o1, o2, e): (
            &mut DeviceSpinor<T>,
            &mut DeviceSpinor<T>,
            &mut DeviceSpinor<T>,
        ),
        out: &mut DeviceSpinor<T>,
        inp: &DeviceSpinor<T>,
        dagger: Dagger,
    ) {
        if dagger == Dagger::Yes {
            return inverse_hops_twice_of(self, work, (o1, o2, e), out, inp, dagger);
        }
        let (odd, even) = (Parity::Odd, Parity::Even);
        let pre_inv = &self.matrices.pre_inv;
        o1.parity = Some(odd);
        match &self.matrices.pre {
            Some(pre) => {
                let [_, t] = work;
                let t = super::wilson::scratch(t, inp);
                self.gemm(t, inp, pre, None);
                self.hops_then(o1, o2, t, None, (1.0, 0.0), false, odd, pre_inv);
            }
            None => {
                let bc = (self.params.b, self.params.c);
                self.hops_then(o1, o2, inp, None, bc, false, odd, pre_inv);
            }
        }
        e.parity = Some(even);
        let inv = &self.matrices.inv[0];
        self.hops_then(e, out, o2, Some(inp), (1.0, 0.0), false, even, inv);
    }
}

impl<T: DeviceReal> FermionOp<DeviceSpinor<T>> for CudaMdwf<T> {
    type Work = Work<T>;

    fn work(&self) -> Self::Work {
        [None, None]
    }

    fn set_gauge(&mut self, u: &Field<f64, Gauge>) -> Result<(), GaugeError> {
        if Rc::get_mut(&mut self.gauge).is_none() {
            self.gauge = Rc::new(must(DeviceGauge::new(&self.gauge.lat)));
        }
        let gauge = Rc::get_mut(&mut self.gauge).expect("its own links");
        gauge.set(u, &mut self.geometry)
    }

    fn mult(
        &self,
        work: &mut Self::Work,
        out: &mut DeviceSpinor<T>,
        inp: &DeviceSpinor<T>,
        variant: Variant,
    ) {
        let [h, t] = work;
        let has_alpha = self.alpha != 1.0;
        // D Q
        let forward = |t: &mut Option<DeviceSpinor<T>>, out: &mut DeviceSpinor<T>| {
            if has_alpha {
                let t = scratch(t, inp);
                self.mult_q(t, inp, false);
                self.one_pass(out, t);
            } else {
                self.one_pass(out, inp);
            }
        };
        match variant {
            Variant::D => forward(t, out),
            // Q D†, D† = C† + B† H†
            Variant::Dagger => {
                let MdwfParams {
                    ls, m5, b, c, mass, ..
                } = self.params;
                let height = 4.0 - m5;
                let h = scratch(h, inp);
                self.hops(h, inp, None, (1.0, 0.0), true, None);
                // The plain D† inp = (d+ + d− Y†) inp + (b − c Y†) h.
                let plain = |dst: &mut DeviceSpinor<T>| {
                    assert!(dst.same_shape(inp));
                    dst.parity = None;
                    count_fine::<T>(inp.sites(), ls * inp.vectors, 120.0, 3.0, 0.0);
                    // SAFETY: buffers of the same shape, the output none of the inputs.
                    unsafe {
                        T::mdwf_fifth(
                            dst.data.ptr,
                            inp.data.ptr,
                            1.0 + b * height,
                            1.0 - c * height,
                            h.data.ptr,
                            b,
                            -c,
                            (inp.vectors * padded(inp.sites())) as i32,
                            ls as i32,
                            mass,
                            1,
                        );
                    }
                };
                if has_alpha {
                    let t = scratch(t, inp);
                    plain(t);
                    self.mult_q(out, t, false);
                } else {
                    plain(out);
                }
            }
            // Γ5 D Q
            Variant::Gamma5D => {
                let d = scratch(h, inp);
                forward(t, d);
                gamma5(out, d, true);
            }
        }
    }

    /// The count Bridge++ uses for its domain-wall operator, `(464 Nc + 240) Ls`.
    fn flops_per_site(&self) -> usize {
        (464 * NC + 240) * self.params.ls
    }
}

impl<T: DeviceReal> NeffQ<DeviceSpinor<T>> for CudaMdwf<T> {
    fn mult_q(&self, out: &mut DeviceSpinor<T>, inp: &DeviceSpinor<T>, inverse: bool) {
        CudaMdwf::mult_q(self, out, inp, inverse);
    }
    fn site_parameters(&self) -> [f64; 6] {
        let p = &self.params;
        [p.ls as f64, p.m5, p.mass, p.b, p.c, self.alpha()]
    }
    fn dl_left(&self, out: &mut DeviceSpinor<T>, inp: &DeviceSpinor<T>) -> bool {
        if !self.dl() {
            return false;
        }
        let m = must(self.dsym_b().on_device::<T>());
        self.gemm(out, inp, &m, None);
        true
    }
    fn dsym_pv_left(&self, out: &mut DeviceSpinor<T>, inp: &DeviceSpinor<T>) -> bool {
        if !self.dsym_pv() {
            return false;
        }
        let MdwfParams { ls, mass, b, c, .. } = self.params;
        let m = must(
            FifthMatrix::linear(ls, b, -c, mass)
                .inverse()
                .adjoint()
                .on_device::<T>(),
        );
        self.gemm(out, inp, &m, None);
        true
    }
    fn dsym_right(&self, out: &mut DeviceSpinor<T>, inp: &DeviceSpinor<T>) -> bool {
        if !self.dsym() {
            return false;
        }
        let m = must(self.dsym_b().inverse().on_device::<T>());
        self.gemm(out, inp, &m, None);
        true
    }
}

/// exp/ls16-diag (RUTTICE_DSYM): the quark operator's coarse operator is that of
/// D_sym = D B⁻¹ = (1 + Y) B⁻¹ + W with B = b − cY, Γ5-Hermitian; P holds B s for the lifts s.
impl<T: DeviceReal> CudaMdwf<T> {
    /// Whether this operator is the quark operator under RUTTICE_DSYM (the Pauli-Villars
    /// operator, mass 1, keeps D).
    pub(crate) fn dsym(&self) -> bool {
        crate::env::switch("RUTTICE_DSYM") && self.params.mass != 1.0
    }
    /// exp/ls16-diag (RUTTICE_DL, without RUTTICE_DSYM): the quark factor coarsened as
    /// P† B5 D P on the plain P; the correction applies B5,e before the quark restriction.
    pub(crate) fn dl(&self) -> bool {
        crate::env::switch("RUTTICE_DL")
            && !crate::env::switch("RUTTICE_DSYM")
            && self.params.mass != 1.0
    }
    /// exp/ls16-diag (RUTTICE_DSYM_PV, with RUTTICE_DSYM): this is the Pauli-Villars operator,
    /// whose factor is then B⁻¹P (P† D_PV,sym† B⁻¹ P)⁻¹ P† B_PV⁻†.
    pub(crate) fn dsym_pv(&self) -> bool {
        crate::env::switch("RUTTICE_DSYM")
            && crate::env::switch("RUTTICE_DSYM_PV")
            && self.params.mass == 1.0
    }
    /// B = b − cY at the quark mass.
    fn dsym_b(&self) -> FifthMatrix {
        let MdwfParams { ls, mass, b, c, .. } = self.params;
        FifthMatrix::linear(ls, b, -c, mass)
    }
    /// `out = B inp`, on the whole lattice or one parity.
    pub(crate) fn dsym_lift(&self, out: &mut DeviceSpinor<T>, inp: &DeviceSpinor<T>) {
        let m = must(self.dsym_b().on_device::<T>());
        self.gemm(out, inp, &m, None);
    }
    /// exp/mr-coarse: `x ← A x` on the whole lattice for the operator A that the quark factor
    /// coarsens, D B⁻¹ with RUTTICE_DSYM, else D; one field of scratch (two fine fields in all).
    pub(crate) fn mult_coarsened_in_place(&self, x: &mut DeviceSpinor<T>) {
        let mut w = x.zeros_like();
        if self.dsym_right(&mut w, x) {
            self.mult_plain(x, &w);
        } else {
            self.mult_plain(&mut w, x);
            x.copy_from(&w);
        }
    }
    /// exp/mr-coarse: `x ← A† x` with one field of scratch: Γ5 D B⁻¹ Γ5 for D B⁻¹
    /// (Γ5-Hermitian), and D† = Γ5 B D B⁻¹ Γ5 for D (from Γ5 D† Γ5 = B D B⁻¹).
    pub(crate) fn mult_coarsened_dagger_in_place(&self, x: &mut DeviceSpinor<T>) {
        let mut u = x.zeros_like();
        super::wilson::gamma5(&mut u, x, true);
        let binv = must(self.dsym_b().inverse().on_device::<T>());
        self.gemm(x, &u, &binv, None);
        self.mult_plain(&mut u, x);
        if self.dsym() {
            super::wilson::gamma5(x, &u, true);
        } else {
            self.dsym_lift(x, &u);
            super::wilson::gamma5(&mut u, x, true);
            x.copy_from(&u);
        }
    }
}

extern "C" {
    pub(super) fn bridge_cuda_hop_force(
        m: *mut f64,
        zeta: *const f64,
        eta: *const f64,
        g5zeta: *const f64,
        g5eta: *const f64,
        gauge: *const f64,
        link_rows: i32,
        dims: *const i32,
        bc: *const i32,
        ls: i32,
        coef: f64,
        comm_eta: *const super::exchange::CommInfo,
        comm_g5zeta: *const super::exchange::CommInfo,
        stream: *mut c_void,
    );
}

impl CudaMdwf<f64> {
    /// M of −2 Re ζ† δD η for the links of the operator (dS = Re tr X M for δU = X U), on the
    /// device (`fermion/force.cuh`): `ForceOp::derivative` of the CPU's `Mdwf`, the hops of the
    /// Wilson kernel acting on w = (b − c Y) Q η.
    pub fn derivative_on_device(
        &self,
        zeta: &DeviceSpinor<f64>,
        eta: &DeviceSpinor<f64>,
    ) -> Result<DeviceLinks, CudaError> {
        assert!(zeta.same_shape(eta) && eta.vectors == 1 && eta.parity.is_none());
        let MdwfParams {
            ls, m5, b, c, mass, ..
        } = self.params;
        let mut q = eta.zeros_like();
        if self.alpha != 1.0 {
            self.mult_q(&mut q, eta, false);
        } else {
            q.copy_from(eta);
        }
        let w = eta.zeros_like();
        // SAFETY: two fields of the same shape, the output not the input.
        unsafe {
            f64::mdwf_fifth(
                w.data.ptr,
                q.data.ptr,
                b,
                -c,
                std::ptr::null(),
                0.0,
                0.0,
                padded(eta.sites()) as i32,
                ls as i32,
                mass,
                0,
            );
        }
        // w = (b − c Y) Q η: the fifth dimension, as `one_pass` counts it (`mdwf_fifth`).
        count_fine::<f64>(eta.sites(), ls, 120.0, 3.0, 0.0);
        let (mut g5w, mut g5zeta) = (eta.zeros_like(), eta.zeros_like());
        // Inside the force's one formula (`hmc::count::hop_force`), as on the CPU.
        crate::meter::uncounted(|| {
            gamma5(&mut g5w, &w, false);
            gamma5(&mut g5zeta, zeta, false);
        });
        let m = DeviceLinks::zeros(&self.gauge.lat)?;
        crate::hmc::count::hop_force(eta.sites(), ls);
        let coef = -(4.0 - m5) / (8.0 - 2.0 * m5);
        // On several processes the forward neighbor terms of w and γ5 ζ across a cut: their faces, the
        // hops of b = 1, c = 0 (the fields are taken as they are).
        let gauge = self.gauge.links.ptr.cast_const();
        let faces = self.exchange.as_ref().map(|h| {
            let plain = [0.0, 1.0, 0.0];
            (
                h.exchanged(&self.geometry, gauge, &w, plain, 1),
                h.exchanged(&self.geometry, gauge, &g5zeta, plain, 2),
            )
        });
        let (comm_eta, comm_g5zeta) = faces
            .as_ref()
            .map_or((std::ptr::null(), std::ptr::null()), |(a, b)| {
                (a as *const _, b as *const _)
            });
        // SAFETY: four fields of the operator's shape, its links, and a field of matrices of
        // its lattice; the faces, if any, those of w and γ5 ζ.
        unsafe {
            bridge_cuda_hop_force(
                m.data.ptr,
                zeta.data.ptr,
                w.data.ptr,
                g5zeta.data.ptr,
                g5w.data.ptr,
                self.gauge.links.ptr,
                self.geometry.link_rows,
                self.geometry.dims.as_ptr(),
                self.geometry.bc.as_ptr(),
                ls as i32,
                coef,
                comm_eta,
                comm_g5zeta,
                STREAM,
            );
        }
        Ok(m)
    }
}

/// The domain-wall operator on the device in the pseudofermion actions of HMC: on links on the
/// device, the solves and the derivative there; the pseudofermions are drawn on the host
/// (Bridge++'s order) and go over.
impl crate::hmc::ForceOp for CudaMdwf<f64> {
    type Field = DeviceSpinor<f64>;
    type Links = DeviceLinks;
    fn set_links(&mut self, u: &DeviceLinks) -> Result<(), GaugeError> {
        self.set_gauge_on_device(u)
    }
    fn derivative(&self, zeta: &DeviceSpinor<f64>, eta: &DeviceSpinor<f64>) -> DeviceLinks {
        must(self.derivative_on_device(zeta, eta))
    }
    fn clover_derivative(
        &self,
        _kappa_csw: f64,
        _v: &DeviceLinks,
        _pairs: &[(f64, &DeviceSpinor<f64>, &DeviceSpinor<f64>)],
    ) -> DeviceLinks {
        unreachable!("domain-wall fermions have no clover term")
    }
    fn new_field(&self, lat: &Arc<Lattice>) -> DeviceSpinor<f64> {
        must(DeviceSpinor::zeros_fifth(lat, self.params.ls))
    }
    fn draw(&self, xi: &mut DeviceSpinor<f64>, rng: &mut crate::hmc::Mseries) {
        *xi = super::wilson::drawn(&xi.lat, self.params.ls, rng);
    }
    fn gamma5(&self, _work: &mut Self::Work, out: &mut DeviceSpinor<f64>, inp: &DeviceSpinor<f64>) {
        gamma5(out, inp, true);
    }
    fn right(&self, out: &mut DeviceSpinor<f64>, inp: &DeviceSpinor<f64>) {
        self.mult_q(out, inp, false);
    }
    fn domain_wall_multigrid(
        &self,
        pv: &Self,
        setup: &mut crate::hmc::DwfMultigridSetup,
        flags: (bool, bool),
        x: &mut DeviceSpinor<f64>,
        b: &DeviceSpinor<f64>,
        stop: crate::solver::Stop,
    ) -> Option<Result<crate::solver::SolveInfo, crate::solver::SolveError>> {
        Some(super::hmc_multigrid::normal_solve(
            self, pv, setup, flags, x, b, stop,
        ))
    }
}

/// The even-odd two-flavor action on the device (`hmc::TwoFlavorEo`): domain-wall fermions have
/// no clover term, and the multigrid of the whole operator is on the CPU.
impl crate::hmc::EvenOddForceOp for CudaMdwf<f64> {}

/// The even-odd actions of HMC on the device (`hmc::TwoFlavorRatioEo`): the fields of one
/// parity are fields on the device too, Γ5 the kernel of the whole lattice.
impl crate::hmc::EvenOddHalves for CudaMdwf<f64> {
    type Half = DeviceSpinor<f64>;
    fn new_half(&self, lat: &Arc<Lattice>, parity: Parity) -> DeviceSpinor<f64> {
        must(DeviceSpinor::zeros_half(lat, self.params.ls, parity))
    }
    fn shape_half(&self, lat: &Arc<Lattice>, parity: Parity) -> DeviceSpinor<f64> {
        must(DeviceSpinor::shape_half(lat, self.params.ls, parity))
    }
    fn set_aside(
        &self,
        f: &mut DeviceSpinor<f64>,
    ) -> Option<Box<dyn FnOnce() -> DeviceSpinor<f64>>> {
        let shell = f.zeros_with(0);
        let parked = must(std::mem::replace(f, shell).stash());
        Some(Box::new(move || must(parked.restore())))
    }
    fn right_half(&self, out: &mut DeviceSpinor<f64>, inp: &DeviceSpinor<f64>) {
        self.mult_q(out, inp, false);
    }
    fn gamma5_half(&self, out: &mut DeviceSpinor<f64>, inp: &DeviceSpinor<f64>) {
        self.mult_gamma5_on(out, inp);
    }
    fn half_of(&self, half: &mut DeviceSpinor<f64>, whole: &DeviceSpinor<f64>, parity: Parity) {
        crate::fermion::SplitParity::extract(&super::DeviceParities, half, whole, parity);
    }
    fn put_half(&self, whole: &mut DeviceSpinor<f64>, half: &DeviceSpinor<f64>) {
        crate::fermion::SplitParity::insert(&super::DeviceParities, whole, half);
    }
    fn domain_wall_multigrid_half(
        &self,
        pv: &Self,
        setup: &mut crate::hmc::DwfMultigridSetup,
        flags: (bool, bool),
        z: &mut DeviceSpinor<f64>,
        b: &DeviceSpinor<f64>,
        stop: crate::solver::Stop,
    ) -> Option<Result<crate::solver::SolveInfo, crate::solver::SolveError>> {
        Some(super::hmc_multigrid::normal_solve_half(
            self, pv, setup, flags, z, b, stop,
        ))
    }
}

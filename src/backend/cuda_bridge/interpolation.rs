//! The prolongation P of the multigrid on the device (`multigrid/interpolation.cuh`): made from
//! the test vectors, applied as P and P†.

use super::*;
use crate::fermion::{FermionOp, Variant};
use crate::kernel::{Dirac, Gamma, GammaRepre, Real, Unit};
use crate::solver::preconditioner::multigrid::{
    lifted_vectors, Aggregation, Basis, BasisKind, LiftSource, Lifts, MultigridError, Transfer,
};
use crate::Parity;
use crate::{Storage, Vector, F16};

use super::coarse::{DeviceCoarse, DeviceTable};
use super::coarse_op::AggregateFaces;

/// Reals on the device in single or in half precision: P, and the matrices of a coarse operator in
/// half precision.
pub(super) struct Stored {
    pub(super) ptr: *mut c_void,
    bytes: usize,
    half: bool,
}

impl Stored {
    /// `reals` zeros.
    pub(super) fn zeros(reals: usize, half: bool) -> Result<Self, CudaError> {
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

    /// The checksum of the bytes.
    pub(super) fn checksum(&self) -> Result<u64, CudaError> {
        let mut host = vec![0u8; self.bytes];
        // SAFETY: two ranges of as many bytes.
        check(unsafe {
            cudaMemcpy(
                host.as_mut_ptr().cast(),
                self.ptr.cast_const(),
                self.bytes,
                DEVICE_TO_HOST,
            )
        })?;
        Ok(checksum_of(&host))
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

/// The prolongation P of the multigrid of domain-wall fermions on the device, folded on the
/// fifth dimension as the one of the CPU (`PvEoBasis`), and kept in single precision as that
/// one or, made here, in half precision; between fields in either precision.
pub struct DeviceBasis {
    p: Stored,
    /// The fine sites of every coarse site, and the coarse site of every fine one.
    fine_sites: DeviceTable,
    coarse_of: DeviceTable,
    pub(super) lat: Arc<Lattice>,
    pub(super) ls: usize,
    /// Test vectors: a coarse site has twice as many complex numbers.
    n: usize,
    pub(super) coarse_sites: usize,
    block_volume: usize,
    /// Sites of an aggregate in every direction.
    pub(super) block: [i32; NDim],
    /// The coarse lattice.
    pub(super) coarse: Arc<Lattice>,
    dims: [i32; NDim],
    /// γ5 of the fold and whether P is in half precision.
    fold: FoldSpec,
    /// P_v, the basis of the Pauli-Villars factor, when the basis is split; this one is then
    /// P_q. The Pauli-Villars step restricts and prolongs with it (`Transfer::restrict_pv`).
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
            basis.fine_reals() / NColorSpinorReals,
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
        assert_eq!(basis.fine_reals(), NColorSpinorReals, "one spinor a site");
        let (data, half) = (basis.stored(), NColorSpinorReals / 2);
        let mut kept = Vec::with_capacity(data.len() / 2);
        let mut defect = 0.0f64;
        for (k, v) in data.as_chunks::<NColorSpinorReals>().0.iter().enumerate() {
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
        let mut fell_back = false;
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
                fell_back |= gram_schmidt;
            }
            if gram_schmidt {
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
        if fell_back {
            crate::notice::warn_here(
                "the test vectors of some blocks are nearly dependent: P was made orthonormal by \
                 Gram-Schmidt in place of CholeskyQR2",
            );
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
        Self::pv_eo_kind(op, pv, agg, y, half, BasisKind::Shared)
    }

    /// `pv_eo` of the kind `kind`: shared, or split into P_q of the B s lifts and P_v of the
    /// t̂ lifts.
    pub fn pv_eo_kind<T: DeviceReal>(
        op: &CudaMdwf<T>,
        pv: &CudaMdwf<T>,
        agg: &Arc<Aggregation>,
        y: &DeviceSpinor<T>,
        half: bool,
        kind: BasisKind,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        assert_eq!(y.parity, Some(Parity::Even));
        Self::pv_eo_of(op, pv, agg, y, (y.ls, &y.lat), half, kind)
    }

    /// `pv_eo` of the vectors waiting on the host (`DeviceSpinor::stash`): two of them on the
    /// device at a time.
    pub(crate) fn pv_eo_stashed<T: DeviceReal>(
        op: &CudaMdwf<T>,
        pv: &CudaMdwf<T>,
        agg: &Arc<Aggregation>,
        y: &Stashed<T>,
        half: bool,
        kind: BasisKind,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        assert_eq!(y.parity(), Some(Parity::Even));
        Self::pv_eo_of(op, pv, agg, y, (y.ls(), y.lattice()), half, kind)
    }

    fn pv_eo_of<T: DeviceReal, Y: LiftSource<DeviceSpinor<T>>>(
        op: &CudaMdwf<T>,
        pv: &CudaMdwf<T>,
        agg: &Arc<Aggregation>,
        y: &Y,
        (ls, lat): (usize, &Arc<Lattice>),
        half: bool,
        kind: BasisKind,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let n = y.count();
        let both = crate::diag::both();
        let split = kind == BasisKind::Split && both.is_none();
        let (with_t, d_b) = crate::diag::quark_basis();
        let left = crate::diag::left_in_quark();
        let columns = match split && !with_t {
            true => n,
            false => Lifts::from_env().columns(n),
        };
        let mut basis = Self::empty(agg, ls, columns, half)?;
        crate::solver::preconditioner::multigrid::memdiag(&format!(
            "device P allocated ({columns} columns, half {half}; y {n} vectors of {} bytes, {:.2} GB on the host)",
            std::mem::size_of::<T>(),
            (n * lat.num_sites() / 2 * 24 * ls * std::mem::size_of::<T>()) as f64 / (1u64 << 30) as f64
        ));
        // Split: P_v of the t̂ lifts.
        let mut basis_v = match split {
            true if crate::diag::pv_holds_s() => Some(Self::empty(agg, ls, 2 * n, half)?),
            true => Some(Self::empty(agg, ls, n, half)?),
            false => None,
        };
        let whole = DeviceSpinor::<T>::zeros_fifth(lat, ls)?.zeros_with(0);
        let sites = Some(lat.num_global_sites() as f64);
        // Two vectors at a time: the fields on the whole lattice are large.
        lifted_vectors((op, pv), &DeviceParities, &whole, y, 2, sites, |i, s| {
            // Split: P_q of the B s (columns 0 .. n), P_v of the t̂.
            if let Some(bv) = basis_v.as_mut() {
                assert!(i + s.vectors <= n || i >= n, "a chunk of lifts of one kind");
                if left && i < n {
                    let mut bs = s.zeros_like();
                    op.apply_b5(&mut bs, s);
                    basis.add(i, s);
                    basis.add(i + n, &bs);
                } else if !left && (i < n || with_t) {
                    let mut bs = s.zeros_like();
                    match d_b {
                        true => op.apply_b5(&mut bs, s),
                        false => bs.copy_from(s),
                    }
                    basis.add(i, &bs);
                }
                if crate::diag::pv_holds_s() {
                    bv.add(i, s);
                } else if i >= n {
                    bv.add(i - n, s);
                }
            } else if both == Some(true) && (i < n || crate::diag::both_scales_t()) {
                assert!(i + s.vectors <= n || i >= n, "a chunk of lifts of one kind");
                let mut bs = s.zeros_like();
                op.apply_b5(&mut bs, s);
                basis.add(i, &bs);
            } else {
                basis.add(i, s);
            }
        });
        basis.finish()?;
        if let Some(mut bv) = basis_v {
            bv.finish()?;
            basis.pv = Some(Box::new(bv));
        }
        trace_checksum("P made on the device", || basis.checksum());
        if !split && crate::diag::middle_through_t() {
            let mut kept = Vec::new();
            lifted_vectors((op, pv), &DeviceParities, &whole, y, 2, None, |i, t| {
                if i < n {
                    return;
                }
                let mut c = basis.coarse_field::<T>(t.vectors);
                basis.restrict(&mut c, t);
                let mut wide = basis.coarse_field::<f64>(t.vectors);
                crate::ConvertFrom::convert_from(&mut wide, &c);
                let values = wide.to_complex().expect("the coarse vectors on the host");
                let one = values.len() / t.vectors;
                kept.extend(values.chunks_exact(one).map(<[_]>::to_vec));
            });
            crate::diag::T_HAT.with(|t| *t.borrow_mut() = kept);
        }
        if crate::diag::seen() {
            basis.print_seen((op, pv), &whole, y);
        }
        if !split && crate::diag::left_modes() {
            basis.print_left_modes((op, pv), &whole, y);
        }
        Ok(basis)
    }

    /// `RUTTICE_SEEN=1`. The coarse operator P†DP sees of the image D v only |P† D v| / |D v|.
    /// This prints that share for the lifts v = s, t̂, for D with P_q and for D_PV† with P_v,
    /// and the sizes |D v| / |v| and |D_PV† v| / |v|.
    fn print_seen<T: DeviceReal, Y: LiftSource<DeviceSpinor<T>>>(
        &self,
        (op, pv): (&CudaMdwf<T>, &CudaMdwf<T>),
        whole: &DeviceSpinor<T>,
        y: &Y,
    ) {
        let n = y.count();
        let norms = |v: &DeviceSpinor<T>| {
            let mut out = vec![0.0; v.vectors];
            v.norm_sqr(&mut out);
            out
        };
        let image = |a: &CudaMdwf<T>, variant, p: &DeviceBasis, v: &DeviceSpinor<T>| {
            let mut w = v.zeros_like();
            a.mult(&mut a.work(), &mut w, v, variant);
            let mut c = p.coarse_field::<T>(v.vectors);
            p.restrict(&mut c, &w);
            let mut inside = vec![0.0; v.vectors];
            c.norm_sqr(&mut inside);
            let (whole, size) = (norms(&w), norms(v));
            (0..v.vectors)
                .map(|j| ((whole[j] / size[j]).sqrt(), (inside[j] / whole[j]).sqrt()))
                .collect::<Vec<_>>()
        };
        println!("  seen: lift  j   |D v|/|v|   |P_q† D v|/|D v|   |D_PV† v|/|v|   |P_v† D_PV† v|/|D_PV† v|");
        lifted_vectors((op, pv), &DeviceParities, whole, y, 2, None, |i, v| {
            let quark = image(op, Variant::D, self, v);
            let heavy = image(pv, Variant::Dagger, self.pv_basis(), v);
            // Γ5 v, in P too as P is split by chirality: on the other wall.
            let mut g = v.zeros_like();
            super::wilson::gamma5(&mut g, v, true);
            let mirror = image(op, Variant::D, self, &g);
            for j in 0..v.vectors {
                let (name, k) = match i < n {
                    true => ("s", i + j),
                    false => ("t", i + j - n),
                };
                println!(
                    "  seen: {name} {k:2}   {:.3e}   {:.3e}   {:.3e}   {:.3e}",
                    quark[j].0, quark[j].1, heavy[j].0, heavy[j].1
                );
                println!(
                    "  mirror: {name} {k:2}   |D Γ5 v|/|v| {:.3e}   |P† D Γ5 v|/|D Γ5 v| {:.3e}",
                    mirror[j].0, mirror[j].1
                );
            }
        });
    }

    /// Whether the shared P holds the left low modes (`RUTTICE_LEFT_MODES=1`). s is a right low
    /// mode of D and l = Γ5 B5 s the left one. As P is orthonormal and Γ5 P = P σ3, the part of
    /// l outside P is 1 − |P† B5 s|² / |B5 s|². The same for s itself, which P was made of, is
    /// the check of the numbers.
    fn print_left_modes<T: DeviceReal, Y: LiftSource<DeviceSpinor<T>>>(
        &self,
        (op, pv): (&CudaMdwf<T>, &CudaMdwf<T>),
        whole: &DeviceSpinor<T>,
        y: &Y,
    ) {
        let n = y.count();
        let norms = |v: &DeviceSpinor<T>| {
            let mut out = vec![0.0; v.vectors];
            v.norm_sqr(&mut out);
            out
        };
        let outside = |v: &DeviceSpinor<T>| {
            let mut c = self.coarse_field::<T>(v.vectors);
            self.restrict(&mut c, v);
            let mut inside = vec![0.0; v.vectors];
            c.norm_sqr(&mut inside);
            let whole = norms(v);
            (0..v.vectors)
                .map(|j| 1.0 - inside[j] / whole[j])
                .collect::<Vec<f64>>()
        };
        let size = |variant: Variant, v: &DeviceSpinor<T>| {
            let mut w = v.zeros_like();
            op.mult(&mut op.work(), &mut w, v, variant);
            let (image, whole) = (norms(&w), norms(v));
            (0..v.vectors)
                .map(|j| (image[j] / whole[j]).sqrt())
                .collect::<Vec<f64>>()
        };
        let mut rows = Vec::new();
        lifted_vectors((op, pv), &DeviceParities, whole, y, 2, None, |i, s| {
            if i >= n {
                return;
            }
            let (s_outside, s_size) = (outside(s), size(Variant::D, s));
            let mut l = s.zeros_like();
            op.apply_b5(&mut l, s);
            let l_outside = outside(&l);
            let mut left = s.zeros_like();
            super::wilson::gamma5(&mut left, &l, true);
            let l_size = size(Variant::Dagger, &left);
            for j in 0..s.vectors {
                rows.push((i + j, s_size[j], l_size[j], s_outside[j], l_outside[j]));
            }
        });
        println!("  left modes:  j   |D s|/|s|   |D† l|/|l|   s outside P   l outside P");
        for (j, a, b, c, d) in &rows {
            println!("  left modes: {j:2}   {a:.3e}   {b:.3e}   {c:.3e}   {d:.3e}");
        }
        let mean = rows.iter().map(|r| r.4).sum::<f64>() / rows.len() as f64;
        println!("  left modes: mean of l outside P {mean:.4e}");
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
        let split = self.pv.is_some();
        let (with_t, d_b) = crate::diag::quark_basis();
        let both = crate::diag::both();
        let left = crate::diag::left_in_quark();
        let columns = match split && !with_t {
            true => n,
            false => Lifts::from_env().columns(n),
        };
        let mut out = DeviceCoarse::<T>::zeros(self.coarse_sites, self.coarse_dim(), columns)?
            .on(&self.coarse);
        let whole = DeviceSpinor::<T>::zeros_fifth(lat, ls)?.zeros_with(0);
        lifted_vectors((op, pv), &DeviceParities, &whole, y, 2, None, |i, s| {
            if split && i >= n && !with_t {
                // Split: the levels of the quark factor from P_q† B s.
                return;
            }
            let mut c = self.coarse_field::<T>(s.vectors);
            if left {
                if i < n {
                    let mut bs = s.zeros_like();
                    op.apply_b5(&mut bs, s);
                    self.restrict(&mut c, &bs);
                    out.assign(&(i + n..i + n + s.vectors).collect::<Vec<_>>(), &c);
                    self.restrict(&mut c, s);
                    out.assign(&(i..i + s.vectors).collect::<Vec<_>>(), &c);
                }
                return;
            }
            if both.map_or(split && d_b, |b5s| {
                b5s && (i < n || crate::diag::both_scales_t())
            }) {
                let mut bs = s.zeros_like();
                op.apply_b5(&mut bs, s);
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

    /// Whether the quark factor is coarsened as D_B.
    pub(crate) fn coarsens_d_b(&self) -> bool {
        (self.pv.is_some() || crate::diag::both().is_some()) && crate::diag::quark_basis().1
    }

    /// Whether the basis is split: P_q for the quark factor, P_v for the Pauli-Villars one.
    pub(crate) fn is_split(&self) -> bool {
        self.pv.is_some()
    }

    /// The basis the Pauli-Villars coarse operator is built on: P_v when split, else this one.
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
        assert!(Arc::ptr_eq(&self.lat, &faces.lat) && faces.ls == self.ls && neighbor < 2 * NDim);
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
    fn pv_coarse_field(&self, vectors: usize) -> DeviceCoarse<T> {
        self.pv_basis().coarse_field(vectors)
    }
    fn restrict_pv(&self, coarse: &mut DeviceCoarse<T>, fine: &DeviceSpinor<T>) {
        self.pv_basis().restrict(coarse, fine);
    }
    fn prolong_pv(&self, fine: &mut DeviceSpinor<T>, coarse: &DeviceCoarse<T>) {
        self.pv_basis().prolong(fine, coarse);
    }
    fn is_split(&self) -> bool {
        self.is_split()
    }
    fn coarsens_d_b(&self) -> bool {
        DeviceBasis::coarsens_d_b(self)
    }
}

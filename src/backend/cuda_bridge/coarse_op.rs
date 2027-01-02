//! The coarse operators of the multigrid on the device (`multigrid/coarse_op.cuh`): P† D P made
//! from the blocks and links of the fine operator, applied, and its even-odd form.

use super::exchange::{CommExchange, FaceUse};
use super::*;
use crate::kernel::Real;
use crate::solver::preconditioner::multigrid::{CoarseOp, CoarseOperator, MultigridError};
use crate::{ConvertFrom, Storage, Vector, C64};
use std::rc::Rc;

use super::coarse::{backend, DeviceCoarse, DeviceTable};
use super::coarse_neighbor_copies::CoarseNeighborCopies;
use super::interpolation::{DeviceBasis, Stored};

/// The faces of the aggregates (`fermion/hops.cuh`, `index_in_aggregate_face`) of the 8 neighbor terms of the
/// hops of `vectors` fields, one neighbor term after the other (`bridge_cuda_hop_aggregate_faces`): the face of
/// neighbor term mu (forward; 4 + mu backward) has a quarter of the sites with blocks of 4 in mu.
pub(super) struct AggregateFaces<T> {
    pub(super) data: DeviceBuffer<T>,
    /// Where the faces of each neighbor term start; the last entry the length.
    pub(super) offsets: [usize; 2 * NDim + 1],
    /// Sites of the face of each neighbor term.
    pub(super) sites: [usize; 2 * NDim],
    pub(super) lat: Arc<Lattice>,
    pub(super) ls: usize,
    pub(super) vectors: usize,
}

impl<T: DeviceReal> AggregateFaces<T> {
    /// The faces of `vectors` fields of `basis`'s lattice and blocks, not yet written.
    pub(super) fn new(basis: &DeviceBasis, vectors: usize) -> Result<Self, CudaError> {
        let (whole, ls) = (basis.lat.num_sites(), basis.ls);
        let sites: [usize; 2 * NDim] = std::array::from_fn(|neighbor| {
            let b = basis.block[neighbor % NDim] as usize;
            assert!(b > 0 && whole.is_multiple_of(b));
            whole / b
        });
        let mut offsets = [0; 2 * NDim + 1];
        for neighbor in 0..2 * NDim {
            offsets[neighbor + 1] = offsets[neighbor]
                + vectors * super::padded(sites[neighbor]) * ls * NColorSpinorReals;
        }
        Ok(Self {
            data: DeviceBuffer::uninitialized(offsets[2 * NDim])?,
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
        (0..2 * NDim)
            .map(|neighbor| super::padded(whole / basis.block[neighbor % NDim] as usize))
            .sum::<usize>()
            * basis.ls
            * NColorSpinorReals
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
    (gauge, geometry, exchange): (&DeviceGauge<T>, &Geometry, Option<&CommExchange<T>>),
    [kappa, mass, b, c]: [f64; 4],
    site: &dyn Fn(&mut DeviceSpinor<T>, &DeviceSpinor<T>),
) -> Result<(DeviceBuffer<f64>, DeviceBuffer<L>), CudaError> {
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
    let per_component = 2 * phi.data.bytes() + AggregateFaces::<T>::bytes_per_vector(basis);
    let fit = (budget / per_component).clamp(1, dim);
    // The processes exchange the faces of a batch, so they take the same number: devices may differ
    // in memory.
    let fit = exchange.map_or(fit, |e| e.smallest_of_processes(fit));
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
        site(&mut inside, &phi);
        // The 8 neighbor terms of the hops H (b − c Y) in one pass: inside += those within an aggregate,
        // the others into their faces. On several processes the neighbor terms across a cut read the
        // faces of phi.
        let links_ptr = gauge.links.ptr.cast_const();
        match exchange.map(|h| {
            h.exchanged(
                geometry,
                links_ptr,
                &phi,
                FifthInHops { mass, b, c },
                FaceUse::Probing,
            )
        }) {
            // SAFETY: as below; the faces of the exchange are those of phi.
            Some(info) => unsafe {
                T::hop_aggregate_faces_comm(
                    faces.data.ptr,
                    inside.data.ptr,
                    phi.data.ptr,
                    links_ptr,
                    geometry,
                    kappa,
                    FifthInHops { mass, b, c },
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

/// The matrices of a coarse operator, in the precision `T` of the fields or in half precision.
enum Matrices<T> {
    AsFields {
        diag: DeviceBuffer<T>,
        links: DeviceBuffer<T>,
        inverse: DeviceBuffer<T>,
    },
    /// The fields are in single precision.
    Half {
        diag: HalfMatrices,
        links: HalfMatrices,
        inverse: HalfMatrices,
    },
}

/// Matrices in half precision: the numbers of `stored` times `scale`, a power of two.
struct HalfMatrices {
    stored: Stored,
    scale: f32,
    reals: usize,
}

/// `T` is single precision, so a pointer to `T` is one to `f32`.
fn assert_single<T: DeviceReal>() {
    assert!(
        std::any::TypeId::of::<T>() == std::any::TypeId::of::<f32>(),
        "coarse matrices in half precision go with fields in single precision"
    );
}

impl HalfMatrices {
    /// `matrices` rounded to half precision, after a power of two has brought the largest entry
    /// (of all the processes of `copies`) to between 2^14 and 2^15. The largest number of half
    /// precision is 65504.
    fn of<T: DeviceReal>(
        matrices: &DeviceBuffer<T>,
        copies: Option<&CoarseNeighborCopies>,
    ) -> Result<Self, CudaError> {
        assert_single::<T>();
        let reals = matrices.len;
        let stored = Stored::zeros(reals, true)?;
        let largest = DeviceTable::from_host(&[0])?;
        // SAFETY: `T` is f32 (asserted); a buffer of `reals` numbers and a place for the result.
        unsafe {
            bridge_cuda_coarse_largest_f32(
                largest.ptr,
                matrices.ptr.cast_const().cast(),
                reals,
                STREAM,
            );
        }
        launched();
        let largest = f32::from_bits(largest.download(1)?[0]);
        let largest = copies.map_or(largest, |c| c.largest_of_processes(largest));
        // Zero matrices need no scale. One with infinities or NaN keeps them.
        let up = match largest.is_normal() {
            true => 2f32.powi((14 - largest.log2().floor() as i32).clamp(-126, 126)),
            false => 1.0,
        };
        // SAFETY: `T` is f32 (asserted); two buffers of `reals` numbers.
        unsafe {
            bridge_cuda_coarse_to_half_f32(
                stored.ptr,
                matrices.ptr.cast_const().cast(),
                up,
                reals,
                STREAM,
            );
        }
        launched();
        Ok(Self {
            stored,
            scale: 1.0 / up,
            reals,
        })
    }

    /// The matrices in single precision.
    fn widened<T: DeviceReal>(&self) -> Result<DeviceBuffer<T>, CudaError> {
        assert_single::<T>();
        let out = DeviceBuffer::<T>::uninitialized(self.reals)?;
        // SAFETY: `T` is f32 (asserted); two buffers of `reals` numbers.
        unsafe {
            bridge_cuda_coarse_from_half_f32(
                out.ptr.cast(),
                self.stored.ptr.cast_const(),
                self.scale,
                self.reals,
                STREAM,
            );
        }
        launched();
        Ok(out)
    }
}

/// The matrices M a pass multiplies the sum on every site by.
#[derive(Clone, Copy)]
enum SiteMatrices<'a, T> {
    None,
    /// The inverses of the blocks of the operator.
    BlockInverses,
    /// Matrices of `DeviceCoarseOp::blocks`.
    Given(&'a DeviceBuffer<T>),
}

/// A coarse operator `P† D P` on the device, from its blocks and links (`CoarseOp`): with the
/// inverses of the blocks, which are made on the device, and so the even-odd form where the
/// coarse lattice has it.
pub struct DeviceCoarseOp<T = f64> {
    matrices: Matrices<T>,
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
        Ok(Self {
            matrices: Matrices::AsFields {
                diag: in_precision(&diag_f64)?,
                links,
                inverse: in_precision(&inverse)?,
            },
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

    /// The operator with its matrices in half precision, which halves what the kernels read. The
    /// fields stay in single precision, which `T` must be. Every process calls it.
    pub fn in_half_precision(self) -> Result<Self, Box<dyn std::error::Error>> {
        if !self.dim.is_multiple_of(4) {
            return Err(format!(
                "coarse_precision : half reads the matrices four columns at a time, and {} components per coarse site are no multiple of 4; use coarse_precision : single",
                self.dim
            )
            .into());
        }
        let copies = self.neighbor_copies.clone();
        let half = |m: DeviceBuffer<T>| HalfMatrices::of(&m, copies.as_deref());
        let matrices = match self.matrices {
            // One after the other, each freed before the next is made.
            Matrices::AsFields {
                diag,
                links,
                inverse,
            } => Matrices::Half {
                links: half(links)?,
                diag: half(diag)?,
                inverse: half(inverse)?,
            },
            half @ Matrices::Half { .. } => half,
        };
        Ok(Self { matrices, ..self })
    }

    /// Whether the matrices are in half precision.
    pub(super) fn is_in_half_precision(&self) -> bool {
        matches!(self.matrices, Matrices::Half { .. })
    }

    /// The links in the precision `T`. Those in half precision are widened into `widened`.
    pub(super) fn links<'a>(
        &'a self,
        widened: &'a mut Option<DeviceBuffer<T>>,
    ) -> Result<&'a DeviceBuffer<T>, CudaError> {
        match &self.matrices {
            Matrices::AsFields { links, .. } => Ok(links),
            Matrices::Half { links, .. } => Ok(widened.insert(links.widened()?)),
        }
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

    /// Checksums of the blocks with the links, and of the inverses of the blocks.
    pub fn checksums(&self) -> Result<(u64, u64), CudaError> {
        let [diag, links, inverse] = match &self.matrices {
            Matrices::AsFields {
                diag,
                links,
                inverse,
            } => [diag.checksum()?, links.checksum()?, inverse.checksum()?],
            Matrices::Half {
                diag,
                links,
                inverse,
            } => [
                diag.stored.checksum()?,
                links.stored.checksum()?,
                inverse.stored.checksum()?,
            ],
        };
        Ok((checksum_of(&[diag, links]), inverse))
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
        site_matrices: SiteMatrices<T>,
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
        let multiplies = !matches!(site_matrices, SiteMatrices::None);
        let n_matrices = [diag_of.is_some(), multiplies]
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
        // Matrices that are given are in the precision of the fields.
        let half = match (&self.matrices, site_matrices) {
            (_, SiteMatrices::Given(_)) | (Matrices::AsFields { .. }, _) => None,
            (
                Matrices::Half {
                    diag,
                    links,
                    inverse,
                },
                _,
            ) => Some([diag, links, inverse]),
        };
        let matrix_size = if half.is_some() { 2 } else { size } as f64;
        let bytes = (2.0 * d * d * n_matrices * matrix_size
            + 2.0 * d * (read + 1.0) * v * size as f64)
            * sites;
        crate::meter::add(crate::meter::Work::Coarse, size, flops, bytes);
        let sizes = [
            self.sites as i32,
            self.dim as i32,
            parity,
            i32::from(hops_of.is_some_and(|(_, minus)| minus)),
            i32::from(gamma5),
            out.vectors as i32,
        ];
        let out_ptr = out.data.ptr;
        // The pass on the `n_sites` sites of the list `sites`, or on all with none, whose hops read
        // the neighbor copies `received`.
        let launch_on = |received: *const T, received_sites: usize, sites: *const u32, n_sites| {
            let (base, diag_of) = (field(base), field(diag_of));
            let hops_of = field(hops_of.map(|(h, _)| h));
            if let Some([diag, links, inverse]) = half {
                assert_single::<T>();
                let scales = [diag.scale, links.scale, inverse.scale];
                let [n_coarse, dim, parity, minus, gamma5, vectors] = sizes;
                // SAFETY: `T` is f32 (asserted). Fields of the shape of `out`, which is none of
                // them (it is borrowed mutably), the matrices and tables of this lattice; null
                // pointers are not read. `sites` holds `n_sites` sites of the lattice. The neighbor
                // copies are a field of `received_sites` sites with the vectors of the one the hops
                // act on, which the tables index from `sites` on. `scales` is copied.
                unsafe {
                    bridge_cuda_coarse_apply_half_f32(
                        out_ptr.cast(),
                        base.cast(),
                        diag_of.cast(),
                        hops_of.cast(),
                        diag.stored.ptr.cast_const(),
                        links.stored.ptr.cast_const(),
                        match multiplies {
                            true => inverse.stored.ptr.cast_const(),
                            false => std::ptr::null(),
                        },
                        scales.as_ptr(),
                        self.neighbor_sites.ptr,
                        self.odd.ptr,
                        n_coarse,
                        dim,
                        parity,
                        minus,
                        gamma5,
                        vectors,
                        received.cast(),
                        received_sites as i32,
                        sites,
                        n_sites as i32,
                        STREAM,
                    );
                }
                launched();
                return;
            }
            let (diag, links, inverse) = match &self.matrices {
                Matrices::AsFields {
                    diag,
                    links,
                    inverse,
                } => (
                    diag.ptr.cast_const(),
                    links.ptr.cast_const(),
                    inverse.ptr.cast_const(),
                ),
                // Given matrices alone, which `apply_blocks` asks for.
                Matrices::Half { .. } => {
                    assert!(diag_of.is_null() && hops_of.is_null());
                    (std::ptr::null(), std::ptr::null(), std::ptr::null())
                }
            };
            let site_matrices = match site_matrices {
                SiteMatrices::None => std::ptr::null(),
                SiteMatrices::BlockInverses => inverse,
                SiteMatrices::Given(m) => m.ptr.cast_const(),
            };
            let [n_coarse, dim, parity, minus, gamma5, vectors] = sizes;
            // SAFETY: as above, with the matrices in the precision of the fields.
            unsafe {
                if sites.is_null() {
                    T::coarse_apply(
                        out_ptr,
                        base,
                        diag_of,
                        hops_of,
                        diag,
                        links,
                        site_matrices,
                        self.neighbor_sites.ptr,
                        self.odd.ptr,
                        n_coarse,
                        dim,
                        parity,
                        minus,
                        gamma5,
                        vectors,
                    );
                } else {
                    T::coarse_apply_comm(
                        out_ptr,
                        base,
                        diag_of,
                        hops_of,
                        diag,
                        links,
                        site_matrices,
                        self.neighbor_sites.ptr,
                        self.odd.ptr,
                        sizes,
                        received,
                        received_sites as i32,
                        sites,
                        n_sites as i32,
                    );
                }
            }
        };
        // On several processes the hops read the neighbor copies of the field they act on: the
        // sites whose hops read none are computed while the copies travel, the others after.
        if let (Some(copies), Some((h, _))) = (&self.neighbor_copies, hops_of) {
            let launch = |(table, n): &super::coarse_neighbor_copies::SiteList,
                          received: *const T,
                          received_sites: usize| {
                if let Some(table) = table {
                    launch_on(received, received_sites, table.ptr.cast_const(), *n);
                }
            };
            let sites = copies.sites_of(parity);
            let received = copies.of(h, || launch(&sites.inside, std::ptr::null(), 0));
            launch(
                &sites.edge,
                received.ptr.cast_const(),
                copies.neighbor_copy_sites,
            );
            return;
        }
        launch_on(std::ptr::null(), 0, std::ptr::null(), 0);
    }

    /// `out = D_c inp`, or `Γ5 D_c Γ5 inp`, its adjoint.
    pub fn apply(&self, out: &mut DeviceCoarse<T>, inp: &DeviceCoarse<T>, gamma5: bool) {
        self.pass(
            out,
            ALL,
            None,
            Some(inp),
            Some((inp, false)),
            SiteMatrices::None,
            gamma5,
        );
    }

    /// `out = M inp` site by site, for matrices of `blocks`.
    pub fn apply_blocks(
        &self,
        out: &mut DeviceCoarse<T>,
        inp: &DeviceCoarse<T>,
        blocks: &DeviceBuffer<T>,
    ) {
        self.pass(
            out,
            ALL,
            Some(inp),
            None,
            None,
            SiteMatrices::Given(blocks),
            false,
        );
    }

    /// `out = A_xx⁻¹ inp` site by site, with the inverses of the blocks of this operator.
    pub(crate) fn apply_block_inverses(&self, out: &mut DeviceCoarse<T>, inp: &DeviceCoarse<T>) {
        self.pass(
            out,
            ALL,
            Some(inp),
            None,
            None,
            SiteMatrices::BlockInverses,
            false,
        );
    }

    /// `out = A† inp` from the blocks and links of this operator (`coarse_adjoint_apply_kernel`).
    /// `from` is the site every hop of every site comes from in A†.
    pub(super) fn apply_adjoint(
        &self,
        out: &mut DeviceCoarse<T>,
        inp: &DeviceCoarse<T>,
        from: &DeviceTable,
    ) where
        T: super::levels::LevelReal,
    {
        assert!((out.sites, out.dim) == (self.sites, self.dim) && inp.same_shape(out));
        let size = std::mem::size_of::<T>();
        let matrix_size = if self.is_in_half_precision() { 2 } else { size };
        crate::meter::add(
            crate::meter::Work::Coarse,
            size,
            8.0 * (self.dim * self.dim * 9 * self.sites * out.vectors) as f64,
            ((2 * self.dim * self.dim * 9 * matrix_size + 2 * self.dim * 10 * out.vectors * size)
                * self.sites) as f64,
        );
        let (sites, dim, vectors) = (self.sites as i32, self.dim as i32, out.vectors as i32);
        match &self.matrices {
            // SAFETY: fields of this lattice, `out` not `inp` (it is borrowed mutably); the
            // blocks, links and table of the operator.
            Matrices::AsFields { diag, links, .. } => unsafe {
                T::coarse_adjoint_apply(
                    out.data.ptr,
                    inp.data.ptr.cast_const(),
                    diag.ptr.cast_const(),
                    links.ptr.cast_const(),
                    from.ptr.cast_const(),
                    sites,
                    dim,
                    vectors,
                );
            },
            Matrices::Half { diag, links, .. } => {
                assert_single::<T>();
                let scales = [diag.scale, links.scale, 1.0];
                // SAFETY: as above; `T` is f32 (asserted), and `scales` is copied.
                unsafe {
                    bridge_cuda_coarse_adjoint_apply_half_f32(
                        out.data.ptr.cast(),
                        inp.data.ptr.cast_const().cast(),
                        diag.stored.ptr.cast_const(),
                        links.stored.ptr.cast_const(),
                        scales.as_ptr(),
                        from.ptr.cast_const(),
                        sites,
                        dim,
                        vectors,
                        STREAM,
                    );
                }
                launched();
            }
        }
    }

    /// Diagnosis (`diag::coarse_exchange`): writes the links (f32), blocks (f64) and tables of this
    /// operator and waits for `k` directions, complex numbers in double precision in the order of
    /// `DeviceCoarse::from_complex`.
    pub(super) fn exchange_directions(
        &self,
        prefix: &str,
        k: usize,
    ) -> Result<Vec<crate::C64>, Box<dyn std::error::Error>> {
        let mut widened = None;
        let links = self.links(&mut widened)?.download()?;
        let links: Vec<u8> = links
            .iter()
            .flat_map(|x| (*x as f32).to_le_bytes())
            .collect();
        std::fs::write(format!("{prefix}.links"), links)?;
        let diag = self.diag_f64.download()?;
        let diag: Vec<u8> = diag.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(format!("{prefix}.diag"), diag)?;
        let (neighbor_sites, odd) = self.tables();
        let sites: Vec<u8> = [&[self.sites as u32, self.dim as u32], neighbor_sites, odd]
            .concat()
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        // Written last: the other program waits for it.
        std::fs::write(format!("{prefix}.sites.part"), sites)?;
        std::fs::rename(format!("{prefix}.sites.part"), format!("{prefix}.sites"))?;
        let path = format!("{prefix}.dirs");
        while !std::path::Path::new(&path).exists() {
            std::thread::sleep(std::time::Duration::from_millis(200));
        }
        let raw = std::fs::read(&path)?;
        let values: Vec<f64> = raw
            .chunks_exact(8)
            .map(|b| f64::from_le_bytes(b.try_into().expect("8 bytes")))
            .collect();
        if values.len() != 2 * k * self.sites * self.dim {
            return Err(format!("{path}: {} reals", values.len()).into());
        }
        Ok(values
            .chunks_exact(2)
            .map(|z| crate::C64::new(z[0], z[1]))
            .collect())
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
            SiteMatrices::BlockInverses,
            false,
        );
        self.pass(
            out,
            EVEN,
            None,
            Some(inp),
            Some((odd, true)),
            SiteMatrices::None,
            false,
        );
    }

    /// `out = g_e − B_eo A_oo⁻¹ g_o`, the right-hand side of the Schur system for `D_c c = g`.
    pub fn schur_source(
        &self,
        out: &mut DeviceCoarse<T>,
        g: &DeviceCoarse<T>,
        odd: &mut DeviceCoarse<T>,
    ) {
        crate::fit(odd, g);
        self.pass(
            odd,
            ODD,
            Some(g),
            None,
            None,
            SiteMatrices::BlockInverses,
            false,
        );
        self.pass(
            out,
            EVEN,
            Some(g),
            None,
            Some((odd, true)),
            SiteMatrices::None,
            false,
        );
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
            SiteMatrices::BlockInverses,
            false,
        );
        c.axpy(&vec![C64::new(1.0, 0.0); c.vectors], odd);
    }

    /// `out = A_ee⁻¹ inp` on the even sites, zero on the odd ones.
    pub fn even_block_inverse(&self, out: &mut DeviceCoarse<T>, inp: &DeviceCoarse<T>) {
        self.pass(
            out,
            EVEN,
            Some(inp),
            None,
            None,
            SiteMatrices::BlockInverses,
            false,
        );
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
        self.pass(out, EVEN, Some(inp), None, None, SiteMatrices::None, false);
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

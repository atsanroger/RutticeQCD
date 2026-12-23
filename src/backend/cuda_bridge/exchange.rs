//! Several processes, each with its own device: the hops of the domain-wall operator with the
//! faces of the local lattice exchanged around them (`cuda_bridge/include/fermion/hops.cuh`,
//! `CommInfo`).
//!
//! For every direction cut between processes, a kernel packs each face of the input into a
//! buffer of half spinors (12 reals per spinor of a site: the neighbor term's (1 ∓ γ_μ) w, with the link
//! already applied for a backward neighbor term, so no process needs the links of another). The faces
//! travel while the bulk of the output is computed (the sites none of whose neighbor terms comes from
//! another process); the boundary is computed after, every neighbor term of a site in the order of one
//! process, so the result is that of one process bit for bit.
//!
//! The sites of a face are numbered by their three other coordinates (`index_in_face` in hops.cuh):
//! the device layout keeps the sites of a face apart in memory (blocks of 32 sites in lexical
//! order, a parity numbered x/2), so the faces are gathered by a kernel, which computes the
//! number from the coordinates on both sides; no table of sites is kept or sent.
//!
//! The faces travel from device to device by NCCL (feature `nccl`: NVLink or PCIe within a node,
//! GPUDirect RDMA between nodes), on a stream of their own while the bulk is computed on the
//! default one, the host waiting for nothing; or through the host (`Comm::comm_buffers_f32`,
//! `comm_buffers_f64`: MPI, or the threads of a `LocalComm`), copied off the device into pinned
//! buffers and back on a stream of their own while the bulk is computed, the host waiting once,
//! for the copies off the device (`HostTransport`); or by a CUDA-aware MPI library from device
//! memory (`DeviceMpiTransport`). NCCL where it can be had on every process, then CUDA-aware
//! MPI where the library says it can (`MPIX_Query_cuda_support`), the host otherwise
//! (`RUTTICE_EXCHANGE=host`, `nccl` or `cuda-mpi` chooses, alike on every process). Several ranks of one
//! process on one device (the threads of a `LocalComm` on one GPU) go through the host: they
//! share the default stream, on which NCCL's exchange would never complete.

use super::*;
use crate::comm::{CommBuffers, ExchangeSpec, FACES};
use std::cell::RefCell;
use std::rc::Rc;

/// What the kernels take of an exchange (`BridgeCudaCommInfo`).
#[repr(C)]
pub struct CommInfo {
    d_recv: [*const c_void; FACES],
    bc: [f64; FACES],
    do_comm: [i32; NDim],
    d_boundary: *const i32,
    boundary_sites: i32,
}

/// The sites a kernel computes (`Sites` in hops.cuh).
pub(super) const BULK_SITES: i32 = 1;
pub(super) const BOUNDARY_SITES: i32 = 2;

/// The kernels of several processes in one precision.
pub trait CommReal: Sized + Copy + Default + Send + 'static {
    /// `bridge_cuda_hop_comm`.
    ///
    /// # Safety
    /// As `DeviceReal::hop`; `info` as `CommExchange::around` makes it.
    #[allow(clippy::too_many_arguments)]
    unsafe fn hop_comm(
        out: *mut Self,
        inp: *const Self,
        gauge: *const Self,
        from: *const Self,
        clover: *const Self,
        geometry: *const Geometry,
        kappa: f64,
        fifth: FifthInHops,
        dagger: i32,
        out_even_odd: i32,
        vectors: i32,
        info: *const CommInfo,
        computed_sites: i32,
    );
    /// `bridge_cuda_hop_gemm_comm`: the hops and the product by `matrix` in one pass on a part
    /// of the sites of the output.
    ///
    /// # Safety
    /// As `DeviceReal::hop_gemm`, which this shape must fit (`hop_gemm_fits`); `info` as for
    /// `hop_comm`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn hop_gemm_comm(
        out: *mut Self,
        inp: *const Self,
        gauge: *const Self,
        from: *const Self,
        matrix: *const Self,
        geometry: *const Geometry,
        fifth: FifthInHops,
        dagger: i32,
        out_even_odd: i32,
        vectors: i32,
        info: *const CommInfo,
        computed_sites: i32,
    );
    /// Whether the spinors of a block of `hop_gemm_comm` fit its shared memory for this Ls.
    fn hop_gemm_fits(ls: usize) -> bool;
    /// `bridge_cuda_mdwf_dslash_comm`.
    ///
    /// # Safety
    /// As `DeviceReal::mdwf_dslash`; `info` as for `hop_comm`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn dslash_comm(
        out: *mut Self,
        inp: *const Self,
        gauge: *const Self,
        geometry: *const Geometry,
        params: *const MdwfKernelParams,
        vectors: i32,
        info: *const CommInfo,
        computed_sites: i32,
    );
    /// `bridge_cuda_hop_pack`.
    ///
    /// # Safety
    /// `send` holds the face of `face` for these vectors; `inp` the sites of `in_even_odd`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn hop_pack(
        send: *mut Self,
        inp: *const Self,
        gauge: *const Self,
        geometry: *const Geometry,
        fifth: FifthInHops,
        dagger: i32,
        in_even_odd: i32,
        face: i32,
        vectors: i32,
    );
    /// The buffers of an exchange through the host in this precision.
    fn host_exchange(comm: &dyn crate::Comm, spec: &ExchangeSpec) -> Box<dyn CommBuffers<Self>>;
    /// `ncclDataType_t` of this precision.
    const NCCL_TYPE: i32;
    /// `bridge_cuda_hop_aggregate_faces_comm`.
    ///
    /// # Safety
    /// As `DeviceReal::hop_aggregate_faces`; `info` as for `hop_comm`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn hop_aggregate_faces_comm(
        faces: *mut Self,
        inside: *mut Self,
        inp: *const Self,
        gauge: *const Self,
        geometry: *const Geometry,
        kappa: f64,
        fifth: FifthInHops,
        block: *const i32,
        vectors: i32,
        info: *const CommInfo,
    );
    /// `bridge_cuda_coarse_apply_comm`.
    ///
    /// # Safety
    /// As `DeviceReal::coarse_apply`; `neighbor_copies` a coarse field of `neighbor_copy_sites` sites and as many
    /// vectors, which the neighbors `>= sites` index (null if no site of the list reads one);
    /// `sites` null (every site) or `n_sites` site numbers below `n_coarse`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn coarse_apply_comm(
        out: *mut Self,
        base: *const Self,
        diag_of: *const Self,
        hops_of: *const Self,
        diag: *const Self,
        links: *const Self,
        inverse: *const Self,
        neighbor_sites: *const u32,
        odd: *const u32,
        sizes: [i32; 6],
        neighbor_copies: *const Self,
        neighbor_copy_sites: i32,
        sites: *const u32,
        n_sites: i32,
    );
    /// `bridge_cuda_coarse_gather` and `bridge_cuda_coarse_place`.
    ///
    /// # Safety
    /// Coarse fields of the sizes given, `sites` holding `n` site numbers of `field`.
    unsafe fn coarse_gather(
        buf: *mut Self,
        field: *const Self,
        sites: *const u32,
        n: i32,
        n_coarse: i32,
        dim: i32,
        vectors: i32,
    );
    /// # Safety
    /// As `coarse_gather`.
    unsafe fn coarse_place(
        neighbor_copies: *mut Self,
        buf: *const Self,
        first: i32,
        n: i32,
        neighbor_copy_sites: i32,
        dim: i32,
        vectors: i32,
    );
}

macro_rules! comm_real {
    ($t:ty: $computed_sites:ident, $gemm_part:ident, $gemm_fits:ident, $dslash:ident, $pack:ident, $buffers:ident, $nccl:expr,
     $split:ident, $pass:ident, $gather:ident, $place:ident) => {
        extern "C" {
            fn $split(
                faces: *mut $t,
                inside: *mut $t,
                inp: *const $t,
                gauge: *const $t,
                geometry: *const Geometry,
                kappa: f64,
                mass: f64,
                b5: f64,
                c5: f64,
                block: *const i32,
                vectors: i32,
                info: *const CommInfo,
                stream: *mut c_void,
            );
            fn $pass(
                out: *mut $t,
                base: *const $t,
                diag_of: *const $t,
                hops_of: *const $t,
                diag: *const $t,
                links: *const $t,
                inverse: *const $t,
                neighbor_sites: *const u32,
                odd: *const u32,
                n_coarse: i32,
                dim: i32,
                parity: i32,
                minus: i32,
                gamma5: i32,
                vectors: i32,
                neighbor_copies: *const $t,
                neighbor_copy_sites: i32,
                sites: *const u32,
                n_sites: i32,
                stream: *mut c_void,
            );
            fn $gather(
                buf: *mut $t,
                field: *const $t,
                sites: *const u32,
                n: i32,
                n_coarse: i32,
                dim: i32,
                vectors: i32,
                stream: *mut c_void,
            );
            fn $place(
                neighbor_copies: *mut $t,
                buf: *const $t,
                first: i32,
                n: i32,
                neighbor_copy_sites: i32,
                dim: i32,
                vectors: i32,
                stream: *mut c_void,
            );
            fn $computed_sites(
                out: *mut $t,
                inp: *const $t,
                gauge: *const $t,
                from: *const $t,
                clover: *const $t,
                geometry: *const Geometry,
                kappa: f64,
                mass: f64,
                b5: f64,
                c5: f64,
                dagger: i32,
                out_even_odd: i32,
                vectors: i32,
                info: *const CommInfo,
                computed_sites: i32,
                stream: *mut c_void,
            );
            fn $gemm_part(
                out: *mut $t,
                inp: *const $t,
                gauge: *const $t,
                from: *const $t,
                matrix: *const $t,
                geometry: *const Geometry,
                mass: f64,
                b5: f64,
                c5: f64,
                dagger: i32,
                out_even_odd: i32,
                vectors: i32,
                info: *const CommInfo,
                computed_sites: i32,
                stream: *mut c_void,
            ) -> i32;
            fn $gemm_fits(ls: i32) -> i32;
            fn $dslash(
                out: *mut $t,
                inp: *const $t,
                gauge: *const $t,
                geometry: *const Geometry,
                params: *const MdwfKernelParams,
                vectors: i32,
                info: *const CommInfo,
                computed_sites: i32,
                stream: *mut c_void,
            );
            fn $pack(
                send: *mut $t,
                inp: *const $t,
                gauge: *const $t,
                geometry: *const Geometry,
                mass: f64,
                b5: f64,
                c5: f64,
                dagger: i32,
                in_even_odd: i32,
                face: i32,
                vectors: i32,
                stream: *mut c_void,
            );
        }

        impl CommReal for $t {
            const NCCL_TYPE: i32 = $nccl;
            unsafe fn hop_aggregate_faces_comm(
                faces: *mut $t,
                inside: *mut $t,
                inp: *const $t,
                gauge: *const $t,
                geometry: *const Geometry,
                kappa: f64,
                FifthInHops { mass, b: b5, c: c5 }: FifthInHops,
                block: *const i32,
                vectors: i32,
                info: *const CommInfo,
            ) {
                $split(
                    faces, inside, inp, gauge, geometry, kappa, mass, b5, c5, block, vectors, info,
                    STREAM,
                )
            }
            unsafe fn coarse_apply_comm(
                out: *mut $t,
                base: *const $t,
                diag_of: *const $t,
                hops_of: *const $t,
                diag: *const $t,
                links: *const $t,
                inverse: *const $t,
                neighbor_sites: *const u32,
                odd: *const u32,
                [n_coarse, dim, parity, minus, gamma5, vectors]: [i32; 6],
                neighbor_copies: *const $t,
                neighbor_copy_sites: i32,
                sites: *const u32,
                n_sites: i32,
            ) {
                $pass(
                    out,
                    base,
                    diag_of,
                    hops_of,
                    diag,
                    links,
                    inverse,
                    neighbor_sites,
                    odd,
                    n_coarse,
                    dim,
                    parity,
                    minus,
                    gamma5,
                    vectors,
                    neighbor_copies,
                    neighbor_copy_sites,
                    sites,
                    n_sites,
                    STREAM,
                )
            }
            unsafe fn coarse_gather(
                buf: *mut $t,
                field: *const $t,
                sites: *const u32,
                n: i32,
                n_coarse: i32,
                dim: i32,
                vectors: i32,
            ) {
                $gather(buf, field, sites, n, n_coarse, dim, vectors, STREAM)
            }
            unsafe fn coarse_place(
                neighbor_copies: *mut $t,
                buf: *const $t,
                first: i32,
                n: i32,
                neighbor_copy_sites: i32,
                dim: i32,
                vectors: i32,
            ) {
                $place(
                    neighbor_copies,
                    buf,
                    first,
                    n,
                    neighbor_copy_sites,
                    dim,
                    vectors,
                    STREAM,
                )
            }
            unsafe fn hop_comm(
                out: *mut $t,
                inp: *const $t,
                gauge: *const $t,
                from: *const $t,
                clover: *const $t,
                geometry: *const Geometry,
                kappa: f64,
                FifthInHops { mass, b: b5, c: c5 }: FifthInHops,
                dagger: i32,
                out_even_odd: i32,
                vectors: i32,
                info: *const CommInfo,
                computed_sites: i32,
            ) {
                $computed_sites(
                    out,
                    inp,
                    gauge,
                    from,
                    clover,
                    geometry,
                    kappa,
                    mass,
                    b5,
                    c5,
                    dagger,
                    out_even_odd,
                    vectors,
                    info,
                    computed_sites,
                    STREAM,
                )
            }
            unsafe fn hop_gemm_comm(
                out: *mut $t,
                inp: *const $t,
                gauge: *const $t,
                from: *const $t,
                matrix: *const $t,
                geometry: *const Geometry,
                FifthInHops { mass, b: b5, c: c5 }: FifthInHops,
                dagger: i32,
                out_even_odd: i32,
                vectors: i32,
                info: *const CommInfo,
                computed_sites: i32,
            ) {
                let done = $gemm_part(
                    out,
                    inp,
                    gauge,
                    from,
                    matrix,
                    geometry,
                    mass,
                    b5,
                    c5,
                    dagger,
                    out_even_odd,
                    vectors,
                    info,
                    computed_sites,
                    STREAM,
                );
                assert!(done != 0, "hop_gemm_comm on a shape hop_gemm_fits refuses");
            }
            fn hop_gemm_fits(ls: usize) -> bool {
                // SAFETY: a pure function of Ls, which reads no memory.
                unsafe { $gemm_fits(ls as i32) != 0 }
            }
            unsafe fn dslash_comm(
                out: *mut $t,
                inp: *const $t,
                gauge: *const $t,
                geometry: *const Geometry,
                params: *const MdwfKernelParams,
                vectors: i32,
                info: *const CommInfo,
                computed_sites: i32,
            ) {
                $dslash(
                    out,
                    inp,
                    gauge,
                    geometry,
                    params,
                    vectors,
                    info,
                    computed_sites,
                    STREAM,
                )
            }
            unsafe fn hop_pack(
                send: *mut $t,
                inp: *const $t,
                gauge: *const $t,
                geometry: *const Geometry,
                FifthInHops { mass, b: b5, c: c5 }: FifthInHops,
                dagger: i32,
                in_even_odd: i32,
                face: i32,
                vectors: i32,
            ) {
                $pack(
                    send,
                    inp,
                    gauge,
                    geometry,
                    mass,
                    b5,
                    c5,
                    dagger,
                    in_even_odd,
                    face,
                    vectors,
                    STREAM,
                )
            }
            fn host_exchange(
                comm: &dyn crate::Comm,
                spec: &ExchangeSpec,
            ) -> Box<dyn CommBuffers<$t>> {
                comm.$buffers(spec)
            }
        }
    };
}

comm_real!(f32: bridge_cuda_hop_comm_f32, bridge_cuda_hop_gemm_comm_f32, bridge_cuda_hop_gemm_fits_f32,
    bridge_cuda_mdwf_dslash_comm_f32,
    bridge_cuda_hop_pack_f32, comm_buffers_f32, 7, bridge_cuda_hop_aggregate_faces_comm_f32,
    bridge_cuda_coarse_apply_comm_f32, bridge_cuda_coarse_gather_f32, bridge_cuda_coarse_place_f32);
comm_real!(f64: bridge_cuda_hop_comm_f64, bridge_cuda_hop_gemm_comm_f64, bridge_cuda_hop_gemm_fits_f64,
    bridge_cuda_mdwf_dslash_comm_f64,
    bridge_cuda_hop_pack_f64, comm_buffers_f64, 8, bridge_cuda_hop_aggregate_faces_comm_f64,
    bridge_cuda_coarse_apply_comm_f64, bridge_cuda_coarse_gather_f64, bridge_cuda_coarse_place_f64);

/// What the faces in a set of buffers belong to. Exchanges of one use follow one another, so one
/// set of buffers serves them all; the faces of different uses may be read by one kernel or be
/// under way together.
#[derive(Clone, Copy)]
pub(super) enum FaceUse {
    /// The hops of an operator, whose boundary is computed right after the exchange.
    Hops,
    /// The two fields of the fermion force, which one kernel reads together.
    ForceFirst,
    ForceSecond,
    /// The probing of the coarse operator.
    Probing,
    /// The faces of a coarse field.
    Coarse,
    /// The layers of an extended field of links.
    Links,
    /// The buffers a CUDA-aware MPI library sends from and receives into.
    #[doc(hidden)]
    MpiStaging,
}

const FACE_USES: usize = 7;

/// Device memory of at least the size last asked for: it grows and is kept.
struct FaceBuffer {
    ptr: *mut c_void,
    bytes: usize,
    /// From `cudaMalloc` and not the stream-ordered pool, which some MPI libraries cannot
    /// register.
    outside_pool: bool,
}

impl FaceBuffer {
    const fn empty(outside_pool: bool) -> Self {
        Self {
            ptr: std::ptr::null_mut(),
            bytes: 0,
            outside_pool,
        }
    }

    /// The buffer with room for `bytes` bytes. What it held is lost if it grows.
    fn with_room(&mut self, bytes: usize) -> *mut c_void {
        if bytes > self.bytes {
            self.free();
            self.ptr = match self.outside_pool {
                false => must(device_alloc(bytes)),
                true => {
                    let mut ptr = std::ptr::null_mut();
                    // SAFETY: a place for the pointer.
                    must(check(unsafe { cudaMalloc(&mut ptr, bytes) }));
                    ptr
                }
            };
            self.bytes = bytes;
        }
        self.ptr
    }

    fn free(&mut self) {
        if self.bytes == 0 {
            return;
        }
        // SAFETY: the pointer came from `device_alloc` or `cudaMalloc` with this size and is
        // freed once. The device is waited for first: a transport may still use the buffer on a
        // stream of its own, which the order of the default stream does not cover.
        unsafe {
            cudaDeviceSynchronize();
            match self.outside_pool {
                false => device_free(self.ptr, self.bytes),
                true => {
                    cudaFree(self.ptr);
                }
            }
        }
        (self.ptr, self.bytes) = (std::ptr::null_mut(), 0);
    }
}

impl Drop for FaceBuffer {
    fn drop(&mut self) {
        self.free();
    }
}

/// The buffers of one use: a send and a receive buffer per face.
struct FaceMemory {
    send: [FaceBuffer; FACES],
    recv: [FaceBuffer; FACES],
}

thread_local! {
    /// The buffers of this thread's process by use, shared by all its operators, parities and
    /// numbers of vectors.
    static FACE_MEMORY: RefCell<[FaceMemory; FACE_USES]> = RefCell::new(core::array::from_fn(|k| {
        let buffer = |_| FaceBuffer::empty(k == FaceUse::MpiStaging as usize);
        FaceMemory {
            send: core::array::from_fn(buffer),
            recv: core::array::from_fn(buffer),
        }
    }));
}

/// The faces of one exchange in the shared buffers of their use: `len[f]` reals on face f, null
/// where there are none. They are good until the next exchange of the same use.
#[derive(Clone, Copy)]
pub(super) struct Faces<T> {
    pub(super) send: [*mut T; FACES],
    pub(super) recv: [*mut T; FACES],
    len: [usize; FACES],
}

impl<T: DeviceReal> Faces<T> {
    /// Room for `len[f]` reals to and from each face in the buffers of `of`.
    pub(super) fn new(of: FaceUse, len: [usize; FACES]) -> Self {
        FACE_MEMORY.with(|memory| {
            let memory = &mut memory.borrow_mut()[of as usize];
            let room = |buffers: &mut [FaceBuffer; FACES]| {
                core::array::from_fn(|f| match len[f] {
                    0 => std::ptr::null_mut(),
                    n => buffers[f].with_room(n * std::mem::size_of::<T>()).cast(),
                })
            };
            Self {
                send: room(&mut memory.send),
                recv: room(&mut memory.recv),
                len,
            }
        })
    }

    /// What is in `send` to the neighbors in `lat`, into `recv` from them; `between` launches
    /// the work that needs neither while the faces travel. When this returns, what is launched
    /// next on the default stream sees what arrived.
    pub(super) fn exchange(&self, lat: &Lattice, between: impl FnOnce()) {
        let transport = kept_transport::<T>(lat, self.len);
        travel(
            &mut transport.borrow_mut(),
            self,
            &neighbor_ranks(lat),
            between,
        );
    }
}

/// The device memory of the buffers of this thread's process, in bytes.
#[doc(hidden)]
pub fn face_buffer_bytes() -> usize {
    FACE_MEMORY.with(|memory| {
        let of = |b: &[FaceBuffer; FACES]| b.iter().map(|b| b.bytes).sum::<usize>();
        let memory = memory.borrow();
        memory.iter().map(|m| of(&m.send) + of(&m.recv)).sum()
    })
}

/// NCCL between the devices of the processes.
#[cfg(feature = "nccl")]
mod nccl {
    use super::*;
    use std::os::raw::c_char;
    use std::sync::Mutex;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct UniqueId {
        internal: [c_char; 128],
    }

    extern "C" {
        fn ncclGetUniqueId(id: *mut UniqueId) -> i32;
        fn ncclCommInitRank(comm: *mut *mut c_void, nranks: i32, id: UniqueId, rank: i32) -> i32;
        fn ncclCommDestroy(comm: *mut c_void) -> i32;
        fn ncclCommGetAsyncError(comm: *mut c_void, error: *mut i32) -> i32;
        fn ncclGroupStart() -> i32;
        fn ncclGroupEnd() -> i32;
        fn ncclSend(
            buf: *const c_void,
            count: usize,
            datatype: i32,
            peer: i32,
            comm: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        fn ncclRecv(
            buf: *mut c_void,
            count: usize,
            datatype: i32,
            peer: i32,
            comm: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
    }

    fn nccl_check(code: i32, what: &str) {
        assert_eq!(code, 0, "NCCL: {what} returned {code}");
    }

    /// `ncclInProgress`: an operation of a non-blocking communicator not yet finished.
    const IN_PROGRESS: i32 = 7;

    /// The devices of this process that have a communicator. NCCL cannot run two ranks of one
    /// communicator on one device of one process (the threads of a `LocalComm` on one GPU: they
    /// share the default stream, and the exchange never completes), so a second claim fails.
    static CLAIMED: Mutex<Vec<i32>> = Mutex::new(Vec::new());

    /// A device claimed for a communicator, released on drop.
    struct Claim(i32);

    impl Claim {
        /// The current device, unless a communicator of this process has it already.
        fn current() -> Option<Self> {
            let mut device = 0;
            // SAFETY: a place for the ordinal.
            must(check(unsafe { cudaGetDevice(&mut device) }));
            let mut claimed = CLAIMED.lock().unwrap_or_else(|e| e.into_inner());
            if claimed.contains(&device) {
                return None;
            }
            claimed.push(device);
            Some(Self(device))
        }
    }

    impl Drop for Claim {
        fn drop(&mut self) {
            let mut claimed = CLAIMED.lock().unwrap_or_else(|e| e.into_inner());
            claimed.retain(|&d| d != self.0);
        }
    }

    /// The NCCL communicator of the processes of a lattice, the stream the faces travel on, and
    /// the events between it and the default stream.
    pub(in super::super) struct Nccl {
        comm: *mut c_void,
        stream: *mut c_void,
        packed: *mut c_void,
        arrived: *mut c_void,
        _device: Claim,
    }

    impl Drop for Nccl {
        fn drop(&mut self) {
            // SAFETY: the handles made in `new`, destroyed once. The last exchange is waited for
            // before its communicator goes; the events may still be pending, which
            // `cudaEventDestroy` allows.
            unsafe {
                cudaStreamSynchronize(self.stream);
                ncclCommDestroy(self.comm);
                cudaStreamDestroy(self.stream);
                cudaEventDestroy(self.packed);
                cudaEventDestroy(self.arrived);
            }
        }
    }

    /// The communicator made for (rank, size), or none if NCCL could not be had.
    type Made = Option<((usize, usize), Option<Rc<Nccl>>)>;

    thread_local! {
        /// The communicator of this thread's process.
        static MADE: RefCell<Made> = const { RefCell::new(None) };
    }

    /// Drops this thread's communicator (`release_exchanges`).
    #[cfg(feature = "mpi")]
    pub(in super::super) fn release() {
        MADE.with(|made| made.borrow_mut().take());
    }

    impl Nccl {
        /// The communicator of the processes of `comm` (every one of them calls this), none if
        /// NCCL fails on any of them (several processes on one device, or several ranks of a
        /// `LocalComm` on one device): then all of them go through the host.
        pub(in super::super) fn of(comm: &dyn crate::Comm) -> Option<Rc<Self>> {
            let key = (comm.rank(), comm.size());
            MADE.with(|made| {
                let mut made = made.borrow_mut();
                if let Some((k, nccl)) = made.as_ref() {
                    if *k == key {
                        return nccl.clone();
                    }
                }
                let nccl = Self::new(comm).map(Rc::new);
                *made = Some((key, nccl.clone()));
                nccl
            })
        }

        fn new(comm: &dyn crate::Comm) -> Option<Self> {
            // The identifier of rank 0 to every process, a byte in each real of a sum.
            // The device is claimed before the sum, released (on failure) after it, so every
            // rank sees the claims of the others.
            let mut id = UniqueId { internal: [0; 128] };
            let device = Claim::current();
            let mut failed = f64::from(u8::from(device.is_none()));
            if comm.rank() == 0 {
                // SAFETY: a place for the identifier.
                failed += f64::from(u8::from(unsafe { ncclGetUniqueId(&mut id) } != 0));
            }
            let mut bytes: Vec<f64> = id.internal.iter().map(|&b| f64::from(b as u8)).collect();
            bytes.push(failed);
            comm.sum(&mut bytes);
            let device = device.filter(|_| bytes[128] == 0.0)?;
            for (b, x) in id.internal.iter_mut().zip(&bytes) {
                *b = *x as u8 as c_char;
            }
            let mut raw: *mut c_void = std::ptr::null_mut();
            // SAFETY: a place for the communicator; every process passes the same identifier.
            let code =
                unsafe { ncclCommInitRank(&mut raw, comm.size() as i32, id, comm.rank() as i32) };
            let mut failed = [f64::from(u8::from(code != 0))];
            comm.sum(&mut failed);
            if failed[0] != 0.0 {
                if code == 0 {
                    // SAFETY: made just above.
                    unsafe { ncclCommDestroy(raw) };
                }
                // SAFETY: no arguments; NCCL's failure is not an error of the kernels.
                unsafe { cudaGetLastError() };
                return None;
            }
            let (mut stream, mut packed, mut arrived) = (
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            );
            // SAFETY: places for the handles; 1 is cudaStreamNonBlocking (the stream does not
            // wait for the default one) and 2 cudaEventDisableTiming.
            unsafe {
                must(check(cudaStreamCreateWithFlags(&mut stream, 1)));
                must(check(cudaEventCreateWithFlags(&mut packed, 2)));
                must(check(cudaEventCreateWithFlags(&mut arrived, 2)));
            }
            Some(Self {
                comm: raw,
                stream,
                packed,
                arrived,
                _device: device,
            })
        }

        /// The faces from `send` to the neighbors, into `recv` from them, on the stream of the
        /// exchange once the default stream has packed them; the default stream waits for them
        /// from `wait` on, which is called after the work that does not need them is launched.
        pub(in super::super) fn exchange<T: CommReal>(
            &self,
            faces: &Faces<T>,
            neighbor_ranks: &[usize; FACES],
        ) {
            // An error NCCL found in an earlier exchange (a peer or the network gone) stops the
            // run here rather than letting the next one wait for ever. A hang inside an
            // exchange is not caught: the host waits for the device only in a later copy.
            let mut error = 0;
            // SAFETY: a place for the code; the communicator is this one's.
            nccl_check(
                unsafe { ncclCommGetAsyncError(self.comm, &mut error) },
                "ncclCommGetAsyncError",
            );
            assert!(
                error == 0 || error == IN_PROGRESS,
                "NCCL: the communicator reports error {error} from an earlier exchange"
            );
            // SAFETY: the buffers are those of the faces, of the same length on both sides
            // (`CommExchange::exchange`); the handles are this communicator's.
            unsafe {
                must(check(cudaEventRecord(self.packed, STREAM)));
                must(check(cudaStreamWaitEvent(self.stream, self.packed, 0)));
                nccl_check(ncclGroupStart(), "ncclGroupStart");
                // The sends in the order of the faces, the receives in that of the faces they
                // left by (what arrives on face f left the neighbor by the opposite face), so
                // that two messages between the same two processes (two processes along a
                // direction) are matched in the same order on both sides.
                for (face, &n) in faces.len.iter().enumerate() {
                    if n > 0 {
                        let peer = neighbor_ranks[face] as i32;
                        let p = faces.send[face].cast_const().cast();
                        nccl_check(
                            ncclSend(p, n, T::NCCL_TYPE, peer, self.comm, self.stream),
                            "ncclSend",
                        );
                    }
                }
                for left_by in 0..FACES {
                    let face = crate::comm::opposite_face(left_by);
                    if faces.len[face] > 0 {
                        let peer = neighbor_ranks[face] as i32;
                        nccl_check(
                            ncclRecv(
                                faces.recv[face].cast(),
                                faces.len[face],
                                T::NCCL_TYPE,
                                peer,
                                self.comm,
                                self.stream,
                            ),
                            "ncclRecv",
                        );
                    }
                }
                nccl_check(ncclGroupEnd(), "ncclGroupEnd");
                must(check(cudaEventRecord(self.arrived, self.stream)));
            }
        }

        /// The default stream waits for the faces.
        pub(in super::super) fn wait(&self) {
            // SAFETY: the handles are this communicator's.
            must(check(unsafe {
                cudaStreamWaitEvent(STREAM, self.arrived, 0)
            }));
        }
    }
}

/// How the faces travel.
enum Transport<T> {
    /// Through the host, by `Comm`.
    Host(HostTransport<T>),
    /// From device to device.
    #[cfg(feature = "nccl")]
    Nccl(Rc<nccl::Nccl>),
    /// From device memory by MPI itself (CUDA-aware MPI).
    DeviceMpi(DeviceMpiTransport),
}

/// The faces handed to a CUDA-aware MPI library (`Comm::device_exchange`) from buffers of
/// their own (`FaceUse::MpiStaging`), allocated by `cudaMalloc` outside the stream-ordered pool, which some libraries
/// cannot register; the faces are copied there and back on the device (default stream).
///
/// The host waits for the copies into the buffers, after the caller has launched the bulk;
/// MPI then moves the faces while the bulk runs, and the copies back follow on the default
/// stream.
struct DeviceMpiTransport {
    exchange: Box<dyn crate::comm::DeviceExchange>,
    /// The faces copied into the buffers MPI sends from (default stream).
    copied: *mut c_void,
}

impl DeviceMpiTransport {
    fn new(exchange: Box<dyn crate::comm::DeviceExchange>) -> Self {
        let mut copied = std::ptr::null_mut();
        // SAFETY: a place for the handle; 2 is cudaEventDisableTiming.
        must(check(unsafe { cudaEventCreateWithFlags(&mut copied, 2) }));
        Self { exchange, copied }
    }

    /// The faces to the neighbors and from them, `between` launched before the host waits.
    fn travel<T: DeviceReal>(&mut self, faces: &Faces<T>, between: impl FnOnce()) {
        let staging = Faces::<T>::new(FaceUse::MpiStaging, faces.len);
        let copy = |to: *mut T, from: *mut T, n: usize| {
            if n > 0 {
                // SAFETY: both ranges hold `n` reals on the device (`Faces::new`) and belong to
                // different uses, so they do not overlap.
                must(check(unsafe {
                    cudaMemcpyAsync(
                        to.cast(),
                        from.cast_const().cast(),
                        n * std::mem::size_of::<T>(),
                        DEVICE_TO_DEVICE,
                        STREAM,
                    )
                }));
            }
        };
        for (f, &n) in faces.len.iter().enumerate() {
            copy(staging.send[f], faces.send[f], n);
        }
        // SAFETY: the handle is this transport's.
        must(check(unsafe { cudaEventRecord(self.copied, STREAM) }));
        between();
        // SAFETY: as above. After the wait the faces are in `staging.send`, and the copies out of
        // `staging.recv` of the last exchange are complete (they were before on the stream).
        must(check(unsafe { cudaEventSynchronize(self.copied) }));
        // SAFETY: the buffers hold `len[f]` reals of device memory, left to MPI until `wait`.
        unsafe {
            self.exchange.start(
                staging.send.map(|p| p.cast_const().cast()),
                staging.recv.map(|p| p.cast()),
            );
        }
        self.exchange.wait();
        for (f, &n) in faces.len.iter().enumerate() {
            copy(faces.recv[f], staging.recv[f], n);
        }
    }
}

impl Drop for DeviceMpiTransport {
    fn drop(&mut self) {
        // SAFETY: the handle is this transport's, destroyed once.
        unsafe { cudaEventDestroy(self.copied) };
    }
}

/// The faces through the host: copied off the device on a stream of their own, exchanged by
/// `Comm` (MPI, or the threads of a `LocalComm`), copied back on that stream.
///
/// The host waits once, for the copies off the device, and only after the caller has launched
/// the bulk on the default stream; the copies back are waited for by the default stream, not
/// by the host. The copies over the bus go through pinned buffers of the transport
/// (`PinnedHost`), so that they run at the speed of the bus; the faces move between those and
/// the buffers of `Comm` by a copy on the host.
struct HostTransport<T> {
    buffers: Box<dyn CommBuffers<T>>,
    /// The stream of the copies, which does not wait for the default stream by itself
    /// (cudaStreamNonBlocking).
    stream: *mut c_void,
    /// The faces packed (on the default stream), copied off the device, copied back (both on
    /// `stream`).
    packed: *mut c_void,
    copied_off: *mut c_void,
    copied_back: *mut c_void,
    /// Pinned buffers of the faces sent and received, one of each per face.
    send_pinned: Vec<PinnedHost<T>>,
    recv_pinned: Vec<PinnedHost<T>>,
}

impl<T: DeviceReal> HostTransport<T> {
    /// The copies of `buffers`, whose faces have `len` reals.
    fn new(buffers: Box<dyn CommBuffers<T>>, len: &[usize; FACES]) -> Self {
        let (mut stream, mut packed, mut copied_off, mut copied_back) = (
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        );
        // SAFETY: places for the handles; 1 is cudaStreamNonBlocking and 2
        // cudaEventDisableTiming.
        unsafe {
            must(check(cudaStreamCreateWithFlags(&mut stream, 1)));
            must(check(cudaEventCreateWithFlags(&mut packed, 2)));
            must(check(cudaEventCreateWithFlags(&mut copied_off, 2)));
            must(check(cudaEventCreateWithFlags(&mut copied_back, 2)));
        }
        let pinned =
            || -> Vec<PinnedHost<T>> { len.iter().map(|&n| must(PinnedHost::new(n))).collect() };
        Self {
            buffers,
            stream,
            packed,
            copied_off,
            copied_back,
            send_pinned: pinned(),
            recv_pinned: pinned(),
        }
    }

    /// The faces to the neighbors and from them, `between` launched once the copies off the
    /// device are under way.
    fn travel(&mut self, faces: &Faces<T>, between: impl FnOnce()) {
        let bytes = |n: usize| n * std::mem::size_of::<T>();
        // SAFETY: the handles are this transport's; the stream of the copies starts after what
        // the default stream has launched (the packing).
        unsafe {
            must(check(cudaEventRecord(self.packed, STREAM)));
            must(check(cudaStreamWaitEvent(self.stream, self.packed, 0)));
        }
        for (face, &n) in faces.len.iter().enumerate() {
            if n > 0 {
                let to = &mut self.send_pinned[face];
                assert_eq!(to.len(), n);
                // SAFETY: both ranges hold `len` reals of T. The host buffer is not touched
                // again before `copied_off` has been waited for below; the device buffer is
                // packed again only by a later exchange, after that wait.
                must(check(unsafe {
                    cudaMemcpyAsync(
                        to.as_mut_ptr().cast(),
                        faces.send[face].cast_const().cast(),
                        bytes(n),
                        DEVICE_TO_HOST,
                        self.stream,
                    )
                }));
            }
        }
        // SAFETY: the handles are this transport's.
        must(check(unsafe {
            cudaEventRecord(self.copied_off, self.stream)
        }));
        between();
        // SAFETY: as above. After the wait the copies off the device are complete, and so is
        // everything before them on the stream, the copies back of the last exchange too: MPI
        // may write the receive buffers, and the pinned buffers may be written, from now on.
        must(check(unsafe { cudaEventSynchronize(self.copied_off) }));
        for (face, &n) in faces.len.iter().enumerate() {
            if n > 0 {
                self.buffers
                    .send_buffer(face)
                    .copy_from_slice(&self.send_pinned[face]);
            }
        }
        self.buffers.start();
        self.buffers.wait();
        for (face, &n) in faces.len.iter().enumerate() {
            if n > 0 {
                let from = &mut self.recv_pinned[face];
                from.copy_from_slice(self.buffers.recv_buffer(face));
                assert_eq!(from.len(), n);
                // SAFETY: as above, the other way. The host buffer is next written in the
                // next exchange, after its wait for `copied_off`, which comes after this copy
                // on the stream; the device buffer is read by what the default stream launches
                // after its wait for `copied_back`.
                must(check(unsafe {
                    cudaMemcpyAsync(
                        faces.recv[face].cast(),
                        from.as_ptr().cast(),
                        bytes(n),
                        HOST_TO_DEVICE,
                        self.stream,
                    )
                }));
            }
        }
        // SAFETY: the handles are this transport's.
        unsafe {
            must(check(cudaEventRecord(self.copied_back, self.stream)));
            must(check(cudaStreamWaitEvent(STREAM, self.copied_back, 0)));
        }
    }
}

impl<T> Drop for HostTransport<T> {
    fn drop(&mut self) {
        // SAFETY: the handles are this transport's. The copies are complete before the pinned
        // buffers go back to their cache (after this function, with the fields).
        unsafe {
            cudaStreamSynchronize(self.stream);
            cudaStreamDestroy(self.stream);
            cudaEventDestroy(self.packed);
            cudaEventDestroy(self.copied_off);
            cudaEventDestroy(self.copied_back);
        }
    }
}

/// Says once how the faces travel; a warning where it is the slow way and nobody asked for it.
fn report_transport(lat: &Lattice, how: &str, warning: bool) {
    static REPORTED: std::sync::Once = std::sync::Once::new();
    if lat.comm.rank() == 0 {
        REPORTED.call_once(|| {
            let text = format!("the faces between processes travel {how}");
            match warning {
                true => crate::notice::warn(text),
                false => crate::notice::info(text),
            }
        });
    }
}

/// The transport of the exchanges `spec` describes on the processes of `lat`: NCCL where every
/// process can have it (feature `nccl`), else CUDA-aware MPI where the library of every process
/// says it sends device memory, the host otherwise; `RUTTICE_EXCHANGE=host`, `nccl` or
/// `cuda-mpi` chooses. The transport is kept for many exchanges. Every process calls it at the same point.
fn transport_for<T: DeviceReal>(lat: &Lattice, spec: &ExchangeSpec) -> Transport<T> {
    let choices = ["", "host", "nccl", "cuda-mpi"];
    let choice = VOTED.with(|voted| match voted.get() {
        Some(choice) => choice,
        None => {
            let choice = vote(lat, &choices);
            voted.set(Some(choice));
            choice
        }
    });
    let wanted = choices[choice];
    #[cfg(feature = "nccl")]
    {
        let nccl = match wanted {
            "host" => None,
            "nccl" => Some(
                nccl::Nccl::of(lat.comm.as_ref())
                    .expect("RUTTICE_EXCHANGE=nccl, but NCCL cannot be had on every process"),
            ),
            _ => nccl::Nccl::of(lat.comm.as_ref()),
        };
        if let Some(nccl) = nccl {
            report_transport(lat, "by NCCL", false);
            return Transport::Nccl(nccl);
        }
    }
    assert!(
        wanted != "nccl" || cfg!(feature = "nccl"),
        "RUTTICE_EXCHANGE=nccl needs a program built with the feature nccl"
    );
    // CUDA-aware MPI where the library says it sends device memory, or where it cannot say and
    // the run asks for it; every process alike.
    let says = lat.comm.sends_device_memory();
    assert!(
        !(wanted == "cuda-mpi" && says == Some(false)),
        "RUTTICE_EXCHANGE=cuda-mpi, but the MPI library says it cannot send device memory (MPIX_Query_cuda_support)"
    );
    if matches!(wanted, "" | "cuda-mpi") {
        let usable = says == Some(true) || (wanted == "cuda-mpi" && says.is_none());
        let mut count = [f64::from(u8::from(usable))];
        lat.comm.sum(&mut count);
        let bytes = spec.len.map(|n| n * std::mem::size_of::<T>());
        let exchange = (count[0] as usize == lat.comm.size())
            .then(|| lat.comm.device_exchange(spec.neighbor_ranks, bytes))
            .flatten();
        match exchange {
            Some(exchange) => {
                report_transport(lat, "by MPI from device memory (CUDA-aware MPI)", false);
                return Transport::DeviceMpi(DeviceMpiTransport::new(exchange));
            }
            None => assert!(
                wanted != "cuda-mpi",
                "RUTTICE_EXCHANGE=cuda-mpi, but not every process has an MPI library that sends device memory"
            ),
        }
    }
    report_transport(
        lat,
        if wanted == "host" {
            "through the host (RUTTICE_EXCHANGE=host)"
        } else if cfg!(feature = "nccl") {
            "through the host: neither NCCL nor CUDA-aware MPI could be had on every process"
        } else {
            "through the host: the program is built without the feature nccl, and the MPI library does not say it sends device memory"
        },
        wanted != "host",
    );
    Transport::Host(HostTransport::new(
        T::host_exchange(lat.comm.as_ref(), spec),
        &spec.len,
    ))
}

thread_local! {
    /// The transport this thread's process chose (an index into the choices of
    /// `transport_for`), voted on once: every process makes its transports at the same points,
    /// so all of them vote the first time together.
    static VOTED: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    /// The transports of this thread's process, the last used at the end.
    static KEPT: RefCell<Vec<(TransportKey, Rc<dyn std::any::Any>)>> = const { RefCell::new(Vec::new()) };
}

/// What a transport is made for: the precision, the ranks across the faces, the reals of each face.
type TransportKey = (std::any::TypeId, [usize; FACES], [usize; FACES]);

/// Transports kept. Through the host each has host memory for its faces, and a solve that drops
/// converged vectors goes through many sizes, so the one not used for longest is given up.
const TRANSPORTS_KEPT: usize = 8;

/// The transport for faces of `len` reals between the processes of `lat`, made on first use. The
/// processes use the same sizes in the same order, so they make and drop transports together.
fn kept_transport<T: DeviceReal>(lat: &Lattice, len: [usize; FACES]) -> Rc<RefCell<Transport<T>>> {
    let neighbor_ranks = neighbor_ranks(lat);
    let key = (std::any::TypeId::of::<T>(), neighbor_ranks, len);
    KEPT.with(|kept| {
        let mut kept = kept.borrow_mut();
        let entry = match kept.iter().position(|(k, _)| *k == key) {
            Some(at) => kept.remove(at),
            None => {
                if kept.len() == TRANSPORTS_KEPT {
                    kept.remove(0);
                }
                let spec = ExchangeSpec {
                    neighbor_ranks,
                    len,
                };
                let made: Rc<dyn std::any::Any> =
                    Rc::new(RefCell::new(transport_for::<T>(lat, &spec)));
                (key, made)
            }
        };
        let transport = entry.1.clone();
        kept.push(entry);
        transport
            .downcast()
            .unwrap_or_else(|_| unreachable!("kept for this precision"))
    })
}

/// The index into `choices` (unset, then the values of `RUTTICE_EXCHANGE`) that every process
/// of `lat` has chosen alike; panics if they differ.
fn vote(lat: &Lattice, choices: &[&str]) -> usize {
    let choice = crate::env::choice("RUTTICE_EXCHANGE", &choices[1..]).map_or(0, |c| c + 1);
    // Every process must choose alike, or those that try NCCL wait in its collective calls
    // for those that do not.
    let mut votes = vec![0.0; choices.len()];
    votes[choice] = 1.0;
    lat.comm.sum(&mut votes);
    assert_eq!(
        votes[choice],
        lat.comm.size() as f64,
        "RUTTICE_EXCHANGE differs between the processes (unset, {}: {votes:?}); set it alike on all",
        choices[1..].join(", ")
    );
    choice
}

/// The faces to the neighbors and from them, `between` launched while they travel; when this
/// returns, what is launched next on the default stream sees them.
fn travel<T: DeviceReal>(
    transport: &mut Transport<T>,
    faces: &Faces<T>,
    #[allow(unused_variables)] neighbor_ranks: &[usize; FACES],
    between: impl FnOnce(),
) {
    match transport {
        #[cfg(feature = "nccl")]
        Transport::Nccl(nccl) => {
            nccl.exchange(faces, neighbor_ranks);
            between();
            nccl.wait();
        }
        Transport::Host(host) => host.travel(faces, between),
        Transport::DeviceMpi(mpi) => mpi.travel(faces, between),
    }
}

/// The ranks on the other side of the faces of the local lattice of `lat`.
pub(super) fn neighbor_ranks(lat: &Lattice) -> [usize; FACES] {
    Stencil::nearest(lat, [Boundary::Periodic; NDim])
        .exchange_spec(1)
        .neighbor_ranks
}

/// Drops the transports this thread keeps (`KEPT`, and NCCL's communicator) and the buffers MPI may
/// have registered, so that they are
/// destroyed while MPI still runs: thread-local values are dropped only when their thread
/// ends, after `MPI_Finalize`.
#[cfg(feature = "mpi")]
pub(crate) fn release_exchanges() {
    KEPT.with(|kept| kept.borrow_mut().clear());
    FACE_MEMORY.with(|memory| {
        for m in memory.borrow_mut().iter_mut() {
            m.send
                .iter_mut()
                .chain(&mut m.recv)
                .for_each(FaceBuffer::free);
        }
    });
    #[cfg(feature = "nccl")]
    nccl::release();
}

/// Site numbers on the device: the boundary of an output.
struct DeviceSites {
    ptr: *mut i32,
    len: usize,
}

impl DeviceSites {
    fn upload(sites: &[i32]) -> Result<Self, CudaError> {
        let bytes = std::mem::size_of_val(sites);
        let ptr = device_alloc(bytes)?.cast::<i32>();
        if bytes > 0 {
            // SAFETY: the device range was allocated with `bytes` bytes.
            check(unsafe { cudaMemcpy(ptr.cast(), sites.as_ptr().cast(), bytes, HOST_TO_DEVICE) })?;
        }
        Ok(Self {
            ptr,
            len: sites.len(),
        })
    }
}

impl Drop for DeviceSites {
    fn drop(&mut self) {
        // SAFETY: from `device_alloc` with this size, freed once.
        unsafe { device_free(self.ptr.cast(), self.len * std::mem::size_of::<i32>()) }
    }
}

/// How the lattice of an operator is cut between processes, and the boundary of its outputs.
pub(super) struct CommExchange<T> {
    lat: Arc<Lattice>,
    /// Directions cut between processes.
    do_comm: [bool; NDim],
    /// What multiplies a neighbor term that arrives on each face: the boundary of the whole lattice where
    /// the face is on it, 1 elsewhere.
    bc: [f64; FACES],
    /// The boundary sites of the outputs so far: on the whole lattice, the even, the odd sites.
    boundaries: [std::cell::OnceCell<DeviceSites>; 3],
    reals: std::marker::PhantomData<T>,
}

/// The factor of a boundary.
fn factor(b: Boundary) -> f64 {
    match b {
        Boundary::Periodic => 1.0,
        Boundary::Antiperiodic => -1.0,
        Boundary::Dirichlet => 0.0,
        Boundary::Phase(..) => {
            panic!("the CUDA kernels take periodic, antiperiodic and Dirichlet boundaries")
        }
    }
}

impl<T: DeviceReal> CommExchange<T> {
    /// None on one process. The local extents are even and at least 2 in every direction (so a
    /// site has the parity of its global coordinates, and a face is a layer of its own).
    pub(super) fn of(lat: &Arc<Lattice>, boundary: [Boundary; NDim]) -> Option<Rc<Self>> {
        if lat.comm.size() == 1 {
            return None;
        }
        assert!(
            lat.local.iter().all(|l| l % 2 == 0),
            "the CUDA backend on several processes needs even local extents, not {:?}",
            lat.local
        );
        let do_comm = core::array::from_fn(|mu| lat.grid[mu] > 1);
        let bc = core::array::from_fn(|face| {
            let mu = face % NDim;
            let edge = if face < NDim {
                lat.origin[mu] + lat.local[mu] == lat.global[mu]
            } else {
                lat.origin[mu] == 0
            };
            if edge {
                factor(boundary[mu])
            } else {
                1.0
            }
        });
        Some(Rc::new(Self {
            lat: lat.clone(),
            do_comm,
            bc,
            boundaries: Default::default(),
            reals: std::marker::PhantomData,
        }))
    }

    /// The smallest `n` of the processes. Every process calls it.
    pub(super) fn smallest_of_processes(&self, n: usize) -> usize {
        self.lat.comm.smallest(n as f64) as usize
    }

    /// The sites of a face, on the whole lattice or on one parity.
    fn sites_in_face(&self, mu: usize, half: bool) -> usize {
        let all = self.lat.num_sites() / self.lat.local[mu];
        if half {
            all / 2
        } else {
            all
        }
    }

    /// The sites of the output (parity `to`, or the whole lattice) one of whose neighbor terms comes from
    /// another process, in the numbering of the output.
    fn boundary(&self, to: Option<Parity>) -> Vec<i32> {
        let [nx, ny, nz, nt] = self.lat.local;
        let on = |x: [usize; NDim]| {
            (0..NDim).any(|mu| self.do_comm[mu] && (x[mu] == 0 || x[mu] + 1 == self.lat.local[mu]))
        };
        let mut sites = Vec::new();
        for t in 0..nt {
            for z in 0..nz {
                for y in 0..ny {
                    for x in 0..nx {
                        let number = match to {
                            None => x + nx * (y + ny * (z + nz * t)),
                            Some(p) if (x + y + z + t) % 2 == p.index() => {
                                x / 2 + (nx / 2) * (y + ny * (z + nz * t))
                            }
                            Some(_) => continue,
                        };
                        if on([x, y, z, t]) {
                            sites.push(number as i32);
                        }
                    }
                }
            }
        }
        sites
    }

    /// The faces of `vectors` fields with `ls` spinors per site, for an output on parity `to` or on
    /// the whole lattice.
    fn faces(&self, of: FaceUse, to: Option<Parity>, vectors: usize, ls: usize) -> Faces<T> {
        let len = core::array::from_fn(|face| {
            let mu = face % NDim;
            if self.do_comm[mu] {
                12 * ls * vectors * self.sites_in_face(mu, to.is_some())
            } else {
                0
            }
        });
        Faces::new(of, len)
    }

    /// Packs the faces of `inp` into `faces` and gives what the kernels take of them.
    #[allow(clippy::too_many_arguments)]
    fn pack(
        &self,
        faces: &Faces<T>,
        geometry: &Geometry,
        gauge: *const T,
        inp: &DeviceSpinor<T>,
        to: Option<Parity>,
        fifth: FifthInHops,
        dagger: bool,
    ) -> CommInfo {
        let in_even_odd = parity_number(to.map(Parity::flip));
        for face in 0..FACES {
            if faces.len[face] > 0 {
                // SAFETY: the buffer holds the face for these vectors and Ls; `inp` is on the
                // parity the kernel is told.
                unsafe {
                    T::hop_pack(
                        faces.send[face],
                        inp.data.ptr,
                        gauge,
                        geometry,
                        fifth,
                        i32::from(dagger),
                        in_even_odd,
                        face as i32,
                        inp.vectors as i32,
                    );
                }
            }
        }
        let boundary = self.boundaries[to.map_or(0, |p| 1 + p.index())]
            .get_or_init(|| must(DeviceSites::upload(&self.boundary(to))));
        CommInfo {
            d_recv: faces.recv.map(|p| p.cast_const().cast()),
            bc: self.bc,
            do_comm: self.do_comm.map(i32::from),
            d_boundary: boundary.ptr,
            boundary_sites: boundary.len as i32,
        }
    }

    /// The hops `run(info, part)` with the faces of `inp` exchanged around them: the faces packed
    /// (the neighbor terms of the hops `H (b − c Y)` of `fifth`, `dagger`), sent while the bulk is
    /// computed, then the boundary. `to`: the parity of the output (`inp` on the other), or the
    /// whole lattice.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn around(
        &self,
        geometry: &Geometry,
        gauge: *const T,
        inp: &DeviceSpinor<T>,
        to: Option<Parity>,
        fifth: FifthInHops,
        dagger: bool,
        mut run: impl FnMut(&CommInfo, i32),
    ) {
        let faces = self.faces(FaceUse::Hops, to, inp.vectors, inp.ls);
        let args = self.pack(&faces, geometry, gauge, inp, to, fifth, dagger);
        faces.exchange(&self.lat, || run(&args, BULK_SITES));
        run(&args, BOUNDARY_SITES);
    }

    /// The faces of `inp` on the whole lattice exchanged, for a kernel that reads every neighbor term of
    /// every site from them. The faces are good until the next exchange for the use `of`.
    pub(super) fn exchanged(
        &self,
        geometry: &Geometry,
        gauge: *const T,
        inp: &DeviceSpinor<T>,
        fifth: FifthInHops,
        of: FaceUse,
    ) -> CommInfo {
        let faces = self.faces(of, None, inp.vectors, inp.ls);
        let args = self.pack(&faces, geometry, gauge, inp, None, fifth, false);
        faces.exchange(&self.lat, || {});
        args
    }
}

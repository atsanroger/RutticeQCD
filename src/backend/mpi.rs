//! `Comm` on top of an MPI library. Built with the feature `mpi`, which needs an MPI
//! installation and libclang.

use crate::comm::{opposite_face, Comm, CommBuffers, DeviceExchange, ExchangeSpec, FACES};
use ::mpi::ffi;
use ::mpi::topology::Communicator;
use ::mpi::traits::AsRaw;
use ::mpi::Threading;
use std::os::raw::{c_int, c_void};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// Reals of a reduction gathered at once. The buffer for them has this length times the number of
/// processes, however long the reduction is.
const SUMMED_AT_ONCE: usize = 1 << 16;

/// The world communicator, and the lock that serializes the calls made through it.
#[derive(Clone)]
struct World {
    raw: ffi::MPI_Comm,
    calls: Arc<Mutex<()>>,
}

// SAFETY: `raw` is the handle of MPI_COMM_WORLD, which stays valid from initialization to
// finalization and is not changed by anything here. MPI was initialized with at least
// `Threading::Serialized` (checked in `run`), and every call through the handle is made
// while holding `calls`, so calls from different threads never overlap.
unsafe impl Send for World {}
// SAFETY: as above; shared access only ever leads to calls under the lock.
unsafe impl Sync for World {}

impl World {
    fn lock(&self) -> MutexGuard<'_, ()> {
        self.calls.lock().unwrap_or_else(|e| e.into_inner())
    }
}

fn check(code: c_int, what: &str) {
    assert_eq!(code, ffi::MPI_SUCCESS as c_int, "{what} failed");
}

fn count(len: usize) -> c_int {
    c_int::try_from(len).expect("a message has more elements than MPI can count")
}

pub struct MpiComm {
    rank: usize,
    size: usize,
    world: World,
    /// The first rank of the node of this process, and its number among those of the node.
    node: usize,
    rank_on_node: usize,
    /// A copy of the world for `all_done` alone, so that it is never matched with a reduction.
    ending: ffi::MPI_Comm,
}

// SAFETY: `ending` is a handle made in `run` and freed in `drop`; it is used under the lock of
// `world`, as every other call.
unsafe impl Send for MpiComm {}
// SAFETY: as above.
unsafe impl Sync for MpiComm {}

impl Drop for MpiComm {
    fn drop(&mut self) {
        let _serialized = self.world.lock();
        // SAFETY: the handle made in `run`, freed once, while MPI runs (`run` drops this first).
        unsafe { ffi::MPI_Comm_free(&mut self.ending) };
    }
}

/// The first rank of the node of this process and the number of this process on the node. MPI
/// itself knows them, whatever launcher started the processes.
fn place_on_node(world: ffi::MPI_Comm, rank: c_int) -> (c_int, c_int) {
    let mut local_rank: c_int = 0;
    let mut first = rank;
    // SAFETY: a zeroed handle is a valid value to be overwritten by MPI. The calls are collective
    // over the world and made by every process at its start; the pointers are places for one
    // int each, and the handle is freed once.
    unsafe {
        let mut node: ffi::MPI_Comm = core::mem::zeroed();
        check(
            ffi::MPI_Comm_split_type(
                world,
                ffi::RSMPI_COMM_TYPE_SHARED,
                rank,
                ffi::RSMPI_INFO_NULL,
                &mut node,
            ),
            "MPI_Comm_split_type",
        );
        check(ffi::MPI_Comm_rank(node, &mut local_rank), "MPI_Comm_rank");
        check(
            ffi::MPI_Bcast(
                (&mut first as *mut c_int).cast::<c_void>(),
                1,
                ffi::RSMPI_INT32_T,
                0,
                node,
            ),
            "MPI_Bcast",
        );
        ffi::MPI_Comm_free(&mut node);
    }
    (first, local_rank)
}

/// Initialize MPI, call `f` with the communicator of all processes, and finalize.
///
/// Everything that holds the communicator (lattices, fields, operators) must be dropped
/// before `f` returns. If `f` panics, all processes are aborted.
pub fn run<R>(f: impl FnOnce(Arc<MpiComm>) -> R) -> R {
    let (universe, threading) = mpi::initialize_with_threading(Threading::Serialized)
        .expect("MPI has already been initialized");
    assert!(
        matches!(threading, Threading::Serialized | Threading::Multiple),
        "the MPI library does not support calls from more than one thread"
    );
    let world = universe.world();
    let (node, rank_on_node) = place_on_node(world.as_raw(), world.rank());
    #[cfg(feature = "cuda-bridge")]
    crate::env::set_local_rank(rank_on_node);
    // SAFETY: a zeroed handle is a valid value to be overwritten by MPI; every process makes this
    // call here.
    let ending = unsafe {
        let mut copy: ffi::MPI_Comm = core::mem::zeroed();
        check(ffi::MPI_Comm_dup(world.as_raw(), &mut copy), "MPI_Comm_dup");
        copy
    };
    let comm = Arc::new(MpiComm {
        rank: usize::try_from(world.rank()).expect("MPI ranks are not negative"),
        size: usize::try_from(world.size()).expect("MPI sizes are not negative"),
        world: World {
            raw: world.as_raw(),
            calls: Arc::new(Mutex::new(())),
        },
        node: usize::try_from(node).expect("MPI ranks are not negative"),
        rank_on_node: usize::try_from(rank_on_node).expect("MPI ranks are not negative"),
        ending,
    });
    match catch_unwind(AssertUnwindSafe(|| f(comm.clone()))) {
        Ok(result) => {
            assert_eq!(
                Arc::strong_count(&comm),
                1,
                "something still holds the communicator at finalization"
            );
            drop(comm);
            // The device backend keeps transports of the exchanges (NCCL's communicator too)
            // in caches of the thread, dropped only when it ends; they must go while MPI runs.
            #[cfg(feature = "cuda-bridge")]
            crate::backend::cuda_bridge::release_exchanges();
            drop(universe);
            result
        }
        // The panic message has been printed already. The other processes may be waiting
        // for this one, so take them all down.
        Err(_) => world.abort(1),
    }
}

impl MpiComm {
    /// `sum` of at most `SUMMED_AT_ONCE` reals, not none.
    fn sum_part(&self, x: &mut [f64]) {
        let n = x.len();
        let mut all = vec![0.0f64; n * self.size];
        {
            let _serialized = self.world.lock();
            // SAFETY: `x` holds `n` doubles and `all` room for `n` from each of the `size`
            // processes; both outlive the call, which blocks until it is complete, and they
            // do not overlap. Every process passes the same `n` (the callers reduce the same
            // list on every process).
            let code = unsafe {
                ffi::MPI_Allgather(
                    x.as_ptr().cast::<c_void>(),
                    count(n),
                    ffi::RSMPI_DOUBLE,
                    all.as_mut_ptr().cast::<c_void>(),
                    count(n),
                    ffi::RSMPI_DOUBLE,
                    self.world.raw,
                )
            };
            check(code, "MPI_Allgather");
        }
        x.fill(0.0);
        for part in all.chunks_exact(n) {
            for (t, p) in x.iter_mut().zip(part) {
                *t += p;
            }
        }
    }
}

impl Comm for MpiComm {
    fn rank(&self) -> usize {
        self.rank
    }

    fn size(&self) -> usize {
        self.size
    }

    /// Every process gathers all the contributions and adds them in rank order, as
    /// `LocalComm` does: the result has the same bits on every process and on `LocalComm`.
    /// `MPI_Allreduce` adds in an order of the library's choosing (Open MPI 5 on 4 processes:
    /// not rank order), which the MPI standard does not even require to be the same on
    /// every process. The cost is `size` times the data of a reduction: a few numbers for a norm,
    /// 2n² for the Gram matrix of n complex vectors.
    fn sum(&self, x: &mut [f64]) {
        for part in x.chunks_mut(SUMMED_AT_ONCE) {
            self.sum_part(part);
        }
    }

    /// Two collective calls: the lengths go to rank 0, then the data (`MPI_Gatherv`).
    fn gather(&self, x: &[f64]) -> Vec<Vec<f64>> {
        // The lengths travel as 32-bit integers, which is what an int is here.
        const _: () = assert!(std::mem::size_of::<c_int>() == 4);
        let root = self.rank == 0;
        let mine = count(x.len());
        let mut counts: Vec<c_int> = vec![0; if root { self.size } else { 0 }];
        let _serialized = self.world.lock();
        // SAFETY: one int is sent from `mine`; on rank 0 `counts` has room for one int per
        // process, and the other ranks' receive buffer is not used by MPI. The call blocks
        // until the buffers are no longer needed.
        let code = unsafe {
            ffi::MPI_Gather(
                (&mine as *const c_int).cast::<c_void>(),
                1,
                ffi::RSMPI_INT32_T,
                counts.as_mut_ptr().cast::<c_void>(),
                1,
                ffi::RSMPI_INT32_T,
                0,
                self.world.raw,
            )
        };
        check(code, "MPI_Gather");
        let lengths: Vec<usize> = counts
            .iter()
            .map(|c| usize::try_from(*c).expect("lengths are not negative"))
            .collect();
        let mut offsets: Vec<c_int> = Vec::with_capacity(counts.len());
        let mut total = 0usize;
        for len in &lengths {
            offsets.push(count(total));
            total += len;
        }
        let mut all = vec![0.0f64; total];
        // SAFETY: `x` holds `mine` doubles. On rank 0 `all` holds the sum of `counts`
        // doubles and `offsets` places each process's data inside it; on the other ranks
        // the receive arguments are not used. The call blocks until it is complete.
        let code = unsafe {
            ffi::MPI_Gatherv(
                x.as_ptr().cast::<c_void>(),
                mine,
                ffi::RSMPI_DOUBLE,
                all.as_mut_ptr().cast::<c_void>(),
                counts.as_ptr(),
                offsets.as_ptr(),
                ffi::RSMPI_DOUBLE,
                0,
                self.world.raw,
            )
        };
        check(code, "MPI_Gatherv");
        if !root {
            return Vec::new();
        }
        let mut start = 0;
        lengths
            .iter()
            .map(|len| {
                start += len;
                all[start - len..start].to_vec()
            })
            .collect()
    }

    fn comm_buffers_f32(&self, spec: &ExchangeSpec) -> Box<dyn CommBuffers<f32>> {
        // SAFETY: reading a constant handle of the MPI library.
        Box::new(MpiExchange::new(self, spec, unsafe { ffi::RSMPI_FLOAT }))
    }

    fn comm_buffers_f64(&self, spec: &ExchangeSpec) -> Box<dyn CommBuffers<f64>> {
        // SAFETY: reading a constant handle of the MPI library.
        Box::new(MpiExchange::new(self, spec, unsafe { ffi::RSMPI_DOUBLE }))
    }

    /// What `MPIX_Query_cuda_support` answers (Open MPI's extension), looked up when the
    /// program runs, so that a library without it links too; `None` without it. The answer
    /// is that of the library itself: a library without CUDA support crashes on a device
    /// pointer, so nothing is tried.
    fn sends_device_memory(&self) -> Option<bool> {
        let name = c"MPIX_Query_cuda_support";
        let _serialized = self.world.lock();
        // SAFETY: a lookup in the symbols already loaded; the name is a C string.
        let symbol = unsafe { libc::dlsym(libc::RTLD_DEFAULT, name.as_ptr()) };
        if symbol.is_null() {
            return None;
        }
        // SAFETY: Open MPI declares it `int MPIX_Query_cuda_support(void)`, callable after
        // MPI_Init.
        let query: extern "C" fn() -> c_int = unsafe { std::mem::transmute(symbol) };
        Some(query() == 1)
    }

    fn node(&self) -> usize {
        self.node
    }

    fn rank_on_node(&self) -> usize {
        self.rank_on_node
    }

    fn all_done(&self, within: Option<Duration>) -> bool {
        let start = Instant::now();
        // SAFETY: a zeroed request handle is a valid value to be overwritten by MPI.
        let mut request: ffi::MPI_Request = unsafe { core::mem::zeroed() };
        {
            let _serialized = self.world.lock();
            // SAFETY: `ending` is used by this call alone, once by every process.
            let code = unsafe { ffi::MPI_Ibarrier(self.ending, &mut request) };
            check(code, "MPI_Ibarrier");
        }
        loop {
            let mut done: c_int = 0;
            {
                let _serialized = self.world.lock();
                // SAFETY: the request made above, which MPI sets to null once it is complete;
                // this loop ends then. Left behind after the time given, it ends with the
                // program: the caller stops every process.
                let code =
                    unsafe { ffi::MPI_Test(&mut request, &mut done, ffi::RSMPI_STATUS_IGNORE) };
                check(code, "MPI_Test");
            }
            if done != 0 {
                return true;
            }
            if within.is_some_and(|limit| start.elapsed() > limit) {
                return false;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    fn library(&self) -> Option<String> {
        let mut text = vec![0u8; ffi::MPI_MAX_LIBRARY_VERSION_STRING as usize];
        let mut length: c_int = 0;
        let _serialized = self.world.lock();
        // SAFETY: `text` has the room the standard asks for, `length` is a place for a number.
        let code = unsafe { ffi::MPI_Get_library_version(text.as_mut_ptr().cast(), &mut length) };
        check(code, "MPI_Get_library_version");
        let text = String::from_utf8_lossy(&text[..usize::try_from(length).unwrap_or(0)]);
        // Open MPI goes on with its build after a comma, MPICH on further lines.
        let end = text.find([',', '\n', '\0']).unwrap_or(text.len());
        Some(text[..end].trim().to_string())
    }

    fn device_exchange(
        &self,
        neighbor_ranks: [usize; FACES],
        bytes: [usize; FACES],
    ) -> Option<Box<dyn DeviceExchange>> {
        Some(Box::new(MpiDeviceExchange {
            world: self.world.clone(),
            neighbor_ranks: neighbor_ranks
                .map(|rank| c_int::try_from(rank).expect("MPI ranks fit in an int")),
            bytes,
            requests: Vec::with_capacity(2 * FACES),
        }))
    }
}

/// A face exchange of device memory handed to MPI as it is (CUDA-aware MPI), as `MpiExchange`
/// with buffers the caller holds.
struct MpiDeviceExchange {
    world: World,
    neighbor_ranks: [c_int; FACES],
    bytes: [usize; FACES],
    /// Not empty exactly between `start` and `wait`.
    requests: Vec<ffi::MPI_Request>,
}

// SAFETY: as for `MpiExchange`: the handles are only passed to MPI under the lock in `world`.
unsafe impl Send for MpiDeviceExchange {}

impl DeviceExchange for MpiDeviceExchange {
    unsafe fn start(&mut self, send: [*const u8; FACES], recv: [*mut u8; FACES]) {
        assert!(
            self.requests.is_empty(),
            "the exchange is already under way"
        );
        let _serialized = self.world.lock();
        // SAFETY: reading a constant handle of the MPI library.
        let byte = unsafe { ffi::RSMPI_UINT8_T };
        for face in 0..FACES {
            if self.bytes[face] == 0 {
                continue;
            }
            // SAFETY: a zeroed request handle is a valid value to be overwritten by MPI.
            let mut request: ffi::MPI_Request = unsafe { core::mem::zeroed() };
            // SAFETY: the caller gives `bytes[face]` bytes of device memory there, left to
            // MPI until `wait`; the library reads device memory (`sends_device_memory`).
            let code = unsafe {
                ffi::MPI_Irecv(
                    recv[face].cast::<c_void>(),
                    count(self.bytes[face]),
                    byte,
                    self.neighbor_ranks[face],
                    count(opposite_face(face)),
                    self.world.raw,
                    &mut request,
                )
            };
            check(code, "MPI_Irecv");
            self.requests.push(request);
        }
        for face in 0..FACES {
            if self.bytes[face] == 0 {
                continue;
            }
            // SAFETY: as for the receive above.
            let mut request: ffi::MPI_Request = unsafe { core::mem::zeroed() };
            // SAFETY: as for the receive above; this buffer is only read by MPI.
            let code = unsafe {
                ffi::MPI_Isend(
                    send[face].cast::<c_void>(),
                    count(self.bytes[face]),
                    byte,
                    self.neighbor_ranks[face],
                    count(face),
                    self.world.raw,
                    &mut request,
                )
            };
            check(code, "MPI_Isend");
            self.requests.push(request);
        }
    }

    fn wait(&mut self) {
        if self.requests.is_empty() {
            return;
        }
        let _serialized = self.world.lock();
        // SAFETY: the live requests of `start`, whose buffers the caller keeps until now.
        let code = unsafe {
            ffi::MPI_Waitall(
                count(self.requests.len()),
                self.requests.as_mut_ptr(),
                ffi::RSMPI_STATUSES_IGNORE,
            )
        };
        check(code, "MPI_Waitall");
        self.requests.clear();
    }
}

impl Drop for MpiDeviceExchange {
    fn drop(&mut self) {
        // MPI must not be left holding addresses the caller is about to free.
        self.wait();
    }
}

/// Send and receive buffers for the eight faces, and the requests of a transfer that is
/// under way.
struct MpiExchange<T> {
    world: World,
    datatype: ffi::MPI_Datatype,
    neighbor_ranks: [c_int; FACES],
    send: [Vec<T>; FACES],
    recv: [Vec<T>; FACES],
    /// Not empty exactly between `start` and `wait`. While it is not, MPI may read the
    /// send buffers and write the receive buffers at any time.
    requests: Vec<ffi::MPI_Request>,
}

// SAFETY: the raw handles (datatype, requests) are only passed to MPI under the lock in
// `world`; the buffers are owned vectors that are never resized.
unsafe impl<T: Send> Send for MpiExchange<T> {}

impl<T: Copy + Default> MpiExchange<T> {
    /// `datatype` must be the MPI datatype of `T`.
    fn new(comm: &MpiComm, spec: &ExchangeSpec, datatype: ffi::MPI_Datatype) -> Self {
        Self {
            world: comm.world.clone(),
            datatype,
            neighbor_ranks: spec
                .neighbor_ranks
                .map(|rank| c_int::try_from(rank).expect("MPI ranks fit in an int")),
            send: core::array::from_fn(|face| vec![T::default(); spec.len[face]]),
            recv: core::array::from_fn(|face| vec![T::default(); spec.len[face]]),
            requests: Vec::with_capacity(2 * FACES),
        }
    }

    fn finish(&mut self) {
        if self.requests.is_empty() {
            return;
        }
        let _serialized = self.world.lock();
        // SAFETY: `requests` holds the live requests created by `start`, and the buffers
        // they refer to are still in place. After the call all of them are complete.
        let code = unsafe {
            ffi::MPI_Waitall(
                count(self.requests.len()),
                self.requests.as_mut_ptr(),
                ffi::RSMPI_STATUSES_IGNORE,
            )
        };
        check(code, "MPI_Waitall");
        self.requests.clear();
    }
}

impl<T: Copy + Default + Send> CommBuffers<T> for MpiExchange<T> {
    fn send_buffer(&mut self, face: usize) -> &mut [T] {
        assert!(self.requests.is_empty(), "the exchange is under way");
        &mut self.send[face]
    }

    fn start(&mut self) {
        assert!(
            self.requests.is_empty(),
            "the exchange is already under way"
        );
        let _serialized = self.world.lock();
        for face in 0..FACES {
            if self.recv[face].is_empty() {
                continue;
            }
            // What arrives on a face left the neighbor through its opposite face.
            let tag = count(opposite_face(face));
            // SAFETY: a zeroed request handle is a valid value to be overwritten by MPI.
            let mut request: ffi::MPI_Request = unsafe { core::mem::zeroed() };
            // SAFETY: the buffer holds `len` elements of the datatype. It is not moved,
            // resized, read or written until `finish` has waited for the request: the
            // accessors refuse while `requests` is not empty, and `drop` waits.
            let code = unsafe {
                ffi::MPI_Irecv(
                    self.recv[face].as_mut_ptr().cast::<c_void>(),
                    count(self.recv[face].len()),
                    self.datatype,
                    self.neighbor_ranks[face],
                    tag,
                    self.world.raw,
                    &mut request,
                )
            };
            check(code, "MPI_Irecv");
            self.requests.push(request);
        }
        for face in 0..FACES {
            if self.send[face].is_empty() {
                continue;
            }
            // SAFETY: as for the receive above.
            let mut request: ffi::MPI_Request = unsafe { core::mem::zeroed() };
            // SAFETY: as for the receive above; this buffer is only read by MPI.
            let code = unsafe {
                ffi::MPI_Isend(
                    self.send[face].as_ptr().cast::<c_void>(),
                    count(self.send[face].len()),
                    self.datatype,
                    self.neighbor_ranks[face],
                    count(face),
                    self.world.raw,
                    &mut request,
                )
            };
            check(code, "MPI_Isend");
            self.requests.push(request);
        }
    }

    fn wait(&mut self) {
        self.finish();
    }

    fn recv_buffer(&self, face: usize) -> &[T] {
        assert!(self.requests.is_empty(), "the exchange is under way");
        &self.recv[face]
    }
}

impl<T> Drop for MpiExchange<T> {
    fn drop(&mut self) {
        // MPI must not be left holding pointers into buffers that are about to be freed.
        if !self.requests.is_empty() {
            let _serialized = self.world.lock();
            // SAFETY: as in `finish`.
            unsafe {
                ffi::MPI_Waitall(
                    count(self.requests.len()),
                    self.requests.as_mut_ptr(),
                    ffi::RSMPI_STATUSES_IGNORE,
                );
            }
        }
    }
}

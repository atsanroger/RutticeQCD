//! Communication between the processes that share a lattice.

use crate::lattice::{Lattice, NDim};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

/// Number of faces of the local lattice. Faces are numbered like stencil neighbor terms: direction
/// `mu` forward is `mu`, backward is `NDim + mu`.
pub const FACES: usize = 2 * NDim;

/// The face opposite to `face`.
#[inline(always)]
pub fn opposite_face(face: usize) -> usize {
    (face + NDim) % FACES
}

/// What one exchange moves: for every face, the rank on the other side and the number of
/// reals sent (and received) there. A length of zero means the face is not exchanged.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExchangeSpec {
    pub neighbor_ranks: [usize; FACES],
    pub len: [usize; FACES],
}

/// A reusable set of send and receive buffers for the faces of the local lattice.
///
/// One exchange: fill the send buffers, `start`, `wait`, read the receive buffers. Between
/// `start` and `wait` the buffers belong to the transfer (MPI reads and writes them then):
/// the accessors and a second `start` panic. `wait` without `start` does nothing. A message
/// is matched by its face, so when two exchanges with the same neighbor are under way at
/// once, every process must start them in the same order.
///
/// Every buffer keeps its address and length for the life of the set.
pub trait CommBuffers<T>: Send {
    fn send_buffer(&mut self, face: usize) -> &mut [T];
    fn start(&mut self);
    fn wait(&mut self);
    fn recv_buffer(&self, face: usize) -> &[T];
}

/// A face exchange of device memory by the communication library itself (CUDA-aware MPI): for
/// every face the rank across it and the bytes sent (and received) there, as `ExchangeSpec`.
///
/// One exchange: `start` with the device addresses of the buffers, `wait`. Between the two the
/// buffers belong to the library. A message is matched by its face, as in `CommBuffers`.
pub trait DeviceExchange: Send {
    /// # Safety
    /// `send[f]` and `recv[f]` are device addresses of `bytes[f]` bytes (none where that is
    /// zero), written by nothing else until `wait` returns; the data to send is complete on
    /// the device when this is called.
    unsafe fn start(&mut self, send: [*const u8; FACES], recv: [*mut u8; FACES]);
    fn wait(&mut self);
}

pub trait Comm: Send + Sync {
    fn rank(&self) -> usize;
    fn size(&self) -> usize;
    /// Global reduction: replace each element with its sum over all processes. Every
    /// process gets the same bits.
    fn sum(&self, x: &mut [f64]);
    /// Gather to rank 0: rank 0 gets what every process passed, in rank order, and the
    /// others get nothing. The processes may pass different lengths, none at all too. The
    /// values arrive with their bits unchanged.
    fn gather(&self, x: &[f64]) -> Vec<Vec<f64>>;
    /// Buffers for a face exchange of single-precision data.
    fn comm_buffers_f32(&self, spec: &ExchangeSpec) -> Box<dyn CommBuffers<f32>>;
    /// Buffers for a face exchange of double-precision data.
    fn comm_buffers_f64(&self, spec: &ExchangeSpec) -> Box<dyn CommBuffers<f64>>;
    /// The smallest `x` of the processes, the same on every one of them.
    fn smallest(&self, x: f64) -> f64 {
        let mut all = vec![0.0; self.size()];
        all[self.rank()] = x;
        self.sum(&mut all);
        all.into_iter().fold(f64::INFINITY, f64::min)
    }
    /// The first rank of the node of this process: the same for the processes of one node.
    fn node(&self) -> usize {
        0
    }
    /// The number of this process among those of its node.
    fn rank_on_node(&self) -> usize {
        self.rank()
    }
    /// Waits until every process has made this call, `within` this time (for ever if `None`).
    /// False if they have not: another process may be waiting in a reduction or an exchange
    /// this one will not take part in.
    fn all_done(&self, _within: Option<Duration>) -> bool {
        true
    }
    /// The name and version of the library, where the processes are those of one.
    fn library(&self) -> Option<String> {
        None
    }
    /// Whether the library sends and receives device memory: `Some` as the library itself says,
    /// `None` where it cannot say (and where this is not such a library).
    fn sends_device_memory(&self) -> Option<bool> {
        None
    }
    /// A face exchange of device memory, `bytes[f]` bytes on face f to and from
    /// `neighbor_ranks[f]`; `None` where the library cannot make one.
    fn device_exchange(
        &self,
        _neighbor_ranks: [usize; FACES],
        _bytes: [usize; FACES],
    ) -> Option<Box<dyn DeviceExchange>> {
        None
    }
}

/// Buffers that are never transferred: every face has length zero.
struct NoExchange;

impl<T> CommBuffers<T> for NoExchange {
    fn send_buffer(&mut self, _face: usize) -> &mut [T] {
        &mut []
    }
    fn start(&mut self) {}
    fn wait(&mut self) {}
    fn recv_buffer(&self, _face: usize) -> &[T] {
        &[]
    }
}

/// One process. Neighbors across the lattice boundary are local sites, so nothing is
/// ever exchanged.
pub struct SingleComm;

fn no_exchange(spec: &ExchangeSpec) -> NoExchange {
    assert!(
        spec.len.iter().all(|l| *l == 0),
        "a single process has no faces to exchange"
    );
    NoExchange
}

impl Comm for SingleComm {
    fn rank(&self) -> usize {
        0
    }
    fn size(&self) -> usize {
        1
    }
    fn sum(&self, _x: &mut [f64]) {}
    fn gather(&self, x: &[f64]) -> Vec<Vec<f64>> {
        vec![x.to_vec()]
    }
    fn comm_buffers_f32(&self, spec: &ExchangeSpec) -> Box<dyn CommBuffers<f32>> {
        Box::new(no_exchange(spec))
    }
    fn comm_buffers_f64(&self, spec: &ExchangeSpec) -> Box<dyn CommBuffers<f64>> {
        Box::new(no_exchange(spec))
    }
}

/// (from, to, tag)
type Address = (usize, usize, u32);

/// Messages in transit between the ranks of a `LocalComm`.
struct Mailbox<T> {
    queues: Mutex<HashMap<Address, VecDeque<Vec<T>>>>,
    arrived: Condvar,
}

impl<T> Mailbox<T> {
    fn new() -> Self {
        Self {
            queues: Mutex::new(HashMap::new()),
            arrived: Condvar::new(),
        }
    }

    fn send(&self, from: usize, to: usize, tag: u32, data: Vec<T>) {
        let mut queues = self.queues.lock().unwrap_or_else(|e| e.into_inner());
        queues.entry((from, to, tag)).or_default().push_back(data);
        self.arrived.notify_all();
    }

    /// Blocks until the message is there. Panics if another rank has failed, so that one
    /// failing rank does not leave the others waiting forever.
    fn recv(&self, from: usize, to: usize, tag: u32, failed: &AtomicBool) -> Vec<T> {
        let mut queues = self.queues.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(data) = queues.get_mut(&(from, to, tag)).and_then(|q| q.pop_front()) {
                return data;
            }
            assert!(
                !failed.load(Ordering::SeqCst),
                "rank {to}: another rank failed while this one waited for rank {from}"
            );
            queues = self
                .arrived
                .wait_timeout(queues, Duration::from_millis(50))
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }
}

struct Shared {
    size: usize,
    f32: Mailbox<f32>,
    f64: Mailbox<f64>,
    failed: AtomicBool,
}

/// Several ranks inside one process, one thread each. Behaves like a distributed run as
/// far as the code above `Comm` can tell: every rank has its own lattice and fields, and
/// data crosses only through face exchanges and global sums.
pub struct LocalComm {
    rank: usize,
    shared: Arc<Shared>,
}

/// Tag of the messages `LocalComm::sum` sends; face exchanges use the face number.
const SUM_TAG: u32 = u32::MAX;
/// Tag of the messages `LocalComm::gather` sends.
const GATHER_TAG: u32 = u32::MAX - 1;

/// Marks the run as failed when a rank's thread unwinds.
struct FailureFlag(Arc<Shared>);

impl Drop for FailureFlag {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.failed.store(true, Ordering::SeqCst);
        }
    }
}

impl LocalComm {
    /// Split a lattice of size `global` over a process grid, run `f` once per rank with
    /// that rank's lattice, each on its own thread, and return the results in rank order.
    pub fn run<R, F>(global: [usize; NDim], grid: [usize; NDim], f: F) -> Vec<R>
    where
        R: Send,
        F: Fn(Arc<Lattice>) -> R + Sync,
    {
        let size = grid.iter().product();
        let shared = Arc::new(Shared {
            size,
            f32: Mailbox::new(),
            f64: Mailbox::new(),
            failed: AtomicBool::new(false),
        });
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..size)
                .map(|rank| {
                    let (shared, f) = (shared.clone(), &f);
                    scope.spawn(move || {
                        let _flag = FailureFlag(shared.clone());
                        let comm = Arc::new(LocalComm { rank, shared });
                        f(Lattice::new(global, grid, comm))
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| match h.join() {
                    Ok(r) => r,
                    Err(panic) => std::panic::resume_unwind(panic),
                })
                .collect()
        })
    }
}

impl Comm for LocalComm {
    fn rank(&self) -> usize {
        self.rank
    }

    fn size(&self) -> usize {
        self.shared.size
    }

    /// Every rank adds the contributions in rank order, so all of them get the same bits.
    fn sum(&self, x: &mut [f64]) {
        let (me, shared) = (self.rank, &self.shared);
        for to in (0..shared.size).filter(|r| *r != me) {
            shared.f64.send(me, to, SUM_TAG, x.to_vec());
        }
        let mine = x.to_vec();
        x.fill(0.0);
        for from in 0..shared.size {
            let part = if from == me {
                mine.clone()
            } else {
                shared.f64.recv(from, me, SUM_TAG, &shared.failed)
            };
            assert_eq!(
                part.len(),
                x.len(),
                "ranks disagree on what is being summed"
            );
            for (t, p) in x.iter_mut().zip(part) {
                *t += p;
            }
        }
    }

    /// The other ranks do not wait for rank 0: what they send queues up until it is taken.
    fn gather(&self, x: &[f64]) -> Vec<Vec<f64>> {
        let (me, shared) = (self.rank, &self.shared);
        if me != 0 {
            shared.f64.send(me, 0, GATHER_TAG, x.to_vec());
            return Vec::new();
        }
        (0..shared.size)
            .map(|from| {
                if from == 0 {
                    x.to_vec()
                } else {
                    shared.f64.recv(from, 0, GATHER_TAG, &shared.failed)
                }
            })
            .collect()
    }

    fn comm_buffers_f32(&self, spec: &ExchangeSpec) -> Box<dyn CommBuffers<f32>> {
        Box::new(LocalExchange::new(self, spec, |s| &s.f32))
    }

    fn comm_buffers_f64(&self, spec: &ExchangeSpec) -> Box<dyn CommBuffers<f64>> {
        Box::new(LocalExchange::new(self, spec, |s| &s.f64))
    }
}

struct LocalExchange<T> {
    rank: usize,
    shared: Arc<Shared>,
    mailbox: fn(&Shared) -> &Mailbox<T>,
    neighbor_ranks: [usize; FACES],
    send: [Vec<T>; FACES],
    recv: [Vec<T>; FACES],
    /// Between `start` and `wait`. The buffers are refused then, as `MpiExchange` refuses
    /// them, so that a test on `LocalComm` finds what would race under MPI.
    under_way: bool,
}

impl<T: Copy + Default> LocalExchange<T> {
    fn new(comm: &LocalComm, spec: &ExchangeSpec, mailbox: fn(&Shared) -> &Mailbox<T>) -> Self {
        Self {
            rank: comm.rank,
            shared: comm.shared.clone(),
            mailbox,
            neighbor_ranks: spec.neighbor_ranks,
            send: core::array::from_fn(|face| vec![T::default(); spec.len[face]]),
            recv: core::array::from_fn(|face| vec![T::default(); spec.len[face]]),
            under_way: false,
        }
    }
}

impl<T: Copy + Default + Send> CommBuffers<T> for LocalExchange<T> {
    fn send_buffer(&mut self, face: usize) -> &mut [T] {
        assert!(!self.under_way, "the exchange is under way");
        &mut self.send[face]
    }

    fn start(&mut self) {
        assert!(!self.under_way, "the exchange is already under way");
        self.under_way = true;
        let mailbox = (self.mailbox)(&self.shared);
        for face in 0..FACES {
            if self.send[face].is_empty() {
                continue;
            }
            let tag = u32::try_from(face).expect("there are eight faces");
            mailbox.send(
                self.rank,
                self.neighbor_ranks[face],
                tag,
                self.send[face].clone(),
            );
        }
    }

    fn wait(&mut self) {
        if !self.under_way {
            return;
        }
        self.under_way = false;
        let mailbox = (self.mailbox)(&self.shared);
        for face in 0..FACES {
            if self.recv[face].is_empty() {
                continue;
            }
            // What arrives on this face left the neighbor through its opposite face.
            let tag = u32::try_from(opposite_face(face)).expect("there are eight faces");
            let data = mailbox.recv(
                self.neighbor_ranks[face],
                self.rank,
                tag,
                &self.shared.failed,
            );
            assert_eq!(
                data.len(),
                self.recv[face].len(),
                "neighbors disagree on a face"
            );
            // Into the buffer, which stays where it is (`CommBuffers`).
            self.recv[face].copy_from_slice(&data);
        }
    }

    fn recv_buffer(&self, face: usize) -> &[T] {
        assert!(!self.under_way, "the exchange is under way");
        &self.recv[face]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sum_gives_every_rank_the_same_total() {
        let totals = LocalComm::run([4, 4, 4, 8], [2, 1, 1, 2], |lat| {
            let r = lat.comm.rank() as f64;
            let mut x = [r + 0.1, 1.0, -r];
            lat.comm.sum(&mut x);
            lat.comm.sum(&mut x);
            x
        });
        assert_eq!(totals.len(), 4);
        for t in &totals {
            assert_eq!(*t, totals[0]);
            assert!((t[0] - 4.0 * 6.4).abs() < 1e-12);
            assert_eq!(t[1], 16.0);
            assert_eq!(t[2], -24.0);
        }
    }

    /// The order matters for these numbers: in rank order ((1 + 1e16) − 1e16) + 1 = 1, in
    /// pairs (1 + 1e16) + (−1e16 + 1) = 0. `MpiComm` must give the same
    /// (`apps/mpi_check.rs`).
    #[test]
    fn sum_adds_in_rank_order() {
        let totals = LocalComm::run([4, 4, 4, 8], [1, 1, 2, 2], |lat| {
            let mut x = [[1.0, 1e16, -1e16, 1.0][lat.comm.rank()]];
            lat.comm.sum(&mut x);
            x[0]
        });
        assert_eq!(totals, [1.0; 4]);
    }

    /// An exchange with itself across the t faces of one rank.
    fn exchange_with_itself(lat: &Lattice) -> Box<dyn CommBuffers<f64>> {
        let mut spec = ExchangeSpec {
            neighbor_ranks: [0; FACES],
            len: [0; FACES],
        };
        spec.len[3] = 2;
        spec.len[NDim + 3] = 2;
        lat.comm.comm_buffers_f64(&spec)
    }

    #[test]
    #[should_panic(expected = "under way")]
    fn the_buffers_are_refused_while_an_exchange_is_under_way() {
        LocalComm::run([2, 2, 2, 4], [1, 1, 1, 1], |lat| {
            let mut ex = exchange_with_itself(&lat);
            ex.start();
            let _ = ex.recv_buffer(3);
        });
    }

    #[test]
    fn wait_without_start_does_nothing() {
        LocalComm::run([2, 2, 2, 4], [1, 1, 1, 1], |lat| {
            let mut ex = exchange_with_itself(&lat);
            ex.wait();
            ex.send_buffer(3).fill(1.0);
            ex.send_buffer(NDim + 3).fill(2.0);
            ex.start();
            ex.wait();
            ex.wait();
            assert_eq!(ex.recv_buffer(3), [2.0; 2]);
            assert_eq!(ex.recv_buffer(NDim + 3), [1.0; 2]);
        });
    }

    #[test]
    fn faces_arrive_on_the_opposite_side() {
        // Two ranks along t: each rank's forward and backward neighbor is the other one.
        let got = LocalComm::run([2, 2, 2, 4], [1, 1, 1, 2], |lat| {
            let me = lat.comm.rank();
            let mut spec = ExchangeSpec {
                neighbor_ranks: [me; FACES],
                len: [0; FACES],
            };
            for face in [3, NDim + 3] {
                spec.neighbor_ranks[face] = 1 - me;
                spec.len[face] = 2;
            }
            let mut ex = lat.comm.comm_buffers_f64(&spec);
            for round in 0..2 {
                ex.send_buffer(3).fill((10 * me + round) as f64);
                ex.send_buffer(NDim + 3)
                    .fill((10 * me + round) as f64 + 0.5);
                ex.start();
                ex.wait();
                let other = (10 * (1 - me) + round) as f64;
                assert_eq!(ex.recv_buffer(3), [other + 0.5; 2]);
                assert_eq!(ex.recv_buffer(NDim + 3), [other; 2]);
            }
            me
        });
        assert_eq!(got, [0, 1]);
    }

    #[test]
    fn gather_brings_every_rank_to_rank_0_in_order() {
        let got = LocalComm::run([4, 4, 4, 8], [1, 1, 2, 2], |lat| {
            let r = lat.comm.rank();
            // Rank 2 passes nothing; -0.0 must keep its sign.
            let x: Vec<f64> = (0..r % 2 + usize::from(r != 2))
                .map(|i| if r == 3 { -0.0 } else { (10 * r + i) as f64 })
                .collect();
            (lat.comm.gather(&x), lat.comm.gather(&[r as f64]))
        });
        assert_eq!(
            got[0].0,
            [vec![0.0], vec![10.0, 11.0], vec![], vec![-0.0, -0.0]]
        );
        assert!(got[0].0[3].iter().all(|x| x.is_sign_negative()));
        assert_eq!(got[0].1, [[0.0], [1.0], [2.0], [3.0]]);
        for (first, second) in &got[1..] {
            assert!(first.is_empty() && second.is_empty());
        }
    }

    #[test]
    #[should_panic]
    fn a_failing_rank_does_not_hang_the_others() {
        LocalComm::run([2, 2, 2, 4], [1, 1, 1, 2], |lat| {
            assert_eq!(lat.comm.rank(), 0, "rank 1 fails on purpose");
            let mut x = [1.0];
            lat.comm.sum(&mut x);
        });
    }
}

//! The copies of the neighbors' sites of a coarse lattice cut between processes, which the
//! hops of the coarse operator read.

use super::exchange::Faces;
use super::*;
use std::cell::RefCell;

use super::coarse::DeviceTable;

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
    pub(super) fn of<T: DeviceReal>(
        &self,
        field: &DeviceCoarse<T>,
    ) -> std::cell::RefMut<'_, DeviceBuffer<T>> {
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

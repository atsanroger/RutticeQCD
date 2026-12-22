//! The copies of the neighbors' sites of a coarse lattice cut between processes, which the
//! hops of the coarse operator read.

use super::exchange::Faces;
use super::*;
use std::cell::RefCell;

use super::coarse::DeviceTable;

/// The precision and the number of vectors of the fields whose exchanges `CoarseNeighborCopies` keeps.
type KeptKey = (std::any::TypeId, usize);

/// Site numbers on the device and how many; none for an empty list.
pub(super) type SiteList = (Option<DeviceTable>, usize);

/// The sites of a pass of the coarse operator, split by whether their hops read a neighbor
/// copy: `inside` (computed while the copies travel) and `edge` (after they arrived).
pub(super) struct PassSites {
    pub(super) inside: SiteList,
    pub(super) edge: SiteList,
}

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
    first: [usize; 2 * NDim],
    count: [usize; 2 * NDim],
    pub(super) neighbor_copy_sites: usize,
    /// The global coordinates of every neighbor copy.
    pub(super) neighbor_copy_coords: Vec<[usize; NDim]>,
    /// The buffers of the exchanges and the neighbor copies, for each precision and number of vectors.
    kept: RefCell<Vec<(KeptKey, Box<dyn std::any::Any>)>>,
    /// The sites of the passes over all sites, the even and the odd ones (`sites_of`).
    passes: [PassSites; 3],
}

impl CoarseNeighborCopies {
    /// The site every hop of every local site comes from (`[direction][site]`, directions as
    /// `comm::FACES`: forward 0..3, backward 0..3), neighbor copies from `sites` on, and the neighbor copies; no
    /// neighbor copies on one process.
    pub(super) fn tables(lat: &Arc<Lattice>) -> Result<(Vec<u32>, Option<Self>), CudaError> {
        let sites = lat.num_sites();
        let local = lat.local;
        let do_comm: [bool; NDim] = core::array::from_fn(|mu| lat.grid[mu] > 1);
        let index =
            |c: [usize; NDim]| c[0] + local[0] * (c[1] + local[1] * (c[2] + local[2] * c[3]));
        let face = |c: [usize; NDim], mu: usize| {
            let d: Vec<usize> = (0..NDim).filter(|&n| n != mu).collect();
            c[d[0]] + local[d[0]] * (c[d[1]] + local[d[1]] * c[d[2]])
        };
        let count: [usize; 2 * NDim] = core::array::from_fn(|f| {
            if do_comm[f % NDim] {
                sites / local[f % NDim]
            } else {
                0
            }
        });
        let mut first = [0; 2 * NDim];
        for f in 1..2 * NDim {
            first[f] = first[f - 1] + count[f - 1];
        }
        let mut neighbor_sites = vec![0u32; 2 * NDim * sites];
        let mut send: Vec<Vec<u32>> = count.iter().map(|&n| vec![0; n]).collect();
        let mut neighbor_copy_coords = vec![[0; NDim]; count.iter().sum()];
        for x in 0..sites {
            let c = lat.coords(x);
            for f in 0..2 * NDim {
                let (mu, forward) = (f % NDim, f < NDim);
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
        // A pass over one parity computes the sites of the other one too (it sets them to
        // zero, coarse_apply_kernel): they read nothing and go with the inside.
        let reads_copy =
            |x: usize| (0..2 * NDim).any(|f| neighbor_sites[f * sites + x] as usize >= sites);
        let odd = |x: usize| lat.global_coords(x).iter().sum::<usize>() % 2 == 1;
        let list = |keep: &dyn Fn(usize) -> bool| -> Result<SiteList, CudaError> {
            let s: Vec<u32> = (0..sites).filter(|&x| keep(x)).map(|x| x as u32).collect();
            let table = (!s.is_empty())
                .then(|| DeviceTable::from_host(&s))
                .transpose()?;
            Ok((table, s.len()))
        };
        let pass = |parity: Option<bool>| -> Result<PassSites, CudaError> {
            let on = |x: usize| parity.is_none_or(|p| odd(x) == p);
            Ok(PassSites {
                inside: list(&|x| !on(x) || !reads_copy(x))?,
                edge: list(&|x| on(x) && reads_copy(x))?,
            })
        };
        let passes = [pass(None)?, pass(Some(false))?, pass(Some(true))?];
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
                passes,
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
        for f in 0..2 * NDim {
            let n = self.count[f] * per_site;
            let at = self.first[f] * per_site;
            copies[at..at + n].copy_from_slice(ex.recv_buffer(f));
        }
        copies
    }

    /// The sites of a pass over `parity` (-1 all, 0 even, 1 odd).
    pub(super) fn sites_of(&self, parity: i32) -> &PassSites {
        &self.passes[(parity + 1) as usize]
    }

    /// The neighbor copies of `field`: its faces gathered, exchanged with the neighboring processes,
    /// and placed, a coarse field of `neighbor_copy_sites` sites; `between` is launched while the
    /// faces travel. The buffers are kept for each number of vectors and precision (a coarse
    /// solve exchanges hundreds of times).
    pub(super) fn of<T: DeviceReal>(
        &self,
        field: &DeviceCoarse<T>,
        between: impl FnOnce(),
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
        faces.exchange(between);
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

pub(crate) mod blocks;
pub(crate) mod even_odd;
pub(crate) mod for_sites;
pub(crate) mod parts;
pub(crate) mod pool;
pub(crate) mod stencil;
use crate::comm::{Comm, SingleComm};
use crate::lattice::stencil::Direction;
use std::sync::Arc;

/// Number of space-time dimensions, `NDim` as in cuda_bridge (`base/constant.h`).
#[allow(non_upper_case_globals)]
pub const NDim: usize = 4;

/// A structured lattice. Sites are numbered lexicographically with x fastest:
/// `site = x + Lx * (y + Ly * (z + Lz * t))`.
pub struct Lattice {
    /// Size on this process.
    pub local: [usize; NDim],
    pub global: [usize; NDim],
    /// Process grid.
    pub grid: [usize; NDim],
    /// Global coordinates of local site 0.
    pub origin: [usize; NDim],
    /// Sub-lattices per direction for the SIMD layout; product is the lane count.
    pub split: [usize; NDim],
    pub comm: Arc<dyn Comm>,
}

impl Lattice {
    pub fn single_node(dims: [usize; NDim]) -> Arc<Self> {
        Self::new(dims, [1; NDim], Arc::new(SingleComm))
    }

    /// This process's part of a lattice of size `global` split over a process grid. Every
    /// extent must be a multiple of the number of processes in that direction.
    pub fn new(global: [usize; NDim], grid: [usize; NDim], comm: Arc<dyn Comm>) -> Arc<Self> {
        assert_eq!(
            comm.size(),
            grid.iter().product::<usize>(),
            "the process grid {grid:?} does not match the number of processes"
        );
        pool::setup();
        for mu in 0..NDim {
            assert!(
                grid[mu] > 0 && global[mu] > 0 && global[mu].is_multiple_of(grid[mu]),
                "the process grid {grid:?} does not divide the lattice {global:?}"
            );
        }
        let local: [usize; NDim] = core::array::from_fn(|mu| global[mu] / grid[mu]);
        let position = grid_coords(grid, comm.rank());
        Arc::new(Self {
            local,
            global,
            grid,
            origin: core::array::from_fn(|mu| position[mu] * local[mu]),
            split: [1; NDim],
            comm,
        })
    }

    pub fn num_sites(&self) -> usize {
        self.local.iter().product()
    }

    #[inline]
    pub fn site(&self, x: [usize; NDim]) -> usize {
        x[0] + self.local[0] * (x[1] + self.local[1] * (x[2] + self.local[2] * x[3]))
    }

    #[inline]
    pub fn coords(&self, mut site: usize) -> [usize; NDim] {
        let mut x = [0; NDim];
        for (xd, l) in x.iter_mut().zip(self.local) {
            *xd = site % l;
            site /= l;
        }
        x
    }

    /// Global coordinates of a local site.
    #[inline]
    pub(crate) fn global_coords(&self, site: usize) -> [usize; NDim] {
        let x = self.coords(site);
        core::array::from_fn(|mu| self.origin[mu] + x[mu])
    }

    /// The coordinates of site `index` of the whole lattice, numbered with x fastest.
    pub(crate) fn global_site_coords(&self, mut index: usize) -> [usize; NDim] {
        self.global.map(|l| {
            let x = index % l;
            index /= l;
            x
        })
    }

    /// The number of the site with global coordinates `x` on the whole lattice, x fastest: the
    /// inverse of `global_site_coords`.
    pub(crate) fn global_site_index(&self, x: [usize; NDim]) -> usize {
        (0..NDim)
            .rev()
            .fold(0, |index, mu| index * self.global[mu] + x[mu])
    }

    /// The local site with the given global coordinates, if this process holds it.
    pub(crate) fn local_site(&self, global: [usize; NDim]) -> Option<usize> {
        let mut x = [0; NDim];
        for mu in 0..NDim {
            x[mu] = global[mu].checked_sub(self.origin[mu])?;
            if x[mu] >= self.local[mu] {
                return None;
            }
        }
        Some(self.site(x))
    }

    /// Number of sites of the global lattice.
    pub(crate) fn num_global_sites(&self) -> usize {
        self.global.iter().product()
    }

    /// Position of this process in the process grid.
    pub(crate) fn grid_position(&self) -> [usize; NDim] {
        core::array::from_fn(|mu| self.origin[mu] / self.local[mu])
    }

    /// Global coordinates of local site 0 on the process `rank`.
    pub(crate) fn origin_of(&self, rank: usize) -> [usize; NDim] {
        let position = grid_coords(self.grid, rank);
        core::array::from_fn(|mu| position[mu] * self.local[mu])
    }

    /// Rank of the process next to this one in direction (mu, dir), periodically.
    pub(crate) fn neighbor_rank(&self, mu: usize, dir: Direction) -> usize {
        let mut p = self.grid_position();
        let n = self.grid[mu];
        p[mu] = match dir {
            Direction::Forward => (p[mu] + 1) % n,
            Direction::Backward => (p[mu] + n - 1) % n,
        };
        p[0] + self.grid[0] * (p[1] + self.grid[1] * (p[2] + self.grid[2] * p[3]))
    }

    /// Whether a step from this process in direction (mu, dir) crosses the boundary of the
    /// global lattice.
    pub(crate) fn at_global_boundary(&self, mu: usize, dir: Direction) -> bool {
        let p = self.grid_position()[mu];
        match dir {
            Direction::Forward => p + 1 == self.grid[mu],
            Direction::Backward => p == 0,
        }
    }
}

fn grid_coords(grid: [usize; NDim], mut rank: usize) -> [usize; NDim] {
    let mut p = [0; NDim];
    for (pd, n) in p.iter_mut().zip(grid) {
        *pd = rank % n;
        rank /= n;
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::comm::LocalComm;

    #[test]
    fn site_and_coords_are_inverse() {
        let lat = Lattice::single_node([4, 6, 2, 8]);
        for site in 0..lat.num_sites() {
            assert_eq!(lat.site(lat.coords(site)), site);
        }
        assert_eq!(lat.coords(1), [1, 0, 0, 0]);
        assert_eq!(lat.coords(4), [0, 1, 0, 0]);
    }

    #[test]
    fn the_boxes_of_all_ranks_tile_the_global_lattice() {
        let global = [4, 6, 4, 8];
        let boxes = LocalComm::run(global, [2, 3, 1, 2], |lat| {
            assert_eq!(lat.local, [2, 2, 4, 4]);
            (0..lat.num_sites())
                .map(|s| lat.global_coords(s))
                .collect::<Vec<_>>()
        });
        assert_eq!(boxes.len(), 12);
        let whole = Lattice::single_node(global);
        let mut seen = vec![false; whole.num_sites()];
        for x in boxes.into_iter().flatten() {
            assert!(!std::mem::replace(&mut seen[whole.site(x)], true));
        }
        LocalComm::run(global, [2, 3, 1, 2], |lat| {
            let held = (0..whole.num_sites())
                .filter_map(|s| lat.local_site(whole.coords(s)))
                .collect::<Vec<_>>();
            assert_eq!(held, (0..lat.num_sites()).collect::<Vec<_>>());
        });
        assert!(seen.into_iter().all(|s| s));
    }

    #[test]
    fn neighbors_wrap_around_the_process_grid() {
        let got = LocalComm::run([4, 6, 4, 8], [2, 3, 1, 1], |lat| {
            let (f, b) = (Direction::Forward, Direction::Backward);
            (
                lat.grid_position(),
                [lat.neighbor_rank(0, f), lat.neighbor_rank(0, b)],
                [lat.neighbor_rank(1, f), lat.neighbor_rank(1, b)],
                lat.neighbor_rank(2, f),
                [lat.at_global_boundary(1, f), lat.at_global_boundary(1, b)],
            )
        });
        // rank = px + 2 * py
        assert_eq!(got[0], ([0, 0, 0, 0], [1, 1], [2, 4], 0, [false, true]));
        assert_eq!(got[3], ([1, 1, 0, 0], [2, 2], [5, 1], 3, [false, false]));
        assert_eq!(got[5], ([1, 2, 0, 0], [4, 4], [1, 3], 5, [true, false]));
    }
}

//! Levels below the coarse lattice of a multigrid, as a preconditioner of a coarse
//! operator A_c (the working log (branch `notes`): the signed multilevel V-cycle, `sm:`).

use super::{CoarseOp, MultigridError};
use crate::kernel::{Number, Real};
use crate::numerics::{hermitian_eigen, invert_complex};
use crate::{Coarse, Field, LinearFn, LinearOp, NDim, Storage, Vector, C64};

/// `out = m v` for a dense row-major n × n m.
fn mat_vec(m: &[C64], n: usize, v: &[C64]) -> Vec<C64> {
    super::count::dense_apply(n, n, 1, 8);
    (0..n)
        .map(|i| (0..n).fold(C64::ZERO, |s, k| s + m[i * n + k] * v[k]))
        .collect()
}

/// The inverse of a dense row-major n × n matrix; zero where it is singular.
fn inverse(m: &[C64], n: usize) -> Result<Vec<C64>, MultigridError> {
    super::count::invert_blocks(1, n);
    let mut a: Vec<f64> = m.iter().flat_map(|z| [z.re, z.im]).collect();
    let mut inv = vec![0.0; 2 * n * n];
    invert_complex(n, &mut a, &mut inv)
        .map_err(|_| MultigridError::SingularCoarseDiagonal { coarse_site: 0 })?;
    Ok(inv
        .as_chunks::<2>()
        .0
        .iter()
        .map(|z| C64::new(z[0], z[1]))
        .collect())
}

fn site_coords(s: usize, ext: &[usize; NDim]) -> [usize; NDim] {
    let mut c = [0; NDim];
    let mut r = s;
    for mu in 0..NDim {
        c[mu] = r % ext[mu];
        r /= ext[mu];
    }
    c
}

fn site_index(c: &[usize; NDim], ext: &[usize; NDim]) -> usize {
    (0..NDim).rev().fold(0, |s, mu| s * ext[mu] + c[mu])
}

/// The global site of local site `x` of a coarse field, numbered like a lattice.
fn global_site<T: Storage>(f: &Field<T, Coarse>, x: usize) -> usize {
    let lat = f.lattice();
    site_index(&lat.global_coords(x), &lat.global)
}

/// Vector `j` of a coarse field on the whole global lattice, as plain complex numbers site
/// after site, on every process (one global sum).
fn get_vector<T: Storage>(f: &Field<T, Coarse>, j: usize) -> Vec<C64> {
    let per = f.site_len() / f.num_vectors();
    let mut reals = vec![0.0; f.lattice().num_global_sites() * per];
    for x in 0..f.num_sites() {
        let at = global_site(f, x) * per;
        for (o, v) in reals[at..at + per]
            .iter_mut()
            .zip(&f.site(0, x)[j * per..(j + 1) * per])
        {
            *o = v.load().to_f64();
        }
    }
    f.lattice().comm.sum(&mut reals);
    reals
        .as_chunks::<2>()
        .0
        .iter()
        .map(|z| C64::new(z[0], z[1]))
        .collect()
}

/// Vector `j` of a coarse field set from a vector on the whole global lattice: the sites of
/// this process.
fn set_vector<T: Storage>(f: &mut Field<T, Coarse>, j: usize, v: &[C64]) {
    let per = f.site_len() / f.num_vectors();
    for x in 0..f.num_sites() {
        let from = global_site(f, x) * per / 2;
        let s = &mut f.site_mut(0, x)[j * per..(j + 1) * per];
        for (o, z) in s.as_chunks_mut::<2>().0.iter_mut().zip(&v[from..]) {
            o[0] = T::store(Number::from_f64(z.re));
            o[1] = T::store(Number::from_f64(z.im));
        }
    }
}

/// The super-blocks and local vectors of one level.
struct Level {
    /// Complex components per site of the level above.
    parent_dim: usize,
    /// The sites of the level above in every super-block.
    sites: Vec<Vec<usize>>,
    /// Per super-block, `level_dim` local vectors one after the other.
    q: Vec<Vec<C64>>,
    level_dim: usize,
}

impl Level {
    fn restrict(&self, v: &[C64]) -> Vec<C64> {
        let (level_dim, parent_dim) = (self.level_dim, self.parent_dim);
        super::count::level_transfer(v.len() / parent_dim, parent_dim, level_dim, 1, 8);
        let mut out = vec![C64::ZERO; self.sites.len() * level_dim];
        for (s, sv) in self.sites.iter().enumerate() {
            let lt = sv.len() * parent_dim;
            for b in 0..level_dim {
                let col = &self.q[s][b * lt..(b + 1) * lt];
                let mut z = C64::ZERO;
                for (k, &x) in sv.iter().enumerate() {
                    for i in 0..parent_dim {
                        z += col[k * parent_dim + i].conj() * v[x * parent_dim + i];
                    }
                }
                out[s * level_dim + b] = z;
            }
        }
        out
    }

    fn prolong_add(&self, y: &[C64], v: &mut [C64]) {
        let (level_dim, parent_dim) = (self.level_dim, self.parent_dim);
        super::count::level_transfer(v.len() / parent_dim, parent_dim, level_dim, 1, 8);
        for (s, sv) in self.sites.iter().enumerate() {
            let lt = sv.len() * parent_dim;
            for b in 0..level_dim {
                let c = y[s * level_dim + b];
                let col = &self.q[s][b * lt..(b + 1) * lt];
                for (k, &x) in sv.iter().enumerate() {
                    for i in 0..parent_dim {
                        v[x * parent_dim + i] += col[k * parent_dim + i] * c;
                    }
                }
            }
        }
    }

    /// The level from the sites of the level above (extent `parent_ext`, `parent_dim`
    /// components, the upper half of which have Γ5 = -1) and test vectors on it.
    fn build(
        parent_ext: [usize; NDim],
        parent_dim: usize,
        super_block: usize,
        tests: &[Vec<C64>],
    ) -> (Self, [usize; NDim]) {
        assert!(
            parent_ext.iter().all(|e| e % super_block == 0),
            "super-blocks of {super_block} do not divide the extent {parent_ext:?}"
        );
        let ext = parent_ext.map(|e| e / super_block);
        let total: usize = ext.iter().product();
        let mut sites = vec![Vec::new(); total];
        for x in 0..parent_ext.iter().product() {
            let c = site_coords(x, &parent_ext);
            sites[site_index(&c.map(|v| v / super_block), &ext)].push(x);
        }
        let level_dim = 2 * tests.len();
        let block = sites.first().map_or(0, Vec::len) * parent_dim;
        super::count::level_basis(sites.len(), block, level_dim);
        let q = sites
            .iter()
            .map(|sv| {
                let lt = sv.len() * parent_dim;
                let mut cols: Vec<Vec<C64>> = Vec::with_capacity(level_dim);
                for upper in [false, true] {
                    let first = cols.len();
                    for t in tests {
                        let mut c: Vec<C64> = (0..lt)
                            .map(|j| {
                                let (k, i) = (j / parent_dim, j % parent_dim);
                                if (i >= parent_dim / 2) == upper {
                                    t[sv[k] * parent_dim + i]
                                } else {
                                    C64::ZERO
                                }
                            })
                            .collect();
                        for _ in 0..2 {
                            for b in &cols[first..] {
                                let d = b
                                    .iter()
                                    .zip(&c)
                                    .fold(C64::ZERO, |s, (x, y)| s + x.conj() * *y);
                                for (ci, bi) in c.iter_mut().zip(b) {
                                    *ci = *ci - d * *bi;
                                }
                            }
                        }
                        // A dependent vector is left as zero.
                        let n = c.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
                        let scale = if n > 1e-8 { 1.0 / n } else { 0.0 };
                        cols.push(c.iter().map(|z| z.scale(scale)).collect());
                    }
                }
                cols.concat()
            })
            .collect();
        (
            Self {
                parent_dim,
                sites,
                q,
                level_dim,
            },
            ext,
        )
    }
}

/// A nearest-neighbor block operator on a level's lattice: per site the diagonal block and one
/// block per direction (0..4 forward, 4..8 backward), `level_dim × level_dim` row-major.
struct LevelOp {
    level_dim: usize,
    nbr: Vec<[usize; 2 * NDim]>,
    blocks: Vec<Vec<Vec<C64>>>,
    diag_inv: Vec<Vec<C64>>,
}

impl LevelOp {
    fn mult(&self, v: &[C64]) -> Vec<C64> {
        let level_dim = self.level_dim;
        let mut out = vec![C64::ZERO; v.len()];
        for (t, b) in self.blocks.iter().enumerate() {
            let mut acc = mat_vec(&b[0], level_dim, &v[t * level_dim..(t + 1) * level_dim]);
            for d in 0..2 * NDim {
                if b[1 + d].is_empty() {
                    continue;
                }
                let s = self.nbr[t][d];
                for (a, z) in acc.iter_mut().zip(mat_vec(
                    &b[1 + d],
                    level_dim,
                    &v[s * level_dim..(s + 1) * level_dim],
                )) {
                    *a += z;
                }
            }
            out[t * level_dim..(t + 1) * level_dim].copy_from_slice(&acc);
        }
        out
    }

    /// The operator of `level` (lattice `ext`) from that of the level above (`apply`, on vectors of
    /// `parent_len` components), by probing: sources c_μ apart, c_μ the smallest divisor of the
    /// extent from 3 up (or the extent), share no neighbor.
    fn probe(
        level: &Level,
        ext: [usize; NDim],
        parent_len: usize,
        apply: &mut dyn FnMut(&[C64]) -> Vec<C64>,
    ) -> Result<(Self, usize), MultigridError> {
        let level_dim = level.level_dim;
        let total: usize = ext.iter().product();
        let nbr: Vec<[usize; 2 * NDim]> = (0..total)
            .map(|s| {
                let c = site_coords(s, &ext);
                let mut n = [0; 2 * NDim];
                for mu in 0..NDim {
                    let (mut f, mut b) = (c, c);
                    f[mu] = (c[mu] + 1) % ext[mu];
                    b[mu] = (c[mu] + ext[mu] - 1) % ext[mu];
                    n[mu] = site_index(&f, &ext);
                    n[NDim + mu] = site_index(&b, &ext);
                }
                n
            })
            .collect();
        let used = |d: usize| -> bool {
            let e = ext[d % NDim];
            !(e == 1 || (e == 2 && d >= NDim))
        };
        let mut blocks: Vec<Vec<Vec<C64>>> = (0..total)
            .map(|_| {
                (0..=2 * NDim)
                    .map(|k| {
                        if k == 0 || used(k - 1) {
                            vec![C64::ZERO; level_dim * level_dim]
                        } else {
                            Vec::new()
                        }
                    })
                    .collect()
            })
            .collect();
        let colors: [usize; NDim] = ext.map(|e| (3..=e).find(|k| e % k == 0).unwrap_or(e).max(1));
        let n_colors: usize = colors.iter().product();
        let mut applications = 0;
        for color in 0..n_colors {
            let mut rest = color;
            let want = colors.map(|k| {
                let w = rest % k;
                rest /= k;
                w
            });
            let sources: Vec<usize> = (0..total)
                .filter(|&s| {
                    let c = site_coords(s, &ext);
                    (0..NDim).all(|mu| c[mu] % colors[mu] == want[mu])
                })
                .collect();
            for j in 0..level_dim {
                let mut e = vec![C64::ZERO; total * level_dim];
                for &s in &sources {
                    e[s * level_dim + j] = C64::new(1.0, 0.0);
                }
                let mut p = vec![C64::ZERO; parent_len];
                level.prolong_add(&e, &mut p);
                let r = level.restrict(&apply(&p));
                applications += 1;
                for &s in &sources {
                    for i in 0..level_dim {
                        blocks[s][0][i * level_dim + j] = r[s * level_dim + i];
                    }
                    // A(t, s) with s = t + dir is stored at t = s - dir in direction dir.
                    for d in 0..2 * NDim {
                        if !used(d) {
                            continue;
                        }
                        let opposite = if d < NDim { d + NDim } else { d - NDim };
                        let t = nbr[s][opposite];
                        for i in 0..level_dim {
                            blocks[t][1 + d][i * level_dim + j] = r[t * level_dim + i];
                        }
                    }
                }
            }
        }
        let diag_inv = blocks
            .iter()
            .map(|b| inverse(&b[0], level_dim))
            .collect::<Result<_, _>>()?;
        Ok((
            Self {
                level_dim,
                nbr,
                blocks,
                diag_inv,
            },
            applications,
        ))
    }
}

/// The levels below the coarse lattice as a V-cycle for a coarse operator A_c (see the
/// top of the file). `apply` adds Q₂ M₂ Q₂† r to `out`.
pub struct SignedMultilevel {
    levels: Vec<Level>,
    ops: Vec<LevelOp>,
    /// The lattice of each level's operator.
    exts: Vec<[usize; NDim]>,
    coarsest_inv: Vec<C64>,
    /// Applications of A_c to build it.
    pub setup_applications: usize,
}

/// Refinement of the test vectors on the lattice of one level before the level below it is built
/// from them: `rounds` times, every vector t is replaced by an approximation of A_ℓ⁻¹ t
/// (`iterations` steps of GCR on the level's operator, preconditioned by its V-cycle with the
/// levels built so far), normalized, and the levels below are built again.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LevelBootstrap {
    pub rounds: usize,
    pub iterations: usize,
}

fn cdot(a: &[C64], b: &[C64]) -> C64 {
    a.iter()
        .zip(b)
        .fold(C64::ZERO, |s, (x, y)| s + x.conj() * *y)
}

/// `iterations` steps of GCR on A x = b, preconditioned by `m`, from x = 0.
fn gcr(a: &LevelOp, m: &dyn Fn(&[C64]) -> Vec<C64>, b: &[C64], iterations: usize) -> Vec<C64> {
    let mut x = vec![C64::ZERO; b.len()];
    let mut r = b.to_vec();
    let (mut ps, mut aps): (Vec<Vec<C64>>, Vec<Vec<C64>>) = (Vec::new(), Vec::new());
    for _ in 0..iterations {
        let mut z = m(&r);
        let mut az = a.mult(&z);
        for (p, ap) in ps.iter().zip(&aps) {
            let c = cdot(ap, &az);
            for ((zi, pi), (azi, api)) in z.iter_mut().zip(p).zip(az.iter_mut().zip(ap)) {
                *zi = *zi - c * *pi;
                *azi = *azi - c * *api;
            }
        }
        let n = cdot(&az, &az).re.sqrt();
        if n == 0.0 {
            break;
        }
        for (zi, azi) in z.iter_mut().zip(az.iter_mut()) {
            *zi = zi.scale(1.0 / n);
            *azi = azi.scale(1.0 / n);
        }
        let beta = cdot(&az, &r);
        for ((xi, zi), (ri, azi)) in x.iter_mut().zip(&z).zip(r.iter_mut().zip(&az)) {
            *xi += beta * *zi;
            *ri = *ri - beta * *azi;
        }
        ps.push(z);
        aps.push(az);
    }
    x
}

impl SignedMultilevel {
    /// The levels for `a` from test vectors on the coarse lattice (each one vector of
    /// `vectors`), with super-blocks of `super_blocks[ℓ]` sites per direction on level
    /// ℓ + 2; the last level is solved exactly.
    pub fn build<T: Storage>(
        a: &mut CoarseOp<T>,
        vectors: &[Field<f64, Coarse>],
        super_blocks: &[usize],
    ) -> Result<Self, MultigridError> {
        Self::build_with(a, vectors, super_blocks, &[])
    }

    /// `build`, with the test vectors on the lattice of level ℓ + 2 refined by
    /// `bootstrap[ℓ]` (missing entries: none) before level ℓ + 3 is built from them.
    pub fn build_with<T: Storage>(
        a: &mut CoarseOp<T>,
        vectors: &[Field<f64, Coarse>],
        super_blocks: &[usize],
        bootstrap: &[LevelBootstrap],
    ) -> Result<Self, MultigridError> {
        assert!(!super_blocks.is_empty() && !vectors.is_empty());
        let lat = a.lattice().clone();
        let dim = a.dim();
        let like_t: Field<T, Coarse> = Field::with_shape(&lat, 2 * dim, 1, 1, 1);
        let tests: Vec<Vec<C64>> = vectors.iter().map(|v| get_vector(v, 0)).collect();
        // The first level: its operator from A_c by probing.
        let (level, ext) = Level::build(lat.global, dim, super_blocks[0], &tests);
        let parent_len = lat.global.iter().product::<usize>() * dim;
        let mut apply = |v: &[C64]| -> Vec<C64> {
            let (mut f, mut out) = (like_t.zeros_like(), like_t.zeros_like());
            set_vector(&mut f, 0, v);
            a.mult(&mut out, &f);
            get_vector(&out, 0)
        };
        let (op, applications) = LevelOp::probe(&level, ext, parent_len, &mut apply)?;
        let below: Vec<Vec<C64>> = tests.iter().map(|t| level.restrict(t)).collect();
        let mut me = Self {
            levels: vec![level],
            ops: vec![op],
            exts: vec![ext],
            coarsest_inv: Vec::new(),
            setup_applications: applications,
        };
        me.rebuild(1, &below, super_blocks)?;
        me.extend(1, below, super_blocks, bootstrap)?;
        Ok(me)
    }

    /// Refine the test vectors `tests` on the lattice of level `from` − 1's operator, from
    /// which levels `from`.. have been built, as `bootstrap[from − 1]` says, building those
    /// levels again after every round; then the same further down.
    fn extend(
        &mut self,
        from: usize,
        mut tests: Vec<Vec<C64>>,
        super_blocks: &[usize],
        bootstrap: &[LevelBootstrap],
    ) -> Result<(), MultigridError> {
        if from >= super_blocks.len() {
            return Ok(());
        }
        let boot = bootstrap.get(from - 1).copied().unwrap_or_default();
        for _ in 0..boot.rounds {
            let op = &self.ops[from - 1];
            let m = |r: &[C64]| self.vcycle(from - 1, r);
            tests = tests
                .iter()
                .map(|t| {
                    let x = gcr(op, &m, t, boot.iterations.max(1));
                    let n = cdot(&x, &x).re.sqrt();
                    x.iter().map(|z| z.scale(1.0 / n)).collect()
                })
                .collect();
            self.rebuild(from, &tests, super_blocks)?;
        }
        // The levels further down, from these vectors, refined in turn.
        let level = &self.levels[from];
        let below: Vec<Vec<C64>> = tests.iter().map(|t| level.restrict(t)).collect();
        self.extend(from + 1, below, super_blocks, bootstrap)
    }

    /// Levels `from`.. built again from `tests` (on the lattice of level `from` − 1's
    /// operator), without refinement; the coarsest inverse again.
    fn rebuild(
        &mut self,
        from: usize,
        tests: &[Vec<C64>],
        super_blocks: &[usize],
    ) -> Result<(), MultigridError> {
        self.levels.truncate(from);
        self.ops.truncate(from);
        self.exts.truncate(from);
        let mut tests = tests.to_vec();
        for &sb in &super_blocks[from..] {
            let ext = *self.exts.last().expect("a level above");
            let parent_dim = self.ops.last().expect("a level above").level_dim;
            let (level, level_ext) = Level::build(ext, parent_dim, sb, &tests);
            let parent_len = ext.iter().product::<usize>() * parent_dim;
            let above = self.ops.last().expect("a level above");
            let mut apply = |v: &[C64]| above.mult(v);
            let (op, _) = LevelOp::probe(&level, level_ext, parent_len, &mut apply)?;
            tests = tests.iter().map(|t| level.restrict(t)).collect();
            self.levels.push(level);
            self.ops.push(op);
            self.exts.push(level_ext);
        }
        // The coarsest level dense.
        let last = self.ops.last().expect("at least one level");
        let n = self.exts.last().unwrap().iter().product::<usize>() * last.level_dim;
        let mut dense = vec![C64::ZERO; n * n];
        for j in 0..n {
            let mut e = vec![C64::ZERO; n];
            e[j] = C64::new(1.0, 0.0);
            for (i, z) in last.mult(&e).into_iter().enumerate() {
                dense[i * n + j] = z;
            }
        }
        self.coarsest_inv = inverse(&dense, n)?;
        Ok(())
    }
    /// Complex components of the coarsest level, solved densely.
    pub fn coarsest_dim(&self) -> usize {
        (self.coarsest_inv.len() as f64).sqrt() as usize
    }

    fn vcycle(&self, l: usize, r: &[C64]) -> Vec<C64> {
        if l + 1 == self.levels.len() {
            return mat_vec(&self.coarsest_inv, r.len(), r);
        }
        let below = &self.levels[l + 1];
        let zc = self.vcycle(l + 1, &below.restrict(r));
        let mut z = vec![C64::ZERO; r.len()];
        below.prolong_add(&zc, &mut z);
        let az = self.ops[l].mult(&z);
        let level_dim = self.ops[l].level_dim;
        for (t, dinv) in self.ops[l].diag_inv.iter().enumerate() {
            let r2: Vec<C64> = (0..level_dim)
                .map(|i| r[t * level_dim + i] - az[t * level_dim + i])
                .collect();
            for (i, c) in mat_vec(dinv, level_dim, &r2).into_iter().enumerate() {
                z[t * level_dim + i] += c;
            }
        }
        z
    }

    /// `out = Q₂ M₂ Q₂† inp`, every vector of the field by itself (on several processes, the
    /// same V-cycle on every process, on the gathered vector).
    pub fn apply<T: Storage>(&self, out: &mut Field<T, Coarse>, inp: &Field<T, Coarse>) {
        let first = &self.levels[0];
        for j in 0..inp.num_vectors() {
            let z = self.vcycle(0, &first.restrict(&get_vector(inp, j)));
            let mut v =
                vec![C64::ZERO; first.sites.iter().map(Vec::len).sum::<usize>() * first.parent_dim];
            first.prolong_add(&z, &mut v);
            set_vector(out, j, &v);
        }
    }
}

/// The inverse absolute value V |Λ|⁺ V† of a Hermitian n × n matrix (row-major; its Hermitian
/// part is taken). Eigenvalues below 1e-10 of the largest in magnitude, which come from
/// dependent local vectors, are left out.
fn abs_inverse(h: &[C64], n: usize) -> Vec<C64> {
    super::count::abs_inverse_blocks(1, n);
    let (lam, v) = hermitian_eigen(n, h);
    let top = lam.iter().fold(0.0f64, |m, l| m.max(l.abs()));
    let inv: Vec<f64> = lam
        .iter()
        .map(|l| {
            if l.abs() > 1e-10 * top {
                1.0 / l.abs()
            } else {
                0.0
            }
        })
        .collect();
    let mut m = vec![C64::ZERO; n * n];
    for i in 0..n {
        for k in 0..n {
            let mut z = C64::ZERO;
            for (j, w) in inv.iter().enumerate() {
                z += v[i * n + j].scale(*w) * v[k * n + j].conj();
            }
            m[i * n + k] = z;
        }
    }
    m
}

/// The levels below the coarse lattice for the Hermitian form H = A Γ5 of a coarse factor,
/// as a Hermitian positive preconditioner, which MINRES needs (absolute-value
/// preconditioning: Vecharynski and Knyazev, SIAM J. Sci. Comput. 35 (2013) A696). With H_ℓ
/// the operator of level ℓ and B_ℓ its diagonal blocks,
///
///   M_ℓ = |B_ℓ|⁻¹ + Q_(ℓ+1) M_(ℓ+1) Q_(ℓ+1)†,    M = |H|⁻¹ exactly on the last level;
///
/// `add` adds Q₂ M₂ Q₂† r to the |B₁|⁻¹ r of the coarse lattice itself.
pub struct AbsMultilevel {
    levels: Vec<Level>,
    /// |B_ℓ|⁻¹ of every level but the last.
    abs_blocks: Vec<Vec<Vec<C64>>>,
    coarsest_abs_inv: Vec<C64>,
    /// Applications of the coarse operator to build it.
    pub setup_applications: usize,
}

impl AbsMultilevel {
    /// The levels for H = A Γ5, `a` applied as its Γ5-adjoint (`a.mult_dag`, then Γ5), from
    /// test vectors on the coarse lattice (each one vector of `vectors`), with super-blocks
    /// of `super_blocks[ℓ]` sites per direction on level ℓ + 2.
    pub fn build<T: Storage>(
        a: &mut CoarseOp<T>,
        vectors: &[Field<f64, Coarse>],
        super_blocks: &[usize],
    ) -> Result<Self, MultigridError> {
        assert!(!super_blocks.is_empty() && !vectors.is_empty());
        let lat = a.lattice().clone();
        let dim = a.dim();
        let like_t: Field<T, Coarse> = Field::with_shape(&lat, 2 * dim, 1, 1, 1);
        let mut tests: Vec<Vec<C64>> = vectors.iter().map(|v| get_vector(v, 0)).collect();
        let mut levels: Vec<Level> = Vec::new();
        let mut ops: Vec<LevelOp> = Vec::new();
        let (mut ext, mut parent_dim) = (lat.global, dim);
        let mut setup_applications = 0;
        for (l, &sb) in super_blocks.iter().enumerate() {
            let (level, level_ext) = Level::build(ext, parent_dim, sb, &tests);
            let parent_len = ext.iter().product::<usize>() * parent_dim;
            let op = if l == 0 {
                let mut apply = |v: &[C64]| -> Vec<C64> {
                    let (mut f, mut out) = (like_t.zeros_like(), like_t.zeros_like());
                    set_vector(&mut f, 0, v);
                    a.mult_dag(&mut out, &f);
                    let mut h = get_vector(&out, 0);
                    // Γ5: −1 on the second half of the components of every site.
                    for (i, z) in h.iter_mut().enumerate() {
                        if i % dim >= dim / 2 {
                            *z = -*z;
                        }
                    }
                    h
                };
                let (op, applications) = LevelOp::probe(&level, level_ext, parent_len, &mut apply)?;
                setup_applications = applications;
                op
            } else {
                let above = ops.last().expect("a level above");
                let mut apply = |v: &[C64]| above.mult(v);
                LevelOp::probe(&level, level_ext, parent_len, &mut apply)?.0
            };
            tests = tests.iter().map(|t| level.restrict(t)).collect();
            (ext, parent_dim) = (level_ext, op.level_dim);
            levels.push(level);
            ops.push(op);
        }
        let last = ops.last().expect("at least one level");
        let n = ext.iter().product::<usize>() * last.level_dim;
        let mut dense = vec![C64::ZERO; n * n];
        for j in 0..n {
            let mut e = vec![C64::ZERO; n];
            e[j] = C64::new(1.0, 0.0);
            for (i, z) in last.mult(&e).into_iter().enumerate() {
                dense[i * n + j] = z;
            }
        }
        let abs_blocks = ops[..ops.len() - 1]
            .iter()
            .map(|op| {
                op.blocks
                    .iter()
                    .map(|b| abs_inverse(&b[0], op.level_dim))
                    .collect()
            })
            .collect();
        Ok(Self {
            levels,
            abs_blocks,
            coarsest_abs_inv: abs_inverse(&dense, n),
            setup_applications,
        })
    }

    /// Complex components of the coarsest level, solved densely.
    pub fn coarsest_dim(&self) -> usize {
        (self.coarsest_abs_inv.len() as f64).sqrt() as usize
    }

    /// M of the lattice the level `l` restricts to, applied to `r` there.
    fn m(&self, l: usize, r: &[C64]) -> Vec<C64> {
        if l + 1 == self.levels.len() {
            return mat_vec(&self.coarsest_abs_inv, r.len(), r);
        }
        let below = &self.levels[l + 1];
        let level_dim = self.levels[l].level_dim;
        let mut z = vec![C64::ZERO; r.len()];
        for (t, b) in self.abs_blocks[l].iter().enumerate() {
            z[t * level_dim..(t + 1) * level_dim].copy_from_slice(&mat_vec(
                b,
                level_dim,
                &r[t * level_dim..(t + 1) * level_dim],
            ));
        }
        below.prolong_add(&self.m(l + 1, &below.restrict(r)), &mut z);
        z
    }

    /// `out += Q₂ M₂ Q₂† inp`, every vector of the field by itself (on several processes, the
    /// same on every process, on the gathered vector).
    pub fn add<T: Storage>(&self, out: &mut Field<T, Coarse>, inp: &Field<T, Coarse>) {
        let first = &self.levels[0];
        let mut term = inp.zeros_like();
        for j in 0..inp.num_vectors() {
            let z = self.m(0, &first.restrict(&get_vector(inp, j)));
            let mut v =
                vec![C64::ZERO; first.sites.iter().map(Vec::len).sum::<usize>() * first.parent_dim];
            first.prolong_add(&z, &mut v);
            set_vector(&mut term, j, &v);
        }
        out.axpy(&vec![C64::new(1.0, 0.0); inp.num_vectors()], &term);
    }
}

/// Dense matrices on the coarse sites, applied site by site.
pub struct BlockMap {
    dim: usize,
    /// Per coarse site, row-major.
    blocks: Vec<Vec<C64>>,
}

impl BlockMap {
    /// The matrices, one for each coarse site, row-major.
    pub fn site_blocks(&self) -> &[Vec<C64>] {
        &self.blocks
    }

    /// The matrices `blocks`, one `dim × dim` row-major matrix for each coarse site.
    pub(crate) fn from_blocks(dim: usize, blocks: Vec<Vec<C64>>) -> Self {
        assert!(blocks.iter().all(|b| b.len() == dim * dim));
        Self { dim, blocks }
    }

    /// The exact inverses of the diagonal blocks of `a`.
    pub(crate) fn inverse_diagonal<T: Storage>(a: &CoarseOp<T>) -> Result<Self, MultigridError> {
        let dim = a.dim();
        super::count::invert_blocks(a.lattice().num_sites(), dim);
        let blocks = (0..a.lattice().num_sites())
            .map(|x| {
                let mut m: Vec<f64> = a
                    .diagonal_block(x)
                    .iter()
                    .flat_map(|z| [z.re, z.im])
                    .collect();
                let mut inv = vec![0.0; 2 * dim * dim];
                invert_complex(dim, &mut m, &mut inv)
                    .map_err(|_| MultigridError::SingularCoarseDiagonal { coarse_site: x })?;
                Ok(inv
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|z| C64::new(z[0], z[1]))
                    .collect())
            })
            .collect::<Result<_, _>>()?;
        Ok(Self { dim, blocks })
    }

    /// |H_xx|⁻¹ = V |Λ|⁻¹ V† for H = Γ5 (Γ5 A Γ5) = A Γ5, the operator MINRES works on
    /// when `a` holds P†D_PV P and is applied as its Γ5-adjoint (Γ5 = +1 on the first half
    /// of the components). Hermitian positive definite, as MINRES needs of a preconditioner.
    pub fn abs_inverse_of_a_gamma5(a: &CoarseOp<f64>) -> Self {
        let dim = a.dim();
        super::count::abs_inverse_blocks(a.lattice().num_sites(), dim);
        let blocks = (0..a.lattice().num_sites())
            .map(|x| {
                let mut h = a.diagonal_block(x);
                for row in 0..dim {
                    for col in dim / 2..dim {
                        h[row * dim + col] = -h[row * dim + col];
                    }
                }
                let (lam, v) = hermitian_eigen(dim, &h);
                let mut m = vec![C64::ZERO; dim * dim];
                for i in 0..dim {
                    for k in 0..dim {
                        let mut z = C64::ZERO;
                        for (j, l) in lam.iter().enumerate() {
                            z += v[i * dim + j].scale(1.0 / l.abs().max(1e-300))
                                * v[k * dim + j].conj();
                        }
                        m[i * dim + k] = z;
                    }
                }
                m
            })
            .collect();
        Self { dim, blocks }
    }
}

impl<T: Storage> LinearFn<Field<T, Coarse>> for BlockMap {
    fn mult(&mut self, out: &mut Field<T, Coarse>, inp: &Field<T, Coarse>) {
        self.apply(out, inp);
    }
}

impl BlockMap {
    /// `out = M inp` site by site.
    pub(crate) fn apply<T: Storage>(&self, out: &mut Field<T, Coarse>, inp: &Field<T, Coarse>) {
        let dim = self.dim;
        let site_len = inp.site_len();
        // A dim × dim block a site and vector.
        crate::meter::add(
            crate::meter::Work::Coarse,
            std::mem::size_of::<T>(),
            (8 * dim * dim * self.blocks.len() * inp.num_vectors()) as f64,
            (self.blocks.len()
                * (2 * dim * dim * 8 + 4 * dim * inp.num_vectors() * std::mem::size_of::<T>()))
                as f64,
        );
        crate::for_sites(out.slab_mut(0), site_len, |x, dst| {
            let m = &self.blocks[x];
            let src = inp.site(0, x);
            for (dst, src) in dst.chunks_exact_mut(2 * dim).zip(src.chunks_exact(2 * dim)) {
                for i in 0..dim {
                    let mut z = C64::ZERO;
                    for k in 0..dim {
                        let v =
                            C64::new(src[2 * k].load().to_f64(), src[2 * k + 1].load().to_f64());
                        z += m[i * dim + k] * v;
                    }
                    dst[2 * i] = T::store(Number::from_f64(z.re));
                    dst[2 * i + 1] = T::store(Number::from_f64(z.im));
                }
            }
        });
    }
}

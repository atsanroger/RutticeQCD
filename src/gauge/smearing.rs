//! Gauge smearing: every link replaced by a smoother one built from its staples, as the links
//! a fermion operator is made of (stout links in HMC) or for gauge observables.

use super::link;
use super::paths::Extended;
use crate::kernel::{ColorMatrix, Cplx, NLinkMatrixReals};
use crate::lattice::for_sites::reduce_sites_mut;
use crate::{for_sites, Field, Gauge, NDim};
use rayon::prelude::*;

/// ρ_μν: the weight of the staples in the μν plane in the new U_μ (ρ_μμ is used by APE only).
pub(crate) type Weights = [[f64; NDim]; NDim];

/// The same weight in every plane.
pub fn uniform(rho: f64) -> Weights {
    [[rho; NDim]; NDim]
}

/// The weight in the spatial planes only: the time links stay as they are and the spatial
/// links take spatial staples only (to smear the links a smeared source is built from).
pub fn spatial(rho: f64) -> Weights {
    core::array::from_fn(|mu| {
        core::array::from_fn(|nu| {
            if mu < NDim - 1 && nu < NDim - 1 {
                rho
            } else {
                0.0
            }
        })
    })
}

/// One step of gauge smearing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Smear {
    Stout(Stout),
    Ape(Ape),
}

/// Stout smearing with weights ρ_μν.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stout {
    pub rho: Weights,
}

/// APE smearing with weights ρ_μν, projected back to SU(3) by maximizing the trace.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ape {
    pub rho: Weights,
    /// The projection stops when 1 − ⟨Re tr ΔG⟩/3 over all sites, ΔG the change of a sweep
    /// over the subgroups, is below this ...
    pub tolerance: f64,
    /// ... and fails after this many sweeps.
    pub max_iterations: usize,
}

/// Gauge smearing: `steps` times the same step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaugeSmearing {
    pub smear: Smear,
    pub steps: usize,
}

impl GaugeSmearing {
    /// The smeared fields after each step, the last the one to use. Empty for no steps.
    pub fn levels(&self, u: &Field<f64, Gauge>) -> Vec<Field<f64, Gauge>> {
        let mut levels: Vec<Field<f64, Gauge>> = Vec::with_capacity(self.steps);
        for _ in 0..self.steps {
            let next = self.smear.apply(levels.last().unwrap_or(u));
            levels.push(next);
        }
        levels
    }

    /// The smeared field.
    pub fn apply(&self, u: &Field<f64, Gauge>) -> Field<f64, Gauge> {
        self.levels(u).pop().unwrap_or_else(|| copy(u))
    }

    /// The chain rule through all the steps: given Σ' with dS = Re tr Σ' δV for the smeared
    /// links V (one matrix per link), the Σ of the links `u` (`levels` = `self.levels(u)`).
    /// Stout smearing only.
    pub fn chain(
        &self,
        sigma: Field<f64, Gauge>,
        u: &Field<f64, Gauge>,
        levels: &[Field<f64, Gauge>],
    ) -> Field<f64, Gauge> {
        let Smear::Stout(stout) = self.smear else {
            panic!("only stout smearing is differentiable");
        };
        let mut sigma = sigma;
        for k in (0..self.steps).rev() {
            let below = if k == 0 { u } else { &levels[k - 1] };
            sigma = stout.chain(&sigma, below);
        }
        sigma
    }
}

impl Smear {
    pub fn apply(&self, u: &Field<f64, Gauge>) -> Field<f64, Gauge> {
        match self {
            Smear::Stout(s) => s.apply(u),
            Smear::Ape(a) => a.apply(u),
        }
    }
}

fn copy(u: &Field<f64, Gauge>) -> Field<f64, Gauge> {
    let mut v = Field::<f64, Gauge>::gauge(u.lattice());
    v.as_mut_slice().copy_from_slice(u.as_slice());
    v
}

/// C_μ = Σ_(ν≠μ) ρ_μν [U_ν(x) U_μ(x+ν) U_ν(x+μ)† + U_ν(x−ν)† U_μ(x−ν) U_ν(x−ν+μ)], the
/// weighted sum of the staples of every link; with all weights 1, U_μ C_μ† is the sum of the
/// plaquettes through U_μ. Periodic boundary conditions.
pub fn weighted_staples(u: &Field<f64, Gauge>, rho: &Weights) -> Field<f64, Gauge> {
    staples_of(&Extended::new(u, 1), u.lattice(), rho)
}

/// `weighted_staples` from the extended links.
fn staples_of(
    ext: &Extended,
    lat: &std::sync::Arc<crate::Lattice>,
    rho: &Weights,
) -> Field<f64, Gauge> {
    let mut sum = Field::<f64, Gauge>::gauge(lat);
    for mu in 0..NDim {
        for_sites(sum.slab_mut(mu), NLinkMatrixReals, |x, out| {
            let e = ext.at(x);
            let mut c = ColorMatrix::zero();
            for nu in (0..NDim).filter(|nu| *nu != mu) {
                let r = rho[mu][nu];
                if r == 0.0 {
                    continue;
                }
                let upper = ext.walk(e, &[(nu, true), (mu, true), (nu, false)]);
                let lower = ext.walk(e, &[(nu, false), (mu, true), (nu, true)]);
                c = c.add(&upper.add(&lower).scale(r));
            }
            c.write_reals(out);
        });
    }
    sum
}
/// The traceless anti-Hermitian part of a matrix, (M − M†)/2 − tr(M − M†)/(2 N_c).
pub(crate) fn traceless_antihermitian(m: &ColorMatrix<f64>) -> ColorMatrix<f64> {
    let mut a = m.sub(&m.adj()).scale(0.5);
    let shift = a.trace().im / 3.0;
    for c in 0..3 {
        a.0[c][c] = Cplx::new(0.0, a.0[c][c].im - shift);
    }
    a
}

/// The matrices of exp(iQ) for one link: iQ, (iQ)², the coefficients f_j of
/// exp(iQ) = f0 + f1 Q + f2 Q² (Morningstar–Peardon (29)–(34)) and u, w.
struct StoutExp {
    iq: ColorMatrix<f64>,
    iq2: ColorMatrix<f64>,
    f: [Cplx<f64>; 3],
    u: f64,
    w: f64,
    /// Whether Q is (numerically) zero: then exp(iQ) = 1.
    zero: bool,
}

fn cplx(re: f64, im: f64) -> Cplx<f64> {
    Cplx::new(re, im)
}

fn xi0(w: f64) -> f64 {
    if w == 0.0 {
        1.0
    } else {
        w.sin() / w
    }
}

fn xi1(w: f64) -> f64 {
    if w < 0.25 {
        let w2 = w * w;
        let (c0, c1, c2, c3, c4) = (
            -1.0 / 3.0,
            1.0 / 30.0,
            -1.0 / 840.0,
            1.0 / 45360.0,
            -1.0 / 3991680.0,
        );
        c0 + w2 * (c1 + w2 * (c2 + w2 * (c3 + w2 * c4)))
    } else {
        (w * w.cos() - w.sin()) / (w * w * w)
    }
}

/// a 1 + b Q + c Q², with Q = −i iQ and Q² = −(iQ)².
fn poly(
    a: Cplx<f64>,
    b: Cplx<f64>,
    c: Cplx<f64>,
    iq: &ColorMatrix<f64>,
    iq2: &ColorMatrix<f64>,
) -> ColorMatrix<f64> {
    ColorMatrix(core::array::from_fn(|i| {
        core::array::from_fn(|j| {
            let one = if i == j { a } else { Cplx::new(0.0, 0.0) };
            let q = iq.0[i][j];
            // Q = −i iQ: (re, im) → (im, −re).
            one + b * cplx(q.im, -q.re) - c * iq2.0[i][j]
        })
    }))
}

fn trace(m: &ColorMatrix<f64>) -> Cplx<f64> {
    m.trace()
}

impl StoutExp {
    /// For the link `u` with weighted staple sum `c`.
    fn new(c: &ColorMatrix<f64>, u: &ColorMatrix<f64>) -> Self {
        let iq = traceless_antihermitian(&c.mul(&u.adj()));
        let iq2 = iq.mul(&iq);
        let iq3 = iq.mul(&iq2);
        let norm: f64 = iq.0.iter().flatten().map(|z| z.norm_sqr()).sum();
        if norm <= 1e-10 {
            let z = Cplx::new(0.0, 0.0);
            return Self {
                iq,
                iq2,
                f: [z; 3],
                u: 0.0,
                w: 0.0,
                zero: true,
            };
        }
        let c0 = -trace(&iq3).im / 3.0;
        let c1 = -0.5 * trace(&iq2).re;
        let c13r = (c1 / 3.0).sqrt();
        let c0max = 2.0 * c13r * c13r * c13r;
        let theta = (c0 / c0max).acos();
        let u = c13r * (theta / 3.0).cos();
        let w = c1.sqrt() * (theta / 3.0).sin();
        let (u2, w2) = (u * u, w * w);
        let (cos_w, cos_u, sin_u) = (w.cos(), u.cos(), u.sin());
        let x0 = xi0(w);
        let emiu = cplx(cos_u, -sin_u);
        let e2iu = cplx(cos_u * cos_u - sin_u * sin_u, 2.0 * sin_u * cos_u);
        let h0 = e2iu * cplx(u2 - w2, 0.0)
            + emiu * cplx(8.0 * u2 * cos_w, 2.0 * u * (3.0 * u2 + w2) * x0);
        let h1 = cplx(2.0 * u, 0.0) * e2iu - emiu * cplx(2.0 * u * cos_w, -(3.0 * u2 - w2) * x0);
        let h2 = e2iu - emiu * cplx(cos_w, 3.0 * u * x0);
        let fden = 1.0 / (9.0 * u2 - w2);
        Self {
            iq,
            iq2,
            f: [h0.scale(fden), h1.scale(fden), h2.scale(fden)],
            u,
            w,
            zero: false,
        }
    }

    fn exp(&self) -> ColorMatrix<f64> {
        if self.zero {
            return ColorMatrix::identity();
        }
        poly(self.f[0], self.f[1], self.f[2], &self.iq, &self.iq2)
    }

    /// iΛ of Morningstar–Peardon (73) for Σ' at this link (`u` the link): the traceless
    /// anti-Hermitian part of i Γ, Γ = tr(Σ'U B1) Q + tr(Σ'U B2) Q² + f1 UΣ' + f2 (Q UΣ' + UΣ' Q).
    fn lambda(&self, sigma: &ColorMatrix<f64>, u: &ColorMatrix<f64>) -> ColorMatrix<f64> {
        if self.zero {
            return ColorMatrix::zero();
        }
        let (u_, w) = (self.u, self.w);
        let [f0, f1, f2] = self.f;
        let x0 = xi0(w);
        let x1 = xi1(w);
        let (u2, w2) = (u_ * u_, w * w);
        let cos_w = w.cos();
        let emiu = cplx(u_.cos(), -u_.sin());
        let e2iu = cplx((2.0 * u_).cos(), (2.0 * u_).sin());
        let r01 = cplx(2.0 * u_, 2.0 * (u2 - w2)) * e2iu
            + emiu
                * cplx(
                    16.0 * u_ * cos_w + 2.0 * u_ * (3.0 * u2 + w2) * x0,
                    -8.0 * u2 * cos_w + 2.0 * (9.0 * u2 + w2) * x0,
                );
        let r11 = cplx(2.0, 4.0 * u_) * e2iu
            + emiu
                * cplx(
                    -2.0 * cos_w + (3.0 * u2 - w2) * x0,
                    2.0 * u_ * cos_w + 6.0 * u_ * x0,
                );
        let r21 = cplx(0.0, 2.0) * e2iu + emiu * cplx(-3.0 * u_ * x0, cos_w - 3.0 * x0);
        let r02 = cplx(-2.0, 0.0) * e2iu
            + emiu * cplx(-8.0 * u2 * x0, 2.0 * u_ * (cos_w + x0 + 3.0 * u2 * x1));
        let r12 = emiu * cplx(2.0 * u_ * x0, -cos_w - x0 + 3.0 * u2 * x1);
        let r22 = emiu * cplx(x0, -3.0 * u_ * x1);
        let fden = 1.0 / (2.0 * (9.0 * u2 - w2) * (9.0 * u2 - w2));
        let k1 = cplx(2.0 * u_, 0.0);
        let k2 = cplx(3.0 * u2 - w2, 0.0);
        let k3 = cplx(30.0 * u2 + 2.0 * w2, 0.0);
        let b10 = (k1 * r01 + k2 * r02 - k3 * f0).scale(fden);
        let b11 = (k1 * r11 + k2 * r12 - k3 * f1).scale(fden);
        let b12 = (k1 * r21 + k2 * r22 - k3 * f2).scale(fden);
        let k4 = cplx(3.0 * u_, 0.0);
        let k5 = cplx(24.0 * u_, 0.0);
        let b20 = (r01 - k4 * r02 - k5 * f0).scale(fden);
        let b21 = (r11 - k4 * r12 - k5 * f1).scale(fden);
        let b22 = (r21 - k4 * r22 - k5 * f2).scale(fden);
        let (iq, iq2) = (&self.iq, &self.iq2);
        let b1 = poly(b10, b11, b12, iq, iq2);
        let b2 = poly(b20, b21, b22, iq, iq2);
        let us = u.mul(sigma);
        let tr1 = trace(&us.mul(&b1));
        let tr2 = trace(&us.mul(&b2));
        let iqus = iq.mul(&us);
        let iusq = us.mul(iq);
        let gamma = ColorMatrix(core::array::from_fn(|i| {
            core::array::from_fn(|j| {
                let q = iq.0[i][j];
                let a = iqus.0[i][j];
                let b = iusq.0[i][j];
                let qt = tr1 * cplx(q.im, -q.re) - tr2 * iq2.0[i][j]
                    + f1 * us.0[i][j]
                    + f2 * cplx(a.im, -a.re)
                    + f2 * cplx(b.im, -b.re);
                // i Γ.
                cplx(-qt.im, qt.re)
            })
        }));
        traceless_antihermitian(&gamma)
    }
}

impl Stout {
    pub fn uniform(rho: f64) -> Self {
        Self { rho: uniform(rho) }
    }

    pub fn apply(&self, u: &Field<f64, Gauge>) -> Field<f64, Gauge> {
        super::count::stout_step(u.num_sites(), &self.rho);
        let c = weighted_staples(u, &self.rho);
        let mut v = Field::<f64, Gauge>::gauge(u.lattice());
        for mu in 0..NDim {
            for_sites(v.slab_mut(mu), NLinkMatrixReals, |x, out| {
                let ux = link(u, mu, x);
                StoutExp::new(&link(&c, mu, x), &ux)
                    .exp()
                    .mul(&ux)
                    .write_reals(out);
            });
        }
        v
    }

    /// One step of the chain rule (Morningstar–Peardon (75)): from Σ' of the smeared links
    /// V = exp(iQ) U (dS = Re tr Σ' δV) to Σ of the links `u`.
    pub fn chain(
        &self,
        sigma_prime: &Field<f64, Gauge>,
        u: &Field<f64, Gauge>,
    ) -> Field<f64, Gauge> {
        let lat = u.lattice();
        super::count::stout_chain(u.num_sites(), &self.rho);
        let eu = Extended::new(u, 1);
        let c = staples_of(&eu, lat, &self.rho);
        // Σ' exp(iQ) + C† iΛ, and iΘ = iΛ U.
        let mut sigma = Field::<f64, Gauge>::gauge(lat);
        let mut itheta = Field::<f64, Gauge>::gauge(lat);
        for mu in 0..NDim {
            let s = sigma.slab_mut(mu);
            let t = itheta.slab_mut(mu);
            s.as_chunks_mut::<NLinkMatrixReals>()
                .0
                .par_iter_mut()
                .zip(t.as_chunks_mut::<NLinkMatrixReals>().0.par_iter_mut())
                .enumerate()
                .for_each(|(x, (s, t))| {
                    let (cx, ux, sx) = (link(&c, mu, x), link(u, mu, x), link(sigma_prime, mu, x));
                    let e = StoutExp::new(&cx, &ux);
                    let lambda = e.lambda(&sx, &ux);
                    lambda.mul(&ux).write_reals(t);
                    sx.mul(&e.exp()).add(&cx.adj().mul(&lambda)).write_reals(s);
                });
        }
        // The terms from the links whose staples contain U_μ(x).
        let et = Extended::new(&itheta, 1);
        for mu in 0..NDim {
            for_sites(sigma.slab_mut(mu), NLinkMatrixReals, |x, out| {
                let mut acc = ColorMatrix::from_reals(out);
                let e = eu.at(x);
                for nu in (0..NDim).filter(|nu| *nu != mu) {
                    let r = self.rho[mu][nu];
                    if r == 0.0 {
                        continue;
                    }
                    let (xm, xn, y) = (eu.up(e, mu), eu.up(e, nu), eu.down(e, nu));
                    let ym = eu.up(y, mu);
                    let vnu_xm = eu.link(nu, xm);
                    let vmu_xn_d = eu.link(mu, xn).adj();
                    let vnu_d = eu.link(nu, e).adj();
                    let vnu_ym_d = eu.link(nu, ym).adj();
                    let (vmu_y_d, vnu_y) = (eu.link(mu, y).adj(), eu.link(nu, y));
                    let each = vnu_xm
                        .mul(&vmu_xn_d)
                        .mul(&et.link(nu, e).adj())
                        .add(&vnu_ym_d.mul(&et.link(mu, y).adj()).mul(&vnu_y))
                        .add(&vnu_ym_d.mul(&vmu_y_d).mul(&et.link(nu, y)))
                        .add(&et.link(nu, ym).adj().mul(&vmu_y_d).mul(&vnu_y))
                        .add(&et.link(nu, xm).mul(&vmu_xn_d).mul(&vnu_d))
                        .add(&vnu_xm.mul(&et.link(mu, xn).adj()).mul(&vnu_d));
                    acc = acc.add(&each.scale(r));
                }
                acc.write_reals(out);
            });
        }
        sigma
    }
}
impl Ape {
    pub fn uniform(rho: f64, tolerance: f64, max_iterations: usize) -> Self {
        Self {
            rho: uniform(rho),
            tolerance,
            max_iterations,
        }
    }

    pub fn apply(&self, u: &Field<f64, Gauge>) -> Field<f64, Gauge> {
        let lat = u.lattice();
        super::count::ape_step(u.num_sites(), &self.rho);
        let c = weighted_staples(u, &self.rho);
        let mut v = Field::<f64, Gauge>::gauge(lat);
        for mu in 0..NDim {
            let keep = 1.0 - self.rho[mu][mu];
            let a: Vec<ColorMatrix<f64>> = (0..u.num_sites())
                .map(|x| link(&c, mu, x).add(&link(u, mu, x).scale(keep)))
                .collect();
            let g = self.max_trace(a, lat);
            for_sites(v.slab_mut(mu), NLinkMatrixReals, |x, out| {
                g[x].adj().write_reals(out)
            });
        }
        v
    }

    /// G maximizing Re tr(A G) site by site, by sweeps over the three SU(2) subgroups until
    /// the sweep changes G by less than the tolerance on average over all processes.
    fn max_trace(&self, a: Vec<ColorMatrix<f64>>, lat: &crate::Lattice) -> Vec<ColorMatrix<f64>> {
        let mut ag: Vec<_> = a
            .into_iter()
            .map(|a| (a, ColorMatrix::identity()))
            .collect();
        let total = (3 * lat.num_global_sites()) as f64;
        for _ in 0..self.max_iterations {
            super::count::ape_sweep(lat.num_sites());
            let mut sum = [sweep(&mut ag)];
            lat.comm.sum(&mut sum);
            if 1.0 - sum[0] / total < self.tolerance {
                return ag.into_iter().map(|(_, g)| g).collect();
            }
        }
        panic!(
            "APE smearing: the SU(3) projection did not converge in {} sweeps",
            self.max_iterations
        );
    }
}

/// One sweep over the three SU(2) subgroups at every site of (A, G): A ← A v and G ← G v for
/// each subgroup's v. Returns Σ Re tr ΔG over the sites, ΔG the product of the three v,
/// summed in a fixed order so that the number of sweeps does not depend on the threads.
fn sweep(ag: &mut [(ColorMatrix<f64>, ColorMatrix<f64>)]) -> f64 {
    let sums = reduce_sites_mut(ag, 1, 1, |_, site, acc| {
        let (ax, gx) = &mut site[0];
        let mut delta = ColorMatrix::identity();
        for i1 in 0..3 {
            let i2 = (i1 + 1) % 3;
            let v = su2_max(ax, i1, i2);
            *ax = ax.mul(&v);
            *gx = gx.mul(&v);
            delta = delta.mul(&v);
        }
        acc[0] += delta.trace().re;
    });
    sums[0]
}

/// The SU(2) matrix in rows and columns i1, i2 that maximizes Re tr(A v).
fn su2_max(a: &ColorMatrix<f64>, i1: usize, i2: usize) -> ColorMatrix<f64> {
    let (j1, j2, k1, k2) = (a.0[i1][i1], a.0[i2][i2], a.0[i1][i2], a.0[i2][i1]);
    let lam = j1.norm_sqr() + 2.0 * j1.re * j2.re + k1.norm_sqr() - 2.0 * j1.im * j2.im
        + k2.norm_sqr()
        - 2.0 * k1.re * k2.re
        + j2.norm_sqr()
        + 2.0 * k1.im * k2.im;
    let lam = 1.0 / lam.sqrt();
    let mut v = ColorMatrix::identity();
    v.0[i1][i1] = cplx((j1.re + j2.re) * lam, (-j1.im + j2.im) * lam);
    v.0[i1][i2] = cplx((k2.re - k1.re) * lam, (-k2.im - k1.im) * lam);
    v.0[i2][i1] = cplx((k1.re - k2.re) * lam, (-k1.im - k2.im) * lam);
    v.0[i2][i2] = cplx((j1.re + j2.re) * lam, (j1.im - j2.im) * lam);
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gauge::{plaquette, random_gauge};
    use crate::{assemble, local_part, Boundary, Lattice, LocalComm, Stencil};

    fn is_su3(m: &ColorMatrix<f64>) -> bool {
        let d = m.mul(&m.adj()).sub(&ColorMatrix::identity());
        let det = {
            let a = &m.0;
            a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
                - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
                + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
        };
        d.0.iter().flatten().all(|z| z.norm_sqr() < 1e-24)
            && (det - cplx(1.0, 0.0)).norm_sqr() < 1e-24
    }

    /// exp(iQ) from the Cayley–Hamilton coefficients is the series.
    #[test]
    fn stout_exponential_is_the_series() {
        let lat = Lattice::single_node([2, 2, 2, 2]);
        let u = random_gauge(&lat, 3);
        let c = weighted_staples(&u, &uniform(0.13));
        let (cx, ux) = (link(&c, 2, 5), link(&u, 2, 5));
        let e = StoutExp::new(&cx, &ux);
        let mut series = ColorMatrix::identity();
        let mut term = ColorMatrix::identity();
        for k in 1..30 {
            term = e.iq.mul(&term).scale(1.0 / k as f64);
            series = series.add(&term);
        }
        let d = e.exp().sub(&series);
        assert!(d.0.iter().flatten().all(|z| z.norm_sqr() < 1e-26));
    }

    /// Smeared links are in SU(3) and smoother: the plaquette goes up.
    #[test]
    fn smeared_links_are_su3_and_smoother() {
        let lat = Lattice::single_node([4, 4, 4, 4]);
        let u = random_gauge(&lat, 7);
        // Close to the identity, so that the plaquette is that of a rough but ordered field.
        let mut w = Field::<f64, Gauge>::gauge(&lat);
        for mu in 0..NDim {
            for_sites(w.slab_mut(mu), NLinkMatrixReals, |x, out| {
                let m = link(&u, mu, x);
                let a = traceless_antihermitian(&m).scale(0.3);
                let mut e = ColorMatrix::identity();
                let mut t = ColorMatrix::identity();
                for k in 1..20 {
                    t = a.mul(&t).scale(1.0 / k as f64);
                    e = e.add(&t);
                }
                e.write_reals(out);
            });
        }
        let st = Stencil::nearest(&lat, [Boundary::Periodic; NDim]);
        let p0 = plaquette(&w, &st);
        for smear in [
            Smear::Stout(Stout::uniform(0.1)),
            Smear::Ape(Ape::uniform(0.1, 1e-14, 100)),
        ] {
            let v = GaugeSmearing { smear, steps: 2 }.apply(&w);
            for mu in 0..NDim {
                for x in 0..v.num_sites() {
                    assert!(is_su3(&link(&v, mu, x)), "{smear:?}");
                }
            }
            let p = plaquette(&v, &st);
            assert!(p > p0 + 0.01, "{smear:?}: {p0} → {p}");
        }
        // Spatial weights leave the time links alone.
        let v = Stout { rho: spatial(0.1) }.apply(&w);
        assert_eq!(v.slab(NDim - 1), w.slab(NDim - 1));
    }

    /// The sum that stops APE's projection, and so the number of sweeps, does not depend on
    /// the number of threads.
    #[test]
    fn ape_sweep_sum_does_not_depend_on_threads() {
        let lat = Lattice::single_node([4, 4, 8, 8]);
        let u = random_gauge(&lat, 5);
        let c = weighted_staples(&u, &uniform(0.3));
        let start: Vec<_> = (0..u.num_sites())
            .map(|x| {
                let a = link(&c, 1, x).add(&link(&u, 1, x).scale(0.7));
                (a, ColorMatrix::identity())
            })
            .collect();
        let sums = [1, 2, 3, 8].map(|threads| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| sweep(&mut start.clone()).to_bits())
        });
        assert!(sums.iter().all(|s| *s == sums[0]), "{sums:?}");
    }

    /// Smearing and its chain rule give the same links on several processes as on one.
    #[test]
    fn smearing_is_the_same_on_several_processes() {
        let global = [4, 4, 4, 8];
        let whole = random_gauge(&Lattice::single_node(global), 9);
        let sigma = random_gauge(whole.lattice(), 4);
        let stout = GaugeSmearing {
            smear: Smear::Stout(Stout::uniform(0.12)),
            steps: 2,
        };
        let ape = GaugeSmearing {
            smear: Smear::Ape(Ape::uniform(0.3, 1e-14, 100)),
            steps: 1,
        };
        let levels = stout.levels(&whole);
        let expect = [
            copy(levels.last().unwrap()),
            stout.chain(copy(&sigma), &whole, &levels),
            ape.apply(&whole),
        ];
        for grid in [[2, 1, 1, 1], [1, 2, 2, 2], [2, 2, 1, 4]] {
            let parts = LocalComm::run(global, grid, |lat| {
                let u = local_part(&whole, &lat);
                let lv = stout.levels(&u);
                [
                    copy(lv.last().unwrap()),
                    stout.chain(local_part(&sigma, &lat), &u, &lv),
                    ape.apply(&u),
                ]
            });
            for (k, want) in expect.iter().enumerate() {
                let pieces: Vec<Field<f64, Gauge>> = parts.iter().map(|p| copy(&p[k])).collect();
                let got = assemble(whole.lattice(), &pieces);
                let d = got
                    .as_slice()
                    .iter()
                    .zip(want.as_slice())
                    .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
                assert!(d < 1e-13, "grid {grid:?}, quantity {k}: {d}");
            }
        }
    }
}

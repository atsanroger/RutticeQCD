//! The fifth dimension, local to a four-dimensional site: Neff's Q, the hop Y, and the
//! site-local part C and its exact inverse.

use super::*;

use crate::kernel::{project, sink_spinor, Cplx, HalfSpinor, Sign};

/// The flops of the fifth-dimension arithmetic, as this code does it, per spinor (24 reals):
/// `sub_scaled` is 2 a real, `add` 1. The device does the same matrices as dense Ls × Ls
/// products (96 Ls a spinor), so the two count differently, each what it computes.
pub(super) mod flops {
    const AXPY: f64 = 48.0;
    const ADD: f64 = 24.0;
    /// k (1 ± γ5) φ: φ ∓ γ5 φ, then times k.
    const PROJECT: f64 = 2.0 * AXPY;
    /// (Y φ)_s: two projected neighbors added (`fifth_hop`).
    const Y: f64 = 2.0 * PROJECT + ADD;

    /// Neff's Q on the spinors of a vector, a mean per spinor: a scaling inside, a scaling and
    /// a γ5 term at the two walls (`neff_q`).
    pub(in crate::fermion::mdwf) fn q(ls: usize) -> f64 {
        let ls = ls as f64;
        (AXPY * (ls - 2.0) + 2.0 * 2.0 * AXPY) / ls
    }

    /// The factor B = a + y Y, with Neff's Q on its three inputs when `with_q` (`Fifth::apply`).
    pub(in crate::fermion::mdwf) fn factor(ls: usize, y: bool, with_q: bool) -> f64 {
        term(y) + if with_q { 3.0 * q(ls) } else { 0.0 }
    }

    /// One term `a x + y Y x` of `combine`, or the factor B without Q.
    pub(in crate::fermion::mdwf) fn term(y: bool) -> f64 {
        AXPY + if y { Y + AXPY } else { 0.0 }
    }

    /// C⁻¹ (`site_inv_in_place`), per spinor: the two projections 24, for each chirality a step of
    /// the recursion 36 (at the first row the step for x_0) and the step for x 24, and the sum of
    /// the two chiralities 48.
    pub(in crate::fermion::mdwf) const SITE_INV: f64 = 24.0 + 2.0 * (36.0 + 24.0) + 48.0;
}

/// Counts fifth-dimension work (`meter`): `sites` sites with `spinors` spinors each, `flops` and
/// `moved` spinors read or written for every spinor.
pub(super) fn count_fifth<T: Storage>(sites: usize, spinors: usize, flops: f64, moved: f64) {
    let n = (sites * spinors) as f64;
    let size = std::mem::size_of::<T>();
    crate::meter::add(
        crate::meter::Work::Fine,
        size,
        n * flops,
        n * moved * NColorSpinorReals as f64 * size as f64,
    );
}

impl<T: Storage, G: GammaRepre, L: MdwfLayout<T>> Mdwf<T, G, L> {
    /// `out = Γ5 inp`, Γ5 = γ5 R (R reverses the fifth dimension), on the sites `inp` has.
    pub fn mult_gamma5_on<S: Sites>(
        &self,
        out: &mut Field<T, Spinor, S, L>,
        inp: &Field<T, Spinor, S, L>,
    ) {
        self.combine(out, &[(inp, 1.0, 0.0)], Combine::GAMMA5, self.params.mass);
    }

    /// `out = Q inp`, or `Q⁻¹ inp` with `inverse`: Q_0 = P- + α P+, Q_s = α inside,
    /// Q_(Ls-1) = P+ + α P-. Q is Hermitian. The solution of D x = b is x = Q x^(α) for
    /// D^(α) x^(α) = b.
    pub fn mult_q<S: Sites>(
        &self,
        out: &mut Field<T, Spinor, S, L>,
        inp: &Field<T, Spinor, S, L>,
        inverse: bool,
    ) {
        assert!(inp.ls() == self.params.ls && out.same_shape(inp));
        let (ls, sp) = (self.params.ls, NColorSpinorReals * L::LANES);
        let alpha = if inverse {
            1.0 / self.alpha
        } else {
            self.alpha
        };
        count_fifth::<T>(out.num_sites(), out.copies(), flops::q(ls), 2.0);
        let site_len = out.block_len();
        for_sites(out.slab_mut(0), site_len, |x, o| {
            for (v, o) in o.chunks_exact_mut(ls * sp).enumerate() {
                let from = &block(inp, x)[v * ls * sp..(v + 1) * ls * sp];
                for (s_5th, (out_reals, in_reals)) in o
                    .chunks_exact_mut(sp)
                    .zip(from.chunks_exact(sp))
                    .enumerate()
                {
                    let q = neff_q::<L::Num, G>(alpha, s_5th, ls, &L::load(in_reals));
                    L::store(&q, out_reals);
                }
            }
        });
    }

    /// Q at α = `alpha` (`neff_q`) on the spinors of one site, `ls` per vector, in place: for a
    /// result in the cache, in the pass that made it.
    #[inline(always)]
    pub(super) fn q_in_place(alpha: f64, site: &mut [T], ls: usize) {
        let sp = NColorSpinorReals * L::LANES;
        for v in site.chunks_exact_mut(ls * sp) {
            for (s_5th, reals) in v.chunks_exact_mut(sp).enumerate() {
                let q = neff_q::<L::Num, G>(alpha, s_5th, ls, &L::load(reals));
                L::store(&q, reals);
            }
        }
    }

    pub(super) fn has_alpha(&self) -> bool {
        self.alpha != 1.0
    }

    /// `(Y φ)_s`, or `(Y† φ)_s`, at mass `mass`, from the `ls` spinors φ_k = `phi(k)` of
    /// one site (loaded where they are needed: a site's spinors stay in the cache).
    #[inline(always)]
    fn fifth(
        phi: impl Fn(usize) -> SiteSpinor<L::Num>,
        ls: usize,
        s_5th: usize,
        dagger: bool,
        mass: f64,
    ) -> SiteSpinor<L::Num> {
        let (above, below) = (phi((s_5th + 1) % ls), phi((s_5th + ls - 1) % ls));
        fifth_hop::<L::Num, G>(s_5th, ls, dagger, mass, &above, &below)
    }

    /// `out_s = Σ_k a_k x_k,s + Σ_k y_k (Y x_k)_s` for the spinors of every site and vector: each
    /// `(field, a, y)` of `terms` contributes its spinor times `a` and its hop in the fifth
    /// dimension (Y, or Y† with `how.y_dagger`) times `y`; with `how.then_gamma5` Γ5 of the sum.
    pub(super) fn combine<S: Sites>(
        &self,
        out: &mut Field<T, Spinor, S, L>,
        terms: &[Term<'_, T, S, L>],
        how: Combine,
        mass: f64,
    ) {
        let Combine {
            y_dagger: dagger,
            then_gamma5: reflect,
        } = how;
        let (ls, sp) = (self.params.ls, NColorSpinorReals * L::LANES);
        let number = <L::Num as Number>::from_f64;
        let per_spinor: f64 = terms.iter().map(|(_, _, y)| flops::term(*y != 0.0)).sum();
        count_fifth::<T>(
            out.num_sites(),
            out.copies(),
            per_spinor,
            terms.len() as f64 + 1.0,
        );
        let site_len = out.block_len();
        let load = |from: &[T], s_5th: usize| L::load(&from[s_5th * sp..(s_5th + 1) * sp]);
        for_sites(out.slab_mut(0), site_len, |x, o| {
            // One vector at a time: its `ls` spinors are next to each other. The spinors are
            // loaded where they are used (up to three times, from the cache), with no
            // buffer of a site's spinors to fill.
            for (v, o) in o.chunks_exact_mut(ls * sp).enumerate() {
                for (s_5th_out, reals) in o.chunks_exact_mut(sp).enumerate() {
                    let s_5th = if reflect {
                        ls - 1 - s_5th_out
                    } else {
                        s_5th_out
                    };
                    let mut result = SiteSpinor::<L::Num>::zero();
                    for (field, a, y) in terms {
                        let from = &block(field, x)[v * ls * sp..(v + 1) * ls * sp];
                        result = result.sub_scaled(number(-*a), &load(from, s_5th));
                        if *y != 0.0 {
                            let hop = Self::fifth(|k| load(from, k), ls, s_5th, dagger, mass);
                            result = result.sub_scaled(number(-*y), &hop);
                        }
                    }
                    if reflect {
                        L::store(&G::GAMMA5.apply(&result), reals);
                    } else {
                        L::store(&result, reals);
                    }
                }
            }
        });
    }
}

/// How `combine` makes its sum: the hop in the fifth dimension Y or Y†, and Γ5 = γ5 R (R
/// reverses the fifth dimension) applied to the sum or not.
#[derive(Clone, Copy)]
pub(super) struct Combine {
    pub(super) y_dagger: bool,
    pub(super) then_gamma5: bool,
}

impl Combine {
    /// Y, no Γ5.
    pub(super) const PLAIN: Self = Self {
        y_dagger: false,
        then_gamma5: false,
    };
    /// Y†, no Γ5.
    pub(super) const Y_DAGGER: Self = Self {
        y_dagger: true,
        then_gamma5: false,
    };
    /// Γ5 of the sum.
    pub(super) const GAMMA5: Self = Self {
        y_dagger: false,
        then_gamma5: true,
    };
}

/// The constants of the substitution along s for C⁻¹, C = d+ + d- Y, at one mass. On one chirality
/// C joins row i, counted in the direction of the substitution, to row i − 1 only, and row 0 to
/// the last row through the mass. With h_i = (1 ± γ5) r_i = 2 P± r_i the solution of C x = r is
///
///   p_0 = 0,    p_i = (P± r_i + d- p_(i-1)) / d+ = from_row h_i + q p_(i-1),
///   d+ x_0 + m d- (p_last + q^(Ls-1) x_0) = P± r_0,
///   x_0 = first_from_row h_0 + first_from_last p_last,    x_i = p_i + q^i x_0,    q = d- / d+.
pub(super) struct Substitution<N> {
    from_row: N,
    q: N,
    first_from_row: N,
    first_from_last: N,
    /// q^i for the rows i.
    powers: Vec<N>,
}

/// `a x + b y`.
#[inline(always)]
fn combined<N: Number>(a: N, x: &HalfSpinor<N>, b: N, y: &HalfSpinor<N>) -> HalfSpinor<N> {
    HalfSpinor(core::array::from_fn(|k| {
        core::array::from_fn(|c| x.0[k][c].scale(a) + y.0[k][c].scale(b))
    }))
}

/// `p + b y`.
#[inline(always)]
fn plus_scaled<N: Number>(p: &HalfSpinor<N>, b: N, y: &HalfSpinor<N>) -> HalfSpinor<N> {
    HalfSpinor(core::array::from_fn(|k| {
        core::array::from_fn(|c| p.0[k][c] + y.0[k][c].scale(b))
    }))
}

impl<T: Storage, G: GammaRepre, L: MdwfLayout<T>> Mdwf<T, G, L> {
    pub(super) fn substitution(&self, mass: f64) -> Substitution<L::Num> {
        self.substitution_of(mass, self.site_coefficients())
    }

    /// `substitution` for the site part d+ + d- Y with the coefficients given.
    fn substitution_of(&self, mass: f64, (d_plus, d_minus): (f64, f64)) -> Substitution<L::Num> {
        let number = <L::Num as Number>::from_f64;
        let q = d_minus / d_plus;
        let mut powers = vec![1.0; self.params.ls];
        for i in 1..powers.len() {
            powers[i] = powers[i - 1] * q;
        }
        let corner = 1.0 / (d_plus + mass * d_minus * powers[self.params.ls - 1]);
        Substitution {
            from_row: number(0.5 / d_plus),
            q: number(q),
            first_from_row: number(0.5 * corner),
            first_from_last: number(-mass * d_minus * corner),
            powers: powers.into_iter().map(number).collect(),
        }
    }

    /// `out = fifth inp` on every site, in a pass of its own.
    pub(super) fn apply_factor<S: Sites>(
        fifth: &Fifth,
        out: &mut Field<T, Spinor, S, L>,
        inp: &Field<T, Spinor, S, L>,
    ) {
        let (ls, sp) = (fifth.ls, NColorSpinorReals * L::LANES);
        assert!(inp.ls() == ls && out.same_shape(inp));
        let per_spinor = flops::factor(ls, fifth.y != 0.0, fifth.neff_alpha != 1.0);
        count_fifth::<T>(out.num_sites(), out.copies(), per_spinor, 2.0);
        let site_len = out.block_len();
        for_sites(out.slab_mut(0), site_len, |x, o| {
            let vectors = o.chunks_exact_mut(ls * sp);
            for (o, v) in vectors.zip(block(inp, x).chunks_exact(ls * sp)) {
                let at = |s_5th: usize| L::load(&v[s_5th * sp..(s_5th + 1) * sp]);
                for (s_5th, reals) in o.chunks_exact_mut(sp).enumerate() {
                    let (below, above) = (at((s_5th + ls - 1) % ls), at((s_5th + 1) % ls));
                    let result = fifth.apply::<L::Num, G>(s_5th, &below, &at(s_5th), &above);
                    L::store(&result, reals);
                }
            }
        });
    }

    /// `fifth` on the spinors of one site, `ls` per vector, in place: for the result of a
    /// sweep of the Wilson kernel while it is in the cache. A spinor is read before it is
    /// overwritten; the first and the last of a vector are kept for the wrap-around.
    #[inline(always)]
    pub(super) fn factor_in_place(fifth: &Fifth, site: &mut [T]) {
        let (ls, sp) = (fifth.ls, NColorSpinorReals * L::LANES);
        let at = |v: &[T], s_5th: usize| L::load(&v[s_5th * sp..(s_5th + 1) * sp]);
        for v in site.chunks_exact_mut(ls * sp) {
            let (first, mut below) = (at(v, 0), at(v, ls - 1));
            for s_5th in 0..ls {
                let here = at(v, s_5th);
                let above = if s_5th + 1 < ls {
                    at(v, s_5th + 1)
                } else {
                    first
                };
                let result = fifth.apply::<L::Num, G>(s_5th, &below, &here, &above);
                L::store(&result, &mut v[s_5th * sp..(s_5th + 1) * sp]);
                below = here;
            }
        }
    }

    /// C⁻¹ (C†⁻¹ with `dagger`) of the plain operator on the `ls` spinors of one vector at
    /// one site, in place: for a result that is in the cache, in the pass that made it.
    ///
    /// The substitution runs up the fifth dimension on one chirality and down on the other. Three
    /// sweeps do both, the half spinors of the two chiralities kept where the spinors were:
    /// up with the recursion of the first, down with its x and the recursion of the second, up
    /// with the x of the second.
    #[inline(always)]
    pub(super) fn site_inv_in_place(
        k: &Substitution<L::Num>,
        v: &mut [T],
        ls: usize,
        dagger: bool,
    ) {
        let sp = NColorSpinorReals * L::LANES;
        let (up, down) = if dagger {
            (Sign::Minus, Sign::Plus)
        } else {
            (Sign::Plus, Sign::Minus)
        };
        let load = |v: &[T], s_5th: usize| L::load(&v[s_5th * sp..(s_5th + 1) * sp]);
        let store_halves = |v: &mut [T], s_5th: usize, u: &HalfSpinor<_>, d: &HalfSpinor<_>| {
            let both = SiteSpinor([u.0[0], u.0[1], d.0[0], d.0[1]]);
            L::store(&both, &mut v[s_5th * sp..(s_5th + 1) * sp]);
        };
        let load_halves = |v: &[T], s_5th: usize| {
            let [u0, u1, d0, d1] = load(v, s_5th).0;
            (HalfSpinor([u0, u1]), HalfSpinor([d0, d1]))
        };
        let zero = HalfSpinor([[Cplx::<L::Num>::ZERO; NColor]; 2]);

        let mut p = zero;
        let mut row_0 = zero;
        for s_5th in 0..ls {
            let r = load(v, s_5th);
            let h = project(&G::GAMMA5, up, &r);
            if s_5th == 0 {
                row_0 = h;
            } else {
                p = combined(k.from_row, &h, k.q, &p);
            }
            store_halves(v, s_5th, &p, &project(&G::GAMMA5, down, &r));
        }
        let first_up = combined(k.first_from_row, &row_0, k.first_from_last, &p);

        p = zero;
        for s_5th in (0..ls).rev() {
            let (p_up, h) = load_halves(v, s_5th);
            if s_5th == ls - 1 {
                row_0 = h;
            } else {
                p = combined(k.from_row, &h, k.q, &p);
            }
            let x_up = plus_scaled(&p_up, k.powers[s_5th], &first_up);
            store_halves(v, s_5th, &x_up, &p);
        }
        let first_down = combined(k.first_from_row, &row_0, k.first_from_last, &p);

        for s_5th in 0..ls {
            let (x_up, p_down) = load_halves(v, s_5th);
            let x_down = plus_scaled(&p_down, k.powers[ls - 1 - s_5th], &first_down);
            let mut x = SiteSpinor::zero();
            sink_spinor(&mut x, &x_up, &G::GAMMA5, up);
            sink_spinor(&mut x, &x_down, &G::GAMMA5, down);
            L::store(&x, &mut v[s_5th * sp..(s_5th + 1) * sp]);
        }
    }

    /// The coefficients (d+, d-) of the site-local part C = d+ + d- Y.
    fn site_coefficients(&self) -> (f64, f64) {
        let height = 4.0 - self.params.m5;
        (1.0 + self.params.b * height, 1.0 - self.params.c * height)
    }

    /// `out = C inp`, or `C† inp`: the part of D (at mass `mass`) that stays within a
    /// four-dimensional site. The fields may be on the whole lattice or on one parity.
    pub fn mult_site<S: Sites>(
        &self,
        out: &mut Field<T, Spinor, S, L>,
        inp: &Field<T, Spinor, S, L>,
        mass: f64,
        dagger: bool,
    ) {
        assert!(inp.ls() == self.params.ls && out.same_shape(inp));
        let (d_plus, d_minus) = self.site_coefficients();
        if !self.has_alpha() {
            self.combine(
                out,
                &[(inp, d_plus, d_minus)],
                Combine {
                    y_dagger: dagger,
                    then_gamma5: false,
                },
                mass,
            );
            return;
        }
        // C^(α) = C Q and (C Q)† = Q C†.
        let mut t = inp.zeros_like();
        if dagger {
            self.combine(&mut t, &[(inp, d_plus, d_minus)], Combine::Y_DAGGER, mass);
            self.mult_q(out, &t, false);
        } else {
            self.mult_q(&mut t, inp, false);
            self.combine(out, &[(&t, d_plus, d_minus)], Combine::PLAIN, mass);
        }
    }

    /// `out = C^-1 inp`, or `C†^-1 inp`, exactly.
    pub fn mult_site_inv<S: Sites>(
        &self,
        out: &mut Field<T, Spinor, S, L>,
        inp: &Field<T, Spinor, S, L>,
        mass: f64,
        dagger: bool,
    ) {
        assert!(inp.ls() == self.params.ls && out.same_shape(inp));
        // (C Q)⁻¹ = Q⁻¹ C⁻¹ and (Q C†)⁻¹ = C†⁻¹ Q⁻¹, Q⁻¹ in the same pass.
        let a = 1.0 / self.alpha;
        let q = if dagger { (a, 1.0) } else { (1.0, a) };
        self.site_inv_plain(out, inp, mass, dagger, q, self.site_coefficients());
    }

    /// `out = B5 inp`, or `B5⁻¹ inp`, B5 = b − cY at the mass of this operator
    /// (`MdwfParams::b5_site`), on the sites `inp` has. On a split basis D B5⁻¹ is the operator
    /// the quark factor coarsens, and P_q holds B5 s for the lifts s.
    pub(crate) fn mult_b5<S: Sites>(
        &self,
        out: &mut Field<T, Spinor, S, L>,
        inp: &Field<T, Spinor, S, L>,
        inverse: bool,
    ) {
        assert!(inp.ls() == self.params.ls && out.same_shape(inp));
        let (b5, mass) = ((self.params.b, -self.params.c), self.params.mass);
        match inverse {
            false => self.combine(out, &[(inp, b5.0, b5.1)], Combine::PLAIN, mass),
            true => self.site_inv_plain(out, inp, mass, false, (1.0, 1.0), b5),
        }
    }

    /// C⁻¹ or C†⁻¹ of the plain operator (α = 1), between Q at α = `alpha_in` on its input and Q at
    /// α = `alpha_out` on its output (`neff_q`; 1 for none); C = d+ + d- Y with `coefficients` = (d+, d-).
    fn site_inv_plain<S: Sites>(
        &self,
        out: &mut Field<T, Spinor, S, L>,
        inp: &Field<T, Spinor, S, L>,
        mass: f64,
        dagger: bool,
        (alpha_in, alpha_out): (f64, f64),
        coefficients: (f64, f64),
    ) {
        let (ls, sp) = (self.params.ls, NColorSpinorReals * L::LANES);
        let constants = self.substitution_of(mass, coefficients);
        let mut per_spinor = flops::SITE_INV;
        for alpha in [alpha_in, alpha_out] {
            if alpha != 1.0 {
                per_spinor += flops::q(ls);
            }
        }
        count_fifth::<T>(out.num_sites(), out.copies(), per_spinor, 2.0);
        let site_len = out.block_len();
        for_sites(out.slab_mut(0), site_len, |x, o| {
            o.copy_from_slice(block(inp, x));
            if alpha_in != 1.0 {
                Self::q_in_place(alpha_in, o, ls);
            }
            for v in o.chunks_exact_mut(ls * sp) {
                Self::site_inv_in_place(&constants, v, ls, dagger);
            }
            if alpha_out != 1.0 {
                Self::q_in_place(alpha_out, o, ls);
            }
        });
    }
}

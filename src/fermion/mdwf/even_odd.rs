//! The even-odd blocks of D and the even-odd Pauli-Villars preconditioned operator Ã.

use super::*;

use crate::fermion::{schur_factor, EoForm, Then};

type HalfSpinorField<T, L = Aos> = Field<T, Spinor, Half, L>;
/// b′_e and |b|² of a right-hand side (`PvEvenOdd::keep_true_residual`).
type KeptRhs<T, L> = (HalfSpinorField<T, L>, Vec<f64>);

/// The Pauli-Villars preconditioned operator on the even sites, in the form `form`, of a quark
/// operator and a Pauli-Villars operator (normally the same at mass 1), each with its own α
/// (`Mdwf::set_alpha`; 1 for the plain operator).
pub struct PvEvenOdd<'a, T: Storage, G: GammaRepre = Dirac, L: MdwfLayout<T> = Aos> {
    op: &'a Mdwf<T, G, L>,
    pv: &'a Mdwf<T, G, L>,
    form: EoForm,
    work: MdwfHalfWork<T, L>,
    work_pv: MdwfHalfWork<T, L>,
    odd: [HalfSpinorField<T, L>; 2],
    even: [HalfSpinorField<T, L>; 2],
    /// b′_e and |b|² of the last `right_hand_side`, kept when the solvers are to stop on
    /// |D x − b|²/|b|² (`keep_true_residual`), as `PvRatio` does on any backend.
    kept: Option<Option<KeptRhs<T, L>>>,
}

impl<'a, T: Storage, G: GammaRepre, L: MdwfLayout<T>> PvEvenOdd<'a, T, G, L> {
    /// `like`: a field on the even sites, for the shape of the intermediate fields.
    pub fn new(
        op: &'a Mdwf<T, G, L>,
        pv: &'a Mdwf<T, G, L>,
        form: EoForm,
        like: &HalfSpinorField<T, L>,
    ) -> Self {
        assert_eq!(op.params.ls, pv.params.ls, "the two operators differ in Ls");
        let mut odd = like.zeros_like();
        odd.set_parity(Parity::Odd);
        let mut even = like.zeros_like();
        even.set_parity(Parity::Even);
        Self {
            op,
            pv,
            form,
            work: op.even_odd_work(),
            work_pv: pv.even_odd_work(),
            odd: [odd.zeros_like(), odd],
            even: [even.zeros_like(), even],
            kept: None,
        }
    }

    /// Keep b′_e of every `right_hand_side` (one field on the even sites more), so that the
    /// solvers can stop on |D x − b|²/|b|² (`LinearFn::true_residual`).
    pub fn keep_true_residual(&mut self) {
        self.kept = Some(None);
    }

    fn fit_all(&mut self, like: &HalfSpinorField<T, L>) {
        for f in self.odd.iter_mut().chain(self.even.iter_mut()) {
            fit(f, like);
        }
    }

    /// The Schur factor of the quark operator (`pv` false) or of the Pauli-Villars one in
    /// the form of this operator, or its adjoint.
    fn factor(
        &mut self,
        out: &mut HalfSpinorField<T, L>,
        inp: &HalfSpinorField<T, L>,
        pv: bool,
        dagger: Dagger,
    ) {
        let (op, work) = if pv {
            (self.pv, &mut self.work_pv)
        } else {
            (self.op, &mut self.work)
        };
        schur_factor(
            op,
            work,
            self.form,
            (&mut self.odd, &mut self.even[0]),
            out,
            inp,
            dagger,
        );
    }

    /// The right-hand side of `Ã y = rhs` for `D x = b`: with b′_e = b_e − D_eo C_o⁻¹ b_o
    /// (which does not depend on α), `(S_PV C_PV,e⁻¹)† b′_e` for the right form and
    /// `(C_PV,e⁻¹ S_PV)† C_e⁻¹ b′_e` for the left one.
    pub fn right_hand_side(
        &mut self,
        rhs: &mut HalfSpinorField<T, L>,
        b: &Field<T, Spinor, Lexical, L>,
    ) {
        let index = self.op.even_odd_index().expect("an even-odd decomposition");
        let mut b_e = rhs.zeros_like();
        b_e.set_parity(Parity::Even);
        let mut b_o = rhs.zeros_like();
        b_o.set_parity(Parity::Odd);
        extract_parity(&mut b_e, b, index, Parity::Even);
        extract_parity(&mut b_o, b, index, Parity::Odd);
        self.fit_all(&b_e);
        let mut t_o = b_o.zeros_like();
        self.op
            .diag_inv(&mut self.work, &mut t_o, &b_o, Parity::Odd, Dagger::No);
        let mut t_e = b_e.zeros_like();
        self.op
            .hop(&mut self.work, &mut t_e, &t_o, Parity::Even, Dagger::No);
        let minus = vec![C64::new(-1.0, 0.0); b_e.num_vectors()];
        t_e.aypx(&minus, &b_e);
        if let Some(kept) = self.kept.as_mut() {
            let nv = b_e.num_vectors();
            let (mut n_e, mut n_o) = (vec![0.0; nv], vec![0.0; nv]);
            b_e.norm_sqr(&mut n_e);
            b_o.norm_sqr(&mut n_o);
            let mut b_prime = t_e.zeros_like();
            b_prime.copy_from(&t_e);
            *kept = Some((b_prime, n_e.iter().zip(&n_o).map(|(e, o)| e + o).collect()));
        }
        if self.form == EoForm::Left {
            self.op
                .diag_inv(&mut self.work, &mut b_e, &t_e, Parity::Even, Dagger::No);
            t_e = b_e;
        }
        self.factor(rhs, &t_e, true, Dagger::Yes);
    }

    /// The solution x of `D x = b` from the solution y of `Ã y = rhs`: x_e^(α) = C_e⁻¹ y
    /// (right form) or y (left form), x_o^(α) = C_o⁻¹ (b_o − D_oe x_e^(α)), x = Q x^(α).
    pub fn solution(
        &mut self,
        x: &mut Field<T, Spinor, Lexical, L>,
        y: &HalfSpinorField<T, L>,
        b: &Field<T, Spinor, Lexical, L>,
    ) {
        let index = self.op.even_odd_index().expect("an even-odd decomposition");
        let x_e = match self.form {
            EoForm::Right => {
                let mut x_e = y.zeros_like();
                self.op
                    .diag_inv(&mut self.work, &mut x_e, y, Parity::Even, Dagger::No);
                x_e
            }
            EoForm::Left => {
                let mut x_e = y.zeros_like();
                x_e.copy_from(y);
                x_e
            }
        };
        let mut b_o = y.zeros_like();
        b_o.set_parity(Parity::Odd);
        extract_parity(&mut b_o, b, index, Parity::Odd);
        let mut t_o = b_o.zeros_like();
        self.op
            .hop(&mut self.work, &mut t_o, &x_e, Parity::Odd, Dagger::No);
        let minus = vec![C64::new(-1.0, 0.0); y.num_vectors()];
        t_o.aypx(&minus, &b_o);
        let mut x_o = b_o;
        self.op
            .diag_inv(&mut self.work, &mut x_o, &t_o, Parity::Odd, Dagger::No);
        let mut x_alpha = x.zeros_like();
        insert_parity(&mut x_alpha, &x_e, index);
        insert_parity(&mut x_alpha, &x_o, index);
        self.op.mult_q(x, &x_alpha, false);
    }
}

impl<T: Storage, G: GammaRepre, L: MdwfLayout<T>> Mdwf<T, G, L> {
    /// The factor in the fifth dimension that goes with the hop: B = (4 − M5)(b − c Y), on
    /// the input of the Wilson kernel for D_pq = M_pq B, on its output for
    /// (D†)_pq = B† M†_pq; with `neff_alpha` ≠ 1 B Q on the input (Q of Neff's α).
    fn hop_factor(&self, dagger: Dagger, neff_alpha: f64) -> Fifth {
        let MdwfParams {
            ls, m5, b, c, mass, ..
        } = self.params;
        let height = 4.0 - m5;
        Fifth {
            ls,
            a: height * b,
            y: -height * c,
            mass,
            dagger: dagger == Dagger::Yes,
            neff_alpha,
        }
    }

    /// Neff's α of Q on the input and on the output of a block of D^(α) = D Q for `hop_plain`: the hop is
    /// M B Q, its adjoint Q B† M†; after C^(α)⁻¹ (`site_inv`) Q⁻¹ C⁻¹ M B Q and C†⁻¹ B† M†.
    fn neff_alphas_around(&self, dagger: Dagger, site_inv: bool) -> (f64, f64) {
        match (dagger, site_inv) {
            (Dagger::No, false) => (self.alpha, 1.0),
            (Dagger::No, true) => (self.alpha, 1.0 / self.alpha),
            (Dagger::Yes, false) => (1.0, self.alpha),
            (Dagger::Yes, true) => (1.0, 1.0),
        }
    }

    /// `out = D_pq inp` (or `(D†)_pq inp`) of the plain operator (α = 1), then `then` on each site
    /// of it while the sweep has it in the cache: `out = [from −] Q' [C⁻¹] D_pq Q inp`, Q at
    /// α = `alpha_in` and Q' at α = `alpha_out` (`neff_q`, 1 for none; Q on the input only
    /// without `dagger`).
    ///
    /// Without `dagger` a first pass makes B Q inp. The eight neighbor terms of the sweep then read
    /// it, where each would have to make it again from three spinors.
    #[allow(clippy::too_many_arguments)]
    fn hop_plain(
        &self,
        work: &mut MdwfHalfWork<T, L>,
        out: &mut HalfSpinorField<T, L>,
        inp: &HalfSpinorField<T, L>,
        to: Parity,
        dagger: Dagger,
        then: Then<'_, HalfSpinorField<T, L>>,
        (alpha_in, alpha_out): (f64, f64),
    ) {
        assert_eq!(inp.ls(), self.params.ls, "the field has another Ls");
        if let Some(from) = then.from {
            assert!(from.parity() == to && from.same_shape(out));
        }
        let (ls, sp) = (self.params.ls, NColorSpinorReals * L::LANES);
        let constants = self.substitution(self.params.mass);
        let adjoint = dagger == Dagger::Yes;
        assert!(
            !adjoint || alpha_in == 1.0,
            "Q on the input of the adjoint hop"
        );
        let fifth = self.hop_factor(dagger, alpha_in);
        let after = |x: usize, o: &mut [T]| {
            if adjoint {
                Self::factor_in_place(&fifth, o);
            }
            if then.site_inv {
                for v in o.chunks_exact_mut(ls * sp) {
                    Self::site_inv_in_place(&constants, v, ls, adjoint);
                }
            }
            if alpha_out != 1.0 {
                Self::q_in_place(alpha_out, o, ls);
            }
            if let Some(from) = then.from {
                for (o, f) in o.iter_mut().zip(block(from, x)) {
                    *o = T::store(f.load() - o.load());
                }
            }
        };
        // The hop alone leaves nothing to do after the kernel of M, which may then write its
        // result past the cache.
        let after: After<'_, T> =
            if adjoint || then.site_inv || alpha_out != 1.0 || then.from.is_some() {
                Some(&after)
            } else {
                None
            };
        // The fifth dimension in the sweep, which counts the hops and the fields: B† on the result
        // (`apply_factor` counts B), C⁻¹, Q and the subtraction, `from` read as well.
        let mut per_spinor = 0.0;
        if adjoint {
            per_spinor += super::site::flops::factor(ls, fifth.y != 0.0, false);
        }
        if then.site_inv {
            per_spinor += super::site::flops::site_inv_in_place(ls);
        }
        if alpha_out != 1.0 {
            per_spinor += super::site::flops::q(ls);
        }
        let read_from = then.from.is_some();
        if read_from {
            per_spinor += NColorSpinorReals as f64;
        }
        super::site::count_fifth::<T>(
            out.num_sites(),
            out.copies(),
            per_spinor,
            f64::from(u8::from(read_from)),
        );
        let MdwfHalfWork { wilson, factored } = work;
        let inp = if adjoint {
            inp
        } else {
            let made = factored.get_or_insert_with(|| inp.zeros_like());
            fit(made, inp);
            made.set_parity(inp.parity());
            Self::apply_factor(&fifth, made, inp);
            &*made
        };
        L::hop_after(&self.wilson, wilson, out, inp, to, dagger, after);
    }
}

impl<T: Storage, G: GammaRepre, L: MdwfLayout<T>> PvEvenOdd<'_, T, G, L> {
    /// `out = second(first(inp))`, the factors given as (Pauli-Villars?, dagger), through
    /// `even[1]`.
    fn product(
        &mut self,
        out: &mut HalfSpinorField<T, L>,
        inp: &HalfSpinorField<T, L>,
        first: (bool, Dagger),
        second: (bool, Dagger),
    ) {
        assert!(first.0 != second.0, "one factor of each operator");
        self.fit_all(inp);
        let [e0, e1] = &mut self.even;
        let (op1, op2, w1, w2) = if first.0 {
            (self.pv, self.op, &mut self.work_pv, &mut self.work)
        } else {
            (self.op, self.pv, &mut self.work, &mut self.work_pv)
        };
        schur_factor(op1, w1, self.form, (&mut self.odd, e0), e1, inp, first.1);
        schur_factor(op2, w2, self.form, (&mut self.odd, e0), out, e1, second.1);
    }
}

impl<T: Storage, G: GammaRepre, L: MdwfLayout<T>> LinearFn<HalfSpinorField<T, L>>
    for PvEvenOdd<'_, T, G, L>
{
    /// `out = Ã inp`: the quark factor, then the adjoint of the Pauli-Villars one.
    fn mult(&mut self, out: &mut HalfSpinorField<T, L>, inp: &HalfSpinorField<T, L>) {
        self.product(out, inp, (false, Dagger::No), (true, Dagger::Yes));
    }

    fn has_true_residual(&self) -> bool {
        self.kept.is_some()
    }

    /// |D x − b|²/|b|² for the x of `solution(y)`, as `PvRatio::true_residual`: x_o makes the
    /// odd rows exact, so it is the even residual Ŝ x_e − b′_e, with Ŝ x_e the right Schur
    /// factor of y (right form, x_e = C_e⁻¹ y) or C_e times the left one (left form, x_e = y).
    fn true_residual(&mut self, y: &HalfSpinorField<T, L>) -> Option<Vec<f64>> {
        let nv = y.num_vectors();
        match self.kept.as_ref()? {
            Some((b_prime, _)) if b_prime.num_vectors() == nv => {}
            _ => return None,
        }
        self.fit_all(y);
        let [e0, e1] = &mut self.even;
        schur_factor(
            self.op,
            &mut self.work,
            self.form,
            (&mut self.odd, &mut *e0),
            e1,
            y,
            Dagger::No,
        );
        if self.form == EoForm::Left {
            self.op
                .diag(&mut self.work, e0, e1, Parity::Even, Dagger::No);
            std::mem::swap(e0, e1);
        }
        let (b_prime, b_norm) = self.kept.as_ref()?.as_ref()?;
        e1.axpy(&vec![C64::new(-1.0, 0.0); nv], b_prime);
        let mut rr = vec![0.0; nv];
        e1.norm_sqr(&mut rr);
        Some(
            rr.iter()
                .zip(b_norm)
                .map(|(r, b)| r / b.max(f64::MIN_POSITIVE))
                .collect(),
        )
    }
}

impl<T: Storage, G: GammaRepre, L: MdwfLayout<T>> LinearOp<HalfSpinorField<T, L>>
    for PvEvenOdd<'_, T, G, L>
{
    /// `out = Ã† inp`.
    fn mult_dag(&mut self, out: &mut HalfSpinorField<T, L>, inp: &HalfSpinorField<T, L>) {
        self.product(out, inp, (true, Dagger::No), (false, Dagger::Yes));
    }
}

/// Scratch space of the even-odd blocks of `Mdwf`: that of the Wilson kernel and one field.
pub struct MdwfHalfWork<T: Storage, L: Layout = Aos> {
    wilson: WilsonWork<T>,
    /// B Q of the input of a hop, made when it is first needed.
    factored: Option<HalfSpinorField<T, L>>,
}

impl<T: Storage, G: GammaRepre, L: MdwfLayout<T>> Mdwf<T, G, L> {
    /// The even-odd numbering this operator uses, if the lattice allows one.
    pub fn even_odd_index(&self) -> Option<&Arc<EvenOddIndex>> {
        L::even_odd_index(&self.wilson)
    }
}

/// The even-odd blocks of D, in four dimensions: all `ls` spinors of a site have the
/// parity of the site. With `B = b - c Y` and the hops `M_pq` of the Wilson kernel,
///
///   D = [[C, (4 - M5) M_eo B], [(4 - M5) M_oe B, C]],
impl<T: Storage, G: GammaRepre, L: MdwfLayout<T>> EvenOdd<Field<T, Spinor, Half, L>>
    for Mdwf<T, G, L>
{
    type Work = MdwfHalfWork<T, L>;

    fn even_odd_work(&self) -> MdwfHalfWork<T, L> {
        MdwfHalfWork {
            wilson: L::work_of(&self.wilson),
            factored: None,
        }
    }

    fn hop(
        &self,
        work: &mut MdwfHalfWork<T, L>,
        out: &mut Field<T, Spinor, Half, L>,
        inp: &Field<T, Spinor, Half, L>,
        to: Parity,
        dagger: Dagger,
    ) {
        let alphas = self.neff_alphas_around(dagger, false);
        self.hop_plain(work, out, inp, to, dagger, Then::NOTHING, alphas);
    }

    fn diag(
        &self,
        _work: &mut MdwfHalfWork<T, L>,
        out: &mut Field<T, Spinor, Half, L>,
        inp: &Field<T, Spinor, Half, L>,
        parity: Parity,
        dagger: Dagger,
    ) {
        assert!(inp.parity() == parity && out.parity() == parity);
        self.mult_site(out, inp, self.params.mass, dagger == Dagger::Yes);
    }

    /// The hop, and C⁻¹, Neff's Q and the subtraction on its result while the sweep has it in the
    /// cache.
    fn hop_then(
        &self,
        work: &mut MdwfHalfWork<T, L>,
        out: &mut Field<T, Spinor, Half, L>,
        inp: &Field<T, Spinor, Half, L>,
        to: Parity,
        dagger: Dagger,
        then: Then<'_, Field<T, Spinor, Half, L>>,
        _scratch: &mut Field<T, Spinor, Half, L>,
    ) {
        let alphas = self.neff_alphas_around(dagger, then.site_inv);
        self.hop_plain(work, out, inp, to, dagger, then, alphas);
    }

    /// The Q of the first hop and the Q⁻¹ of the second cancel: `inp − Q⁻¹ C⁻¹ M B C⁻¹ M B Q inp`
    /// (with the adjoint hops no Q is left at all).
    fn inverse_hops_twice(
        &self,
        work: &mut MdwfHalfWork<T, L>,
        (_o1, o2, _e): (
            &mut Field<T, Spinor, Half, L>,
            &mut Field<T, Spinor, Half, L>,
            &mut Field<T, Spinor, Half, L>,
        ),
        out: &mut Field<T, Spinor, Half, L>,
        inp: &Field<T, Spinor, Half, L>,
        dagger: Dagger,
    ) {
        let (first, second) = match dagger {
            Dagger::No => ((self.alpha, 1.0), (1.0, 1.0 / self.alpha)),
            Dagger::Yes => ((1.0, 1.0), (1.0, 1.0)),
        };
        let inverse = Then {
            site_inv: true,
            from: Some(inp),
        };
        self.hop_plain(work, o2, inp, Parity::Odd, dagger, Then::INVERSE, first);
        self.hop_plain(work, out, o2, Parity::Even, dagger, inverse, second);
    }

    fn diag_inv(
        &self,
        _work: &mut MdwfHalfWork<T, L>,
        out: &mut Field<T, Spinor, Half, L>,
        inp: &Field<T, Spinor, Half, L>,
        parity: Parity,
        dagger: Dagger,
    ) {
        assert!(inp.parity() == parity && out.parity() == parity);
        self.mult_site_inv(out, inp, self.params.mass, dagger == Dagger::Yes);
    }
}

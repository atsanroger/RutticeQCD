//! Linear maps and how to combine them.

use crate::field::vector::{Vector, C64};

/// Takes a vector, gives a vector. Operators, preconditioners, smoothers and solvers bound
/// to an operator are all this.
///
/// A map used as the operator of a solver must take sets of any number of vectors: the solvers go
/// on with fewer once some have converged.
pub trait LinearFn<V: Vector> {
    /// `out = A inp`.
    fn mult(&mut self, out: &mut V, inp: &V);

    /// `out = A inp` and `dot_j = <inp_j | out_j>`. A fused kernel may do both in one sweep.
    fn mult_dot(&mut self, out: &mut V, inp: &V, dot: &mut [C64]) {
        self.mult(out, inp);
        inp.dot(out, dot);
    }

    /// `out_j = b_j + a_j (A inp)_j`.
    fn mult_xpay(&mut self, out: &mut V, inp: &V, a: &[C64], b: &V) {
        self.mult(out, inp);
        out.aypx(a, b);
    }

    /// No application follows for a while: the operator may give its work fields back.
    fn idle(&mut self) {}

    /// Whether `true_residual` gives the residual of the system the solve is for.
    fn has_true_residual(&self) -> bool {
        false
    }

    /// |D ψ − η|²/|η|² of every vector for the solution ψ that the solution `x` of this
    /// operator's system stands for, where this operator is a transform of D ψ = η (the even-odd
    /// and preconditioned systems); `None` if it does not know D or η.
    fn true_residual(&mut self, _x: &V) -> Option<Vec<f64>> {
        None
    }

    /// A solver on this operator is at step `iteration` with |r|²/|b|² of the vectors it still
    /// works on. For the log (`Watched`); an operator does nothing with it.
    fn solver_step(&mut self, _iteration: usize, _relative: &[f64]) {}
}

/// The operator `a` for a solver whose steps go to `step` (`LinearFn::solver_step`).
pub(crate) struct Watched<'a, A: ?Sized, F> {
    pub a: &'a mut A,
    pub step: F,
}

impl<V: Vector, A: LinearFn<V> + ?Sized, F: FnMut(usize, &[f64])> LinearFn<V>
    for Watched<'_, A, F>
{
    fn mult(&mut self, out: &mut V, inp: &V) {
        self.a.mult(out, inp);
    }
    fn mult_dot(&mut self, out: &mut V, inp: &V, dot: &mut [C64]) {
        self.a.mult_dot(out, inp, dot);
    }
    fn mult_xpay(&mut self, out: &mut V, inp: &V, a: &[C64], b: &V) {
        self.a.mult_xpay(out, inp, a, b);
    }
    fn has_true_residual(&self) -> bool {
        self.a.has_true_residual()
    }
    fn true_residual(&mut self, x: &V) -> Option<Vec<f64>> {
        self.a.true_residual(x)
    }
    fn solver_step(&mut self, iteration: usize, relative: &[f64]) {
        (self.step)(iteration, relative);
    }
}

impl<V: Vector, A: LinearOp<V> + ?Sized, F: FnMut(usize, &[f64])> LinearOp<V>
    for Watched<'_, A, F>
{
    fn mult_dag(&mut self, out: &mut V, inp: &V) {
        self.a.mult_dag(out, inp);
    }
}

/// Make a temporary hold as many vectors as `like` does. Its content is lost when it has
/// to change.
pub fn fit<V: Vector>(tmp: &mut V, like: &V) {
    if tmp.num_vectors() != like.num_vectors() {
        *tmp = tmp.zeros_with(like.num_vectors());
    }
}

/// A set of vectors as the basis of a subspace: it can be changed for another basis.
pub trait Subspace: Vector {
    /// `x_j ← Σ_i x_i c[i n + j]` for the n vectors of the set, c row-major.
    fn rotate(&mut self, c: &[C64]);

    /// `⟨self_i, y_j⟩` for all i, j, row-major (the vectors of `self` the rows). By default one
    /// pair of vectors at a time, each taken out of its set (`select`): a set that can do
    /// better reads every vector once.
    fn gram(&self, y: &Self) -> Vec<C64> {
        let (nx, ny) = (self.num_vectors(), y.num_vectors());
        let mut g = vec![C64::new(0.0, 0.0); nx * ny];
        let mut d = [C64::new(0.0, 0.0)];
        for j in 0..ny {
            let yj = y.select(&[j]);
            for i in 0..nx {
                self.select(&[i]).dot(&yj, &mut d);
                g[i * ny + j] = d[0];
            }
        }
        g
    }
}

/// A linear map that also knows its Hermitian conjugate.
pub trait LinearOp<V: Vector>: LinearFn<V> {
    /// `out = A^† inp`.
    fn mult_dag(&mut self, out: &mut V, inp: &V);
}

/// `A B`. Its conjugate is `B^† A^†`.
pub struct Product<A, B, V> {
    a: A,
    b: B,
    tmp: V,
}

impl<A, B, V: Vector> Product<A, B, V> {
    /// `like` only provides the shape of the intermediate vector.
    pub fn new(a: A, b: B, like: &V) -> Self {
        Self {
            a,
            b,
            tmp: like.zeros_like(),
        }
    }
}

impl<A: LinearFn<V>, B: LinearFn<V>, V: Vector> LinearFn<V> for Product<A, B, V> {
    fn mult(&mut self, out: &mut V, inp: &V) {
        fit(&mut self.tmp, inp);
        self.b.mult(&mut self.tmp, inp);
        self.a.mult(out, &self.tmp);
    }
}

impl<A: LinearOp<V>, B: LinearOp<V>, V: Vector> LinearOp<V> for Product<A, B, V> {
    fn mult_dag(&mut self, out: &mut V, inp: &V) {
        fit(&mut self.tmp, inp);
        self.a.mult_dag(&mut self.tmp, inp);
        self.b.mult_dag(out, &self.tmp);
    }
}

/// `A^†`.
pub struct Adjoint<A>(pub A);

impl<A: LinearOp<V>, V: Vector> LinearFn<V> for Adjoint<A> {
    fn mult(&mut self, out: &mut V, inp: &V) {
        self.0.mult_dag(out, inp);
    }
    fn solver_step(&mut self, iteration: usize, relative: &[f64]) {
        self.0.solver_step(iteration, relative);
    }
}

impl<A: LinearOp<V>, V: Vector> LinearOp<V> for Adjoint<A> {
    fn mult_dag(&mut self, out: &mut V, inp: &V) {
        self.0.mult(out, inp);
    }
}

/// `A^† A`, using one `A` and one intermediate vector. Hermitian by construction.
pub struct Normal<A, V> {
    a: A,
    tmp: V,
}

impl<A, V: Vector> Normal<A, V> {
    /// `like` only provides the shape of the intermediate vector.
    pub fn new(a: A, like: &V) -> Self {
        Self {
            a,
            tmp: like.zeros_like(),
        }
    }
}

impl<A: LinearOp<V>, V: Vector> LinearFn<V> for Normal<A, V> {
    fn mult(&mut self, out: &mut V, inp: &V) {
        fit(&mut self.tmp, inp);
        self.a.mult(&mut self.tmp, inp);
        self.a.mult_dag(out, &self.tmp);
    }

    /// `<p, A† A p>` is `|A p|^2`: one vector to read instead of two, and real and
    /// positive whatever the rounding.
    fn mult_dot(&mut self, out: &mut V, inp: &V, dot: &mut [C64]) {
        fit(&mut self.tmp, inp);
        self.a.mult(&mut self.tmp, inp);
        let mut norm = vec![0.0; dot.len()];
        self.tmp.norm_sqr(&mut norm);
        for (d, n) in dot.iter_mut().zip(norm) {
            *d = C64::new(n, 0.0);
        }
        self.a.mult_dag(out, &self.tmp);
    }
    fn solver_step(&mut self, iteration: usize, relative: &[f64]) {
        self.a.solver_step(iteration, relative);
    }
}

impl<A: LinearOp<V>, V: Vector> LinearOp<V> for Normal<A, V> {
    fn mult_dag(&mut self, out: &mut V, inp: &V) {
        self.mult(out, inp);
    }
}

/// `(A + A^†)/2`, the Hermitian part: its eigenvalues span the real part of the field of values
/// of `A`. One intermediate vector.
pub struct HermitianPart<A, V> {
    a: A,
    tmp: V,
}

impl<A, V: Vector> HermitianPart<A, V> {
    /// `like` only provides the shape of the intermediate vector.
    pub fn new(a: A, like: &V) -> Self {
        Self {
            a,
            tmp: like.zeros_like(),
        }
    }
}

impl<A: LinearOp<V>, V: Vector> LinearFn<V> for HermitianPart<A, V> {
    fn mult(&mut self, out: &mut V, inp: &V) {
        fit(&mut self.tmp, inp);
        self.a.mult(out, inp);
        self.a.mult_dag(&mut self.tmp, inp);
        out.axpy(&vec![C64::new(1.0, 0.0); inp.num_vectors()], &self.tmp);
        out.scale(&vec![0.5; inp.num_vectors()]);
    }
}

impl<A: LinearOp<V>, V: Vector> LinearOp<V> for HermitianPart<A, V> {
    fn mult_dag(&mut self, out: &mut V, inp: &V) {
        self.mult(out, inp);
    }
}

/// A mutable reference to a map is a map, so combinators can borrow instead of own.
impl<A: LinearFn<V> + ?Sized, V: Vector> LinearFn<V> for &mut A {
    fn mult(&mut self, out: &mut V, inp: &V) {
        (**self).mult(out, inp);
    }
    fn mult_dot(&mut self, out: &mut V, inp: &V, dot: &mut [C64]) {
        (**self).mult_dot(out, inp, dot);
    }
    fn mult_xpay(&mut self, out: &mut V, inp: &V, a: &[C64], b: &V) {
        (**self).mult_xpay(out, inp, a, b);
    }
    fn has_true_residual(&self) -> bool {
        (**self).has_true_residual()
    }
    fn true_residual(&mut self, x: &V) -> Option<Vec<f64>> {
        (**self).true_residual(x)
    }
    fn solver_step(&mut self, iteration: usize, relative: &[f64]) {
        (**self).solver_step(iteration, relative);
    }
}

impl<A: LinearOp<V> + ?Sized, V: Vector> LinearOp<V> for Box<A> {
    fn mult_dag(&mut self, out: &mut V, inp: &V) {
        (**self).mult_dag(out, inp);
    }
}

/// So is a boxed one.
impl<A: LinearFn<V> + ?Sized, V: Vector> LinearFn<V> for Box<A> {
    fn mult(&mut self, out: &mut V, inp: &V) {
        (**self).mult(out, inp);
    }
    fn mult_dot(&mut self, out: &mut V, inp: &V, dot: &mut [C64]) {
        (**self).mult_dot(out, inp, dot);
    }
    fn mult_xpay(&mut self, out: &mut V, inp: &V, a: &[C64], b: &V) {
        (**self).mult_xpay(out, inp, a, b);
    }
    fn has_true_residual(&self) -> bool {
        (**self).has_true_residual()
    }
    fn true_residual(&mut self, x: &V) -> Option<Vec<f64>> {
        (**self).true_residual(x)
    }
    fn solver_step(&mut self, iteration: usize, relative: &[f64]) {
        (**self).solver_step(iteration, relative);
    }
}

impl<A: LinearOp<V> + ?Sized, V: Vector> LinearOp<V> for &mut A {
    fn mult_dag(&mut self, out: &mut V, inp: &V) {
        (**self).mult_dag(out, inp);
    }
}

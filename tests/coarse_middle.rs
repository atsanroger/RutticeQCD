//! The coarse matrix M_c = P† J O_M J† P of the even-odd Pauli-Villars multigrid: the cycle
//! with M_c gives the cycle with the factors between the two coarse solves applied on the fine
//! lattice (prolong, O_M, restrict), to rounding, in the right form, the left form and the left
//! form with Neff's α. The outside check is the identity itself: the two orders of the same
//! products (MG note, Eq. corr and Sec. III.A.5).
//! The fine path is `PvEoParams::middle_on_fine`.

use ruttice::fermion::{EoForm, FermionOp, Mdwf, MdwfParams, PvEvenOdd};
use ruttice::gauge::random_gauge;
use ruttice::solver::preconditioner::multigrid::{
    pv_eo_basis_kind, Aggregation, BasisKind, LeastSquaresParams, PvEoCycle, PvEoParams,
};
use ruttice::solver::{largest_magnitude, ChebyshevFilter, Gcr, Solver, Stop};
use ruttice::{
    extract_parity, random_spinor, Aos, Boundary, Field, Gauge, Half, Lattice, LinearFn, Normal,
    Parity, Spinor, Vector, C64,
};
use std::sync::Arc;

type V = Field<f64, Spinor>;

const MOBIUS: MdwfParams = MdwfParams {
    ls: 6,
    m5: 1.4,
    mass: 0.03,
    b: 1.5,
    c: 0.5,
    boundary: [
        Boundary::Periodic,
        Boundary::Periodic,
        Boundary::Periodic,
        Boundary::Antiperiodic,
    ],
};

fn operator(lat: &Arc<Lattice>, params: MdwfParams, u: &Field<f64, Gauge>) -> Mdwf<f64> {
    let mut op = Mdwf::new(lat, params);
    op.set_gauge(u).unwrap();
    op
}

fn random(lat: &Arc<Lattice>, ls: usize, num_vectors: usize, seed: u64) -> V {
    let flat = random_spinor(lat, ls * num_vectors, seed);
    let mut f = V::with_shape(lat, 24, ls, num_vectors, 1);
    f.as_mut_slice().copy_from_slice(flat.as_slice());
    f
}

/// |a − b| / |b|.
fn relative(a: &Field<f64, Spinor, Half>, b: &Field<f64, Spinor, Half>) -> f64 {
    let mut d = a.zeros_like();
    d.copy_from(a);
    d.axpy(&[C64::new(-1.0, 0.0)], b);
    let (mut dn, mut bn) = ([0.0], [0.0]);
    d.norm_sqr(&mut dn);
    b.norm_sqr(&mut bn);
    (dn[0] / bn[0]).sqrt()
}

#[test]
fn coarse_matrix_gives_the_fine_middle_factors() {
    let lat = Lattice::single_node([4, 4, 4, 8]);
    let u = random_gauge(&lat, 161);
    let pv_params = MdwfParams {
        mass: 1.0,
        ..MOBIUS
    };
    let (op, pv) = (operator(&lat, MOBIUS, &u), operator(&lat, pv_params, &u));
    let index = op.even_odd_index().unwrap();
    let even_random = |n: usize, seed: u64| {
        let mut h = Field::<f64, Spinor, Half>::with_shape(&lat, 24, MOBIUS.ls, n, 1);
        h.set_parity(Parity::Even);
        extract_parity(
            &mut h,
            &random(&lat, MOBIUS.ls, n, seed),
            index,
            Parity::Even,
        );
        h
    };
    let like = even_random(1, 1);

    // Four approximate low modes of Ã (not orthonormalized: the basis does that per block).
    let hi = 1.1
        * largest_magnitude(
            &mut PvEvenOdd::new(&op, &pv, EoForm::Right, &like),
            &mut even_random(1, 162),
            50,
        );
    let mut filter = ChebyshevFilter::new(
        Normal::new(PvEvenOdd::new(&op, &pv, EoForm::Right, &like), &like),
        40,
        hi * hi / 100.0,
        hi * hi,
        &like,
    );
    let start = even_random(4, 163);
    let mut y = start.zeros_like();
    filter.mult(&mut y, &start);
    let agg = Aggregation::new(&lat, [2, 2, 2, 2]);
    let mut op_alpha = operator(&lat, MOBIUS, &u);
    op_alpha.set_alpha(0.6);
    let r = even_random(1, 164);
    let stop = Stop::simple(1e-24, 500);
    let params = PvEoParams::default();

    // The shared basis (P†DP, M_c = P† J O_M J† P), then the split one (P_q†D_B P_q with
    // P_q of the B5 s and P_v of the t̂, M_c = P_q† J O_M J† P_v).
    let on_fine = PvEoParams {
        middle_on_fine: true,
        ..params
    };
    for kind in [BasisKind::Shared, BasisKind::Split] {
        let split = kind == BasisKind::Split;
        let basis = pv_eo_basis_kind(&op, &pv, &agg, &y, kind).unwrap();
        for (op_a, form) in [
            (&op, EoForm::Right),
            (&op, EoForm::Left),
            (&op_alpha, EoForm::Left),
        ] {
            let outer = (op_a, &pv, form);
            // The coarse solves in double precision: the two orders differ only in rounding.
            let mut with_mc =
                PvEoCycle::<_, f64, Aos, f64>::with_coarse_storage(&op, &pv, outer, &basis, params)
                    .unwrap();
            let mut fine = PvEoCycle::<_, f64, Aos, f64>::with_coarse_storage(
                &op, &pv, outer, &basis, on_fine,
            )
            .unwrap();
            let (mut e_mc, mut e_fine) = (like.zeros_like(), like.zeros_like());
            with_mc.mult(&mut e_mc, &r);
            fine.mult(&mut e_fine, &r);
            let d64 = relative(&e_mc, &e_fine);

            // The usual single-precision coarse solves: the same outer steps.
            let mut a = PvEvenOdd::new(op_a, &pv, form, &like);
            let mut steps = [0; 2];
            for (k, fine_path) in [false, true].into_iter().enumerate() {
                let p = if fine_path { on_fine } else { params };
                let mut cycle = PvEoCycle::new(&op, &pv, outer, &basis, p).unwrap();
                let mut sol = like.zeros_like();
                steps[k] = Gcr::new(stop, 2)
                    .solve(&mut a, Some(&mut cycle), &mut sol, &r)
                    .unwrap()
                    .iterations;
            }
            eprintln!(
            "split {split}, {form:?}, α {}: one cycle |e_Mc − e_fine|/|e_fine| = {d64:.2e} (coarse in f64); GCR(2) steps with M_c {}, fine {}",
            op_a.alpha(),
            steps[0],
            steps[1]
        );
            assert!(
                d64 < 1e-12,
                "the cycle with M_c differs from the fine path: {d64:e}"
            );
            assert!(steps[0].abs_diff(steps[1]) <= 1);
        }
    }
}

/// The least squares after the quark solve with V the whole coarse space: they then give the best
/// coarse solution whatever the solve before them left, so no solve at all and a tight one end in
/// the same correction. Without them the two differ.
#[test]
fn least_squares_on_the_whole_coarse_space_forget_the_coarse_solve() {
    let lat = Lattice::single_node([4, 4, 4, 4]);
    let u = random_gauge(&lat, 171);
    let pv_params = MdwfParams {
        mass: 1.0,
        ..MOBIUS
    };
    let (op, pv) = (operator(&lat, MOBIUS, &u), operator(&lat, pv_params, &u));
    let mut op_alpha = operator(&lat, MOBIUS, &u);
    op_alpha.set_alpha(0.6);
    let index = op.even_odd_index().unwrap();
    let even_random = |n: usize, seed: u64| {
        let mut h = Field::<f64, Spinor, Half>::with_shape(&lat, 24, MOBIUS.ls, n, 1);
        h.set_parity(Parity::Even);
        let whole = random(&lat, MOBIUS.ls, n, seed);
        extract_parity(&mut h, &whole, index, Parity::Even);
        h
    };
    let agg = Aggregation::new(&lat, [2, 2, 2, 2]);
    let basis = pv_eo_basis_kind(&op, &pv, &agg, &even_random(2, 172), BasisKind::Shared).unwrap();
    let r = even_random(1, 173);
    // More directions than the coarse space has: all of them are taken.
    let least_squares = LeastSquaresParams {
        directions: 1 << 20,
        rounds: 2,
        tolerance_sqr: 1e-12,
        minimum_ratio: 0.0,
        minimum_image: 0.0,
    };
    for (op_a, form) in [
        (&op, EoForm::Right),
        (&op, EoForm::Left),
        (&op_alpha, EoForm::Left),
    ] {
        let corrected = |iterations: usize, least_squares: LeastSquaresParams| {
            let params = PvEoParams {
                coarse_tolerance_sqr: 1e-24,
                coarse_max_iterations: iterations,
                pv_tolerance_sqr: 1e-24,
                least_squares,
                ..PvEoParams::default()
            };
            let mut cycle = PvEoCycle::<_, f64, Aos, f64>::with_coarse_storage(
                &op,
                &pv,
                (op_a, &pv, form),
                &basis,
                params,
            )
            .unwrap();
            let mut e = r.zeros_like();
            cycle.mult(&mut e, &r);
            e
        };
        let without = LeastSquaresParams::default();
        let plain = relative(&corrected(0, without), &corrected(500, without));
        let with = relative(&corrected(0, least_squares), &corrected(500, least_squares));
        eprintln!(
            "{form:?}, α {}: no coarse solve against a tight one {plain:.2e}, with the least squares {with:.2e}",
            op_a.alpha()
        );
        // A coarse space of random vectors is a small part of the cycle, and so is the difference.
        assert!(plain > 1e-6, "the missing solve should show: {plain:e}");
        assert!(
            with < 1e-8 * plain,
            "the least squares depend on the solve: {with:e}"
        );
    }
}

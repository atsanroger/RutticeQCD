//! Places the kernels of the domain-wall solvers on the roofline of the GPU. Every kernel is timed
//! alone on random links, and its Flop and bytes are those of `ruttice::meter`. No profiler and no rights on the machine are needed.
//!
//! The roof of the memory is measured first by y = y + a x on two long vectors. A kernel bound by
//! the memory reaches at most (Flop/B) times that rate, and the last column says how much of it.
//! The bytes are counted without caches. The hops read each spinor for up to eight sites, so
//! they can go over 100%.
//!
//! ```text
//! cargo run --release --features cuda-bridge --example roofline -- [L] [Ls] [N] [SCHEME]
//! ```
//!
//! The lattice is L⁴ (default 24) with Ls (default 8), aggregates of 4⁴ and N test vectors (default
//! 20) of P in half precision. SCHEME is `quda` (default) or `bridge`, whose formulas count the Flop
//! (`Main.flop_scheme`).

#[cfg(feature = "cuda-bridge")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    run()
}

#[cfg(not(feature = "cuda-bridge"))]
fn main() {
    eprintln!("roofline needs the feature cuda-bridge");
}

/// Times `f`, which `wait` lets the device finish, and prints its line: the best of three runs of
/// about 0.2 s. Returned: bytes per second.
#[cfg(feature = "cuda-bridge")]
fn line(name: &str, roof: Option<f64>, f: &mut dyn FnMut(), wait: &dyn Fn()) -> f64 {
    use ruttice::meter::Counts;
    use std::time::Instant;
    let before = Counts::now();
    f();
    let count = Counts::now().since(&before);
    wait();
    let start = Instant::now();
    for _ in 0..5 {
        f();
    }
    wait();
    let reps = (0.2 / (start.elapsed().as_secs_f64() / 5.0))
        .ceil()
        .max(3.0) as usize;
    let mut seconds = f64::INFINITY;
    for _ in 0..3 {
        let start = Instant::now();
        for _ in 0..reps {
            f();
        }
        wait();
        seconds = seconds.min(start.elapsed().as_secs_f64() / reps as f64);
    }
    let (flops, bytes) = (count.total_flops(), count.total_bytes());
    let rate = bytes / seconds;
    println!(
        "{name:<44} {:9.3} {:9.1} {:7.2} {:9.1} {:>7}",
        1e3 * seconds,
        flops / seconds * 1e-9,
        flops / bytes,
        rate * 1e-9,
        roof.map_or("-".to_string(), |r| format!("{:.0}%", 100.0 * rate / r))
    );
    rate
}

#[cfg(feature = "cuda-bridge")]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    use ruttice::backend::cuda_bridge::{
        CudaMdwf, DeviceBasis, DeviceParities, DeviceReal, DeviceSpinor,
    };
    use ruttice::fermion::{Dagger, EvenOdd, FermionOp, MdwfParams, SplitParity, Then, Variant};
    use ruttice::gauge::random_gauge;
    use ruttice::meter::{flop_scheme, set_flop_scheme, FlopScheme};
    use ruttice::solver::preconditioner::multigrid::{random_even, Aggregation};
    use ruttice::{
        random_spinor, Boundary, EvenOddIndex, Field, Gauge, Lattice, NDim, Parity, Spinor, Vector,
        C64,
    };

    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg = |i: usize, d: usize| args.get(i).and_then(|s| s.parse().ok()).unwrap_or(d);
    let (l, ls, n) = (arg(0, 24), arg(1, 8), arg(2, 20));
    set_flop_scheme(match args.get(3).map(String::as_str) {
        Some("bridge") => FlopScheme::Bridge,
        None | Some("quda") => FlopScheme::Quda,
        Some(other) => return Err(format!("SCHEME {other} is not bridge or quda").into()),
    });
    let lat = Lattice::single_node([l; NDim]);
    let u = random_gauge(&lat, 7);
    let params = MdwfParams {
        ls,
        m5: 1.0,
        mass: 0.001,
        b: 1.5,
        c: 0.5,
        boundary: [
            Boundary::Periodic,
            Boundary::Periodic,
            Boundary::Periodic,
            Boundary::Antiperiodic,
        ],
    };
    let flat = random_spinor(&lat, ls, 2);
    let mut psi = Field::<f64, Spinor>::with_shape(&lat, 24, ls, 1, 1);
    psi.as_mut_slice().copy_from_slice(flat.as_slice());

    println!(
        "{l}^4, Ls {ls}, P of {n} test vectors in half precision, aggregates of 4^4, Flop as {}",
        flop_scheme()
    );
    println!(
        "{:<44} {:>9} {:>9} {:>7} {:>9} {:>7}",
        "kernel", "ms", "GFlop/s", "Flop/B", "GB/s", "roof"
    );

    // The linear algebra and the fine operator in the precision T. Returned: the roof.
    fn fine<T: DeviceReal>(
        name: &str,
        params: MdwfParams,
        lat: &std::sync::Arc<Lattice>,
        u: &Field<f64, Gauge>,
        psi: &Field<f64, Spinor>,
        roof: Option<f64>,
    ) -> Result<f64, Box<dyn std::error::Error>> {
        let mut op = CudaMdwf::<T>::new(lat, params)?;
        op.set_gauge(u)?;
        let x = DeviceSpinor::<T>::from_host(psi)?;
        let mut y = x.zeros_like();
        let small = DeviceSpinor::<T>::from_host(&Field::<f64, Spinor>::with_shape(
            &Lattice::single_node([4; NDim]),
            24,
            1,
            1,
            1,
        ))?;
        let wait = || small.norm_sqr(&mut [0.0]);
        let a = [C64::new(1e-3, 0.0)];

        let rate = line(
            &format!("axpy, {name}"),
            roof,
            &mut || y.axpy(&a, &x),
            &wait,
        );
        let memory = roof.unwrap_or(rate);
        let roof = Some(memory);
        line(
            &format!("norm, {name}"),
            roof,
            &mut || x.norm_sqr(&mut [0.0]),
            &wait,
        );

        let mut work = op.work();
        let d = &mut || op.mult(&mut work, &mut y, &x, Variant::D);
        line(&format!("D, {name}"), roof, d, &wait);

        let (even, odd) = (Parity::Even, Parity::Odd);
        let mut inp = DeviceParities.half_like(&x, odd);
        DeviceParities.extract(&mut inp, &x, odd);
        let mut out = DeviceParities.half_like(&x, even);
        let mut scratch = DeviceParities.half_like(&x, even);
        let mut work = op.even_odd_work();
        let inverse = &mut || op.diag_inv(&mut work, &mut scratch, &inp, odd, Dagger::No);
        line(&format!("fifth_gemm, {name}"), roof, inverse, &wait);
        for dagger in [Dagger::No, Dagger::Yes] {
            let hop = &mut || {
                op.hop_then(
                    &mut work,
                    &mut out,
                    &inp,
                    even,
                    dagger,
                    Then::INVERSE,
                    &mut scratch,
                )
            };
            let what = match dagger {
                Dagger::No => "",
                _ => " dagger",
            };
            line(&format!("hop_gemm{what}, {name}"), roof, hop, &wait);
        }
        Ok(memory)
    }
    let roof = fine::<f64>("double", params, &lat, &u, &psi, None)?;
    fine::<f32>("single", params, &lat, &u, &psi, Some(roof))?;

    // The transfers and the coarse operator of the multigrid.
    let mut d = CudaMdwf::<f32>::new(&lat, params)?;
    d.set_gauge(&u)?;
    let mut pv = CudaMdwf::<f32>::new(&lat, params.pauli_villars())?;
    pv.set_gauge(&u)?;
    let index = EvenOddIndex::new(&lat);
    let y = DeviceSpinor::<f32>::from_host_half(&random_even(&lat, &index, ls, n, 11), &index)?;
    let agg = Aggregation::new(&lat, [4; NDim]);
    let basis = DeviceBasis::pv_eo(&d, &pv, &agg, &y, true)?;
    drop(y);
    let mut fine = DeviceSpinor::<f32>::from_host(&psi)?;
    let mut coarse = basis.coarse_field::<f32>(1);
    basis.restrict(&mut coarse, &fine);
    let probe = basis.coarse_field::<f32>(1);
    let wait = || {
        probe.norm_sqr(&mut [0.0]);
    };
    let roof = Some(roof);
    let prolong = &mut || basis.prolong(&mut fine, &coarse);
    line("fold_prolong, single", roof, prolong, &wait);
    let restrict = &mut || basis.restrict(&mut coarse, &fine);
    line("fold_restrict, single", roof, restrict, &wait);
    let op = d.coarse_operator_on_device::<f32>(&basis, true)?;
    for vectors in [1, 4, 8] {
        let mut x = basis.coarse_field::<f32>(vectors);
        x.axpy(
            &vec![C64::new(1.0, 0.0); vectors],
            &basis.coarse_field::<f32>(vectors),
        );
        let mut out = basis.coarse_field::<f32>(vectors);
        let apply = &mut || op.apply(&mut out, &x, false);
        line(
            &format!("coarse_apply of {vectors}, single"),
            roof,
            apply,
            &wait,
        );
    }
    Ok(())
}

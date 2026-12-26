//! The residual mass of the domain-wall fermions along an HMC run (`ResidualMass` of the
//! parameter file): the solves and the fields are those of a propagator run (`mdwf::solve`) on the
//! links of the chain, with its definition
//!
//!   m_res(t) = C_J5q(t) / C_PS(t),   C_PS(t) = Σ_x |q(x, t)|²,   C_J5q(t) = Σ_x |q_mid(x, t)|²,
//!
//! q the four-dimensional quark field and q_mid the field at the middle of the fifth dimension.
//! The source is Z2 noise on the time slice 0 (`measure::noise_source`). One solve then averages
//! over all source points of the slice, where a point source needs twelve solves for one.

use super::hmc::ResidualMassMonitor;
use super::mdwf::{solve, RightHandSides, Solved};
use super::params::Params;
use super::CliError;
use crate::fermion::MdwfParams;
use crate::measure::{noise_source, time_slice_norms};
use crate::{Boundary, Field, Gauge, Lattice, NDim, Spinor};
use std::path::Path;
use std::sync::Arc;

/// One measurement.
pub(super) struct ResidualMass {
    /// The mean of m_res(t) over the times of the monitor.
    pub(super) mean: f64,
    /// Whether every solve reached the tolerance.
    pub(super) converged: bool,
}

/// The parameters of the propagator run that measures the fermions `f`: CG on the even sites in
/// mixed precision with Neff's `alpha`.
pub(super) fn propagator(
    monitor: &ResidualMassMonitor,
    (f, alpha): (MdwfParams, f64),
    lattice: [usize; NDim],
    device: bool,
) -> Result<Params, CliError> {
    let boundary = f.boundary.map(|b| match b {
        Boundary::Periodic => 1,
        Boundary::Antiperiodic => -1,
        Boundary::Dirichlet => 0,
        Boundary::Phase(..) => unreachable!("HMC takes no phases"),
    });
    let backend = if device { "cuda_bridge" } else { "cpu" };
    // The configuration is that of the chain; the file is never read.
    Params::from_yaml(&format!(
        "
Main:
  lattice_size : {lattice:?}
  backend      : {backend}
Gauge:
  config_filename_input : none
Fopr:
  fermion_type            : Domainwall_5din
  quark_mass              : {:?}
  domain_wall_height      : {:?}
  extent_of_5th_dimension : {}
  coefficient_b           : {:?}
  coefficient_c           : {:?}
  boundary_condition      : {boundary:?}
  neff_alpha              : {alpha:?}
Solver:
  solver_type                   : CG
  operator_type                 : Normal_left
  precision                     : mixed
  maximum_number_of_iteration   : {}
  convergence_criterion_squared : {:?}
",
        f.mass, f.m5, f.ls, f.b, f.c, monitor.max_iterations, monitor.tolerance_squared
    ))
}

/// The residual mass on the links `u` (smeared already), with noise made from `seed`.
pub(super) fn measure(
    monitor: &ResidualMassMonitor,
    params: &Params,
    u: &Field<f64, Gauge>,
    seed: u64,
) -> Result<ResidualMass, CliError> {
    let lat = u.lattice();
    let eta = noise_source(lat, 0, monitor.sources, seed);
    let (mass, converged) = mass_of_times(params, lat, u, &eta)?;
    let times = &mass[monitor.minimum_time..=lat.global[3] - monitor.minimum_time];
    Ok(ResidualMass {
        mean: times.iter().sum::<f64>() / times.len() as f64,
        converged,
    })
}

/// m_res(t) from the correlators summed over the columns of `eta`, and whether they converged.
fn mass_of_times(
    params: &Params,
    lat: &Arc<Lattice>,
    u: &Field<f64, Gauge>,
    eta: &Field<f64, Spinor>,
) -> Result<(Vec<f64>, bool), CliError> {
    let rhs = RightHandSides::Sources(eta, 1);
    let solved = solve(params, Path::new(""), lat, u, rhs, &mut std::io::sink())
        .map_err(|e| CliError::Run(format!("ResidualMass: {e}")))?;
    let Some(Solved {
        table,
        quark: Some((quark, middle)),
    }) = solved
    else {
        return Err(CliError::Run("ResidualMass: nothing was solved".into()));
    };
    let (pion, middle) = (time_slice_norms(&quark), time_slice_norms(&middle));
    let mass = middle.iter().zip(&pion).map(|(m, p)| m / p).collect();
    Ok((mass, table.outcome.not_converged == 0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::measure::point_source;
    use crate::{LocalComm, Vector};

    const GLOBAL: [usize; NDim] = [2, 2, 2, 8];

    fn monitor(sources: usize) -> ResidualMassMonitor {
        ResidualMassMonitor {
            interval: 1,
            sources,
            minimum_time: 2,
            tolerance_squared: 1e-20,
            max_iterations: 2000,
        }
    }

    fn params(monitor: &ResidualMassMonitor) -> Params {
        let f = MdwfParams {
            ls: 4,
            m5: 1.0,
            mass: 0.1,
            b: 1.5,
            c: 0.5,
            boundary: [
                Boundary::Periodic,
                Boundary::Periodic,
                Boundary::Periodic,
                Boundary::Antiperiodic,
            ],
        };
        propagator(monitor, (f, 0.6), GLOBAL, false).unwrap()
    }

    fn mass_on(lat: &Arc<Lattice>, sources: usize, seed: u64) -> f64 {
        let m = monitor(sources);
        let u = crate::gauge::random_gauge(lat, 5);
        let r = measure(&m, &params(&m), &u, seed).unwrap();
        assert!(r.converged);
        r.mean
    }

    /// The mean over the noise is the trace over all points, colors and spins of the time slice,
    /// which the point sources give exactly by twelve solves for each point.
    #[test]
    fn noise_gives_the_trace_over_the_time_slice() {
        let lat = Lattice::single_node(GLOBAL);
        let u = crate::gauge::random_gauge(&lat, 5);
        let mut points = Field::<f64, Spinor>::spinor(&lat, 8 * 12);
        for i in 0..8 {
            let point = point_source(&lat, [i & 1, (i >> 1) & 1, i >> 2, 0]);
            points.assign(&(12 * i..12 * (i + 1)).collect::<Vec<_>>(), &point);
        }
        let (exact, _) = mass_of_times(&params(&monitor(1)), &lat, &u, &points).unwrap();
        let exact = exact[2..=6].iter().sum::<f64>() / 5.0;

        let runs: Vec<f64> = (0..12).map(|seed| mass_on(&lat, 40, seed)).collect();
        let n = runs.len() as f64;
        let mean = runs.iter().sum::<f64>() / n;
        let variance = runs.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / (n * (n - 1.0));
        let error = variance.sqrt();
        assert!(error < 0.02 * exact, "too few sources: {mean} ± {error}");
        assert!(
            (mean - exact).abs() < 4.0 * error,
            "noise {mean} ± {error}, exact {exact}"
        );
    }

    /// Two processes give the residual mass of one.
    #[test]
    fn residual_mass_on_two_processes() {
        let whole = mass_on(&Lattice::single_node(GLOBAL), 1, 3);
        for m in LocalComm::run(GLOBAL, [1, 1, 1, 2], |lat| mass_on(&lat, 1, 3)) {
            assert!((m / whole - 1.0).abs() < 1e-9, "{m} {whole}");
        }
    }
}

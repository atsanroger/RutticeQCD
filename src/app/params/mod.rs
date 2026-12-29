//! Parameter files in the style of Bridge++: sections `Main`, `Gauge`, `Fopr` and
//! `Solver`, keys spelt out (`maximum_number_of_iteration`, `convergence_criterion_squared`),
//! read from YAML (`.yaml`, `.yml`) or TOML (`.toml`). The values of choices are keywords
//! read without regard to case or `_` (see [`super::keyword`]); a misspelt key is an error.
//!
//! The multigrid is a section of its own, `MultiGrid`, next to `Solver`, which uses it with
//! `preconditioner_type: MG` and may keep it when it does not (switching is one keyword).
//! It can also come from a file of its own (`MultiGrid_file`), to share one multigrid among
//! many parameter files. `MultiGrid_Level1` is the coarse lattice; it names a solver for each
//! coarse factor, with the keys of `Solver`. `MultiGrid_Level2` to `MultiGrid_Level4`, if
//! given, are levels below it (`super_block_size`) in the solves of the quark factor, and with
//! `levels_for_pauli_villars : true` in those of the second factor too.
//!
//! ```yaml
//! Main:
//!   lattice_size : [12, 12, 12, 12]
//!   backend      : cpu
//! Gauge:
//!   gauge_config_type_input : Text
//!   config_filename_input   : ./conf.txt
//! Fopr:
//!   fermion_type            : Domainwall_5din
//!   quark_mass              : 0.005
//!   domain_wall_height      : 1.0
//!   extent_of_5th_dimension : 8
//!   neff_alpha              : 0.6
//! Solver:
//!   solver_type                   : GCR
//!   operator_type                 : PV_left
//!   convergence_criterion_squared : 1.0e-18
//!   preconditioner_type           : MG
//! MultiGrid:
//!   MultiGrid_Level1:
//!     block_size : [4, 4, 4, 4]
//! ```

mod blocks;
mod convert;
mod display;
mod eigen;
mod keywords;

pub use blocks::*;
pub(crate) use convert::is_bridge_style;
pub use eigen::*;
pub use keywords::*;

use super::config::{
    BoundaryConfig, CoarseSolverKind, Config, FermionConfig, GaugeConfig, GaugeFixingConfig,
    GaugeFormat, GaugeSmearingConfig, MeasureConfig, MultigridConfig, OutputConfig, Precision,
    QuarkConfig, SmootherKind, SolverConfig, SolverKind, SourceConfig,
};
use super::CliError;
use crate::fermion::{EoForm, MdwfParams, Su3Recon};
use crate::gauge::CoulombParams;
use crate::keyword_enum;
use crate::solver::preconditioner::multigrid::{
    BootstrapParams, CoarseKrylov, FactorSolve, LevelBootstrap, LowModeParams, PvEoParams,
};
use crate::solver::Stop;
use crate::{Boundary, NDim};
use serde::Deserialize;
use std::fmt;
use std::path::{Path, PathBuf};

fn invalid(what: String) -> CliError {
    CliError::Invalid(what)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MINIMAL: &str = "
Main:
  lattice_size : [12, 12, 12, 12]
Gauge:
  config_filename_input : conf.txt
Fopr:
  fermion_type            : domainwall_5din
  quark_mass              : 0.005
  domain_wall_height      : 1.0
  extent_of_5th_dimension : 8
Solver:
  solver_type                   : cgne
  convergence_criterion_squared : 1.0e-18
";

    const MG: &str = "MultiGrid:\n  MultiGrid_Level1:\n    block_size : [4, 4, 4, 4]\n";

    /// MINIMAL with its solver lines replaced, and the multigrid section appended.
    fn with(solver: &str, mg: bool) -> String {
        let text = MINIMAL.replace("  solver_type                   : cgne\n", solver);
        if mg {
            text + MG
        } else {
            text
        }
    }

    fn parse(text: &str) -> Result<Params, CliError> {
        let mut p: Params =
            serde_yaml_ng::from_str(text).map_err(|e| CliError::Parse(e.to_string()))?;
        p.validate()?;
        Ok(p)
    }

    #[test]
    fn cgne_without_multigrid_needs_no_more() {
        let p = parse(MINIMAL).unwrap();
        assert_eq!(p.solver.operator(), OperatorType::NormalLeft);
        assert_eq!(p.form(), (EoForm::Left, true));
        assert!(p.multigrid().is_none());
        assert!(p.to_string().contains("CG on Normal_left (CGNE)"), "{p}");
    }

    #[test]
    fn multigrid_block_with_defaults_and_keywords_in_any_case() {
        let text = with(
            "  solver_type : gcr\n  operator_type : pv_LEFT\n  preconditioner_type : multi_grid\n",
            true,
        );
        let p = parse(&text).unwrap();
        let (cycle, low, boot) = p.multigrid().unwrap();
        assert_eq!(cycle.d_solver, CoarseKrylov::BiCgStab);
        assert_eq!(cycle.pv_solver, FactorSolve::Regularized { eps: 1e-3 });
        assert_eq!(low.vectors, 16);
        assert_eq!(
            (boot.rounds, boot.probe_tolerance_sqr, boot.min_rounds),
            (8, Some(0.03), 2)
        );
        assert_eq!(p.form(), (EoForm::Left, false));
        assert!(p.multigrid.as_ref().unwrap().super_blocks().is_empty());
    }

    /// `bootstrap_maximum_number_of_rounds` counts all the rounds: it goes with GCR, and with a
    /// number of rounds or the automatic rule, whose limit it then is; below the number of rounds,
    /// or the rounds the rule does without a probe, it is refused.
    #[test]
    fn bootstrap_maximum_rounds() {
        let gcr =
            "  solver_type : gcr\n  operator_type : pv_left\n  preconditioner_type : multi_grid\n";
        let rule = |solver: &str, setup: &str| {
            let text = with(solver, true) + "  Setup:\n" + setup;
            parse(&text).map(|p| p.multigrid().unwrap().2.max_rounds)
        };
        let max = "    bootstrap_maximum_number_of_rounds : 8\n";
        assert_eq!(
            rule(gcr, &format!("    bootstrap_number_of_rounds : 3\n{max}")).unwrap(),
            Some(8)
        );
        assert_eq!(
            rule(gcr, "    bootstrap_number_of_rounds : 3\n").unwrap(),
            None
        );
        let rounds = |setup: &str| {
            let text = with(gcr, true) + "  Setup:\n" + setup;
            parse(&text).map(|p| {
                let (_, _, boot) = p.multigrid().unwrap();
                (boot.rounds, boot.probe_tolerance_sqr, boot.max_rounds)
            })
        };
        // The automatic rule (also without the key) up to the maximum; a limit of its own stays.
        for setup in [
            max.to_string(),
            format!("    bootstrap_number_of_rounds : auto\n{max}"),
        ] {
            assert_eq!(rounds(&setup).unwrap(), (8, Some(0.03), Some(8)), "{setup}");
        }
        assert_eq!(
            rounds(&format!(
                "    bootstrap_number_of_rounds : auto\n{}",
                max.replace('8', "5")
            ))
            .unwrap(),
            (5, Some(0.03), Some(5))
        );
        let few = rounds(
            "    bootstrap_number_of_rounds : auto\n    bootstrap_maximum_number_of_rounds : 1\n",
        )
        .unwrap_err()
        .to_string();
        assert!(few.contains("the rounds of the automatic rule"), "{few}");
        let below = rule(gcr, &format!("    bootstrap_number_of_rounds : 9\n{max}"))
            .unwrap_err()
            .to_string();
        assert!(
            below.contains("is below bootstrap_number_of_rounds"),
            "{below}"
        );
        let fgmres = "  solver_type : fgmres\n  operator_type : pv_left\n  preconditioner_type : multi_grid\n";
        let other = rule(
            fgmres,
            &format!("    bootstrap_number_of_rounds : 3\n{max}"),
        )
        .unwrap_err()
        .to_string();
        assert!(
            other.contains("rounds are added where GCR stalls"),
            "{other}"
        );
    }

    /// A number of bootstrap rounds is done exactly, and a criterion with it is refused; so are
    /// one outside (0, 1) and the key of the rule before.
    #[test]
    fn bootstrap_rounds_and_criterion() {
        let solver =
            "  solver_type : gcr\n  operator_type : pv_left\n  preconditioner_type : multi_grid\n";
        let rule = |setup: &str| {
            let text = with(solver, true) + "  Setup:\n" + setup;
            parse(&text).map(|p| {
                let (_, _, boot) = p.multigrid().unwrap();
                (boot.rounds, boot.probe_tolerance_sqr)
            })
        };
        assert_eq!(
            rule("    bootstrap_number_of_rounds : 2\n").unwrap(),
            (2, None)
        );
        assert_eq!(
            rule("    bootstrap_convergence_criterion_squared : 0.1\n").unwrap(),
            (8, Some(0.1))
        );
        assert_eq!(
            rule("    bootstrap_number_of_rounds : auto\n    bootstrap_convergence_criterion_squared : 0.1\n")
                .unwrap(),
            (8, Some(0.1))
        );
        for rounds in ["0", "1", "2", "5", "\"3\""] {
            let both = rule(&format!(
                "    bootstrap_number_of_rounds : {rounds}\n    bootstrap_convergence_criterion_squared : 0.1\n"
            ))
            .unwrap_err()
            .to_string();
            assert!(
                both.contains("write bootstrap_number_of_rounds : auto"),
                "{rounds}: {both}"
            );
        }
        assert_eq!(
            rule("    bootstrap_number_of_rounds : AUTO\n").unwrap(),
            (8, Some(0.03))
        );
        let word = rule("    bootstrap_number_of_rounds : some\n")
            .unwrap_err()
            .to_string();
        assert!(
            word.contains("neither a number of rounds nor auto"),
            "{word}"
        );
        assert_eq!(
            rule("    bootstrap_number_of_rounds : \"3\"\n").unwrap(),
            (3, None)
        );
        assert_eq!(
            rule("    bootstrap_number_of_rounds :\n").unwrap(),
            (8, Some(0.03))
        );
        for value in ["-1", "2.0", "true", "[2]"] {
            let refused = rule(&format!("    bootstrap_number_of_rounds : {value}\n"))
                .unwrap_err()
                .to_string();
            assert!(
                refused.contains("Setup.bootstrap_number_of_rounds")
                    && refused.contains("neither a number of rounds"),
                "{value}: {refused}"
            );
        }
        for value in ["0", "1", ".inf", ".nan", "-3"] {
            let refused = rule(&format!(
                "    bootstrap_convergence_criterion_squared : {value}\n"
            ))
            .unwrap_err()
            .to_string();
            assert!(refused.contains("must be between 0 and 1"), "{refused}");
        }
        let old = rule("    bootstrap_minimum_gain : 4\n")
            .unwrap_err()
            .to_string();
        assert!(
            old.contains("write bootstrap_convergence_criterion_squared"),
            "{old}"
        );
    }

    /// Coarse matrices in half precision are those of the device: refused on the CPU, with the
    /// key named.
    #[test]
    fn half_coarse_precision_is_for_the_device() {
        let file = with(
            "  solver_type : gcr\n  operator_type : pv_left\n  preconditioner_type : multi_grid\n",
            true,
        );
        let half = file.replace("MultiGrid:\n", "MultiGrid:\n  coarse_precision : half\n");
        assert_ne!(file, half);
        let e = parse(&half).unwrap_err().to_string();
        assert!(e.contains("MultiGrid.coarse_precision : half needs"), "{e}");
    }

    /// With a split basis a coarse site has `number_of_test_vectors` components, and matrices in half
    /// precision need a multiple of 4. A shared basis has twice as many.
    #[test]
    fn half_coarse_precision_needs_a_multiple_of_four_components() {
        let check = |precision, basis, vectors: usize| {
            let block: MultigridBlock = serde_yaml_ng::from_str(&format!(
                "coarse_precision : {precision}\nbasis : {basis}\nMultiGrid_Level1:\n  block_size : [2, 2, 2, 2]\n  number_of_test_vectors : {vectors}\n"
            ))
            .unwrap();
            block.check_domain_wall("MultiGrid", [8; NDim], false)
        };
        let e = check("half", "Split", 14).unwrap_err().to_string();
        assert!(
            e.contains("number_of_test_vectors : 14 must be a multiple of 4"),
            "{e}"
        );
        for (precision, basis, vectors) in [
            ("half", "Split", 16),
            ("half", "Shared", 14),
            ("single", "Split", 14),
        ] {
            check(precision, basis, vectors).unwrap();
        }
    }

    /// Keys of the Wilson and clover multigrid are refused for domain-wall fermions, which do
    /// not use them.
    #[test]
    fn domain_wall_refuses_wilson_multigrid_keys() {
        let solver =
            "  solver_type : gcr\n  operator_type : pv_left\n  preconditioner_type : multi_grid\n";
        assert!(parse(&with(solver, true)).is_ok());
        for (extra, key) in [
            (
                "  Smoother:\n    pre_smoothing : true\n",
                "Smoother.pre_smoothing",
            ),
            (
                "  Smoother:\n    number_of_cycles : 2\n",
                "Smoother.number_of_cycles",
            ),
            (
                "    precondition_diagonal : true\n",
                "MultiGrid_Level1.precondition_diagonal",
            ),
        ] {
            let e = parse(&(with(solver, true) + extra))
                .unwrap_err()
                .to_string();
            assert!(
                e.contains(key) && e.contains("domain-wall fermions do not use it"),
                "{e}"
            );
        }
    }

    #[test]
    fn levels_below_the_coarse_lattice() {
        let solver = "  solver_type : gcr\n  preconditioner_type : MG\n";
        // 12⁴ in blocks of 4⁴ is 3⁴ coarse sites; 16⁴ is 4⁴.
        let sixteen = |levels: &str| {
            with(solver, true).replace("[12, 12, 12, 12]", "[16, 16, 16, 16]") + levels
        };
        let p = parse(&sixteen(
            "  MultiGrid_Level2:\n    super_block_size : 2\n  MultiGrid_Level3:\n    super_block_size : 2\n",
        ))
        .unwrap();
        assert_eq!(p.multigrid.as_ref().unwrap().super_blocks(), vec![2, 2]);
        assert!(p.to_string().contains("super-blocks [2, 2]"), "{p}");
        let e = parse(&(with(solver, true) + "  MultiGrid_Level2:\n    super_block_size : 2\n"))
            .unwrap_err()
            .to_string();
        assert!(e.contains("does not divide the extent [3, 3, 3, 3]"), "{e}");
        let e = parse(&sixteen("  MultiGrid_Level3:\n    super_block_size : 2\n"))
            .unwrap_err()
            .to_string();
        assert!(e.contains("Level3 needs MultiGrid_Level2"), "{e}");
    }

    #[test]
    fn pauli_villars_levels_need_minres() {
        let solver = "  solver_type : gcr\n  operator_type : pv_left\n  preconditioner_type : MG\n";
        let mg = with(solver, true).replace(
            "MultiGrid:\n",
            "MultiGrid:\n  levels_for_pauli_villars : true\n",
        );
        let e = parse(&mg).unwrap_err().to_string();
        assert!(
            e.contains("go with MultiGrid_Level1.Coarse_Solver_PV solver_type MINRES"),
            "{e}"
        );
        let minres = mg.replace(
            "    block_size : [4, 4, 4, 4]\n",
            "    block_size : [4, 4, 4, 4]\n    Coarse_Solver_PV:\n      solver_type : MINRES\n      convergence_criterion_squared : 1.0e-2\n",
        );
        if let Err(e) = parse(&minres) {
            panic!("{e}");
        }
    }

    #[test]
    fn confusing_combinations_are_explained() {
        let mg_block_unused = with("  solver_type : gcr\n", true);
        // Not an error: switching the multigrid off is one keyword; the block is noted.
        let p = parse(&mg_block_unused).unwrap();
        assert!(p.multigrid().is_none());
        assert!(p.to_string().contains("no preconditioner"), "{p}");
        assert!(
            p.notes()[0].contains("MultiGrid block is not used"),
            "{:?}",
            p.notes()
        );
        let mg_missing = with("  solver_type : gcr\n  preconditioner_type : MG\n", false);
        let e = parse(&mg_missing).unwrap_err().to_string();
        assert!(e.contains("neither a MultiGrid block"), "{e}");
        let cg_on_a = with("  solver_type : CG\n  operator_type : PV_right\n", false);
        let e = parse(&cg_on_a).unwrap_err().to_string();
        assert!(e.contains("Hermitian positive"), "{e}");
        let normal_minres = with(
            "  solver_type : GCR\n  operator_type : normal\n  preconditioner_type : MG\n",
            true,
        );
        let e = parse(&normal_minres).unwrap_err().to_string();
        assert!(e.contains("P†D†P"), "{e}");
        let gpu = MINIMAL.replace(
            "  lattice_size : [12, 12, 12, 12]\n",
            "  lattice_size : [12, 12, 12, 12]\n  backend : GPU\n",
        );
        let e = parse(&gpu).unwrap_err().to_string();
        assert!(e.contains("not implemented"), "{e}");
        let typo = MINIMAL.replace("quark_mass  ", "quark_mas   ");
        assert!(parse(&typo).is_err());
    }

    #[test]
    fn toml_reads_the_same() {
        let text = "
[Main]
lattice_size = [12, 12, 12, 12]
[Gauge]
config_filename_input = \"conf.txt\"
[Fopr]
fermion_type = \"MDWF\"
quark_mass = 0.005
domain_wall_height = 1.0
extent_of_5th_dimension = 8
neff_alpha = 0.6
[Solver]
solver_type = \"BiCGStab\"
convergence_criterion_squared = 1e-18
";
        let mut p: Params = toml::from_str(text).unwrap();
        p.validate().unwrap();
        assert_eq!(p.solver.operator(), OperatorType::PvRight);
        assert_eq!(p.fopr.neff_alpha, 0.6);
    }

    /// One multigrid file shared by two parameter files, one of them YAML, the other TOML.
    #[test]
    fn multigrid_from_a_file_of_its_own() {
        let dir = std::env::temp_dir().join(format!("ruttice_params_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("mg.yaml"),
            "MultiGrid:\n  coarse_precision : DOUBLE\n  MultiGrid_Level1:\n    block_size : [2, 2, 2, 2]\n    Coarse_Solver_PV:\n      solver_type : gcr\n      convergence_criterion_squared : 1.0e-2\n",
        )
        .unwrap();
        let yaml = with("  solver_type : GCR\n  preconditioner_type : MG\n", false)
            + "MultiGrid_file : mg.yaml\n";
        std::fs::write(dir.join("run.yaml"), yaml).unwrap();
        let toml_text = "MultiGrid_file = \"mg.yaml\"\n[Main]\nlattice_size = [12, 12, 12, 12]\n[Gauge]\nconfig_filename_input = \"conf.txt\"\n[Fopr]\nfermion_type = \"mobius\"\nquark_mass = 0.005\ndomain_wall_height = 1.0\nextent_of_5th_dimension = 8\n[Solver]\nsolver_type = \"gcr\"\npreconditioner_type = \"mg\"\nconvergence_criterion_squared = 1e-18\n";
        std::fs::write(dir.join("run.toml"), toml_text).unwrap();
        for name in ["run.yaml", "run.toml"] {
            let p = Params::load(&dir.join(name)).unwrap();
            let (cycle, _, _) = p.multigrid().unwrap();
            assert_eq!(cycle.pv_solver, CoarseKrylov::Gcr { k: 2 }, "{name}");
            let mg = p.multigrid.as_ref().unwrap();
            assert_eq!(mg.coarse_precision(), CoarsePrecision::Double, "{name}");
            assert_eq!(mg.level1.block_size, [2; NDim], "{name}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The precisions in any of their usual spellings and cases.
    #[test]
    fn precision_spellings() {
        use super::keywords::BasisPrecision;
        for w in [
            "single", "Single", "SINGLE", "float", "f32", "FP32", "fp32", "Float32", "SP",
        ] {
            assert_eq!(
                PrecisionType::from_keyword(w),
                Some(PrecisionType::Single),
                "{w}"
            );
        }
        for w in ["double", "Double", "f64", "FP64", "fp_64", "float64", "DP"] {
            assert_eq!(
                PrecisionType::from_keyword(w),
                Some(PrecisionType::Double),
                "{w}"
            );
        }
        for w in ["half", "Half", "f16", "FP16", "float16"] {
            assert_eq!(
                BasisPrecision::from_keyword(w),
                Some(BasisPrecision::Half),
                "{w}"
            );
        }
        assert_eq!(PrecisionType::from_keyword("half"), None);
    }

    #[test]
    fn wilson_and_clover_files() {
        let p = parse(include_str!("../../../examples/clover_mg.yaml")).unwrap();
        assert_eq!(p.operator(), OperatorType::EvenOdd);
        let c = p.to_config();
        assert_eq!(
            c.quark[0].fermion,
            FermionConfig::Clover {
                kappa: 0.12,
                csw: 1.0,
                boundary: [
                    BoundaryConfig::Periodic,
                    BoundaryConfig::Periodic,
                    BoundaryConfig::Periodic,
                    BoundaryConfig::Antiperiodic
                ]
            }
        );
        assert!(c.solver.even_odd);
        assert_eq!(c.solver.kind, SolverKind::Fgmres);
        assert_eq!((c.solver.max_iterations, c.solver.max_restarts), (30, 100));
        let mg = c.solver.multigrid.unwrap();
        assert_eq!(
            (mg.block, mg.test_vectors, mg.setup_iterations),
            ([2; NDim], 8, 4)
        );
        assert_eq!(
            (mg.smoother, mg.smoother_cycles, mg.smoother_block_steps),
            (SmootherKind::Sap, 4, 6)
        );
        assert_eq!(
            (mg.coarse_tolerance_squared, mg.coarse_max_iterations),
            (2e-3, 200)
        );

        let wilson = "Main:\n  lattice_size : [4, 4, 4, 8]\nGauge:\n  config_filename_input : c.txt\nFopr:\n  fermion_type : wilson\n  hopping_parameter : 0.13\nSolver:\n  solver_type : cg\n  convergence_criterion_squared : 1.0e-20\nSource:\n  source_position : [0, 0, 0, 0]\n";
        // Gauge smearing is the block GaugeSmearing; Bridge++'s Smear blocks are refused.
        let p = parse(&format!(
            "{wilson}GaugeSmearing:\n  smear_type : stout\n  rho_uniform : 0.1\n  number_of_smearing : 3\n"
        ))
        .unwrap();
        assert_eq!(
            p.to_config().gauge_smearing,
            Some(GaugeSmearingConfig::Stout {
                rho: 0.1,
                steps: 3,
                spatial_only: false
            })
        );
        for block in [
            "Smear:\n  smear_type : APE\n",
            "Director_Smear:\n  number_of_smearing : 1\n",
            "Projection:\n  projection_type : Stout_SU3\n",
        ] {
            let e = parse(&format!("{wilson}{block}")).unwrap_err().to_string();
            assert!(
                e.contains("GaugeSmearing") && e.contains("Source.source_type"),
                "{e}"
            );
        }
        let p = parse(wilson).unwrap();
        let c = p.to_config();
        assert_eq!(c.solver.kind, SolverKind::CgNormal);
        assert!(p.to_string().contains("Wilson: κ = 0.13"), "{p}");
        assert!(p.to_string().contains("CGNE"), "{p}");
        // The Bridge++ defaults of the multigrid when the block names only the blocks.
        let p = parse(
            &(wilson.replace(
                "solver_type : cg",
                "solver_type : bicgstab\n  preconditioner_type : MG",
            ) + "MultiGrid:\n  MultiGrid_Level1:\n    block_size : [2, 2, 2, 2]\n"),
        )
        .unwrap();
        let mg = p.to_config().solver.multigrid.unwrap();
        assert_eq!(
            (
                mg.test_vectors,
                mg.setup_iterations,
                mg.coarse_max_iterations
            ),
            (16, 4, 200)
        );

        let err = |text: String| parse(&text).unwrap_err().to_string();
        let e = err(wilson.replace("  hopping_parameter : 0.13\n", ""));
        assert!(e.contains("hopping_parameter is needed"), "{e}");
        let e = err(wilson.replace("fermion_type : wilson", "fermion_type : clover"));
        assert!(e.contains("clover_coefficient is needed"), "{e}");
        let e = err(wilson.replace("solver_type : cg", "solver_type : gcr"));
        assert!(e.contains("not available for Wilson"), "{e}");
        let e = err(wilson.replace(
            "solver_type : cg",
            "solver_type : cg\n  operator_type : PV_right",
        ));
        assert!(e.contains("for domain-wall fermions"), "{e}");
        let e = err(wilson.replace("Source:\n  source_position : [0, 0, 0, 0]\n", ""));
        assert!(e.contains("add a Source block"), "{e}");
        let p = parse(&wilson.replace(
            "hopping_parameter : 0.13",
            "hopping_parameter : 0.13\n  quark_mass : 0.1",
        ))
        .unwrap();
        assert!(
            p.notes()[0].contains("quark_mass is for domain-wall"),
            "{:?}",
            p.notes()
        );
        // And the other way round.
        let e = err(MINIMAL.replace("  quark_mass              : 0.005\n", ""));
        assert!(e.contains("quark_mass is needed for domain-wall"), "{e}");
    }

    /// `MultiGrid.basis` of the two domain-wall examples: shared at L_s = 8, split at L_s = 16;
    /// an unknown value is refused.
    #[test]
    fn multigrid_basis_of_the_examples() {
        use crate::solver::preconditioner::multigrid::BasisKind;
        let basis = |text: &str| {
            let p = parse(text).unwrap();
            let mg = p.multigrid.as_ref().unwrap();
            mg.mdwf_settings(PrecisionType::Single).basis
        };
        let shared = include_str!("../../../examples/mdwf_pv_eo_mg.yaml");
        // The device example read on the CPU: everything but the backend.
        let split = include_str!("../../../examples/mdwf_pv_eo_mg_ls16.yaml")
            .replace("backend       : cuda_bridge", "backend       : cpu");
        let small = include_str!("../../../examples/mdwf_pv_eo_mg_small.yaml")
            .replace("backend       : cuda_bridge", "backend       : cpu");
        assert_eq!(basis(shared), BasisKind::Shared);
        assert_eq!(basis(&split), BasisKind::Split);
        assert_eq!(basis(&small), BasisKind::Shared);
        assert_eq!(
            basis(&shared.replace("  basis            : Shared\n", "")),
            BasisKind::Shared
        );
        let bad = split.replace("basis            : Split", "basis            : Halves");
        assert!(parse(&bad).is_err());
    }

    /// `Setup.bootstrap_coarse_convergence_criterion_squared`: the coarse solves of the bootstrap
    /// stop there, those of the solve where they did, and the last cycle of the bootstrap is
    /// still reused; out of (0, 1) it is refused.
    #[test]
    fn coarse_tolerance_of_the_bootstrap() {
        let shared = include_str!("../../../examples/mdwf_pv_eo_mg.yaml");
        let settings = |text: &str| {
            let p = parse(text).unwrap();
            let mg = p.multigrid.as_ref().unwrap();
            mg.mdwf_settings(PrecisionType::Single)
        };
        let with = |value: &str| {
            let key = "bootstrap_coarse_convergence_criterion_squared";
            shared.replace(
                "    bootstrap_number_of_steps  : 4\n",
                &format!("    bootstrap_number_of_steps  : 4\n    {key} : {value}\n"),
            )
        };
        let plain = settings(shared);
        assert!(plain.bootstrap.cycle == plain.cycle);
        let tight = settings(&with("1.0e-4"));
        assert!(tight.cycle == plain.cycle);
        assert_eq!(tight.bootstrap.cycle.coarse_tolerance_sqr, 1e-4);
        assert_eq!(tight.bootstrap.cycle.pv_tolerance_sqr, 1e-4);
        assert!(tight.bootstrap.cycle != tight.cycle);
        assert!(tight.bootstrap.cycle.same_parts(&tight.cycle));
        let mut other = tight.cycle;
        other.chebyshev_steps += 1;
        assert!(!tight.bootstrap.cycle.same_parts(&other));
        for bad in ["0.0", "1.0", "-1.0e-4"] {
            let e = parse(&with(bad)).unwrap_err().to_string();
            assert!(e.contains("between 0 and 1"), "{e}");
        }
    }
}

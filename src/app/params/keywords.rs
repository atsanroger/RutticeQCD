//! The keywords of the parameter files.

use super::*;

keyword_enum! {
    /// Where the fields live and how the kernels run.
    pub enum Backend {
        Cpu => ["cpu"],
        /// Several sites in the lanes of one SIMD register (`simd_lanes`).
        Simd => ["simd"],
        /// The CUDA kernels extracted from Bridge++ (`backend::cuda_bridge`; a program built
        /// with the feature `cuda-bridge`).
        CudaBridge => ["cuda_bridge"],
        /// Not implemented yet: the keyword is reserved.
        Gpu => ["gpu", "cuda"],
    }
}

keyword_enum! {
    pub(crate) enum VerboseLevel {
        Crucial => ["Crucial"],
        General => ["General"],
        Detailed => ["Detailed"],
        Paranoiac => ["Paranoiac"],
    }
}

keyword_enum! {
    pub enum GaugeType {
        /// One real per line, the Bridge++ text format.
        Text => ["Text", "Bridge_text", "Text_4x4x4x8"],
        /// Big-endian doubles without a header, the Bridge++ binary format.
        Binary => ["Binary"],
        /// The NERSC format: a text header, then the links.
        Nersc => ["NERSC"],
        Ildg => ["ILDG"],
        /// A lattice-color-matrix record of the SciDAC QIO library, in a LIME container.
        Scidac => ["SciDAC", "QIO"],
        /// The dataset `gauge` of an HDF5 file (a program built with the feature `hdf5`).
        Hdf5 => ["HDF5"],
    }
}

impl From<GaugeType> for GaugeFormat {
    fn from(t: GaugeType) -> Self {
        match t {
            GaugeType::Text => GaugeFormat::BridgeText,
            GaugeType::Binary => GaugeFormat::Binary,
            GaugeType::Nersc => GaugeFormat::Nersc,
            GaugeType::Ildg => GaugeFormat::Ildg,
            GaugeType::Scidac => GaugeFormat::Scidac,
            GaugeType::Hdf5 => GaugeFormat::Hdf5,
        }
    }
}

keyword_enum! {
    pub enum FermionType {
        /// Möbius domain-wall fermions with a Wilson kernel (b = 1, c = 0: Shamir).
        DomainWall => [
            "Domainwall_5din",
            "Domainwall",
            "Domain_wall",
            "DWF",
            "MDWF",
            "Mobius",
            "Mobius_DWF",
            "Mobius_domainwall",
            "Mobius_domain_wall",
            "Domainwall_Mobius",
        ],
        /// Wilson fermions (`hopping_parameter`).
        Wilson => ["Wilson"],
        /// Wilson fermions with the clover term (`hopping_parameter`, `clover_coefficient`).
        Clover => ["Clover", "Wilson_clover", "Clover_Wilson"],
    }
}

impl FermionType {
    pub(crate) fn is_domain_wall(self) -> bool {
        self == FermionType::DomainWall
    }
}

keyword_enum! {
    pub(crate) enum GammaType {
        Dirac => ["Dirac"],
        Chiral => ["Chiral"],
    }
}

keyword_enum! {
    /// Which operator the solver works on, on the even sites.
    pub enum OperatorType {
        /// A′ = (D_PV C_PV⁻¹)† D C⁻¹ in its even-odd form; Neff's α cancels in it.
        PvRight => ["PV_right", "PV", "A_prime", "Aprime", "right"],
        /// The left-preconditioned even-odd A′, which sees α.
        PvLeft => ["PV_left", "left"],
        /// The normal equations L† L of the left Schur complement: CGNE, which sees α.
        NormalLeft => ["Normal_left", "Normal", "CGNE"],
        /// Wilson and clover fermions: the Schur complement on the even sites (CG: its
        /// normal equations). With the multigrid, the coarse system is solved on the even
        /// coarse sites too.
        EvenOdd => ["Even_odd", "eo", "Standard_eo", "Schur"],
        /// Wilson and clover fermions: D on the whole lattice (CG: its normal equations),
        /// and with the multigrid the coarse system on the whole coarse lattice.
        Lexical => ["Lexical", "Full", "Standard", "Whole"],
    }
}

keyword_enum! {
    pub enum SolverType {
        /// Flexible GCR keeping `number_of_kept_directions` directions.
        Gcr => ["GCR"],
        /// Block GCR: the right-hand sides of a solve share the kept directions.
        BlockGcr => ["Block_GCR", "BlockGCR"],
        BiCgStab => ["BiCGStab", "BiCGStab_Cmplx", "BiCG_Stab"],
        /// Flexible GMRES; `number_of_kept_directions` is the size of its Krylov space.
        Fgmres => ["FGMRES", "GMRES"],
        /// Conjugate gradients, on the normal equations (`operator_type: Normal_left`).
        Cg => ["CG", "CGNE", "CG_normal"],
        /// MINRES on a Γ5-Hermitian form: for the second coarse factor only.
        Minres => ["MINRES"],
    }
}

keyword_enum! {
    /// How the domain-wall multigrid of HMC solves with D†.
    pub enum DaggerSolve {
        /// GCR on K† with the preconditioner Γ5 M Γ5 (the default where B5 is singular or |c| > |b|).
        Gamma5Cycle => ["Gamma5_cycle", "Gamma5MGamma5"],
        /// One solve with D, D⁻† = Γ5 B5 D⁻¹ B5⁻¹ Γ5 (constant b, c; MG note Sec. IV.A): the
        /// default.
        ThroughD => ["Through_D"],
    }
}

keyword_enum! {
    /// What HMC does where the domain-wall multigrid fails even after its bootstraps.
    pub enum IfFailure {
        /// CG finishes the solve, with a warning (the default).
        Cg => ["CG"],
        /// The run ends with an error.
        Stop => ["Stop"],
    }
}

keyword_enum! {
    pub enum PreconditionerType {
        None => ["None", "No"],
        /// A Chebyshev polynomial of the operator (block `Chebyshev`).
        Chebyshev => ["Chebyshev"],
        /// The even-odd Pauli-Villars multigrid (block `MultiGrid`).
        Multigrid => ["MG", "MultiGrid", "Multi_Grid"],
    }
}

keyword_enum! {
    pub enum PrecisionType {
        Single => ["single", "float", "f32", "fp32", "float32", "binary32", "sp"],
        Double => ["double", "f64", "fp64", "float64", "binary64", "dp"],
    }
}

keyword_enum! {
    /// The precision of a solver: double, or mixed (single inside, corrected in double).
    pub enum SolverPrecision {
        Double => ["double", "f64", "fp64", "float64", "binary64", "dp"],
        Mixed => ["mixed", "mixed_precision", "single_double", "double_single", "fp32_fp64"],
    }
}

keyword_enum! {
    /// The prolongation of the domain-wall multigrid (the multigrid note, Sec. III).
    pub enum BasisChoice {
        /// One P for both factors, of the s and t-hat lifts; the quark factor coarsened as P† D P.
        Shared => ["shared"],
        /// P_q of the B s lifts for the quark factor, coarsened as P_q† D B⁻¹ P_q (B = b − cY),
        /// and P_v of the t-hat lifts for the Pauli-Villars factor.
        Split => ["split"],
    }
}

keyword_enum! {
    /// The precision of the coarse operators and solves of the multigrid.
    pub enum CoarsePrecision {
        /// The matrices in half precision and the solves in single precision.
        Half => ["half", "f16", "fp16", "float16", "binary16", "hp"],
        Single => ["single", "float", "f32", "fp32", "float32", "binary32", "sp"],
        Double => ["double", "f64", "fp64", "float64", "binary64", "dp"],
    }
}

keyword_enum! {
    /// How a device keeps the prolongation of the multigrid.
    pub enum BasisPrecision {
        Half => ["half", "f16", "fp16", "float16", "binary16", "hp"],
        Single => ["single", "float", "f32", "fp32", "float32", "binary32", "sp"],
    }
}

keyword_enum! {
    pub enum SourceType {
        /// A unit source at one site, twelve columns (color × spin).
        Local => ["Local", "Point"],
        /// Wilson and clover: smeared sources on the time slice of `source_position`, the
        /// wave function exp(−slope r^power), normalized (`slope`, `power`). Gauge dependent:
        /// see `GaugeFixing`.
        Exponential => ["Exponential"],
    }
}

keyword_enum! {
    pub(crate) enum GaugeFixingType {
        Coulomb => ["Coulomb"],
    }
}

keyword_enum! {
    pub enum SmootherType {
        /// A Chebyshev polynomial of Ã (domain-wall).
        Chebyshev => ["Chebyshev"],
        /// The Schwarz alternating procedure on the blocks (Wilson, clover).
        Sap => ["SAP", "Schwarz"],
        /// GMRES(m) on D (Wilson, clover).
        Gmres => ["GMRES"],
    }
}

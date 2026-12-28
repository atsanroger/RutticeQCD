//! HMC with any actions on several time scales: Bridge++'s `HMC_General` with the integrators
//! of its `Builder_Integrator`.

use super::dwf_multigrid::SolveRecord;
use super::{LinkField, Links, Mseries, SmearingCache};
use crate::{Field, Gauge};

/// An action in the molecular dynamics, on links of the kind `U` (on the host by default).
pub trait MdAction<U: LinkField = Field<f64, Gauge>> {
    /// The start of a trajectory: draw what the action draws (pseudofermions) for the
    /// links; returns its energy.
    fn langevin(&mut self, links: &Links<U>, rng: &mut Mseries) -> f64;
    /// The energy at the links.
    fn hamiltonian(&mut self, links: &Links<U>) -> f64;
    /// The force on the momenta.
    fn force(&mut self, links: &Links<U>) -> U;
    /// What the solves of the action have cost since the last time this was asked; None for
    /// an action without solves.
    fn take_cost(&mut self) -> Option<SolveCost> {
        None
    }
    /// The setup of the domain-wall multigrid in the solves of the action, if they use it.
    fn domain_wall_multigrid(&mut self) -> Option<&mut super::DwfMultigridSetup> {
        None
    }
}

/// What the solves of an action cost (`MdAction::take_cost`).
#[derive(Clone, Copy, Debug, Default)]
pub struct SolveCost {
    /// Solves: for the forces, the energies and the heat bath (a multi-shift solve is one; a
    /// pole solved on its own is one).
    pub solves: usize,
    /// Iterations of the solvers: CG, GCR on the even sites with the multigrid, the CG in
    /// single precision with mixed precision.
    pub iterations: usize,
    /// Seconds in the solves.
    pub seconds: f64,
    /// The multigrid: seconds of its setups and bootstraps, and of making P and the coarse
    /// parts for new links (both within `seconds`); how often those were made and reused.
    pub(crate) setup_seconds: f64,
    pub(crate) rebuild_seconds: f64,
    pub(crate) rebuilds: usize,
    pub(crate) reuses: usize,
    /// Solves the multigrid did not bring to the tolerance and CG finished.
    pub(crate) finished_by_cg: usize,
}

/// The scheme of every level.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Scheme {
    /// P(ε/2) [U(ε) P(ε)]… U(ε) P(ε/2).
    Leapfrog,
    /// P(λε) [U(ε/2) P((1−2λ)ε) U(ε/2) P(2λε)]… with P(λε) at the end (Omelyan, λ ≈ 0.193).
    Omelyan { lambda: f64 },
}

/// One action and the level of the integrator it is on.
pub struct Term<'a, U: LinkField = Field<f64, Gauge>> {
    pub level: usize,
    pub action: Box<dyn MdAction<U> + 'a>,
}

/// HMC with the actions `terms`, in the order Bridge++ lists them (it matters for the order
/// of the random numbers drawn: the momenta first, then the actions in this order).
pub struct Hmc<'a, U: LinkField = Field<f64, Gauge>> {
    pub terms: Vec<Term<'a, U>>,
    pub(crate) scheme: Scheme,
    /// Steps of each level.
    pub steps: Vec<usize>,
    /// Order of the Taylor series of exp(ε iP).
    pub exp_order: usize,
    pub trajectory_length: f64,
    pub metropolis: bool,
    /// The action at work, as an index of `terms`: for the message of a solve that fails.
    pub(crate) active: usize,
    /// `Worked::force` is computed, for the log.
    pub(crate) detail: bool,
    /// The force of each level at the current links.
    cache: Vec<Option<U>>,
    /// The smearings of the current links, shared by the actions.
    smeared: SmearingCache<U>,
}

/// The actions in their order, `active` set to the index of the one handed out.
fn working<'t, 'a, U: LinkField>(
    terms: &'t mut [Term<'a, U>],
    active: &'t mut usize,
) -> impl Iterator<Item = &'t mut (dyn MdAction<U> + 'a)> {
    terms.iter_mut().enumerate().map(move |(i, t)| {
        *active = i;
        &mut *t.action
    })
}

/// An action has made a force or its energy at the end of the trajectory, for the log.
pub(crate) struct Worked {
    /// The action, as an index of `Hmc::terms`.
    pub(crate) term: usize,
    /// ½|F|² of a force over all links, with `Hmc::detail`.
    pub(crate) force: Option<f64>,
    /// The solves of its domain-wall multigrid, where that keeps a record.
    pub(crate) solves: Vec<SolveRecord>,
}

pub(crate) type Watch<'w> = dyn FnMut(Worked) + 'w;

fn solves_of<U: LinkField>(action: &mut (dyn MdAction<U> + '_)) -> Vec<SolveRecord> {
    (action.domain_wall_multigrid()).map_or(Vec::new(), |m| m.take_records())
}

/// What one trajectory did.
#[derive(Clone, Debug)]
pub struct HmcTrajectory {
    /// ½|iP|² and the energy of each action, at the start and at the end.
    pub kinetic: [f64; 2],
    pub actions: Vec<[f64; 2]>,
    /// H(end) − H(start).
    pub delta_h: f64,
    /// The number compared with exp(−ΔH) (−1 without the Metropolis test).
    pub random: f64,
    pub accepted: bool,
    /// The plaquette at the end of the trajectory and after the test.
    pub plaquette_trial: f64,
    pub plaquette: f64,
}

/// What `Hmc::reversibility` found.
#[derive(Clone, Debug)]
pub struct Reversibility {
    /// ΔH of the trajectory.
    pub delta_h: f64,
    /// H after the trajectory and back − H at the start: zero for a reversible integrator.
    pub(crate) delta_h_back: f64,
    /// The largest difference of a real of the links, and of the momenta, from the start.
    pub(crate) max_link: f64,
    pub(crate) max_momentum: f64,
}

impl<'a, U: LinkField> Hmc<'a, U> {
    pub fn new(
        terms: Vec<Term<'a, U>>,
        scheme: Scheme,
        steps: Vec<usize>,
        exp_order: usize,
        trajectory_length: f64,
    ) -> Self {
        assert!(
            terms.iter().all(|t| t.level < steps.len()),
            "a level without steps"
        );
        let levels = steps.len();
        Self {
            terms,
            scheme,
            steps,
            exp_order,
            trajectory_length,
            metropolis: true,
            active: 0,
            detail: false,
            cache: (0..levels).map(|_| None).collect(),
            smeared: SmearingCache::new(),
        }
    }

    fn invalidate(&mut self) {
        self.forget_forces();
        self.smeared.clear();
    }

    /// The forces kept for the next step, not needed for an energy: the solves of the energies to
    /// their small tolerance have the memory of these fields.
    fn forget_forces(&mut self) {
        self.cache.iter_mut().for_each(|c| *c = None);
    }

    /// P ← P + ε F_ℓ(U).
    fn update_p(&mut self, level: usize, eps: f64, p: &mut U, u: &U, watch: &mut Watch<'_>) {
        if self.cache[level].is_none() {
            // The solves of the domain-wall multigrid have the memory of the other levels' forces.
            let crowded = self
                .terms
                .iter_mut()
                .any(|t| t.level == level && t.action.domain_wall_multigrid().is_some());
            let aside: Vec<_> = match crowded {
                true => self.cache.iter_mut().map(Option::take).collect(),
                false => Vec::new(),
            }
            .into_iter()
            .map(|f| f.map(U::set_aside))
            .collect();
            // The sum made after the first force, not during its solves.
            let mut sum: Option<U> = None;
            let links = Links::new(u, &self.smeared);
            for (i, t) in self.terms.iter_mut().enumerate() {
                if t.level != level {
                    continue;
                }
                self.active = i;
                let f = t.action.force(&links);
                watch(Worked {
                    term: i,
                    force: self.detail.then(|| f.kinetic_energy()),
                    solves: solves_of(&mut *t.action),
                });
                sum.get_or_insert_with(|| u.zeros_like())
                    .add_scaled(1.0, &f);
            }
            for (kept, back) in self.cache.iter_mut().zip(aside) {
                *kept = back.map(|back| back());
            }
            self.cache[level] = Some(sum.unwrap_or_else(|| u.zeros_like()));
        }
        let f = self.cache[level].as_ref().expect("just computed");
        p.add_scaled(eps, f);
    }

    /// Level `level` over the time `tau`.
    fn evolve(&mut self, level: usize, tau: f64, p: &mut U, u: &mut U, watch: &mut Watch<'_>) {
        if level == self.steps.len() {
            u.exp_update(tau, p, self.exp_order);
            self.invalidate();
            return;
        }
        let n = self.steps[level];
        if n == 0 {
            return;
        }
        let eps = tau / n as f64;
        match self.scheme {
            Scheme::Leapfrog => {
                self.update_p(level, 0.5 * eps, p, u, watch);
                for i in 1..=n {
                    self.evolve(level + 1, eps, p, u, watch);
                    if i < n {
                        self.update_p(level, eps, p, u, watch);
                    }
                }
                self.update_p(level, 0.5 * eps, p, u, watch);
            }
            Scheme::Omelyan { lambda } => {
                self.update_p(level, eps * lambda, p, u, watch);
                for i in 1..=n {
                    self.evolve(level + 1, eps * 0.5, p, u, watch);
                    self.update_p(level, eps * (1.0 - 2.0 * lambda), p, u, watch);
                    self.evolve(level + 1, eps * 0.5, p, u, watch);
                    if i < n {
                        self.update_p(level, eps * lambda * 2.0, p, u, watch);
                    }
                }
                self.update_p(level, eps * lambda, p, u, watch);
            }
        }
    }

    /// The reversibility of the molecular dynamics from `u` (which is not changed): momenta and
    /// pseudofermions drawn as for a trajectory, the trajectory, P → −P, the trajectory again,
    /// P → −P. A reversible integrator is back at (U, P) and at H, to rounding and the tolerance
    /// of the solves; the initial guess of the force solves (`Chrono`) breaks it at the level of
    /// that tolerance.
    pub(crate) fn reversibility(&mut self, u: &U, rng: &mut Mseries) -> Reversibility {
        let lat = u.lattice().clone();
        let mut trial = u.duplicate();
        self.invalidate();
        let mut p = U::draw_momenta(&lat, rng);
        let p0 = p.duplicate();
        let energy = |hmc: &mut Self, links: &U, p: &U| -> f64 {
            let l = Links::new(links, &hmc.smeared);
            p.kinetic_energy()
                + working(&mut hmc.terms, &mut hmc.active)
                    .map(|a| a.hamiltonian(&l))
                    .sum::<f64>()
        };
        let h0 = {
            let links = Links::new(&trial, &self.smeared);
            p.kinetic_energy()
                + working(&mut self.terms, &mut self.active)
                    .map(|a| a.langevin(&links, rng))
                    .sum::<f64>()
        };
        self.evolve(0, self.trajectory_length, &mut p, &mut trial, &mut |_| {});
        let h1 = energy(self, &trial, &p);
        let flip = |p: &mut U| {
            let q = p.duplicate();
            p.add_scaled(-2.0, &q);
        };
        flip(&mut p);
        self.evolve(0, self.trajectory_length, &mut p, &mut trial, &mut |_| {});
        flip(&mut p);
        let h2 = energy(self, &trial, &p);
        for multigrid in self
            .terms
            .iter_mut()
            .filter_map(|t| t.action.domain_wall_multigrid())
        {
            multigrid.end_trajectory();
        }
        let worst = |a: &U, b: &U| {
            a.to_host()
                .as_slice()
                .iter()
                .zip(b.to_host().as_slice())
                .fold(0.0f64, |m, (x, y)| m.max((x - y).abs()))
        };
        self.invalidate();
        Reversibility {
            delta_h: h1 - h0,
            delta_h_back: h2 - h0,
            max_link: worst(&trial, u),
            max_momentum: worst(&p, &p0),
        }
    }

    /// One trajectory from `u`, which becomes the new configuration if it is accepted.
    pub fn trajectory(&mut self, u: &mut U, rng: &mut Mseries) -> HmcTrajectory {
        self.trajectory_watched(u, rng, &mut |_| {})
    }

    /// `trajectory`, `watch` told of every force and energy as soon as it is there.
    pub(crate) fn trajectory_watched(
        &mut self,
        u: &mut U,
        rng: &mut Mseries,
        watch: &mut Watch<'_>,
    ) -> HmcTrajectory {
        let lat = u.lattice().clone();
        // The links of the start on the host (on the CPU, a copy) for a rejected trajectory:
        // the trajectory evolves `u` itself, so that the device holds one field of links.
        let start = u.to_host();
        let trial = u;
        self.invalidate();
        let mut p = U::draw_momenta(&lat, rng);
        let k0 = p.kinetic_energy();
        let a0: Vec<f64> = {
            let links = Links::new(trial, &self.smeared);
            working(&mut self.terms, &mut self.active)
                .map(|a| a.langevin(&links, rng))
                .collect()
        };
        self.evolve(0, self.trajectory_length, &mut p, trial, watch);
        self.forget_forces();
        let k1 = p.kinetic_energy();
        drop(p);
        let a1: Vec<f64> = {
            let links = Links::new(trial, &self.smeared);
            working(&mut self.terms, &mut self.active)
                .enumerate()
                .map(|(term, a)| {
                    let energy = a.hamiltonian(&links);
                    if let Some(multigrid) = a.domain_wall_multigrid() {
                        multigrid.end_trajectory();
                    }
                    watch(Worked {
                        term,
                        force: None,
                        solves: solves_of(a),
                    });
                    energy
                })
                .collect()
        };
        let h0 = k0 + a0.iter().sum::<f64>();
        let h1 = k1 + a1.iter().sum::<f64>();
        let delta_h = h1 - h0;
        let random = if self.metropolis { rng.uniform() } else { -1.0 };
        let accepted = random <= (-delta_h).exp();
        let plaquette_trial = trial.plaquette();
        if !accepted {
            *trial = U::from_host(&start);
        }
        HmcTrajectory {
            kinetic: [k0, k1],
            actions: a0.into_iter().zip(a1).map(|(a, b)| [a, b]).collect(),
            delta_h,
            random,
            accepted,
            plaquette_trial,
            plaquette: trial.plaquette(),
        }
    }
}

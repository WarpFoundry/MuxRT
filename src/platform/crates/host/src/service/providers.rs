//! Which provider activations each loaded worker owns, and their retirement with the worker.
//!
//! A worker process hosts every provider its plan binds. The service admits them in dependency
//! order when the worker reports `Loaded`, keyed `plan/provider` because two plans may bind the
//! same provider ID in different processes. When the service stops tracking a worker - fault,
//! unload, park or a denied launch - the process and everything it held are gone, so each of
//! its providers is retired and then finished, dependents first.
#[cfg(test)]
use plugin_core::retire::State;
use plugin_core::{activation::Activation, retire::Registry};
use std::collections::BTreeSet;

/// The providers a freshly loaded worker serves, with the activation that owns them.
pub(super) struct Admission {
    pub activation: Activation,
    pub order: Vec<(String, Vec<String>)>,
}

#[derive(Default)]
pub(super) struct Providers {
    registry: Registry,
    live: BTreeSet<usize>,
}

fn key(plan: usize, provider: &str) -> String {
    format!("{plan}/{provider}")
}

impl Providers {
    /// Record a loaded worker's providers. A plan admitted again replaces its old activation.
    pub fn admit(&mut self, plan: usize, admission: Admission) -> anyhow::Result<()> {
        self.release(plan);
        let order: Vec<(String, Vec<String>)> = admission
            .order
            .iter()
            .map(|(id, needs)| (key(plan, id), needs.iter().map(|n| key(plan, n)).collect()))
            .collect();
        self.registry.admit_plan(&order, admission.activation)?;
        self.live.insert(plan);
        Ok(())
    }

    /// Retire the providers of every admitted plan whose worker the service no longer tracks.
    pub fn reconcile(&mut self, tracked: impl Fn(usize) -> bool) {
        let gone: Vec<usize> = self.live.iter().copied().filter(|&p| !tracked(p)).collect();
        for plan in gone {
            self.release(plan);
        }
    }

    /// The worker of `plan` has exited: retire its providers and finish them, dependents first.
    fn release(&mut self, plan: usize) {
        if !self.live.remove(&plan) {
            return;
        }
        let prefix = key(plan, "");
        let owned: Vec<String> = self
            .registry
            .unreleased()
            .into_iter()
            .filter(|id| id.starts_with(&prefix))
            .map(str::to_owned)
            .collect();
        for id in &owned {
            // Retiring is idempotent; a provider already pulled in by a dependency is skipped.
            let _ = self.registry.retire(id);
        }
        // The process is gone, so nothing is held; dependents finish before what they used.
        let mut pending = owned;
        while !pending.is_empty() {
            let before = pending.len();
            pending.retain(|id| self.registry.finish(id).is_err());
            if pending.len() == before {
                break;
            }
        }
    }

    #[cfg(test)]
    fn state(&self, plan: usize, provider: &str) -> Option<State> {
        self.registry.state(&key(plan, provider))
    }

    #[cfg(test)]
    fn unreleased(&self) -> Vec<&str> {
        self.registry.unreleased()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn admission(pid: u32) -> Admission {
        Admission {
            activation: Activation::new(pid, 1),
            order: vec![
                ("encoder".into(), vec![]),
                ("prep".into(), vec!["encoder".into()]),
            ],
        }
    }

    #[test]
    fn providers_of_an_untracked_worker_retire_together() {
        let mut providers = Providers::default();
        providers.admit(0, admission(10)).unwrap();
        providers.admit(1, admission(11)).unwrap();
        assert_eq!(providers.state(0, "prep"), Some(State::Active));
        providers.reconcile(|plan| plan == 1);
        assert_eq!(providers.state(0, "encoder"), Some(State::Retired));
        assert_eq!(providers.state(0, "prep"), Some(State::Retired));
        assert_eq!(providers.unreleased(), ["1/encoder", "1/prep"]);
    }

    #[test]
    fn reloading_a_plan_replaces_its_activation() {
        let mut providers = Providers::default();
        providers.admit(0, admission(10)).unwrap();
        providers.admit(0, admission(12)).unwrap();
        assert_eq!(
            providers.registry.activation("0/prep"),
            Some(Activation::new(12, 1))
        );
        assert_eq!(providers.unreleased().len(), 2);
    }

    #[test]
    fn a_rejected_order_admits_nothing() {
        let mut providers = Providers::default();
        let broken = Admission {
            activation: Activation::new(10, 1),
            order: vec![("prep".into(), vec!["encoder".into()])],
        };
        assert!(providers.admit(0, broken).is_err());
        assert!(providers.unreleased().is_empty());
        providers.reconcile(|_| false);
    }
}

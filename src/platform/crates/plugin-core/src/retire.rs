//! Retirement of activations that depend on a provider which is replaced or has failed.
//!
//! Providers bind to slots, and a provider can require another slot to be bound with a given
//! contract (`Export::requires_slots`). When a provider goes away, everything that was bound
//! relying on it goes with it, transitively. [`Registry`] tracks that, and moves each activation
//! `Active -> Retiring -> Retired`. An activation leaves `Retiring` only after it confirms that
//! its calls, resources and child instances are gone. Nothing else changes state.
//!
//! The registry is touched at load and retire time. The worker's per-call path never reads it.
use crate::activation::Activation;
use anyhow::{bail, ensure, Result};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Lifecycle of one activation inside the registry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    /// Validated and live.
    Active,
    /// Being torn down. It accepts no new work and still owns what it has not released.
    Retiring,
    /// Fully released and removed from dependency lookups.
    Retired,
}

/// What a retiring activation still holds. All three must be clear before it is retired.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Holds {
    pub calls: u32,
    pub resources: u32,
    pub children: u32,
}

impl Holds {
    pub fn is_clear(&self) -> bool {
        *self == Holds::default()
    }
}

#[derive(Debug)]
struct Entry {
    activation: Activation,
    state: State,
    depends_on: BTreeSet<String>,
    holds: Holds,
}

/// Provider IDs mapped to the live activation that owns them, and what each depends on.
#[derive(Debug, Default)]
pub struct Registry {
    entries: BTreeMap<String, Entry>,
}

impl Registry {
    /// Admit a provider. Its dependencies must already be `Active`, so no cycle can form and no
    /// activation is ever live on top of one that is going away. A failure leaves the registry
    /// unchanged.
    pub fn admit(
        &mut self,
        provider: &str,
        activation: Activation,
        depends_on: &[&str],
    ) -> Result<()> {
        ensure!(
            !self
                .entries
                .get(provider)
                .is_some_and(|e| e.state != State::Retired),
            "provider {provider} is already registered"
        );
        for dependency in depends_on {
            match self.entries.get(*dependency).map(|e| e.state) {
                Some(State::Active) => {}
                Some(state) => {
                    bail!("provider {provider} depends on {dependency}, which is {state:?}")
                }
                None => bail!("provider {provider} depends on unknown provider {dependency}"),
            }
        }
        self.entries.insert(
            provider.to_owned(),
            Entry {
                activation,
                state: State::Active,
                depends_on: depends_on.iter().map(|d| (*d).to_owned()).collect(),
                holds: Holds::default(),
            },
        );
        Ok(())
    }

    pub fn state(&self, provider: &str) -> Option<State> {
        self.entries.get(provider).map(|e| e.state)
    }

    pub fn activation(&self, provider: &str) -> Option<Activation> {
        self.entries.get(provider).map(|e| e.activation)
    }

    /// Record what an activation holds so it cannot be retired while in use.
    pub fn set_holds(&mut self, provider: &str, holds: Holds) -> Result<()> {
        match self.entries.get_mut(provider) {
            Some(entry) => {
                entry.holds = holds;
                Ok(())
            }
            None => bail!("unknown provider {provider}"),
        }
    }

    /// Every provider that depends on `provider`, directly or through others, nearest first.
    pub fn dependents(&self, provider: &str) -> Vec<String> {
        let mut seen = BTreeSet::from([provider.to_owned()]);
        let mut order = Vec::new();
        let mut queue = VecDeque::from([provider.to_owned()]);
        while let Some(current) = queue.pop_front() {
            for (id, entry) in &self.entries {
                if entry.state != State::Retired
                    && entry.depends_on.contains(&current)
                    && seen.insert(id.clone())
                {
                    order.push(id.clone());
                    queue.push_back(id.clone());
                }
            }
        }
        order
    }

    /// Start retiring `provider` and everything that depends on it. Returns the providers that
    /// newly entered `Retiring`, the failed one first. Already retiring or retired ones are
    /// not repeated, so calling this twice for one failure is harmless.
    pub fn retire(&mut self, provider: &str) -> Result<Vec<String>> {
        ensure!(
            self.entries.contains_key(provider),
            "unknown provider {provider}"
        );
        let mut closure = vec![provider.to_owned()];
        closure.extend(self.dependents(provider));
        let mut started = Vec::new();
        for id in closure {
            let entry = self
                .entries
                .get_mut(&id)
                .expect("closure holds known providers");
            if entry.state == State::Active {
                entry.state = State::Retiring;
                started.push(id);
            }
        }
        Ok(started)
    }

    /// Finish retiring one provider once it has released everything it held. Dependents must
    /// have finished first, so nothing is removed from under something that still uses it.
    pub fn finish(&mut self, provider: &str) -> Result<()> {
        let Some(entry) = self.entries.get(provider) else {
            bail!("unknown provider {provider}");
        };
        ensure!(
            entry.state == State::Retiring,
            "provider {provider} is not retiring"
        );
        ensure!(
            entry.holds.is_clear(),
            "provider {provider} still holds {:?}",
            entry.holds
        );
        if let Some(blocker) = self
            .dependents(provider)
            .into_iter()
            .find(|id| self.entries[id].state != State::Retired)
        {
            bail!("provider {provider} cannot finish before its dependent {blocker}");
        }
        self.entries.get_mut(provider).expect("checked above").state = State::Retired;
        Ok(())
    }

    /// Admit every provider of a plan in dependency order. Nothing is admitted if any fails.
    pub fn admit_plan(
        &mut self,
        order: &[(String, Vec<String>)],
        activation: Activation,
    ) -> Result<()> {
        let mut admitted = Vec::new();
        for (id, needs) in order {
            let needs: Vec<&str> = needs.iter().map(String::as_str).collect();
            if let Err(error) = self.admit(id, activation, &needs) {
                for done in admitted.into_iter().rev() {
                    self.entries.remove(&done);
                }
                return Err(error);
            }
            admitted.push(id.clone());
        }
        Ok(())
    }

    /// Replace a provider: its dependents retire with it. The replacement can be admitted once
    /// the old provider has finished.
    pub fn replace(&mut self, provider: &str) -> Result<Vec<String>> {
        self.retire(provider)
    }

    /// Providers still live or going away, i.e. not yet fully released.
    pub fn unreleased(&self) -> Vec<&str> {
        self.entries
            .iter()
            .filter(|(_, e)| e.state != State::Retired)
            .map(|(id, _)| id.as_str())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn a(pid: u32) -> Activation {
        Activation::new(pid, u64::from(pid) * 10)
    }

    /// base <- middle <- top, and `side` depends on nothing.
    fn chain() -> Registry {
        let mut r = Registry::default();
        r.admit("base", a(1), &[]).unwrap();
        r.admit("middle", a(2), &["base"]).unwrap();
        r.admit("top", a(3), &["middle"]).unwrap();
        r.admit("side", a(4), &[]).unwrap();
        r
    }

    #[test]
    fn a_failed_provider_retires_everything_that_depends_on_it_transitively() {
        let mut r = chain();
        assert_eq!(r.retire("base").unwrap(), ["base", "middle", "top"]);
        for id in ["base", "middle", "top"] {
            assert_eq!(r.state(id), Some(State::Retiring), "{id}");
        }
        assert_eq!(
            r.state("side"),
            Some(State::Active),
            "an unrelated provider stays live"
        );
    }

    #[test]
    fn retiring_a_leaf_leaves_its_dependencies_alone() {
        let mut r = chain();
        assert_eq!(r.retire("top").unwrap(), ["top"]);
        assert_eq!(r.state("middle"), Some(State::Active));
        assert_eq!(r.state("base"), Some(State::Active));
    }

    #[test]
    fn retiring_twice_does_not_repeat_work() {
        let mut r = chain();
        assert_eq!(r.retire("middle").unwrap(), ["middle", "top"]);
        assert!(r.retire("middle").unwrap().is_empty());
        assert!(r.retire("top").unwrap().is_empty());
    }

    #[test]
    fn nothing_is_removed_until_calls_resources_and_children_are_released() {
        let mut r = chain();
        r.retire("top").unwrap();
        for holds in [
            Holds {
                calls: 1,
                ..Holds::default()
            },
            Holds {
                resources: 2,
                ..Holds::default()
            },
            Holds {
                children: 1,
                ..Holds::default()
            },
        ] {
            r.set_holds("top", holds).unwrap();
            let error = r.finish("top").unwrap_err();
            assert!(format!("{error:#}").contains("still holds"), "{holds:?}");
            assert_eq!(r.state("top"), Some(State::Retiring));
        }
        r.set_holds("top", Holds::default()).unwrap();
        r.finish("top").unwrap();
        assert_eq!(r.state("top"), Some(State::Retired));
    }

    #[test]
    fn a_provider_cannot_finish_before_the_ones_that_depend_on_it() {
        let mut r = chain();
        r.retire("base").unwrap();
        let error = r.finish("base").unwrap_err();
        assert!(format!("{error:#}").contains("before its dependent middle"));
        r.finish("top").unwrap();
        r.finish("middle").unwrap();
        r.finish("base").unwrap();
        assert_eq!(r.unreleased(), ["side"]);
    }

    #[test]
    fn finishing_something_that_is_not_retiring_is_refused() {
        let mut r = chain();
        assert!(r.finish("side").is_err());
        assert!(r.finish("nope").is_err());
    }

    #[test]
    fn nothing_new_can_depend_on_a_provider_that_is_going_away() {
        let mut r = chain();
        r.retire("base").unwrap();
        let error = r.admit("late", a(9), &["base"]).unwrap_err();
        assert!(format!("{error:#}").contains("Retiring"));
        assert!(r.admit("late", a(9), &["ghost"]).is_err());
        assert_eq!(
            r.state("late"),
            None,
            "a rejected admission leaves no trace"
        );
    }

    #[test]
    fn a_replacement_is_admitted_only_after_the_old_provider_is_fully_released() {
        let mut r = chain();
        r.replace("base").unwrap();
        assert!(
            r.admit("base", a(7), &[]).is_err(),
            "the old base has not finished"
        );
        for id in ["top", "middle", "base"] {
            r.finish(id).unwrap();
        }
        r.admit("base", a(7), &[]).unwrap();
        r.admit("middle", a(8), &["base"]).unwrap();
        assert_eq!(
            r.activation("base"),
            Some(a(7)),
            "the new activation replaced the old one"
        );
        assert_eq!(r.state("middle"), Some(State::Active));
    }

    #[test]
    fn a_whole_plan_is_admitted_or_none_of_it() {
        let mut r = Registry::default();
        r.admit("taken", a(9), &[]).unwrap();
        let order = vec![
            ("encoder".to_string(), vec![]),
            ("prep".to_string(), vec!["encoder".to_string()]),
            ("taken".to_string(), vec![]),
        ];
        assert!(r.admit_plan(&order, a(1)).is_err());
        assert_eq!(
            r.state("encoder"),
            None,
            "the half-admitted plan was rolled back"
        );
        assert_eq!(r.state("prep"), None);
        assert_eq!(
            r.state("taken"),
            Some(State::Active),
            "an existing provider is untouched"
        );
        r.admit_plan(&order[..2], a(1)).unwrap();
        assert_eq!(r.retire("encoder").unwrap(), ["encoder", "prep"]);
    }

    #[test]
    fn a_duplicate_live_provider_is_rejected() {
        let mut r = chain();
        assert!(r.admit("side", a(5), &[]).is_err());
    }

    #[test]
    fn a_diamond_retires_each_provider_once() {
        let mut r = Registry::default();
        r.admit("root", a(1), &[]).unwrap();
        r.admit("left", a(2), &["root"]).unwrap();
        r.admit("right", a(3), &["root"]).unwrap();
        r.admit("join", a(4), &["left", "right"]).unwrap();
        let started = r.retire("root").unwrap();
        assert_eq!(started.len(), 4);
        assert_eq!(started.iter().filter(|id| *id == "join").count(), 1);
        assert_eq!(started[0], "root");
    }
}

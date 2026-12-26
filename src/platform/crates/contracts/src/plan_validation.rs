//! Structural deployment checks shared by the direct SDK and service admission.
//! Device availability and the free memory at dispatch time are checked by their owners.
use crate::{Catalog, MemoryBacking, Plan};
use anyhow::{ensure, Context, Result};
use std::collections::{BTreeMap, BTreeSet};

impl Plan {
    /// Resolve package constraints before invoking device or profiler code.
    pub fn validate_stage_placement(&self, catalog: &Catalog) -> Result<()> {
        for task in &self.open_batch {
            ensure!(self.tasks.contains(task) && self.step_batch.get(task).is_some_and(|width| *width > 1)
                && !self.batch.contains_key(task) && self.execution_tiers.is_empty()
                && self.batch_resident_mib.is_empty(),
                "open_batch requires independent step batching without terminal tiers or resident grants");
        }
        for (task, width) in &self.open_batch_limit {
            ensure!(
                self.open_batch.contains(task) && (1..=self.step_batch_limit(task)).contains(width),
                "open_batch_limit requires an open_batch task and a width within its step_batch limit"
            );
        }
        for (task, range) in &self.open_batch_expand {
            ensure!(
                self.open_batch_limit.get(task).is_some_and(|width|
                    *width >= 2 && *width < self.step_batch_limit(task))
                    && crate::valid_input_pointer(&range.pointer)
                    && range.min_items <= range.max_items,
                "open_batch_expand requires a smaller batched opening limit and a valid input range"
            );
        }
        ensure!(
            self.opening_slack_us
                .keys()
                .all(|task| self.open_batch_expand.contains_key(task)),
            "opening_slack_us requires a matching open_batch_expand range"
        );
        for (task, rule) in &self.open_batch_work {
            ensure!(
                !rule.pack || !rule.padded,
                "packed openings require additive work"
            );
            ensure!(
                self.tasks.contains(task)
                    && (self.batch.get(task).is_some_and(|w| *w > 1)
                        || self.open_batch.contains(task))
                    && crate::valid_input_pointer(&rule.pointer),
                "open_batch_work requires a batchable opening task and a valid input pointer"
            );
        }
        for (task, pointer) in &self.opening_timing_input {
            ensure!(
                self.tasks.contains(task)
                    && !self.open_batch.contains(task)
                    && self.batch.get(task).is_none_or(|width| *width <= 1)
                    && crate::valid_input_pointer(pointer),
                "opening_timing_input requires an unbatched opening task and a valid input pointer"
            );
        }
        for (task, pointer) in &self.service_timing_budget {
            ensure!(
                self.opening_timing_input.contains_key(task)
                    && crate::valid_input_pointer(pointer)
                    && self.opening_timing_input[task] != *pointer,
                "service_timing_budget requires a distinct budget pointer and opening_timing_input"
            );
        }
        self.validate_state_spec()?;
        self.validate_execution_plan()?;
        self.placed_composition(catalog).map(drop)
    }

    /// The providers this plan binds on its catalog placement, each with the providers it
    /// depends on, in dependency order: a provider comes after everything it needs.
    pub fn provider_order(&self, catalog: &Catalog) -> Result<Vec<(String, Vec<String>)>> {
        let (input, plan) = self.placed_composition(catalog)?;
        input.dependencies(&plan)
    }

    fn placed_composition(
        &self,
        catalog: &Catalog,
    ) -> Result<(
        plugin_core::composition::Input,
        plugin_core::composition::Plan,
    )> {
        let backing = if self.stage_composition.is_some() && self.fixed_memory.is_some() {
            MemoryBacking::fixed(
                catalog.pool_domain(self.compute.first().context("missing compute queue")?)?,
            )
        } else {
            MemoryBacking::Unmanaged
        };
        let queues = self
            .compute
            .iter()
            .filter_map(|q| Some((q.clone(), catalog.compute_devices.get(q)?.provider.clone())))
            .collect();
        self.compose(backing, &queues)
    }

    /// Check the selected providers and their startup probes for a known backing protocol.
    pub fn validate_stage_backing(&self, backing: MemoryBacking) -> Result<()> {
        self.plan_composition(backing, &BTreeMap::new()).map(drop)
    }

    /// Plan the worker's whole composition: its roles, the release's stages and the device
    /// provider serving each compute queue (`queue -> provider`, where the catalog names one).
    ///
    /// The three are one declaration, so a single planner binds them, checks contracts and
    /// devices, and rejects a role that lacks its probe.
    pub fn plan_composition(
        &self,
        backing: MemoryBacking,
        queues: &BTreeMap<String, String>,
    ) -> Result<plugin_core::composition::Plan> {
        self.compose(backing, queues).map(|(_, plan)| plan)
    }

    fn compose(
        &self,
        backing: MemoryBacking,
        queues: &BTreeMap<String, String>,
    ) -> Result<(
        plugin_core::composition::Input,
        plugin_core::composition::Plan,
    )> {
        plugin_core::legacy::check_entrypoint_owners(
            &self.options,
            self.stage_composition
                .iter()
                .flat_map(|composition| composition.provider_ids()),
        )?;
        let mut input = plugin_core::legacy::input(
            &self.options,
            self.result_encoder.as_deref(),
            &self.plugin_warmups,
            &self.compute,
        );
        if let Some(composition) = &self.stage_composition {
            input = input.merge(composition.to_input())?;
        }
        plugin_core::devices::bind(&mut input, queues, &self.compute)?;
        let plan = input.plan(&self.compute)?;
        crate::validate_probe_cases(
            &self.plugin_warmup_cases,
            &self.plugin_warmups,
            self.stage_composition.as_ref(),
        )?;
        if let Some(composition) = &self.stage_composition {
            let mut stages = plan.bindings.clone();
            stages.remove(plugin_core::legacy::WORKER_NODE);
            stages.remove(plugin_core::devices::NODE);
            composition.check_bound(&stages, &self.plugin_warmups, backing)?;
        }
        Ok((input, plan))
    }

    pub fn validate_resources(&self, catalog: &Catalog) -> Result<()> {
        let id = &self.id;
        ensure!(
            !self.compute.is_empty(),
            "missing compute queue in plan {id}"
        );
        self.validate_stage_placement(catalog)?;
        if !self.execution_tiers.is_empty() {
            let domain = catalog.pool_domain(&self.compute[0])?;
            ensure!(
                domain.is_some_and(|d| self.valid_tiers_on_domain(d)),
                "invalid execution tiers in plan {id}"
            );
        }
        ensure!(
            self.valid_batch_workspace(),
            "invalid batch workspace in plan {id}"
        );
        ensure!(
            self.valid_input_workspace(),
            "invalid input workspace in plan {id}"
        );

        if self.fixed_memory.is_some() {
            ensure!(
                self.compute.len() == 1 && self.max_sessions.is_some(),
                "fixed plan {id} requires one compute queue and a finite max_sessions"
            );
            ensure!(
                self.fixed_peak().values().all(|n| *n < u64::MAX),
                "fixed plan {id} exceeds representable memory"
            );
        }
        let uses_domain =
            |domain: &str| self.compute.iter().any(|q| catalog.uses_domain(q, domain));
        for (width, budget) in &self.batch_resident_mib {
            ensure!(
                *width > 1
                    && self.batch.values().any(|max| width <= max)
                    && !budget.is_empty()
                    && budget.iter().all(|(d, n)| *n > 0 && uses_domain(d)),
                "invalid resident budget for batch width {width} in plan {id}"
            );
        }
        let mut seen = BTreeSet::new();
        for domain in &self.lazy_session_domains {
            ensure!(
                self.session_mib.contains_key(domain) && seen.insert(domain),
                "invalid lazy session domain {domain} in plan {id}"
            );
        }
        for domain in self.cache_growth_mib.keys() {
            ensure!(
                self.resident_mib.contains_key(domain) && uses_domain(domain),
                "invalid cache growth domain {domain} in plan {id}"
            );
        }
        for (phase, budget) in &self.phase_work_mib {
            ensure!(
                budget.iter().all(|(domain, size)| self
                    .work_mib
                    .get(domain)
                    .is_some_and(|limit| size <= limit)),
                "invalid phase workspace for {phase} in plan {id}"
            );
        }
        Ok(())
    }
}

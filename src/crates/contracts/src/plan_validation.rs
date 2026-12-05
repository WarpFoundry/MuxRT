//! Structural deployment checks shared by the direct SDK and service admission.
//! Device availability and the free memory at dispatch time are checked by their owners.
use crate::{Catalog, Plan};
use anyhow::{ensure, Result};
use std::collections::BTreeSet;

impl Plan {
    pub fn validate_resources(&self, catalog: &Catalog) -> Result<()> {
        let id = &self.id;
        if let Some(composition) = &self.stage_composition {
            composition.activation(&self.compute, &self.plugin_warmups)?;
        }
        ensure!(
            !self.compute.is_empty(),
            "missing compute queue in plan {id}"
        );
        if !self.execution_tiers.is_empty() {
            let domain = catalog.cuda_pool_domain(&self.compute[0])?;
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

//! Share the selected Python imports between profiling and launch. Product
//! composition owns the installed namespace and can reject a missing provider
//! before a worker process starts. Direct hosts need not install a product.
use anyhow::{Context, Result};
use contracts::Plan;
use std::sync::OnceLock;

type ModuleCheck = fn(&str) -> Result<()>;
static CHECK: OnceLock<ModuleCheck> = OnceLock::new();

/// Register the product's installed-module policy once during host setup.
/// As with adapter tool registration, the first registration wins.
pub fn install_module_check(check: ModuleCheck) {
    let _ = CHECK.set(check);
}

pub(crate) fn check(plan: &Plan) -> Result<()> {
    let Some(check) = CHECK.get() else {
        return Ok(());
    };
    let mut modules = adapter_modules(plan).context("invalid worker plugin declarations")?;
    append_stages(plan, &mut modules)?;
    for module in modules {
        check(&module)?;
    }
    Ok(())
}

/// Modules the worker imports from its own interpreter, read through the typed exports.
/// `None` when the legacy declarations do not parse.
pub(crate) fn adapter_modules(plan: &Plan) -> Option<Vec<String>> {
    let exported =
        plugin_core::legacy::exports(&plan.options, plan.result_encoder.as_deref()).ok()?;
    Some(
        exported
            .iter()
            .filter(|d| {
                d.provider.is_none()
                    && (d.source == plugin_core::legacy::Source::Installed
                        || d.contract.name == "result.encoder")
            })
            .filter_map(|d| d.module().map(str::to_owned))
            .collect(),
    )
}

pub(crate) fn append_stages(plan: &Plan, modules: &mut Vec<String>) -> Result<()> {
    if let (Some(entries), Some(stages)) = (
        plan.options["stage_entrypoints"].as_object(),
        &plan.stage_composition,
    ) {
        for slots in stages.resolve(&plan.compute)?.into_values() {
            for provider in slots.into_values() {
                if let Some(entry) = entries
                    .get(&provider)
                    .filter(|e| e["source"] == "installed")
                {
                    let (module, _) = entry["entrypoint"]
                        .as_str()
                        .and_then(|s| s.split_once(':'))
                        .with_context(|| {
                            format!("missing installed stage entrypoint for {provider}")
                        })?;
                    if !modules.iter().any(|m| m == module) {
                        modules.push(module.to_owned());
                    }
                }
            }
        }
    }
    Ok(())
}

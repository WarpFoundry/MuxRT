//! Validate step-program load evidence against the host's physical allocation.
use anyhow::{ensure, Context, Result};
use contracts::{Memory, Plan};
use serde_json::Value;

/// Legacy receipts omit the domain. Infer it only from a pinned pool or an
/// unambiguous grant. Never add separate physical domains into one budget.
fn program_domain<'a>(peak: &'a Memory, pool: Option<&str>, memory: &Value) -> Result<&'a str> {
    let declared = memory
        .get("domain")
        .map(|v| v.as_str().context("invalid program memory domain"))
        .transpose()?;
    if let (Some(pinned), Some(reported)) = (pool, declared) {
        ensure!(
            pinned == reported,
            "program memory domain differs from fixed pool"
        );
    }
    if let Some(domain) = pool.or(declared) {
        return peak
            .get_key_value(domain)
            .map(|(key, _)| key.as_str())
            .context("program memory domain has no grant");
    }
    let mut domains = peak.iter().filter(|(_, n)| **n > 0);
    let (domain, _) = domains
        .next()
        .context("program has no funded memory domain")?;
    ensure!(
        domains.next().is_none(),
        "ambiguous program grant: specify memory.domain"
    );
    Ok(domain)
}

/// A worker that runs a generated step program must report it with memory inside the grant.
pub(super) fn check_program_receipt(
    load: &Value,
    plan: &Plan,
    peak: &Memory,
    pool_domain: Option<&str>,
    ready: &Value,
) -> Result<()> {
    let Some(report) = load.get("program") else {
        return Ok(());
    };
    let receipt = device_api::ProgramReceipt::from_json(report)
        .with_context(|| format!("step program receipt for {}", plan.id))?;
    let digest = plan
        .state_spec
        .as_ref()
        .map(|spec| device_api::program::sha256(spec.canonical().as_bytes()));
    receipt
        .check(None, digest.as_deref())
        .with_context(|| format!("step program receipt for {}", plan.id))?;
    let domain = program_domain(peak, pool_domain, &report["memory"])?;
    let mib = peak[domain];
    let outside = plan
        .fixed_memory
        .as_ref()
        .context("missing fixed grant")?
        .outside_pool_mib;
    let usable = mib.saturating_sub(outside).saturating_mul(1 << 20);
    ensure!(
            receipt.grant_bytes <= usable,
            "step program for {} was granted {} bytes, more than the {mib} MiB peak on {domain} allows after reserving {outside} MiB",
            plan.id, receipt.grant_bytes
        );
    if let Some(limit) = ready.get("pool_limit_bytes") {
        let limit = limit.as_u64().context("invalid fixed pool byte limit")?;
        ensure!(
            receipt.grant_bytes <= limit,
            "step program for {} exceeds the {limit} byte pool limit",
            plan.id
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn separate_domains_are_never_combined_or_silently_substituted() {
        let peak = Memory::from([("host".into(), 128), ("device".into(), 1)]);
        let host = json!({"domain":"host"});
        assert_eq!(program_domain(&peak, None, &host).unwrap(), "host");
        assert_eq!(
            program_domain(&peak, Some("device"), &json!({})).unwrap(),
            "device"
        );
        assert!(program_domain(&peak, None, &json!({})).is_err());
        assert!(program_domain(&peak, Some("device"), &host).is_err());
        assert!(program_domain(&peak, None, &json!({"domain":"unknown"})).is_err());
        assert!(program_domain(&Memory::new(), None, &json!({})).is_err());
    }
}

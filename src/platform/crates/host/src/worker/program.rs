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
    expected: Option<&device_api::ProgramManifest>,
    grant: Option<(&Memory, Option<&str>)>,
) -> Result<Option<u64>> {
    let Some(report) = load.get("program") else {
        ensure!(
            expected.is_none(),
            "worker omitted selected program receipt for {}",
            plan.id
        );
        return Ok(None);
    };
    let (peak, pool_domain) = grant.with_context(|| {
        format!(
            "worker loaded a step program for {} without a fixed memory grant",
            plan.id
        )
    })?;
    let receipt = device_api::ProgramReceipt::from_json(report)
        .with_context(|| format!("step program receipt for {}", plan.id))?;
    let digest = plan
        .state_spec
        .as_ref()
        .map(|spec| device_api::program::sha256(spec.canonical().as_bytes()));
    receipt
        .check(expected, digest.as_deref())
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
    Ok(Some(receipt.grant_bytes))
}

/// The device can confirm a tighter pool limit only after initialization.
pub(super) fn check_pool_limit(bytes: u64, ready: &Value) -> Result<()> {
    if let Some(limit) = ready.get("pool_limit_bytes") {
        let limit = limit.as_u64().context("invalid fixed pool byte limit")?;
        ensure!(
            bytes <= limit,
            "step program exceeds the {limit} byte pool limit"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn selected_program_must_confirm_its_identity_before_warmup() {
        let plan: Plan = serde_json::from_value(json!({
            "id":"p","plugin":"w","model":"m","tasks":["test"],"compute":["q"],
            "resident_mib":{"device":1},"work_mib":{},"session_mib":{},
            "fixed_memory":{"outside_pool_mib":0},"max_sessions":1
        }))
        .unwrap();
        let expected = device_api::ProgramManifest::from_json(&json!({
            "abi":1,"format":"f","builder":"b","builder_version":"1","fingerprint":"dev",
            "source_digest":"source","state_spec_digest":"layout","buckets":[1],"files":["graph"]
        }))
        .unwrap();
        let peak = plan.fixed_peak();
        let grant = Some((&peak, None));
        let check = |load: &Value| check_program_receipt(load, &plan, Some(&expected), grant);
        assert!(check(&json!({})).is_err());
        assert_eq!(
            check_program_receipt(&json!({}), &plan, None, grant).unwrap(),
            None
        );
        let mut load = json!({"program":expected.to_json()});
        load["program"]["memory"] = json!({"grant_bytes":1024,"high_water_bytes":512});
        assert_eq!(check(&load).unwrap(), Some(1024));
        for (key, value) in [
            ("source_digest", json!("other")),
            ("fingerprint", json!("other")),
            ("builder_version", json!("2")),
            ("buckets", json!([2])),
        ] {
            let mut changed = load.clone();
            changed["program"][key] = value;
            let err = check(&changed).unwrap_err();
            assert!(format!("{err:#}").contains("different program"), "{err:#}");
        }
        assert!(check_pool_limit(1024, &json!({"pool_limit_bytes":1023})).is_err());
        check_pool_limit(1024, &json!({"pool_limit_bytes":1024})).unwrap();
    }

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

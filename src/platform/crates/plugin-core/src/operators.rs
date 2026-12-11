//! Operator capabilities: versioned operator contracts, the implementations device and operator
//! plugins offer for them, and the lock a load resolves them into.
//!
//! Ownership:
//! * a provider (a device or operator plugin) holds the implementations and declares, per
//!   contract such as `paged_attn@1`, the dtypes, layouts and largest token bucket each one
//!   serves ([`Capability`]), plus the digest of its source;
//! * a package imports the contracts it needs ([`Requirement`]), with the dtype, layout and
//!   bucket it will run at and, optionally, the generic implementation to fall back to;
//! * this module resolves requirements against capabilities ([`resolve`]) and owns the result;
//! * the artifact keeps the result as its lock ([`Lock`]): contract -> implementation,
//!   provider and digest, or the fallback and the reason it was taken.
//!
//! Candidates are tried in the order given, so the caller lists providers by preference. All
//! requirements on one contract must be met by the same implementation. A contract no
//! candidate serves takes the requirement's fallback; without one the load is rejected with
//! the reason each candidate failed.
//!
//! Quantized weights add one axis. A requirement may name the quantization scheme its weights
//! are stored in (`quant`, a key such as `awq_int4/g128/float16`); only a capability or a
//! fallback listing that key in its `quants` serves it. There is no implicit dequantization:
//! a quantized requirement nothing serves is rejected, even with a fallback, unless that
//! fallback lists the scheme. A requirement without `quant` resolves exactly as before.
//! The Python twin is `runtime.operator_registry`; both
//! read the cases in `tests/operator_cases.json`.
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::num::NonZeroU32;

/// The lock format this module writes.
pub const LOCK_VERSION: u32 = 1;
/// Receipt fields per contract, in the order the Python twin reports them.
pub const RECEIPT_FIELDS: [&str; 5] = [
    "contract",
    "implementation",
    "provider",
    "digest",
    "fallback_reason",
];

/// A versioned operator contract, written `name@version`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OpContract {
    pub name: String,
    pub version: NonZeroU32,
}

impl OpContract {
    pub fn parse(text: &str) -> Result<Self> {
        let (name, version) = text
            .split_once('@')
            .with_context(|| format!("operator contract {text:?} is not name@version"))?;
        ensure!(
            !name.is_empty()
                && name
                    .chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
                && name.starts_with(|c: char| c.is_ascii_lowercase()),
            "operator contract name {name:?} must be lowercase letters, digits and underscores"
        );
        ensure!(
            !version.is_empty()
                && version.chars().all(|c| c.is_ascii_digit())
                && !version.starts_with('0'),
            "operator contract {text:?} needs a positive version"
        );
        let version: NonZeroU32 = version
            .parse()
            .with_context(|| format!("operator contract {text:?} has an invalid version"))?;
        Ok(Self {
            name: name.to_string(),
            version,
        })
    }
}

impl fmt::Display for OpContract {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}@{}", self.name, self.version)
    }
}

/// One implementation a provider offers for one contract.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Capability {
    pub contract: String,
    pub implementation: String,
    pub provider: String,
    pub digest: String,
    pub dtypes: Vec<String>,
    pub layouts: Vec<String>,
    /// The largest token bucket served; `None` serves any.
    #[serde(default)]
    pub max_tokens: Option<u32>,
    /// Quantization schemes whose packed weights it reads directly; empty serves none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub quants: Vec<String>,
}

/// The generic implementation a requirement runs when no provider serves it.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Fallback {
    pub implementation: String,
    pub digest: String,
    /// Quantization schemes it reads directly; a quantized requirement may fall back only here.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub quants: Vec<String>,
}

/// One contract a package imports, at the dtype, layout and bucket it will run.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Requirement {
    pub contract: String,
    pub dtype: String,
    pub layout: String,
    #[serde(default)]
    pub tokens: Option<u32>,
    #[serde(default)]
    pub fallback: Option<Fallback>,
    /// The quantization scheme key of the weights it runs on; `None` for unquantized weights.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quant: Option<String>,
}

/// The lock record for one contract; it doubles as the load receipt row.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Choice {
    pub contract: String,
    pub implementation: String,
    /// The provider, or `None` for a fallback.
    pub provider: Option<String>,
    pub digest: String,
    /// Why the fallback was taken; `None` for a provider's implementation.
    pub fallback_reason: Option<String>,
}

/// A contract the load cannot serve, and why.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Rejection {
    pub contract: String,
    pub reason: String,
}

/// The artifact's operator lock: one choice per contract.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Lock {
    pub version: u32,
    pub operators: BTreeMap<String, Choice>,
}

fn validate_capability(cap: &Capability) -> Result<OpContract> {
    let contract = OpContract::parse(&cap.contract)?;
    ensure!(
        !cap.implementation.is_empty() && !cap.provider.is_empty() && !cap.digest.is_empty(),
        "{contract}: a capability needs an implementation, a provider and a digest"
    );
    ensure!(
        !cap.dtypes.is_empty() && !cap.layouts.is_empty(),
        "{contract}: {} declares no dtypes or no layouts",
        cap.provider
    );
    ensure!(
        cap.max_tokens != Some(0),
        "{contract}: {} serves no tokens",
        cap.provider
    );
    Ok(contract)
}

/// Why `cap` cannot serve `req`, or `None` when it can.
fn mismatch(cap: &Capability, req: &Requirement) -> Option<String> {
    if !cap.dtypes.contains(&req.dtype) {
        return Some(format!("dtype {} not in {:?}", req.dtype, cap.dtypes));
    }
    if !cap.layouts.contains(&req.layout) {
        return Some(format!("layout {} not in {:?}", req.layout, cap.layouts));
    }
    if let Some(quant) = &req.quant {
        if !cap.quants.contains(quant) {
            return Some(format!("quant {quant} not in {:?}", cap.quants));
        }
    }
    match (req.tokens, cap.max_tokens) {
        (Some(want), Some(most)) if want > most => Some(format!("{want} tokens > bucket {most}")),
        _ => None,
    }
}

/// Resolve every requirement against `capabilities`, listed by preference.
pub fn resolve(
    requirements: &[Requirement],
    capabilities: &[Capability],
) -> Result<Lock, Vec<Rejection>> {
    let mut groups: BTreeMap<OpContract, Vec<&Requirement>> = BTreeMap::new();
    let mut rejections = Vec::new();
    for req in requirements {
        match OpContract::parse(&req.contract) {
            Ok(c) => groups.entry(c).or_default().push(req),
            Err(e) => rejections.push(Rejection {
                contract: req.contract.clone(),
                reason: e.to_string(),
            }),
        }
    }
    let mut offered: Vec<(OpContract, &Capability)> = Vec::new();
    for cap in capabilities {
        match validate_capability(cap) {
            Ok(c) => offered.push((c, cap)),
            Err(e) => rejections.push(Rejection {
                contract: cap.contract.clone(),
                reason: e.to_string(),
            }),
        }
    }
    let mut operators = BTreeMap::new();
    for (contract, reqs) in groups {
        let key = contract.to_string();
        let mut reasons = Vec::new();
        let mut other_versions = Vec::new();
        let mut chosen = None;
        for (offer, cap) in &offered {
            if offer.name != contract.name {
                continue;
            }
            if offer.version != contract.version {
                other_versions.push(format!("{}: offers {offer}", cap.provider));
                continue;
            }
            match reqs.iter().find_map(|r| mismatch(cap, r)) {
                None => {
                    chosen = Some(*cap);
                    break;
                }
                Some(why) => {
                    reasons.push(format!("{}/{}: {why}", cap.provider, cap.implementation))
                }
            }
        }
        if let Some(cap) = chosen {
            operators.insert(
                key.clone(),
                Choice {
                    contract: key,
                    implementation: cap.implementation.clone(),
                    provider: Some(cap.provider.clone()),
                    digest: cap.digest.clone(),
                    fallback_reason: None,
                },
            );
            continue;
        }
        reasons.extend(other_versions);
        let reason = if reasons.is_empty() {
            "no provider offers it".to_string()
        } else {
            reasons.join("; ")
        };
        let mut fallbacks = reqs.iter().filter_map(|r| r.fallback.as_ref());
        let first = fallbacks.next();
        let same = first.is_some_and(|f| fallbacks.all(|g| g == f));
        let unserved = first.filter(|_| same).and_then(|f| {
            reqs.iter()
                .filter_map(|r| r.quant.as_ref())
                .find(|q| !f.quants.contains(q))
                .map(|q| (f, q))
        });
        if let Some((f, quant)) = unserved {
            rejections.push(Rejection {
                contract: key,
                reason: format!(
                    "{reason}; fallback {}: quant {quant} not in {:?}, no implicit dequantization",
                    f.implementation, f.quants
                ),
            });
            continue;
        }
        match first {
            Some(first) if same => {
                operators.insert(
                    key.clone(),
                    Choice {
                        contract: key,
                        implementation: first.implementation.clone(),
                        provider: None,
                        digest: first.digest.clone(),
                        fallback_reason: Some(reason),
                    },
                );
            }
            Some(_) => rejections.push(Rejection {
                contract: key,
                reason: "requirements name different fallbacks".into(),
            }),
            None => rejections.push(Rejection {
                contract: key,
                reason,
            }),
        }
    }
    if rejections.is_empty() {
        Ok(Lock {
            version: LOCK_VERSION,
            operators,
        })
    } else {
        Err(rejections)
    }
}

impl Lock {
    pub fn from_json(text: &str) -> Result<Self> {
        let lock: Lock = serde_json::from_str(text).context("operator lock")?;
        if lock.version != LOCK_VERSION {
            bail!(
                "operator lock version {} is not {LOCK_VERSION}",
                lock.version
            );
        }
        for (key, choice) in &lock.operators {
            ensure!(
                OpContract::parse(key)?.to_string() == *key && choice.contract == *key,
                "operator lock entry {key:?} names contract {:?}",
                choice.contract
            );
            ensure!(
                choice.provider.is_some() != choice.fallback_reason.is_some(),
                "{key}: a lock entry is either a provider's implementation or a fallback"
            );
        }
        Ok(lock)
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("lock serializes")
    }

    /// Check the lock against a fresh resolution: a changed choice or digest means the
    /// artifact was locked against different implementations and must be locked again.
    pub fn check(&self, fresh: &Lock) -> Result<(), Vec<Rejection>> {
        let mut out = Vec::new();
        for (key, want) in &self.operators {
            match fresh.operators.get(key) {
                None => out.push(Rejection {
                    contract: key.clone(),
                    reason: "no longer required".into(),
                }),
                Some(got)
                    if got.implementation != want.implementation
                        || got.provider != want.provider =>
                {
                    out.push(Rejection {
                        contract: key.clone(),
                        reason: format!(
                            "locked {}, resolves to {}",
                            want.implementation, got.implementation
                        ),
                    })
                }
                Some(got) if got.digest != want.digest => out.push(Rejection {
                    contract: key.clone(),
                    reason: format!("{} digest changed", want.implementation),
                }),
                Some(_) => {}
            }
        }
        for key in fresh
            .operators
            .keys()
            .filter(|k| !self.operators.contains_key(*k))
        {
            out.push(Rejection {
                contract: key.clone(),
                reason: "not in the lock".into(),
            });
        }
        if out.is_empty() {
            Ok(())
        } else {
            Err(out)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cap(contract: &str, provider: &str, dtypes: &[&str], max_tokens: Option<u32>) -> Capability {
        Capability {
            contract: contract.into(),
            implementation: format!("{provider}_impl"),
            provider: provider.into(),
            digest: format!("sha256:{provider}"),
            dtypes: dtypes.iter().map(|s| s.to_string()).collect(),
            layouts: vec!["paged".into()],
            max_tokens,
            quants: vec![],
        }
    }

    fn req(contract: &str, dtype: &str, tokens: Option<u32>, fallback: bool) -> Requirement {
        Requirement {
            contract: contract.into(),
            dtype: dtype.into(),
            layout: "paged".into(),
            tokens,
            fallback: fallback.then(|| Fallback {
                implementation: "generic".into(),
                digest: "sha256:g".into(),
                quants: vec![],
            }),
            quant: None,
        }
    }

    #[test]
    fn contracts_parse_and_print() {
        let c = OpContract::parse("paged_attn@1").unwrap();
        assert_eq!((c.name.as_str(), c.version.get()), ("paged_attn", 1));
        assert_eq!(c.to_string(), "paged_attn@1");
        for bad in [
            "paged_attn",
            "paged_attn@0",
            "paged_attn@01",
            "Paged@1",
            "@1",
            "a@x",
            "1a@1",
        ] {
            assert!(OpContract::parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn the_first_capable_provider_wins() {
        let caps = [
            cap("paged_attn@1", "cuda", &["bf16"], Some(256)),
            cap("paged_attn@1", "triton", &["bf16"], None),
        ];
        let lock = resolve(&[req("paged_attn@1", "bf16", Some(128), false)], &caps).unwrap();
        assert_eq!(
            lock.operators["paged_attn@1"].provider.as_deref(),
            Some("cuda")
        );
        let lock = resolve(&[req("paged_attn@1", "bf16", Some(512), false)], &caps).unwrap();
        assert_eq!(
            lock.operators["paged_attn@1"].provider.as_deref(),
            Some("triton")
        );
    }

    #[test]
    fn every_requirement_on_a_contract_shares_one_implementation() {
        let caps = [
            cap("paged_attn@1", "cuda", &["bf16"], Some(256)),
            cap("paged_attn@1", "triton", &["bf16", "fp16"], None),
        ];
        let reqs = [
            req("paged_attn@1", "bf16", None, false),
            req("paged_attn@1", "fp16", None, false),
        ];
        let lock = resolve(&reqs, &caps).unwrap();
        assert_eq!(
            lock.operators["paged_attn@1"].provider.as_deref(),
            Some("triton")
        );
    }

    #[test]
    fn a_missing_contract_falls_back_or_is_rejected_with_reasons() {
        let caps = [
            cap("paged_attn@2", "cuda", &["bf16"], None),
            cap("paged_attn@1", "triton", &["fp16"], None),
        ];
        let lock = resolve(&[req("paged_attn@1", "bf16", None, true)], &caps).unwrap();
        let choice = &lock.operators["paged_attn@1"];
        assert_eq!(
            (choice.implementation.as_str(), choice.provider.as_ref()),
            ("generic", None)
        );
        let reason = choice.fallback_reason.as_deref().unwrap();
        assert!(
            reason.contains("triton/triton_impl: dtype bf16")
                && reason.contains("cuda: offers paged_attn@2"),
            "{reason}"
        );
        let rejected = resolve(&[req("rope@1", "bf16", None, false)], &caps).unwrap_err();
        assert_eq!(
            rejected,
            vec![Rejection {
                contract: "rope@1".into(),
                reason: "no provider offers it".into()
            }]
        );
    }

    #[test]
    fn a_lock_round_trips_and_detects_changed_implementations() {
        let caps = [cap("paged_attn@1", "cuda", &["bf16"], None)];
        let lock = resolve(&[req("paged_attn@1", "bf16", None, true)], &caps).unwrap();
        assert_eq!(Lock::from_json(&lock.to_json()).unwrap(), lock);
        assert!(lock.check(&lock).is_ok());
        let mut changed = caps.clone();
        changed[0].digest = "sha256:new".into();
        let fresh = resolve(&[req("paged_attn@1", "bf16", None, true)], &changed).unwrap();
        assert_eq!(
            lock.check(&fresh).unwrap_err()[0].reason,
            "cuda_impl digest changed"
        );
        let fallen = resolve(&[req("paged_attn@1", "bf16", None, true)], &[]).unwrap();
        assert!(lock.check(&fallen).is_err());
        assert!(Lock::from_json(r#"{"version":2,"operators":{}}"#).is_err());
    }

    #[test]
    fn quantized_requirements_need_a_kernel_for_their_scheme() {
        let mut awq = cap("matmul@1", "cuda", &["bfloat16"], None);
        awq.quants = vec!["awq_int4/g128/float16".into()];
        let plain = cap("matmul@1", "torch", &["bfloat16"], None);
        let mut want = req("matmul@1", "bfloat16", None, false);
        want.layout = "paged".into();
        want.quant = Some("awq_int4/g128/float16".into());
        let lock = resolve(&[want.clone()], &[plain.clone(), awq.clone()]).unwrap();
        assert_eq!(lock.operators["matmul@1"].provider.as_deref(), Some("cuda"));
        want.quant = Some("gptq_int4/g64/float16".into());
        want.fallback = Some(Fallback {
            implementation: "generic".into(),
            digest: "sha256:g".into(),
            quants: vec![],
        });
        let rejected = resolve(&[want.clone()], &[plain, awq]).unwrap_err();
        assert!(
            rejected[0].reason.ends_with("no implicit dequantization"),
            "{}",
            rejected[0].reason
        );
    }
}

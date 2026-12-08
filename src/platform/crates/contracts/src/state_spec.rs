//! Per-layer state shape a model package declares, so the platform sizes cache memory.
//!
//! Owner: the model package owns the declaration; runtime cache management owns the budget
//! derived from it. A plan without `state_spec` keeps the ABI 1 path in which the package
//! reports `session_mib` and `cache_growth_mib` itself.
use crate::Plan;
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StateKind {
    /// Attention keys and values that grow with the sequence, stored in fixed-size pages.
    PagedKv,
    /// Constant-size state per sequence, such as linear-attention or SSM snapshots.
    Recurrent,
    /// Attention state bounded by a token window.
    Sliding,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct StateGroup {
    pub kind: StateKind,
    /// Number of layers sharing this shape.
    pub layers: u32,
    /// Tokens per page; required for `paged_kv`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub page_tokens: Option<u32>,
    /// Tokens kept by a `sliding` layer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<u32>,
    /// Bytes per token per layer (`paged_kv`, `sliding`).
    #[serde(default)]
    pub bytes_per_token: u64,
    /// Bytes per sequence per layer, independent of length (`recurrent`, or fixed overhead).
    #[serde(default)]
    pub bytes_per_seq: u64,
    pub dtype: String,
    /// Package-defined layout identifier; prefix sharing never crosses formats.
    pub format: String,
    /// Physical memory domain, when it differs from the plan's first compute domain.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub domain: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct StateSpec {
    pub groups: Vec<StateGroup>,
}

const MIB: u64 = 1 << 20;

impl StateGroup {
    fn check(&self, i: usize) -> Result<()> {
        ensure!(self.layers > 0, "state group {i} declares no layers");
        ensure!(
            !self.dtype.is_empty() && !self.format.is_empty(),
            "state group {i} needs dtype and format"
        );
        match self.kind {
            StateKind::PagedKv => {
                ensure!(
                    self.page_tokens.is_some_and(|n| n > 0),
                    "paged_kv state group {i} needs page_tokens"
                );
                ensure!(
                    self.bytes_per_token > 0,
                    "paged_kv state group {i} needs bytes_per_token"
                );
                ensure!(
                    self.window.is_none(),
                    "paged_kv state group {i} cannot declare a window"
                );
            }
            StateKind::Sliding => {
                ensure!(
                    self.window.is_some_and(|n| n > 0),
                    "sliding state group {i} needs window"
                );
                ensure!(
                    self.bytes_per_token > 0,
                    "sliding state group {i} needs bytes_per_token"
                );
            }
            StateKind::Recurrent => {
                ensure!(
                    self.bytes_per_seq > 0,
                    "recurrent state group {i} needs bytes_per_seq"
                );
                ensure!(
                    self.bytes_per_token == 0
                        && self.page_tokens.is_none()
                        && self.window.is_none(),
                    "recurrent state group {i} cannot grow with tokens"
                );
            }
        }
        Ok(())
    }

    /// Bytes for `seqs` sequences of up to `tokens` tokens each.
    pub fn bytes(&self, tokens: u64, seqs: u64) -> u64 {
        let held = match self.kind {
            StateKind::PagedKv => {
                let page = u64::from(self.page_tokens.unwrap_or(1).max(1));
                tokens.div_ceil(page).saturating_mul(page)
            }
            StateKind::Sliding => tokens.min(u64::from(self.window.unwrap_or(0))),
            StateKind::Recurrent => 0,
        };
        let per_seq = held
            .saturating_mul(self.bytes_per_token)
            .saturating_add(self.bytes_per_seq);
        per_seq
            .saturating_mul(u64::from(self.layers))
            .saturating_mul(seqs)
    }
}

impl StateSpec {
    pub fn validate(&self) -> Result<()> {
        ensure!(!self.groups.is_empty(), "state_spec declares no groups");
        let mut seen = BTreeSet::new();
        for (i, group) in self.groups.iter().enumerate() {
            group.check(i)?;
            ensure!(
                seen.insert((group.kind as u8, &group.format, &group.domain)),
                "state group {i} repeats kind/format/domain of an earlier group"
            );
        }
        Ok(())
    }

    /// Whole MiB, rounded up, for `seqs` sequences of up to `tokens` tokens, per domain.
    /// Groups without a domain are charged to `default_domain`.
    pub fn mib(&self, tokens: u64, seqs: u64, default_domain: &str) -> crate::Memory {
        let mut bytes = std::collections::BTreeMap::<String, u64>::new();
        for group in &self.groups {
            let domain = group.domain.as_deref().unwrap_or(default_domain);
            let n = bytes.entry(domain.to_owned()).or_default();
            *n = n.saturating_add(group.bytes(tokens, seqs));
        }
        bytes
            .into_iter()
            .map(|(d, b)| (d, b.div_ceil(MIB)))
            .collect()
    }

    /// Canonical JSON (sorted keys, no whitespace). Python's `runtime.state_spec.canonical`
    /// produces the same text; its SHA-256 is the `state_spec_digest` in load receipts.
    pub fn canonical(&self) -> String {
        // serde_json's default map is ordered, so the value serializes with sorted keys.
        serde_json::to_value(self)
            .map(|v| v.to_string())
            .unwrap_or_default()
    }
}

impl Plan {
    /// Reject malformed declarations before device or profiler code runs. Plans without one
    /// keep their package-reported memory figures.
    pub fn validate_state_spec(&self) -> Result<()> {
        match &self.state_spec {
            Some(spec) => spec.validate(),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn hybrid() -> StateSpec {
        serde_json::from_value(json!({"groups": [
            {"kind": "paged_kv", "layers": 8, "page_tokens": 16, "bytes_per_token": 4096,
             "dtype": "bf16", "format": "kv-hnd"},
            {"kind": "recurrent", "layers": 24, "bytes_per_seq": 1048576,
             "dtype": "bf16", "format": "gdn-state"}
        ]}))
        .unwrap()
    }

    #[test]
    fn a_hybrid_model_sizes_pages_and_snapshots() {
        let spec = hybrid();
        spec.validate().unwrap();
        // 17 tokens use 2 pages = 32 tokens; 32*4096*8 = 1 MiB; 24 MiB of snapshots.
        assert_eq!(spec.groups[0].bytes(17, 1), 1 << 20);
        assert_eq!(
            spec.mib(17, 2, "cuda:0"),
            [("cuda:0".to_owned(), 50)].into()
        );
    }

    #[test]
    fn sliding_layers_stop_growing_at_their_window() {
        let spec: StateSpec = serde_json::from_value(json!({"groups": [
            {"kind": "sliding", "layers": 1, "window": 4, "bytes_per_token": 10,
             "dtype": "f16", "format": "swa", "domain": "acme:1"}]}))
        .unwrap();
        spec.validate().unwrap();
        assert_eq!(spec.groups[0].bytes(100, 3), 120);
        assert_eq!(
            spec.mib(100, 3, "cuda:0"),
            [("acme:1".to_owned(), 1)].into()
        );
    }

    #[test]
    fn malformed_groups_are_rejected() {
        let bad = |row: serde_json::Value| {
            serde_json::from_value::<StateSpec>(json!({"groups": [row]}))
                .unwrap()
                .validate()
                .is_err()
        };
        assert!(bad(
            json!({"kind": "paged_kv", "layers": 1, "bytes_per_token": 1, "dtype": "f16", "format": "x"})
        ));
        assert!(bad(
            json!({"kind": "recurrent", "layers": 1, "bytes_per_seq": 1, "bytes_per_token": 1, "dtype": "f16", "format": "x"})
        ));
        assert!(bad(
            json!({"kind": "sliding", "layers": 1, "bytes_per_token": 1, "dtype": "f16", "format": "x"})
        ));
        assert!(bad(
            json!({"kind": "recurrent", "layers": 0, "bytes_per_seq": 1, "dtype": "f16", "format": "x"})
        ));
        assert!(
            serde_json::from_value::<StateSpec>(json!({"groups": [{"kind": "mamba"}]})).is_err()
        );
        assert!(StateSpec { groups: vec![] }.validate().is_err());
        let mut twice = hybrid();
        twice.groups.push(twice.groups[0].clone());
        assert!(twice.validate().is_err());
    }

    #[test]
    fn canonical_text_matches_the_python_reader() {
        // Mirrored in tests/runtime/state_spec.py.
        assert_eq!(
            hybrid().canonical(),
            concat!(
                r#"{"groups":[{"bytes_per_seq":0,"bytes_per_token":4096,"dtype":"bf16","format":"kv-hnd","kind":"paged_kv","layers":8,"page_tokens":16},"#,
                r#"{"bytes_per_seq":1048576,"bytes_per_token":0,"dtype":"bf16","format":"gdn-state","kind":"recurrent","layers":24}]}"#
            )
        );
    }
}

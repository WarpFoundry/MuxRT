//! Shared types describe capabilities and work, independently of a model architecture.
mod stage_composition;
pub use stage_composition::{validate_probe_cases, StageBindings, StageComposition};
pub mod abi1;
mod execution;
pub mod execution_plan;
pub use execution_plan::ExecutionPlan;
mod fixed_memory;
pub use execution::{RequestFailure, StepBudget};
pub use fixed_memory::{FixedMemory, MemoryBacking};
mod execution_tier;
mod plan_validation;
mod state_spec;
pub use execution_tier::{ExecutionTier, TierObservation};
use serde::{Deserialize, Serialize};
use serde_json::Value;
pub use state_spec::{StateGroup, StateKind, StateSpec};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

pub const ABI: u32 = 1;
pub type Memory = BTreeMap<String, u64>;

/// Explicit compatibility of the installed codecs. Older workers negotiate on import.
pub fn snapshot_compatibility(source: &Value, target: &Value) -> Option<bool> {
    fn protocol(report: &Value) -> Option<&str> {
        report.get("snapshot_protocol").and_then(Value::as_str)
    }
    let (src, dst) = (protocol(source), protocol(target));
    if src.is_none() && dst.is_none() {
        // Some legacy codecs already identify incompatible state groups at load time.
        // A shared group alone still leaves final compatibility to their importer.
        fn group(report: &Value) -> Option<&str> {
            report["snapshot_group"].as_str().filter(|g| !g.is_empty())
        }
        return match (group(source), group(target)) {
            (Some(a), Some(b)) if a != b => Some(false),
            _ => None,
        };
    }
    Some(
        src.is_some_and(|p| !p.is_empty())
            && src == dst
            && source["snapshot_group"]
                .as_str()
                .is_some_and(|g| !g.is_empty() && Some(g) == target["snapshot_group"].as_str()),
    )
}

#[cfg(test)]
mod snapshot_tests {
    use super::snapshot_compatibility;
    use serde_json::json;

    #[test]
    fn legacy_importers_can_still_negotiate_unknown_or_shared_groups() {
        let base = json!({"snapshot_group": "base"});
        let pruned = json!({"snapshot_group": "pruned"});
        assert_eq!(snapshot_compatibility(&base, &pruned), Some(false));
        assert_eq!(snapshot_compatibility(&base, &base), None);
        assert_eq!(snapshot_compatibility(&base, &json!({})), None);
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Request {
    pub id: String,
    pub task: String,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub priority: i32,
    #[serde(default)]
    pub deadline_ms: Option<u64>,
    /// Optional byte allowance per serialized input-boundary checkpoint in the shared service.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_checkpoint_bytes: Option<std::num::NonZeroU64>,
    #[serde(default)]
    pub plan: Option<String>,
    /// Select the same artifact revision across all eligible device plans.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    #[serde(default)]
    pub devices: Vec<String>,
    #[serde(default)]
    pub input: Value,
    #[serde(default)]
    pub quality: Option<Quality>,
    #[serde(default)]
    pub trace: bool,
}

/// A sequenced input piece for a session parked at an input boundary.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct InputChunk {
    pub sequence: u64,
    #[serde(default)]
    pub end: bool,
    pub data: Value,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Quality {
    pub suite: String,
    pub score: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct InputWorkspace {
    pub array: String,
    pub tiers: Vec<WorkspaceTier>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct WorkspaceTier {
    pub max_items: usize,
    pub work_mib: Memory,
}

/// Inputs follow the model package ABI; each row is an independent dummy request.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ProfileCase {
    pub task: String,
    pub inputs: Vec<Value>,
    #[serde(default = "one_profile_step")]
    pub steps: usize,
}
fn one_profile_step() -> usize {
    1
}
fn profile_margin() -> u64 {
    15
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct MemoryProfile {
    pub cases: Vec<ProfileCase>,
    #[serde(default = "profile_margin")]
    pub margin_percent: u64,
    /// Lower bound for residency including memory which representative inputs leave lazy.
    #[serde(default)]
    pub resident_floor_mib: u64,
    #[serde(default)]
    pub runtime_revision: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct OpeningWork {
    /// Allow a bounded reordering only when it reduces packed opening rounds.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub pack: bool,
    /// Input array selected by the package, in elements per row.
    pub pointer: String,
    pub limit: std::num::NonZeroU64,
    pub padded: bool,
}

impl OpeningWork {
    /// Only known nonempty rows can share a batch or a measured length bucket.
    pub fn units(&self, input: &Value) -> Option<u64> {
        let row = input.pointer(&self.pointer)?.as_array()?;
        (!row.is_empty()).then_some(row.len() as u64)
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct OpeningRange {
    pub pointer: String,
    pub min_items: usize,
    pub max_items: usize,
}

impl OpeningRange {
    pub fn matches(&self, input: &Value) -> bool {
        self.matching_len(input).is_some()
    }

    pub fn matching_len(&self, input: &Value) -> Option<usize> {
        let size = input.pointer(&self.pointer)?.as_array()?.len();
        (self.min_items..=self.max_items)
            .contains(&size)
            .then_some(size)
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Plan {
    /// Optional host CPU placement for this plan's worker and its child threads.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub worker_cpus: Vec<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage_composition: Option<StageComposition>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution_plan: Option<ExecutionPlan>,
    /// Optional result transport implementation to confirm once at worker activation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result_encoder: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fixed_memory: Option<FixedMemory>,
    /// Optional per-layer state shape. Absent: the package reports its own cache MiB (ABI 1).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state_spec: Option<StateSpec>,
    #[serde(skip)]
    pub worker_plan: Option<Box<Plan>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub execution_tiers: Vec<ExecutionTier>,
    /// Present per measured domain, including a zero margin. Local runtime state, never a catalog claim.
    /// A profiled grant can cover lazy allocations and safety margin absent from physical samples.
    #[serde(skip)]
    pub profiled_headroom_mib: Memory,
    /// Unallocated pool capacity already included in the calibration-time load margin.
    #[serde(skip)]
    pub profiled_pool_pending_mib: Memory,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_profile: Option<MemoryProfile>,
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<String>,
    pub model: String,
    pub tasks: Vec<String>,
    /// Values required at JSON pointers relative to the model-defined request input.
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        deserialize_with = "read_input_equals"
    )]
    pub input_equals: BTreeMap<String, Value>,
    /// Equality constraints for which the model also accepts an absent field.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub input_optional: BTreeSet<String>,
    /// Initial array length constraints, keyed by task and input JSON pointer.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub input_max_items: BTreeMap<String, BTreeMap<String, ArrayLimit>>,
    pub plugin: String,
    #[serde(default)]
    pub release: BTreeMap<PathBuf, Object>,
    /// Optional shared-scheduler bound on sessions admitted to this deployment.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_sessions: Option<std::num::NonZeroUsize>,
    /// Maximum compatible requests per terminal batch, by task. Work memory must cover the full batch.
    #[serde(default)]
    pub batch: BTreeMap<String, usize>,
    #[serde(default)]
    pub decode_batch: usize,
    /// Compatible next steps per task. The plugin chooses an opaque key at each safe point.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub step_batch: BTreeMap<String, usize>,
    /// Tasks whose newly opened sessions can always share their first step
    /// before they return batch offers.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub open_batch: BTreeSet<String>,
    /// Optional first-step scheduling width for each batched opening task.
    /// A worker may run fewer independent inputs together than resumed rows.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub open_batch_limit: BTreeMap<String, usize>,
    /// Allow the full step width when every opening row matches the declared range.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub open_batch_expand: BTreeMap<String, OpeningRange>,
    /// Estimated waiting budget before the first output, for matching opening ranges.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub opening_slack_us: BTreeMap<String, u64>,
    /// Scheduling ceiling for the ordered initial batch, including terminal forwards.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub open_batch_work: BTreeMap<String, OpeningWork>,
    /// Per-task array pointer for forecasting unbatched opening cost only.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub opening_timing_input: BTreeMap<String, String>,
    /// Optional positive integer input pointer for matching complete service costs.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub service_timing_budget: BTreeMap<String, String>,
    #[serde(default)]
    pub requires: BTreeMap<String, Vec<String>>,
    pub compute: Vec<String>,
    /// Per physical device, in MiB. Declared by the validated deployment plan.
    pub resident_mib: Memory,
    /// Additional cache capacity the worker can request beyond its initial residency.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub cache_growth_mib: Memory,
    /// Transient workspace while installing/loading and running the plan's warmup hook.
    /// Persistent weights and captured graphs belong to resident_mib.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub load_work_mib: Memory,
    /// Optional adapter-defined work run once after loading, before declaring the instance ready.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warmup: Option<Value>,
    /// Enabled execution plugins run their own probes before the worker can serve requests.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub plugin_warmups: BTreeMap<String, Value>,
    /// Additional startup inputs for a declared probe, in package order.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub plugin_warmup_cases: BTreeMap<String, Vec<Value>>,
    pub session_mib: Memory,
    /// Session reservations in these domains may become physically backed over several steps.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lazy_session_domains: Vec<String>,
    pub work_mib: Memory,
    /// Optional complete per-domain bounds indexed by batch width minus one.
    /// Applies to any task and step at that width, including opening a single session.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub batch_work_mib: Vec<Memory>,
    /// Additional retained storage on the first opening batch of this width.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub batch_resident_mib: BTreeMap<usize, Memory>,
    /// Single-row first-turn bounds selected by the length of a package-defined input array.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub input_workspace: BTreeMap<String, InputWorkspace>,
    /// Optional single-row workspace for the next phase. Wider batches reserve their width bound.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub phase_work_mib: BTreeMap<String, Memory>,
    /// Optional legacy limits for plugins that consume a bounded context or chunk.
    #[serde(
        default,
        skip_serializing_if = "no_limit",
        deserialize_with = "read_limit"
    )]
    pub context: usize,
    #[serde(
        default,
        skip_serializing_if = "no_limit",
        deserialize_with = "read_limit"
    )]
    pub chunk: usize,
    #[serde(default)]
    pub load_ms: u64,
    /// Estimated acquisition time for a release requiring network access.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fetch_ms: Option<u64>,
    #[serde(default)]
    pub step_ms: u64,
    #[serde(default)]
    pub quality: Option<Quality>,
    #[serde(default)]
    pub options: Value,
}

/// Installation inputs visible on disk. A local source is still verified at installation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReleaseAvailability {
    Unmanaged,
    Installed,
    Local,
    Download,
    Unavailable,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Object {
    pub sha256: String,
    pub source: String,
    #[serde(default)]
    pub executable: bool,
}

fn no_limit(value: &usize) -> bool {
    *value == 0
}

fn read_limit<'de, D: serde::Deserializer<'de>>(d: D) -> Result<usize, D::Error> {
    Ok(std::num::NonZeroUsize::deserialize(d)?.get())
}

/// Numeric limits preserve the original wire format. Exact sets route
/// sparse measured shapes without treating the intervening sizes as tested.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(untagged, deny_unknown_fields)]
pub enum ArrayLimit {
    Max(usize),
    Only { only: Vec<usize> },
    Except { except: Vec<usize> },
}

impl ArrayLimit {
    pub fn valid(&self) -> bool {
        let values = match self {
            Self::Max(_) => return true,
            Self::Only { only } => only,
            Self::Except { except } => except,
        };
        !values.is_empty() && values.windows(2).all(|pair| pair[0] < pair[1])
    }

    fn matches(&self, count: usize) -> bool {
        match self {
            Self::Max(max) => count <= *max,
            Self::Only { only } => only.binary_search(&count).is_ok(),
            Self::Except { except } => except.binary_search(&count).is_err(),
        }
    }
}

impl std::fmt::Display for ArrayLimit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Max(n) => write!(f, "at most {n} items"),
            Self::Only { only } => write!(f, "length in {only:?}"),
            Self::Except { except } => write!(f, "length outside {except:?}"),
        }
    }
}

fn valid_input_pointer(pointer: &str) -> bool {
    (pointer.is_empty() || pointer.starts_with('/'))
        && pointer
            .split('~')
            .skip(1)
            .all(|part| part.starts_with(['0', '1']))
}

fn read_input_equals<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<BTreeMap<String, Value>, D::Error> {
    let checks = BTreeMap::<String, Value>::deserialize(d)?;
    for pointer in checks.keys() {
        if !valid_input_pointer(pointer) {
            return Err(serde::de::Error::custom(format!(
                "invalid input JSON pointer {pointer:?}"
            )));
        }
    }
    Ok(checks)
}

/// A model's opaque key and the unkeyed group from older workers are distinct.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum StepBatchGroup {
    Key(String),
    Unkeyed,
}

impl Plan {
    /// Applied profiles retain the deployment settings for the worker and future tier measurements.
    pub fn needs_memory_profile(&self) -> bool {
        self.for_worker().memory_profile.is_some()
            && self.for_worker().profiled_headroom_mib.is_empty()
    }

    pub fn profiled_headroom(&self, domain: &str, pending_pool: Option<u64>) -> u64 {
        let slack = self.profiled_headroom_mib.get(domain).copied().unwrap_or(0);
        match (self.profiled_pool_pending_mib.get(domain), pending_pool) {
            (Some(initial), Some(pending)) => {
                slack.saturating_sub(*initial).saturating_add(pending)
            }
            _ => slack,
        }
    }

    pub fn step_batch_group(
        &self,
        key: Option<String>,
        telemetry: &Value,
    ) -> Option<StepBatchGroup> {
        key.map(StepBatchGroup::Key).or_else(|| {
            (self.decode_batch > 1 && telemetry["decode_batch_ready"] == true)
                .then_some(StepBatchGroup::Unkeyed)
        })
    }

    pub fn batch_workspace(&self, width: usize) -> &Memory {
        self.batch_work_mib.get(width - 1).unwrap_or(&self.work_mib)
    }

    pub fn load_workspace(&self) -> &Memory {
        if self.load_work_mib.is_empty() {
            self.batch_workspace(1)
        } else {
            &self.load_work_mib
        }
    }

    pub fn opening_workspace(&self, job: &Request) -> &Memory {
        if let Some(tier) = self.execution_tier(1, std::iter::once(job)) {
            return tier
                .observed
                .as_ref()
                .map_or_else(|| self.batch_workspace(1), |m| &m.workspace);
        }
        self.input_workspace
            .get(&job.task)
            .and_then(|rule| {
                let len = job.input.pointer(&rule.array)?.as_array()?.len();
                rule.tiers
                    .iter()
                    .find(|tier| len <= tier.max_items)
                    .map(|tier| &tier.work_mib)
            })
            .unwrap_or_else(|| self.batch_workspace(1))
    }

    pub fn valid_input_workspace(&self) -> bool {
        let maximum = self.batch_workspace(1);
        self.input_workspace.iter().all(|(task, rule)| {
            self.tasks.contains(task)
                && valid_input_pointer(&rule.array)
                && !rule.tiers.is_empty()
                && rule
                    .tiers
                    .windows(2)
                    .all(|pair| pair[0].max_items < pair[1].max_items)
                && rule.tiers.iter().all(|tier| {
                    tier.work_mib.keys().eq(maximum.keys())
                        && tier
                            .work_mib
                            .iter()
                            .all(|(domain, size)| size <= &maximum[domain])
                })
        })
    }

    /// Loading completes before the first execution step. Reserve their per-domain maximum.
    pub fn dispatch_workspace<'a>(
        &self,
        cold: bool,
        work: &'a Memory,
    ) -> std::borrow::Cow<'a, Memory> {
        if !cold || (self.load_work_mib.is_empty() && self.input_workspace.is_empty()) {
            return std::borrow::Cow::Borrowed(work);
        }
        let mut peak = work.clone();
        // An input-specific forward bound says nothing about the cost of loading weights.
        for (domain, size) in self.load_workspace() {
            let bound = peak.entry(domain.clone()).or_default();
            *bound = (*bound).max(*size);
        }
        std::borrow::Cow::Owned(peak)
    }

    pub fn valid_batch_workspace(&self) -> bool {
        self.batch_work_mib
            .iter()
            .zip(self.batch_work_mib.iter().skip(1).chain([&self.work_mib]))
            .all(|(smaller, larger)| {
                smaller.keys().eq(self.work_mib.keys())
                    && smaller
                        .iter()
                        .all(|(domain, size)| larger.get(domain).is_some_and(|next| size <= next))
            })
    }

    pub fn initial_batch_limit(&self, task: &str) -> usize {
        if self.open_batch.contains(task) {
            self.open_batch_limit
                .get(task)
                .copied()
                .unwrap_or_else(|| self.step_batch_limit(task))
        } else {
            self.batch.get(task).copied().unwrap_or(1)
        }
    }

    pub fn step_batch_limit(&self, task: &str) -> usize {
        self.step_batch
            .get(task)
            .copied()
            .unwrap_or(self.decode_batch)
    }
    pub fn compatible(&self, catalog: &Catalog) -> bool {
        self.input_optional
            .iter()
            .all(|path| self.input_equals.contains_key(path))
            && self.input_max_items.iter().all(|(task, bounds)| {
                self.tasks.contains(task)
                    && bounds
                        .iter()
                        .all(|(path, limit)| valid_input_pointer(path) && limit.valid())
            })
            && self.compute.iter().all(|dev| catalog.compute_ready(dev))
            && [
                &self.resident_mib,
                &self.session_mib,
                &self.work_mib,
                &self.load_work_mib,
                &self.cache_growth_mib,
            ]
            .into_iter()
            .flat_map(|m| m.keys())
            .all(|domain| {
                if catalog.compute_devices.is_empty() {
                    // Legacy catalogs have no queue-to-domain map, but still declare each budget.
                    catalog.devices.contains_key(domain)
                } else {
                    self.compute
                        .iter()
                        .any(|dev| catalog.uses_domain(dev, domain))
                }
            })
            && self.requires.iter().all(|(dev, tags)| {
                catalog
                    .features
                    .get(dev)
                    .is_some_and(|have| tags.iter().all(|t| have.contains(t)))
            })
    }
    pub fn revision(&self) -> Option<&str> {
        self.options["revision"]
            .as_str()
            .filter(|id| !id.is_empty())
    }

    pub fn input_mismatch(&self, input: &Value) -> Option<(&String, &Value)> {
        self.input_equals
            .iter()
            .find(|(path, expected)| match input.pointer(path) {
                Some(actual) => actual != *expected,
                None => !self.input_optional.contains(*path),
            })
    }

    pub fn array_mismatch(
        &self,
        task: &str,
        length: impl Fn(&str) -> Option<usize>,
    ) -> Option<(&String, &ArrayLimit)> {
        self.input_max_items
            .get(task)?
            .iter()
            .find(|(path, max)| length(path).is_none_or(|count| !max.matches(count)))
    }

    pub fn input_error(&self, request: &Request) -> Option<String> {
        if let Some((path, expected)) = self.input_mismatch(&request.input) {
            return Some(format!("{path} mismatch, expected {expected}"));
        }
        let (path, max) = self.array_mismatch(&request.task, |path| {
            request.input.pointer(path)?.as_array().map(Vec::len)
        })?;
        Some(format!("{path} requires an array with {max}"))
    }

    pub fn accepts(&self, r: &Request) -> bool {
        self.matches_selector(r)
            && self.input_mismatch(&r.input).is_none()
            && self
                .array_mismatch(&r.task, |p| r.input.pointer(p)?.as_array().map(Vec::len))
                .is_none()
    }

    pub fn matches_selector(&self, r: &Request) -> bool {
        r.model.as_ref().is_none_or(|m| m == &self.model)
            && self.tasks.contains(&r.task)
            && self.matches_target(r)
    }

    pub fn matches_deployment(&self, r: &Request) -> bool {
        r.model.as_ref().is_none_or(|m| m == &self.model) && self.matches_target(r)
    }

    fn matches_target(&self, r: &Request) -> bool {
        r.revision
            .as_deref()
            .is_none_or(|id| self.revision() == Some(id))
            && r.plan.as_ref().is_none_or(|id| id == &self.id)
            && (r.devices.is_empty() || self.compute.iter().all(|id| r.devices.contains(id)))
            && r.quality.as_ref().is_none_or(|min| {
                self.quality
                    .as_ref()
                    .is_some_and(|q| q.suite == min.suite && q.score >= min.score)
            })
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Plugin {
    pub program: PathBuf,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    /// Optional argv for the launcher to print its runtime dependency identity as JSON.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile_identity_args: Option<Vec<String>>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct MemoryProbe {
    pub domains: Vec<String>,
    pub command: Plugin,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ComputeProbe {
    pub queues: Vec<String>,
    pub command: Plugin,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct QueueHealth {
    pub ready: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct RestartPolicy {
    /// Delays after consecutive instance failures. After these, allow one trial per cooldown.
    pub backoff_ms: Vec<u64>,
    pub cooldown_ms: u64,
}
impl Default for RestartPolicy {
    fn default() -> Self {
        Self {
            backoff_ms: vec![250, 500],
            cooldown_ms: 30_000,
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ComputeDevice {
    pub ready: bool,
    pub memory_domains: Vec<String>,
    pub provider: String,
    #[serde(flatten)]
    pub properties: BTreeMap<String, Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}
impl Catalog {
    pub fn compute_ready(&self, id: &str) -> bool {
        if self.compute_devices.is_empty() {
            return self.devices.contains_key(id);
        }
        self.compute_devices.get(id).is_some_and(|d| {
            d.ready
                && !d.memory_domains.is_empty()
                && d.memory_domains
                    .iter()
                    .all(|m| self.devices.contains_key(m))
        })
    }

    pub fn uses_domain(&self, device: &str, domain: &str) -> bool {
        self.compute_devices
            .get(device)
            .map_or(device == domain, |d| {
                d.memory_domains.iter().any(|m| m == domain)
            })
    }
}

fn enabled() -> bool {
    true
}

/// Built-in scheduling policy required by a deployment, when specified.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum Scheduler {
    Interactive,
    InteractiveResident,
    InteractiveMeasured,
    RoundRobin,
}

/// Defaults for a single direct stream. Never change shared service scheduling.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DirectStream {
    #[serde(deserialize_with = "stream_limit")]
    pub turns: u64,
    pub cpu_placement: StreamPlacement,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum StreamPlacement {
    Inherit,
    Compact,
    Pair,
}

fn stream_limit<'de, D: serde::Deserializer<'de>>(d: D) -> Result<u64, D::Error> {
    let n = u64::deserialize(d)?;
    if !(1..=16).contains(&n) {
        return Err(serde::de::Error::custom(
            "expected direct_stream.turns 1..16",
        ));
    }
    Ok(n)
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Catalog {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub direct_stream: Option<DirectStream>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scheduler: Option<Scheduler>,
    /// Shared-service pending queue limit. Fixed deployments default to 128.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_pending_requests: Option<std::num::NonZeroUsize>,
    #[serde(default)]
    pub gpu_reserve_mib: u64,
    #[serde(default)]
    pub restart: RestartPolicy,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prewarm: Vec<String>,
    /// Permit whole-instance retirement of idle fixed workers under demand pressure.
    #[serde(default)]
    pub evict_idle_fixed: bool,
    /// Optional soft wall-clock target for one shared-device batch under interactive scheduling.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch_slice_ms: Option<std::num::NonZeroU64>,
    /// Decline a mixed continuation when live samples favor separate turns.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub adaptive_mixed_batches: bool,
    /// Advisory wall time for an individual cooperative tick.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_slice_ms: Option<std::num::NonZeroU64>,
    #[serde(default)]
    pub live_probe: bool,
    /// None selects legacy Linux/CUDA sampling; an explicit map selects domain owners.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_probes: Option<BTreeMap<String, MemoryProbe>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub compute_probes: BTreeMap<String, ComputeProbe>,
    /// Allow the scheduler to drain compatible resident replicas under admission pressure.
    #[serde(default = "enabled")]
    pub pressure_migration: bool,
    pub version: u32,
    pub devices: Memory,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub compute_devices: BTreeMap<String, ComputeDevice>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub device_probe_errors: BTreeMap<String, String>,
    #[serde(default)]
    pub features: BTreeMap<String, Vec<String>>,
    pub plugins: BTreeMap<String, Plugin>,
    pub plans: Vec<Plan>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkAmount {
    pub unit: String,
    pub count: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InputBoundary {
    #[serde(default)]
    pub update: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Progress {
    /// Model-owned update for a continuing request. A terminal output takes precedence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub work: Option<WorkAmount>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_boundary: Option<InputBoundary>,
    pub phase: String,
    /// Upper bound on remaining same-phase compute steps before completion without further input.
    /// Omit when later stages, external inputs, or resource grants can change this bound.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remaining_steps: Option<u64>,
    /// Expected phase after this safe point. Missing or unknown phases use the full workspace.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_phase: Option<String>,
    #[serde(default)]
    pub telemetry: Value,
    #[serde(default)]
    pub tokens: usize,
    /// Some(value) completes the request, after executor-owned state is released.
    pub output: Option<Value>,
}

#[cfg(test)]
mod stream_tests {
    use super::DirectStream;
    use serde_json::{from_value, json, to_value};

    #[test]
    fn reject_invalid_direct_stream_profiles() {
        let valid = json!({"turns":16,"cpu_placement":"pair"});
        let profile: DirectStream = from_value(valid.clone()).unwrap();
        assert_eq!(to_value(profile).unwrap(), valid);
        for turns in [json!(0), json!(17), json!(true), json!(2.0), json!("1")] {
            assert!(
                from_value::<DirectStream>(json!({"turns":turns,"cpu_placement":"inherit"}))
                    .is_err()
            );
        }
        for invalid in [
            json!({"turns":1}),
            json!({"turns":1,"cpu_placement":"other"}),
            json!({"turns":1,"cpu_placement":"compact","extra":1}),
        ] {
            assert!(from_value::<DirectStream>(invalid).is_err());
        }
    }
}

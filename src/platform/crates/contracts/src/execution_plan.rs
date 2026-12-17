//! Device-neutral control flow supplied by a compiler or model package.
//! The placement Plan still owns resource grants and provider selection.
use crate::{Plan, StageBindings, StateKind};
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ExecutionPlan {
    pub version: u32,
    pub states: BTreeMap<String, StateBinding>,
    pub tasks: BTreeMap<String, Flow>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct StateBinding {
    /// Index into the existing state_spec, not a second allocation.
    pub group: usize,
    pub recovery: Recovery,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Recovery {
    Replay,
    Exact,
    /// The producer certifies prefix stability and keeps the entire history.
    Truncate,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Flow {
    pub entry: String,
    pub phases: BTreeMap<String, Phase>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Phase {
    /// Already topologically ordered. The last value is the phase result.
    pub nodes: Vec<Node>,
    pub next: Vec<String>,
    pub terminal: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Node {
    /// Producer certifies purity with respect to immutable request and declared inputs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reuse: Option<Reuse>,
    pub id: String,
    pub op: String,
    /// Optional stage_composition slot within the current phase.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot: Option<String>,
    #[serde(default)]
    pub inputs: Vec<String>,
    #[serde(default)]
    pub reads: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub write: Option<String>,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Reuse {
    Dependencies,
}

impl Plan {
    pub fn validate_execution_plan(&self) -> Result<()> {
        let Some(ir) = &self.execution_plan else {
            return Ok(());
        };
        ensure!(
            ir.version == 1,
            "unsupported execution_plan version {}",
            ir.version
        );
        ensure!(
            !ir.tasks.is_empty()
                && ir.tasks.len() == self.tasks.len()
                && ir
                    .tasks
                    .keys()
                    .all(|k| !k.trim().is_empty() && self.tasks.contains(k)),
            "execution_plan task coverage mismatch"
        );
        let groups = self
            .state_spec
            .as_ref()
            .map_or(&[][..], |s| s.groups.as_slice());
        let mut mapped = BTreeSet::new();
        for (name, state) in &ir.states {
            let group = groups
                .get(state.group)
                .with_context(|| format!("missing state_spec group for {name}"))?;
            ensure!(
                !name.trim().is_empty() && mapped.insert(state.group),
                "empty or aliased state {name}"
            );
            ensure!(
                state.recovery != Recovery::Truncate || group.kind == StateKind::PagedKv,
                "state {name} cannot truncate without full paged history"
            );
        }
        ensure!(mapped.len() == groups.len(), "unmapped state_spec group");
        let bindings = self
            .stage_composition
            .as_ref()
            .map(|c| c.resolve(&self.compute))
            .transpose()?
            .unwrap_or_default();
        let mut written = BTreeSet::new();
        for (task, flow) in &ir.tasks {
            ir.validate_flow(flow, &bindings, &mut written)
                .with_context(|| format!("invalid execution_plan for {task}"))?;
        }
        ensure!(written.len() == ir.states.len(), "state without producer");
        Ok(())
    }
}

impl ExecutionPlan {
    fn validate_flow<'a>(
        &self,
        flow: &'a Flow,
        bindings: &StageBindings,
        written: &mut BTreeSet<&'a str>,
    ) -> Result<()> {
        let mut reverse = BTreeMap::<&str, Vec<&str>>::new();
        let mut exits = Vec::new();
        for (name, phase) in &flow.phases {
            ensure!(
                !name.trim().is_empty() && !phase.nodes.is_empty(),
                "empty phase {name}"
            );
            if phase.terminal {
                exits.push(name.as_str());
            }
            let mut edges = BTreeSet::new();
            for target in &phase.next {
                ensure!(
                    flow.phases.contains_key(target) && edges.insert(target),
                    "unknown or duplicate transition {name} -> {target}"
                );
                reverse.entry(target).or_default().push(name);
            }
            let mut ids = BTreeSet::new();
            let mut reusable = BTreeSet::new();
            let mut writes = BTreeSet::new();
            for node in &phase.nodes {
                ensure!(
                    !node.id.trim().is_empty() && !node.op.trim().is_empty(),
                    "empty node id or operator"
                );
                ensure!(
                    node.inputs.iter().all(|i| ids.contains(i)),
                    "forward or unknown input at {}",
                    node.id
                );
                ensure!(ids.insert(&node.id), "duplicate node {}", node.id);
                if node.reuse.is_some() {
                    ensure!(
                        node.write.is_none() && node.inputs.iter().all(|id| reusable.contains(id)),
                        "reusable node {} writes state or consumes a dynamic input",
                        node.id
                    );
                    reusable.insert(&node.id);
                }
                if let Some(slot) = &node.slot {
                    ensure!(
                        bindings.get(name).is_some_and(|s| s.contains_key(slot)),
                        "unbound slot {name}.{slot}"
                    );
                }
                for read in &node.reads {
                    ensure!(self.states.contains_key(read), "unknown state {read}");
                }
                if let Some(write) = &node.write {
                    ensure!(
                        self.states.contains_key(write) && writes.insert(write),
                        "unknown or multiply written state {write}"
                    );
                    written.insert(write);
                }
            }
        }
        let mut todo = vec![flow.entry.as_str()];
        let mut reached = BTreeSet::new();
        while let Some(id) = todo.pop() {
            if reached.insert(id) {
                let p = flow.phases.get(id).context("unknown entry phase")?;
                todo.extend(p.next.iter().map(String::as_str));
            }
        }
        ensure!(reached.len() == flow.phases.len(), "unreachable phase");
        while let Some(id) = exits.pop() {
            if reached.remove(id) {
                exits.extend(reverse.get(id).into_iter().flatten().copied());
            }
        }
        ensure!(reached.is_empty(), "phase cannot reach a terminal");
        Ok(())
    }
}

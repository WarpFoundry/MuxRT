//! Host-owned rollback to the last explicitly saved and acknowledged input boundary.
use super::*;
use host_state::HostCheckpoint;

impl Executor {
    pub(super) fn check_destination(
        &self,
        id: &str,
        target: &Executor,
    ) -> Result<SessionAdmission> {
        ensure!(
            self.plan.model == target.plan.model,
            "different logical model"
        );
        ensure!(
            contracts::snapshot_compatibility(self.load_report(), target.load_report())
                != Some(false),
            "incompatible snapshot protocol or group"
        );
        ensure!(
            self.plan.revision() == target.plan.revision(),
            "different model artifact revisions"
        );
        let admission = self.sessions.get(id).context("unknown live session")?;
        ensure!(
            !target.sessions.contains_key(id),
            "destination already owns session {id}"
        );
        ensure!(
            target.plan.tasks.contains(&admission.task),
            "destination does not support task {}",
            admission.task
        );
        if let Some((path, max)) = target
            .plan
            .array_mismatch(&admission.task, |p| admission.array_lengths.get(p).copied())
        {
            anyhow::bail!(
                "destination input constraint: {path} requires an array with at most {max} items"
            );
        }
        for (path, expected) in &target.plan.input_equals {
            ensure!(
                match admission.matched.get(path) {
                    Some(Some(v)) => v == expected,
                    Some(None) => target.plan.input_optional.contains(path),
                    None => false,
                },
                "destination input constraint at {path} was not matched at admission"
            );
        }
        Ok(admission.clone())
    }

    /// Save the published input boundary in host memory without suspending the session.
    /// A subsequent successful input or execution step supersedes this recovery point.
    pub fn save_input_boundary(
        &mut self,
        id: &str,
        next_sequence: u64,
        partial: &Value,
        staging_bytes: u64,
    ) -> Result<u64> {
        let session = self.sessions.get_mut(id).context("unknown live session")?;
        let folder = tempfile::tempdir()?;
        self.instance.boundary_snapshot(
            "export",
            id,
            folder.path(),
            staging_bytes,
            next_sequence,
            partial,
        )?;
        let image = HostCheckpoint::capture(folder.path(), staging_bytes)?;
        let bytes = image.bytes();
        session.checkpoint = Some(image);
        Ok(bytes)
    }

    /// After source process exit, resume on a compatible executor at the caller's saved boundary.
    /// The restore itself emits no model output and consumes no additional input.
    pub fn recover_input_boundary(
        &mut self,
        id: &str,
        target: &mut Executor,
        next_sequence: u64,
        partial: &Value,
    ) -> Result<Value> {
        ensure!(
            self.instance.try_wait()?.is_some(),
            "source worker is still running"
        );
        let admission = self.check_destination(id, target)?;
        ensure!(
            contracts::snapshot_compatibility(self.load_report(), target.load_report())
                == Some(true),
            "recovery requires a confirmed snapshot protocol and group"
        );
        let image = admission
            .checkpoint
            .as_ref()
            .context("no saved checkpoint for the last committed progress")?;
        let folder = tempfile::tempdir()?;
        image.materialize(folder.path())?;
        let receipt = target.instance.boundary_snapshot(
            "restore",
            id,
            folder.path(),
            image.bytes(),
            next_sequence,
            partial,
        )?;
        target.sessions.insert(id.to_owned(), admission);
        self.sessions.remove(id);
        Ok(receipt)
    }
}

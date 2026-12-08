//! Scheduler diagnostics at the decision site. Consumers choose how to retain or log them.
use super::Action;

/// Observations from a traced deadline request's real admission pass.
/// The plan is the candidate being checked, or the worker receiving a reclaim command.
#[derive(serde::Serialize)]
#[serde(tag = "reason", rename_all = "snake_case")]
pub enum AdmissionObservation<'a> {
    ComputeBusy {
        queue: &'a str,
    },
    SessionLimit,
    MissingMemorySample,
    Memory {
        domain: &'a str,
        request_mib: u64,
        ledger_free_mib: u64,
        grantable_mib: Option<u64>,
        after_settlement_mib: Option<u64>,
        waiting_for_sample: bool,
    },
    Reclaim {
        op: &'static str,
        domain: &'a str,
        requested_mib: u64,
    },
}

impl<'a> AdmissionObservation<'a> {
    pub(super) fn reclaim(action: &'a Action) -> Option<Self> {
        let (op, domain, requested_mib) = match action {
            Action::TrimMemory { domain, mib, .. } => ("trim_memory", domain, *mib),
            Action::TrimWeights { domain, mib, .. } => ("trim_weights", domain, *mib),
            Action::RevokePool { domain, mib, .. } => ("revoke_pool", domain, *mib),
            _ => return None,
        };
        Some(Self::Reclaim {
            op,
            domain,
            requested_mib,
        })
    }
}

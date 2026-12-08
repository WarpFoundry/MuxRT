use super::*;

/// A stream can lose its worker after the caller received an input boundary.
#[derive(Debug)]
pub struct StreamLoss {
    pub plan: String,
    pub reason: String,
    pub launch_domain: Option<String>,
    pub last_boundary_next_sequence: Option<u64>,
    pub unconfirmed_input_sequence: Option<u64>,
}

impl StreamLoss {
    pub fn response(&self) -> Value {
        let mut reply = json!({"error":self.reason,"error_kind":"worker_failure","plan":self.plan});
        if let Some(domain) = &self.launch_domain {
            reply["error_kind"] = json!("launch_capacity_denied");
            reply["domain"] = json!(domain);
        }
        if let Some(seq) = self.last_boundary_next_sequence {
            reply["last_boundary_next_sequence"] = json!(seq);
        }
        if let Some(seq) = self.unconfirmed_input_sequence {
            reply["unconfirmed_input_sequence"] = json!(seq);
        }
        reply
    }
}

impl std::fmt::Display for StreamLoss {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.launch_domain.is_some() {
            return f.write_str(&self.reason);
        }
        write!(
            f,
            "stream lost its worker on {}: {}",
            self.plan, self.reason
        )
    }
}

impl std::error::Error for StreamLoss {}

/// Terminal notifications for callers between two input requests.
#[derive(Default)]
pub(super) struct StreamReceipts(VecDeque<(String, anyhow::Error)>);

impl StreamReceipts {
    pub(super) fn take(&mut self, id: &str) -> Option<anyhow::Error> {
        let index = self.0.iter().position(|(key, _)| key == id)?;
        self.0.remove(index).map(|(_, receipt)| receipt)
    }

    pub(super) fn remember(&mut self, id: &str, receipt: impl Into<anyhow::Error>) {
        if self.0.len() == 256 {
            self.0.pop_front();
        }
        self.0.push_back((id.to_owned(), receipt.into()));
    }
}

impl Dispatcher {
    pub fn append_input(&mut self, id: &str, chunk: InputChunk) -> Result<()> {
        self.append_input_with_target(id, chunk, None)
    }

    /// A soft target covers this append through its next boundary or completion.
    pub fn append_input_with_target(
        &mut self,
        id: &str,
        chunk: InputChunk,
        target_ms: Option<std::num::NonZeroU64>,
    ) -> Result<()> {
        if let Some(receipt) = self.stream_receipts.take(id) {
            return Err(receipt);
        }
        let e = self
            .entries
            .get_mut(id)
            .ok_or_else(|| anyhow::anyhow!("unknown session {id}"))?;
        let now = Instant::now();
        if e.input_wait && e.remaining_ms(now) == Some(0.) {
            e.cancelled = true;
            return Err(e.stream_deadline(&self.catalog, now, true).into());
        }
        ensure!(
            e.input_wait && !e.cancelled,
            "session is not waiting for input"
        );
        ensure!(
            chunk.sequence == e.next_input,
            "expected input sequence {}",
            e.next_input
        );
        e.input_accepted_at = Some(now);
        e.input_target_ms = target_ms;
        e.input_slice_start_ms = e.working_ms;
        e.next_input += 1;
        // Appending changes the state used to predict the next forward.
        e.next_work_mib = None;
        e.pending_input = Some(chunk);
        e.input_wait = false;
        e.since = self.tick;
        Ok(())
    }
    pub fn input_rejected(&mut self, action: &Action) {
        self.retry_rejected_input(action, 0.);
    }
    /// Only send a retryable input error while the session can still accept a correction.
    pub fn retry_rejected_input(&mut self, action: &Action, ms: f64) -> bool {
        if let Action::Input { plan, id, chunk } = action {
            self.residents.get_mut(plan).unwrap().busy = None;
            let e = self.entries.get_mut(id).unwrap();
            e.in_step = false;
            e.input_target_ms = None;
            e.next_input = chunk.sequence;
            e.working_ms += ms;
            e.cancelled |= e.remaining_ms(Instant::now()) == Some(0.);
            e.input_wait = !e.cancelled;
            return e.input_wait;
        }
        false
    }
    pub fn close_input_on_eof(&mut self) {
        for e in self.entries.values_mut().filter(|e| e.input_wait) {
            e.cancelled = true;
        }
    }
}

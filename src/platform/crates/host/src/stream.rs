use crate::{Executor, InputChunk, Request};
use anyhow::{Context, Result};
use serde_json::{json, Value};
use std::io::{BufRead, Write};

impl Executor {
    /// Run one self-contained request to completion using the deployment turn limit.
    pub fn complete(&mut self, job: Request) -> Result<Value> {
        self.complete_with_input(job, |_| {
            anyhow::bail!("completion requires a self-contained request")
        })
    }

    /// Drive one request on an idle executor. The callback receives each
    /// model-defined partial update and returns the next sequenced input.
    /// Returning an error cancels this request before returning to the caller.
    /// If cancellation also fails, drop the executor.
    pub fn complete_with_input(
        &mut self,
        job: Request,
        next: impl FnMut(Value) -> Result<InputChunk>,
    ) -> Result<Value> {
        anyhow::ensure!(
            self.sessions.is_empty(),
            "completion needs an idle executor"
        );
        self.drive(job, self.stream_turns, None, next)
    }

    fn drive(
        &mut self,
        job: Request,
        limit: u64,
        mut trace: Option<&mut Vec<Value>>,
        mut next: impl FnMut(Value) -> Result<InputChunk>,
    ) -> Result<Value> {
        let combine = limit > 1 && !job.trace && self.sessions.is_empty();
        let id = job.id.clone();
        let mut step = self.start(job)?;
        loop {
            if let Some(steps) = &mut trace {
                steps.push(json!({"phase":step.phase,"resources":step.telemetry}));
            }
            if let Some(output) = step.output {
                return Ok(output);
            }
            let chunk = step.input_boundary.map(|b| next(b.update)).transpose();
            let progress = chunk.and_then(|input| {
                if combine {
                    self.apply(crate::InstanceCommand::StreamTurns {
                        id: &id,
                        limit,
                        chunk: input.as_ref(),
                    })
                } else if let Some(input) = input {
                    self.append_input(&id, input)
                } else {
                    self.step(&id)
                }
            });
            step = match progress {
                Ok(step) => step,
                Err(error) => {
                    // A rejected chunk can leave a retryable session. The
                    // high-level call owns it until completion or cancellation.
                    if self.sessions.contains_key(&id) {
                        self.cancel(&id).with_context(|| {
                            format!("failed to cancel {id} after stream error: {error:#}")
                        })?;
                    }
                    return Err(error);
                }
            };
        }
    }
}

/// Execute a JSONL request, accepting one chunk after each partial response.
/// With reuse enabled, serve sequential requests on the same loaded executor
/// until EOF. A protocol or I/O error ends the stream. Drop the executor then.
pub fn stream_jsonl(
    exec: &mut Executor,
    input: impl BufRead,
    output: impl Write,
    reuse: bool,
) -> Result<()> {
    stream_with_turns(exec, input, output, reuse, exec.stream_turns)
}

pub(crate) fn stream_with_turns(
    exec: &mut Executor,
    input: impl BufRead,
    mut output: impl Write,
    reuse: bool,
    limit: u64,
) -> Result<()> {
    anyhow::ensure!((1..=16).contains(&limit), "expected 1 to 16 stream turns");
    let mut lines = input.lines();
    let mut line = lines.next().context("missing request")??;
    loop {
        let job: Request = serde_json::from_str(&line)?;
        let mut trace = (reuse && job.trace).then(Vec::new);
        let value = exec.drive(job, limit, trace.as_mut(), |partial| {
            writeln!(output, "{}", json!({"partial":partial}))?;
            output.flush()?;
            Ok(serde_json::from_str(
                &lines.next().context("stream ended before final input")??,
            )?)
        })?;
        let mut reply = json!({"ok":value});
        if let Some(steps) = trace {
            reply["trace"] = steps.into();
        }
        writeln!(output, "{reply}")?;
        output.flush()?;
        if !reuse {
            break;
        }
        let Some(next) = lines.next() else { break };
        line = next?;
    }
    Ok(())
}

use crate::Executor;
use anyhow::{Context, Result};
use std::io::{BufRead, Write};

impl Executor {
    /// Run one self-contained request to completion using the deployment turn limit.
    /// Use start and append_input instead for interactive requests.
    pub fn complete(&mut self, job: crate::Request) -> Result<serde_json::Value> {
        anyhow::ensure!(
            self.sessions.is_empty(),
            "completion needs an idle executor"
        );
        let id = job.id.clone();
        let limit = if job.trace { 1 } else { self.stream_turns };
        let mut step = self.start(job)?;
        loop {
            if let Some(output) = step.output {
                return Ok(output);
            }
            if step.input_boundary.is_some() {
                self.cancel(&id)?;
                anyhow::bail!("completion requires a self-contained request");
            }
            step = self.advance_stream(&id, limit)?;
        }
    }

    fn advance_stream(&mut self, id: &str, limit: u64) -> Result<crate::Progress> {
        if limit > 1 {
            self.apply(crate::InstanceCommand::StreamTurns {
                id,
                limit,
                chunk: None,
            })
        } else {
            self.step(id)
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
        let job: crate::Request = serde_json::from_str(&line)?;
        let trace = reuse && job.trace;
        let combine = limit > 1 && !job.trace && exec.sessions.is_empty();
        let id = job.id.clone();
        let mut steps = Vec::new();
        let mut step = exec.start(job)?;
        loop {
            if trace {
                steps.push(serde_json::json!({"phase":step.phase,"resources":step.telemetry}));
            }
            if let Some(value) = step.output {
                let mut reply = serde_json::json!({"ok":value});
                if trace {
                    reply["trace"] = steps.into();
                }
                writeln!(output, "{reply}")?;
                output.flush()?;
                break;
            }
            step = if let Some(boundary) = step.input_boundary {
                writeln!(output, "{}", serde_json::json!({"partial":boundary.update}))?;
                output.flush()?;
                let chunk = serde_json::from_str(
                    &lines.next().context("stream ended before final input")??,
                )?;
                if combine {
                    exec.apply(crate::InstanceCommand::StreamTurns {
                        id: &id,
                        limit,
                        chunk: Some(&chunk),
                    })?
                } else {
                    exec.append_input(&id, chunk)?
                }
            } else {
                exec.advance_stream(&id, if combine { limit } else { 1 })?
            };
        }
        if !reuse {
            break;
        }
        let Some(next) = lines.next() else { break };
        line = next?;
    }
    Ok(())
}

use crate::Executor;
use anyhow::{Context, Result};
use std::io::{BufRead, Write};

/// Execute a JSONL request, accepting one chunk after each partial response.
/// With reuse enabled, serve sequential requests on the same loaded executor
/// until EOF. A protocol or I/O error ends the stream. Drop the executor then.
pub fn stream_jsonl(
    exec: &mut Executor,
    input: impl BufRead,
    mut output: impl Write,
    reuse: bool,
) -> Result<()> {
    let mut lines = input.lines();
    let mut line = lines.next().context("missing request")??;
    loop {
        let job: crate::Request = serde_json::from_str(&line)?;
        let trace = reuse && job.trace;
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
                exec.append_input(&id, chunk)?
            } else {
                exec.step(&id)?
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

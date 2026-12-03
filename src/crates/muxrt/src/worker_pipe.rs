//! One deadline covers writing a command and waiting for its reply.
use rustix::event::{poll, PollFd, PollFlags, Timespec};
use serde_json::Value;
use std::{
    io::{self, BufRead, BufReader, BufWriter, Write},
    os::fd::AsFd,
    process::{ChildStdin, ChildStdout},
    time::{Duration, Instant},
};

pub(super) struct CommandBudget {
    start: Instant,
    timeout: Duration,
}

impl CommandBudget {
    pub(super) fn new(timeout: Duration) -> Self {
        Self {
            start: Instant::now(),
            timeout,
        }
    }

    pub(super) fn remaining(&self) -> io::Result<Duration> {
        self.timeout
            .checked_sub(self.start.elapsed())
            .ok_or_else(|| io::ErrorKind::TimedOut.into())
    }

    fn wait(&self, fd: &impl AsFd, interest: PollFlags) -> io::Result<()> {
        loop {
            let timeout = Timespec::try_from(self.remaining()?).map_err(io::Error::other)?;
            match poll(&mut [PollFd::new(fd, interest)], Some(&timeout)) {
                Ok(0) => return Err(io::ErrorKind::TimedOut.into()),
                Ok(_) => return Ok(()),
                Err(rustix::io::Errno::INTR) => continue,
                Err(e) => return Err(e.into()),
            }
        }
    }

    /// Read from this worker's private pipe on the command thread. Keep complete
    /// frames in the buffer and enforce the write/read deadline across partial lines.
    pub(super) fn receive(&self, reader: &mut BufReader<ChildStdout>) -> io::Result<Option<Value>> {
        let mut line = Vec::new();
        loop {
            self.remaining()?;
            match reader.fill_buf() {
                Ok([]) if line.is_empty() => return Ok(None),
                Ok([]) => return Ok(Some(serde_json::from_slice(&line)?)),
                Ok(bytes) => {
                    let end = bytes.iter().position(|&b| b == b'\n');
                    if let Some(end) = end {
                        let value = if line.is_empty() {
                            serde_json::from_slice(&bytes[..end])?
                        } else {
                            line.extend_from_slice(&bytes[..end]);
                            serde_json::from_slice(&line)?
                        };
                        reader.consume(end + 1);
                        return Ok(Some(value));
                    }
                    let count = bytes.len();
                    line.extend_from_slice(bytes);
                    reader.consume(count);
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    self.wait(reader.get_ref(), PollFlags::IN)?;
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
    }

    pub(super) fn send(
        &self,
        pipe: &mut ChildStdin,
        value: &impl serde::Serialize,
    ) -> io::Result<()> {
        let mut output = BufWriter::new(Writer { pipe, budget: self });
        serde_json::to_writer(&mut output, value)?;
        output.write_all(b"\n")?;
        output.flush()
    }
}

struct Writer<'a> {
    pipe: &'a mut ChildStdin,
    budget: &'a CommandBudget,
}

impl Write for Writer<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        loop {
            self.budget.remaining()?;
            match self.pipe.write(bytes) {
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    self.budget.wait(self.pipe, PollFlags::OUT)?;
                }
                result => return result,
            }
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        self.pipe.flush()
    }
}

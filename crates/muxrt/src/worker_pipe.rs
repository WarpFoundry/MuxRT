//! One deadline covers writing a command and waiting for its reply.
use rustix::event::{poll, PollFd, PollFlags, Timespec};
use std::{
    io::{self, BufWriter, Write},
    process::ChildStdin,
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

    pub(super) fn send(&self, pipe: &mut ChildStdin, value: &serde_json::Value) -> io::Result<()> {
        let mut output = BufWriter::new(Writer { pipe, budget: self });
        writeln!(output, "{value}")?;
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
            let left = self.budget.remaining()?;
            match self.pipe.write(bytes) {
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    let timeout = Timespec::try_from(left).map_err(io::Error::other)?;
                    let mut fds = [PollFd::new(&*self.pipe, PollFlags::OUT)];
                    match poll(&mut fds, Some(&timeout)) {
                        Ok(0) => return Err(io::ErrorKind::TimedOut.into()),
                        Ok(_) | Err(rustix::io::Errno::INTR) => continue,
                        Err(e) => return Err(e.into()),
                    }
                }
                result => return result,
            }
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        self.pipe.flush()
    }
}

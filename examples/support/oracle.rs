use std::io::{self, Read};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use super::Result;

enum ChildExit {
    Success,
    Failure,
}

enum ChildWatch {
    PidFd(OwnedFd),
    Polling,
    Exited(ChildExit),
}

pub(super) struct Oracle {
    child: Child,
    watch: ChildWatch,
    read_idle: Duration,
    exit_grace: Duration,
    eof: bool,
    needs_reap: bool,
}

impl Oracle {
    pub(super) fn spawn(
        command: &mut Command,
        read_idle: Duration,
        exit_grace: Duration,
    ) -> io::Result<Self> {
        // Linux can discard exit status and release the child's PID without
        // a wait. Both the protocol check and group cleanup require that
        // the leader stays waitable until we reap it.
        let mut action = std::mem::MaybeUninit::<libc::sigaction>::uninit();
        // SAFETY: the null input only queries the disposition, and action
        // has space for the returned sigaction.
        if unsafe { libc::sigaction(libc::SIGCHLD, std::ptr::null(), action.as_mut_ptr()) } < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: a successful query initialized action.
        let action = unsafe { action.assume_init() };
        if action.sa_sigaction == libc::SIG_IGN || action.sa_flags & libc::SA_NOCLDWAIT != 0 {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "cannot supervise llama oracle with SIGCHLD ignored or SA_NOCLDWAIT set",
            ));
        }

        let parent = std::process::id() as libc::pid_t;
        // The separate group does not receive terminal interrupts delivered to
        // the verifier. Stop the direct oracle even if Drop cannot run.
        // SAFETY: The child hook only makes Linux syscalls and constructs OS
        // errors, without allocating or locking after fork.
        unsafe {
            command.pre_exec(move || {
                let signal = libc::SIGKILL as libc::c_ulong;
                let unused: libc::c_ulong = 0;
                if libc::prctl(libc::PR_SET_PDEATHSIG, signal, unused, unused, unused) < 0 {
                    return Err(io::Error::last_os_error());
                }
                // The kernel cannot notify us if the parent died before prctl.
                if libc::getppid() != parent {
                    return Err(io::Error::from_raw_os_error(libc::ECHILD));
                }
                Ok(())
            });
        }
        let mut oracle = Self {
            // A wrapper can have subprocesses that inherit its stdout pipe.
            child: command.stdout(Stdio::piped()).process_group(0).spawn()?,
            watch: ChildWatch::Polling,
            read_idle,
            exit_grace,
            eof: false,
            needs_reap: true,
        };
        let fd = oracle
            .child
            .stdout
            .as_ref()
            .expect("piped stdout")
            .as_raw_fd();
        // SAFETY: fd is the owned read end (not shared with the child).
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
        if flags < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: fd remains open and F_SETFL takes an integer flags argument.
        if unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) } < 0 {
            return Err(io::Error::last_os_error());
        }
        oracle.watch = watch_exit(oracle.child.id())?;
        Ok(oracle)
    }

    pub(super) fn run<T>(mut self, compare: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        // No more input can be sent once the read-only comparison begins.
        // Close an optional input pipe so an EOF-driven wrapper can finish.
        drop(self.child.stdin.take());
        let result = compare(&mut self);
        // EOF and the leader's exit share one shutdown allowance.
        let shutdown_started = Instant::now();
        let result = result.and_then(|value| {
            // A successful comparison must still consume the entire protocol
            // stream. Cancellation below must never turn missing EOF into success.
            let trailing = self
                .read_with_timeout(&mut [0], self.exit_grace, Some(shutdown_started))
                .map_err(|error| format!("waiting for end of oracle output: {error}"))?;
            if trailing != 0 {
                return Err("oracle wrote extra binary data after the expected rows".into());
            }
            Ok(value)
        });
        let shutdown = self.finish(shutdown_started);
        match (result, shutdown) {
            (result, Ok(())) => result,
            (Ok(_), Err(error)) => Err(error),
            (Err(error), Err(shutdown)) => Err(format!("{error}; {shutdown}").into()),
        }
    }

    fn finish(&mut self, shutdown_started: Instant) -> Result {
        if self.eof {
            // EOF can arrive before wait status is available. Use only the
            // rest of the allowance to collect the real exit status.
            return match self.wait_for_exit(shutdown_started) {
                Ok(()) => {
                    // The leader may have left workers that closed stdout.
                    // Signal them before reaping releases the group ID.
                    let stopped = kill_group(&self.child);
                    let status = self
                        .reap()
                        .map_err(|error| format!("failed to reap llama oracle: {error}"))?;
                    stopped.map_err(|error| format!("failed to stop llama oracle: {error}"))?;
                    check_status(status)
                }
                Err(error) => {
                    let error = format!("waiting for llama oracle after stdout closed: {error}");
                    match self.stop() {
                        Ok(_) => Err(error.into()),
                        Err(cleanup) => {
                            Err(format!("{error}; failed to stop llama oracle: {cleanup}").into())
                        }
                    }
                }
            };
        }
        // A worker can hold stdout open after the leader has already died.
        // Only suppress SIGKILL if we initiated cancellation before exit was observed.
        let already_exited = matches!(self.watch, ChildWatch::Exited(_))
            || child_exit(self.child.id())
                .map_err(|error| format!("checking llama oracle exit: {error}"))?
                .is_some();
        let status = self
            .stop()
            .map_err(|error| format!("failed to stop llama oracle: {error}"))?;
        if !already_exited && status.signal() == Some(libc::SIGKILL) {
            Ok(()) // Cancellation is not a second failure.
        } else {
            check_status(status)
        }
    }

    fn stop(&mut self) -> io::Result<ExitStatus> {
        let group = kill_group(&self.child);
        // A wrapper can join another process group while its workers remain
        // in the original one. Signaling that group does not stop the leader.
        let leader = match self.child.kill() {
            // It can exit between signaling the group and the direct child.
            Err(error) if error.raw_os_error() != Some(libc::ESRCH) => Err(error),
            _ => Ok(()),
        };
        // Cancellation has its own allowance to wait for and reap the child.
        let status = self
            .wait_for_exit(Instant::now())
            .and_then(|()| self.reap());
        group.and(leader).and(status)
    }

    fn reap(&mut self) -> io::Result<ExitStatus> {
        let status = self.child.wait()?;
        self.needs_reap = false;
        Ok(status)
    }

    fn wait_for_exit(&self, started: Instant) -> io::Result<()> {
        if matches!(self.watch, ChildWatch::Exited(_)) {
            return Ok(());
        }
        let timeout = self.exit_grace;
        while child_exit(self.child.id())?.is_none() {
            let left = timeout.saturating_sub(started.elapsed());
            if left.is_zero() {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    format!("child did not exit within {timeout:?}"),
                ));
            }
            if let ChildWatch::PidFd(watch) = &self.watch {
                match poll_readable(&mut [poll_input(watch.as_raw_fd())], left) {
                    Ok(_) => (),
                    Err(error) if error.kind() == io::ErrorKind::Interrupted => (),
                    Err(error) => return Err(error),
                }
            } else {
                thread::sleep(left.min(Duration::from_millis(10)));
            }
        }
        Ok(())
    }

    fn read_with_timeout(
        &mut self,
        buf: &mut [u8],
        idle: Duration,
        mut started: Option<Instant>,
    ) -> io::Result<usize> {
        if buf.is_empty() || self.eof {
            return Ok(0);
        }
        let child = self.child.id();
        let stdout = self.child.stdout.as_mut().expect("piped stdout");
        // Already buffered data needs neither a poll nor a clock read. If
        // this is a normal read, start its inactivity allowance on demand.
        loop {
            let interrupted = match stdout.read(buf) {
                Ok(n) => {
                    self.eof = n == 0;
                    return Ok(n);
                }
                Err(error) if error.kind() == io::ErrorKind::Interrupted => true,
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                    if matches!(self.watch, ChildWatch::Exited(ChildExit::Failure)) {
                        return Err(io::Error::new(
                            io::ErrorKind::BrokenPipe,
                            "oracle leader exited unsuccessfully while stdout remained open",
                        ));
                    }
                    false
                }
                Err(error) => return Err(error),
            };
            let started = *started.get_or_insert_with(Instant::now);
            let out = poll_input(stdout.as_raw_fd());
            loop {
                let left = idle.saturating_sub(started.elapsed());
                if left.is_zero() {
                    return Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        format!("no bytes received on stdout for {idle:?}"),
                    ));
                }
                if interrupted {
                    break;
                }
                let (exit_fd, fallback) = match &self.watch {
                    ChildWatch::PidFd(watch) => (watch.as_raw_fd(), false),
                    ChildWatch::Polling => (-1, true),
                    ChildWatch::Exited(_) => (-1, false),
                };
                let mut fds = [out, poll_input(exit_fd)];
                let interval = if fallback {
                    left.min(Duration::from_millis(100))
                } else {
                    left
                };
                let ready = match poll_readable(&mut fds, interval) {
                    Ok(ready) => ready,
                    Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                    Err(error) => return Err(error),
                };
                if (fds[1].revents != 0 || (fallback && !ready))
                    && let Some(exit) = child_exit(child)?
                {
                    // A successful leader can leave stdout open in a worker.
                    // Stop watching the leader and continue waiting for bytes.
                    self.watch = ChildWatch::Exited(exit);
                }
                if fds[0].revents != 0
                    || matches!(self.watch, ChildWatch::Exited(ChildExit::Failure))
                {
                    // Drain buffered output or EOF before reporting a
                    // stalled pipe whose leader has already failed.
                    break;
                }
            }
        }
    }
}

impl Read for Oracle {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.read_with_timeout(buf, self.read_idle, None)
    }
}

impl Drop for Oracle {
    fn drop(&mut self) {
        // Also stop and reap on setup failure or panic during comparison.
        if self.needs_reap
            && let Err(error) = self.stop()
        {
            eprintln!("failed to stop llama oracle: {error}");
        }
    }
}

fn watch_exit(child: u32) -> io::Result<ChildWatch> {
    // SAFETY: A live or unreaped child keeps this PID stable, and zero is
    // a valid flag word. The kernel returns a fresh close-on-exec descriptor.
    let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, child as libc::pid_t, 0_u32) };
    if fd >= 0 {
        // SAFETY: a successful pidfd_open returned a new owned descriptor.
        return Ok(ChildWatch::PidFd(unsafe {
            OwnedFd::from_raw_fd(fd as libc::c_int)
        }));
    }
    let error = io::Error::last_os_error();
    match error.raw_os_error() {
        // Older kernels and containers can lack or disallow pidfd_open.
        Some(libc::ENOSYS | libc::ENODEV | libc::EPERM | libc::EACCES) => Ok(ChildWatch::Polling),
        _ => Err(error),
    }
}

fn child_exit(child: u32) -> io::Result<Option<ChildExit>> {
    // SAFETY: an all-zero siginfo_t is valid.
    let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
    loop {
        // SAFETY: info is writable. WNOWAIT keeps the observed child unreaped.
        let waited = unsafe {
            libc::waitid(
                libc::P_PID,
                child as libc::id_t,
                &mut info,
                libc::WEXITED | libc::WNOHANG | libc::WNOWAIT,
            )
        };
        if waited == 0 {
            // SAFETY: WEXITED and WNOHANG set si_pid to the child's PID or
            // zero. WEXITED initialized si_status if it reported an exit.
            return Ok((unsafe { info.si_pid() } != 0).then(|| {
                if info.si_code == libc::CLD_EXITED && unsafe { info.si_status() } == 0 {
                    ChildExit::Success
                } else {
                    ChildExit::Failure
                }
            }));
        }
        let error = io::Error::last_os_error();
        if error.kind() != io::ErrorKind::Interrupted {
            return Err(error);
        }
    }
}

fn poll_input(fd: libc::c_int) -> libc::pollfd {
    libc::pollfd {
        fd,
        events: libc::POLLIN,
        revents: 0,
    }
}

fn poll_readable(fds: &mut [libc::pollfd], timeout: Duration) -> io::Result<bool> {
    let millis = timeout.as_millis().clamp(1, libc::c_int::MAX as u128) as libc::c_int;
    // SAFETY: fds contains initialized entries. Open descriptors remain
    // live for the call; poll ignores entries with a negative fd.
    let ready = unsafe { libc::poll(fds.as_mut_ptr(), fds.len() as libc::nfds_t, millis) };
    if ready >= 0 {
        Ok(ready != 0)
    } else {
        Err(io::Error::last_os_error())
    }
}

fn kill_group(child: &Child) -> io::Result<()> {
    // ESRCH is harmless: the leader can leave an empty group behind.
    // SAFETY: the child was placed in its own process group, and has not been
    // reaped, so its PID cannot have been recycled into an unrelated group.
    if unsafe { libc::killpg(child.id() as libc::pid_t, libc::SIGKILL) } < 0 {
        let error = io::Error::last_os_error();
        if error.raw_os_error() != Some(libc::ESRCH) {
            return Err(error);
        }
    }
    Ok(())
}

fn check_status(status: ExitStatus) -> Result {
    if status.success() {
        Ok(())
    } else {
        Err(format!("llama oracle exited with {status}").into())
    }
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader};

    use super::super::{ORACLE_CHUNK_LOGITS, OracleRow, read_oracle_row};
    use super::*;

    const SHORT: Duration = Duration::from_millis(100);
    const STARTUP: Duration = Duration::from_secs(5);

    fn script<T>(
        body: &str,
        read_idle: Duration,
        compare: impl FnOnce(&mut Oracle) -> Result<T>,
    ) -> Result<T> {
        let oracle = Oracle::spawn(
            Command::new("/bin/sh")
                .args(["-c", body])
                .stdin(Stdio::null()),
            read_idle,
            SHORT,
        )
        .unwrap();
        let pid = oracle.child.id() as libc::pid_t;
        let outcome = oracle.run(compare);
        assert_reaped(pid);
        outcome
    }

    fn assert_reaped(pid: libc::pid_t) {
        let mut status = 0;
        // SAFETY: this only probes our own child without blocking, and status
        // points to a writable integer. A reaped child yields ECHILD.
        let waited = unsafe { libc::waitpid(pid, &mut status, libc::WNOHANG) };
        let error = io::Error::last_os_error();
        assert_eq!(waited, -1, "oracle child {pid} was not reaped");
        assert_eq!(error.raw_os_error(), Some(libc::ECHILD));
    }

    fn read_first_row(stdout: &mut Oracle) -> Result<OracleRow> {
        let mut buf = [0.0; ORACLE_CHUNK_LOGITS];
        read_oracle_row(stdout, &mut buf, 2, 1, None)
    }

    #[test]
    fn silent_oracle_times_out_and_is_reaped() {
        // A finite sleep keeps even a broken, blocking transport test bounded.
        let error = script("exec sleep 10", SHORT, read_first_row)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("oracle binary row 1 is missing or incomplete"),
            "{error}"
        );
        assert!(error.contains("no bytes received on stdout"), "{error}");
    }

    #[test]
    fn premature_oracle_exit_reports_row_and_status() {
        for body in ["exit 7", r"printf '\000\000\200\077\000'; exit 7"] {
            let error = script(body, STARTUP, read_first_row)
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("oracle binary row 1 is missing or incomplete"),
                "{error}"
            );
            assert!(
                error.contains("llama oracle exited with exit status: 7"),
                "{error}"
            );
        }
    }

    #[test]
    fn oracle_reports_preexisting_sigkill_without_stdout_eof() {
        // A worker inherits stdout. An already failed leader must not leave
        // the reader waiting for the pipe to become readable or reach EOF.
        for use_watch in [true, false] {
            let error = script("sleep 10 & kill -KILL $$", STARTUP, |stdout| {
                if !use_watch {
                    stdout.watch = ChildWatch::Polling;
                }
                read_first_row(stdout)
            })
            .unwrap_err()
            .to_string();
            assert!(
                error.contains("oracle binary row 1 is missing or incomplete"),
                "{error}"
            );
            assert!(
                error.contains("oracle leader exited unsuccessfully while stdout remained open"),
                "{error}"
            );
            assert!(
                error.contains("llama oracle exited with signal: 9"),
                "{error}"
            );
        }
    }

    #[test]
    fn oracle_rejects_auto_reaped_children() {
        const PROBE: &str = "BOTPSY_TEST_ORACLE_AUTO_REAP";
        if std::env::var_os(PROBE).is_some() {
            let reject = || {
                let error = Oracle::spawn(
                    Command::new("/bin/sh")
                        .args(["-c", r"printf '\000\000\200\077\000\000\000\100'"])
                        .stdin(Stdio::null()),
                    STARTUP,
                    SHORT,
                )
                .err()
                .expect("the verifier launched an oracle whose exit status it cannot collect");
                assert_eq!(error.kind(), io::ErrorKind::Unsupported);
                assert!(error.to_string().contains("SIGCHLD"), "{error}");
            };
            reject();

            // Exercise the other Linux auto-reap disposition in the same
            // isolated process, leaving the test runner's disposition alone.
            // SAFETY: zero initializes the flags and an empty signal mask.
            let mut action: libc::sigaction = unsafe { std::mem::zeroed() };
            action.sa_sigaction = libc::SIG_DFL;
            action.sa_flags = libc::SA_NOCLDWAIT;
            // SAFETY: action is initialized; we do not need the old action.
            assert_eq!(
                unsafe { libc::sigaction(libc::SIGCHLD, &action, std::ptr::null_mut()) },
                0
            );
            reject();
            return;
        }

        let mut child = Command::new(std::env::current_exe().unwrap());
        child.env(PROBE, "1").args([
            "--exact",
            "oracle::tests::oracle_rejects_auto_reaped_children",
        ]);
        // SAFETY: signal is thread-safe after fork; Linux preserves ignored
        // SIGCHLD across exec, as with a launcher that ignores it.
        unsafe {
            child.pre_exec(|| {
                if libc::signal(libc::SIGCHLD, libc::SIG_IGN) == libc::SIG_ERR {
                    return Err(io::Error::last_os_error());
                }
                Ok(())
            });
        }
        let result = child.output().unwrap();
        assert!(
            result.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr),
        );
    }

    #[test]
    fn oracle_stops_when_its_spawning_thread_exits() {
        // Linux delivers the parent-death signal when the spawning thread
        // ends, so the test can still reap the child from this thread.
        let oracle = thread::spawn(|| {
            Oracle::spawn(
                Command::new("sleep").arg("10").stdin(Stdio::null()),
                STARTUP,
                STARTUP,
            )
            .unwrap()
        })
        .join()
        .unwrap();
        let pid = oracle.child.id() as libc::pid_t;
        let error = oracle.run(|_| Ok(())).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("llama oracle exited with signal: 9"),
            "{error}"
        );
        assert_reaped(pid);
    }

    #[test]
    fn oracle_stops_leader_that_leaves_its_process_group() {
        const PARENT_GROUP: &str = "BOTPSY_TEST_ORACLE_PARENT_GROUP";
        const JOINED: &str = "oracle moved to parent process group";
        if let Ok(group) = std::env::var(PARENT_GROUP) {
            // The parent closes stdin once another process has joined our group.
            assert_eq!(io::stdin().read(&mut [0]).unwrap(), 0);
            let group: libc::pid_t = group.parse().unwrap();
            // SAFETY: move only ourselves, into an existing group in our session.
            assert_eq!(unsafe { libc::setpgid(0, group) }, 0);
            println!("\n{JOINED}");
            thread::sleep(Duration::from_secs(10));
            return;
        }

        // SAFETY: getpgrp only queries the calling process.
        let group = unsafe { libc::getpgrp() };
        let mut oracle = Oracle::spawn(
            Command::new(std::env::current_exe().unwrap())
                .args([
                    "oracle_stops_leader_that_leaves_its_process_group",
                    "--no-capture",
                ])
                .env(PARENT_GROUP, group.to_string())
                .stdin(Stdio::piped()),
            STARTUP,
            SHORT,
        )
        .unwrap();
        let pid = oracle.child.id() as libc::pid_t;
        let mut worker = Command::new("sleep")
            .arg("10")
            .process_group(pid)
            .spawn()
            .unwrap();
        drop(oracle.child.stdin.take());
        let result: Result<()> = oracle.run(|stdout| {
            for line in BufReader::new(stdout).lines() {
                if line? == JOINED {
                    return Err("cancelled comparison".into());
                }
            }
            Err("test oracle exited without changing groups".into())
        });
        assert_eq!(worker.wait().unwrap().signal(), Some(libc::SIGKILL));
        assert_eq!(result.unwrap_err().to_string(), "cancelled comparison");
        assert_reaped(pid);
    }

    #[test]
    fn oracle_wait_after_stdout_closes_is_bounded() {
        let error = script("exec 1>&-; exec sleep 10", STARTUP, |_| Ok(()))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("waiting for llama oracle after stdout closed"),
            "{error}"
        );
        assert!(error.contains("child did not exit within"), "{error}");
    }

    #[test]
    fn stdout_eof_does_not_restart_the_shutdown_grace() {
        let grace = Duration::from_millis(750);
        // EOF and exit each fit a separate allowance; together they do not.
        let oracle = Oracle::spawn(
            Command::new("/bin/sh")
                .args(["-c", "sleep 0.50; exec 1>&-; exec sleep 0.50"])
                .stdin(Stdio::null()),
            STARTUP,
            grace,
        )
        .unwrap();
        let pid = oracle.child.id() as libc::pid_t;
        let error = oracle.run(|_| Ok(())).unwrap_err().to_string();
        assert!(
            error.contains("waiting for llama oracle after stdout closed"),
            "{error}"
        );
        assert_reaped(pid);
    }

    #[test]
    fn oracle_eof_stops_workers_that_closed_stdout() {
        let (worker_pipe, writer) = io::pipe().unwrap();
        let oracle = Oracle::spawn(
            Command::new("/bin/sh")
                .args(["-c", "read -r line; exit 7"])
                .stdin(Stdio::piped()),
            STARTUP,
            STARTUP,
        )
        .unwrap();
        let pid = oracle.child.id() as libc::pid_t;
        // The worker is already on a separate pipe before run closes the
        // leader's stdin. Shell redirection in a background child can race exit.
        let mut worker = Command::new("sleep")
            .arg("10")
            .process_group(pid)
            .stdout(writer)
            .spawn()
            .unwrap();
        let error = oracle.run(|_| Ok(())).unwrap_err().to_string();
        assert_eq!(error, "llama oracle exited with exit status: 7");

        // Only stopping the worker closes the last write end of its pipe.
        let mut fd = libc::pollfd {
            fd: worker_pipe.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: fd is initialized and the reader remains open.
        assert_eq!(unsafe { libc::poll(&mut fd, 1, 5_000) }, 1);
        assert_ne!(fd.revents & libc::POLLHUP, 0);
        assert_eq!(worker.wait().unwrap().signal(), Some(libc::SIGKILL));
        assert_reaped(pid);
    }

    #[test]
    fn healthy_oracle_streams_row_and_exits() {
        let row = script(
            r"printf '\000\000\200\077\000\000\000\100'",
            STARTUP,
            read_first_row,
        )
        .unwrap();
        assert_eq!(row.ids, [1, 0]);
        assert_eq!(row.margin, 1.0);
    }

    #[test]
    fn oracle_run_closes_piped_stdin_before_reading() {
        let oracle = Oracle::spawn(
            Command::new("/bin/sh")
                .args([
                    "-c",
                    r"cat >/dev/null && printf '\000\000\200\077\000\000\000\100'",
                ])
                .stdin(Stdio::piped()),
            STARTUP,
            SHORT,
        )
        .unwrap();
        let pid = oracle.child.id() as libc::pid_t;
        let row = oracle.run(read_first_row).unwrap();
        assert_eq!(row.ids, [1, 0]);
        assert_reaped(pid);
    }

    #[test]
    fn completed_comparison_rejects_trailing_output() {
        let error = script(
            r"printf '\000\000\200\077\000\000\000\100extra'",
            STARTUP,
            read_first_row,
        )
        .unwrap_err();
        assert_eq!(
            error.to_string(),
            "oracle wrote extra binary data after the expected rows"
        );
    }

    #[test]
    fn completed_comparison_still_requires_stdout_eof() {
        for body in [
            r"printf '\000\000\200\077\000\000\000\100'; exec sleep 10",
            r"printf '\000\000\200\077\000\000\000\100'; sleep 10 & exit 0",
        ] {
            let error = script(body, STARTUP, read_first_row)
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("waiting for end of oracle output"),
                "{error}"
            );
            assert!(error.contains("no bytes received on stdout"), "{error}");
        }
    }
}

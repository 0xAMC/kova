//! Stopping a command together with everything it started.

use tokio::process::{Child, Command};

/// Kills a command and its descendants on drop, unless it [`finished`](Self::finished).
pub(super) struct Session {
    #[cfg(unix)]
    leader: Option<i32>,
}

/// Start `cmd` in a session of its own, which makes it reachable as a whole.
/// Having no terminal either, a program that wants a password fails at once
/// instead of waiting for someone to type it.
pub(super) fn spawn(cmd: &mut Command) -> std::io::Result<(Child, Session)> {
    #[cfg(unix)]
    // SAFETY: `setsid` is async-signal-safe, and nothing else runs before exec.
    unsafe {
        cmd.pre_exec(|| match libc::setsid() {
            -1 => Err(std::io::Error::last_os_error()),
            _ => Ok(()),
        });
    }
    let child = cmd.spawn()?;
    let session = Session {
        #[cfg(unix)]
        leader: child.id().and_then(|pid| i32::try_from(pid).ok()),
    };
    Ok((child, session))
}

impl Session {
    /// The command ended by itself: whatever it left in the background stays.
    pub(super) fn finished(self) {
        #[cfg(unix)]
        {
            let mut session = self;
            session.leader = None;
        }
    }
}

#[cfg(unix)]
impl Drop for Session {
    fn drop(&mut self) {
        if let Some(leader) = self.leader {
            // SAFETY: plain syscall; a group that is already gone is an error we ignore.
            unsafe { libc::kill(-leader, libc::SIGKILL) };
        }
    }
}

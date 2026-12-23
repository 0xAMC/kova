//! The `shell` tool: run a command via `sh -c` in the workspace directory.
//!
//! Only the first and last part of each output stream is held in memory, and the
//! result is head+tail truncated and byte-capped, so a runaway command cannot
//! exhaust memory or the next prompt's context window. The command and everything
//! it started are killed if it exceeds [`ToolPolicy::shell_timeout`](super::ToolPolicy).
//!
//! The command is not confined: `workspace_root` is only where it starts,
//! `protected_paths` do not apply to it, and it inherits the host's environment.
//! An approval handler is the only gate.

use std::collections::VecDeque;
use std::process::{ExitStatus, Stdio};
use std::sync::Arc;

use async_trait::async_trait;
use serde_json::{Value, json};
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::{Child, Command};

use super::policy::ToolPolicy;
use super::{process, req_str, tool_error, tool_result};
use crate::error::KovaError;
use crate::models::ToolResult;
use crate::tool::Tool;

const OUTPUT_HEAD_LINES: usize = 100;
const OUTPUT_TAIL_LINES: usize = 100;
const MAX_OUTPUT_BYTES: usize = 100_000;

/// Bytes kept from each end of a stream.
const KEEP_BYTES: usize = 128 * 1024;
const READ_BUFFER_BYTES: usize = 8 * 1024;

// `truncate_output` relies on this to never show the end of a cut stream's head.
const _: () = assert!(KEEP_BYTES > MAX_OUTPUT_BYTES + 2 * OUTPUT_HEAD_LINES);

/// The first and last `keep` bytes of a stream.
struct Captured {
    keep: usize,
    head: Vec<u8>,
    tail: VecDeque<u8>,
    /// Newlines in the whole stream, dropped bytes included.
    newlines: usize,
    /// Whether bytes between `head` and `tail` were dropped.
    cut: bool,
}

impl Captured {
    fn new(keep: usize) -> Captured {
        Captured {
            keep,
            head: Vec::new(),
            tail: VecDeque::new(),
            newlines: 0,
            cut: false,
        }
    }

    fn push(&mut self, bytes: &[u8]) {
        self.newlines += bytes.iter().filter(|&&b| b == b'\n').count();
        let room = self.keep - self.head.len();
        let (head, tail) = bytes.split_at(room.min(bytes.len()));
        self.head.extend_from_slice(head);
        self.tail.extend(tail);
        let excess = self.tail.len().saturating_sub(self.keep);
        if excess > 0 {
            self.tail.drain(..excess);
            self.cut = true;
        }
    }

    /// The whole text, or the text before and after the cut.
    fn into_text(self) -> (String, Option<String>) {
        let mut head = self.head;
        let tail = Vec::from(self.tail);
        if !self.cut {
            head.extend(tail);
            return (String::from_utf8_lossy(&head).into_owned(), None);
        }
        // The cut may split a character: skip what is left of it.
        let partial = tail
            .iter()
            .take(3)
            .take_while(|&&b| b & 0b1100_0000 == 0b1000_0000)
            .count();
        (
            String::from_utf8_lossy(&head).into_owned(),
            Some(String::from_utf8_lossy(&tail[partial..]).into_owned()),
        )
    }
}

/// Read `pipe` to its end, so that the writer never blocks on a full pipe.
async fn capture<R: AsyncRead + Unpin>(pipe: &mut Option<R>) -> std::io::Result<Captured> {
    let mut captured = Captured::new(KEEP_BYTES);
    if let Some(pipe) = pipe {
        let mut buffer = vec![0; READ_BUFFER_BYTES];
        loop {
            match pipe.read(&mut buffer).await? {
                0 => break,
                n => captured.push(&buffer[..n]),
            }
        }
    }
    Ok(captured)
}

/// [`Child::wait_with_output`] with bounded memory. Like it, this ends when the
/// child has exited and nothing holds its pipes open any more.
async fn wait_with_output(mut child: Child) -> std::io::Result<(ExitStatus, Captured, Captured)> {
    let mut stdout = child.stdout.take();
    let mut stderr = child.stderr.take();
    tokio::try_join!(child.wait(), capture(&mut stdout), capture(&mut stderr))
}

fn format_output(status: ExitStatus, stdout: Captured, stderr: Captured) -> String {
    let code = status.code().unwrap_or(-1);
    let unterminated =
        !stderr.head.is_empty() && stderr.tail.back().or(stderr.head.last()) != Some(&b'\n');
    // Four newlines come from the labels below.
    let lines = 4 + stdout.newlines + stderr.newlines + usize::from(unterminated);

    let mut front = format!("exit_code: {code}\nstdout:\n");
    let mut back = None;
    for (label, stream) in [("", stdout), ("\nstderr:\n", stderr)] {
        let (text, after_cut) = stream.into_text();
        let current = back.as_mut().unwrap_or(&mut front);
        current.push_str(label);
        current.push_str(&text);
        back = after_cut.or(back);
    }
    truncate_output(&front, back.as_deref().unwrap_or(&front), lines)
}

/// Head+tail truncate a text of `lines` lines, then hard-cap the total byte
/// length on a UTF-8 char boundary.
///
/// `front` is the text up to the first cut and `back` the text after the last
/// one; both are the whole text if nothing was cut. A cut `front` is longer than
/// the byte cap, so the result never runs on from one side of a cut to the other
/// without a truncation notice.
fn truncate_output(front: &str, back: &str, lines: usize) -> String {
    let mut out = if lines > OUTPUT_HEAD_LINES + OUTPUT_TAIL_LINES {
        let head: Vec<&str> = front.lines().take(OUTPUT_HEAD_LINES).collect();
        let mut tail: Vec<&str> = back.lines().rev().take(OUTPUT_TAIL_LINES).collect();
        tail.reverse();
        let skipped = lines.saturating_sub(head.len() + tail.len());
        format!(
            "{}\n[... {skipped} lines truncated ...]\n{}",
            head.join("\n"),
            tail.join("\n")
        )
    } else {
        front.to_string()
    };
    if out.len() > MAX_OUTPUT_BYTES {
        let mut end = MAX_OUTPUT_BYTES;
        while end > 0 && !out.is_char_boundary(end) {
            end -= 1;
        }
        out.truncate(end);
        out.push_str("\n[... output truncated ...]");
    }
    out
}

/// Executes a shell command via `sh -c` and returns combined output.
///
/// It can do whatever the host process can, with the host's environment. Without
/// a [`ToolApprovalHandler`](crate::ToolApprovalHandler) every command runs.
pub struct ShellTool {
    policy: Arc<ToolPolicy>,
}

impl ShellTool {
    pub fn new(policy: Arc<ToolPolicy>) -> ShellTool {
        ShellTool { policy }
    }
}

#[async_trait]
impl Tool for ShellTool {
    fn name(&self) -> &str {
        "shell"
    }
    fn description(&self) -> &str {
        "Execute a shell command via `sh -c` in the workspace directory. \
         Output is truncated when very long; long-running commands are killed on timeout. \
         There is no terminal, so nothing can prompt for input."
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "command": { "type": "string", "description": "Shell command to execute" }
            },
            "required": ["command"]
        })
    }
    async fn execute(&self, args: Value) -> Result<ToolResult, KovaError> {
        let command = match req_str(&args, "command") {
            Some(c) => c.to_string(),
            None => return Ok(tool_error("Missing required parameter 'command'")),
        };
        let mut cmd = Command::new("sh");
        cmd.args(["-c", &command])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        if let Some(root) = &self.policy.workspace_root {
            cmd.current_dir(root);
        }
        let (child, session) = match process::spawn(&mut cmd) {
            Ok(started) => started,
            Err(e) => return Ok(tool_error(format!("Cannot run shell: {e}"))),
        };
        match tokio::time::timeout(self.policy.shell_timeout, wait_with_output(child)).await {
            Ok(Ok((status, stdout, stderr))) => {
                session.finished();
                Ok(tool_result(format_output(status, stdout, stderr)))
            }
            Ok(Err(e)) => Ok(tool_error(format!("Cannot run shell: {e}"))),
            Err(_) => Ok(tool_error(format!(
                "Command timed out after {}s and was killed",
                self.policy.shell_timeout.as_secs()
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[tokio::test]
    async fn shell_echo_and_exit_code() {
        let tool = ShellTool::new(Arc::new(ToolPolicy::default()));
        let ok = tool
            .execute(json!({ "command": "echo hello" }))
            .await
            .unwrap();
        assert!(!ok.is_error);
        assert!(ok.content.contains("hello"));
        assert!(ok.content.contains("exit_code: 0"));

        let nonzero = tool.execute(json!({ "command": "exit 3" })).await.unwrap();
        assert!(nonzero.content.contains("exit_code: 3"));
    }

    #[tokio::test]
    async fn shell_runs_in_workspace_root() {
        let tmp = tempfile::TempDir::new().unwrap();
        let canonical = tmp.path().canonicalize().unwrap();
        let policy = Arc::new(ToolPolicy {
            workspace_root: Some(canonical.clone()),
            ..ToolPolicy::default()
        });
        let tool = ShellTool::new(policy);
        let result = tool.execute(json!({ "command": "pwd" })).await.unwrap();
        assert!(result.content.contains(&*canonical.to_string_lossy()));
    }

    #[tokio::test]
    async fn shell_times_out_and_kills_command() {
        let policy = Arc::new(ToolPolicy {
            shell_timeout: Duration::from_millis(200),
            ..ToolPolicy::default()
        });
        let tool = ShellTool::new(policy);
        let result = tool.execute(json!({ "command": "sleep 5" })).await.unwrap();
        assert!(result.is_error);
        assert!(result.content.contains("timed out"));
    }

    #[cfg(unix)]
    fn alive(pid: &str) -> bool {
        std::process::Command::new("kill")
            .args(["-0", pid.trim()])
            .stderr(Stdio::null())
            .status()
            .unwrap()
            .success()
    }

    /// Whether the process whose id is in `file` goes away.
    #[cfg(unix)]
    async fn ends(file: &std::path::Path) -> bool {
        let pid = std::fs::read_to_string(file).unwrap();
        for _ in 0..50 {
            if !alive(&pid) {
                return true;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        std::process::Command::new("kill")
            .args(["-9", pid.trim()])
            .status()
            .unwrap();
        false
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn stopping_a_command_stops_what_it_started() {
        let tmp = tempfile::TempDir::new().unwrap();
        let tool = |timeout| {
            ShellTool::new(Arc::new(ToolPolicy {
                workspace_root: Some(tmp.path().to_path_buf()),
                shell_timeout: timeout,
                ..ToolPolicy::default()
            }))
        };

        let late = tool(Duration::from_millis(500))
            .execute(json!({ "command": "sleep 60 & echo $! > late; wait; echo done" }))
            .await
            .unwrap();
        assert!(late.content.contains("timed out"));
        assert!(ends(&tmp.path().join("late")).await, "after a timeout");

        let dropped = tool(Duration::from_secs(60));
        let run = dropped.execute(json!({ "command": "sleep 60 & echo $! > dropped; wait" }));
        let _ = tokio::time::timeout(Duration::from_millis(500), run).await;
        assert!(ends(&tmp.path().join("dropped")).await, "after a cancel");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_finished_command_may_leave_a_server_running() {
        let tool = ShellTool::new(Arc::new(ToolPolicy::default()));
        let result = tool
            .execute(json!({ "command": "sleep 60 >/dev/null 2>&1 & echo pid=$!" }))
            .await
            .unwrap();
        let pid = result.content.split("pid=").nth(1).unwrap();
        let pid = pid.lines().next().unwrap();
        assert!(alive(pid));
        std::process::Command::new("kill")
            .arg(pid)
            .status()
            .unwrap();
    }

    /// Waiting for the pipes, not only for `sh`, is what makes output of a
    /// background job part of the result.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_background_job_holding_the_pipes_is_waited_for() {
        let tmp = tempfile::TempDir::new().unwrap();
        let tool = |timeout| {
            ShellTool::new(Arc::new(ToolPolicy {
                workspace_root: Some(tmp.path().to_path_buf()),
                shell_timeout: timeout,
                ..ToolPolicy::default()
            }))
        };

        let late = tool(Duration::from_secs(60))
            .execute(json!({ "command": "(sleep 0.3; echo late) & echo early" }))
            .await
            .unwrap();
        assert_eq!(
            late.content,
            "exit_code: 0\nstdout:\nearly\nlate\n\nstderr:\n"
        );

        // Long enough for the shell to write the file.
        let held = tool(Duration::from_secs(2))
            .execute(json!({ "command": "sleep 60 & echo $! > held; echo early" }))
            .await
            .unwrap();
        assert!(held.is_error);
        assert!(held.content.contains("timed out"));
        assert!(ends(&tmp.path().join("held")).await, "after a timeout");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn large_output_on_both_streams_keeps_first_and_last_lines() {
        let tool = ShellTool::new(Arc::new(ToolPolicy::default()));
        let result = tool
            .execute(json!({ "command":
                "(echo first; yes out | head -n 1000000) & \
                 (yes err | head -n 1000000; echo last) >&2 & wait" }))
            .await
            .unwrap();
        let head = "out\n".repeat(OUTPUT_HEAD_LINES - 3);
        let tail = "err\n".repeat(OUTPUT_TAIL_LINES - 1);
        assert_eq!(
            result.content,
            format!(
                "exit_code: 0\nstdout:\nfirst\n{head}\
                 [... 1999806 lines truncated ...]\n{tail}last"
            )
        );
    }

    #[test]
    fn truncate_output_caps_bytes_and_lines() {
        assert_eq!(truncate_output("short", "short", 1), "short");
        let big = "a".repeat(MAX_OUTPUT_BYTES + 5000);
        let out = truncate_output(&big, &big, 1);
        assert!(out.len() <= MAX_OUTPUT_BYTES + 64);
        assert!(out.contains("output truncated"));
    }

    fn captured(keep: usize, chunks: &[&[u8]]) -> Captured {
        let mut captured = Captured::new(keep);
        for chunk in chunks {
            captured.push(chunk);
        }
        captured
    }

    #[test]
    fn captured_keeps_everything_up_to_the_limit() {
        for chunks in [
            &[b"ab\n".as_slice()] as &[&[u8]],
            &[b"abcd"],
            &[b"abc", b"de\nfg"],
            &[b"abcdefgh"],
        ] {
            let whole = String::from_utf8(chunks.concat()).unwrap();
            assert_eq!(captured(4, chunks).into_text(), (whole, None));
        }
    }

    #[test]
    fn captured_drops_the_middle_and_counts_its_lines() {
        let one = captured(4, &[b"abcd\n\nefgh"]);
        assert_eq!(one.newlines, 2);
        assert_eq!(one.into_text(), ("abcd".into(), Some("efgh".into())));

        let many = captured(4, &[b"a\n", b"bcde", b"\n", b"f\ng\n"]);
        assert_eq!(many.newlines, 4);
        assert_eq!(many.into_text(), ("a\nbc".into(), Some("f\ng\n".into())));
    }

    #[test]
    fn captured_joins_a_character_split_between_head_and_tail() {
        let whole = captured(4, &["abc\u{20ac}d".as_bytes()]);
        assert_eq!(whole.into_text(), ("abc\u{20ac}d".into(), None));
    }

    #[test]
    fn captured_drops_the_rest_of_a_character_split_by_the_cut() {
        let split = captured(4, &["abcdef\u{20ac}gh".as_bytes()]);
        assert_eq!(split.into_text(), ("abcd".into(), Some("gh".into())));
    }

    #[test]
    fn captured_memory_does_not_grow_with_the_stream() {
        let mut captured = Captured::new(KEEP_BYTES);
        for _ in 0..2_000 {
            captured.push(&[b'x'; READ_BUFFER_BYTES]);
        }
        assert!(captured.head.capacity() + captured.tail.capacity() <= 4 * KEEP_BYTES);
    }

    #[cfg(unix)]
    fn formatted(stdout: &str, stderr: &str) -> String {
        use std::os::unix::process::ExitStatusExt;
        let stream = |text: &str| captured(KEEP_BYTES, &[text.as_bytes()]);
        format_output(ExitStatus::from_raw(0), stream(stdout), stream(stderr))
    }

    #[cfg(unix)]
    #[test]
    fn truncated_line_count_is_exact_with_and_without_a_final_newline() {
        let count = |stdout: &str, stderr: &str| {
            let out = formatted(stdout, stderr);
            let rest = out.split("[... ").nth(1).unwrap();
            rest.split(' ').next().unwrap().parse::<usize>().unwrap()
        };
        let many = "line\n".repeat(100_000);
        for (stdout, stderr) in [
            (many.as_str(), ""),
            (&many, "e\n"),
            (&many, "e"),
            ("o", &many),
            (&many, &many),
            (&many[..5_000], "e"),
        ] {
            let whole = format!("exit_code: 0\nstdout:\n{stdout}\nstderr:\n{stderr}");
            assert_eq!(count(stdout, stderr), whole.lines().count() - 200);
        }
    }

    #[cfg(unix)]
    #[test]
    fn text_on_both_sides_of_a_cut_is_never_joined() {
        let short = "before\n".repeat(KEEP_BYTES / 7);
        let long = format!("{}\n", "x".repeat(10_000)).repeat(90);
        let out = formatted(&format!("{short}{long}"), "");
        let (head, tail) = out.split_once(" lines truncated ...]\n").unwrap();
        assert!(head.contains("before"));
        assert!(!tail.contains("before"));

        let single = formatted(&"y".repeat(KEEP_BYTES * 3), "end");
        assert!(single.ends_with("y\n[... output truncated ...]"));
    }
}

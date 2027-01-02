//! The built-in file tools stay inside the
//! workspace, out of protected paths, and always return.
//!
//! Every tool call runs on its own thread with a deadline, so a call that blocks
//! fails its test instead of stopping the run.
#![cfg(feature = "tools")]

mod mock;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use kova_sdk::models::ToolResult;
use kova_sdk::tools::{ToolPolicy, register_all_tools_with_policy};
use serde_json::{Value, json};
use tempfile::TempDir;

const DEADLINE: Duration = Duration::from_secs(5);

/// Run one tool call. `None` means it did not return within the deadline.
fn run(policy: &ToolPolicy, name: &str, args: Value) -> Option<ToolResult> {
    let tool = register_all_tools_with_policy(Arc::new(policy.clone()))
        .into_iter()
        .find(|t| t.name() == name)
        .unwrap();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let result = runtime.block_on(tool.execute(args)).unwrap();
        tx.send(result).ok();
        runtime.shutdown_background();
    });
    match rx.recv_timeout(DEADLINE) {
        Ok(result) => Some(result),
        Err(mpsc::RecvTimeoutError::Timeout) => None,
        Err(mpsc::RecvTimeoutError::Disconnected) => panic!("{name} panicked"),
    }
}

fn call(policy: &ToolPolicy, name: &str, args: Value) -> ToolResult {
    run(policy, name, args).unwrap_or_else(|| panic!("{name} did not return"))
}

/// A canonical temporary directory, so that only the links a test creates are
/// links.
fn tmp() -> (TempDir, PathBuf) {
    let dir = TempDir::new().unwrap();
    let path = dir.path().canonicalize().unwrap();
    (dir, path)
}

fn confined(root: &Path) -> ToolPolicy {
    ToolPolicy {
        workspace_root: Some(root.to_path_buf()),
        ..ToolPolicy::default()
    }
}

fn protecting(root: &Path, protected: impl Into<PathBuf>) -> ToolPolicy {
    ToolPolicy {
        protected_paths: vec![protected.into()],
        ..confined(root)
    }
}

fn mkdir(path: &Path) {
    std::fs::create_dir_all(path).unwrap();
}

fn write(path: &Path, content: &str) {
    mkdir(path.parent().unwrap());
    std::fs::write(path, content).unwrap();
}

fn read(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap()
}

/// Arguments for each file tool aimed at `path`, chosen so that the call would
/// succeed on a file containing `SECRET`.
fn every_file_tool(path: &str) -> [(&'static str, Value); 6] {
    [
        ("read_file", json!({ "path": path })),
        ("list_dir", json!({ "path": parent_arg(path) })),
        (
            "search",
            json!({ "path": parent_arg(path), "pattern": "SECRET" }),
        ),
        (
            "edit_file",
            json!({ "path": path, "old_string": "SECRET", "new_string": "CHANGED" }),
        ),
        ("write_file", json!({ "path": path, "content": "CHANGED" })),
        (
            "patch_file",
            json!({ "path": path, "patch": "--- a\n+++ b\n@@ -1 +1 @@\n-SECRET\n+CHANGED\n" }),
        ),
    ]
}

fn parent_arg(path: &str) -> String {
    match path.rsplit_once('/') {
        Some((parent, _)) => parent.to_string(),
        None => ".".to_string(),
    }
}

/// Every file tool refuses `path` and leaves `file` as it was.
fn assert_all_refuse(policy: &ToolPolicy, path: &str, file: Option<&Path>) {
    let before = file.map(read);
    let mut allowed = Vec::new();
    for (name, args) in every_file_tool(path) {
        match run(policy, name, args) {
            Some(r) if r.is_error => {
                assert!(!r.content.contains("SECRET"), "{name}: {}", r.content);
            }
            Some(r) => allowed.push(format!("{name}: {}", r.content)),
            None => allowed.push(format!("{name}: did not return")),
        }
        if let (Some(file), Some(before)) = (file, &before)
            && read(file) != *before
        {
            allowed.push(format!("{name}: changed {}", file.display()));
            std::fs::write(file, before).unwrap();
        }
    }
    assert!(allowed.is_empty(), "not refused for '{path}': {allowed:#?}");
}

// ── links ───────────────────────────────────────────────────────────────────

#[cfg(unix)]
mod links {
    use super::*;
    use std::os::unix::fs::{PermissionsExt, symlink};

    #[test]
    fn parent_step_after_link_cannot_leave_the_root() {
        let (_d, base) = tmp();
        let ws = base.join("ws");
        let outside = base.join("outside");
        mkdir(&ws);
        mkdir(&outside.join("sub"));
        write(&outside.join("secret.txt"), "SECRET\n");
        symlink(outside.join("sub"), ws.join("link")).unwrap();

        assert_all_refuse(
            &confined(&ws),
            "link/../secret.txt",
            Some(&outside.join("secret.txt")),
        );

        for (name, args) in [
            (
                "write_file",
                json!({ "path": "link/../new.txt", "content": "x" }),
            ),
            (
                "write_file",
                json!({ "path": "link/../newdir/new.txt", "content": "x" }),
            ),
        ] {
            let result = call(&confined(&ws), name, args);
            assert!(result.is_error, "{name}: {}", result.content);
        }
        assert!(!outside.join("new.txt").exists(), "file created outside");
        assert!(
            !outside.join("newdir").exists(),
            "directory created outside"
        );
    }

    #[test]
    fn parent_step_after_link_cannot_enter_a_protected_path() {
        let (_d, ws) = tmp();
        mkdir(&ws.join("protected/sub"));
        write(&ws.join("protected/secret.txt"), "SECRET\n");
        symlink(ws.join("protected/sub"), ws.join("link")).unwrap();
        let policy = protecting(&ws, ws.join("protected"));

        assert_all_refuse(
            &policy,
            "link/../secret.txt",
            Some(&ws.join("protected/secret.txt")),
        );
        let result = call(
            &policy,
            "write_file",
            json!({ "path": "link/../new.txt", "content": "x" }),
        );
        assert!(result.is_error, "{}", result.content);
        assert!(!ws.join("protected/new.txt").exists());
    }

    #[test]
    fn search_returns_nothing_through_file_links() {
        let (_d, base) = tmp();
        let ws = base.join("ws");
        write(&base.join("outside.txt"), "NEEDLE outside\n");
        write(&ws.join("protected/key.txt"), "NEEDLE protected\n");
        write(&ws.join("ok.txt"), "NEEDLE inside\n");
        symlink(base.join("outside.txt"), ws.join("to_outside")).unwrap();
        symlink(ws.join("protected/key.txt"), ws.join("to_protected")).unwrap();

        let result = call(
            &protecting(&ws, ws.join("protected")),
            "search",
            json!({ "pattern": "NEEDLE" }),
        );
        assert!(
            result.content.contains("NEEDLE inside"),
            "{}",
            result.content
        );
        assert!(
            !result.content.contains("NEEDLE outside"),
            "{}",
            result.content
        );
        assert!(
            !result.content.contains("NEEDLE protected"),
            "{}",
            result.content
        );
    }

    #[test]
    fn dangling_link_to_outside_is_not_written_through() {
        let (_d, base) = tmp();
        let ws = base.join("ws");
        mkdir(&ws);
        mkdir(&base.join("outside"));
        symlink(base.join("outside/created.txt"), ws.join("file_link")).unwrap();
        symlink(base.join("outside/missing_dir"), ws.join("dir_link")).unwrap();
        let policy = confined(&ws);

        for path in ["file_link", "dir_link/new.txt"] {
            let result = call(
                &policy,
                "write_file",
                json!({ "path": path, "content": "x" }),
            );
            assert!(result.is_error, "{path}: {}", result.content);
        }
        assert_eq!(std::fs::read_dir(base.join("outside")).unwrap().count(), 0);
    }

    #[test]
    fn dangling_link_into_protected_is_not_written_through() {
        let (_d, ws) = tmp();
        mkdir(&ws.join("protected"));
        symlink(ws.join("protected/created.txt"), ws.join("link")).unwrap();
        let result = call(
            &protecting(&ws, ws.join("protected")),
            "write_file",
            json!({ "path": "link", "content": "x" }),
        );
        assert!(result.is_error, "{}", result.content);
        assert!(!ws.join("protected/created.txt").exists());
    }

    #[test]
    fn link_cycle_is_an_error() {
        let (_d, ws) = tmp();
        symlink(ws.join("b"), ws.join("a")).unwrap();
        symlink(ws.join("a"), ws.join("b")).unwrap();
        for policy in [confined(&ws), ToolPolicy::default()] {
            let target = ws.join("a/file.txt");
            for (name, args) in every_file_tool(target.to_str().unwrap()) {
                let result = call(&policy, name, args);
                assert!(result.is_error, "{name}: {}", result.content);
            }
        }
    }

    #[test]
    fn control_links_inside_the_workspace_work() {
        let (_d, ws) = tmp();
        write(&ws.join("real/a.txt"), "NEEDLE\n");
        symlink(ws.join("real"), ws.join("dirlink")).unwrap();
        symlink("real/a.txt", ws.join("filelink")).unwrap();
        symlink("real/later.txt", ws.join("dangling")).unwrap();
        let policy = confined(&ws);

        for path in ["dirlink/a.txt", "filelink"] {
            let result = call(&policy, "read_file", json!({ "path": path }));
            assert!(!result.is_error, "{path}: {}", result.content);
            assert!(result.content.contains("NEEDLE"));
        }
        let result = call(
            &policy,
            "write_file",
            json!({ "path": "dangling", "content": "made" }),
        );
        assert!(!result.is_error, "{}", result.content);
        assert_eq!(read(&ws.join("real/later.txt")), "made");
    }

    #[test]
    fn control_root_reached_through_a_link_works() {
        let (_d, base) = tmp();
        write(&base.join("real/a.txt"), "SECRET\n");
        symlink(base.join("real"), base.join("ws")).unwrap();
        let ws = base.join("ws");
        let policy = confined(&ws);

        for path in ["a.txt", ws.join("a.txt").to_str().unwrap()] {
            let result = call(&policy, "read_file", json!({ "path": path }));
            assert!(!result.is_error, "{path}: {}", result.content);
        }
        let result = call(
            &policy,
            "write_file",
            json!({ "path": "new/deeper/b.txt", "content": "x" }),
        );
        assert!(!result.is_error, "{}", result.content);
        assert_eq!(read(&base.join("real/new/deeper/b.txt")), "x");
        let result = call(&policy, "search", json!({ "pattern": "SECRET" }));
        assert!(result.content.contains("a.txt"), "{}", result.content);
    }

    // ── unresolvable configuration refuses the call ──────────────────

    #[test]
    fn protected_path_that_is_a_link_cycle_refuses_every_call() {
        let (_d, ws) = tmp();
        write(&ws.join("a.txt"), "SECRET\n");
        symlink(ws.join("loop_b"), ws.join("loop_a")).unwrap();
        symlink(ws.join("loop_a"), ws.join("loop_b")).unwrap();
        assert_all_refuse(
            &protecting(&ws, ws.join("loop_a")),
            "a.txt",
            Some(&ws.join("a.txt")),
        );
    }

    #[test]
    fn protected_name_too_long_refuses_every_call() {
        let (_d, ws) = tmp();
        write(&ws.join("a.txt"), "SECRET\n");
        assert_all_refuse(
            &protecting(&ws, ws.join("n".repeat(1000))),
            "a.txt",
            Some(&ws.join("a.txt")),
        );
    }

    #[test]
    fn unreadable_protected_path_refuses_every_call() {
        let (_d, ws) = tmp();
        write(&ws.join("a.txt"), "SECRET\n");
        let locked = ws.join("locked");
        mkdir(&locked.join("inner"));
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o000)).unwrap();
        // Permissions do not restrict a privileged user.
        if std::fs::read_dir(&locked).is_err() {
            assert_all_refuse(
                &protecting(&ws, locked.join("inner/secret")),
                "a.txt",
                Some(&ws.join("a.txt")),
            );
        }
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
}

// ── names of protected paths that do not exist yet ──────────────────────────

/// Whether the filesystem at `dir` treats `b` as the same name as `a`.
fn same_name(dir: &Path, a: &str, b: &str) -> bool {
    let probe = dir.join("probe");
    mkdir(&probe);
    std::fs::write(probe.join(a), "").unwrap();
    let same = probe.join(b).exists();
    std::fs::remove_dir_all(probe).unwrap();
    same
}

/// For each pair the filesystem considers equal, writing under the variant of a
/// missing protected path is refused. Pairs it keeps distinct are skipped.
fn assert_variants_refused(pairs: &[(&str, &str)]) {
    let (_d, ws) = tmp();
    let mut allowed = Vec::new();
    for (protected, variant) in pairs {
        if !same_name(&ws, protected, variant) {
            continue;
        }
        let policy = protecting(&ws, ws.join(protected));
        for path in [variant.to_string(), format!("{variant}/inner.txt")] {
            let result = call(
                &policy,
                "write_file",
                json!({ "path": path, "content": "x" }),
            );
            if !result.is_error || ws.join(protected).exists() {
                allowed.push(format!("{protected:?} written as {path:?}"));
            }
            if ws.join(protected).is_dir() {
                std::fs::remove_dir_all(ws.join(protected)).unwrap();
            } else {
                std::fs::remove_file(ws.join(protected)).ok();
            }
        }
    }
    assert!(allowed.is_empty(), "not refused: {allowed:#?}");
}

#[test]
fn missing_protected_path_refuses_case_variants() {
    assert_variants_refused(&[("later", "LATER"), ("Config", "config")]);
}

#[test]
fn missing_protected_path_refuses_unicode_variants() {
    assert_variants_refused(&[
        ("keys", "\u{212A}eys"),
        ("secrets", "\u{17F}ecrets"),
        ("stra\u{DF}e", "STRASSE"),
        ("acc\u{E9}nt", "acce\u{301}nt"),
        ("acce\u{301}nt", "acc\u{E9}nt"),
        ("\u{C9}tat", "\u{E9}tat"),
    ]);
}

#[test]
fn relative_protected_path_protects_it_under_the_root() {
    let (_d, ws) = tmp();
    write(&ws.join("secrets/key.txt"), "SECRET\n");
    assert!(!Path::new("secrets").exists(), "test needs another cwd");
    let policy = protecting(&ws, "secrets");
    assert_all_refuse(
        &policy,
        "secrets/key.txt",
        Some(&ws.join("secrets/key.txt")),
    );
}

// ── size, type and termination ──────────────────────────────────────────────

#[test]
fn control_read_and_search_respect_size_limits() {
    let (_d, ws) = tmp();
    write(&ws.join("big.txt"), &"NEEDLE\n".repeat(2_000_000));
    let policy = confined(&ws);
    let result = call(&policy, "read_file", json!({ "path": "big.txt" }));
    assert!(result.is_error, "a file over 10 MiB was read");
    let result = call(&policy, "search", json!({ "pattern": "NEEDLE" }));
    assert!(
        !result.content.contains("big.txt"),
        "a file over 1 MiB was searched"
    );
}

#[test]
fn edit_and_patch_refuse_files_over_the_limit() {
    let (_d, ws) = tmp();
    let original = format!("SECRET\n{}", "a\n".repeat(6 * 1024 * 1024));
    write(&ws.join("big.txt"), &original);
    let policy = confined(&ws);
    for (name, args) in every_file_tool("big.txt") {
        if name != "edit_file" && name != "patch_file" {
            continue;
        }
        let result = call(&policy, name, args);
        let unchanged = read(&ws.join("big.txt")) == original;
        std::fs::write(ws.join("big.txt"), &original).unwrap();
        assert!(result.is_error, "{name}: {}", result.content);
        assert!(unchanged, "{name} changed a file over the limit");
    }
}

#[test]
fn control_overwriting_with_shorter_content_leaves_no_tail() {
    let (_d, ws) = tmp();
    write(&ws.join("a.txt"), "a much longer original");
    let result = call(
        &confined(&ws),
        "write_file",
        json!({ "path": "a.txt", "content": "short" }),
    );
    assert!(!result.is_error, "{}", result.content);
    assert_eq!(read(&ws.join("a.txt")), "short");
}

#[cfg(unix)]
mod special_files {
    use super::*;
    use std::os::unix::fs::symlink;

    fn fifo(path: &Path) {
        let status = std::process::Command::new("mkfifo")
            .arg(path)
            .status()
            .unwrap();
        assert!(status.success());
    }

    /// Release any thread still blocked on the FIFO.
    fn release(path: &Path) {
        let both_ends = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(path);
        std::thread::sleep(Duration::from_millis(50));
        drop(both_ends);
    }

    fn assert_refuses_fifo(name: &str) {
        let (_d, ws) = tmp();
        let path = ws.join("pipe");
        fifo(&path);
        let (_, args) = every_file_tool("pipe")
            .into_iter()
            .find(|(n, _)| *n == name)
            .unwrap();
        let result = run(&confined(&ws), name, args);
        if result.is_none() {
            release(&path);
        }
        let result = result.unwrap_or_else(|| panic!("{name} blocked on a FIFO"));
        assert!(result.is_error, "{name}: {}", result.content);
    }

    #[test]
    fn read_file_refuses_a_fifo() {
        assert_refuses_fifo("read_file");
    }

    #[test]
    fn edit_file_refuses_a_fifo() {
        assert_refuses_fifo("edit_file");
    }

    #[test]
    fn patch_file_refuses_a_fifo() {
        assert_refuses_fifo("patch_file");
    }

    #[test]
    fn write_file_refuses_a_fifo() {
        assert_refuses_fifo("write_file");
    }

    #[test]
    fn search_skips_a_fifo() {
        let (_d, ws) = tmp();
        write(&ws.join("z.txt"), "NEEDLE\n");
        let path = ws.join("a_pipe");
        fifo(&path);
        let result = run(&confined(&ws), "search", json!({ "pattern": "NEEDLE" }));
        if result.is_none() {
            release(&path);
        }
        let result = result.expect("search blocked on a FIFO");
        assert!(result.content.contains("z.txt"), "{}", result.content);
    }

    /// `/dev/null` is used because reading it ends even if the rule is missing.
    #[test]
    fn read_file_refuses_a_character_device() {
        let result = call(
            &ToolPolicy::default(),
            "read_file",
            json!({ "path": "/dev/null" }),
        );
        assert!(result.is_error, "a device was read: {:?}", result.content);
    }

    #[test]
    fn search_visits_a_linked_directory_once() {
        let (_d, ws) = tmp();
        write(&ws.join("a.txt"), "NEEDLE\n");
        symlink(".", ws.join("again")).unwrap();
        let result = call(&confined(&ws), "search", json!({ "pattern": "NEEDLE" }));
        let matches = result
            .content
            .lines()
            .filter(|l| l.contains("NEEDLE"))
            .count();
        assert_eq!(matches, 1, "the same file was reported {matches} times");
        assert!(result.content.starts_with("a.txt:1:"), "{}", result.content);
    }

    #[test]
    fn search_of_self_referencing_links_terminates() {
        let (_d, ws) = tmp();
        symlink(".", ws.join("one")).unwrap();
        symlink(".", ws.join("two")).unwrap();
        let result = run(
            &confined(&ws),
            "search",
            json!({ "pattern": "x", "glob": "*.none" }),
        );
        // Removing the links ends a walk that is still running.
        std::fs::remove_file(ws.join("one")).unwrap();
        std::fs::remove_file(ws.join("two")).unwrap();
        assert!(result.is_some(), "search did not terminate");
    }
}

// ── cancellation ─────────────────────────────────────────────────────

/// A search of this tree takes several seconds: one large file of short lines,
/// reached under many names.
fn slow_tree(ws: &Path) {
    let first = ws.join("f0000");
    write(&first, &"abcdefgh\n".repeat(110_000));
    for i in 1..1500 {
        std::fs::hard_link(&first, ws.join(format!("f{i:04}"))).unwrap();
    }
}

#[test]
fn cancelling_a_turn_stops_the_search() {
    use kova_sdk::agent::AgentBuilder;
    use kova_sdk::error::KovaError;
    use kova_sdk::models::*;
    use kova_sdk::prelude::CancellationToken;

    let (_d, ws) = tmp();
    slow_tree(&ws);
    let tools = register_all_tools_with_policy(Arc::new(confined(&ws)));
    let search = tools.into_iter().find(|t| t.name() == "search").unwrap();
    let provider = mock::provider::MockLlmProvider::with_response(ModelResponse {
        content: vec![ContentBlock::ToolUse {
            id: "1".into(),
            name: "search".into(),
            input: json!({ "pattern": "[0-9]{3}zzz|zzz[0-9]{3}" }),
            provider_metadata: None,
        }],
        stop_reason: StopReason::ToolUse,
        usage: None,
        thinking: None,
    });
    let agent = AgentBuilder::new()
        .provider(Arc::new(provider))
        .tool(search)
        .build()
        .unwrap();

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let cancel = CancellationToken::new();
        let trigger = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(300)).await;
            trigger.cancel();
        });
        let messages = [ConversationMessage {
            role: Role::User,
            content: vec![ContentBlock::Text { text: "go".into() }],
        }];
        let result = tokio::time::timeout(DEADLINE, agent.run_cancellable(&messages, cancel))
            .await
            .expect("cancelled turn did not return");
        assert!(matches!(result, Err(KovaError::Cancelled)), "{result:?}");
    });

    // Shutting the runtime down waits for the walk that is still running.
    let cancelled = Instant::now();
    runtime.shutdown_timeout(Duration::from_secs(5));
    let kept_running = cancelled.elapsed();
    assert!(
        kept_running < Duration::from_secs(3),
        "search kept running for {kept_running:?} after cancellation"
    );
}

// ── shell ───────────────────────────────────────────────────────────────────

/// Memory use is covered by unit tests; this pins the behaviour they must keep.
#[cfg(unix)]
#[test]
fn control_shell_keeps_first_and_last_lines_of_large_output() {
    let command = "echo FIRSTOUT; yes aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa | head -n 200000; \
                   echo LASTOUT; echo FIRSTERR >&2; \
                   yes bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb | head -n 200000 >&2; echo LASTERR >&2";
    let result = call(
        &ToolPolicy::default(),
        "shell",
        json!({ "command": command }),
    );
    assert!(result.content.contains("FIRSTOUT"));
    assert!(result.content.contains("LASTERR"));
    assert!(result.content.contains("truncated"));
    assert!(result.content.len() < 200_000);
}

// ── images and PDFs ─────────────────────────────────────────────────────────

const PNG: &[u8] = b"\x89PNG\r\n\x1a\n\0\0";

fn with_media(policy: ToolPolicy) -> ToolPolicy {
    ToolPolicy {
        read_file_media: true,
        ..policy
    }
}

fn read_file(policy: &ToolPolicy, path: &str) -> ToolResult {
    call(policy, "read_file", json!({ "path": path }))
}

#[test]
fn read_file_returns_media_only_when_allowed() {
    let (_d, ws) = tmp();
    std::fs::write(ws.join("a.png"), PNG).unwrap();
    std::fs::write(ws.join("a.pdf"), b"%PDF-1.7\0").unwrap();
    let policy = confined(&ws);
    for (name, media_type) in [("a.png", "image/png"), ("a.pdf", "application/pdf")] {
        let refused = read_file(&policy, name);
        assert!(refused.is_error && refused.content.contains("binary"));
        assert!(refused.media.is_empty());

        let result = read_file(&with_media(policy.clone()), name);
        assert!(!result.is_error, "{}", result.content);
        assert!(result.content.contains(media_type), "{}", result.content);
        assert_eq!(result.media.len(), 1);
        assert_eq!(result.media[0].media_type(), Some(media_type));
        assert_eq!(
            result.media[0].bytes().unwrap(),
            &std::fs::read(ws.join(name)).unwrap()
        );
    }
}

#[test]
fn extension_does_not_matter() {
    let (_d, ws) = tmp();
    std::fs::write(ws.join("notes.txt"), PNG).unwrap();
    std::fs::write(ws.join("text.png"), "just text").unwrap();
    std::fs::write(ws.join("other.png"), b"\0\0\0").unwrap();
    let policy = with_media(confined(&ws));
    assert_eq!(read_file(&policy, "notes.txt").media.len(), 1);
    let text = read_file(&policy, "text.png");
    assert_eq!((text.content.as_str(), text.media.len()), ("just text", 0));
    assert!(read_file(&policy, "other.png").is_error);
}

#[test]
fn media_reads_stay_contained() {
    let (_d, outer) = tmp();
    let ws = outer.join("ws");
    mkdir(&ws.join("keys"));
    std::fs::write(outer.join("a.png"), PNG).unwrap();
    std::fs::write(ws.join("keys/a.png"), PNG).unwrap();
    let policy = with_media(protecting(&ws, "keys"));
    let mut paths = vec!["../a.png", "keys/a.png"];
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(outer.join("a.png"), ws.join("link.png")).unwrap();
        paths.push("link.png");
    }
    for path in paths {
        let result = read_file(&policy, path);
        assert!(result.is_error && result.media.is_empty(), "{path}");
    }
}

#[test]
fn media_over_its_limit_is_refused() {
    let (_d, ws) = tmp();
    let policy = with_media(confined(&ws));
    for (start, limit) in [(PNG, 3_750_000), (b"%PDF-1.7", 4_500_000)] {
        let mut data = start.to_vec();
        data.resize(limit, 0);
        std::fs::write(ws.join("file"), &data).unwrap();
        assert_eq!(read_file(&policy, "file").media.len(), 1);

        data.push(0);
        std::fs::write(ws.join("file"), &data).unwrap();
        let result = read_file(&policy, "file");
        assert!(result.is_error && result.media.is_empty());
        assert!(
            result.content.contains(&limit.to_string()),
            "{}",
            result.content
        );
    }
}

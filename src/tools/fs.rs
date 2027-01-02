//! Filesystem tools: `read_file`, `list_dir`, `search`, `edit_file`,
//! `write_file`, `patch_file`.
//!
//! All paths are resolved and confined through the shared [`ToolPolicy`], so a
//! relative path is anchored at the workspace root and any path escaping the
//! root (or hitting a protected directory) is rejected before I/O happens. Tools
//! open the [`ResolvedPath`] they get back, never the argument itself.

use std::collections::{HashSet, VecDeque};
use std::ffi::OsString;
use std::fs::FileType;
use std::io::{self, ErrorKind};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use super::path::{ResolvedPath, Scope};
use super::policy::ToolPolicy;
use super::{req_str, tool_error, tool_result};
use crate::error::KovaError;
use crate::media::{Media, ToolMediaLimits, recognise};
use crate::models::ToolResult;
use crate::tool::Tool;

/// Read a file whose content will be written back, so bytes that are not UTF-8
/// are an error instead of being replaced.
fn read_text(path: &ResolvedPath) -> io::Result<String> {
    String::from_utf8(path.read(READ_MAX_BYTES)?)
        .map_err(|_| io::Error::new(ErrorKind::InvalidData, "it is not valid UTF-8 text"))
}

/// Heuristic binary check: a NUL byte in the first 8 KiB.
fn looks_binary(bytes: &[u8]) -> bool {
    bytes.iter().take(8192).any(|b| *b == 0)
}

// ── read_file ───────────────────────────────────────────────────────────────

const READ_MAX_LINES: usize = 2000;
const READ_MAX_BYTES: u64 = 10 * 1024 * 1024;

/// Reads a text file, optionally from a line offset with a line limit.
pub struct ReadFileTool {
    policy: Arc<ToolPolicy>,
}

impl ReadFileTool {
    pub fn new(policy: Arc<ToolPolicy>) -> ReadFileTool {
        ReadFileTool { policy }
    }
}

#[async_trait]
impl Tool for ReadFileTool {
    fn name(&self) -> &str {
        "read_file"
    }
    fn description(&self) -> &str {
        if self.policy.read_file_media {
            "Read a text file and return its content, or show an image (JPEG, PNG, GIF, WebP) or \
             PDF. Use `offset` (1-based line number) and `limit` (number of lines) for large text \
             files; at most 2000 lines are returned per call."
        } else {
            "Read a text file and return its content. Use `offset` (1-based line number) and \
             `limit` (number of lines) for large files; at most 2000 lines are returned per call."
        }
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "File path (relative paths resolve against the workspace root)" },
                "offset": { "type": "integer", "description": "1-based line number to start reading from" },
                "limit": { "type": "integer", "description": "Maximum number of lines to return" }
            },
            "required": ["path"]
        })
    }
    async fn execute(&self, args: Value) -> Result<ToolResult, KovaError> {
        let path = match req_str(&args, "path") {
            Some(p) => p.to_string(),
            None => return Ok(tool_error("Missing required parameter 'path'")),
        };
        let offset = args["offset"].as_u64().unwrap_or(1).max(1) as usize;
        let limit =
            (args["limit"].as_u64().unwrap_or(READ_MAX_LINES as u64) as usize).min(READ_MAX_LINES);

        let resolved = match self.policy.resolve_read(&path) {
            Ok(p) => p,
            Err(reason) => return Ok(tool_error(reason)),
        };
        let with_media = self.policy.read_file_media;
        let size_limit = |start: &[u8]| match recognise(start) {
            Some((kind, _)) if with_media => ToolMediaLimits::default().for_kind(kind) as u64,
            _ => READ_MAX_BYTES,
        };
        let bytes = match resolved.read_by_format(size_limit) {
            Ok(b) => b,
            Err(e) if e.kind() == ErrorKind::IsADirectory => {
                return Ok(tool_error(format!(
                    "'{path}' is a directory — use list_dir instead"
                )));
            }
            Err(e) => return Ok(tool_error(format!("Cannot read '{path}': {e}"))),
        };
        if with_media && let Some((_, media_type)) = recognise(&bytes) {
            return Ok(ToolResult {
                content: format!("'{path}' ({media_type}, {} bytes)", bytes.len()),
                is_error: false,
                media: vec![Media::from_bytes(bytes)?],
            });
        }
        if looks_binary(&bytes) {
            return Ok(tool_error(format!("'{path}' appears to be a binary file")));
        }
        let content = String::from_utf8_lossy(&bytes);
        let total_lines = content.lines().count();
        if offset > total_lines && total_lines > 0 {
            return Ok(tool_error(format!(
                "Offset {offset} is past the end of '{path}' ({total_lines} lines)"
            )));
        }
        let selected: Vec<&str> = content.lines().skip(offset - 1).take(limit).collect();
        let mut out = selected.join("\n");
        let shown = selected.len();
        if offset > 1 || shown < total_lines.saturating_sub(offset - 1) {
            out.push_str(&format!(
                "\n[showing lines {offset}–{} of {total_lines}]",
                offset + shown.saturating_sub(1)
            ));
        }
        Ok(tool_result(out))
    }
}

// ── list_dir ────────────────────────────────────────────────────────────────

const LIST_MAX_ENTRIES: usize = 500;

/// Lists the entries of a directory (directories get a `/` suffix).
pub struct ListDirTool {
    policy: Arc<ToolPolicy>,
}

impl ListDirTool {
    pub fn new(policy: Arc<ToolPolicy>) -> ListDirTool {
        ListDirTool { policy }
    }
}

#[async_trait]
impl Tool for ListDirTool {
    fn name(&self) -> &str {
        "list_dir"
    }
    fn description(&self) -> &str {
        "List the entries of a directory. Directories are suffixed with '/'. \
         Defaults to the workspace root when no path is given."
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Directory path (defaults to the workspace root)" }
            }
        })
    }
    async fn execute(&self, args: Value) -> Result<ToolResult, KovaError> {
        let raw = req_str(&args, "path").unwrap_or(".").to_string();
        let resolved = match self.policy.resolve_read(&raw) {
            Ok(p) => p,
            Err(reason) => return Ok(tool_error(reason)),
        };
        let entries = match std::fs::read_dir(&resolved) {
            Ok(e) => e,
            Err(e) => return Ok(tool_error(format!("Cannot list '{raw}': {e}"))),
        };
        let mut names: Vec<String> = Vec::new();
        for entry in entries.flatten() {
            let mut name = entry.file_name().to_string_lossy().into_owned();
            if entry.file_type().map(|t| t.is_dir()).unwrap_or(false) {
                name.push('/');
            }
            names.push(name);
        }
        names.sort();
        let total = names.len();
        if total == 0 {
            return Ok(tool_result(format!("'{raw}' is empty")));
        }
        let mut out = names
            .iter()
            .take(LIST_MAX_ENTRIES)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n");
        if total > LIST_MAX_ENTRIES {
            out.push_str(&format!(
                "\n[... {} more entries not shown ...]",
                total - LIST_MAX_ENTRIES
            ));
        }
        Ok(tool_result(out))
    }
}

// ── search ──────────────────────────────────────────────────────────────────

const SEARCH_MAX_RESULTS: usize = 200;
const SEARCH_MAX_FILES: usize = 20_000;
/// Directory entries looked at, including those the glob filter leaves out.
const SEARCH_MAX_ENTRIES: usize = 200_000;
const SEARCH_MAX_FILE_BYTES: u64 = 1024 * 1024;
const SEARCH_MAX_LINE_CHARS: usize = 400;

/// ripgrep-style recursive content search (regex) with an optional filename glob.
pub struct SearchTool {
    policy: Arc<ToolPolicy>,
}

impl SearchTool {
    pub fn new(policy: Arc<ToolPolicy>) -> SearchTool {
        SearchTool { policy }
    }
}

#[async_trait]
impl Tool for SearchTool {
    fn name(&self) -> &str {
        "search"
    }
    fn description(&self) -> &str {
        "Search file contents recursively with a regular expression. Optional `glob` filters \
         file names (e.g. '*.rs'); `path` restricts the search to a subdirectory. Hidden \
         files and binary files are skipped. Results are 'path:line: text' lines."
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "pattern": { "type": "string", "description": "Regular expression to search for" },
                "path": { "type": "string", "description": "Directory to search (defaults to the workspace root)" },
                "glob": { "type": "string", "description": "Filename glob filter, e.g. '*.rs'" }
            },
            "required": ["pattern"]
        })
    }
    async fn execute(&self, args: Value) -> Result<ToolResult, KovaError> {
        let pattern = match req_str(&args, "pattern") {
            Some(p) => p.to_string(),
            None => return Ok(tool_error("Missing required parameter 'pattern'")),
        };
        let raw_root = req_str(&args, "path").unwrap_or(".").to_string();
        let glob_filter = match req_str(&args, "glob") {
            Some(g) => match glob::Pattern::new(g) {
                Ok(p) => Some(p),
                Err(e) => return Ok(tool_error(format!("Invalid glob '{g}': {e}"))),
            },
            None => None,
        };
        let re = match regex::Regex::new(&pattern) {
            Ok(r) => r,
            Err(e) => return Ok(tool_error(format!("Invalid regex '{pattern}': {e}"))),
        };

        let scope = match self.policy.scope() {
            Ok(s) => s,
            Err(reason) => return Ok(tool_error(reason)),
        };
        let root = match scope.resolve_read(Path::new(&raw_root)) {
            Ok(p) => p,
            Err(reason) => return Ok(tool_error(reason)),
        };
        if !root.as_ref().is_dir() {
            return Ok(tool_error(format!("'{raw_root}' is not a directory")));
        }

        let result = run_blocking(move |cancel| {
            search_dir(
                root,
                &re,
                glob_filter.as_ref(),
                &scope,
                SEARCH_MAX_ENTRIES,
                cancel,
            )
        })
        .await?;
        Ok(tool_result(result))
    }
}

/// Run synchronous filesystem work off the async thread. A blocking task goes on
/// when its handle is dropped, so dropping this future cancels the token that
/// `work` must check.
async fn run_blocking<T: Send + 'static>(
    work: impl FnOnce(&CancellationToken) -> T + Send + 'static,
) -> Result<T, KovaError> {
    let cancel = CancellationToken::new();
    let _cancel_on_drop = cancel.clone().drop_guard();
    tokio::task::spawn_blocking(move || work(&cancel))
        .await
        .map_err(|e| KovaError::ToolExecution {
            tool_name: "search".into(),
            message: format!("search task failed: {e}"),
        })
}

/// Walk `root` depth-first, matching `re` against each line of every regular
/// text file that passes the glob filter. Hidden entries (dot-prefixed), files
/// over 1 MiB, binary files, and anything `scope` does not allow are skipped.
///
/// Each real directory is visited once. Linked directories come after all others,
/// so a file that also has a path without links is reported under that path.
fn search_dir(
    root: ResolvedPath,
    re: &regex::Regex,
    glob_filter: Option<&glob::Pattern>,
    scope: &Scope,
    max_entries: usize,
    cancel: &CancellationToken,
) -> String {
    let mut matches: Vec<String> = Vec::new();
    let mut entries_left = max_entries;
    let mut files_scanned = 0usize;
    let mut truncated = false;

    // Each directory with its path relative to `root`, as shown in the results.
    let mut dirs = vec![(root, PathBuf::new())];
    let mut linked_dirs = VecDeque::new();
    let mut visited: HashSet<PathBuf> = HashSet::new();
    'walk: while let Some((dir, shown_dir)) = dirs.pop().or_else(|| linked_dirs.pop_front()) {
        if cancel.is_cancelled() {
            break;
        }
        if !visited.insert(dir.as_ref().to_path_buf()) {
            continue;
        }
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut children: Vec<(OsString, FileType)> = Vec::new();
        for entry in entries {
            if cancel.is_cancelled() {
                break 'walk;
            }
            if entries_left == 0 {
                truncated = true;
                break;
            }
            entries_left -= 1;
            let Ok(entry) = entry else { continue };
            let name = entry.file_name();
            if !name.to_string_lossy().starts_with('.')
                && let Ok(file_type) = entry.file_type()
            {
                children.push((name, file_type));
            }
        }
        children.sort_by(|a, b| a.0.cmp(&b.0));

        for (name, file_type) in children {
            if cancel.is_cancelled() {
                break 'walk;
            }
            let is_link = file_type.is_symlink();
            let passes_glob = glob_filter.is_none_or(|g| g.matches(&name.to_string_lossy()));
            // The filter does not apply to directories, and a link may be one.
            if !passes_glob && !file_type.is_dir() && !is_link {
                continue;
            }
            let Ok(resolved) = scope.resolve_read(&dir.as_ref().join(&name)) else {
                continue;
            };
            let shown = shown_dir.join(&name);
            if is_link && resolved.as_ref().is_dir() {
                linked_dirs.push_back((resolved, shown));
                continue;
            }
            if file_type.is_dir() {
                dirs.push((resolved, shown));
                continue;
            }
            if !passes_glob {
                continue;
            }
            if files_scanned >= SEARCH_MAX_FILES {
                truncated = true;
                break 'walk;
            }
            files_scanned += 1;
            let Ok(bytes) = resolved.read(SEARCH_MAX_FILE_BYTES) else {
                continue;
            };
            if looks_binary(&bytes) {
                continue;
            }
            let content = String::from_utf8_lossy(&bytes);
            for (i, line) in content.lines().enumerate() {
                if cancel.is_cancelled() {
                    break 'walk;
                }
                if re.is_match(line) {
                    let mut text = line.trim_end().to_string();
                    if text.chars().count() > SEARCH_MAX_LINE_CHARS {
                        text = text.chars().take(SEARCH_MAX_LINE_CHARS).collect();
                        text.push('…');
                    }
                    matches.push(format!("{}:{}: {text}", shown.display(), i + 1));
                    if matches.len() >= SEARCH_MAX_RESULTS {
                        truncated = true;
                        break 'walk;
                    }
                }
            }
        }
        if truncated {
            break;
        }
    }

    let mut out = if matches.is_empty() {
        "No matches found".to_string()
    } else {
        matches.join("\n")
    };
    if truncated {
        out.push_str(&format!(
            "\n[results truncated at {SEARCH_MAX_RESULTS} matches / {SEARCH_MAX_FILES} files / \
             {max_entries} directory entries — narrow the pattern, path, or glob]"
        ));
    }
    out
}

// ── edit_file ───────────────────────────────────────────────────────────────

/// Targeted string replacement in an existing file (`old_string` → `new_string`).
pub struct EditFileTool {
    policy: Arc<ToolPolicy>,
}

impl EditFileTool {
    pub fn new(policy: Arc<ToolPolicy>) -> EditFileTool {
        EditFileTool { policy }
    }
}

#[async_trait]
impl Tool for EditFileTool {
    fn name(&self) -> &str {
        "edit_file"
    }
    fn description(&self) -> &str {
        "Replace an exact string in an existing file. `old_string` must match the file \
         content exactly and unambiguously (include surrounding lines to disambiguate); \
         set `replace_all` to true to replace every occurrence. Use write_file to create \
         or overwrite whole files."
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string" },
                "old_string": { "type": "string", "description": "Exact text to replace" },
                "new_string": { "type": "string", "description": "Replacement text" },
                "replace_all": { "type": "boolean", "description": "Replace every occurrence (default: false)" }
            },
            "required": ["path", "old_string", "new_string"]
        })
    }
    async fn execute(&self, args: Value) -> Result<ToolResult, KovaError> {
        let path = match req_str(&args, "path") {
            Some(p) => p.to_string(),
            None => return Ok(tool_error("Missing required parameter 'path'")),
        };
        let old_string = match req_str(&args, "old_string") {
            Some(s) => s.to_string(),
            None => return Ok(tool_error("Missing required parameter 'old_string'")),
        };
        let new_string = match req_str(&args, "new_string") {
            Some(s) => s.to_string(),
            None => return Ok(tool_error("Missing required parameter 'new_string'")),
        };
        let replace_all = args["replace_all"].as_bool().unwrap_or(false);

        if old_string.is_empty() {
            return Ok(tool_error("'old_string' must not be empty"));
        }
        if old_string == new_string {
            return Ok(tool_error("'old_string' and 'new_string' are identical"));
        }

        let resolved = match self.policy.resolve_write(&path) {
            Ok(p) => p,
            Err(reason) => return Ok(tool_error(reason)),
        };
        let original = match read_text(&resolved) {
            Ok(s) => s,
            Err(e) if e.kind() == ErrorKind::NotFound => {
                return Ok(tool_error(format!(
                    "Cannot read '{path}': {e}. edit_file only modifies existing files — \
                     use write_file to create one."
                )));
            }
            Err(e) => return Ok(tool_error(format!("Cannot read '{path}': {e}"))),
        };
        let occurrences = original.matches(&old_string).count();
        match occurrences {
            0 => Ok(tool_error(format!(
                "old_string not found in '{path}'. Make sure it matches the file content \
                 exactly, including whitespace and indentation."
            ))),
            1 => {
                let updated = original.replacen(&old_string, &new_string, 1);
                match resolved.overwrite(updated.as_bytes()) {
                    Ok(()) => Ok(tool_result(format!("Edited '{path}' (1 replacement)"))),
                    Err(e) => Ok(tool_error(format!("Cannot write '{path}': {e}"))),
                }
            }
            n if replace_all => {
                let updated = original.replace(&old_string, &new_string);
                match resolved.overwrite(updated.as_bytes()) {
                    Ok(()) => Ok(tool_result(format!("Edited '{path}' ({n} replacements)"))),
                    Err(e) => Ok(tool_error(format!("Cannot write '{path}': {e}"))),
                }
            }
            n => Ok(tool_error(format!(
                "old_string matches {n} locations in '{path}'. Add surrounding context to \
                 make it unique, or set replace_all to true."
            ))),
        }
    }
}

// ── write_file ──────────────────────────────────────────────────────────────

/// Overwrites a file with new content (creating it and parents if missing).
pub struct WriteFileTool {
    policy: Arc<ToolPolicy>,
}

impl WriteFileTool {
    pub fn new(policy: Arc<ToolPolicy>) -> WriteFileTool {
        WriteFileTool { policy }
    }
}

#[async_trait]
impl Tool for WriteFileTool {
    fn name(&self) -> &str {
        "write_file"
    }
    fn description(&self) -> &str {
        "Write a file with the provided content, creating it (and parent directories) if \
         missing and overwriting it otherwise. Prefer edit_file for targeted changes to \
         existing files."
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string" },
                "content": { "type": "string" }
            },
            "required": ["path", "content"]
        })
    }
    async fn execute(&self, args: Value) -> Result<ToolResult, KovaError> {
        let path = match req_str(&args, "path") {
            Some(p) => p.to_string(),
            None => return Ok(tool_error("Missing required parameter 'path'")),
        };
        let content = match req_str(&args, "content") {
            Some(c) => c.to_string(),
            None => return Ok(tool_error("Missing required parameter 'content'")),
        };
        let resolved = match self.policy.resolve_write(&path) {
            Ok(p) => p,
            Err(reason) => return Ok(tool_error(reason)),
        };
        match resolved.overwrite(content.as_bytes()) {
            Ok(()) => Ok(tool_result(format!("Wrote '{path}'"))),
            Err(e) => Ok(tool_error(format!("Cannot write '{path}': {e}"))),
        }
    }
}

// ── patch_file ──────────────────────────────────────────────────────────────

/// Applies a unified diff patch to an existing file.
pub struct PatchFileTool {
    policy: Arc<ToolPolicy>,
}

impl PatchFileTool {
    pub fn new(policy: Arc<ToolPolicy>) -> PatchFileTool {
        PatchFileTool { policy }
    }
}

#[async_trait]
impl Tool for PatchFileTool {
    fn name(&self) -> &str {
        "patch_file"
    }
    fn description(&self) -> &str {
        "Apply a unified diff patch to an existing file."
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string" },
                "patch": { "type": "string", "description": "Unified diff patch text" }
            },
            "required": ["path", "patch"]
        })
    }
    async fn execute(&self, args: Value) -> Result<ToolResult, KovaError> {
        let path = match req_str(&args, "path") {
            Some(p) => p.to_string(),
            None => return Ok(tool_error("Missing required parameter 'path'")),
        };
        let patch_text = match req_str(&args, "patch") {
            Some(p) => p.to_string(),
            None => return Ok(tool_error("Missing required parameter 'patch'")),
        };
        let resolved = match self.policy.resolve_write(&path) {
            Ok(p) => p,
            Err(reason) => return Ok(tool_error(reason)),
        };
        let original = match read_text(&resolved) {
            Ok(s) => s,
            Err(e) => return Ok(tool_error(format!("Cannot read '{path}': {e}"))),
        };
        let patch = match diffy::Patch::from_str(&patch_text) {
            Ok(p) => p,
            Err(e) => return Ok(tool_error(format!("Invalid patch: {e}"))),
        };
        match diffy::apply(&original, &patch) {
            Ok(patched) => match resolved.overwrite(patched.as_bytes()) {
                Ok(()) => Ok(tool_result(format!("Patched '{path}'"))),
                Err(e) => Ok(tool_error(format!("Cannot write '{path}': {e}"))),
            },
            Err(e) => Ok(tool_error(format!("Patch failed for '{path}': {e}"))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn open_policy() -> Arc<ToolPolicy> {
        Arc::new(ToolPolicy::default())
    }

    fn confined_policy(root: &Path) -> Arc<ToolPolicy> {
        Arc::new(ToolPolicy {
            workspace_root: Some(root.to_path_buf()),
            ..ToolPolicy::default()
        })
    }

    /// Every tool, with arguments that succeed on a file containing `BEFORE`.
    fn every_tool(policy: &Arc<ToolPolicy>, dir: &str, file: &str) -> Vec<(Box<dyn Tool>, Value)> {
        let path = format!("{dir}/{file}");
        let p = || Arc::clone(policy);
        vec![
            (Box::new(ReadFileTool::new(p())), json!({ "path": path })),
            (Box::new(ListDirTool::new(p())), json!({ "path": dir })),
            (
                Box::new(SearchTool::new(p())),
                json!({ "path": dir, "pattern": "BEFORE" }),
            ),
            (
                Box::new(EditFileTool::new(p())),
                json!({ "path": path, "old_string": "BEFORE", "new_string": "new" }),
            ),
            (
                Box::new(PatchFileTool::new(p())),
                json!({ "path": path, "patch": "--- a\n+++ b\n@@ -1 +1 @@\n-BEFORE\n+new\n" }),
            ),
            (
                Box::new(WriteFileTool::new(p())),
                json!({ "path": path, "content": "new\n" }),
            ),
        ]
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn every_tool_judges_the_real_location() {
        use std::os::unix::fs::symlink;

        let tmp = TempDir::new().unwrap();
        let ws = tmp.path().join("ws");
        let places = ["outside", "ws/keys", "ws/real"].map(|p| tmp.path().join(p));
        for place in &places {
            std::fs::create_dir_all(place.join("sub")).unwrap();
            std::fs::write(place.join("f.txt"), "BEFORE\n").unwrap();
        }
        let [outside, keys, real] = &places;
        symlink(outside.join("sub"), ws.join("to_outside")).unwrap();
        symlink("keys/sub", ws.join("to_keys")).unwrap();
        symlink("real/sub", ws.join("to_real")).unwrap();
        symlink("cycle", ws.join("cycle")).unwrap();
        let policy = Arc::new(ToolPolicy {
            workspace_root: Some(ws.clone()),
            protected_paths: vec![keys.clone()],
            ..ToolPolicy::default()
        });

        for dir in ["to_outside/..", "to_keys/..", "cycle"] {
            for (tool, args) in every_tool(&policy, dir, "f.txt") {
                let result = tool.execute(args).await.unwrap();
                assert!(result.is_error, "{} {dir}: {}", tool.name(), result.content);
                assert!(!result.content.contains("BEFORE"), "{}", result.content);
            }
            let write = json!({ "path": format!("{dir}/made/new.txt"), "content": "x" });
            let result = WriteFileTool::new(Arc::clone(&policy))
                .execute(write)
                .await
                .unwrap();
            assert!(result.is_error, "{dir}: {}", result.content);
        }
        for place in [outside, keys] {
            assert_eq!(
                std::fs::read_to_string(place.join("f.txt")).unwrap(),
                "BEFORE\n"
            );
            assert_eq!(std::fs::read_dir(place).unwrap().count(), 2);
        }

        for (tool, args) in every_tool(&policy, "to_real/..", "f.txt") {
            std::fs::write(real.join("f.txt"), "BEFORE\n").unwrap();
            let result = tool.execute(args).await.unwrap();
            assert!(!result.is_error, "{}: {}", tool.name(), result.content);
        }
        assert_eq!(
            std::fs::read_to_string(real.join("f.txt")).unwrap(),
            "new\n"
        );
    }

    #[cfg(target_os = "macos")]
    #[tokio::test]
    async fn every_tool_refuses_another_path_of_a_protected_directory() {
        let tmp = TempDir::new().unwrap();
        let base = tmp.path().canonicalize().unwrap();
        std::fs::create_dir(base.join("keys")).unwrap();
        std::fs::write(base.join("keys/f.txt"), "BEFORE\n").unwrap();
        let policy = Arc::new(ToolPolicy {
            protected_paths: vec![base.join("keys"), base.join("later")],
            ..ToolPolicy::default()
        });
        for prefix in ["/System/Volumes/Data", "/.nofollow"] {
            for protected in ["keys", "later"] {
                let dir = format!("{prefix}{}/{protected}", base.display());
                for (tool, args) in every_tool(&policy, &dir, "f.txt") {
                    let result = tool.execute(args).await.unwrap();
                    assert!(result.is_error, "{} {dir}", tool.name());
                    let reason = &result.content;
                    assert!(
                        reason.contains("not permitted"),
                        "{}: {reason}",
                        tool.name()
                    );
                }
            }
        }
        let content = std::fs::read_to_string(base.join("keys/f.txt")).unwrap();
        assert_eq!(content, "BEFORE\n");
        assert!(!base.join("later").exists());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn every_tool_refuses_a_fifo_without_blocking() {
        let tmp = TempDir::new().unwrap();
        let pipe = tmp.path().join("pipe");
        let made = std::process::Command::new("mkfifo").arg(&pipe).status();
        assert!(made.unwrap().success());
        let policy = confined_policy(tmp.path());
        // `list_dir` and `search` take the directory argument.
        let calls = (every_tool(&policy, ".", "pipe").into_iter())
            .filter(|(tool, _)| !["list_dir", "search"].contains(&tool.name()))
            .chain(every_tool(&policy, "pipe", "").into_iter().skip(1).take(2));
        for (tool, args) in calls {
            let name = tool.name().to_string();
            let (done, result) = std::sync::mpsc::channel();
            let runtime = tokio::runtime::Handle::current();
            std::thread::spawn(move || done.send(runtime.block_on(tool.execute(args)).unwrap()));
            let result = result.recv_timeout(std::time::Duration::from_secs(10));
            let result = result.unwrap_or_else(|_| panic!("{name} blocked"));
            assert!(result.is_error, "{name}: {}", result.content);
        }
    }

    #[tokio::test]
    async fn read_edit_and_patch_name_the_size_limit() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("big.txt");
        let file = std::fs::File::create(&path).unwrap();
        file.set_len(READ_MAX_BYTES + 1).unwrap();
        for (tool, args) in every_tool(&confined_policy(tmp.path()), ".", "big.txt") {
            if !["read_file", "edit_file", "patch_file"].contains(&tool.name()) {
                continue;
            }
            let result = tool.execute(args).await.unwrap();
            assert!(result.is_error, "{}", tool.name());
            assert!(result.content.contains("too large"), "{}", result.content);
            assert!(!result.content.contains("write_file"), "{}", result.content);
        }
        assert_eq!(file.metadata().unwrap().len(), READ_MAX_BYTES + 1);
    }

    #[tokio::test]
    async fn edit_file_leaves_a_file_that_is_not_utf8_unchanged() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("latin1.txt");
        std::fs::write(&path, b"BEFORE \xE9").unwrap();
        let result = EditFileTool::new(confined_policy(tmp.path()))
            .execute(json!({ "path": "latin1.txt", "old_string": "BEFORE", "new_string": "x" }))
            .await
            .unwrap();
        assert!(result.is_error);
        assert_eq!(std::fs::read(&path).unwrap(), b"BEFORE \xE9");
    }

    #[tokio::test]
    async fn write_file_overwrites_content() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("edit.txt");
        std::fs::write(&path, "old").unwrap();

        let tool = WriteFileTool::new(open_policy());
        let result = tool
            .execute(json!({ "path": path.to_str().unwrap(), "content": "new" }))
            .await
            .unwrap();
        assert!(!result.is_error);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "new");
    }

    #[tokio::test]
    async fn write_file_denies_protected_path() {
        let tmp = TempDir::new().unwrap();
        let protected = tmp.path().join("config");
        std::fs::create_dir_all(&protected).unwrap();
        let policy = Arc::new(ToolPolicy {
            protected_paths: vec![protected.clone()],
            ..ToolPolicy::default()
        });

        let target = protected.join("config.yaml");
        let tool = WriteFileTool::new(policy);
        let result = tool
            .execute(json!({ "path": target.to_str().unwrap(), "content": "x" }))
            .await
            .unwrap();
        assert!(result.is_error);
        assert!(result.content.contains("not permitted"));
        assert!(!target.exists());
    }

    #[tokio::test]
    async fn write_file_denies_protected_path_via_traversal() {
        let tmp = TempDir::new().unwrap();
        let protected = tmp.path().join("config");
        std::fs::create_dir_all(&protected).unwrap();
        let policy = Arc::new(ToolPolicy {
            protected_paths: vec![protected.clone()],
            ..ToolPolicy::default()
        });

        let sneaky = tmp
            .path()
            .join("ok")
            .join("..")
            .join("config")
            .join("config.yaml");
        let tool = WriteFileTool::new(policy);
        let result = tool
            .execute(json!({ "path": sneaky.to_str().unwrap(), "content": "x" }))
            .await
            .unwrap();
        assert!(result.is_error);
    }

    #[tokio::test]
    async fn write_file_denies_outside_workspace_root() {
        let tmp = TempDir::new().unwrap();
        let workspace = tmp.path().join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let tool = WriteFileTool::new(confined_policy(&workspace));

        let inside = workspace.join("file.txt");
        let ok = tool
            .execute(json!({ "path": inside.to_str().unwrap(), "content": "hi" }))
            .await
            .unwrap();
        assert!(
            !ok.is_error,
            "inside workspace should be allowed: {}",
            ok.content
        );

        let outside = tmp.path().join("outside.txt");
        let denied = tool
            .execute(json!({ "path": outside.to_str().unwrap(), "content": "hi" }))
            .await
            .unwrap();
        assert!(denied.is_error);
        assert!(denied.content.contains("workspace root"));
        assert!(!outside.exists());
    }

    #[tokio::test]
    async fn write_file_resolves_relative_path_against_workspace_root() {
        let tmp = TempDir::new().unwrap();
        let tool = WriteFileTool::new(confined_policy(tmp.path()));
        let result = tool
            .execute(json!({ "path": "sub/rel.txt", "content": "hello" }))
            .await
            .unwrap();
        assert!(!result.is_error, "{}", result.content);
        assert_eq!(
            std::fs::read_to_string(tmp.path().join("sub/rel.txt")).unwrap(),
            "hello"
        );
    }

    #[tokio::test]
    async fn edit_file_replaces_unique_string() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("code.rs");
        std::fs::write(&path, "fn main() {\n    old();\n}\n").unwrap();

        let tool = EditFileTool::new(open_policy());
        let result = tool
            .execute(json!({
                "path": path.to_str().unwrap(),
                "old_string": "    old();",
                "new_string": "    new();"
            }))
            .await
            .unwrap();
        assert!(!result.is_error, "{}", result.content);
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "fn main() {\n    new();\n}\n"
        );
    }

    #[tokio::test]
    async fn edit_file_rejects_ambiguous_match_without_replace_all() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("f.txt");
        std::fs::write(&path, "x\nx\n").unwrap();

        let tool = EditFileTool::new(open_policy());
        let result = tool
            .execute(json!({
                "path": path.to_str().unwrap(),
                "old_string": "x",
                "new_string": "y"
            }))
            .await
            .unwrap();
        assert!(result.is_error);
        assert!(result.content.contains("2 locations"));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "x\nx\n");
    }

    #[tokio::test]
    async fn edit_file_refuses_to_create_files() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("missing.txt");
        let tool = EditFileTool::new(open_policy());
        let result = tool
            .execute(json!({
                "path": path.to_str().unwrap(),
                "old_string": "a",
                "new_string": "b"
            }))
            .await
            .unwrap();
        assert!(result.is_error);
        assert!(!path.exists());
    }

    #[tokio::test]
    async fn read_file_returns_content_and_respects_offset_limit() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("f.txt");
        std::fs::write(&path, "l1\nl2\nl3\nl4\n").unwrap();
        let tool = ReadFileTool::new(open_policy());

        let all = tool
            .execute(json!({ "path": path.to_str().unwrap() }))
            .await
            .unwrap();
        assert!(!all.is_error);
        assert!(all.content.contains("l1") && all.content.contains("l4"));

        let windowed = tool
            .execute(json!({ "path": path.to_str().unwrap(), "offset": 2, "limit": 2 }))
            .await
            .unwrap();
        assert!(windowed.content.contains("l2") && windowed.content.contains("l3"));
        assert!(!windowed.content.contains("l1"));
    }

    #[tokio::test]
    async fn read_file_rejects_binary() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("bin");
        std::fs::write(&path, [0u8, 1, 2, 3]).unwrap();
        let tool = ReadFileTool::new(open_policy());
        let result = tool
            .execute(json!({ "path": path.to_str().unwrap() }))
            .await
            .unwrap();
        assert!(result.is_error);
        assert!(result.content.contains("binary"));
    }

    #[tokio::test]
    async fn list_dir_marks_directories() {
        let tmp = TempDir::new().unwrap();
        std::fs::create_dir(tmp.path().join("sub")).unwrap();
        std::fs::write(tmp.path().join("file.txt"), "x").unwrap();
        let tool = ListDirTool::new(open_policy());
        let result = tool
            .execute(json!({ "path": tmp.path().to_str().unwrap() }))
            .await
            .unwrap();
        assert!(result.content.contains("sub/"));
        assert!(result.content.contains("file.txt"));
    }

    #[tokio::test]
    async fn search_finds_matches_and_filters_by_glob() {
        let tmp = TempDir::new().unwrap();
        std::fs::write(tmp.path().join("a.rs"), "fn alpha() {}\nfn beta() {}\n").unwrap();
        std::fs::write(tmp.path().join("b.txt"), "fn alpha() {}\n").unwrap();
        let tool = SearchTool::new(open_policy());

        let result = tool
            .execute(json!({ "pattern": "fn alpha", "path": tmp.path().to_str().unwrap(), "glob": "*.rs" }))
            .await
            .unwrap();
        assert!(result.content.contains("a.rs:1: fn alpha() {}"));
        assert!(!result.content.contains("b.txt"));
    }

    fn search(
        policy: &ToolPolicy,
        glob: &str,
        max_entries: usize,
        cancel: &CancellationToken,
    ) -> String {
        let scope = policy.scope().unwrap();
        search_dir(
            scope.resolve_read(Path::new(".")).unwrap(),
            &regex::Regex::new("NEEDLE").unwrap(),
            Some(&glob::Pattern::new(glob).unwrap()),
            &scope,
            max_entries,
            cancel,
        )
    }

    #[cfg(unix)]
    #[test]
    fn search_follows_only_links_to_allowed_places() {
        use std::os::unix::fs::symlink;

        let tmp = TempDir::new().unwrap();
        let ws = tmp.path().join("ws");
        for (dir, text) in [
            ("outside", "NEEDLE outside"),
            ("ws/keys", "NEEDLE protected"),
            ("ws/real", "NEEDLE inside"),
        ] {
            let dir = tmp.path().join(dir);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("f.txt"), text).unwrap();
        }
        for place in ["../outside", "keys", "real"] {
            let name = place.trim_start_matches("../");
            symlink(place, ws.join(format!("z_dir_to_{name}"))).unwrap();
            let file = format!("{place}/f.txt");
            symlink(file, ws.join(format!("file_to_{name}.txt"))).unwrap();
        }
        let policy = ToolPolicy {
            workspace_root: Some(ws.clone()),
            protected_paths: vec![ws.join("keys")],
            ..ToolPolicy::default()
        };
        // `z_dir_to_real` is the same directory, and is left out.
        assert_eq!(
            search(&policy, "*.txt", 100, &CancellationToken::new()),
            "file_to_real.txt:1: NEEDLE inside\nreal/f.txt:1: NEEDLE inside"
        );
        // The filter applies to the name of the link, not of its target.
        assert_eq!(
            search(&policy, "f.txt", 100, &CancellationToken::new()),
            "real/f.txt:1: NEEDLE inside"
        );
    }

    #[cfg(unix)]
    #[test]
    fn search_visits_each_real_directory_once() {
        use std::os::unix::fs::symlink;

        let tmp = TempDir::new().unwrap();
        std::fs::create_dir(tmp.path().join("sub")).unwrap();
        symlink(".", tmp.path().join("one")).unwrap();
        symlink("..", tmp.path().join("sub/two")).unwrap();
        // There are three entries, so a second visit would exceed the limit.
        assert_eq!(
            search(
                &confined_policy(tmp.path()),
                "*.none",
                3,
                &CancellationToken::new()
            ),
            "No matches found"
        );
    }

    #[test]
    fn search_reports_reaching_the_entry_limit_without_matches() {
        let tmp = TempDir::new().unwrap();
        for name in ["a", "b", ".hidden"] {
            std::fs::write(tmp.path().join(name), "").unwrap();
        }
        let policy = confined_policy(tmp.path());
        let run = |limit| search(&policy, "*.none", limit, &CancellationToken::new());
        assert_eq!(run(3), "No matches found");
        let result = run(2);
        assert!(result.starts_with("No matches found"), "{result}");
        assert!(result.contains("truncated"), "{result}");
        assert!(result.contains("2 directory entries"), "{result}");
    }

    #[test]
    fn search_stops_when_cancelled() {
        let tmp = TempDir::new().unwrap();
        std::fs::write(tmp.path().join("a.txt"), "NEEDLE\n").unwrap();
        let policy = confined_policy(tmp.path());
        let cancel = CancellationToken::new();
        assert!(search(&policy, "*", 100, &cancel).contains("a.txt"));
        cancel.cancel();
        assert_eq!(search(&policy, "*", 100, &cancel), "No matches found");
    }

    #[tokio::test]
    async fn dropping_the_call_cancels_the_blocking_work() {
        let limit = std::time::Duration::from_secs(5);
        let (started, has_started) = tokio::sync::oneshot::channel();
        let (stopped, has_stopped) = tokio::sync::oneshot::channel();
        let runtime = tokio::runtime::Handle::current();
        let call = tokio::spawn(run_blocking(move |cancel| {
            started.send(()).unwrap();
            let cancelled =
                runtime.block_on(async { tokio::time::timeout(limit, cancel.cancelled()).await });
            stopped.send(cancelled.is_ok()).unwrap();
        }));
        has_started.await.unwrap();
        call.abort();
        assert!(has_stopped.await.unwrap(), "the work was not cancelled");
    }

    #[tokio::test]
    async fn search_rejects_invalid_regex() {
        let tmp = TempDir::new().unwrap();
        let tool = SearchTool::new(open_policy());
        let result = tool
            .execute(json!({ "pattern": "(", "path": tmp.path().to_str().unwrap() }))
            .await
            .unwrap();
        assert!(result.is_error);
        assert!(result.content.contains("Invalid regex"));
    }

    #[tokio::test]
    async fn patch_file_applies_and_rejects_mismatch() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("f.txt");
        std::fs::write(&path, "a\nb\nc\n").unwrap();
        let tool = PatchFileTool::new(open_policy());

        let good = "--- a/f.txt\n+++ b/f.txt\n@@ -1,3 +1,3 @@\n a\n-b\n+B\n c\n";
        let ok = tool
            .execute(json!({ "path": path.to_str().unwrap(), "patch": good }))
            .await
            .unwrap();
        assert!(!ok.is_error, "{}", ok.content);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "a\nB\nc\n");

        let bad = "--- a/f.txt\n+++ b/f.txt\n@@ -1,3 +1,3 @@\n a\n-Z\n+Y\n c\n";
        let err = tool
            .execute(json!({ "path": path.to_str().unwrap(), "patch": bad }))
            .await
            .unwrap();
        assert!(err.is_error);
    }
}

//! Path resolution and containment for the file tools.
//!
//! A path argument is resolved once, the way the operating system would, and
//! the result is both what the policy judges and what the tool opens.

use std::collections::VecDeque;
use std::ffi::OsString;
use std::fs::{File, Metadata, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};

use icu_normalizer::DecomposingNormalizerBorrowed;

use crate::error::KovaError;

const MAX_LINKS: usize = 40;
const MAX_ATTEMPTS: usize = 8;
/// Enough to tell the format of a file.
const FORMAT_BYTES: u64 = 16;

/// A symlink-free path that passed the containment check. Only [`Scope`] can
/// create one, so a tool cannot open a path that was not checked.
///
/// File content goes through [`read`](Self::read) and
/// [`overwrite`](Self::overwrite), which accept regular files only.
#[derive(Debug)]
pub(crate) struct ResolvedPath(PathBuf);

impl AsRef<Path> for ResolvedPath {
    fn as_ref(&self) -> &Path {
        &self.0
    }
}

impl ResolvedPath {
    /// Read a regular file of at most `limit` bytes. The error kind is
    /// `IsADirectory` for a directory and `FileTooLarge` above the limit.
    pub(crate) fn read(&self, limit: u64) -> io::Result<Vec<u8>> {
        self.read_by_format(|_| limit)
    }

    /// Like [`read`](Self::read), with a limit that depends on the first bytes
    /// of the file.
    pub(crate) fn read_by_format(&self, limit: impl FnOnce(&[u8]) -> u64) -> io::Result<Vec<u8>> {
        let file = self.open(OpenOptions::new().read(true))?;
        let len = file.metadata()?.len();
        read_checked(file, len, limit)
    }

    /// Replace the content of a regular file, creating it and its parent
    /// directories when missing.
    pub(crate) fn overwrite(&self, content: &[u8]) -> io::Result<()> {
        if let Some(parent) = self.0.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        // Truncating while opening would come before the check of the handle.
        let mut file = self.open(OpenOptions::new().write(true).create(true).truncate(false))?;
        file.set_len(0)?;
        file.write_all(content)
    }

    /// The type is checked first because opening a device can have effects, and
    /// again on the handle because the path may have changed in between.
    fn open(&self, options: &mut OpenOptions) -> io::Result<File> {
        match std::fs::symlink_metadata(&self.0) {
            Ok(meta) => require_regular(&meta)?,
            // `options` decide whether a missing file is created.
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
        open_regular(&self.0, options)
    }
}

/// Open `path` without following a link in its last component and without
/// waiting for the other end of a FIFO, and check the type of what was opened.
fn open_regular(path: &Path, options: &mut OpenOptions) -> io::Result<File> {
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::custom_flags(options, libc::O_NOFOLLOW | libc::O_NONBLOCK);
    let file = options.open(path)?;
    require_regular(&file.metadata()?)?;
    Ok(file)
}

fn require_regular(meta: &Metadata) -> io::Result<()> {
    if meta.is_file() {
        Ok(())
    } else if meta.is_dir() {
        Err(io::Error::new(
            io::ErrorKind::IsADirectory,
            "it is a directory",
        ))
    } else {
        Err(invalid("it is not a regular file"))
    }
}

fn read_checked(
    mut reader: impl Read,
    len: u64,
    limit: impl FnOnce(&[u8]) -> u64,
) -> io::Result<Vec<u8>> {
    let mut start = Vec::new();
    reader.by_ref().take(FORMAT_BYTES).read_to_end(&mut start)?;
    let limit = limit(&start);
    if len > limit {
        return Err(too_large(limit));
    }
    read_limited(start.chain(reader), limit)
}

/// Read to the end, failing once more than `limit` bytes arrive. A reported file
/// length can be wrong, so the limit applies to the bytes themselves.
fn read_limited(reader: impl Read, limit: u64) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    reader
        .take(limit.saturating_add(1))
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > limit {
        return Err(too_large(limit));
    }
    Ok(bytes)
}

fn too_large(limit: u64) -> io::Error {
    io::Error::new(
        io::ErrorKind::FileTooLarge,
        format!("it is too large (limit {limit} bytes)"),
    )
}

/// The resolved workspace root and protected paths of a policy.
///
/// Resolving them costs filesystem calls, so a tool that checks many paths
/// builds one `Scope` and reuses it.
#[derive(Debug)]
pub(crate) struct Scope {
    /// What relative arguments are resolved against.
    base: Option<PathBuf>,
    root: Option<Root>,
    protected: Vec<Protected>,
}

#[derive(Debug)]
struct Root {
    configured: PathBuf,
    real: PathBuf,
}

#[derive(Debug)]
struct Protected {
    existing: PathBuf,
    /// Identity of `existing`, where the platform has one.
    id: Option<FileId>,
    /// Folded names of the components that do not exist yet.
    missing: Vec<String>,
}

impl Protected {
    fn new(resolved: Resolved) -> io::Result<Protected> {
        Ok(Protected {
            id: file_id(&resolved.existing)?,
            existing: resolved.existing,
            missing: resolved
                .missing
                .iter()
                .map(|name| fold(&name.to_string_lossy()))
                .collect(),
        })
    }

    /// Whether `path` is this path or below it, given that `existing` is a path
    /// of `self.existing`.
    fn covers(&self, path: &Path, existing: &Path) -> bool {
        let Ok(rest) = path.strip_prefix(existing) else {
            return false;
        };
        let mut rest = rest.components();
        self.missing.iter().all(|name| {
            rest.next()
                .is_some_and(|c| fold(&c.as_os_str().to_string_lossy()) == *name)
        })
    }
}

/// Device and inode.
type FileId = (u64, u64);

/// One directory can have several paths without any link, for example through a
/// macOS firmlink, a bind mount, or another letter case where `canonicalize`
/// keeps the case it was given. The identity is the same for all of them.
#[cfg(unix)]
fn file_id(path: &Path) -> io::Result<Option<FileId>> {
    use std::os::unix::fs::MetadataExt;
    let meta = std::fs::symlink_metadata(path)?;
    Ok(Some((meta.dev(), meta.ino())))
}

#[cfg(not(unix))]
fn file_id(_path: &Path) -> io::Result<Option<FileId>> {
    Ok(None)
}

impl Scope {
    /// Resolve the policy's own paths. `cwd` anchors a relative root. A relative
    /// protected path is protected under the root and under `cwd`.
    ///
    /// An error means that containment cannot be decided, so the caller must
    /// refuse the call.
    pub(crate) fn new(
        workspace_root: Option<&Path>,
        protected_paths: &[PathBuf],
        cwd: Option<&Path>,
    ) -> Result<Scope, String> {
        let root = workspace_root
            .map(|configured| {
                resolve(cwd, configured)
                    .map(|resolved| Root {
                        configured: configured.to_path_buf(),
                        real: resolved.into_path(),
                    })
                    .map_err(|e| unusable_setting("workspace_root", configured, &e.error))
            })
            .transpose()?;

        let mut protected = Vec::new();
        for configured in protected_paths {
            let mut protect = |base: Option<&Path>| {
                let resolved = resolve(base, configured)
                    .map_err(io::Error::from)
                    .and_then(Protected::new)
                    .map_err(|e| unusable_setting("protected_paths", configured, &e))?;
                protected.push(resolved);
                Ok::<(), String>(())
            };
            protect(cwd)?;
            if let Some(root) = &root
                && !configured.is_absolute()
            {
                protect(Some(&root.real))?;
            }
        }

        let base = root
            .as_ref()
            .map(|r| r.real.clone())
            .or_else(|| cwd.map(Path::to_path_buf));
        Ok(Scope {
            base,
            root,
            protected,
        })
    }

    /// Resolve `path` for reading, or explain why it may not be read.
    ///
    /// Reads are confined like writes: protected directories may hold secrets or
    /// transcripts, and read tools are commonly auto-approved, so containment is
    /// the only barrier against exfiltrating files into the model's context.
    pub(crate) fn resolve_read(&self, path: &Path) -> Result<ResolvedPath, String> {
        self.resolve(path, "reads")
    }

    /// Resolve `path` for writing, or explain why it may not be written.
    pub(crate) fn resolve_write(&self, path: &Path) -> Result<ResolvedPath, String> {
        self.resolve(path, "writes")
    }

    /// Refusals name the path as given, not where a link leads.
    fn resolve(&self, path: &Path, action: &str) -> Result<ResolvedPath, String> {
        let shown = path.display();
        let outside = |at: &Path| {
            let root = self.root.as_ref().filter(|r| !at.starts_with(&r.real))?;
            let root = root.configured.display();
            Some(format!(
                "Path '{shown}' is outside the workspace root '{root}'."
            ))
        };
        // The reason of a failure outside the root would tell what exists there.
        let unresolved = |at: &Path, e: io::Error| {
            let at = at.canonicalize().unwrap_or_default();
            outside(&at).unwrap_or_else(|| format!("Cannot resolve '{shown}': {e}"))
        };
        let resolved = resolve(self.base.as_deref(), path)
            .map_err(|failure| unresolved(&failure.at, failure.error))?;
        let existing = resolved.existing.clone();
        let real = resolved.into_path();
        let is_protected = self.is_protected(&real, &existing);
        if is_protected.map_err(|e| unresolved(&existing, e))? {
            return Err(format!(
                "Path '{shown}' is in a protected directory: {action} there are not permitted."
            ));
        }
        match outside(&real) {
            Some(refusal) => Err(refusal),
            None => Ok(ResolvedPath(real)),
        }
    }

    /// Compare `path`, whose part `existing` exists, with every protected path:
    /// by name, and by the identity of each directory that leads to it.
    fn is_protected(&self, path: &Path, existing: &Path) -> io::Result<bool> {
        if self.protected.iter().any(|p| p.covers(path, &p.existing)) {
            return Ok(true);
        }
        if self.protected.iter().all(|p| p.id.is_none()) {
            return Ok(false);
        }
        for ancestor in existing.ancestors() {
            let id = file_id(ancestor)?;
            if (self.protected.iter()).any(|p| p.id == id && p.covers(path, ancestor)) {
                return Ok(true);
            }
        }
        Ok(false)
    }
}

fn unusable_setting(setting: &str, path: &Path, error: &io::Error) -> String {
    format!(
        "File tools are unavailable: the `{setting}` setting '{}' cannot be resolved: {error}",
        path.display()
    )
}

/// Resolve `path` to an absolute, symlink-free path suitable for containment
/// checks (`starts_with` against a root or protected directory that was resolved
/// the same way). Relative paths are anchored at the current working directory.
///
/// Links and `..` are followed in order, as the operating system does.
/// Components that do not exist yet are kept, and a dangling link resolves to its
/// target. Any other failure (a link cycle, a directory that cannot be read) is
/// an error: treat it as a refusal.
///
/// Open the returned path, not the original one, or the check proves nothing.
pub fn resolve_for_containment(path: &Path) -> Result<PathBuf, KovaError> {
    let cwd = if path.is_absolute() {
        None
    } else {
        Some(std::env::current_dir()?)
    };
    Ok(resolve(cwd.as_deref(), path)
        .map_err(io::Error::from)?
        .into_path())
}

#[derive(Debug)]
struct Resolved {
    /// Canonical path of the part that exists.
    existing: PathBuf,
    /// Components below `existing` that do not exist.
    missing: Vec<OsString>,
}

impl Resolved {
    fn into_path(self) -> PathBuf {
        let mut path = self.existing;
        path.extend(self.missing);
        path
    }
}

enum Step {
    /// A path prefix or root directory, which replaces what came before.
    Anchor(OsString),
    Parent,
    Name(OsString),
}

fn steps(path: &Path) -> io::Result<Vec<Step>> {
    // `C:name` is relative to a per-drive directory that only the OS knows.
    if matches!(path.components().next(), Some(Component::Prefix(_))) && !path.is_absolute() {
        return Err(invalid("drive-relative paths are not supported"));
    }
    Ok(path
        .components()
        .filter_map(|c| match c {
            Component::Prefix(_) | Component::RootDir => {
                Some(Step::Anchor(c.as_os_str().to_os_string()))
            }
            Component::CurDir => None,
            Component::ParentDir => Some(Step::Parent),
            Component::Normal(name) => Some(Step::Name(name.to_os_string())),
        })
        .collect())
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

/// Why and where a path could not be resolved.
#[derive(Debug)]
struct Unresolved {
    error: io::Error,
    /// The existing, link-free directory that was reached.
    at: PathBuf,
}

impl From<Unresolved> for io::Error {
    fn from(failure: Unresolved) -> io::Error {
        failure.error
    }
}

/// Resolve `path`, anchoring it at the absolute path `base` when it is relative.
fn resolve(base: Option<&Path>, path: &Path) -> Result<Resolved, Unresolved> {
    let mut at = PathBuf::new();
    for _ in 0..MAX_ATTEMPTS {
        at.clear();
        match walk(base, path, &mut at) {
            Ok(Some(resolved)) => return Ok(resolved),
            Ok(None) => {}
            Err(error) => return Err(Unresolved { error, at }),
        }
    }
    let error = io::Error::other("the path exists below a directory that does not");
    Err(Unresolved { error, at })
}

/// One attempt at [`resolve`], which leaves the part that exists in `existing`.
/// `None` means that something was found below a component reported as missing.
/// Either another call has just created the directory, and a new attempt succeeds,
/// or the name is one that the filesystem opens but does not list, and the path
/// cannot be judged.
fn walk(base: Option<&Path>, path: &Path, existing: &mut PathBuf) -> io::Result<Option<Resolved>> {
    let mut todo: VecDeque<Step> = VecDeque::new();
    if !path.is_absolute() {
        let base = base
            .filter(|b| b.is_absolute())
            .ok_or_else(|| invalid("there is no directory to resolve a relative path against"))?;
        todo.extend(steps(base)?);
    }
    todo.extend(steps(path)?);

    let mut missing: Vec<OsString> = Vec::new();
    let mut links = 0usize;
    while let Some(step) = todo.pop_front() {
        let name = match step {
            Step::Anchor(anchor) => {
                missing.clear();
                existing.push(anchor);
                continue;
            }
            // `existing` holds no links, so its parent is the real parent.
            Step::Parent => {
                if missing.pop().is_none() {
                    existing.pop();
                }
                continue;
            }
            Step::Name(name) => name,
        };
        if cfg!(windows) && name.to_string_lossy().contains(':') {
            return Err(invalid("alternate data streams are not supported"));
        }
        let mut next = existing.clone();
        next.extend(&missing);
        next.push(&name);
        match std::fs::symlink_metadata(&next) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => missing.push(name),
            Err(e) => return Err(e),
            Ok(_) if !missing.is_empty() => return Ok(None),
            Ok(meta) if meta.is_symlink() => {
                links += 1;
                if links > MAX_LINKS {
                    return Err(io::Error::other("too many levels of symbolic links"));
                }
                for step in steps(&std::fs::read_link(&next)?)?.into_iter().rev() {
                    todo.push_front(step);
                }
            }
            Ok(_) => *existing = next,
        }
    }
    // Gives the on-disk letter case, and one form of prefix on Windows.
    Ok(Some(Resolved {
        existing: existing.canonicalize()?,
        missing,
    }))
}

/// A key that is equal for all names a filesystem may treat as the same: without
/// regard to letter case, Unicode composition and invisible characters. It also
/// equates some names that every filesystem keeps apart, which errs towards
/// protecting too much.
fn fold(name: &str) -> String {
    let nfd = DecomposingNormalizerBorrowed::new_nfd();
    let visible: String = name.chars().filter(|c| !is_ignorable(*c)).collect();
    // Both directions are needed: capital sharp s only maps to `SS` through its
    // lowercase form, and long s only maps to `S` through its uppercase form.
    let folded = nfd.normalize(&visible).to_lowercase().to_uppercase();
    nfd.normalize(&folded).into_owned()
}

/// The `Default_Ignorable_Code_Point` property. HFS+ and case-folding Linux
/// directories skip such characters when they compare names.
fn is_ignorable(c: char) -> bool {
    matches!(c,
        '\u{AD}' | '\u{34F}' | '\u{61C}' | '\u{115F}'..='\u{1160}'
        | '\u{17B4}'..='\u{17B5}' | '\u{180B}'..='\u{180F}' | '\u{200B}'..='\u{200F}'
        | '\u{202A}'..='\u{202E}' | '\u{2060}'..='\u{206F}' | '\u{3164}'
        | '\u{FE00}'..='\u{FE0F}' | '\u{FEFF}' | '\u{FFA0}' | '\u{FFF0}'..='\u{FFF8}'
        | '\u{1BCA0}'..='\u{1BCA3}' | '\u{1D173}'..='\u{1D17A}' | '\u{E0000}'..='\u{E0FFF}')
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    /// A canonical temporary directory, so only links made by a test are links.
    fn tmp() -> (TempDir, PathBuf) {
        let dir = TempDir::new().unwrap();
        let path = dir.path().canonicalize().unwrap();
        (dir, path)
    }

    fn scope(root: &Path, protected: &[&Path]) -> Scope {
        let protected: Vec<PathBuf> = protected.iter().map(|p| p.to_path_buf()).collect();
        Scope::new(Some(root), &protected, None).unwrap()
    }

    fn read(scope: &Scope, path: impl AsRef<Path>) -> Result<PathBuf, String> {
        scope.resolve_read(path.as_ref()).map(|r| r.0)
    }

    #[test]
    fn relative_and_absolute_arguments_resolve_to_the_same_path() {
        let (_d, ws) = tmp();
        std::fs::write(ws.join("a.txt"), "").unwrap();
        let scope = scope(&ws, &[]);
        assert_eq!(read(&scope, "a.txt").unwrap(), ws.join("a.txt"));
        assert_eq!(read(&scope, ws.join("a.txt")).unwrap(), ws.join("a.txt"));
        assert_eq!(read(&scope, ".").unwrap(), ws);
    }

    #[test]
    fn parent_steps_leave_a_missing_component_and_stop_at_the_filesystem_root() {
        let (_d, ws) = tmp();
        let scope = scope(&ws, &[]);
        assert_eq!(read(&scope, "new/../b/c").unwrap(), ws.join("b/c"));
        assert!(read(&scope, "new/../../b").is_err());
        let up = "../".repeat(100);
        let top = resolve(Some(&ws), Path::new(&up)).unwrap().into_path();
        assert_eq!(top.parent(), None);
    }

    #[test]
    fn refusals_name_the_reason() {
        let (_d, base) = tmp();
        let ws = base.join("ws");
        std::fs::create_dir_all(ws.join("keys")).unwrap();
        let scope = scope(&ws, &[&ws.join("keys")]);
        assert!(
            read(&scope, "../x")
                .unwrap_err()
                .contains("outside the workspace root")
        );
        assert!(read(&scope, "keys/x").unwrap_err().contains("reads"));
        let write = scope.resolve_write(Path::new("keys/x")).unwrap_err();
        assert!(write.contains("writes there are not permitted"), "{write}");
    }

    #[test]
    fn refusals_do_not_tell_whether_something_outside_the_root_exists() {
        let (_d, base) = tmp();
        let ws = base.join("ws");
        std::fs::create_dir(&ws).unwrap();
        std::fs::write(base.join("file"), "").unwrap();
        std::fs::write(ws.join("file"), "").unwrap();
        let scope = scope(&ws, &[]);
        let refusal = |path: &Path| {
            let text = read(&scope, path).unwrap_err();
            text.replace(&path.display().to_string(), "PATH")
        };
        let absent = refusal(Path::new("../absent/x"));
        assert!(absent.contains("outside the workspace root"), "{absent}");
        for present in [
            PathBuf::from("../file/x"),
            PathBuf::from("../file/x/y"),
            base.join("file/x"),
        ] {
            assert_eq!(refusal(&present), absent);
        }
        // Inside the root the reason is useful and gives nothing away.
        assert!(refusal(Path::new("file/x")).contains("Cannot resolve"));
    }

    #[test]
    fn a_name_that_only_starts_like_a_protected_one_is_allowed() {
        let (_d, ws) = tmp();
        std::fs::create_dir(ws.join("keys")).unwrap();
        let scope = scope(&ws, &[&ws.join("keys"), &ws.join("later/inner")]);
        for allowed in [
            "keys2",
            "keys.txt",
            "later",
            "later/inner2",
            "x/later/inner",
        ] {
            assert!(read(&scope, allowed).is_ok(), "{allowed}");
        }
        for refused in ["keys", "keys/a", "later/inner", "LATER/inner/a/b"] {
            assert!(read(&scope, refused).is_err(), "{refused}");
        }
    }

    #[test]
    fn a_relative_protected_path_is_anchored_at_the_root_and_the_working_directory() {
        let (_d, base) = tmp();
        let (ws, cwd) = (base.join("ws"), base.join("cwd"));
        std::fs::create_dir_all(ws.join("secrets")).unwrap();
        std::fs::create_dir_all(cwd.join("secrets")).unwrap();
        let protected = [PathBuf::from("secrets")];

        let confined = Scope::new(Some(&ws), &protected, Some(&cwd)).unwrap();
        assert!(read(&confined, "secrets/x").is_err());

        let wide = Scope::new(Some(&base), &protected, Some(&cwd)).unwrap();
        assert!(read(&wide, "cwd/secrets/x").is_err());
        assert!(read(&wide, "secrets/x").is_err());
        assert!(read(&wide, "ws/secrets/x").is_ok());

        let unconfined = Scope::new(None, &protected, Some(&cwd)).unwrap();
        assert!(read(&unconfined, "secrets/x").is_err());
        assert!(read(&unconfined, "other").is_ok());
    }

    #[test]
    fn a_relative_path_without_a_working_directory_is_refused() {
        let (_d, ws) = tmp();
        let error = Scope::new(Some(Path::new("ws")), &[], None).unwrap_err();
        assert!(error.contains("workspace_root"), "{error}");
        let error = Scope::new(Some(&ws), &["keys".into()], None).unwrap_err();
        assert!(error.contains("protected_paths"), "{error}");
        let scope = Scope::new(None, &[], None).unwrap();
        assert!(read(&scope, "a.txt").is_err());
        assert!(read(&scope, ws.join("a.txt")).is_ok());
    }

    #[test]
    fn a_missing_root_can_still_be_written_to() {
        let (_d, base) = tmp();
        let ws = base.join("later/ws");
        let scope = scope(&ws, &[]);
        assert_eq!(read(&scope, "a/b").unwrap(), ws.join("a/b"));
        assert!(read(&scope, "../b").is_err());
    }

    #[test]
    fn fold_equates_names_a_filesystem_may_treat_as_equal() {
        for (a, b) in [
            ("later", "LATER"),
            ("keys", "\u{212A}eys"),
            ("secrets", "\u{17F}ecrets"),
            ("stra\u{DF}e", "STRASSE"),
            ("STRA\u{1E9E}E", "strasse"),
            ("acc\u{E9}nt", "acce\u{301}nt"),
            ("\u{C9}tat", "e\u{301}tat"),
            ("\u{3A3}\u{3A3}", "\u{3C3}\u{3C2}"),
            ("keys", "ke\u{200D}ys\u{FEFF}"),
        ] {
            assert_eq!(fold(a), fold(b), "{a:?} and {b:?}");
        }
        for (a, b) in [("later", "late"), ("keys", "key5"), ("e", "\u{E9}")] {
            assert_ne!(fold(a), fold(b), "{a:?} and {b:?}");
        }
    }

    #[test]
    fn a_missing_protected_path_covers_name_variants_on_every_filesystem() {
        let (_d, ws) = tmp();
        let scope = scope(&ws, &[&ws.join("stra\u{DF}e/\u{E9}")]);
        assert!(read(&scope, "STRASSE/E\u{301}/new.txt").is_err());
        assert!(read(&scope, "STRASSE/other").is_ok());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn a_missing_protected_path_is_not_created_under_a_variant() {
        let (_d, ws) = tmp();
        for (name, variant) in [
            ("keys", "\u{212A}eys"),
            ("secrets", "\u{17F}ecrets"),
            ("acc\u{E9}nt", "ACCE\u{301}NT"),
        ] {
            let scope = scope(&ws, &[&ws.join(name)]);
            if let Ok(path) = scope.resolve_write(Path::new(variant)) {
                std::fs::write(path, "x").unwrap();
            }
            assert!(!ws.join(name).exists(), "{name:?} made as {variant:?}");
        }
    }

    /// `/.vol/<device>` is not listed, but `/.vol/<device>/<inode>` opens.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_path_below_an_unlisted_directory_is_refused() {
        use std::os::unix::fs::MetadataExt;
        let (_d, ws) = tmp();
        std::fs::write(ws.join("key"), "").unwrap();
        let meta = std::fs::metadata(ws.join("key")).unwrap();
        let by_inode = PathBuf::from(format!("/.vol/{}/{}", meta.dev(), meta.ino()));
        if std::fs::metadata(&by_inode).is_err() {
            return;
        }
        let scope = Scope::new(None, &[ws.join("key")], None).unwrap();
        assert!(read(&scope, by_inode).is_err());
    }

    /// Other paths of `path` that `canonicalize` keeps as they are.
    #[cfg(target_os = "macos")]
    fn aliases(path: &Path) -> [PathBuf; 2] {
        ["/System/Volumes/Data", "/.nofollow"].map(|prefix| {
            let alias = PathBuf::from(format!("{prefix}{}", path.display()));
            assert!(alias.exists(), "{}", alias.display());
            alias
        })
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn a_protected_path_is_refused_under_every_path_of_its_directory() {
        let (_d, ws) = tmp();
        std::fs::create_dir_all(ws.join("keys/sub")).unwrap();
        std::fs::write(ws.join("open"), "").unwrap();
        for alias in aliases(&ws) {
            for (configured, used) in [(&ws, &alias), (&alias, &ws)] {
                let protected = [configured.join("keys"), configured.join("later/inner")];
                let scope = Scope::new(None, &protected, None).unwrap();
                for refused in ["keys", "keys/sub/new", "later/inner", "LATER/Inner/a"] {
                    let path = used.join(refused);
                    let error = read(&scope, &path).unwrap_err();
                    assert!(error.contains("not permitted"), "{error}");
                    assert!(scope.resolve_write(&path).is_err());
                }
                for allowed in ["open", "new", "later", "later/inner2"] {
                    assert!(read(&scope, used.join(allowed)).is_ok(), "{allowed}");
                }
            }
        }
    }

    #[test]
    fn a_directory_that_appears_during_the_walk_does_not_cause_a_refusal() {
        let (_d, ws) = tmp();
        let scope = scope(&ws, &[]);
        let below = "a/".repeat(30);
        for round in 0..50 {
            let (hidden, shown) = (ws.join(format!("h{round}")), ws.join(format!("s{round}")));
            std::fs::create_dir_all(hidden.join(&below)).unwrap();
            let target = shown.join(&below);
            std::thread::scope(|threads| {
                let reader = threads.spawn(|| {
                    while !target.exists() {
                        read(&scope, &target).unwrap();
                    }
                });
                std::thread::sleep(std::time::Duration::from_micros(500));
                std::fs::rename(&hidden, &shown).unwrap();
                reader.join().unwrap();
            });
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_protected_path_is_recognised_by_identity_alone() {
        let (_d, ws) = tmp();
        std::fs::create_dir_all(ws.join("keys/sub")).unwrap();
        std::fs::create_dir(ws.join("other")).unwrap();
        let mut scope = Scope::new(None, &[ws.join("keys"), ws.join("later/x")], None).unwrap();
        for protected in &mut scope.protected {
            protected.existing = PathBuf::from("/another/path");
        }
        for refused in ["keys", "keys/sub", "keys/new/a", "later/x", "Later/X/a"] {
            assert!(read(&scope, ws.join(refused)).is_err(), "{refused}");
        }
        for allowed in [".", "other", "other/keys", "later", "later/y", "x"] {
            assert!(read(&scope, ws.join(allowed)).is_ok(), "{allowed}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_hard_link_to_a_protected_file_is_refused() {
        let (_d, ws) = tmp();
        std::fs::write(ws.join("key"), "").unwrap();
        std::fs::hard_link(ws.join("key"), ws.join("same")).unwrap();
        std::fs::write(ws.join("other"), "").unwrap();
        let scope = scope(&ws, &[&ws.join("key")]);
        assert!(read(&scope, "same").is_err());
        assert!(read(&scope, "other").is_ok());
    }

    #[test]
    fn a_protected_directory_removed_after_the_scope_was_built_stays_protected() {
        let (_d, ws) = tmp();
        std::fs::create_dir(ws.join("keys")).unwrap();
        let scope = scope(&ws, &[&ws.join("keys")]);
        std::fs::remove_dir(ws.join("keys")).unwrap();
        assert!(read(&scope, "keys/new").is_err());
    }

    struct Counting<R>(R, usize);
    impl<R: Read> Read for Counting<R> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let n = self.0.read(buf)?;
            self.1 += n;
            Ok(n)
        }
    }

    #[test]
    fn a_file_over_its_limit_is_refused_after_the_first_bytes() {
        let mut file = Counting(&b"%PDF-1.7 and a lot more"[..], 0);
        let limit = |start: &[u8]| if start.starts_with(b"%PDF-") { 20 } else { 99 };
        let error = read_checked(&mut file, 23, limit).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::FileTooLarge);
        assert_eq!(file.1, 16);

        for text in ["%PDF-1.7 and more", "", "short"] {
            let bytes = read_checked(text.as_bytes(), text.len() as u64, limit).unwrap();
            assert_eq!(bytes, text.as_bytes());
        }
    }

    #[test]
    fn the_limited_reader_takes_one_byte_more_than_the_limit() {
        let mut endless = Counting(io::repeat(b'a'), 0);
        let error = read_limited(&mut endless, 100_000).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::FileTooLarge);
        assert_eq!(endless.1, 100_001);

        assert_eq!(read_limited(&b"abc"[..], 3).unwrap(), b"abc");
        assert!(read_limited(&b"abcd"[..], 3).is_err());
        assert!(read_limited(&b""[..], 0).unwrap().is_empty());
    }

    #[test]
    fn only_regular_files_within_the_limit_are_read() {
        let (_d, ws) = tmp();
        std::fs::write(ws.join("a"), "abc").unwrap();
        let scope = scope(&ws, &[]);
        let read = |name: &str, limit| scope.resolve_read(Path::new(name)).unwrap().read(limit);
        assert_eq!(read("a", 3).unwrap(), b"abc");
        assert_eq!(
            read("a", 2).unwrap_err().kind(),
            io::ErrorKind::FileTooLarge
        );
        assert_eq!(
            read(".", 3).unwrap_err().kind(),
            io::ErrorKind::IsADirectory
        );
        assert_eq!(read("b", 3).unwrap_err().kind(), io::ErrorKind::NotFound);
        assert!(!ws.join("b").exists());
    }

    #[test]
    fn overwrite_replaces_the_whole_content_and_creates_parents() {
        let (_d, ws) = tmp();
        let scope = scope(&ws, &[]);
        let file = scope.resolve_write(Path::new("new/dir/a")).unwrap();
        for content in ["a longer text", "short", ""] {
            file.overwrite(content.as_bytes()).unwrap();
            assert_eq!(
                std::fs::read_to_string(ws.join("new/dir/a")).unwrap(),
                content
            );
        }
        let dir = scope.resolve_write(Path::new("new")).unwrap();
        assert_eq!(
            dir.overwrite(b"x").unwrap_err().kind(),
            io::ErrorKind::IsADirectory
        );
    }

    /// What is opened may no longer be what was checked by path.
    #[cfg(unix)]
    #[test]
    fn the_opened_file_is_checked_without_waiting_or_following_a_link() {
        let (_d, ws) = tmp();
        let pipe = ws.join("pipe");
        let made = std::process::Command::new("mkfifo")
            .arg(&pipe)
            .status()
            .unwrap();
        assert!(made.success());
        std::fs::write(ws.join("file"), "kept").unwrap();
        std::os::unix::fs::symlink("file", ws.join("link")).unwrap();
        std::os::unix::fs::symlink("new", ws.join("dangling")).unwrap();

        let (done, results) = std::sync::mpsc::channel();
        let dir = ws.clone();
        std::thread::spawn(move || {
            for name in ["pipe", "link", "dangling", "."] {
                let path = dir.join(name);
                let read = open_regular(&path, OpenOptions::new().read(true));
                let write = open_regular(&path, OpenOptions::new().write(true).create(true));
                done.send((name, read.is_err(), write.is_err())).unwrap();
            }
        });
        for _ in 0..4 {
            let result = results.recv_timeout(std::time::Duration::from_secs(10));
            let (name, read_refused, write_refused) = result.expect("blocked");
            assert!(read_refused && write_refused, "{name}");
        }
        assert_eq!(std::fs::read_to_string(ws.join("file")).unwrap(), "kept");
        assert!(!ws.join("new").exists());
    }

    #[cfg(unix)]
    mod links {
        use super::*;
        use std::os::unix::fs::{PermissionsExt, symlink};

        #[test]
        fn a_parent_step_after_a_link_is_taken_from_the_link_target() {
            let (_d, base) = tmp();
            let ws = base.join("ws");
            std::fs::create_dir_all(ws.join("keys/sub")).unwrap();
            std::fs::create_dir_all(ws.join("real/sub")).unwrap();
            std::fs::create_dir_all(base.join("outside/sub")).unwrap();
            symlink("../outside/sub", ws.join("out")).unwrap();
            symlink("keys/sub", ws.join("in_keys")).unwrap();
            symlink("real/sub", ws.join("ok")).unwrap();
            let scope = scope(&ws, &[&ws.join("keys")]);

            let refused = read(&scope, "out/../new.txt").unwrap_err();
            assert!(!refused.contains("outside/"), "{refused}");
            assert!(read(&scope, "in_keys/../new.txt").is_err());
            assert_eq!(
                read(&scope, "ok/../new.txt").unwrap(),
                ws.join("real/new.txt")
            );
        }

        #[test]
        fn a_dangling_link_is_judged_by_its_target() {
            let (_d, base) = tmp();
            let ws = base.join("ws");
            std::fs::create_dir_all(ws.join("keys")).unwrap();
            symlink(base.join("new"), ws.join("out")).unwrap();
            symlink("keys/new", ws.join("in_keys")).unwrap();
            symlink("missing/../sub/new", ws.join("ok")).unwrap();
            let scope = scope(&ws, &[&ws.join("keys")]);

            assert!(read(&scope, "out").is_err());
            assert!(read(&scope, "out/x").is_err());
            assert!(read(&scope, "in_keys").is_err());
            assert_eq!(read(&scope, "ok/x").unwrap(), ws.join("sub/new/x"));
        }

        #[test]
        fn a_protected_link_protects_its_target() {
            let (_d, ws) = tmp();
            std::fs::create_dir(ws.join("real")).unwrap();
            symlink("real", ws.join("keys")).unwrap();
            symlink("later", ws.join("dangling")).unwrap();
            let scope = scope(&ws, &[&ws.join("keys"), &ws.join("dangling")]);
            for refused in ["keys/x", "real/x", "later", "LATER/x"] {
                assert!(read(&scope, refused).is_err(), "{refused}");
            }
        }

        #[test]
        fn a_link_cycle_is_refused_wherever_it_occurs() {
            let (_d, ws) = tmp();
            symlink("b", ws.join("a")).unwrap();
            symlink("a", ws.join("b")).unwrap();
            let cycle = ws.join("a");

            assert!(read(&scope(&ws, &[]), "a/x").is_err());
            let error = Scope::new(Some(&cycle), &[], None).unwrap_err();
            assert!(error.contains("workspace_root"), "{error}");
            let error = Scope::new(Some(&ws), &[cycle], None).unwrap_err();
            assert!(error.contains("protected_paths"), "{error}");
        }

        #[test]
        fn failures_outside_the_root_are_refused_like_a_missing_path() {
            let (_d, base) = tmp();
            let ws = base.join("ws");
            let locked = base.join("locked");
            std::fs::create_dir(&ws).unwrap();
            std::fs::create_dir(&locked).unwrap();
            std::fs::write(base.join("file"), "").unwrap();
            symlink("cycle", base.join("cycle")).unwrap();
            symlink("../file", ws.join("to_file")).unwrap();
            std::fs::set_permissions(&locked, PermissionsExt::from_mode(0o000)).unwrap();
            let scope = scope(&ws, &[]);
            for path in ["../cycle", "../cycle/x", "../locked/x", "to_file/x"] {
                let expected = format!(
                    "Path '{path}' is outside the workspace root '{}'.",
                    ws.display()
                );
                assert_eq!(read(&scope, path).unwrap_err(), expected);
            }
            std::fs::set_permissions(&locked, PermissionsExt::from_mode(0o755)).unwrap();
        }

        #[test]
        fn a_chain_of_links_resolves_up_to_the_limit() {
            let (_d, ws) = tmp();
            std::fs::write(ws.join("l0"), "").unwrap();
            for i in 1..=MAX_LINKS + 1 {
                symlink(format!("l{}", i - 1), ws.join(format!("l{i}"))).unwrap();
            }
            let scope = scope(&ws, &[]);
            let last = format!("l{MAX_LINKS}");
            assert_eq!(read(&scope, last).unwrap(), ws.join("l0"));
            assert!(read(&scope, format!("l{}", MAX_LINKS + 1)).is_err());
        }

        #[test]
        fn a_root_reached_through_a_link_accepts_both_spellings() {
            let (_d, base) = tmp();
            std::fs::create_dir(base.join("real")).unwrap();
            symlink("real", base.join("ws")).unwrap();
            let scope = scope(&base.join("ws"), &[]);
            for path in [
                PathBuf::from("new/a"),
                base.join("ws/new/a"),
                base.join("real/new/a"),
            ] {
                assert_eq!(read(&scope, path).unwrap(), base.join("real/new/a"));
            }
        }

        #[test]
        fn a_path_through_an_unreadable_directory_is_refused() {
            let (_d, ws) = tmp();
            let locked = ws.join("locked");
            std::fs::create_dir(&locked).unwrap();
            std::fs::set_permissions(&locked, PermissionsExt::from_mode(0o000)).unwrap();
            // Permissions do not restrict a privileged user.
            if std::fs::read_dir(&locked).is_err() {
                assert!(read(&scope(&ws, &[]), "locked/x").is_err());
                assert!(Scope::new(Some(&locked.join("ws")), &[], None).is_err());
                assert!(Scope::new(Some(&ws), &[locked.join("key")], None).is_err());
                // The directory itself can be resolved, so it can be protected.
                assert!(Scope::new(Some(&ws), std::slice::from_ref(&locked), None).is_ok());
            }
            std::fs::set_permissions(&locked, PermissionsExt::from_mode(0o755)).unwrap();
        }
    }
}

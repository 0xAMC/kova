//! Runtime constraints for the built-in tools.
//!
//! [`ToolPolicy`] is the single injection point through which a host application
//! confines tool execution. It carries no notion of *where* its values come
//! from — the host maps its own configuration onto these fields and constructs
//! the policy directly (e.g. `ToolPolicy { workspace_root, ..Default::default() }`).

use std::path::{Component, Path, PathBuf};
use std::time::Duration;

use super::path::{ResolvedPath, Scope};
use super::web_rule::WebRule;
#[cfg(feature = "web-tools")]
use crate::http_client::endpoint;

/// A realistic desktop-browser User-Agent used by the web tools.
///
/// The default `reqwest` agent is rejected by a large share of sites
/// (Cloudflare, news sites, …), the most common reason a fetch "fails on a JS
/// site". Presenting as a normal browser avoids that.
pub const DEFAULT_USER_AGENT: &str = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) \
     AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36";

/// Default cap on bytes downloaded by the web tools before truncation (2 MiB).
pub const DEFAULT_MAX_RESPONSE_BYTES: usize = 2 * 1024 * 1024;
/// Default cap on characters returned by the web tools after extraction.
pub const DEFAULT_MAX_CONTENT_CHARS: usize = 50_000;

/// Runtime constraints applied to the built-in tools.
///
/// These limits apply only to tool execution driven by the model. A host's own
/// first-party code is not routed through this policy.
#[derive(Debug, Clone)]
pub struct ToolPolicy {
    /// If set, file tools may only read/write inside this directory, and `shell`
    /// runs with it as the working directory. `None` leaves filesystem access
    /// unconfined (suitable only for trusted, non-interactive use).
    pub workspace_root: Option<PathBuf>,
    /// Directories the file tools may never touch regardless of approval state.
    /// Use this to fence off the host's own configuration and secrets so the
    /// model cannot, for instance, edit a config file to widen its own approvals.
    /// A relative entry is protected under `workspace_root` and under the current
    /// working directory. The paths do not have to exist yet.
    ///
    /// If an entry or `workspace_root` cannot be resolved for another reason than
    /// that it does not exist, every file tool call is refused.
    pub protected_paths: Vec<PathBuf>,
    /// Wall-clock limit for one `shell` invocation; on expiry the command is
    /// killed along with everything it started.
    pub shell_timeout: Duration,
    /// Let `read_file` return images and PDFs for the model to see (default
    /// false). This sends their content to the provider. Files are limited to
    /// 3.75 MB for an image and 4.5 MB for a PDF.
    pub read_file_media: bool,
    /// Guardrails for the network-facing tools (`fetch_webpage` and anything
    /// built on `fetch_text`).
    pub web: WebPolicy,
}

impl Default for ToolPolicy {
    fn default() -> ToolPolicy {
        ToolPolicy {
            workspace_root: None,
            protected_paths: Vec::new(),
            shell_timeout: Duration::from_secs(120),
            read_file_media: false,
            web: WebPolicy::default(),
        }
    }
}

impl ToolPolicy {
    /// Resolve this policy's own paths, for a tool that checks many paths.
    pub(crate) fn scope(&self) -> Result<Scope, String> {
        Scope::new(
            self.workspace_root.as_deref(),
            &self.protected_paths,
            std::env::current_dir().ok().as_deref(),
        )
    }

    /// Resolve a path argument for reading, or explain why it is refused.
    /// Relative paths are anchored at the workspace root so the model can use
    /// repo-relative paths naturally.
    pub(crate) fn resolve_read(&self, raw: &str) -> Result<ResolvedPath, String> {
        self.scope()?.resolve_read(Path::new(raw))
    }

    /// Like [`Self::resolve_read`], for writing.
    pub(crate) fn resolve_write(&self, raw: &str) -> Result<ResolvedPath, String> {
        self.scope()?.resolve_write(Path::new(raw))
    }
}

/// Output format for `fetch_webpage`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WebFormat {
    Markdown,
    Text,
}

impl WebFormat {
    /// Parse a format string, defaulting to `fallback` for unknown/empty input.
    pub fn parse(s: Option<&str>, fallback: WebFormat) -> WebFormat {
        match s {
            Some("text") => WebFormat::Text,
            Some("markdown") => WebFormat::Markdown,
            _ => fallback,
        }
    }
}

/// Resolved, ready-to-enforce guardrails for the network-facing tools. The URL
/// rules are parsed when they are built, so each request just matches against them.
///
/// Construct from [`WebPolicy::default`] and override the fields you care about;
/// the defaults are safe (HTTPS-only, no private hosts).
#[derive(Debug, Clone)]
pub struct WebPolicy {
    /// Allow reaching addresses that are not public, such as loopback, private
    /// and link-local ones (off by default to block SSRF against cloud metadata
    /// and internal services).
    pub allow_private_hosts: bool,
    /// Reject plain `http://`, requiring `https://`.
    pub https_only: bool,
    /// When non-empty, a URL must match one of these rules to be fetched. See
    /// [`WebRule`] for the syntax.
    pub allowed_urls: Vec<WebRule>,
    /// Deny-by-default egress: require every URL to match `allowed_urls` even
    /// when that list is empty (so an empty allowlist blocks *all* web access).
    /// Off by default (empty `allowed_urls` allows any URL, subject to the
    /// scheme/host checks).
    pub allowlist_only: bool,
    /// A URL matching any of these rules is always rejected (wins over allow).
    pub denied_urls: Vec<WebRule>,
    /// Cap on bytes downloaded before the body is truncated.
    pub max_response_bytes: usize,
    /// Cap on characters returned after extraction.
    pub max_content_chars: usize,
    /// Format used when a `fetch_webpage` call omits the `format` argument.
    pub default_format: WebFormat,
    /// User-Agent header sent by the web tools.
    pub user_agent: String,
}

impl Default for WebPolicy {
    fn default() -> WebPolicy {
        WebPolicy {
            allow_private_hosts: false,
            https_only: true,
            allowed_urls: Vec::new(),
            allowlist_only: false,
            denied_urls: Vec::new(),
            max_response_bytes: DEFAULT_MAX_RESPONSE_BYTES,
            max_content_chars: DEFAULT_MAX_CONTENT_CHARS,
            default_format: WebFormat::Markdown,
            user_agent: DEFAULT_USER_AGENT.to_string(),
        }
    }
}

#[cfg(feature = "web-tools")]
impl WebPolicy {
    /// Enforce [`https_only`](WebPolicy::https_only), or else that the scheme is
    /// http or https.
    pub(crate) fn check_scheme(&self, url: &reqwest::Url) -> Result<(), String> {
        let reason = match url.scheme() {
            "https" => return Ok(()),
            _ if self.https_only => "only https:// URLs are allowed (https_only is enabled)",
            "http" => return Ok(()),
            _ => "only http:// and https:// URLs are allowed",
        };
        Err(format!("Refusing to fetch '{}': {reason}.", endpoint(url)))
    }

    /// Enforce the scheme and allow/deny URL rules against a parsed URL.
    /// Returns a user-facing message on rejection, which leaves out the parts of
    /// the URL that can carry secrets. The private-host check is performed
    /// separately during DNS resolution (see the web module).
    pub(crate) fn check_url(&self, url: &reqwest::Url) -> Result<(), String> {
        self.check_scheme(url)?;
        let target = endpoint(url);
        if let Some(deny) = self.denied_urls.iter().find(|r| r.denies(url)) {
            return Err(format!(
                "Refusing to fetch '{target}': it matches a denied URL pattern ('{deny}')."
            ));
        }
        if (self.allowlist_only || !self.allowed_urls.is_empty())
            && !self.allowed_urls.iter().any(|r| r.allows(url))
        {
            return Err(if self.allowed_urls.is_empty() {
                format!(
                    "Refusing to fetch '{target}': web egress is locked down \
                     (allowlist-only, and the allowlist is empty)."
                )
            } else {
                format!("Refusing to fetch '{target}': it is not in the allowlist.")
            });
        }
        Ok(())
    }
}

/// Lexically normalize `path` to an absolute path, resolving `.` and `..`
/// without touching the filesystem.
///
/// Relative paths are anchored at the current working directory.
///
/// Do not use the result to guard a security boundary. `..` after a symlink is
/// collapsed as text, so the result can name a different file than the one the
/// operating system opens. Use
/// [`resolve_for_containment`](super::resolve_for_containment) for that.
pub fn normalize_path(path: &Path) -> PathBuf {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("/"))
            .join(path)
    };
    let mut out = PathBuf::new();
    for comp in abs.components() {
        match comp {
            Component::ParentDir => {
                out.pop();
            }
            Component::CurDir => {}
            other => out.push(other),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_path_resolves_dots() {
        assert_eq!(
            normalize_path(Path::new("/a/b/../c/./d")),
            PathBuf::from("/a/c/d")
        );
        assert_eq!(normalize_path(Path::new("/a/../../..")), PathBuf::from("/"));
    }

    #[test]
    fn web_format_parse_falls_back() {
        assert_eq!(
            WebFormat::parse(Some("text"), WebFormat::Markdown),
            WebFormat::Text
        );
        assert_eq!(
            WebFormat::parse(Some("bogus"), WebFormat::Text),
            WebFormat::Text
        );
        assert_eq!(
            WebFormat::parse(None, WebFormat::Markdown),
            WebFormat::Markdown
        );
    }

    #[cfg(feature = "web-tools")]
    #[test]
    fn check_url_enforces_https_only() {
        let policy = WebPolicy::default();
        let http = reqwest::Url::parse("http://example.com").unwrap();
        assert!(policy.check_url(&http).is_err());
        let https = reqwest::Url::parse("https://example.com").unwrap();
        assert!(policy.check_url(&https).is_ok());
    }

    #[cfg(feature = "web-tools")]
    #[test]
    fn check_url_denylist_wins_over_allowlist() {
        let policy = WebPolicy {
            allowed_urls: vec!["https://example.com/*".parse().unwrap()],
            denied_urls: vec!["*/secret".parse().unwrap()],
            ..WebPolicy::default()
        };
        assert!(
            policy
                .check_url(&reqwest::Url::parse("https://example.com/ok").unwrap())
                .is_ok()
        );
        assert!(
            policy
                .check_url(&reqwest::Url::parse("https://example.com/secret").unwrap())
                .is_err()
        );
        assert!(
            policy
                .check_url(&reqwest::Url::parse("https://other.com/ok").unwrap())
                .is_err()
        );
    }

    #[cfg(feature = "web-tools")]
    #[test]
    fn allowlist_only_with_empty_list_denies_all() {
        let policy = WebPolicy {
            allowlist_only: true,
            ..WebPolicy::default()
        };
        let err = policy
            .check_url(&reqwest::Url::parse("https://example.com/ok").unwrap())
            .unwrap_err();
        assert!(err.contains("locked down"));

        // With a matching allowlist entry, the same mode permits it.
        let policy = WebPolicy {
            allowlist_only: true,
            allowed_urls: vec!["https://example.com/*".parse().unwrap()],
            ..WebPolicy::default()
        };
        assert!(
            policy
                .check_url(&reqwest::Url::parse("https://example.com/ok").unwrap())
                .is_ok()
        );
    }

    #[cfg(feature = "web-tools")]
    #[test]
    fn check_url_refusals_name_only_the_endpoint() {
        let rules = |rule: &str| vec![rule.parse().unwrap()];
        let open = WebPolicy {
            https_only: false,
            ..WebPolicy::default()
        };
        let cases = [
            ("only https://", WebPolicy::default()),
            (
                "denied URL pattern",
                WebPolicy {
                    denied_urls: rules("example.com"),
                    ..open.clone()
                },
            ),
            (
                "allowlist is empty",
                WebPolicy {
                    allowlist_only: true,
                    ..open.clone()
                },
            ),
            (
                "not in the allowlist",
                WebPolicy {
                    allowed_urls: rules("other.com"),
                    ..open
                },
            ),
        ];
        let url = "http://MARK:MARK@example.com:8080/MARK?key=MARK#MARK";
        let url = reqwest::Url::parse(url).unwrap();
        for (reason, policy) in cases {
            let err = policy.check_url(&url).unwrap_err();
            assert!(err.contains(reason), "{reason}: {err}");
            assert!(err.contains("'http://example.com:8080'"), "{err}");
            assert!(!err.contains("MARK"), "{err}");
        }
    }
}

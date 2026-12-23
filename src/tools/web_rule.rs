//! [`WebRule`]: one entry of the allow and deny lists for web access.

use std::fmt;
use std::str::FromStr;

use percent_encoding::percent_decode_str;
use reqwest::Url;

use crate::error::KovaError;

/// A rule for [`WebPolicy::allowed_urls`](super::WebPolicy::allowed_urls) and
/// [`WebPolicy::denied_urls`](super::WebPolicy::denied_urls), parsed from
/// `[scheme://]host[:port][/path]`.
///
/// | Part | Meaning | If omitted |
/// |---|---|---|
/// | scheme | `http`, `https` or `*` | any |
/// | host | exact, `*.example.com`, or `*` for any host | not allowed |
/// | port | a number or `*` | allow: the default port of the URL's scheme; deny: every port |
/// | path | a prefix of whole segments | any path |
///
/// - `*.example.com` covers every subdomain, but not `example.com` itself. To
///   cover both, use two rules.
/// - `/docs` covers `/docs` and everything below it, but not `/docsx`. `/docs/*`
///   and `/docs/` cover only what is below `/docs/`. Other wildcards in a path
///   are errors. Paths are case-sensitive.
/// - Hosts are compared as a browser would read them: letter case, international
///   names, spellings of an IP address and trailing dots make no difference.
/// - Userinfo and the query of a URL are ignored; in a rule they are errors.
/// - Paths are compared percent-decoded, with repeated slashes as one. If a URL
///   path holds an encoded slash or backslash, a semicolon, or a percent-encoded
///   percent-encoding such as `%252e`, servers disagree on what it names: an allow
///   rule with a path does not match it, and a deny rule with a path does.
/// - A rule path cannot hold any of these, or square brackets, which would look
///   like a wildcard. Write a literal bracket as `%5B` or `%5D`.
///
/// ```
/// use kova_sdk::tools::{WebPolicy, WebRule};
///
/// let web = WebPolicy {
///     allowed_urls: vec!["example.com".parse()?, "*.example.com".parse()?],
///     denied_urls: vec!["example.com/private".parse()?],
///     ..WebPolicy::default()
/// };
/// assert!("*example.com".parse::<WebRule>().is_err());
/// # Ok::<(), kova_sdk::error::KovaError>(())
/// ```
#[derive(Clone)]
pub struct WebRule {
    text: String,
    /// `None` is any scheme.
    scheme: Option<&'static str>,
    host: Host,
    port: Port,
    /// Decoded by [`clear_path`]; `None` is any path.
    path: Option<Vec<u8>>,
}

#[derive(Clone)]
enum Host {
    Any,
    Exact(String),
    /// Any name that ends in a dot and this name.
    Below(String),
}

#[derive(Clone, Copy)]
enum Port {
    Omitted,
    Any,
    Number(u16),
}

impl WebRule {
    /// Whether this rule, in an allow list, covers `url`. Unclear means no.
    pub(crate) fn allows(&self, url: &Url) -> bool {
        self.matches_scheme(url)
            && self.matches_host(url).unwrap_or(false)
            && match self.port {
                // The parser drops a port that is the default of the scheme.
                Port::Omitted => url.port().is_none(),
                port => port.matches(url),
            }
            && self.matches_path(url).unwrap_or(false)
    }

    /// Whether this rule, in a deny list, covers `url`. Unclear means yes.
    pub(crate) fn denies(&self, url: &Url) -> bool {
        self.matches_scheme(url)
            && self.matches_host(url).unwrap_or(true)
            && self.port.matches(url)
            && self.matches_path(url).unwrap_or(true)
    }

    fn matches_scheme(&self, url: &Url) -> bool {
        self.scheme.is_none_or(|scheme| scheme == url.scheme())
    }

    /// `None` if the URL has no usable host.
    fn matches_host(&self, url: &Url) -> Option<bool> {
        let host = canonical_host(url.host_str()?)?;
        Some(match &self.host {
            Host::Any => true,
            Host::Exact(name) => host == *name,
            Host::Below(name) => host
                .strip_suffix(name.as_str())
                .is_some_and(|labels| labels.ends_with('.')),
        })
    }

    /// `None` if it is unclear which path the URL names.
    fn matches_path(&self, url: &Url) -> Option<bool> {
        let Some(prefix) = &self.path else {
            return Some(true);
        };
        let path = clear_path(url.path())?;
        Some(path.strip_prefix(prefix.as_slice()).is_some_and(|rest| {
            rest.is_empty() || prefix.ends_with(b"/") || rest.starts_with(b"/")
        }))
    }
}

impl Port {
    fn matches(self, url: &Url) -> bool {
        match self {
            Port::Omitted | Port::Any => true,
            Port::Number(port) => url.port_or_known_default() == Some(port),
        }
    }
}

impl FromStr for WebRule {
    type Err = KovaError;

    fn from_str(text: &str) -> Result<WebRule, KovaError> {
        parse(text).map_err(|reason| {
            // These parts can carry a password or a key.
            KovaError::Build(if text.contains(['@', '?', '#']) {
                format!("Invalid web rule: {reason}")
            } else {
                format!("Invalid web rule '{text}': {reason}")
            })
        })
    }
}

impl fmt::Display for WebRule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.text)
    }
}

impl fmt::Debug for WebRule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("WebRule").field(&self.text).finish()
    }
}

fn parse(text: &str) -> Result<WebRule, &'static str> {
    if text.contains(|c: char| c.is_whitespace() || c.is_control() || c == '\\') {
        return Err("whitespace, control characters and backslashes are not allowed");
    }
    if text.contains(['?', '#']) {
        return Err("a rule cannot have a query or a fragment");
    }
    let (scheme, rest) = match text.split_once("://") {
        Some((scheme, rest)) if !scheme.contains('/') => (parse_scheme(scheme)?, rest),
        _ => (None, text),
    };
    let (authority, path) = match rest.find('/') {
        Some(slash) => (&rest[..slash], parse_path(&rest[slash..])?),
        None => (rest, None),
    };
    if authority.contains('@') {
        return Err("a rule cannot have a user name or password");
    }
    // The colons inside the brackets of an IPv6 address do not start a port.
    let host_end = authority.rfind(']').map_or(0, |bracket| bracket + 1);
    let (host, port) = match authority[host_end..].find(':') {
        Some(colon) => {
            let (host, port) = authority.split_at(host_end + colon);
            (host, parse_port(&port[1..])?)
        }
        None => (authority, Port::Omitted),
    };
    Ok(WebRule {
        text: text.to_string(),
        scheme,
        host: parse_host(host)?,
        port,
        path,
    })
}

fn parse_scheme(scheme: &str) -> Result<Option<&'static str>, &'static str> {
    match scheme.to_ascii_lowercase().as_str() {
        "*" => Ok(None),
        "http" => Ok(Some("http")),
        "https" => Ok(Some("https")),
        _ => Err("the scheme must be http, https or *"),
    }
}

fn parse_host(host: &str) -> Result<Host, &'static str> {
    const INVALID: &str = "the host must be a name, an IP address, *.name or *";
    if host == "*" {
        return Ok(Host::Any);
    }
    let parent = host.strip_prefix("*.");
    let name = canonical_host(parent.unwrap_or(host)).ok_or(INVALID)?;
    let is_v6 = name.starts_with('[');
    let is_ip = is_v6 || name.parse::<std::net::Ipv4Addr>().is_ok();
    // The URL parser accepts hosts such as "a.com,b.com" or ".a.com". As a deny
    // rule they would silently cover nothing.
    let is_name = name.split('.').all(|label| {
        !label.is_empty()
            && label
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    });
    match parent {
        Some(_) if is_name && !is_ip => Ok(Host::Below(name)),
        None if is_name || is_v6 => Ok(Host::Exact(name)),
        _ => Err(INVALID),
    }
}

fn parse_port(port: &str) -> Result<Port, &'static str> {
    if port == "*" {
        return Ok(Port::Any);
    }
    // `u16::from_str` also accepts a leading plus sign.
    if port.starts_with('+') {
        return Err("the port must be a number or *");
    }
    port.parse()
        .map(Port::Number)
        .map_err(|_| "the port must be a number or *")
}

fn parse_path(path: &str) -> Result<Option<Vec<u8>>, &'static str> {
    let prefix = match path.strip_suffix('*') {
        Some(prefix) if prefix.ends_with('/') => prefix,
        _ => path,
    };
    if prefix.contains('*') {
        return Err("a path can only have a wildcard as its last segment");
    }
    if prefix.contains(['[', ']']) {
        return Err("a path cannot have a character set; write a literal bracket as %5B or %5D");
    }
    let prefix = clear_path(prefix).ok_or(
        "a path cannot have dot segments, encoded separators, semicolons or double encoding",
    )?;
    Ok((prefix != b"/").then_some(prefix))
}

/// The one spelling of a host that rules and URLs are compared in: as the URL
/// parser writes it, without trailing dots.
fn canonical_host(host: &str) -> Option<String> {
    let parse = |host: &str| {
        let url = Url::parse(&format!("http://{host}/")).ok()?;
        url.host_str().map(str::to_string)
    };
    let host = parse(host)?;
    match host.trim_end_matches('.') {
        name if name.len() == host.len() => Some(host),
        // Without its dots a name can turn out to be an IP address.
        name => parse(name),
    }
}

/// `path` percent-decoded, with repeated slashes as one. `None` if a server
/// could read other segments in it than it shows: some decode twice, or remove
/// everything from a semicolon to the end of the segment.
fn clear_path(path: &str) -> Option<Vec<u8>> {
    let lower = path.to_ascii_lowercase();
    if lower.contains("%2f") || lower.contains("%5c") {
        return None;
    }
    let mut decoded: Vec<u8> = percent_decode_str(path).collect();
    if decoded
        .split(|b| *b == b'/')
        .any(|segment| segment == b"." || segment == b"..")
    {
        return None;
    }
    let is_escape = |w: &[u8]| w[0] == b'%' && w[1..].iter().all(u8::is_ascii_hexdigit);
    if decoded.contains(&b';') || decoded.windows(3).any(is_escape) {
        return None;
    }
    decoded.dedup_by(|next, previous| *next == b'/' && *previous == b'/');
    Some(decoded)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn rule(text: &str) -> WebRule {
        text.parse().unwrap_or_else(|e| panic!("{text}: {e}"))
    }

    /// Rows are rule, URL, whether an allow rule matches, whether a deny rule does.
    fn check(rows: &[(&str, &str, bool, bool)]) {
        let mut wrong = Vec::new();
        for &(text, url, allow, deny) in rows {
            let parsed = Url::parse(url).unwrap();
            let got = (rule(text).allows(&parsed), rule(text).denies(&parsed));
            if got != (allow, deny) {
                wrong.push(format!("{text} on {url}: {got:?}"));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    #[test]
    fn host_is_matched_whole() {
        check(&[
            ("example.com", "https://example.com/", true, true),
            ("example.com", "https://a.example.com/", false, false),
            ("example.com", "https://evilexample.com/", false, false),
            ("example.com", "https://example.com.evil.com/", false, false),
            ("example.com", "https://evil.com/example.com", false, false),
            ("example.com", "https://evil.com/?example.com", false, false),
            ("example.com", "https://evil.com/#example.com", false, false),
            ("example.com", "https://example.com@evil.com/", false, false),
            (
                "example.com",
                "https://evil.com\\@example.com/",
                false,
                false,
            ),
            ("*", "https://anything.test/x", true, true),
        ]);
    }

    #[test]
    fn wildcard_covers_subdomains_only() {
        check(&[
            ("*.example.com", "https://a.example.com/", true, true),
            ("*.example.com", "https://b.a.example.com/", true, true),
            ("*.example.com", "https://A.Example.com./", true, true),
            ("*.example.com", "https://example.com/", false, false),
            ("*.example.com", "https://evilexample.com/", false, false),
            (
                "*.example.com",
                "https://a.example.com.evil.com/",
                false,
                false,
            ),
            (
                "*.example.com",
                "https://evil.com/.example.com/",
                false,
                false,
            ),
            (
                "*.example.com",
                "https://evil.com/?q=.example.com/",
                false,
                false,
            ),
            (
                "*.example.com",
                "https://x.example.com@evil.com/",
                false,
                false,
            ),
        ]);
    }

    #[test]
    fn spellings_of_a_host_are_one_host() {
        check(&[
            ("example.com", "https://user:pw@example.com/", true, true),
            ("example.com", "https://EXAMPLE.com/", true, true),
            ("Example.COM.", "https://example.com/", true, true),
            ("example.com", "https://example.com./", true, true),
            ("example.com", "https://example.com../", true, true),
            ("example.com", "https://ex%61mple.com/", true, true),
            ("example.com", "https://example\u{3002}com/", true, true),
            ("b\u{FC}cher.de", "https://xn--bcher-kva.de/", true, true),
            ("xn--bcher-kva.de", "https://B\u{DC}CHER.de/", true, true),
            (
                "*.b\u{FC}cher.de",
                "https://a.xn--bcher-kva.de/",
                true,
                true,
            ),
            // A Cyrillic letter makes another host.
            ("example.com", "https://ex\u{430}mple.com/", false, false),
        ]);
    }

    #[test]
    fn spellings_of_an_address_are_one_address() {
        check(&[
            ("127.0.0.1", "http://2130706433/", true, true),
            ("127.0.0.1", "http://127.1/", true, true),
            ("127.0.0.1", "http://0x7f.0.0.1/", true, true),
            ("127.0.0.1", "http://0177.0.0.1/", true, true),
            ("127.0.0.1", "http://127.0.0.1./", true, true),
            ("127.0.0.1", "http://0x7f.1../", true, true),
            ("0x7f.1", "http://127.0.0.1/", true, true),
            ("127.0.0.1", "http://127.0.0.10/", false, false),
            ("[::1]", "http://[0:0:0:0:0:0:0:1]/", true, true),
            ("[::1]:81", "http://[::1]:81/", true, true),
            ("[::1]", "http://[::2]/", false, false),
        ]);
    }

    #[test]
    fn omitted_scheme_and_port_read_to_the_safe_side() {
        check(&[
            ("example.com", "http://example.com/", true, true),
            ("example.com", "https://example.com:443/", true, true),
            ("example.com", "http://example.com:443/", false, true),
            ("example.com", "https://example.com:8443/", false, true),
            ("example.com:*", "https://example.com:8443/", true, true),
            ("example.com:8443", "https://example.com:8443/", true, true),
            ("example.com:8443", "https://example.com/", false, false),
            ("example.com:443", "https://example.com/", true, true),
            ("example.com:443", "http://example.com/", false, false),
            ("https://example.com", "http://example.com/", false, false),
            ("HTTPS://example.com", "https://example.com/", true, true),
            (
                "https://example.com",
                "https://example.com:8443/",
                false,
                true,
            ),
            ("*://example.com", "http://example.com/", true, true),
        ]);
    }

    #[test]
    fn path_is_a_prefix_of_whole_segments() {
        check(&[
            ("example.com/docs", "https://example.com/docs", true, true),
            ("example.com/docs", "https://example.com/docs/", true, true),
            (
                "example.com/docs",
                "https://example.com/docs/a?q#f",
                true,
                true,
            ),
            (
                "example.com/docs",
                "https://example.com/docsx",
                false,
                false,
            ),
            ("example.com/docs", "https://example.com/Docs", false, false),
            (
                "example.com/docs",
                "https://example.com/a/docs",
                false,
                false,
            ),
            (
                "example.com/docs",
                "https://example.com/?/docs",
                false,
                false,
            ),
            (
                "example.com/docs",
                "https://example.com/docs/../x",
                false,
                false,
            ),
            (
                "example.com/docs/*",
                "https://example.com/docs/a/b",
                true,
                true,
            ),
            (
                "example.com/docs/*",
                "https://example.com/docs/",
                true,
                true,
            ),
            (
                "example.com/docs/*",
                "https://example.com/docs",
                false,
                false,
            ),
            (
                "example.com/docs/*",
                "https://example.com/docsx",
                false,
                false,
            ),
            (
                "example.com/docs/",
                "https://example.com/docs/a",
                true,
                true,
            ),
            ("example.com/docs", "https://other.com/docs", false, false),
            ("*/docs", "https://other.com/docs", true, true),
        ]);
    }

    #[test]
    fn path_spellings_are_compared_decoded() {
        check(&[
            (
                "example.com/secret",
                "https://example.com/%73ecret",
                true,
                true,
            ),
            (
                "example.com/%73ecret",
                "https://example.com/secret",
                true,
                true,
            ),
            (
                "example.com/secret",
                "https://example.com//secret",
                true,
                true,
            ),
            ("example.com/a/b", "https://example.com/a///b/c", true, true),
            ("example.com//a", "https://example.com/a", true, true),
            (
                "example.com/secret",
                "https://example.com/x/%2e%2e/secret",
                true,
                true,
            ),
            (
                "example.com/b\u{FC}",
                "https://example.com/b%C3%BC",
                true,
                true,
            ),
            ("example.com/%ff", "https://example.com/%FF", true, true),
            ("example.com/%ff", "https://example.com/%FE", false, false),
            ("example.com/%2A", "https://example.com/*", true, true),
            ("example.com/%5Ba%5D", "https://example.com/[a]", true, true),
            // A percent sign that starts no escape is only a percent sign.
            (
                "example.com/100%25",
                "https://example.com/100%25/x",
                true,
                true,
            ),
        ]);
    }

    #[test]
    fn unclear_paths_match_deny_rules_only() {
        for path in [
            "/docs/..%2fadmin",
            "/docs/a%2Fb",
            "/docs/a%5cb",
            "/docs/a%5Cb",
            "/other%2fx",
            // Path parameters, which some servers remove.
            "/docs;x",
            "/docs/..;/admin",
            "/docs/a%3Bx",
            "/other;x",
            // Percent-encoding below percent-encoding.
            "/docs/%252e%252e%252fadmin",
            "/%2564ocs",
            "/docs/a%25%32%66b",
        ] {
            let url = format!("https://example.com{path}");
            check(&[
                ("example.com/docs", &url, false, true),
                ("example.com/docs/*", &url, false, true),
                // Without a path to compare, nothing is unclear.
                ("example.com", &url, true, true),
                ("example.com/", &url, true, true),
                ("example.com/*", &url, true, true),
                ("other.com/docs", &url, false, false),
            ]);
        }
    }

    #[test]
    fn invalid_rules_are_build_errors() {
        for text in [
            "",
            "*.",
            "/path",
            "://example.com",
            "http://",
            "https:///example.com",
            "http:example.com",
            "ftp://example.com",
            "ht*://example.com",
            "user@example.com",
            "http://user:pw@example.com",
            "example.com?q=1",
            "example.com/a?q=1",
            "example.com/#a",
            " example.com",
            "example.com\n",
            "example.com/a b",
            "example.com\\a",
            "example.com:",
            "example.com:port",
            "example.com:+80",
            "example.com:99999",
            "example.com:80:80",
            "*example.com",
            "*.*.example.com",
            "a.*.example.com",
            "example.*",
            "example.com*",
            "%2a.example.com",
            "\u{FF0A}.example.com",
            ".example.com",
            "a..example.com",
            "a.com,b.com",
            "(a|b).com",
            "::1",
            "[::1",
            "[::1]x",
            "[*]",
            "1.2.3.999",
            "*.1.2.3.4",
            "*.3.4",
            "*.[::1]",
            "example.com/a*",
            "example.com/*/b",
            "example.com/**",
            "example.com/a/../b",
            "example.com/%2e%2e/b",
            "example.com/a%2fb",
            "example.com/a%5Cb",
            "example.com/[ab]c",
            "example.com/[!a]",
            "example.com/a]",
            "example.com/a;b",
            "example.com/a%252fb",
        ] {
            assert!(
                matches!(text.parse::<WebRule>(), Err(KovaError::Build(_))),
                "accepted {text:?}"
            );
        }
    }

    #[test]
    fn errors_name_the_rule_but_no_userinfo_or_query() {
        let error = |text: &str| text.parse::<WebRule>().unwrap_err().to_string();
        assert!(error("a.*.example.com").contains("'a.*.example.com'"));
        for text in [
            "https://MARK:MARK@example.com",
            "MARK:MARK@example.com",
            "ftp://MARK@example.com",
            "example.com?key=MARK",
            "example.com/#MARK",
        ] {
            assert!(!error(text).contains("MARK"), "{text}: {}", error(text));
        }
    }

    #[test]
    fn shows_the_text_it_was_built_from() {
        let rule = rule("https://*.Example.com:*/docs/*");
        assert_eq!(rule.to_string(), "https://*.Example.com:*/docs/*");
        assert_eq!(
            format!("{rule:?}"),
            "WebRule(\"https://*.Example.com:*/docs/*\")"
        );
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(4096))]

        /// Mixes the rule's host with everything that delimits a host.
        #[test]
        fn allow_rule_never_matches_a_foreign_host(
            rule_text in prop::sample::select(vec![
                "example.com",
                "*.example.com",
                "https://example.com:*",
                "*://*.example.com:*/",
                "example.com:*/docs",
                "*.example.com:*/docs/*",
            ]),
            parts in prop::collection::vec(prop::sample::select(vec![
                "example.com", "EXAMPLE.com", "evil", "evil.com", "docs", ".", "..", "-", "@",
                ":", ":80", "/", "//", "\\", "?", "#", "%2e", "%2f", "%40", "%00", "\t",
                "\u{3002}", "\u{AD}",
            ]), 1..7),
        ) {
            if let Ok(url) = Url::parse(&format!("https://{}", parts.concat())) {
                let host = url.host_str().unwrap().trim_end_matches('.');
                let own = host == "example.com" || host.ends_with(".example.com");
                prop_assert!(own || !rule(rule_text).allows(&url), "{rule_text} on {url}");
            }
        }

        #[test]
        fn parsing_never_panics(text in "\\PC{0,24}|[a-z*.:/@%\\[\\]\\\\0-9]{0,24}") {
            let _ = text.parse::<WebRule>();
        }
    }
}

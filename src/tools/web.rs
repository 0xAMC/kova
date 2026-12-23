//! Network tooling: the `fetch_webpage` tool and the [`fetch_text`] /
//! [`fetch_text_with_headers`] helpers for building other network tools.
//!
//! # SSRF defense
//!
//! The tool and the helpers resolve the target host themselves and reject any
//! hostname that resolves to an address outside the public internet: loopback,
//! private, link-local, multicast and other special-purpose ranges (unless
//! [`WebPolicy::allow_private_hosts`] is set). IPv4 addresses inside mapped and
//! NAT64 IPv6 addresses are judged as IPv4. The HTTP
//! client is then *pinned* to the already-validated IP, so a second DNS lookup
//! cannot be rebound to an internal address between the check and the
//! connection (a DNS rebinding attack). `fetch_webpage` follows redirects
//! manually, re-running every guardrail on each hop; the helpers do not follow
//! redirects.
//!
//! Proxy settings of the environment and the system are ignored: a proxy would
//! resolve the host again and so undo the pinning.
//!
//! Error messages show only the scheme, host and port of a URL, because the other
//! parts can carry secrets and a redirect can choose the URL.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::time::Duration;

use async_trait::async_trait;
use serde_json::{Value, json};

use super::html_guard::{self, Use};
use super::policy::{ToolPolicy, WebFormat, WebPolicy};
use super::{req_str, tool_error, tool_result};
use crate::error::KovaError;
use crate::http_client::{self, endpoint};
use crate::models::ToolResult;
use crate::tool::Tool;
use std::sync::{Arc, LazyLock};
use tokio::sync::Semaphore;

const MAX_REDIRECTS: usize = 5;
const FETCH_TIMEOUT: Duration = Duration::from_secs(20);

// ── fetch_webpage ─────────────────────────────────────────────────────────────

/// Fetches a URL, extracts the main article content, and returns it as Markdown
/// (default) or plain text.
pub struct FetchWebpageTool {
    policy: Arc<ToolPolicy>,
    limits: TimeLimits,
}

impl FetchWebpageTool {
    pub fn new(policy: Arc<ToolPolicy>) -> FetchWebpageTool {
        FetchWebpageTool {
            policy,
            limits: TIME_LIMITS,
        }
    }
}

#[async_trait]
impl Tool for FetchWebpageTool {
    fn name(&self) -> &str {
        "fetch_webpage"
    }
    fn description(&self) -> &str {
        "Fetch an http(s) URL and return its readable content. HTML pages are run \
         through readability extraction (navigation, ads, and boilerplate removed) \
         and returned as Markdown by default, or plain text with format=\"text\". \
         JSON and plain-text responses are returned as-is; non-textual responses \
         are rejected. Set raw=true to convert the full page without readability. \
         Each request and the conversion of the page may take 20 seconds; large \
         responses are truncated."
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "url": { "type": "string", "description": "The http(s) URL to fetch." },
                "format": {
                    "type": "string",
                    "enum": ["markdown", "text"],
                    "description": "Output format. Defaults to markdown (or the configured default)."
                },
                "raw": {
                    "type": "boolean",
                    "description": "Skip readability extraction and convert/strip the whole page. \
                                    Use when extraction drops content you need. Default false."
                }
            },
            "required": ["url"]
        })
    }
    async fn execute(&self, args: Value) -> Result<ToolResult, KovaError> {
        let url = match req_str(&args, "url") {
            Some(u) => u.to_string(),
            None => return Ok(tool_error("Missing required parameter 'url'")),
        };
        let format = WebFormat::parse(req_str(&args, "format"), self.policy.web.default_format);
        let raw = args["raw"].as_bool().unwrap_or(false);

        match fetch_webpage(&url, &self.policy.web, format, raw, self.limits).await {
            Ok(text) => Ok(tool_result(text)),
            Err(msg) => Ok(tool_error(msg)),
        }
    }
}

/// Fetched response body plus the metadata needed to interpret it.
struct FetchedBody {
    bytes: Vec<u8>,
    content_type: Option<String>,
    final_url: reqwest::Url,
}

/// Fetch `url` and render it according to `format`/`raw`, applying every
/// guardrail in `web`.
async fn fetch_webpage(
    url: &str,
    web: &WebPolicy,
    format: WebFormat,
    raw: bool,
    limits: TimeLimits,
) -> Result<String, String> {
    let guard = |hop| async move { check_hop(&hop, web).await };
    let fetched = fetch_body(url, web, guard).await?;
    let rendered = convert(fetched, format, raw, limits).await?;
    Ok(truncate_chars(rendered, web.max_content_chars))
}

/// Longest time to wait for a slot and the conversion of a page. The slowest known
/// page takes 4 s in an optimised build, so this leaves room for a queue and a busy
/// machine. Unoptimised builds can reach the limit on a page made to be slow.
const CONVERT_TIMEOUT: Duration = Duration::from_secs(20);

/// Time limits of the conversion of a page. What a page gives depends on the speed
/// of the machine near them, so tests use longer ones.
#[derive(Clone, Copy)]
struct TimeLimits {
    parse: Duration,
    text: Duration,
    convert: Duration,
}

const TIME_LIMITS: TimeLimits = TimeLimits {
    parse: html_guard::PARSE_TIMEOUT,
    text: html_guard::TEXT_TIMEOUT,
    convert: CONVERT_TIMEOUT,
};

/// Run [`render_body`] off the async threads, at most one per CPU at a time.
async fn convert(
    fetched: FetchedBody,
    format: WebFormat,
    raw: bool,
    limits: TimeLimits,
) -> Result<String, String> {
    static SLOTS: LazyLock<Arc<Semaphore>> = LazyLock::new(|| {
        let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
        Arc::new(Semaphore::new(cpus))
    });
    let page = endpoint(&fetched.final_url);
    let span = tracing::Span::current();
    let work = move || span.in_scope(|| render_body(&fetched, format, raw, limits));
    run_in_slot(&SLOTS, limits.convert, &page, work).await
}

/// Run `work` for `page` on a blocking thread as soon as a slot is free. Work that
/// has begun cannot be stopped: if this gives up or is dropped, the work keeps its
/// slot until it is done.
async fn run_in_slot(
    slots: &Arc<Semaphore>,
    limit: Duration,
    page: &str,
    work: impl FnOnce() -> Result<String, String> + Send + 'static,
) -> Result<String, String> {
    let run = async {
        let slot = slots.clone().acquire_owned().await.ok()?;
        let work = move || {
            let _slot = slot;
            work()
        };
        tokio::task::spawn_blocking(work).await.ok()
    };
    match tokio::time::timeout(limit, run).await {
        Ok(Some(result)) => result,
        Ok(None) => Err(format!("Converting the page from '{page}' failed.")),
        Err(_) => Err(format!(
            "Converting the page from '{page}' took too long. It may be too complex, or \
             other pages may still be in progress."
        )),
    }
}

/// Issue a single guardrailed HTTP GET and return the response body as text.
///
/// This is the building block for higher-level network tools (such as a search
/// tool) that drive a fixed, trusted endpoint and want the raw body rather than
/// readability-extracted content.
///
/// Enforced from `web`:
/// - `https_only`.
/// - `allow_private_hosts`: unless it is set, a host that resolves to a
///   non-public address is refused. The client is pinned to the validated IP to
///   defeat DNS rebinding.
/// - `max_response_bytes`: a longer body is cut there, without an error or a
///   marker.
///
/// `user_agent` is sent, and proxy settings are ignored. The body is decoded with
/// the charset of its `Content-Type`, or else as UTF-8.
///
/// Not enforced:
/// - `allowed_urls`, `denied_urls` and `allowlist_only`: those govern
///   model-supplied fetch targets, whereas this helper is for endpoints the tool
///   author chose.
/// - `max_content_chars`.
/// - The HTTP status: the body of an error or a redirect is returned like any
///   other. Redirects are not followed.
///
/// Errors show only the scheme, host and port of the URL.
pub async fn fetch_text(url: &reqwest::Url, web: &WebPolicy) -> Result<String, String> {
    fetch_text_with_headers(url, web, &[]).await
}

/// Like [`fetch_text`] but attaches caller-supplied request headers.
///
/// Used by tool authors driving an authenticated backend (e.g. a search API
/// that expects a subscription token). Enforces exactly what [`fetch_text`]
/// does; the extra headers are added on top and never appear in errors. Header
/// names/values are trusted (tool-author supplied); invalid ones are skipped
/// rather than aborting the request.
pub async fn fetch_text_with_headers(
    url: &reqwest::Url,
    web: &WebPolicy,
    extra_headers: &[(&str, &str)],
) -> Result<String, String> {
    use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
    web.check_scheme(url)?;
    let addr = resolve_target(url, web.allow_private_hosts).await?;
    let mut headers = HeaderMap::new();
    for (name, value) in extra_headers {
        if let (Ok(n), Ok(v)) = (
            HeaderName::from_bytes(name.as_bytes()),
            HeaderValue::from_str(value),
        ) {
            headers.append(n, v);
        }
    }
    let mut response = send_pinned(url, addr, web, headers).await?;
    let bytes = read_capped(&mut response, url, web.max_response_bytes).await?;
    Ok(decode_text(&bytes, content_type(&response)))
}

/// Every guardrail that applies to a URL `fetch_webpage` is about to request.
/// Returns the address to connect to.
async fn check_hop(url: &reqwest::Url, web: &WebPolicy) -> Result<SocketAddr, String> {
    web.check_url(url)?;
    resolve_target(url, web.allow_private_hosts).await
}

/// Run the manual redirect loop and return the raw body of the final response.
/// `guard` judges the URL of every hop before a request is sent to it; it is
/// [`check_hop`] except in tests.
async fn fetch_body<F>(
    url: &str,
    web: &WebPolicy,
    guard: impl Fn(reqwest::Url) -> F,
) -> Result<FetchedBody, String>
where
    F: Future<Output = Result<SocketAddr, String>>,
{
    let first = reqwest::Url::parse(url).map_err(|e| format!("Invalid URL: {e}"))?;
    let mut current = first.clone();

    for _ in 0..=MAX_REDIRECTS {
        let addr = guard(current.clone()).await?;
        let mut response = send_pinned(&current, addr, web, Default::default()).await?;

        if response.status().is_redirection() {
            let from = endpoint(&current);
            let location = response
                .headers()
                .get(reqwest::header::LOCATION)
                .and_then(|v| v.to_str().ok())
                .ok_or_else(|| format!("Redirect from '{from}' without a Location header"))?;
            current = current
                .join(location)
                .map_err(|e| format!("Invalid redirect target from '{from}': {e}"))?;
            continue;
        }

        return Ok(FetchedBody {
            bytes: read_capped(&mut response, &current, web.max_response_bytes).await?,
            content_type: content_type(&response).map(str::to_string),
            final_url: current,
        });
    }

    Err(format!(
        "Too many redirects fetching '{}'",
        endpoint(&first)
    ))
}

/// Send a GET request for `url` to `addr`, which a guard has validated.
async fn send_pinned(
    url: &reqwest::Url,
    addr: SocketAddr,
    web: &WebPolicy,
    headers: reqwest::header::HeaderMap,
) -> Result<reqwest::Response, String> {
    let target = endpoint(url);
    let host = url
        .host_str()
        .ok_or_else(|| format!("Cannot fetch '{target}'"))?;
    build_pinned_client(host, addr, &web.user_agent)?
        .get(url.clone())
        .headers(headers)
        .send()
        .await
        .map_err(|e| format!("Cannot fetch '{target}': {}", e.without_url()))
}

/// Read the body up to `limit` bytes and drop the rest.
async fn read_capped(
    response: &mut reqwest::Response,
    url: &reqwest::Url,
    limit: usize,
) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    while bytes.len() < limit {
        let chunk = response.chunk().await.map_err(|e| {
            let target = endpoint(url);
            format!("Cannot read response from '{target}': {}", e.without_url())
        })?;
        let Some(chunk) = chunk else { break };
        bytes.extend_from_slice(&chunk[..chunk.len().min(limit - bytes.len())]);
    }
    Ok(bytes)
}

fn content_type(response: &reqwest::Response) -> Option<&str> {
    let value = response.headers().get(reqwest::header::CONTENT_TYPE)?;
    value.to_str().ok()
}

/// Decode a body as `reqwest`'s own `text()` does, which cannot be used on a body
/// that was cut.
fn decode_text(bytes: &[u8], content_type: Option<&str>) -> String {
    let charset = content_type.and_then(|value| {
        value.split(';').skip(1).find_map(|param| {
            let (name, value) = param.split_once('=')?;
            let is_charset = name.trim().eq_ignore_ascii_case("charset");
            is_charset.then(|| value.trim().trim_matches('"'))
        })
    });
    let encoding = charset
        .and_then(|label| encoding_rs::Encoding::for_label(label.as_bytes()))
        .unwrap_or(encoding_rs::UTF_8);
    encoding.decode(bytes).0.into_owned()
}

/// Build an HTTP client pinned to `addr` (so a second DNS lookup cannot be
/// rebound to an internal address) and presenting `user_agent`. A proxy would do
/// that second lookup, so none is used.
fn build_pinned_client(
    host: &str,
    addr: SocketAddr,
    user_agent: &str,
) -> Result<reqwest::Client, String> {
    use reqwest::header::{ACCEPT, ACCEPT_LANGUAGE, HeaderMap, HeaderValue};
    let mut headers = HeaderMap::new();
    headers.insert(
        ACCEPT,
        HeaderValue::from_static("text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"),
    );
    headers.insert(ACCEPT_LANGUAGE, HeaderValue::from_static("en-US,en;q=0.9"));
    http_client::builder()
        .no_proxy()
        .timeout(FETCH_TIMEOUT)
        .user_agent(user_agent)
        .default_headers(headers)
        .resolve(host, addr)
        .build()
        .map_err(|e| format!("Cannot build HTTP client: {e}"))
}

/// Largest JSON body that is indented. Deeply nested JSON grows a hundredfold.
const MAX_INDENTED_JSON: usize = 256 << 10;

/// Interpret a fetched body by content type and render it to text/markdown.
/// All HTML parsing happens here, synchronously, so the `!Send` DOM types from
/// `dom_smoothie`/`htmd` never cross an `.await` in the async fetch path. Runs on a
/// blocking thread, because it can take a while.
fn render_body(
    fetched: &FetchedBody,
    format: WebFormat,
    raw: bool,
    limits: TimeLimits,
) -> Result<String, String> {
    let kind = fetched
        .content_type
        .as_deref()
        .and_then(|ct| ct.split(';').next())
        .map(|s| s.trim().to_ascii_lowercase());

    match kind.as_deref() {
        // HTML — the common case: extract readable content.
        Some("text/html") | Some("application/xhtml+xml") | None => {
            let html = String::from_utf8_lossy(&fetched.bytes);
            render_html(&html, fetched.final_url.as_str(), format, raw, limits).ok_or_else(|| {
                format!(
                    "The page from '{}' is too complex to convert to text.",
                    endpoint(&fetched.final_url)
                )
            })
        }
        // JSON — pretty-print when parseable and not too large, else pass through.
        Some("application/json") | Some("text/json")
            if fetched.bytes.len() <= MAX_INDENTED_JSON =>
        {
            let text = String::from_utf8_lossy(&fetched.bytes);
            Ok(match serde_json::from_str::<Value>(&text) {
                Ok(v) => serde_json::to_string_pretty(&v).unwrap_or_else(|_| text.into_owned()),
                Err(_) => text.into_owned(),
            })
        }
        // Other textual content (plain, markdown, csv, xml, …) — pass through.
        Some(ct)
            if ct.starts_with("text/") || ct == "application/xml" || ct == "application/json" =>
        {
            Ok(String::from_utf8_lossy(&fetched.bytes).into_owned())
        }
        // Anything else is binary; don't dump bytes into the model's context.
        Some(ct) => Err(format!(
            "Response from '{}' has non-textual Content-Type '{ct}' ({} bytes); not returned.",
            endpoint(&fetched.final_url),
            fetched.bytes.len()
        )),
    }
}

/// Minimum extracted body length below which we treat readability as having
/// failed and fall back to whole-page conversion.
const MIN_EXTRACTED_CHARS: usize = 200;

/// Starts the result for a page that is only read as plain text.
const PLAIN_TEXT_NOTE: &str = "[This page is too deeply nested or too complex to extract or format. \
                               Its plain text follows.]";

/// Render an HTML document: readability extraction by default, or whole-page
/// conversion when `raw` is set or extraction yields too little. A document that
/// the libraries cannot be trusted with is read as plain text; `None` if even that
/// takes too long.
fn render_html(
    html: &str,
    url: &str,
    format: WebFormat,
    raw: bool,
    limits: TimeLimits,
) -> Option<String> {
    if !raw && let Some(article) = extract_article(html, url, format, limits) {
        return Some(article);
    }
    if !html_guard::is_convertible(html, Use::Convert, limits.parse) {
        let text = html_guard::plain_text(html, limits.text)?;
        return Some(format!("{PLAIN_TEXT_NOTE}\n\n{text}"));
    }
    Some(match format {
        WebFormat::Markdown => html_to_markdown(html).unwrap_or_else(|_| strip_html(html)),
        WebFormat::Text => strip_html(html),
    })
}

/// Convert HTML to Markdown, dropping non-content tags so whole-page fallbacks
/// don't leak CSS/JS or chrome.
fn html_to_markdown(html: &str) -> std::io::Result<String> {
    htmd::HtmlToMarkdown::builder()
        .skip_tags(vec![
            "script", "style", "head", "nav", "noscript", "iframe", "svg",
        ])
        .build()
        .convert(html)
}

/// Run readability over `html`. Returns `None` (so the caller falls back to
/// whole-page conversion) when extraction fails, produces too little content, or
/// would have to work on a document that is not safe to convert.
fn extract_article(html: &str, url: &str, format: WebFormat, limits: TimeLimits) -> Option<String> {
    use dom_smoothie::{Config, Metadata, Readability};

    if !html_guard::is_convertible(html, Use::Extract { url }, limits.parse) {
        return None;
    }
    let config = Config {
        // The time to read one nested block grows with the square of its depth.
        disable_json_ld: true,
        ..Config::default()
    };
    let mut readability = Readability::new(html, Some(url), Some(config)).ok()?;
    // The author of the article can be a guess from the text of the page. This one
    // comes from a meta tag. The title is given only so that none is searched for.
    let known = Metadata {
        title: "-".to_string(),
        ..Metadata::default()
    };
    let author = readability.get_article_metadata(Some(known)).byline;
    // Without a known author, the extraction would take what looks like one out of
    // the text. This one is never shown.
    if author.is_none()
        && let Some(head) = readability.doc.head()
    {
        let meta = readability.doc.tree.new_element("meta");
        meta.set_attr("name", "author");
        meta.set_attr("content", "-");
        head.append_child(&meta);
    }
    let article = readability.parse().ok()?;

    let body = match format {
        // Extraction rearranges the document, so its result is a new one.
        WebFormat::Markdown
            if html_guard::is_convertible(&article.content, Use::Convert, limits.parse) =>
        {
            htmd::convert(&article.content).ok()?
        }
        WebFormat::Markdown => return None,
        WebFormat::Text => article.text_content.trim().to_string(),
    };
    if body.trim().chars().count() < MIN_EXTRACTED_CHARS {
        return None;
    }

    // Prepend a compact header so the model keeps the title and source URL.
    let mut out = String::new();
    if !article.title.trim().is_empty() {
        match format {
            WebFormat::Markdown => out.push_str(&format!("# {}\n\n", article.title.trim())),
            WebFormat::Text => out.push_str(&format!("{}\n\n", article.title.trim())),
        }
    }
    if let Some(author) = author.as_deref().filter(|a| !a.trim().is_empty()) {
        out.push_str(&format!("By {}\n\n", author.trim()));
    }
    out.push_str(&format!("Source: {url}\n\n"));
    out.push_str(body.trim());
    Some(out)
}

/// Truncate `text` to at most `max_chars` characters, appending a marker.
fn truncate_chars(mut text: String, max_chars: usize) -> String {
    if text.chars().count() > max_chars {
        text = text.chars().take(max_chars).collect();
        text.push_str("\n\n[... content truncated ...]");
    }
    text
}

fn strip_html(html: &str) -> String {
    use scraper::Html;
    let document = Html::parse_document(html);
    let text: String = document
        .root_element()
        .text()
        .collect::<Vec<&str>>()
        .join(" ");
    text.split_whitespace().collect::<Vec<&str>>().join(" ")
}

// ── SSRF guards ───────────────────────────────────────────────────────────────

/// Resolve the host, rejecting non-public addresses unless explicitly allowed.
/// Returns the validated address to connect to.
async fn resolve_target(
    url: &reqwest::Url,
    allow_private_hosts: bool,
) -> Result<SocketAddr, String> {
    let (Some(host), Some(port)) = (url.host_str(), url.port_or_known_default()) else {
        return Err(format!("Cannot fetch '{}'", endpoint(url)));
    };

    let addrs: Vec<SocketAddr> = tokio::net::lookup_host((host, port))
        .await
        .map_err(|e| format!("Cannot resolve host '{host}': {e}"))?
        .collect();
    let first = *addrs
        .first()
        .ok_or_else(|| format!("Host '{host}' did not resolve to any address"))?;

    if !allow_private_hosts && let Some(refused) = addrs.iter().find(|a| !is_public_addr(&a.ip())) {
        return Err(format!(
            "Refusing to fetch '{host}': it resolves to a private/internal address ({}). \
             Set allow_private_hosts for local development.",
            refused.ip()
        ));
    }

    Ok(first)
}

/// IPv4 ranges that are not public, as network and prefix length: the entries of
/// the IANA special-purpose registry that are not globally reachable, the
/// deprecated 6to4 relays (192.88.99.0/24), multicast and the reserved space.
const NON_PUBLIC_V4: [(Ipv4Addr, u32); 15] = [
    (Ipv4Addr::new(0, 0, 0, 0), 8),
    (Ipv4Addr::new(10, 0, 0, 0), 8),
    (Ipv4Addr::new(100, 64, 0, 0), 10),
    (Ipv4Addr::new(127, 0, 0, 0), 8),
    (Ipv4Addr::new(169, 254, 0, 0), 16),
    (Ipv4Addr::new(172, 16, 0, 0), 12),
    (Ipv4Addr::new(192, 0, 0, 0), 24),
    (Ipv4Addr::new(192, 0, 2, 0), 24),
    (Ipv4Addr::new(192, 88, 99, 0), 24),
    (Ipv4Addr::new(192, 168, 0, 0), 16),
    (Ipv4Addr::new(198, 18, 0, 0), 15),
    (Ipv4Addr::new(198, 51, 100, 0), 24),
    (Ipv4Addr::new(203, 0, 113, 0), 24),
    (Ipv4Addr::new(224, 0, 0, 0), 4),
    (Ipv4Addr::new(240, 0, 0, 0), 4),
];

fn is_public_addr(ip: &IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_public_v4(v4),
        IpAddr::V6(v6) => match embedded_v4(v6) {
            Some(v4) => is_public_v4(&v4),
            None => is_public_v6(v6),
        },
    }
}

fn is_public_v4(ip: &Ipv4Addr) -> bool {
    !NON_PUBLIC_V4
        .iter()
        .any(|(network, length)| (ip.to_bits() ^ network.to_bits()) >> (32 - length) == 0)
}

/// The IPv4 address that a mapped (`::ffff:0:0/96`) or NAT64 (`64:ff9b::/96`)
/// address leads to.
fn embedded_v4(ip: &Ipv6Addr) -> Option<Ipv4Addr> {
    match ip.segments() {
        [0, 0, 0, 0, 0, 0xffff, high, low] | [0x64, 0xff9b, 0, 0, 0, 0, high, low] => {
            Some(Ipv4Addr::from_bits(u32::from(high) << 16 | u32::from(low)))
        }
        _ => None,
    }
}

/// Only 2000::/3 is assigned for public use; the rest covers loopback, unique
/// local, link-local, multicast and local NAT64 addresses.
fn is_public_v6(ip: &Ipv6Addr) -> bool {
    match ip.segments() {
        // 2001::/23: Teredo, benchmarking, ORCHID.
        [0x2001, second, ..] if second < 0x200 => false,
        // Documentation.
        [0x2001, 0xdb8, ..] => false,
        [0x3fff, second, ..] if second < 0x1000 => false,
        // 6to4, which embeds an IPv4 address.
        [0x2002, ..] => false,
        [first, ..] => first & 0xe000 == 0x2000,
    }
}

#[cfg(test)]
const NO_HURRY: TimeLimits = TimeLimits {
    parse: html_guard::NO_HURRY,
    text: html_guard::NO_HURRY,
    convert: html_guard::NO_HURRY,
};

#[cfg(test)]
mod deep_pages;

#[cfg(test)]
mod tests {
    use super::*;
    use wiremock::matchers::any;
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn fetched(bytes: &[u8], content_type: Option<&str>) -> FetchedBody {
        FetchedBody {
            bytes: bytes.to_vec(),
            content_type: content_type.map(|s| s.to_string()),
            final_url: reqwest::Url::parse("https://example.com/x").unwrap(),
        }
    }

    #[tokio::test]
    async fn fetch_rejects_non_http_scheme() {
        let web = WebPolicy {
            https_only: false,
            ..WebPolicy::default()
        };
        let err = fetch_webpage(
            "file:///etc/passwd",
            &web,
            WebFormat::Markdown,
            false,
            NO_HURRY,
        )
        .await
        .unwrap_err();
        assert!(err.contains("not allowed") || err.contains("https"));
    }

    #[tokio::test]
    async fn fetch_rejects_loopback_address() {
        let web = WebPolicy {
            https_only: false,
            ..WebPolicy::default()
        };
        let err = fetch_webpage(
            "http://127.0.0.1/",
            &web,
            WebFormat::Markdown,
            false,
            NO_HURRY,
        )
        .await
        .unwrap_err();
        assert!(err.contains("private/internal"));
    }

    #[tokio::test]
    async fn fetch_text_with_headers_keeps_ssrf_guard() {
        // The header-carrying variant must apply the same private-address block
        // as fetch_text — a caller's auth header cannot bypass SSRF protection.
        let web = WebPolicy {
            https_only: false,
            ..WebPolicy::default()
        };
        let url = reqwest::Url::parse("http://127.0.0.1/").unwrap();
        let err = fetch_text_with_headers(&url, &web, &[("X-Token", "secret")])
            .await
            .unwrap_err();
        assert!(err.contains("private/internal"));
    }

    #[tokio::test]
    async fn fetch_rejects_cloud_metadata_address() {
        let web = WebPolicy {
            https_only: false,
            ..WebPolicy::default()
        };
        let err = fetch_webpage(
            "http://169.254.169.254/latest/meta-data/",
            &web,
            WebFormat::Markdown,
            false,
            NO_HURRY,
        )
        .await
        .unwrap_err();
        assert!(err.contains("private/internal"));
    }

    #[tokio::test]
    async fn fetch_rejects_denied_url_before_network() {
        let web = WebPolicy {
            denied_urls: vec!["evil.com".parse().unwrap()],
            ..WebPolicy::default()
        };
        let err = fetch_webpage(
            "https://evil.com/",
            &web,
            WebFormat::Markdown,
            false,
            NO_HURRY,
        )
        .await
        .unwrap_err();
        assert!(err.contains("denied URL pattern"));
    }

    #[test]
    fn non_public_ranges_are_refused_from_first_to_last_address() {
        for (first, last) in [
            ("0.0.0.0", "0.255.255.255"),
            ("10.0.0.0", "10.255.255.255"),
            ("100.64.0.0", "100.127.255.255"),
            ("127.0.0.0", "127.255.255.255"),
            ("169.254.0.0", "169.254.255.255"),
            ("172.16.0.0", "172.31.255.255"),
            ("192.0.0.0", "192.0.0.255"),
            ("192.0.2.0", "192.0.2.255"),
            ("192.88.99.0", "192.88.99.255"),
            ("192.168.0.0", "192.168.255.255"),
            ("198.18.0.0", "198.19.255.255"),
            ("198.51.100.0", "198.51.100.255"),
            ("203.0.113.0", "203.0.113.255"),
            ("224.0.0.0", "239.255.255.255"),
            ("240.0.0.0", "255.255.255.255"),
            // Everything below 2000::/3, with loopback and IPv4-compatible addresses.
            ("::", "::1"),
            ("::8.8.8.8", "::fffe:ffff:ffff"),
            ("::ffff:0:808:808", "64:ff9a:ffff:ffff:ffff:ffff:ffff:ffff"),
            ("64:ff9b:0:0:0:1::", "64:ff9b:0:ffff:ffff:ffff:ffff:ffff"),
            ("64:ff9b:1::", "64:ff9b:1:ffff:ffff:ffff:ffff:ffff"),
            ("64:ff9b:2::", "1fff:ffff:ffff:ffff:ffff:ffff:ffff:ffff"),
            ("2001::", "2001:1ff:ffff:ffff:ffff:ffff:ffff:ffff"),
            ("2001:db8::", "2001:db8:ffff:ffff:ffff:ffff:ffff:ffff"),
            ("2002::", "2002:ffff:ffff:ffff:ffff:ffff:ffff:ffff"),
            ("3fff::", "3fff:fff:ffff:ffff:ffff:ffff:ffff:ffff"),
            // Everything above it: unique local, link-local, multicast.
            ("4000::", "ffff:ffff:ffff:ffff:ffff:ffff:ffff:ffff"),
            ("fc00::", "fdff:ffff:ffff:ffff:ffff:ffff:ffff:ffff"),
            ("fe80::", "febf:ffff:ffff:ffff:ffff:ffff:ffff:ffff"),
            ("ff00::", "ff02::1"),
        ] {
            for ip in [first, last] {
                assert!(!is_public_addr(&ip.parse().unwrap()), "{ip} is not public");
            }
        }
    }

    #[test]
    fn neighbours_of_non_public_ranges_stay_public() {
        for ip in [
            "1.0.0.0",
            "1.1.1.1",
            "8.8.8.8",
            "9.255.255.255",
            "11.0.0.0",
            "100.63.255.255",
            "100.128.0.0",
            "126.255.255.255",
            "128.0.0.0",
            "169.253.255.255",
            "169.255.0.0",
            "172.15.255.255",
            "172.32.0.0",
            "191.255.255.255",
            "192.0.1.0",
            "192.0.1.255",
            "192.0.3.0",
            "192.88.98.255",
            "192.88.100.0",
            "192.167.255.255",
            "192.169.0.0",
            "198.17.255.255",
            "198.20.0.0",
            "198.51.99.255",
            "198.51.101.0",
            "203.0.112.255",
            "203.0.114.0",
            "223.255.255.255",
            "2000::",
            "2000:ffff:ffff:ffff:ffff:ffff:ffff:ffff",
            "2001:200::",
            "2001:db7:ffff:ffff:ffff:ffff:ffff:ffff",
            "2001:db9::",
            "2001:ffff:ffff:ffff:ffff:ffff:ffff:ffff",
            "2003::",
            "2606:4700:4700::1111",
            "3ffe:ffff:ffff:ffff:ffff:ffff:ffff:ffff",
            "3fff:1000::",
            "3fff:ffff:ffff:ffff:ffff:ffff:ffff:ffff",
        ] {
            assert!(is_public_addr(&ip.parse().unwrap()), "{ip} is public");
        }
    }

    #[test]
    fn mapped_and_nat64_addresses_are_judged_by_their_ipv4_address() {
        for prefix in ["::ffff:", "64:ff9b::"] {
            for (v4, public) in [
                ("8.8.8.8", true),
                ("192.169.0.0", true),
                ("127.0.0.1", false),
                ("10.0.0.1", false),
                ("169.254.169.254", false),
                ("198.18.0.1", false),
                ("224.0.0.1", false),
            ] {
                let ip = format!("{prefix}{v4}");
                assert_eq!(is_public_addr(&ip.parse().unwrap()), public, "{ip}");
            }
        }
    }

    fn local_web() -> WebPolicy {
        WebPolicy {
            allow_private_hosts: true,
            https_only: false,
            ..WebPolicy::default()
        }
    }

    async fn answering(response: ResponseTemplate) -> MockServer {
        let server = MockServer::start().await;
        Mock::given(any())
            .respond_with(response)
            .mount(&server)
            .await;
        server
    }

    async fn redirecting_to(location: &str) -> MockServer {
        answering(ResponseTemplate::new(302).insert_header("location", location)).await
    }

    fn closed_port() -> u16 {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.local_addr().unwrap().port()
    }

    /// The address of a server that announces more bytes than it sends.
    async fn breaking_off() -> SocketAddr {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = [0; 4096];
            let _ = socket.read(&mut request).await.unwrap();
            let head = b"HTTP/1.1 200 OK\r\ncontent-length: 100\r\n\r\npart";
            socket.write_all(head).await.unwrap();
        });
        addr
    }

    fn assert_hides_marks(err: &str) {
        // The URL parser turns schemes and hosts into lower case.
        assert!(!err.to_lowercase().contains("mark"), "{err}");
    }

    #[tokio::test]
    async fn fetch_webpage_errors_name_only_the_endpoint() {
        let marked = |host: &str| format!("http://MARK:MARK@{host}/MARK?key=MARK#MARK");
        let closed = format!("127.0.0.1:{}", closed_port());
        let no_location = answering(ResponseTemplate::new(302)).await;
        let binary =
            answering(ResponseTemplate::new(200).set_body_raw(vec![0, 1], "image/png")).await;
        let broken = breaking_off().await.to_string();
        let endless = redirecting_to("/MARK?key=MARK").await;
        let bad_target = redirecting_to("http://MARK:MARK@[/MARK").await;
        let odd_target = redirecting_to("MARK:MARK@example.com").await;
        let dead_target = redirecting_to(&marked(&closed)).await;

        for (url, reason) in [
            (marked("exa mple.com"), "Invalid URL"),
            ("ftp://MARK:MARK@example.com/MARK".to_string(), "ftp://"),
            ("MARK:MARK@example.com".to_string(), "http://"),
            // No IPv6 literal resolves.
            (marked("[::1]:9"), "Cannot resolve"),
            (marked(&closed), closed.as_str()),
            (
                marked(&no_location.address().to_string()),
                "without a Location",
            ),
            (marked(&binary.address().to_string()), "non-textual"),
            (marked(&broken), "Cannot read response"),
            (marked(&endless.address().to_string()), "Too many redirects"),
            (
                marked(&bad_target.address().to_string()),
                "Invalid redirect target",
            ),
            (marked(&odd_target.address().to_string()), "http://"),
            (marked(&dead_target.address().to_string()), closed.as_str()),
        ] {
            let err = fetch_webpage(&url, &local_web(), WebFormat::Markdown, false, NO_HURRY)
                .await
                .unwrap_err();
            assert!(err.contains(reason), "{reason}: {err}");
            assert_hides_marks(&err);
        }

        let strict = WebPolicy {
            allow_private_hosts: false,
            ..local_web()
        };
        let err = fetch_webpage(
            &marked(&closed),
            &strict,
            WebFormat::Markdown,
            false,
            NO_HURRY,
        )
        .await
        .unwrap_err();
        assert!(err.contains("private/internal"), "{err}");
        assert_hides_marks(&err);
    }

    #[tokio::test]
    async fn fetch_text_errors_name_only_the_endpoint() {
        let broken = breaking_off().await;
        for (url, reason) in [
            (
                format!("http://MARK:MARK@{broken}/MARK?key=MARK"),
                "Cannot read response",
            ),
            ("MARK:MARK@example.com".to_string(), "http://"),
            ("ftp://MARK:MARK@example.com/MARK".to_string(), "ftp://"),
        ] {
            let url = reqwest::Url::parse(&url).unwrap();
            let err = fetch_text_with_headers(&url, &local_web(), &[("x-token", "MARK")])
                .await
                .unwrap_err();
            assert!(err.contains(reason), "{reason}: {err}");
            assert_hides_marks(&err);
        }
    }

    #[tokio::test]
    async fn fetch_text_decodes_the_declared_charset() {
        for (content_type, body, expected) in [
            (
                "text/html; charset=ISO-8859-1",
                &b"caf\xe9"[..],
                "caf\u{e9}",
            ),
            (
                "text/html; a=b; Charset=\"latin1\"",
                b"caf\xe9",
                "caf\u{e9}",
            ),
            (
                "text/html; charset=utf-8",
                "caf\u{e9}".as_bytes(),
                "caf\u{e9}",
            ),
            ("text/html", "caf\u{e9}".as_bytes(), "caf\u{e9}"),
            ("text/html; charset=nonsense", b"caf\xe9", "caf\u{fffd}"),
        ] {
            let page = ResponseTemplate::new(200).set_body_raw(body, content_type);
            let server = answering(page).await;
            let url = reqwest::Url::parse(&server.uri()).unwrap();
            let text = fetch_text(&url, &local_web()).await.unwrap();
            assert_eq!(text, expected, "{content_type}");
        }
    }

    #[tokio::test]
    async fn fetch_webpage_cuts_the_body_at_the_limit() {
        let page = ResponseTemplate::new(200).set_body_raw("a".repeat(100_000), "text/plain");
        let server = answering(page).await;
        for limit in [0, 1000] {
            let web = WebPolicy {
                max_response_bytes: limit,
                ..local_web()
            };
            let text = fetch_webpage(&server.uri(), &web, WebFormat::Text, false, NO_HURRY)
                .await
                .unwrap();
            assert_eq!(text.len(), limit);
        }
    }

    #[test]
    fn render_body_handles_json_text_and_binary() {
        let json = render_body(
            &fetched(br#"{"a":1}"#, Some("application/json")),
            WebFormat::Markdown,
            false,
            NO_HURRY,
        )
        .unwrap();
        assert!(json.contains("\"a\": 1"));

        // Indentation can make a body a hundred times longer.
        let body = format!("[{}1]", "1,".repeat(MAX_INDENTED_JSON / 2));
        let json = fetched(body.as_bytes(), Some("application/json"));
        let long = render_body(&json, WebFormat::Markdown, false, NO_HURRY).unwrap();
        assert_eq!(long.len(), body.len());

        let text = render_body(
            &fetched(b"plain text", Some("text/plain")),
            WebFormat::Markdown,
            false,
            NO_HURRY,
        )
        .unwrap();
        assert_eq!(text, "plain text");

        let binary = render_body(
            &fetched(&[0, 1, 2], Some("image/png")),
            WebFormat::Markdown,
            false,
            NO_HURRY,
        );
        assert!(binary.is_err());
    }

    #[test]
    fn render_html_text_mode_has_no_markup() {
        let html = "<html><body><h1>Hi</h1><p>Some text here.</p></body></html>";
        let out = render_html(html, "https://x.com", WebFormat::Text, true, NO_HURRY).unwrap();
        assert!(!out.contains('<'));
        assert!(out.contains("Hi"));
    }

    #[test]
    fn markdown_keeps_link_query_strings_verbatim() {
        let filler = "Readable prose, with commas, to satisfy extraction. ".repeat(10);
        let html = format!(
            "<html><body><article><p>{filler}\
             <a href=\"https://x.com/s?a=1&amp;b=2\">link</a></p></article></body></html>"
        );
        for raw in [true, false] {
            let out =
                render_html(&html, "https://x.com", WebFormat::Markdown, raw, NO_HURRY).unwrap();
            assert!(
                out.contains("[link](https://x.com/s?a=1&b=2)"),
                "raw={raw}: {out}"
            );
        }
    }

    #[test]
    fn truncate_chars_appends_marker() {
        let out = truncate_chars("abcdef".to_string(), 3);
        assert!(out.starts_with("abc"));
        assert!(out.contains("content truncated"));
    }

    /// Fetch `first`, which the guard lets pass, and return the error for the URL
    /// it redirects to.
    async fn error_after_redirect(first: &MockServer, web: &WebPolicy) -> String {
        let first_url = reqwest::Url::parse(&first.uri()).unwrap();
        let guard = |hop| {
            let exempt = hop == first_url;
            async move {
                if exempt {
                    return Ok(*first.address());
                }
                check_hop(&hop, web).await
            }
        };
        let result = fetch_body(first_url.as_str(), web, guard).await;
        assert_eq!(first.received_requests().await.unwrap().len(), 1);
        result.err().expect("the redirect was followed")
    }

    #[tokio::test]
    async fn every_redirect_hop_is_checked_before_a_request() {
        let strict_scheme = WebPolicy {
            https_only: true,
            ..local_web()
        };
        let public_only = WebPolicy {
            allow_private_hosts: false,
            ..local_web()
        };
        let deny = WebPolicy {
            denied_urls: vec!["localhost".parse().unwrap()],
            ..local_web()
        };
        for (web, host, reason) in [
            (strict_scheme, "127.0.0.1", "only https://"),
            (public_only, "127.0.0.1", "private/internal"),
            (deny, "localhost", "denied URL pattern"),
        ] {
            let target = answering(ResponseTemplate::new(200)).await;
            let port = target.address().port();
            let location = format!("http://MARK:MARK@{host}:{port}/MARK?key=MARK");
            let first = redirecting_to(&location).await;
            let err = error_after_redirect(&first, &web).await;
            assert!(err.contains(reason), "{reason}: {err}");
            assert_hides_marks(&err);
            assert_eq!(target.received_requests().await.unwrap().len(), 0);
        }
    }

    #[tokio::test]
    async fn an_allowed_redirect_is_followed() {
        let page = ResponseTemplate::new(200).set_body_raw("the page", "text/plain");
        let target = answering(page).await;
        let first = redirecting_to(&target.uri()).await;
        let text =
            fetch_webpage(&first.uri(), &local_web(), WebFormat::Text, false, NO_HURRY).await;
        assert_eq!(text.unwrap(), "the page");
    }

    const PROXY_CHILD_TARGET: &str = "KOVA_TEST_PROXY_CHILD_TARGET";

    #[tokio::test]
    async fn a_slow_conversion_is_given_up_but_keeps_its_slot() {
        let slots = Arc::new(Semaphore::new(1));
        let (finish, finished) = std::sync::mpsc::channel::<()>();
        let slow = move || {
            finished.recv().ok();
            Ok("late".to_string())
        };
        let limit = Duration::from_millis(50);
        let call = run_in_slot(&slots, limit, "https://example.com", slow);
        let result = tokio::time::timeout(Duration::from_secs(10), call).await;
        let err = result.expect("still waiting").unwrap_err();
        assert!(err.contains("'https://example.com' took too long"), "{err}");
        assert_eq!(slots.available_permits(), 0);

        finish.send(()).unwrap();
        let free = tokio::time::timeout(Duration::from_secs(10), slots.acquire());
        let free = free.await.expect("the slot was not given back");
        assert!(free.is_ok());
    }

    #[tokio::test]
    async fn waiting_for_a_slot_is_limited_too() {
        let slots = Arc::new(Semaphore::new(1));
        let taken = slots.clone().acquire_owned().await.unwrap();
        let limit = Duration::from_millis(50);
        let call = run_in_slot(&slots, limit, "https://example.com", || {
            panic!("started without a slot")
        });
        let result = tokio::time::timeout(Duration::from_secs(10), call).await;
        let err = result.expect("still waiting").unwrap_err();
        assert!(err.contains("'https://example.com' took too long"), "{err}");

        drop(taken);
        let limit = Duration::from_secs(10);
        let next = run_in_slot(&slots, limit, "https://example.com", || Ok("text".into()));
        assert_eq!(next.await.unwrap(), "text");
    }

    #[tokio::test]
    async fn a_panic_during_the_conversion_is_an_error() {
        let slots = Arc::new(Semaphore::new(1));
        let limit = Duration::from_secs(10);
        let call = run_in_slot(&slots, limit, "https://example.com", || panic!("broken"));
        let err = call.await.unwrap_err();
        assert!(err.contains("'https://example.com' failed"), "{err}");
        assert_eq!(slots.available_permits(), 1);
    }

    /// Does nothing unless started by the test below, which sets the proxy
    /// variables for this process only.
    #[tokio::test]
    async fn proxy_child_process() {
        let Ok(target) = std::env::var(PROXY_CHILD_TARGET) else {
            return;
        };
        let text = fetch_webpage(&target, &local_web(), WebFormat::Text, false, NO_HURRY).await;
        assert_eq!(text.unwrap(), "from the origin");
    }

    #[tokio::test]
    async fn no_redirect_hop_uses_a_proxy() {
        let proxy = answering(ResponseTemplate::new(200)).await;
        let page = ResponseTemplate::new(200).set_body_raw("from the origin", "text/plain");
        let target = answering(page).await;
        let first = redirecting_to(&target.uri()).await;

        let mut child = tokio::process::Command::new(std::env::current_exe().unwrap());
        child
            .args(["--exact", "tools::web::tests::proxy_child_process"])
            .env(PROXY_CHILD_TARGET, first.uri())
            .env_remove("NO_PROXY")
            .env_remove("no_proxy")
            .kill_on_drop(true);
        for name in ["HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"] {
            child.env(name, proxy.uri());
        }
        let output = tokio::time::timeout(Duration::from_secs(20), child.output())
            .await
            .expect("child process did not finish")
            .unwrap();

        assert!(output.status.success(), "{output:?}");
        assert_eq!(proxy.received_requests().await.unwrap().len(), 0);
        assert_eq!(target.received_requests().await.unwrap().len(), 1);
    }
}

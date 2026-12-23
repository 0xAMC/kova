//! `fetch_webpage` on pages that are nested far deeper than any real page, or made
//! to keep the HTML libraries busy, and the limits that protect the host from them.
//!
//! A stack overflow ends the whole process and work on a page cannot be stopped, so
//! the pages are fetched in a child process.

use std::process::{Command, Stdio};
use std::sync::{Condvar, Mutex};
use std::thread::ThreadId;
use std::time::Instant;

use super::*;
use tracing::Instrument;
use tracing_subscriber::layer::{Context, Layer, SubscriberExt};
use tracing_subscriber::registry::LookupSpan;
use wiremock::matchers::any;
use wiremock::{Mock, MockServer, ResponseTemplate};

const CHILD: &str = "KOVA_TEST_DEEP_PAGES";
/// Every nest fits this depth together with the elements around it.
const DEEPEST_CONVERTED: usize = 190;
const RESPONSE_LIMIT: usize = 2 << 20;

/// Start tags that open levels, the matching end tags, and how many levels.
const NESTS: [(&str, &str, usize); 12] = [
    ("<div>", "</div>", 1),
    ("<span>", "</span>", 1),
    ("<b>", "</b>", 1),
    ("<code>", "</code>", 1),
    ("<blockquote>", "</blockquote>", 1),
    ("<ul><li>", "</li></ul>", 2),
    ("<ol><li>", "</li></ol>", 2),
    ("<dl><dd>", "</dd></dl>", 2),
    ("<table><tr><td>", "</td></tr></table>", 4),
    ("<table><tr><th>", "</th></tr></table>", 4),
    ("<div><a href=x>", "</a></div>", 2),
    ("<math><mi><b>", "</b></mi></math>", 3),
];

fn page(open: &str, close: &str, times: usize) -> String {
    let prose = "Readable prose, with commas, to satisfy extraction. ".repeat(8);
    format!(
        "<html><body><p>START {prose}</p>{}<p>MIDDLE {prose}</p>{}",
        open.repeat(times),
        close.repeat(times)
    )
}

async fn serving(page: String) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(any())
        .respond_with(ResponseTemplate::new(200).set_body_raw(page, "text/html"))
        .mount(&server)
        .await;
    server
}

fn tool(limits: TimeLimits) -> FetchWebpageTool {
    FetchWebpageTool {
        policy: Arc::new(ToolPolicy {
            web: WebPolicy {
                allow_private_hosts: true,
                https_only: false,
                max_content_chars: usize::MAX,
                max_response_bytes: RESPONSE_LIMIT,
                ..WebPolicy::default()
            },
            ..ToolPolicy::default()
        }),
        limits,
    }
}

async fn fetch(page: String, raw: bool, format: &str) -> (bool, String) {
    let server = serving(page).await;
    let tool = tool(NO_HURRY);
    let args = json!({ "url": server.uri(), "raw": raw, "format": format });
    // On a worker thread, where the stack is smaller than on the main thread.
    let result = tokio::spawn(async move { tool.execute(args).await.unwrap() });
    let result = result.await.unwrap();
    (result.is_error, result.content)
}

async fn check(nest: (&str, &str, usize), depth: usize, raw: bool, format: &str) {
    let (open, close, levels) = nest;
    let started = Instant::now();
    let page = page(open, close, depth / levels);
    let is_whole = page.len() < RESPONSE_LIMIT;
    let (is_error, text) = fetch(page, raw, format).await;
    let case = format!("{open} {depth} raw={raw} {format} {close:?}");
    println!("{case}: {:?}", started.elapsed());

    assert!(!is_error, "{case}: {text}");
    let is_noted = text.starts_with("[This page is too deeply nested");
    assert_eq!(is_noted, depth > DEEPEST_CONVERTED, "{case}: {text}");
    // The extraction may leave out a paragraph.
    if is_noted || raw {
        assert!(text.contains("START Readable prose"), "{case}: {text}");
        assert!(!is_whole || text.contains("MIDDLE Readable"), "{case}");
    }
}

const URL: &str = "https://example.com/a";

fn render(page: &str, format: WebFormat, raw: bool) -> String {
    render_html(page, URL, format, raw, NO_HURRY).unwrap()
}

#[test]
fn pages_nested_deeper_than_200_levels_are_read_as_plain_text() {
    // The document, `html` and `body` are three of the levels.
    for (levels, is_noted) in [(200, false), (201, true)] {
        let page = format!("<html><body>{}text", "<div>".repeat(levels - 3));
        let text = render(&page, WebFormat::Markdown, true);
        assert_eq!(text.starts_with(PLAIN_TEXT_NOTE), is_noted, "{levels}");
    }
}

/// Closing and reopening elements, the parser moves some deeper after it has
/// inserted them.
#[test]
fn a_page_that_gets_too_deep_as_elements_are_moved_is_read_as_plain_text() {
    let page = "<a><font><div><div>".repeat(66);
    let text = render(&page, WebFormat::Markdown, true);
    assert!(text.starts_with(PLAIN_TEXT_NOTE), "{}", &text[..100]);
}

/// The extraction adds elements of its own around what it keeps, so its result can
/// be too deep although the page is not.
#[test]
fn an_extracted_article_that_is_too_deep_is_not_converted() {
    let prose = "Readable prose, with commas, to satisfy extraction. ".repeat(8);
    let mut refused_articles = 0;
    for depth in 180..=200 {
        let page = format!(
            "<html><body><p>{prose}</p><p>{prose}</p>{}<p>{prose}</p><p>{prose}</p>",
            "<span>".repeat(depth)
        );
        let is_accepted = |html: &str, next| html_guard::is_convertible(html, next, NO_HURRY.parse);
        if !is_accepted(&page, Use::Extract { url: URL }) || !is_accepted(&page, Use::Convert) {
            continue;
        }
        let article = dom_smoothie::Readability::new(page.as_str(), Some(URL), None)
            .unwrap()
            .parse()
            .unwrap();
        let is_refused = !is_accepted(&article.content, Use::Convert);
        refused_articles += u32::from(is_refused);

        let text = render(&page, WebFormat::Markdown, false);
        let is_extracted = text.contains(&format!("Source: {URL}"));
        assert_eq!(is_extracted, !is_refused, "{depth}");
    }
    // Otherwise the library has changed and no page here reaches the check.
    assert!(refused_articles > 0);
}

/// Each page is costly for one reason only, so that it is accepted again if that
/// reason is no longer counted. None of them is converted here.
#[test]
fn pages_that_are_costly_in_one_way_only_are_refused() {
    let blockquotes = "<blockquote>".repeat(190);
    let divs = "<div>".repeat(190);
    let names: String = (0..1000).map(|i| format!("a{i} ")).collect();
    for (what, page) in [
        ("comments", "<!---->".repeat(120_000)),
        (
            "content moved out of a table",
            format!("<table>{}", "<br>".repeat(60_000)),
        ),
        (
            "options",
            format!("<select>{}", "<option>a</option>".repeat(20_000)),
        ),
        ("late attributes", format!("<body {names}>").repeat(110)),
        ("pieces of text", "<br a b c>x".repeat(80_000)),
        (
            "pieces of script",
            "<script a b c>x</script>".repeat(80_000),
        ),
        (
            "attributes of many elements",
            "<br a b c d e f g h>".repeat(80_000),
        ),
        (
            "prefixed lines",
            format!("{blockquotes}{}", "<br>".repeat(15_000)),
        ),
        ("equal neighbours", "<b>x</b>".repeat(60_000)),
        ("angle brackets", ">".repeat(700_000)),
        (
            "escapes in an attribute",
            format!("<p title='{}'>", "&amp;".repeat(100_000)),
        ),
        ("repeated attribute bytes", {
            let long = "x".repeat(100_000);
            format!("<p><b title={long}>{}", "<p>x".repeat(350))
        }),
        (
            "attribute deep down",
            format!("{divs}<p title={}>", "x".repeat(1_500_000)),
        ),
    ] {
        let is_accepted = html_guard::is_convertible(&page, Use::Convert, NO_HURRY.parse);
        assert!(!is_accepted, "{what}");
    }

    let long_url = format!("{URL}/{}", "x".repeat(2000));
    let sources = format!("<img srcset='{}'>", "a 1x, ".repeat(20_000));
    let next = Use::Extract { url: &long_url };
    assert!(!html_guard::is_convertible(&sources, next, NO_HURRY.parse));
}

/// Scripts are removed before anything is escaped, so a large one is no reason to
/// give up a page.
#[test]
fn a_large_inline_script_does_not_make_a_page_too_complex() {
    let script = "a && b;".repeat(150_000);
    let page = format!("<p>text</p><script>{script}</script>");
    for next in [Use::Extract { url: URL }, Use::Convert] {
        assert!(html_guard::is_convertible(&page, next, NO_HURRY.parse));
    }
}

#[test]
fn only_json_of_at_most_256_kib_is_indented() {
    for (length, is_indented) in [(256 << 10, true), ((256 << 10) + 1, false)] {
        let body = format!(r#"{{"a":"{}"}}"#, "x".repeat(length - 8));
        assert_eq!(body.len(), length);
        let fetched = FetchedBody {
            bytes: body.into_bytes(),
            content_type: Some("application/json".to_string()),
            final_url: reqwest::Url::parse(URL).unwrap(),
        };
        let text = render_body(&fetched, WebFormat::Markdown, false, NO_HURRY).unwrap();
        assert_eq!(text.contains('\n'), is_indented, "{length}");
    }
}

/// Each limit is set to nothing in turn, so that no result depends on the machine.
#[tokio::test]
async fn the_time_limits_of_the_tool_apply_to_a_fetch() {
    let server = serving("<p>Some words.</p>".repeat(50_000)).await;
    let args = json!({ "url": server.uri(), "raw": true });
    let run = async |limits| tool(limits).execute(args.clone()).await.unwrap();

    let no_parsing = TimeLimits {
        parse: Duration::ZERO,
        ..NO_HURRY
    };
    let result = run(no_parsing).await;
    assert!(result.content.starts_with(PLAIN_TEXT_NOTE));

    let no_text = TimeLimits {
        text: Duration::ZERO,
        ..no_parsing
    };
    let result = run(no_text).await;
    assert!(result.is_error);
    assert!(result.content.contains("too complex to convert to text"));

    let no_conversion = TimeLimits {
        convert: Duration::ZERO,
        ..NO_HURRY
    };
    let result = run(no_conversion).await;
    assert!(result.is_error);
    assert!(result.content.contains("took too long"));

    let usual = FetchWebpageTool::new(Arc::new(ToolPolicy::default())).limits;
    assert_eq!(usual.convert, Duration::from_secs(20));
}

/// Holds every conversion at its start, so that those running can be counted.
struct Gate {
    caller: ThreadId,
    /// How many conversions have started, and whether they may go on.
    state: Arc<(Mutex<(usize, bool)>, Condvar)>,
}

impl<S: tracing::Subscriber + for<'a> LookupSpan<'a>> Layer<S> for Gate {
    fn on_enter(&self, id: &tracing::Id, context: Context<'_, S>) {
        // The span of the call is entered again by the thread that converts.
        let is_call = context.span(id).is_some_and(|span| span.name() == "call");
        if !is_call || std::thread::current().id() == self.caller {
            return;
        }
        let (state, changed) = &*self.state;
        let mut state = state.lock().unwrap();
        state.0 += 1;
        while !state.1 {
            state = changed.wait(state).unwrap();
        }
    }
}

/// Does nothing unless started by the test below. It takes every slot.
#[tokio::test]
async fn slots_child_process() {
    if std::env::var_os(CHILD).is_none() {
        return;
    }
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
    let state = Arc::new((Mutex::new((0, false)), Condvar::new()));
    let gate = Gate {
        caller: std::thread::current().id(),
        state: state.clone(),
    };
    let subscriber = tracing_subscriber::registry().with(gate);
    let _default = tracing::subscriber::set_default(subscriber);

    let server = serving("<p>text</p>".to_string()).await;
    let mut calls = tokio::task::JoinSet::new();
    for _ in 0..cpus + 4 {
        let args = json!({ "url": server.uri() });
        let call = async move { tool(NO_HURRY).execute(args).await.unwrap() };
        calls.spawn(call.instrument(tracing::info_span!("call")));
    }
    let started = || state.0.lock().unwrap().0;
    while started() < cpus {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    // Time for one too many to start. A slow machine can only hide it.
    tokio::time::sleep(Duration::from_millis(500)).await;
    let at_once = started();

    state.0.lock().unwrap().1 = true;
    state.1.notify_all();
    while let Some(result) = calls.join_next().await {
        assert!(!result.unwrap().is_error);
    }
    assert_eq!(at_once, cpus);
    assert_eq!(started(), cpus + 4);
}

#[test]
fn no_more_pages_than_cpus_are_converted_at_a_time() {
    run_child("slots_child_process", Duration::from_secs(120));
}

/// Does nothing unless started by the test below.
#[tokio::test(flavor = "multi_thread")]
async fn deep_pages_child_process() {
    if std::env::var_os(CHILD).is_none() {
        return;
    }
    let mut checks = tokio::task::JoinSet::new();
    for nest in NESTS {
        // Each format of a converted page goes through other code.
        for (raw, format) in [(false, "markdown"), (true, "markdown"), (false, "text")] {
            checks.spawn(check(nest, DEEPEST_CONVERTED, raw, format));
        }
        // Too deep for the extraction and for the conversion. The next steps are the
        // same for every page.
        let (open, _, levels) = nest;
        checks.spawn(check((open, "", levels), 1000, false, "markdown"));
    }
    let (open, _, levels) = NESTS[0];
    let most = RESPONSE_LIMIT / open.len() * levels;
    checks.spawn(check(NESTS[0], most, false, "markdown"));
    while let Some(result) = checks.join_next().await {
        result.unwrap();
    }
}

/// Reading a block means comparing its title with that of the page.
fn page_with_many_metadata_blocks() -> String {
    let title = "word ".repeat(200_000);
    let block = r#"<script type="application/ld+json">{"@context":"http://schema.org",
        "@type":"Article","name":"","headline":"a"}</script>"#;
    let head = format!("<head><title>{title}</title>{}</head>", block.repeat(6000));
    format!("<html>{head}<body>{}", page("", "", 0))
}

/// Does nothing unless started by the test below.
#[tokio::test(flavor = "multi_thread")]
async fn costly_page_child_process() {
    if std::env::var_os(CHILD).is_none() {
        return;
    }
    let (is_error, text) = fetch(page_with_many_metadata_blocks(), false, "markdown").await;
    assert!(!is_error, "{text}");
    assert!(text.starts_with("# word word"), "{}", &text[..200]);
}

/// Looking up a key in this block starts again at every level.
fn page_with_nested_metadata() -> String {
    let block = r#"{"@context":"#.repeat(170_000);
    let head = format!(
        r#"<head><title>Plain title</title>
        <script type="application/ld+json">{block}</script></head>"#
    );
    format!("<html>{head}<body>{}", page("", "", 0))
}

/// Does nothing unless started by the test below.
#[tokio::test(flavor = "multi_thread")]
async fn nested_metadata_child_process() {
    if std::env::var_os(CHILD).is_none() {
        return;
    }
    let (is_error, text) = fetch(page_with_nested_metadata(), false, "markdown").await;
    assert!(!is_error, "{text}");
    assert!(text.starts_with("# Plain title"), "{text}");
    assert!(text.contains("START Readable prose"), "{text}");
}

/// The script becomes the title of the page, which is compared with each heading.
fn page_with_a_script_as_title() -> String {
    let words: String = (0..150_000).map(|i| format!("w{i} ")).collect();
    let headings = "<h2>q!</h2>".repeat(5000);
    let prose = page("", "", 0);
    format!("<title>t</title><h1><script>{words}</script></h1>{prose}{headings}")
}

/// Does nothing unless started by the test below.
#[tokio::test(flavor = "multi_thread")]
async fn script_as_title_child_process() {
    if std::env::var_os(CHILD).is_none() {
        return;
    }
    let (is_error, text) = fetch(page_with_a_script_as_title(), false, "markdown").await;
    assert!(!is_error, "{text}");
    assert!(text.contains("START Readable prose"), "{text}");
}

#[test]
fn deeply_nested_pages_are_read_as_plain_text() {
    // A few seconds of CPU time in all. The limit only ends a run that hangs.
    run_child("deep_pages_child_process", Duration::from_secs(120));
}

#[test]
fn many_metadata_blocks_do_not_keep_the_host_busy() {
    run_child("costly_page_child_process", Duration::from_secs(60));
}

#[test]
fn nested_metadata_does_not_keep_the_host_busy() {
    run_child("nested_metadata_child_process", Duration::from_secs(20));
}

#[test]
fn a_script_as_title_does_not_keep_the_host_busy() {
    run_child("script_as_title_child_process", Duration::from_secs(20));
}

fn run_child(test: &str, timeout: Duration) {
    // The path of a test starts below the name of the crate.
    let (_, module) = module_path!().split_once("::").unwrap();
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", &format!("{module}::{test}"), "--nocapture"])
        .env(CHILD, "1")
        .stdout(Stdio::null())
        .spawn()
        .unwrap();
    let started = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        if started.elapsed() > timeout {
            child.kill().ok();
            child.wait().ok();
            panic!("the child process did not finish");
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    assert!(status.success(), "the child process failed: {status}");
}

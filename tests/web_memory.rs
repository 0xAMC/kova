//! Memory that `fetch_webpage` needs for pages made to fill it.
//!
//! The allocator counts for the whole process, so this file holds a single test.

#![cfg(feature = "web-tools")]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use kova_sdk::tools::{ToolPolicy, WebPolicy, register_all_tools_with_policy};
use serde_json::json;
use wiremock::matchers::any;
use wiremock::{Mock, MockServer, ResponseTemplate};

/// Above the peak of any page known to be accepted, and well below what these
/// pages need without the limits.
const MOST: usize = 150 << 20;

static IN_USE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

struct Counting;

// SAFETY: every call is passed on to the system allocator unchanged.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let in_use = IN_USE.fetch_add(layout.size(), Ordering::SeqCst) + layout.size();
        PEAK.fetch_max(in_use, Ordering::SeqCst);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        IN_USE.fetch_sub(layout.size(), Ordering::SeqCst);
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// How far the memory in use rises while the page is fetched.
async fn peak_of_fetching(body: String, content_type: &str, raw: bool) -> usize {
    let server = MockServer::start().await;
    Mock::given(any())
        .respond_with(ResponseTemplate::new(200).set_body_raw(body, content_type))
        .mount(&server)
        .await;
    let policy = ToolPolicy {
        web: WebPolicy {
            allow_private_hosts: true,
            https_only: false,
            ..WebPolicy::default()
        },
        ..ToolPolicy::default()
    };
    let tool = register_all_tools_with_policy(Arc::new(policy))
        .into_iter()
        .find(|tool| tool.name() == "fetch_webpage")
        .unwrap();
    let before = IN_USE.load(Ordering::SeqCst);
    PEAK.store(before, Ordering::SeqCst);
    tool.execute(json!({ "url": server.uri(), "raw": raw }))
        .await
        .unwrap();
    PEAK.load(Ordering::SeqCst) - before
}

#[tokio::test]
async fn pages_made_to_fill_the_memory_do_not() {
    // The converter copies the open elements, with all their attributes, for each
    // paragraph after `<svg>`.
    let names: String = (0..999).map(|i| format!("a{i} ")).collect();
    let open: String = (0..5).map(|i| format!("<b {names}id={i}>")).collect();
    for paragraphs in [50, 500, 4000] {
        let body = format!("<p>{open}</p><svg><desc>{}", "<p>x</p>".repeat(paragraphs));
        let peak = peak_of_fetching(body, "text/html", true).await;
        assert!(peak < MOST, "{paragraphs} paragraphs: {} MB", peak >> 20);
    }

    // The parser of the check repeats the open elements in each paragraph, so it
    // has to stop long before the end of the page.
    let open: String = (0..190).map(|i| format!("<b a{i}>")).collect();
    let body = format!("<p>{open}{}", "<p>x".repeat(400_000));
    let peak = peak_of_fetching(body, "text/html", true).await;
    assert!(peak < MOST, "repeated by the parser: {} MB", peak >> 20);

    // The libraries keep a message for every parse error, and the extraction copies
    // them with the document. Here every byte is two errors.
    // Not longer, or an unoptimised build runs into the time limit first.
    let body = "\0".repeat(1_000_000);
    let peak = peak_of_fetching(body, "text/html", false).await;
    assert!(peak < MOST, "parse errors: {} MB", peak >> 20);

    // Indented, every number is on a line of its own behind 120 levels of spaces.
    let body = format!(
        "{}{}1{}",
        "[".repeat(120),
        "1,".repeat(900_000),
        "]".repeat(120)
    );
    let peak = peak_of_fetching(body, "application/json", true).await;
    assert!(peak < MOST, "JSON: {} MB", peak >> 20);
}

//! How conversations with and without media appear in provider requests.
#![cfg(all(
    feature = "anthropic",
    feature = "openai",
    feature = "gemini",
    feature = "bedrock",
    feature = "ollama"
))]

#[path = "support/requests.rs"]
mod requests;

use kova_sdk::error::KovaError;
use kova_sdk::media::{Media, MediaPolicy};
use kova_sdk::models::*;
use requests::*;
use serde_json::{Value, json};

/// Covers what the converters treat specially: a failed result, parallel
/// results, input that arrived after them, and blocks some of them skip.
fn text_conversation() -> Vec<ConversationMessage> {
    let result = |id: &str, content: &str, is_error: bool| {
        // Built from JSON as in a stored session.
        let block = json!({
            "type": "tool_result", "tool_use_id": id, "content": content, "is_error": is_error
        });
        message(Role::Tool, vec![serde_json::from_value(block).unwrap()])
    };
    vec![
        message(Role::System, vec![text("Be brief.")]),
        message(Role::User, vec![text("Look at a"), text("and at b")]),
        message(
            Role::Assistant,
            vec![
                ContentBlock::Thinking {
                    thinking: "hm".into(),
                    signature: Some("sig".into()),
                },
                text("Looking."),
                call("a"),
                call("b"),
            ],
        ),
        result("a", "a cat", false),
        result("b", "not found", true),
        message(Role::User, vec![text("and hurry")]),
        message(Role::Assistant, vec![text("A cat.")]),
        message(Role::User, vec![text("")]),
        message(Role::User, vec![text("Thanks")]),
    ]
}

#[tokio::test]
async fn text_requests_are_unchanged() {
    let mut sent = String::new();
    for name in ALL.into_iter().chain(["bedrock-cached"]) {
        let server = recorder().await;
        let provider = provider(name, &server.uri()).await;
        for kind in [Call::Chat, Call::Stream] {
            make(&*provider, kind, &text_conversation())
                .await
                .unwrap_err();
        }
        if name == "anthropic" {
            make(&*provider, Call::Count, &text_conversation())
                .await
                .unwrap_err();
        }
        for body in bodies(&server).await {
            sent.push_str(&format!("{name}\t{body}\n"));
        }
    }
    // Recorded with version 0.12.0.
    assert_eq!(sent, include_str!("fixtures/text_requests.txt"));
}

async fn sent_by_default(name: &str, messages: &[ConversationMessage]) -> Value {
    sent(name, MediaPolicy::default(), messages).await.unwrap()
}

/// The content each provider sends for one user message.
async fn content(name: &str, blocks: Vec<ContentBlock>) -> Value {
    let messages = sent_by_default(name, &[user(blocks)]).await;
    assert_eq!(messages.as_array().unwrap().len(), 1, "{name}: {messages}");
    match name {
        "gemini" => messages[0]["parts"].clone(),
        "ollama" => messages[0].clone(),
        _ => messages[0]["content"].clone(),
    }
}

#[tokio::test]
async fn image_bytes_reach_every_provider_in_order() {
    let expected = [
        json!([
            { "type": "text", "text": "before" },
            { "type": "image", "source":
                { "type": "base64", "media_type": "image/png", "data": PNG_64 } },
            { "type": "text", "text": "after" }
        ]),
        json!([
            { "type": "text", "text": "before" },
            { "type": "image_url", "image_url":
                { "url": format!("data:image/png;base64,{PNG_64}") } },
            { "type": "text", "text": "after" }
        ]),
        json!([
            { "text": "before" },
            { "inlineData": { "mimeType": "image/png", "data": PNG_64 } },
            { "text": "after" }
        ]),
        json!([
            { "text": "before" },
            { "image": { "format": "png", "source": { "bytes": PNG_64 } } },
            { "text": "after" }
        ]),
        json!({ "role": "user", "content": "before\nafter", "images": [PNG_64] }),
    ];
    for (name, expected) in ALL.into_iter().zip(expected) {
        let blocks = vec![text("before"), ContentBlock::Media(image()), text("after")];
        assert_eq!(content(name, blocks).await, expected, "{name}");
    }
}

#[tokio::test]
async fn pdf_bytes_reach_the_providers_that_take_them() {
    for (name, expected) in [
        (
            "anthropic",
            json!({ "type": "document", "source":
                { "type": "base64", "media_type": "application/pdf", "data": PDF_64 } }),
        ),
        (
            "openai",
            json!({ "type": "file", "file": {
                "filename": "document.pdf",
                "file_data": format!("data:application/pdf;base64,{PDF_64}")
            }}),
        ),
        (
            "gemini",
            json!({ "inlineData": { "mimeType": "application/pdf", "data": PDF_64 } }),
        ),
        (
            "bedrock",
            json!({ "document":
                { "format": "pdf", "name": "document-1", "source": { "bytes": PDF_64 } } }),
        ),
    ] {
        let sent = content(name, vec![text("read"), ContentBlock::Media(pdf())]).await;
        assert_eq!(sent[1], expected, "{name}");
    }
}

#[tokio::test]
async fn media_without_text_is_sent() {
    for name in ALL {
        // A blank text block, which some of the APIs refuse, is left out.
        for blocks in [
            vec![ContentBlock::Media(image())],
            vec![text(""), ContentBlock::Media(image())],
            vec![text(" \n"), ContentBlock::Media(image())],
        ] {
            let sent = content(name, blocks).await;
            assert!(sent.to_string().contains(PNG_64), "{name}: {sent}");
            if name == "ollama" {
                assert_eq!(sent["content"], "");
            } else {
                assert_eq!(sent.as_array().unwrap().len(), 1, "{name}: {sent}");
            }
        }
    }
}

#[tokio::test]
async fn bedrock_document_gets_a_name_and_text() {
    let messages = [
        user(vec![ContentBlock::Media(pdf())]),
        message(Role::Assistant, vec![text("ok")]),
        user(vec![ContentBlock::Media(pdf())]),
    ];
    let sent = sent_by_default("bedrock", &messages).await;
    for (message, name) in [(0, "document-1"), (2, "document-2")] {
        let content = &sent[message]["content"];
        assert_eq!(content[0], json!({ "text": "See the attached document." }));
        assert_eq!(content[1]["document"]["name"], name);
    }
}

#[tokio::test]
async fn bedrock_cache_point_never_follows_a_document() {
    let point = json!({ "cachePoint": { "type": "default" } });
    for (blocks, position) in [
        (vec![text("a"), ContentBlock::Media(image())], 2),
        (vec![text("a"), ContentBlock::Media(pdf())], 1),
        (vec![ContentBlock::Media(pdf()), text("a")], 2),
        (
            vec![
                text("a"),
                ContentBlock::Media(pdf()),
                ContentBlock::Media(pdf()),
            ],
            1,
        ),
        (vec![ContentBlock::Media(pdf())], 1),
    ] {
        let sent = content("bedrock-cached", blocks).await;
        let found = sent.as_array().unwrap().iter().position(|b| *b == point);
        assert_eq!(found, Some(position), "{sent}");
    }
}

#[tokio::test]
async fn media_url_is_passed_on_and_never_requested() {
    let target = recorder().await;
    let url = format!("{}/cat?sig=1", target.uri());
    let image = || ContentBlock::Media(Media::image_url(&url).unwrap());
    let pdf = || ContentBlock::Media(Media::pdf_url(&url).unwrap());
    for (name, block, expected) in [
        (
            "anthropic",
            image(),
            json!({ "type": "image", "source": { "type": "url", "url": url } }),
        ),
        (
            "anthropic",
            pdf(),
            json!({ "type": "document", "source": { "type": "url", "url": url } }),
        ),
        (
            "openai",
            image(),
            json!({ "type": "image_url", "image_url": { "url": url } }),
        ),
        ("gemini", image(), json!({ "fileData": { "fileUri": url } })),
        (
            "gemini",
            pdf(),
            json!({ "fileData": { "fileUri": url, "mimeType": "application/pdf" } }),
        ),
    ] {
        assert_eq!(
            content(name, vec![block]).await,
            json!([expected]),
            "{name}"
        );
    }
    assert_eq!(bodies(&target).await, Vec::<String>::new());
}

fn image_url() -> Media {
    Media::image_url("https://host.example/MARKPATH?MARKQUERY").unwrap()
}

fn pdf_url() -> Media {
    Media::pdf_url("https://host.example/MARKPATH?MARKQUERY").unwrap()
}

/// Every kind and source, with the providers that cannot take it.
fn refused() -> [(Media, &'static [&'static str]); 5] {
    [
        (image(), &[]),
        (gif(), &["gemini", "ollama"]),
        (pdf(), &["ollama"]),
        (image_url(), &["bedrock", "ollama"]),
        (pdf_url(), &["openai", "bedrock", "ollama"]),
    ]
}

#[tokio::test]
async fn unusable_user_media_fails_before_any_request() {
    for (media, refusing) in refused() {
        for name in ALL {
            let messages = [user(vec![text("look"), ContentBlock::Media(media.clone())])];
            // `sent` checks that a refusal comes without a request.
            let outcome = sent(name, MediaPolicy::default(), &messages).await;
            if !refusing.contains(&name) {
                outcome.unwrap_or_else(|e| panic!("{name} {media:?}: {e}"));
                continue;
            }
            let err = outcome.expect_err(&format!("{name} took {media:?}"));
            assert!(!err.is_retryable());
            assert!(!err.to_string().contains("MARK"), "{err}");
            let KovaError::UnsupportedMedia {
                provider,
                kind,
                reason,
            } = err
            else {
                panic!("{name} {media:?}: {err}");
            };
            assert_eq!((provider, kind), (name, media.kind()));
            assert!(!reason.is_empty());
        }
    }
}

#[tokio::test]
async fn media_in_system_or_assistant_messages_is_refused() {
    let lenient = MediaPolicy {
        omit_unsupported: true,
        ..Default::default()
    };
    for name in ALL {
        for role in [Role::System, Role::Assistant, Role::Tool] {
            let messages = [message(role.clone(), vec![ContentBlock::Media(image())])];
            let err = sent(name, lenient.clone(), &messages).await.unwrap_err();
            assert!(
                matches!(err, KovaError::UnsupportedMedia { .. }),
                "{name} {role:?}: {err}"
            );
        }
    }
}

#[tokio::test]
async fn omitted_media_becomes_a_note_and_history_keeps_it() {
    let policy = MediaPolicy {
        omit_unsupported: true,
        ..Default::default()
    };
    let history = [user(vec![text("look"), ContentBlock::Media(pdf())])];
    let before = history.clone();
    let sent = sent("ollama", policy, &history).await.unwrap();
    assert_eq!(
        sent,
        json!([{
            "role": "user",
            "content": "look\n[PDF omitted: the API takes images only]"
        }])
    );
    assert_eq!(history, before);
}

#[tokio::test]
async fn policy_excludes_images_or_pdfs() {
    let no_images = MediaPolicy {
        images: false,
        ..Default::default()
    };
    let no_pdfs = MediaPolicy {
        pdfs: false,
        ..Default::default()
    };
    for name in ["anthropic", "openai", "gemini", "bedrock"] {
        for (policy, refused, taken) in [(&no_images, image(), pdf()), (&no_pdfs, pdf(), image())] {
            let kind = refused.kind();
            let messages = [user(vec![ContentBlock::Media(refused)])];
            let err = sent(name, policy.clone(), &messages).await.unwrap_err();
            assert!(
                matches!(&err, KovaError::UnsupportedMedia { kind: k, .. } if *k == kind),
                "{name}: {err}"
            );
            let messages = [user(vec![ContentBlock::Media(taken)])];
            sent(name, policy.clone(), &messages).await.unwrap();
        }
    }
}

#[tokio::test]
async fn model_rejection_is_the_providers_error() {
    for name in ALL {
        let server = recorder().await;
        let provider = provider(name, &server.uri()).await;
        let messages = [user(vec![ContentBlock::Media(image())])];
        let err = make(&*provider, Call::Chat, &messages).await.unwrap_err();
        assert_eq!(err.status_code(), Some(400), "{name}");
        assert!(!err.is_retryable(), "{name}");
    }
}

#[tokio::test]
async fn native_count_includes_media() {
    let server = recorder().await;
    let provider = provider("anthropic", &server.uri()).await;
    let messages = [user(vec![ContentBlock::Media(image())])];
    make(&*provider, Call::Count, &messages).await.unwrap_err();
    let body = bodies(&server).await.remove(0);
    assert!(body.contains(PNG_64), "{body}");
}

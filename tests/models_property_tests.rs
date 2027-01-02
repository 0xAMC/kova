use proptest::prelude::*;
use std::time::Duration;

use kova_sdk::error::KovaError;
use kova_sdk::media::Media;
use kova_sdk::models::*;

fn arb_role() -> impl Strategy<Value = Role> {
    prop_oneof![
        Just(Role::System),
        Just(Role::User),
        Just(Role::Assistant),
        Just(Role::Tool),
    ]
}

fn arb_stop_reason() -> impl Strategy<Value = StopReason> {
    prop_oneof![
        Just(StopReason::EndTurn),
        Just(StopReason::ToolUse),
        Just(StopReason::MaxTokens),
        "[a-z_]{3,15}".prop_map(StopReason::Unknown),
    ]
}

fn arb_media() -> impl Strategy<Value = Media> {
    let start = prop_oneof![
        Just(b"\xFF\xD8\xFF".as_slice()),
        Just(b"\x89PNG\r\n\x1a\n".as_slice()),
        Just(b"GIF89a".as_slice()),
        Just(b"RIFF\0\0\0\0WEBP".as_slice()),
        Just(b"%PDF-".as_slice()),
    ];
    prop_oneof![
        (start, proptest::collection::vec(any::<u8>(), 0..50))
            .prop_map(|(start, rest)| Media::from_bytes([start, &rest].concat()).unwrap()),
        "[a-z]{1,10}\\?[a-z=&%]{0,10}"
            .prop_map(|s| Media::image_url(format!("https://h/{s}")).unwrap()),
        "[a-z]{1,10}".prop_map(|s| Media::pdf_url(format!("http://h/{s}")).unwrap()),
    ]
}

fn arb_content_block() -> impl Strategy<Value = ContentBlock> {
    prop_oneof![
        "[a-zA-Z0-9 .,!?]{0,100}".prop_map(|text| ContentBlock::Text { text }),
        (
            "[a-z0-9_]{1,20}",
            "[a-z_]{1,20}",
            Just(serde_json::json!({"key": "value"})),
        )
            .prop_map(|(id, name, input)| ContentBlock::ToolUse {
                id,
                name,
                input,
                provider_metadata: None
            }),
        arb_media().prop_map(ContentBlock::Media),
        (
            "[a-z0-9_]{1,20}",
            "[a-zA-Z0-9 ]{0,50}",
            any::<bool>(),
            proptest::collection::vec(arb_media(), 0..3),
        )
            .prop_map(
                |(tool_use_id, content, is_error, media)| ContentBlock::ToolResult {
                    tool_use_id,
                    content,
                    is_error,
                    media,
                }
            ),
    ]
}

fn arb_conversation_message() -> impl Strategy<Value = ConversationMessage> {
    (
        arb_role(),
        proptest::collection::vec(arb_content_block(), 1..4),
    )
        .prop_map(|(role, content)| ConversationMessage { role, content })
}

fn arb_usage_stats() -> impl Strategy<Value = UsageStats> {
    (any::<u32>(), any::<u32>()).prop_map(|(input_tokens, output_tokens)| UsageStats {
        input_tokens,
        output_tokens,
        total_tokens: input_tokens.saturating_add(output_tokens),
        thinking_tokens: None,
        cache_read_tokens: None,
        cache_creation_tokens: None,
    })
}

fn arb_model_response() -> impl Strategy<Value = ModelResponse> {
    (
        proptest::collection::vec(arb_content_block(), 1..4),
        arb_stop_reason(),
        proptest::option::of(arb_usage_stats()),
    )
        .prop_map(|(content, stop_reason, usage)| ModelResponse {
            content,
            stop_reason,
            usage,
            thinking: None,
        })
}

fn arb_inference_config() -> impl Strategy<Value = InferenceConfig> {
    (
        proptest::option::of("[a-z0-9-]{1,20}"),
        proptest::option::of(1..4096u32),
        proptest::option::of(0.0f32..2.0f32),
    )
        .prop_map(|(model, max_tokens, temperature)| InferenceConfig {
            model,
            max_tokens,
            temperature,
            ..Default::default()
        })
}

fn arb_tool_definition() -> impl Strategy<Value = ToolDefinition> {
    ("[a-z_]{1,20}", "[a-zA-Z0-9 ]{0,50}").prop_map(|(name, description)| ToolDefinition {
        name,
        description,
        parameters: serde_json::json!({"type": "object"}),
    })
}

fn arb_stream_event() -> impl Strategy<Value = StreamEvent> {
    prop_oneof![
        "[a-zA-Z0-9 ]{0,50}".prop_map(|text| StreamEvent::ContentDelta { text }),
        (
            "[a-z0-9_]{1,20}",
            proptest::option::of("[a-z_]{1,20}"),
            proptest::option::of("[a-zA-Z0-9 {}]{0,30}"),
        )
            .prop_map(|(id, name, input_delta)| StreamEvent::ToolUseDelta {
                id,
                name,
                input_delta,
                provider_metadata: None,
                index: None,
            }),
        arb_stop_reason().prop_map(|stop_reason| StreamEvent::StopEvent { stop_reason }),
        "[a-zA-Z0-9 ]{0,50}".prop_map(|message| StreamEvent::Error { message }),
    ]
}

fn arb_tool_result() -> impl Strategy<Value = ToolResult> {
    ("[a-zA-Z0-9 ]{0,50}", any::<bool>()).prop_map(|(content, is_error)| ToolResult {
        content,
        is_error,
        ..Default::default()
    })
}

fn arb_model_info() -> impl Strategy<Value = ModelInfo> {
    (
        "[a-z0-9-]{1,20}",
        Just("model".to_string()),
        any::<u64>(),
        "[a-z0-9-]{1,20}",
    )
        .prop_map(|(id, object, created, owned_by)| ModelInfo {
            id,
            object,
            created,
            owned_by,
        })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(100))]

    #[test]
    fn prop_serde_roundtrip_conversation_message(msg in arb_conversation_message()) {
        let json = serde_json::to_string(&msg).unwrap();
        let decoded: ConversationMessage = serde_json::from_str(&json).unwrap();
        prop_assert_eq!(&msg, &decoded);
    }

    #[test]
    fn prop_serde_roundtrip_model_response(resp in arb_model_response()) {
        let json = serde_json::to_string(&resp).unwrap();
        let decoded: ModelResponse = serde_json::from_str(&json).unwrap();
        prop_assert_eq!(&resp, &decoded);
    }

    #[test]
    fn prop_serde_roundtrip_tool_result(tr in arb_tool_result()) {
        let json = serde_json::to_string(&tr).unwrap();
        let decoded: ToolResult = serde_json::from_str(&json).unwrap();
        prop_assert_eq!(&tr, &decoded);
    }

    #[test]
    fn prop_serde_roundtrip_tool_definition(td in arb_tool_definition()) {
        let json = serde_json::to_string(&td).unwrap();
        let decoded: ToolDefinition = serde_json::from_str(&json).unwrap();
        prop_assert_eq!(&td, &decoded);
    }

    #[test]
    fn prop_serde_roundtrip_inference_config(cfg in arb_inference_config()) {
        let json = serde_json::to_string(&cfg).unwrap();
        let decoded: InferenceConfig = serde_json::from_str(&json).unwrap();
        prop_assert_eq!(&cfg, &decoded);
    }

    #[test]
    fn prop_serde_roundtrip_stream_event(evt in arb_stream_event()) {
        let json = serde_json::to_string(&evt).unwrap();
        let decoded: StreamEvent = serde_json::from_str(&json).unwrap();
        prop_assert_eq!(&evt, &decoded);
    }

    #[test]
    fn prop_serde_roundtrip_model_info(info in arb_model_info()) {
        let json = serde_json::to_string(&info).unwrap();
        let decoded: ModelInfo = serde_json::from_str(&json).unwrap();
        prop_assert_eq!(&info, &decoded);
    }
}

#[test]
fn prop_error_display_non_empty() {
    let variants: Vec<KovaError> = vec![
        KovaError::provider_http(500, None, "test"),
        KovaError::provider_invalid("test"),
        KovaError::Connection("timeout".into()),
        KovaError::ToolExecution {
            tool_name: "calc".into(),
            message: "failed".into(),
        },
        KovaError::ToolNotFound("missing".into()),
        KovaError::Mcp("connection refused".into()),
        KovaError::Build("missing provider".into()),
        KovaError::Stream("eof".into()),
        KovaError::MaxIterations(10),
        KovaError::Timeout(Duration::from_secs(30)),
    ];

    for err in &variants {
        let display = err.to_string();
        assert!(
            !display.is_empty(),
            "KovaError variant {:?} produced empty Display string",
            err
        );
    }
}

/// Sessions stored by 0.12, whose blocks had no `media`.
#[test]
fn sessions_from_0_12_load() {
    let stored = serde_json::json!([
        { "role": "user", "content": [{ "type": "text", "text": "hi" }] },
        { "role": "assistant", "content": [
            { "type": "thinking", "thinking": "hm", "signature": "sig" },
            { "type": "tool_use", "id": "a", "name": "look", "input": {} }
        ]},
        { "role": "tool", "content": [
            { "type": "tool_result", "tool_use_id": "a", "content": "a cat", "is_error": false }
        ]}
    ]);
    let messages: Vec<ConversationMessage> = serde_json::from_value(stored.clone()).unwrap();
    assert!(matches!(
        &messages[2].content[0],
        ContentBlock::ToolResult { content, media, .. } if content == "a cat" && media.is_empty()
    ));
    // Without media they are also written as before, so 0.12 can read them.
    assert_eq!(serde_json::to_value(&messages).unwrap(), stored);
}

#[test]
fn text_results_serialize_as_before() {
    let result = ToolResult {
        content: "ok".into(),
        ..Default::default()
    };
    assert_eq!(
        serde_json::to_string(&result).unwrap(),
        r#"{"content":"ok","is_error":false}"#
    );
}

#[test]
fn media_has_a_stable_stored_form() {
    let message = ConversationMessage {
        role: Role::User,
        content: vec![
            ContentBlock::Media(Media::from_bytes(b"GIF89a".as_slice()).unwrap()),
            ContentBlock::Media(Media::pdf_url("https://h/a").unwrap()),
        ],
    };
    let stored = serde_json::json!({ "role": "user", "content": [
        { "type": "media", "media_type": "image/gif", "data": "R0lGODlh" },
        { "type": "media", "kind": "pdf", "url": "https://h/a" }
    ]});
    assert_eq!(serde_json::to_value(&message).unwrap(), stored);
    assert_eq!(
        serde_json::from_value::<ConversationMessage>(stored).unwrap(),
        message
    );
}

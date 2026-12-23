//! The types that had no Debug output get a redacted one.

fn assert_hidden(label: &str, output: &str, markers: &[&str]) {
    let leaked: Vec<_> = markers.iter().filter(|m| output.contains(**m)).collect();
    assert!(leaked.is_empty(), "{label} shows {leaked:?} in:\n{output}");
}

const URL: &str = "https://MARKUSER:MARKPASS@host.example/base?sig=MARKQUERY";

#[cfg(feature = "bedrock")]
#[test]
fn bedrock_config_debug() {
    use kova_sdk::provider::bedrock::BedrockProviderConfig;
    let config = BedrockProviderConfig::new("us-east-1", "visible-model")
        .with_credentials("MARKACCESS", "MARKSECRET", Some("MARKSESSION".into()))
        .with_endpoint_url(URL)
        .with_additional_model_request_fields(serde_json::json!({ "x": "MARKFIELD" }));
    let out = format!("{config:?} {config:#?}");
    assert!(out.contains("visible-model"), "{out}");
    assert_hidden(
        "BedrockProviderConfig",
        &out,
        &[
            "MARKACCESS",
            "MARKSECRET",
            "MARKSESSION",
            "MARKUSER",
            "MARKPASS",
            "MARKQUERY",
            "MARKFIELD",
        ],
    );
}

#[cfg(all(feature = "openai", feature = "ollama"))]
#[test]
fn embedding_providers_debug() {
    use kova_sdk::embedding::ollama::OllamaEmbeddingProvider;
    use kova_sdk::embedding::openai::OpenAiEmbeddingProvider;
    let openai = OpenAiEmbeddingProvider::new(URL, "visible-model")
        .unwrap()
        .with_api_key("MARKKEY");
    let ollama = OllamaEmbeddingProvider::new(URL, "visible-model").unwrap();
    for out in [format!("{openai:?}"), format!("{ollama:?}")] {
        assert!(out.contains("visible-model"), "{out}");
        assert_hidden(
            "embedding provider",
            &out,
            &["MARKKEY", "MARKUSER", "MARKPASS", "MARKQUERY"],
        );
    }
}

//! Calls to real providers. They cost money, so each needs two things:
//!
//! - to be asked for: `cargo test --test live -- --ignored`, or for one
//!   provider `cargo test --test live openai -- --ignored`
//! - a model in `KOVA_LIVE_<PROVIDER>_MODEL`, without which it is skipped
//!
//! docs/contributing.md lists the other variables.
#![cfg(all(
    feature = "anthropic",
    feature = "openai",
    feature = "gemini",
    feature = "bedrock",
    feature = "ollama"
))]

use std::sync::Arc;

use async_trait::async_trait;
use kova_sdk::agent::AgentBuilder;
use kova_sdk::error::KovaError;
use kova_sdk::media::Media;
use kova_sdk::models::*;
use kova_sdk::provider::LlmProvider;
use kova_sdk::provider::anthropic::{AnthropicProvider, AnthropicProviderConfig};
use kova_sdk::provider::bedrock::{BedrockProvider, BedrockProviderConfig};
use kova_sdk::provider::gemini::{GeminiProvider, GeminiProviderConfig};
use kova_sdk::provider::ollama::{OllamaProvider, OllamaProviderConfig};
use kova_sdk::provider::openai::{OpenAiCompatibleProvider, OpenAiProviderConfig};
use kova_sdk::tool::Tool;
use serde_json::{Value, json};

/// No `Debug`, so that a failing test cannot print the key.
struct Settings {
    model: String,
    key: String,
    region: String,
    base_url: Option<String>,
}

/// `Ok(None)` if the provider is not configured. A provider with a model but
/// without its credentials is an error, since skipping would hide a typo.
fn settings(
    provider: &str,
    variable: impl Fn(&str) -> Option<String>,
) -> Result<Option<Settings>, String> {
    let prefix = format!("KOVA_LIVE_{}", provider.to_uppercase());
    let get = |name: &str| variable(&format!("{prefix}_{name}")).filter(|v| !v.is_empty());
    let need = |name: &str, needed: bool| match get(name) {
        None if needed => Err(format!("{prefix}_MODEL is set, but {prefix}_{name} is not")),
        value => Ok(value.unwrap_or_default()),
    };
    let Some(model) = get("MODEL") else {
        return Ok(None);
    };
    Ok(Some(Settings {
        model,
        key: need("API_KEY", !matches!(provider, "bedrock" | "ollama"))?,
        region: need("REGION", provider == "bedrock")?,
        base_url: get("BASE_URL"),
    }))
}

async fn configured(name: &str) -> Option<Arc<dyn LlmProvider>> {
    let found = settings(name, |v| std::env::var(v).ok()).unwrap_or_else(|e| panic!("{e}"));
    let Some(s) = found else {
        let variable = format!("KOVA_LIVE_{}_MODEL", name.to_uppercase());
        eprintln!("SKIPPED {name}: {variable} is not set");
        return None;
    };
    Some(match name {
        "anthropic" => {
            let config = AnthropicProviderConfig::new(s.model).with_api_key(s.key);
            Arc::new(AnthropicProvider::new(config).unwrap())
        }
        "openai" => {
            let base = s.base_url.as_deref().unwrap_or("https://api.openai.com");
            let config = OpenAiProviderConfig::new(base, s.model).with_api_key(s.key);
            Arc::new(OpenAiCompatibleProvider::new(config).unwrap())
        }
        "gemini" => {
            let config = GeminiProviderConfig::new(s.model).with_api_key(s.key);
            Arc::new(GeminiProvider::new(config).unwrap())
        }
        "bedrock" => {
            let config = BedrockProviderConfig::new(s.region, s.model);
            Arc::new(BedrockProvider::new(config).await.unwrap())
        }
        "ollama" => {
            let mut config = OllamaProviderConfig::new(s.model);
            if let Some(base) = s.base_url {
                config = config.with_base_url(base);
            }
            Arc::new(OllamaProvider::new(config).unwrap())
        }
        other => panic!("no provider {other}"),
    })
}

/// Shows the text "WALRUS 82".
fn image() -> Media {
    Media::from_bytes(include_bytes!("fixtures/walrus.png").as_slice()).unwrap()
}

/// Holds the text "PELICAN 47".
fn pdf() -> Media {
    Media::from_bytes(include_bytes!("fixtures/pelican.pdf").as_slice()).unwrap()
}

/// Returns a fixed result.
struct Camera(ToolResult);

#[async_trait]
impl Tool for Camera {
    fn name(&self) -> &str {
        "take_photo"
    }
    fn description(&self) -> &str {
        "Take a photo of the sign on the door"
    }
    fn parameters_schema(&self) -> Value {
        json!({ "type": "object", "properties": {} })
    }
    async fn execute(&self, _args: Value) -> Result<ToolResult, KovaError> {
        Ok(self.0.clone())
    }
}

/// Ask `question`, and require that the answer names what only the media shows.
async fn ask(provider: &str, question: &str, media: Media, expected: &str) {
    let content = vec![
        ContentBlock::Text {
            text: question.into(),
        },
        ContentBlock::Media(media),
    ];
    run(provider, content, ToolResult::default(), expected).await;
}

/// The same for media that only a tool returns.
async fn ask_about_photo(provider: &str, media: Media, is_error: bool, expected: &str) {
    let question = "Take a photo of the sign on the door. Which animal does the sign name? \
                    Use the photo even if the tool reports a problem.";
    let content = vec![ContentBlock::Text {
        text: question.into(),
    }];
    let photo = ToolResult {
        content: if is_error {
            "Low battery"
        } else {
            "Photo taken"
        }
        .into(),
        is_error,
        media: vec![media],
    };
    run(provider, content, photo, expected).await;
}

async fn run(provider: &str, content: Vec<ContentBlock>, photo: ToolResult, expected: &str) {
    let Some(llm) = configured(provider).await else {
        return;
    };
    let agent = AgentBuilder::new()
        .provider(llm)
        .tool(Arc::new(Camera(photo)))
        .build()
        .unwrap();
    let messages = [ConversationMessage {
        role: Role::User,
        content,
    }];
    let answer = agent.run(&messages).await.unwrap().text;
    assert!(
        answer.to_lowercase().contains(expected),
        "{provider}: expected {expected:?} in {answer:?}"
    );
}

const READ: &str = "Which animal is named in the attached file? Do not use any tool.";

async fn user_image(provider: &str) {
    ask(provider, READ, image(), "walrus").await;
}

async fn user_pdf(provider: &str) {
    ask(provider, READ, pdf(), "pelican").await;
}

async fn image_url(provider: &str) {
    let logo = "https://www.rust-lang.org/logos/rust-logo-512x512.png";
    let question = "Which programming language has this logo? Do not use any tool.";
    ask(provider, question, Media::image_url(logo).unwrap(), "rust").await;
}

async fn tool_image(provider: &str) {
    ask_about_photo(provider, image(), false, "walrus").await;
}

async fn tool_pdf(provider: &str) {
    ask_about_photo(provider, pdf(), false, "pelican").await;
}

async fn failed_tool_image(provider: &str) {
    ask_about_photo(provider, image(), true, "walrus").await;
}

macro_rules! live {
    ($($provider:ident: $($case:ident),+;)+) => {$(
        mod $provider {
            $(
                #[tokio::test]
                #[ignore = "calls a real provider"]
                async fn $case() {
                    super::$case(stringify!($provider)).await;
                }
            )+
        }
    )+};
}

live! {
    anthropic: user_image, user_pdf, image_url, tool_image, tool_pdf, failed_tool_image;
    openai: user_image, user_pdf, image_url, tool_image, tool_pdf;
    gemini: user_image, user_pdf, image_url, tool_image, tool_pdf;
    bedrock: user_image, user_pdf, tool_image, tool_pdf;
    ollama: user_image, tool_image;
}

#[test]
fn live_settings_skip_or_fail_as_documented() {
    let with = |provider: &str, set: &[&str]| {
        settings(provider, |name| {
            let name = name.strip_prefix("KOVA_LIVE_").unwrap();
            set.contains(&name).then(|| format!("value of {name}"))
        })
    };
    for provider in ["anthropic", "openai", "gemini", "bedrock", "ollama"] {
        let prefix = provider.to_uppercase();
        let credentials = [format!("{prefix}_API_KEY"), format!("{prefix}_REGION")];
        let credentials = [credentials[0].as_str(), credentials[1].as_str()];
        assert!(with(provider, &credentials).is_ok_and(|s| s.is_none()));

        let model = format!("{prefix}_MODEL");
        let complete = with(provider, &[&model, credentials[0], credentials[1]]);
        assert!(complete.is_ok_and(|s| s.is_some_and(|s| s.model == format!("value of {model}"))));

        let missing = with(provider, &[&model]).err();
        let expected = match provider {
            "ollama" => None,
            "bedrock" => Some("KOVA_LIVE_BEDROCK_REGION"),
            _ => Some("API_KEY is not"),
        };
        match expected {
            None => assert_eq!(missing, None),
            Some(name) => assert!(missing.unwrap().contains(name)),
        }
    }
    // A variable that is set but empty, as CI systems do for missing secrets.
    assert!(settings("openai", |_| Some(String::new())).is_ok_and(|s| s.is_none()));
}

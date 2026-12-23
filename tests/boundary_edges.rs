//! Edge cases of the file tool boundary, the web rules and URL secrecy.
//! Local files and loopback only.

#[cfg(all(unix, feature = "tools"))]
mod files {
    use std::os::unix::fs::symlink;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::time::Duration;

    use kova_sdk::models::ToolResult;
    use kova_sdk::tools::{ToolPolicy, register_all_tools_with_policy};
    use serde_json::{Value, json};
    use tempfile::TempDir;

    async fn call(policy: &ToolPolicy, name: &str, args: Value) -> ToolResult {
        let tool = register_all_tools_with_policy(Arc::new(policy.clone()))
            .into_iter()
            .find(|t| t.name() == name)
            .unwrap();
        tokio::time::timeout(Duration::from_secs(10), tool.execute(args))
            .await
            .unwrap_or_else(|_| panic!("{name} did not return"))
            .unwrap()
    }

    fn put(path: &Path, content: &str) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, content).unwrap();
    }

    /// `ws` with a protected directory `vault`, and `out` beside it.
    fn layout() -> (TempDir, PathBuf, PathBuf, ToolPolicy) {
        let dir = TempDir::new().unwrap();
        let base = dir.path().canonicalize().unwrap();
        let (ws, out) = (base.join("ws"), base.join("out"));
        put(&ws.join("vault/key.txt"), "SECRET vault\n");
        put(&out.join("key.txt"), "SECRET out\n");
        put(&ws.join("ok.txt"), "SECRET ok\n");
        let policy = ToolPolicy {
            workspace_root: Some(ws.clone()),
            protected_paths: vec![ws.join("vault")],
            ..ToolPolicy::default()
        };
        (dir, ws, out, policy)
    }

    fn file_calls(path: &str) -> [(&'static str, Value); 4] {
        [
            ("read_file", json!({ "path": path })),
            (
                "edit_file",
                json!({ "path": path, "old_string": "SECRET", "new_string": "CHANGED" }),
            ),
            ("write_file", json!({ "path": path, "content": "CHANGED" })),
            (
                "patch_file",
                json!({ "path": path, "patch": "--- a\n+++ b\n@@ -1 +1 @@\n-SECRET vault\n+CHANGED\n" }),
            ),
        ]
    }

    #[tokio::test]
    async fn every_file_tool_refuses_every_route_to_a_forbidden_file() {
        let (_d, ws, out, policy) = layout();
        symlink(ws.join("vault"), ws.join("to_vault")).unwrap();
        symlink(&out, ws.join("to_out")).unwrap();
        symlink(ws.join("vault/key.txt"), ws.join("vault_file")).unwrap();
        symlink(out.join("key.txt"), ws.join("out_file")).unwrap();
        symlink("../out/key.txt", ws.join("out_relative")).unwrap();
        symlink("vault_file", ws.join("chain")).unwrap();

        let mut paths = vec![
            "to_vault/key.txt".to_string(),
            "to_out/key.txt".to_string(),
            "to_out/../out/key.txt".to_string(),
            "vault_file".to_string(),
            "out_file".to_string(),
            "out_relative".to_string(),
            "chain".to_string(),
            "vault/key.txt".to_string(),
            "./new/../vault/key.txt".to_string(),
            "../out/key.txt".to_string(),
            out.join("key.txt").display().to_string(),
            ws.join("vault/key.txt").display().to_string(),
        ];
        if ws.join("VAULT/key.txt").exists() {
            paths.push("VAULT/key.txt".into());
            paths.push("Vault/KEY.TXT".into());
        }
        let mut wrong = Vec::new();
        for path in &paths {
            for (name, args) in file_calls(path) {
                let result = call(&policy, name, args).await;
                if !result.is_error || result.content.contains("SECRET") {
                    wrong.push(format!("{name} {path}: {}", result.content));
                }
            }
        }
        for dir in ["to_vault", "to_out", "vault", "..", "vault/.."] {
            let list = call(&policy, "list_dir", json!({ "path": dir })).await;
            let search = call(
                &policy,
                "search",
                json!({ "path": dir, "pattern": "SECRET" }),
            )
            .await;
            if dir == "vault/.." {
                assert!(
                    !search.content.contains("SECRET vault"),
                    "{}",
                    search.content
                );
                continue;
            }
            for (name, result) in [("list_dir", list), ("search", search)] {
                if !result.is_error {
                    wrong.push(format!("{name} {dir}: {}", result.content));
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
        assert_eq!(
            std::fs::read_to_string(ws.join("vault/key.txt")).unwrap(),
            "SECRET vault\n"
        );
        assert_eq!(
            std::fs::read_to_string(out.join("key.txt")).unwrap(),
            "SECRET out\n"
        );
    }

    // The two halves of the documented hard link limit.
    #[tokio::test]
    async fn a_hard_link_is_refused_only_when_the_protected_path_is_the_file() {
        let (_d, ws, _out, mut policy) = layout();
        std::fs::hard_link(ws.join("vault/key.txt"), ws.join("hard")).unwrap();
        let read = call(&policy, "read_file", json!({ "path": "hard" })).await;
        assert!(
            !read.is_error,
            "documented as not recognised: {}",
            read.content
        );

        policy.protected_paths = vec![ws.join("vault/key.txt")];
        for (name, args) in file_calls("hard") {
            let result = call(&policy, name, args).await;
            assert!(result.is_error, "{name}: {}", result.content);
        }
    }

    // One bad entry neither leaks nor ends the walk.
    #[tokio::test]
    async fn search_of_a_tree_full_of_links_returns_only_allowed_content() {
        let (_d, ws, out, policy) = layout();
        symlink(ws.join("vault"), ws.join("a_vault")).unwrap();
        symlink(&out, ws.join("a_out")).unwrap();
        symlink(ws.join("a_cycle"), ws.join("a_cycle2")).unwrap();
        symlink(ws.join("a_cycle2"), ws.join("a_cycle")).unwrap();
        symlink(ws.join("gone"), ws.join("a_dangling")).unwrap();
        symlink("/dev/zero", ws.join("a_zero")).unwrap();
        symlink("..", ws.join("a_up")).unwrap();
        for args in [
            json!({ "pattern": "SECRET" }),
            json!({ "pattern": "SECRET", "glob": "*.txt" }),
        ] {
            let result = call(&policy, "search", args).await;
            assert_eq!(result.content, "ok.txt:1: SECRET ok");
        }
    }

    #[tokio::test]
    async fn no_write_goes_through_a_dangling_chain_out_of_bounds() {
        let (_d, ws, out, policy) = layout();
        symlink(out.join("new.txt"), ws.join("second")).unwrap();
        symlink("second", ws.join("first")).unwrap();
        symlink(ws.join("vault/absent/deeper"), ws.join("into_vault")).unwrap();
        symlink("gone/../../out/new.txt", ws.join("dotdot")).unwrap();
        for path in ["first", "second", "into_vault", "into_vault/x", "dotdot"] {
            for (name, args) in file_calls(path) {
                let result = call(&policy, name, args).await;
                assert!(result.is_error, "{name} {path}: {}", result.content);
            }
        }
        assert!(!out.join("new.txt").exists());
        assert!(!ws.join("vault/absent").exists());
    }

    // A protected path that is itself a link protects the target too.
    #[tokio::test]
    async fn a_protected_link_protects_its_target_and_its_name() {
        let (_d, ws, _out, mut policy) = layout();
        symlink(ws.join("vault"), ws.join("alias")).unwrap();
        policy.protected_paths = vec![ws.join("alias")];
        for path in ["vault/key.txt", "alias/key.txt"] {
            for (name, args) in file_calls(path) {
                let result = call(&policy, name, args).await;
                assert!(result.is_error, "{name} {path}: {}", result.content);
            }
        }
    }

    // Special files behind links, and directories as targets.
    #[tokio::test]
    async fn special_targets_are_refused_behind_links_too() {
        let (_d, ws, _out, policy) = layout();
        let status = std::process::Command::new("mkfifo")
            .arg(ws.join("pipe"))
            .status()
            .unwrap();
        assert!(status.success());
        symlink("pipe", ws.join("to_pipe")).unwrap();
        std::fs::create_dir(ws.join("dir")).unwrap();
        for path in ["to_pipe", "dir"] {
            for (name, args) in file_calls(path) {
                let result = call(&policy, name, args).await;
                assert!(result.is_error, "{name} {path}: {}", result.content);
            }
        }
        // A NUL byte and an over-long name are errors, not panics.
        for path in ["a\0b".to_string(), "n".repeat(2000)] {
            for (name, args) in file_calls(&path) {
                assert!(call(&policy, name, args).await.is_error, "{name}");
            }
        }
    }
}

#[cfg(feature = "web-tools")]
mod web {
    use std::sync::Arc;
    use std::time::Duration;

    use kova_sdk::tool::Tool;
    use kova_sdk::tools::{FetchWebpageTool, ToolPolicy, WebPolicy, WebRule};
    use serde_json::json;
    use wiremock::matchers::any;
    use wiremock::{Mock, MockServer, ResponseTemplate};

    async fn fetch(web: WebPolicy, url: &str) -> (bool, String) {
        let tool = FetchWebpageTool::new(Arc::new(ToolPolicy {
            web,
            ..ToolPolicy::default()
        }));
        let result =
            tokio::time::timeout(Duration::from_secs(10), tool.execute(json!({ "url": url })))
                .await
                .expect("fetch did not finish")
                .unwrap();
        (result.is_error, result.content)
    }

    /// Whether the rules let `url` through. Private hosts stay refused, so a URL
    /// that passes the rules ends at the address check and nothing is sent.
    async fn passes(allow: &str, deny: &str, url: &str) -> bool {
        let rules = |text: &str| -> Vec<WebRule> {
            text.split_whitespace()
                .map(|t| t.parse().unwrap())
                .collect()
        };
        let web = WebPolicy {
            https_only: false,
            allowed_urls: rules(allow),
            denied_urls: rules(deny),
            ..WebPolicy::default()
        };
        let (is_error, text) = fetch(web, url).await;
        assert!(is_error, "{url} was fetched");
        !(text.contains("denied URL pattern") || text.contains("allowlist"))
    }

    // Each row of the changelog's migration table.
    #[tokio::test]
    async fn migrated_rules_do_what_the_changelog_says() {
        let rows: &[(&str, &str, bool)] = &[
            ("https://app.localhost/*", "https://app.localhost/x", true),
            (
                "https://app.localhost",
                "https://app.localhost:8443/x",
                false,
            ),
            (
                "https://app.localhost:*",
                "https://app.localhost:8443/x",
                true,
            ),
            ("https://*.app.localhost", "https://a.app.localhost/x", true),
            ("https://*.app.localhost", "https://app.localhost/x", false),
            ("*/secret", "https://app.localhost/secret/x", true),
            ("*/secret", "https://app.localhost/secretx", false),
            ("*/secret", "https://app.localhost/a/secret", false),
            (
                "https://app.localhost/docs/*",
                "https://app.localhost/docs/a",
                true,
            ),
            (
                "https://app.localhost/docs/*",
                "https://app.localhost/docs",
                false,
            ),
            (
                "https://app.localhost/docs",
                "https://app.localhost/docs",
                true,
            ),
            (
                "https://app.localhost/docs",
                "https://app.localhost/docsx",
                false,
            ),
            ("http://localhost:*", "http://localhost:81/a", true),
        ];
        let mut wrong = Vec::new();
        for &(rule, url, expected) in rows {
            if passes(rule, "", url).await != expected {
                wrong.push(format!("allow {rule} on {url}: expected {expected}"));
            }
        }
        for (rule, url) in [
            ("*.exe", "https://app.localhost/setup.exe"),
            ("*/admin/*", "https://app.localhost/a/admin/b"),
            ("app.localhost", "https://myapp.localhost/"),
            ("*.app.localhost", "https://myapp.localhost/"),
        ] {
            if !passes("", rule, url).await {
                wrong.push(format!("deny {rule} on {url}: refused"));
            }
        }
        assert!(!passes("", "*/admin/*", "https://app.localhost/admin/b").await);
        // "A deny rule covers every port."
        assert!(!passes("", "https://app.localhost", "https://app.localhost:8443/").await);
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    // Spellings that reach a denied host or path.
    #[tokio::test]
    async fn deny_rules_hold_for_unusual_spellings() {
        let mut passed = Vec::new();
        for url in [
            "HTTP://APP.LOCALHOST/secret",
            "https://app.localhost:443/secret",
            "http://app.localhost..:8080/secret",
            "http://a@b:c@app.localhost/secret",
            "http://app%2elocalhost/secret",
            "http://app\u{3002}localhost/secret",
            "http://ａｐｐ.localhost/secret",
            "http:\\\\app.localhost\\secret",
            "http://app.localhost/x/%2E%2E/secret",
            "http://app.localhost/x\\..\\secret",
            "http://app.localhost///%73%65cret?a#b",
            "http://app.localhost/secret%2f",
        ] {
            if passes("", "app.localhost/secret", url).await {
                passed.push(url);
            }
        }
        assert!(passed.is_empty(), "{passed:#?}");
    }

    async fn redirecting(location: &str) -> MockServer {
        let server = MockServer::start().await;
        Mock::given(any())
            .respond_with(ResponseTemplate::new(302).insert_header("location", location))
            .mount(&server)
            .await;
        server
    }

    #[tokio::test]
    async fn redirect_refusals_hide_the_secrets_of_the_target() {
        for location in [
            "http://MARKU:MARKP@denied.localhost/MARKPATH?k=MARKQ#MARKF",
            "file:///MARKPATH?k=MARKQ",
            "gopher://MARKU@denied.localhost/MARKQ",
            "http://MARKU:MARKP@[bad/?k=MARKQ",
            "/loop?k=MARKQ",
        ] {
            let server = redirecting(location).await;
            let web = WebPolicy {
                https_only: false,
                allow_private_hosts: true,
                denied_urls: vec!["denied.localhost".parse().unwrap()],
                ..WebPolicy::default()
            };
            let start = format!("{}/?k=MARKSTART", server.uri());
            let (is_error, text) = fetch(web, &start).await;
            assert!(is_error, "{location}: {text}");
            assert!(!text.contains("MARK"), "{location}: {text}");
            let sent = server.received_requests().await.unwrap().len();
            assert!(sent <= 6, "{location}: {sent} requests");
        }
    }

    // The changelog's statement about a caller's Authorization header.
    #[tokio::test]
    async fn a_callers_authorization_header_replaces_the_one_from_userinfo() {
        let server = MockServer::start().await;
        Mock::given(any())
            .respond_with(ResponseTemplate::new(200))
            .mount(&server)
            .await;
        let web = WebPolicy {
            https_only: false,
            allow_private_hosts: true,
            ..WebPolicy::default()
        };
        let url = format!("http://user:pass@{}/", server.address())
            .parse()
            .unwrap();
        kova_sdk::tools::fetch_text_with_headers(&url, &web, &[("authorization", "Bearer mine")])
            .await
            .unwrap();
        let sent = server.received_requests().await.unwrap();
        let values: Vec<_> = sent[0].headers.get_all("authorization").iter().collect();
        assert_eq!(values, ["Bearer mine"]);
    }

    // `https_only` applies to every hop, not only the first.
    #[tokio::test]
    async fn https_only_refuses_a_plain_start_without_a_request() {
        let server = redirecting("http://localhost:1/").await;
        let web = WebPolicy {
            allow_private_hosts: true,
            ..WebPolicy::default()
        };
        assert!(fetch(web, &server.uri()).await.0);
        assert!(server.received_requests().await.unwrap().is_empty());
    }
}

// URLs that a client cannot even use must not be repeated in its errors.
#[cfg(all(feature = "openai", feature = "ollama"))]
mod unusable_urls {
    use std::collections::HashMap;
    use std::time::Duration;

    use kova_sdk::embedding::EmbeddingProvider;
    use kova_sdk::embedding::openai::OpenAiEmbeddingProvider;
    use kova_sdk::mcp::{McpClient, McpTransport};
    use kova_sdk::provider::LlmProvider;
    use kova_sdk::provider::openai::{OpenAiCompatibleProvider, OpenAiProviderConfig};

    const URLS: [&str; 5] = [
        "MARKU:MARKP@host.invalid/v1?k=MARKQ",
        "ftp://MARKU:MARKP@127.0.0.1/?k=MARKQ",
        "http://MARKU:MARKP@[bad/?k=MARKQ",
        "http://MARKU:MARKP@127.0.0.1:99999/?k=MARKQ",
        "/relative?k=MARKQ",
    ];

    fn check(label: &str, text: String) {
        assert!(!text.contains("MARK"), "{label}: {text}");
    }

    #[tokio::test]
    async fn errors_for_unusable_urls_repeat_nothing() {
        for url in URLS {
            let provider =
                OpenAiCompatibleProvider::new(OpenAiProviderConfig::new(url, "m")).unwrap();
            let error = provider.list_models().await.unwrap_err();
            check(url, format!("{error} {error:?}"));

            let embedding = OpenAiEmbeddingProvider::new(url, "m").unwrap();
            let error = embedding.embed(&["a".to_string()]).await.unwrap_err();
            check(url, format!("{error} {error:?}"));

            for transport in [
                McpTransport::HttpSse {
                    url: url.to_string(),
                    headers: HashMap::new(),
                },
                McpTransport::StreamableHttp {
                    url: url.to_string(),
                    headers: HashMap::from([("bad\nname".to_string(), "MARKH".to_string())]),
                    auth: None,
                },
            ] {
                check(url, format!("{transport:?}"));
                let session = async {
                    let client =
                        McpClient::connect_with_timeout(transport, Duration::from_secs(2)).await?;
                    client.tools_list().await
                };
                let error = tokio::time::timeout(Duration::from_secs(10), session)
                    .await
                    .unwrap()
                    .unwrap_err();
                check(url, format!("{error} {error:?}"));
            }
        }
    }
}

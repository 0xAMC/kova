//! Images and PDFs as input for the model.

use base64::Engine;
use base64::prelude::BASE64_STANDARD;
use bytes::Bytes;
use serde::{Deserialize, Serialize};

use crate::error::KovaError;
use crate::http_client::endpoint_of;
use crate::models::{ContentBlock, ConversationMessage, ToolResult};

/// What a [`Media`] item is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum MediaKind {
    Image,
    Pdf,
}

impl std::fmt::Display for MediaKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            MediaKind::Image => "image",
            MediaKind::Pdf => "PDF",
        })
    }
}

/// An image (JPEG, PNG, GIF, WebP) or a PDF, held as bytes or as a URL.
///
/// Clones share the bytes. `Debug` shows neither the bytes nor the path of a
/// URL. Serialized, bytes are base64 text.
///
/// ```
/// use kova_sdk::media::{Media, MediaKind};
///
/// let image = Media::from_bytes(b"\x89PNG\r\n\x1a\n...".as_slice())?;
/// assert_eq!(image.kind(), MediaKind::Image);
/// assert_eq!(image.media_type(), Some("image/png"));
/// # Ok::<(), kova_sdk::error::KovaError>(())
/// ```
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "SerializedMedia", into = "SerializedMedia")]
pub struct Media {
    kind: MediaKind,
    source: Source,
}

#[derive(Clone, PartialEq)]
pub(crate) enum Source {
    Bytes {
        media_type: &'static str,
        data: Bytes,
    },
    Url(String),
}

impl Media {
    /// Media from the content of a file. The format is recognised by its
    /// leading bytes; the rest is not checked.
    ///
    /// # Errors
    ///
    /// [`KovaError::InvalidMedia`] if the format is not supported.
    pub fn from_bytes(data: impl Into<Bytes>) -> Result<Self, KovaError> {
        let data = data.into();
        let (kind, media_type) = recognise(&data).ok_or_else(|| {
            KovaError::InvalidMedia("not a JPEG, PNG, GIF, WebP or PDF".to_string())
        })?;
        Ok(Self {
            kind,
            source: Source::Bytes { media_type, data },
        })
    }

    /// An image that the provider fetches itself. kova makes no request to the
    /// URL, and neither checks where it points to.
    ///
    /// # Errors
    ///
    /// [`KovaError::InvalidMedia`] unless this is an `http` or `https` URL.
    pub fn image_url(url: impl Into<String>) -> Result<Self, KovaError> {
        Self::from_url(MediaKind::Image, url.into())
    }

    /// The PDF counterpart of [`image_url`](Self::image_url).
    ///
    /// # Errors
    ///
    /// [`KovaError::InvalidMedia`] unless this is an `http` or `https` URL.
    pub fn pdf_url(url: impl Into<String>) -> Result<Self, KovaError> {
        Self::from_url(MediaKind::Pdf, url.into())
    }

    fn from_url(kind: MediaKind, url: String) -> Result<Self, KovaError> {
        match reqwest::Url::parse(&url) {
            Ok(parsed) if matches!(parsed.scheme(), "http" | "https") => Ok(Self {
                kind,
                source: Source::Url(url),
            }),
            _ => Err(KovaError::InvalidMedia(
                "not an http or https URL".to_string(),
            )),
        }
    }

    pub fn kind(&self) -> MediaKind {
        self.kind
    }

    /// The MIME type of the bytes; `None` for a URL.
    pub fn media_type(&self) -> Option<&'static str> {
        match &self.source {
            Source::Bytes { media_type, .. } => Some(media_type),
            Source::Url(_) => None,
        }
    }

    pub fn bytes(&self) -> Option<&Bytes> {
        match &self.source {
            Source::Bytes { data, .. } => Some(data),
            Source::Url(_) => None,
        }
    }

    pub fn url(&self) -> Option<&str> {
        match &self.source {
            Source::Bytes { .. } => None,
            Source::Url(url) => Some(url),
        }
    }

    /// The text that takes the place of this item.
    pub(crate) fn omitted(&self, reason: &str) -> String {
        format!("[{} omitted: {reason}]", self.kind)
    }

    /// Rough prompt size. Providers scale images down, so their byte size says
    /// little; the page count of a PDF is not known.
    pub(crate) fn estimated_tokens(&self) -> usize {
        match (self.kind, self.bytes()) {
            (MediaKind::Image, _) => 2_000,
            (MediaKind::Pdf, Some(data)) => 3_000 * data.len().div_ceil(100_000),
            (MediaKind::Pdf, None) => 3_000,
        }
    }
}

#[cfg(any(
    feature = "openai",
    feature = "gemini",
    feature = "ollama",
    feature = "bedrock",
    feature = "anthropic"
))]
impl Media {
    pub(crate) fn source(&self) -> &Source {
        &self.source
    }
}

pub(crate) fn to_base64(data: &[u8]) -> String {
    BASE64_STANDARD.encode(data)
}

/// Media from base64 text, as MCP servers send it.
pub(crate) fn from_base64(data: &str) -> Result<Media, KovaError> {
    let data = BASE64_STANDARD
        .decode(data)
        .map_err(|_| KovaError::InvalidMedia("not valid base64".to_string()))?;
    Media::from_bytes(data)
}

/// The format of a file, told from its first 12 bytes.
pub(crate) fn recognise(data: &[u8]) -> Option<(MediaKind, &'static str)> {
    let image = |media_type| Some((MediaKind::Image, media_type));
    match data {
        [0xFF, 0xD8, 0xFF, ..] => image("image/jpeg"),
        [0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1A, b'\n', ..] => image("image/png"),
        [b'G', b'I', b'F', b'8', b'7' | b'9', b'a', ..] => image("image/gif"),
        [
            b'R',
            b'I',
            b'F',
            b'F',
            _,
            _,
            _,
            _,
            b'W',
            b'E',
            b'B',
            b'P',
            ..,
        ] => image("image/webp"),
        [b'%', b'P', b'D', b'F', b'-', ..] => Some((MediaKind::Pdf, "application/pdf")),
        _ => None,
    }
}

impl std::fmt::Debug for Media {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut out = f.debug_struct("Media");
        out.field("kind", &self.kind);
        match &self.source {
            Source::Bytes { media_type, data } => out
                .field("media_type", media_type)
                .field("bytes", &data.len()),
            Source::Url(url) => out.field("url", &endpoint_of(url)),
        };
        out.finish()
    }
}

#[derive(Serialize, Deserialize)]
struct SerializedMedia {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    kind: Option<MediaKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    media_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    data: Option<String>,
}

impl From<Media> for SerializedMedia {
    fn from(media: Media) -> Self {
        match media.source {
            Source::Bytes { media_type, data } => Self {
                kind: None,
                url: None,
                media_type: Some(media_type.to_string()),
                data: Some(to_base64(&data)),
            },
            Source::Url(url) => Self {
                kind: Some(media.kind),
                url: Some(url),
                media_type: None,
                data: None,
            },
        }
    }
}

impl TryFrom<SerializedMedia> for Media {
    type Error = KovaError;

    fn try_from(stored: SerializedMedia) -> Result<Self, KovaError> {
        match stored {
            SerializedMedia {
                kind: Some(kind),
                url: Some(url),
                media_type: None,
                data: None,
            } => Self::from_url(kind, url),
            SerializedMedia {
                kind: None,
                url: None,
                media_type: Some(media_type),
                data: Some(data),
            } => {
                let media = from_base64(&data)?;
                if media.media_type() != Some(media_type.as_str()) {
                    return Err(KovaError::InvalidMedia(
                        "the data is not of the stated media type".to_string(),
                    ));
                }
                Ok(media)
            }
            _ => Err(KovaError::InvalidMedia(
                "expected media_type and data, or kind and url".to_string(),
            )),
        }
    }
}

/// Which media a provider sends, set with `with_media` on its config.
///
/// kova knows what each API accepts, but not what each model does. For a model
/// without vision, set `images` to `false`: media from the user then fails
/// before a request is made, and media from tools becomes a text note.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MediaPolicy {
    /// Send images (default true).
    pub images: bool,
    /// Send PDFs (default true).
    pub pdfs: bool,
    /// Send a text note in place of user media that cannot be sent, instead of
    /// failing with [`KovaError::UnsupportedMedia`] (default false).
    pub omit_unsupported: bool,
}

impl Default for MediaPolicy {
    fn default() -> Self {
        Self {
            images: true,
            pdfs: true,
            omit_unsupported: false,
        }
    }
}

/// Largest media taken from a tool, in bytes. Zero takes none of that kind.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ToolMediaLimits {
    pub(crate) image: usize,
    pub(crate) pdf: usize,
}

/// The smallest limits among the providers (Amazon Bedrock).
impl Default for ToolMediaLimits {
    fn default() -> Self {
        Self {
            image: 3_750_000,
            pdf: 4_500_000,
        }
    }
}

impl ToolMediaLimits {
    const ITEMS: usize = 10;

    pub(crate) fn for_kind(&self, kind: MediaKind) -> usize {
        match kind {
            MediaKind::Image => self.image,
            MediaKind::Pdf => self.pdf,
        }
    }

    /// Replace what is over a limit by notes to the model.
    pub(crate) fn apply(&self, result: &mut ToolResult) {
        for media in std::mem::take(&mut result.media) {
            let limit = self.for_kind(media.kind());
            let size = media.bytes().map_or(0, |data| data.len());
            let reason = if limit == 0 {
                "this kind of tool output is turned off".to_string()
            } else if size > limit {
                format!("its {size} bytes are over the limit of {limit}")
            } else if result.media.len() == Self::ITEMS {
                format!("a tool result can hold {} items", Self::ITEMS)
            } else {
                result.media.push(media);
                continue;
            };
            append_note(&mut result.content, &media.omitted(&reason));
        }
    }
}

/// Add a note to the text of a tool result.
pub(crate) fn append_note(content: &mut String, note: &str) {
    if !content.is_empty() {
        content.push('\n');
    }
    content.push_str(note);
}

/// Replace all but the newest `keep` media items of a conversation by a short
/// text note.
///
/// Every request repeats the whole history, media included. kova never drops
/// any by itself; call this between turns to limit cost and request size.
pub fn omit_older_media(messages: &mut [ConversationMessage], keep: usize) {
    const REASON: &str = "older media is no longer part of this conversation";
    let mut left = keep;
    for message in messages.iter_mut().rev() {
        for block in message.content.iter_mut().rev() {
            match block {
                ContentBlock::Media(media) if left == 0 => {
                    let text = media.omitted(REASON);
                    *block = ContentBlock::Text { text };
                }
                ContentBlock::Media(_) => left -= 1,
                ContentBlock::ToolResult { content, media, .. } => {
                    let kept = left.min(media.len());
                    for old in media.drain(..media.len() - kept) {
                        append_note(content, &old.omitted(REASON));
                    }
                    left -= kept;
                }
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::Role;
    use serde_json::json;

    const PNG: &[u8] = b"\x89PNG\r\n\x1a\nrest";

    fn png() -> Media {
        Media::from_bytes(PNG).unwrap()
    }

    #[test]
    fn formats_are_recognised_by_their_leading_bytes() {
        for (data, kind, media_type) in [
            (
                b"\xFF\xD8\xFF\xE0".as_slice(),
                MediaKind::Image,
                "image/jpeg",
            ),
            (PNG, MediaKind::Image, "image/png"),
            (b"GIF87a", MediaKind::Image, "image/gif"),
            (b"GIF89a", MediaKind::Image, "image/gif"),
            (b"RIFF\0\0\0\0WEBPVP8 ", MediaKind::Image, "image/webp"),
            (b"%PDF-1.7", MediaKind::Pdf, "application/pdf"),
        ] {
            let media = Media::from_bytes(data).unwrap();
            assert_eq!((media.kind(), media.media_type()), (kind, Some(media_type)));
            assert_eq!(media.bytes().unwrap(), data);
            assert_eq!(media.url(), None);
        }
    }

    #[test]
    fn unknown_and_empty_bytes_are_refused() {
        for data in [
            b"".as_slice(),
            b"hello",
            b"\x89PNG",
            b"RIFF\0\0\0\0WAVE",
            b"GIF88a",
            b" %PDF-1.7",
        ] {
            let err = Media::from_bytes(data).unwrap_err();
            assert!(matches!(err, KovaError::InvalidMedia(_)), "{data:?}: {err}");
            assert!(!err.is_retryable());
        }
    }

    #[test]
    fn only_http_urls_are_accepted() {
        let media = Media::image_url("https://host.example/a.png?sig=1").unwrap();
        assert_eq!(media.url(), Some("https://host.example/a.png?sig=1"));
        assert_eq!((media.kind(), media.media_type()), (MediaKind::Image, None));
        assert_eq!(Media::pdf_url("http://h/a").unwrap().kind(), MediaKind::Pdf);
        for url in [
            "file:///etc/passwd",
            "data:image/png;base64,AA",
            "a.png",
            "",
        ] {
            let err = Media::image_url(url).unwrap_err();
            assert!(matches!(err, KovaError::InvalidMedia(_)), "{url}");
        }
    }

    #[test]
    fn mislabelled_data_does_not_deserialize() {
        let data = to_base64(PNG);
        for stored in [
            json!({ "media_type": "image/jpeg", "data": data }),
            json!({ "media_type": "image/png", "data": "%%%" }),
            json!({ "media_type": "image/png", "data": "" }),
            json!({ "media_type": "image/png" }),
            json!({ "data": data }),
            json!({ "kind": "image", "url": "file:///etc/passwd" }),
            json!({ "url": "https://host.example/a.png" }),
            json!({ "kind": "image", "url": "https://host.example/a", "data": data }),
            json!({ "kind": "video", "url": "https://host.example/a" }),
        ] {
            assert!(
                serde_json::from_value::<Media>(stored.clone()).is_err(),
                "{stored}"
            );
        }
    }

    #[test]
    fn clones_share_the_bytes() {
        let media = png();
        let copy = media.clone();
        assert_eq!(
            media.bytes().unwrap().as_ptr(),
            copy.bytes().unwrap().as_ptr()
        );
    }

    #[test]
    fn debug_shows_neither_bytes_nor_url_details() {
        assert_eq!(
            format!("{:?}", png()),
            r#"Media { kind: Image, media_type: "image/png", bytes: 12 }"#
        );
        let url = Media::pdf_url("https://user:pass@host.example/path?sig=1").unwrap();
        assert_eq!(
            format!("{url:?}"),
            r#"Media { kind: Pdf, url: "https://host.example:443" }"#
        );
    }

    /// Five items: two from the user, two in one tool result, one from the user.
    fn conversation() -> Vec<ConversationMessage> {
        vec![
            ConversationMessage {
                role: Role::User,
                content: vec![
                    ContentBlock::Media(png()),
                    ContentBlock::Text { text: "a".into() },
                    ContentBlock::Media(png()),
                ],
            },
            ConversationMessage {
                role: Role::Assistant,
                content: vec![ContentBlock::Thinking {
                    thinking: "hm".into(),
                    signature: Some("sig".into()),
                }],
            },
            ConversationMessage {
                role: Role::Tool,
                content: vec![ContentBlock::ToolResult {
                    tool_use_id: "t".into(),
                    content: "done".into(),
                    is_error: false,
                    media: vec![png(), Media::from_bytes(b"%PDF-".as_slice()).unwrap()],
                }],
            },
            ConversationMessage {
                role: Role::User,
                content: vec![ContentBlock::Media(png())],
            },
        ]
    }

    /// What is left: `m` for media, else the text.
    fn outline(messages: &[ConversationMessage]) -> Vec<String> {
        let blocks = messages.iter().flat_map(|m| &m.content);
        blocks
            .map(|block| match block {
                ContentBlock::Media(_) => "m".to_string(),
                ContentBlock::Text { text } => text.clone(),
                ContentBlock::ToolResult {
                    tool_use_id,
                    content,
                    media,
                    ..
                } => format!("{tool_use_id}:{content}:{}", media.len()),
                ContentBlock::Thinking { signature, .. } => signature.clone().unwrap(),
                other => panic!("{other:?}"),
            })
            .collect()
    }

    #[test]
    fn older_media_becomes_notes() {
        let image = "[image omitted: older media is no longer part of this conversation]";
        let pdf = "[PDF omitted: older media is no longer part of this conversation]";
        let result = |notes: &[&str], left: usize| {
            let lines: Vec<_> = ["done"].iter().chain(notes).copied().collect();
            format!("t:{}:{left}", lines.join("\n"))
        };
        for (keep, expected) in [
            (
                0,
                [image, "a", image, "sig", &result(&[image, pdf], 0), image],
            ),
            (2, [image, "a", image, "sig", &result(&[image], 1), "m"]),
            (4, [image, "a", "m", "sig", &result(&[], 2), "m"]),
            (5, ["m", "a", "m", "sig", &result(&[], 2), "m"]),
            (9, ["m", "a", "m", "sig", &result(&[], 2), "m"]),
        ] {
            let mut messages = conversation();
            omit_older_media(&mut messages, keep);
            assert_eq!(outline(&messages), expected, "keep {keep}");
        }
    }
}

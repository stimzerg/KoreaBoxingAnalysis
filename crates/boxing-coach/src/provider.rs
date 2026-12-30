use std::time::Duration;

use async_trait::async_trait;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use base64::Engine;
use boxing_domain::{AiProviderType, Corner, KeyEvent, RoundMetrics};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::catalog::RoleModelEntry;
use crate::prompt::build_corner_prompt;
use crate::{CoachError, Result};

pub const DEFAULT_INITIAL_TEMPERATURE: f32 = 0.4;
pub const DEFAULT_PROVIDER_TIMEOUT: Duration = Duration::from_secs(120);

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CornerCoachRequest {
    pub corner: Corner,
    pub display_name: String,
    pub opponent_name: String,
    pub metrics: Vec<RoundMetrics>,
    pub opponent_metrics: Vec<RoundMetrics>,
    pub events: Vec<KeyEvent>,
    pub catalog_candidates: Vec<RoleModelEntry>,
    pub keyframe_jpegs: Vec<Vec<u8>>,
    pub use_english_glossary: bool,
}

#[async_trait]
pub trait CoachProvider: Send + Sync {
    fn id(&self) -> &str;
    fn provider_type(&self) -> AiProviderType;
    fn supports_vision(&self) -> bool;

    fn model_name(&self) -> &str {
        self.id()
    }

    fn preferred_initial_temperature(&self) -> f32 {
        DEFAULT_INITIAL_TEMPERATURE
    }

    async fn generate_corner(&self, req: &CornerCoachRequest, temperature: f32) -> Result<String>;
}

pub fn corner_report_json_schema() -> Value {
    let evidenced_point = json!({
        "type": "object",
        "additionalProperties": false,
        "required": ["title_ko", "detail_ko", "solution_ko", "event_ids"],
        "properties": {
            "title_ko": { "type": "string" },
            "detail_ko": { "type": "string" },
            "solution_ko": { "type": "string" },
            "event_ids": {
                "type": "array",
                "items": { "type": "string" }
            }
        }
    });

    json!({
        "type": "object",
        "additionalProperties": false,
        "required": [
            "corner",
            "summary_ko",
            "offense_review_ko",
            "defense_review_ko",
            "strengths",
            "weaknesses",
            "drills",
            "missions",
            "role_model_ids",
            "tactical_plan",
            "round_notes"
        ],
        "properties": {
            "corner": {
                "type": "string",
                "enum": ["Red", "Blue"]
            },
            "summary_ko": { "type": "string" },
            "offense_review_ko": { "type": "string" },
            "defense_review_ko": { "type": "string" },
            "strengths": {
                "type": "array",
                "items": evidenced_point.clone()
            },
            "weaknesses": {
                "type": "array",
                "items": evidenced_point
            },
            "drills": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["category", "name_ko", "sets_rounds", "focus_ko"],
                    "properties": {
                        "category": { "type": "string" },
                        "name_ko": { "type": "string" },
                        "sets_rounds": { "type": "string" },
                        "focus_ko": { "type": "string" }
                    }
                }
            },
            "missions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["title_ko", "metric_key", "operator", "target_value", "baseline_value"],
                    "properties": {
                        "title_ko": { "type": "string" },
                        "metric_key": {
                            "type": "string",
                            "enum": [
                                "guard_drop_rate",
                                "recoil_avg_ms",
                                "center_control_pct",
                                "punches_per_min",
                                "guard_keep_pct",
                                "slip_weave_count",
                                "near_exchange_rate"
                            ]
                        },
                        "operator": {
                            "type": "string",
                            "enum": ["Lte", "Gte"]
                        },
                        "target_value": { "type": "number" },
                        "baseline_value": { "type": "number" }
                    }
                }
            },
            "role_model_ids": {
                "type": "array",
                "items": { "type": "string" }
            },
            "tactical_plan": {
                "type": "object",
                "additionalProperties": false,
                "required": [
                    "fighter_style_ko",
                    "vs_opponent_edge_ko",
                    "vs_opponent_risk_ko",
                    "range_plan_ko",
                    "priority_cue_ko"
                ],
                "properties": {
                    "fighter_style_ko": { "type": "string" },
                    "vs_opponent_edge_ko": { "type": "string" },
                    "vs_opponent_risk_ko": { "type": "string" },
                    "range_plan_ko": { "type": "string" },
                    "priority_cue_ko": { "type": "string" }
                }
            },
            "round_notes": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["round_label", "focus_tag", "summary_ko", "adjustment_ko"],
                    "properties": {
                        "round_label": { "type": "string" },
                        "focus_tag": { "type": "string" },
                        "summary_ko": { "type": "string" },
                        "adjustment_ko": { "type": "string" }
                    }
                }
            }
        }
    })
}

pub(crate) fn build_local_http_client(timeout: Duration) -> Result<reqwest::Client> {
    reqwest::Client::builder()
        .no_proxy()
        .timeout(timeout)
        .build()
        .map_err(|e| CoachError::Provider(format!("failed to build local HTTP client: {e}")))
}

pub(crate) fn build_http_client(timeout: Duration) -> Result<reqwest::Client> {
    reqwest::Client::builder()
        .timeout(timeout)
        .build()
        .map_err(|e| CoachError::Provider(format!("failed to build HTTP client: {e}")))
}

/// Returns true only for plain HTTP URLs targeting loopback (`127.0.0.1`, `localhost`, or `[::1]`).
pub fn is_loopback_http_url(url: &str) -> bool {
    let Ok(parsed) = reqwest::Url::parse(url.trim()) else {
        return false;
    };
    if parsed.scheme() != "http" {
        return false;
    }
    matches!(
        parsed.host_str(),
        Some("127.0.0.1") | Some("[::1]")
    ) || parsed
        .host_str()
        .is_some_and(|h| h.eq_ignore_ascii_case("localhost"))
}

pub(crate) fn strip_trailing_slash(url: &str) -> &str {
    url.trim_end_matches('/')
}

pub(crate) fn openai_chat_url(base_url: &str) -> String {
    let base = strip_trailing_slash(base_url);
    if base.ends_with("/v1") {
        format!("{base}/chat/completions")
    } else {
        format!("{base}/v1/chat/completions")
    }
}

pub(crate) fn encode_jpeg_base64(bytes: &[u8]) -> String {
    BASE64_STANDARD.encode(bytes)
}

pub(crate) fn prepare_prompts(
    req: &CornerCoachRequest,
    attach_images: bool,
    force_english_glossary: bool,
) -> (String, String) {
    if (!attach_images && !req.keyframe_jpegs.is_empty())
        || (force_english_glossary && !req.use_english_glossary)
    {
        let mut adjusted = req.clone();
        if !attach_images {
            adjusted.keyframe_jpegs.clear();
        }
        if force_english_glossary {
            adjusted.use_english_glossary = true;
        }
        build_corner_prompt(&adjusted)
    } else {
        build_corner_prompt(req)
    }
}

pub(crate) fn build_openai_chat_body(
    model: &str,
    req: &CornerCoachRequest,
    supports_vision: bool,
    force_english_glossary: bool,
    temperature: f32,
) -> Value {
    let attach_images = supports_vision && !req.keyframe_jpegs.is_empty();
    let (system, user) = prepare_prompts(req, attach_images, force_english_glossary);

    let user_content = if attach_images {
        let mut parts = Vec::with_capacity(1 + req.keyframe_jpegs.len());
        parts.push(json!({ "type": "text", "text": user }));
        for jpeg in &req.keyframe_jpegs {
            let b64 = encode_jpeg_base64(jpeg);
            parts.push(json!({
                "type": "image_url",
                "image_url": {
                    "url": format!("data:image/jpeg;base64,{b64}")
                }
            }));
        }
        Value::Array(parts)
    } else {
        Value::String(user)
    };

    json!({
        "model": model,
        "stream": false,
        "temperature": temperature,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "corner_coaching_report",
                "strict": true,
                "schema": corner_report_json_schema()
            }
        },
        "messages": [
            { "role": "system", "content": system },
            { "role": "user", "content": user_content }
        ]
    })
}

pub(crate) fn wrap_thinking_if_present(content: &str, thinking: Option<&str>) -> String {
    let trimmed_thinking = thinking.map(str::trim).filter(|t| !t.is_empty());
    match trimmed_thinking {
        Some(t) if !content.to_ascii_lowercase().contains("<think>") => {
            format!("<think>\n{t}\n</think>\n{content}")
        }
        _ => content.to_string(),
    }
}

pub(crate) fn extract_openai_chat_content(resp_json: &Value, label: &str) -> Result<String> {
    let message = resp_json
        .pointer("/choices/0/message")
        .ok_or_else(|| CoachError::Provider(format!("{label} response missing choices[0].message")))?;

    let content = match message.get("content") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join(""),
        _ => {
            return Err(CoachError::Provider(format!(
                "{label} response missing choices[0].message.content"
            )));
        }
    };

    if content.trim().is_empty() {
        return Err(CoachError::Provider(format!(
            "{label} returned empty completion content"
        )));
    }

    let reasoning = message.get("reasoning_content").and_then(Value::as_str);
    Ok(wrap_thinking_if_present(&content, reasoning))
}

pub(crate) async fn send_openai_chat_request(
    client: &reqwest::Client,
    url: &str,
    bearer_token: Option<&str>,
    body: &Value,
    label: &str,
) -> Result<(reqwest::StatusCode, String)> {
    let mut req = client.post(url).json(body);
    if let Some(token) = bearer_token {
        req = req.bearer_auth(token);
    }
    let resp = req
        .send()
        .await
        .map_err(|e| CoachError::Provider(format!("{label} request failed: {e}")))?;

    let status = resp.status();
    let text = resp
        .text()
        .await
        .map_err(|e| CoachError::Provider(format!("{label} response read failed: {e}")))?;
    Ok((status, text))
}

fn is_schema_format_error_body(body: &str) -> bool {
    let lower = body.to_ascii_lowercase();
    [
        "response_format",
        "json_schema",
        "schema",
        "structured",
        "grammar",
        "unsupported",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
}

pub(crate) async fn post_openai_chat_with_schema_fallback(
    client: &reqwest::Client,
    url: &str,
    bearer_token: Option<&str>,
    mut body: Value,
    label: &str,
    allow_json_object_fallback: bool,
) -> Result<String> {
    let (status, text) = send_openai_chat_request(client, url, bearer_token, &body, label).await?;

    let should_retry_json_object = allow_json_object_fallback
        && matches!(status.as_u16(), 400 | 422)
        && body
            .pointer("/response_format/type")
            .and_then(Value::as_str)
            == Some("json_schema")
        && is_schema_format_error_body(&text);

    let (status, text) = if should_retry_json_object {
        let initial_err = format!("HTTP {status}: {}", truncate_error_body(&text));
        body["response_format"] = json!({ "type": "json_object" });
        let (retry_status, retry_text) =
            send_openai_chat_request(client, url, bearer_token, &body, label)
                .await
                .map_err(|e| {
                    CoachError::Provider(format!(
                        "{e} during json_object fallback (initial error: {initial_err})"
                    ))
                })?;
        if !retry_status.is_success() {
            return Err(CoachError::Provider(format!(
                "{label} returned HTTP {retry_status} after json_object fallback: {} (initial error: {initial_err})",
                truncate_error_body(&retry_text)
            )));
        }
        (retry_status, retry_text)
    } else {
        (status, text)
    };

    if !status.is_success() {
        return Err(CoachError::Provider(format!(
            "{label} returned HTTP {status}: {}",
            truncate_error_body(&text)
        )));
    }

    let json: Value = serde_json::from_str(&text)
        .map_err(|e| CoachError::Provider(format!("{label} invalid JSON response: {e}")))?;
    extract_openai_chat_content(&json, label)
}

pub(crate) fn truncate_error_body(body: &str) -> String {
    const MAX_CHARS: usize = 300;
    match body.char_indices().nth(MAX_CHARS) {
        Some((idx, _)) => format!("{}...", &body[..idx]),
        None => body.to_string(),
    }
}

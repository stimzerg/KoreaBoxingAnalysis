use std::collections::HashSet;

use boxing_domain::{Corner, CornerCoachingReport, EvidencedPoint};
use serde_json::Value;

use crate::{CoachError, Result};

pub const DEFAULT_MIN_HANGUL_RATIO: f32 = 0.40;
const MAX_THINK_EXCERPT_CHARS: usize = 4000;

fn find_ascii_ci(haystack: &str, needle: &str, from: usize) -> Option<usize> {
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    if n.is_empty() || from + n.len() > h.len() {
        return None;
    }
    (from..=h.len() - n.len()).find(|&idx| h[idx..idx + n.len()].eq_ignore_ascii_case(n))
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    match text.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => format!("{}...", &text[..byte_idx]),
        None => text.to_string(),
    }
}

pub fn strip_think_blocks(raw: &str) -> (String, Option<String>) {
    const OPEN: &str = "<think>";
    const CLOSE: &str = "</think>";

    let mut cleaned = String::with_capacity(raw.len());
    let mut excerpts = Vec::new();
    let mut cursor = 0usize;

    while let Some(open_pos) = find_ascii_ci(raw, OPEN, cursor) {
        cleaned.push_str(&raw[cursor..open_pos]);
        let content_start = open_pos + OPEN.len();
        if let Some(close_pos) = find_ascii_ci(raw, CLOSE, content_start) {
            let block = raw[content_start..close_pos].trim();
            if !block.is_empty() {
                excerpts.push(block);
            }
            cursor = close_pos + CLOSE.len();
        } else {
            let block = raw[content_start..].trim();
            if !block.is_empty() {
                excerpts.push(block);
            }
            cursor = raw.len();
            break;
        }
    }

    if cursor < raw.len() {
        cleaned.push_str(&raw[cursor..]);
    }

    let think_excerpt = if excerpts.is_empty() {
        None
    } else {
        Some(truncate_chars(&excerpts.join("\n---\n"), MAX_THINK_EXCERPT_CHARS))
    };

    (cleaned, think_excerpt)
}

pub fn hangul_ratio(text: &str) -> f32 {
    let mut hangul = 0u32;
    let mut latin = 0u32;
    for ch in text.chars() {
        if ('\u{AC00}'..='\u{D7A3}').contains(&ch) {
            hangul += 1;
        } else if ch.is_ascii_alphabetic() {
            latin += 1;
        }
    }
    let denom = hangul + latin;
    if denom == 0 {
        0.0
    } else {
        hangul as f32 / denom as f32
    }
}

fn extract_fenced_blocks(text: &str) -> Vec<&str> {
    let mut blocks = Vec::new();
    let mut cursor = 0usize;
    let bytes = text.as_bytes();

    while let Some(rel_open) = text[cursor..].find("```") {
        let open_pos = cursor + rel_open;
        let after_ticks = open_pos + 3;
        let Some(rel_nl) = text[after_ticks..].find('\n') else {
            break;
        };
        let content_start = after_ticks + rel_nl + 1;
        if let Some(rel_close) = text[content_start..].find("```") {
            let close_pos = content_start + rel_close;
            let block = text[content_start..close_pos].trim();
            if !block.is_empty() {
                blocks.push(block);
            }
            let after_close = close_pos + 3;
            cursor = if after_close < bytes.len() {
                after_close
            } else {
                bytes.len()
            };
        } else {
            break;
        }
    }

    blocks
}

fn extract_balanced_json_objects(text: &str) -> Vec<&str> {
    let mut results = Vec::new();
    let mut search_from = 0usize;

    while search_from < text.len() {
        let Some(rel_start) = text[search_from..].find('{') else {
            break;
        };
        let start_byte = search_from + rel_start;
        let mut depth = 0usize;
        let mut in_string = false;
        let mut escape = false;
        let mut closed_at = None;

        for (rel_idx, ch) in text[start_byte..].char_indices() {
            if in_string {
                if escape {
                    escape = false;
                } else if ch == '\\' {
                    escape = true;
                } else if ch == '"' {
                    in_string = false;
                }
            } else {
                match ch {
                    '"' => in_string = true,
                    '{' => depth += 1,
                    '}' => {
                        depth = depth.saturating_sub(1);
                        if depth == 0 {
                            closed_at = Some(start_byte + rel_idx + 1);
                            break;
                        }
                    }
                    _ => {}
                }
            }
        }

        if let Some(end_byte) = closed_at {
            results.push(&text[start_byte..end_byte]);
            search_from = end_byte;
        } else {
            // Unclosed brace in surrounding prose; retry past it.
            search_from = start_byte + 1;
        }
    }

    results
}

fn pick_json_object<'a>(candidates: &[&'a str]) -> Option<&'a str> {
    let mut first_object: Option<&'a str> = None;
    for &candidate in candidates {
        if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(candidate) {
            if map.contains_key("corner") {
                return Some(candidate);
            }
            if first_object.is_none() {
                first_object = Some(candidate);
            }
        }
    }
    first_object.or_else(|| candidates.first().copied())
}

fn extract_json_object(cleaned: &str) -> Result<&str> {
    let fenced_blocks = extract_fenced_blocks(cleaned);
    let mut fenced_candidates = Vec::new();
    for block in fenced_blocks {
        fenced_candidates.extend(extract_balanced_json_objects(block));
    }
    if let Some(found) = pick_json_object(&fenced_candidates) {
        if serde_json::from_str::<Value>(found).is_ok() {
            return Ok(found);
        }
    }

    let raw_candidates = extract_balanced_json_objects(cleaned);
    if let Some(found) = pick_json_object(&raw_candidates) {
        return Ok(found);
    }

    fenced_candidates
        .first()
        .copied()
        .ok_or(CoachError::NoJsonFound)
}

fn validate_points(
    section: &str,
    points: &[EvidencedPoint],
    valid_event_ids: &HashSet<String>,
) -> Result<()> {
    if points.is_empty() {
        return Err(CoachError::IncompleteReport(format!(
            "{section} must not be empty"
        )));
    }
    for point in points {
        if point.title_ko.trim().is_empty()
            || point.detail_ko.trim().is_empty()
            || point.solution_ko.trim().is_empty()
        {
            return Err(CoachError::IncompleteReport(format!(
                "{section} contains an item with empty Korean text fields"
            )));
        }
        if point.event_ids.is_empty() {
            return Err(CoachError::InvalidReference(format!(
                "{section} ('{}') must reference at least one event_id",
                point.title_ko
            )));
        }
        for event_id in &point.event_ids {
            if !valid_event_ids.contains(event_id) {
                return Err(CoachError::InvalidReference(format!(
                    "{section} ('{}') references unknown event_id '{event_id}'",
                    point.title_ko
                )));
            }
        }
    }
    Ok(())
}

fn collect_korean_prose(report: &CornerCoachingReport) -> String {
    let mut buf = String::new();
    let mut push = |s: &str| {
        if !s.trim().is_empty() {
            if !buf.is_empty() {
                buf.push(' ');
            }
            buf.push_str(s.trim());
        }
    };

    push(&report.summary_ko);
    push(&report.offense_review_ko);
    push(&report.defense_review_ko);
    for point in report.strengths.iter().chain(report.weaknesses.iter()) {
        push(&point.title_ko);
        push(&point.detail_ko);
        push(&point.solution_ko);
    }
    for drill in &report.drills {
        push(&drill.name_ko);
        push(&drill.focus_ko);
    }
    for mission in &report.missions {
        push(&mission.title_ko);
    }
    if let Some(plan) = &report.tactical_plan {
        push(&plan.fighter_style_ko);
        push(&plan.vs_opponent_edge_ko);
        push(&plan.vs_opponent_risk_ko);
        push(&plan.range_plan_ko);
        push(&plan.priority_cue_ko);
    }
    for note in &report.round_notes {
        push(&note.focus_tag);
        push(&note.summary_ko);
        push(&note.adjustment_ko);
    }

    buf
}

pub fn extract_and_validate_corner_report(
    raw: &str,
    corner: Corner,
    valid_event_ids: &HashSet<String>,
    valid_catalog_ids: &HashSet<String>,
    min_hangul_ratio: f32,
) -> Result<(CornerCoachingReport, Option<String>)> {
    let (cleaned, think_excerpt) = strip_think_blocks(raw);
    let json_slice = extract_json_object(&cleaned)?;
    let report: CornerCoachingReport = serde_json::from_str(json_slice)?;

    if report.corner != corner {
        return Err(CoachError::CornerMismatch {
            expected: corner,
            actual: report.corner,
        });
    }

    if report.summary_ko.trim().is_empty() {
        return Err(CoachError::IncompleteReport(
            "summary_ko must not be empty".to_string(),
        ));
    }
    if report.offense_review_ko.trim().is_empty() {
        return Err(CoachError::IncompleteReport(
            "offense_review_ko must not be empty".to_string(),
        ));
    }
    if report.defense_review_ko.trim().is_empty() {
        return Err(CoachError::IncompleteReport(
            "defense_review_ko must not be empty".to_string(),
        ));
    }

    validate_points("strengths", &report.strengths, valid_event_ids)?;
    validate_points("weaknesses", &report.weaknesses, valid_event_ids)?;

    if report.drills.is_empty() {
        return Err(CoachError::IncompleteReport(
            "drills must not be empty".to_string(),
        ));
    }
    for drill in &report.drills {
        if drill.name_ko.trim().is_empty() || drill.focus_ko.trim().is_empty() {
            return Err(CoachError::IncompleteReport(
                "each drill must have non-empty name_ko and focus_ko".to_string(),
            ));
        }
    }

    if report.missions.is_empty() {
        return Err(CoachError::IncompleteReport(
            "missions must not be empty".to_string(),
        ));
    }
    for mission in &report.missions {
        if mission.metric_key.trim().is_empty() || mission.title_ko.trim().is_empty() {
            return Err(CoachError::IncompleteReport(
                "each mission must have non-empty metric_key and title_ko".to_string(),
            ));
        }
    }

    for catalog_id in &report.role_model_ids {
        if !valid_catalog_ids.contains(catalog_id) {
            return Err(CoachError::InvalidReference(format!(
                "role_model_ids references unknown catalog_id '{catalog_id}'"
            )));
        }
    }

    let prose = collect_korean_prose(&report);
    let ratio = hangul_ratio(&prose);
    if ratio < min_hangul_ratio {
        return Err(CoachError::LowHangulRatio {
            ratio,
            min: min_hangul_ratio,
        });
    }

    Ok((report, think_excerpt))
}

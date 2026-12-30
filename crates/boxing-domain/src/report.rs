use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::session::Corner;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MissionOperator {
    Lte,
    Gte,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoundCoachingNote {
    pub round_label: String,
    pub focus_tag: String,
    pub summary_ko: String,
    pub adjustment_ko: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TacticalMatchupPlan {
    pub fighter_style_ko: String,
    pub vs_opponent_edge_ko: String,
    pub vs_opponent_risk_ko: String,
    pub range_plan_ko: String,
    pub priority_cue_ko: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CornerCoachingReport {
    pub corner: Corner,
    pub summary_ko: String,
    pub offense_review_ko: String,
    pub defense_review_ko: String,
    pub strengths: Vec<EvidencedPoint>,
    pub weaknesses: Vec<EvidencedPoint>,
    pub drills: Vec<DrillPrescription>,
    pub missions: Vec<MissionSpec>,
    pub role_model_ids: Vec<String>,
    #[serde(default)]
    pub tactical_plan: Option<TacticalMatchupPlan>,
    #[serde(default)]
    pub round_notes: Vec<RoundCoachingNote>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvidencedPoint {
    pub title_ko: String,
    pub detail_ko: String,
    pub solution_ko: String,
    pub event_ids: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DrillPrescription {
    pub category: String,
    pub name_ko: String,
    pub sets_rounds: String,
    pub focus_ko: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MissionSpec {
    pub title_ko: String,
    pub metric_key: String,
    pub operator: MissionOperator,
    pub target_value: f32,
    pub baseline_value: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoachingReportV1 {
    pub schema_version: u16,
    pub red: CornerCoachingReport,
    pub blue: CornerCoachingReport,
}

fn validate_corner_refs(
    corner_label: &str,
    report: &CornerCoachingReport,
    valid_event_ids: &HashSet<String>,
    valid_catalog_ids: &HashSet<String>,
    errors: &mut Vec<String>,
) {
    for (section, points) in [
        ("strengths", report.strengths.as_slice()),
        ("weaknesses", report.weaknesses.as_slice()),
    ] {
        for point in points {
            if point.event_ids.is_empty() {
                errors.push(format!(
                    "{corner_label}.{section} ('{}'): evidenced point must reference at least one event_id",
                    point.title_ko
                ));
                continue;
            }
            for event_id in &point.event_ids {
                if !valid_event_ids.contains(event_id) {
                    errors.push(format!(
                        "{corner_label}.{section} ('{}'): unknown event_id '{event_id}'",
                        point.title_ko
                    ));
                }
            }
        }
    }

    for catalog_id in &report.role_model_ids {
        if !valid_catalog_ids.contains(catalog_id) {
            errors.push(format!(
                "{corner_label}.role_model_ids: unknown catalog_id '{catalog_id}'"
            ));
        }
    }
}

pub fn validate_report_refs(
    report: &CoachingReportV1,
    valid_event_ids: &HashSet<String>,
    valid_catalog_ids: &HashSet<String>,
) -> Result<(), Vec<String>> {
    let mut errors = Vec::new();
    validate_corner_refs(
        "red",
        &report.red,
        valid_event_ids,
        valid_catalog_ids,
        &mut errors,
    );
    validate_corner_refs(
        "blue",
        &report.blue,
        valid_event_ids,
        valid_catalog_ids,
        &mut errors,
    );

    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

use std::collections::HashSet;

use boxing_domain::{CoachingReportV1, Corner, CornerCoachingReport};
use serde::{Deserialize, Serialize};

use crate::parser::{extract_and_validate_corner_report, DEFAULT_MIN_HANGUL_RATIO};
use crate::provider::{CoachProvider, CornerCoachRequest, DEFAULT_INITIAL_TEMPERATURE};
use crate::rule_coach::DeterministicRuleCoach;
use crate::CoachError;

const DEFAULT_MAX_RETRIES: usize = 2;
const RULE_COACH_PROVIDER_ID: &str = "rule_coach";
const RULE_COACH_MODEL_NAME: &str = "deterministic-rule-v1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrchestratedReport {
    pub report: CoachingReportV1,
    pub used_provider_id: String,
    pub used_model: String,
    pub think_excerpt: Option<String>,
    pub fell_back_to_rule: bool,
    pub language_check_passed: bool,
}

pub struct CoachOrchestrator {
    pub min_hangul_ratio: f32,
    pub max_retries: usize,
}

impl Default for CoachOrchestrator {
    fn default() -> Self {
        Self {
            min_hangul_ratio: DEFAULT_MIN_HANGUL_RATIO,
            max_retries: DEFAULT_MAX_RETRIES,
        }
    }
}

fn is_retryable_output_error(err: &CoachError) -> bool {
    matches!(
        err,
        CoachError::NoJsonFound
            | CoachError::JsonParse(_)
            | CoachError::CornerMismatch { .. }
            | CoachError::IncompleteReport(_)
            | CoachError::InvalidReference(_)
            | CoachError::LowHangulRatio { .. }
    )
}

impl CoachOrchestrator {
    pub fn new() -> Self {
        Self::default()
    }

    async fn run_corner_pass(
        &self,
        provider: &dyn CoachProvider,
        corner: Corner,
        req: &CornerCoachRequest,
    ) -> CornerPassOutcome {
        let valid_event_ids: HashSet<String> = req.events.iter().map(|e| e.id.clone()).collect();
        let valid_catalog_ids: HashSet<String> = req
            .catalog_candidates
            .iter()
            .map(|c| c.id.clone())
            .collect();

        let initial_temp = provider.preferred_initial_temperature();
        let retry_temp = initial_temp.min(DEFAULT_INITIAL_TEMPERATURE);
        let max_attempts = 1 + self.max_retries;
        let mut saw_language_error = false;

        for attempt in 0..max_attempts {
            let temperature = if attempt == 0 {
                initial_temp
            } else {
                retry_temp
            };
            match provider.generate_corner(req, temperature).await {
                Ok(raw) => match extract_and_validate_corner_report(
                    &raw,
                    corner,
                    &valid_event_ids,
                    &valid_catalog_ids,
                    self.min_hangul_ratio,
                ) {
                    Ok((report, think_excerpt)) => {
                        return CornerPassOutcome::Success {
                            report: Box::new(report),
                            think_excerpt,
                        };
                    }
                    Err(err) if is_retryable_output_error(&err) => {
                        if matches!(err, CoachError::LowHangulRatio { .. }) {
                            saw_language_error = true;
                        }
                    }
                    Err(_) => {
                        return CornerPassOutcome::Fatal;
                    }
                },
                Err(err) if is_retryable_output_error(&err) => {
                    if matches!(err, CoachError::LowHangulRatio { .. }) {
                        saw_language_error = true;
                    }
                }
                Err(_) => {
                    // Non-retryable provider/consent/config error: fail fast to rule fallback.
                    return CornerPassOutcome::Fatal;
                }
            }
        }

        CornerPassOutcome::Failed { saw_language_error }
    }

    pub async fn generate_dual_corner(
        &self,
        provider: &dyn CoachProvider,
        red: &CornerCoachRequest,
        blue: &CornerCoachRequest,
        rule_fallback: &DeterministicRuleCoach,
    ) -> OrchestratedReport {
        let red_outcome = self.run_corner_pass(provider, Corner::Red, red).await;

        if matches!(red_outcome, CornerPassOutcome::Fatal) {
            return OrchestratedReport {
                report: rule_fallback.generate_report(red, blue),
                used_provider_id: RULE_COACH_PROVIDER_ID.to_string(),
                used_model: RULE_COACH_MODEL_NAME.to_string(),
                think_excerpt: None,
                fell_back_to_rule: true,
                language_check_passed: true,
            };
        }

        let blue_outcome = self.run_corner_pass(provider, Corner::Blue, blue).await;

        let fallback_needed = !matches!(red_outcome, CornerPassOutcome::Success { .. })
            || !matches!(blue_outcome, CornerPassOutcome::Success { .. });
        let fallback_report = fallback_needed.then(|| rule_fallback.generate_report(red, blue));

        let mut think_parts = Vec::new();
        let mut fell_back_count = 0usize;
        let mut language_check_passed = true;

        let red_report = match red_outcome {
            CornerPassOutcome::Success {
                report,
                think_excerpt,
            } => {
                if let Some(excerpt) = think_excerpt {
                    think_parts.push(format!("[Red]\n{excerpt}"));
                }
                *report
            }
            CornerPassOutcome::Failed { saw_language_error } => {
                fell_back_count += 1;
                if saw_language_error {
                    language_check_passed = false;
                }
                fallback_report
                    .as_ref()
                    .expect("fallback report computed when a corner fails")
                    .red
                    .clone()
            }
            CornerPassOutcome::Fatal => unreachable!("handled above"),
        };

        let blue_report = match blue_outcome {
            CornerPassOutcome::Success {
                report,
                think_excerpt,
            } => {
                if let Some(excerpt) = think_excerpt {
                    think_parts.push(format!("[Blue]\n{excerpt}"));
                }
                *report
            }
            CornerPassOutcome::Failed { saw_language_error } => {
                fell_back_count += 1;
                if saw_language_error {
                    language_check_passed = false;
                }
                fallback_report
                    .as_ref()
                    .expect("fallback report computed when a corner fails")
                    .blue
                    .clone()
            }
            CornerPassOutcome::Fatal => {
                fell_back_count += 1;
                fallback_report
                    .as_ref()
                    .expect("fallback report computed when a corner fails")
                    .blue
                    .clone()
            }
        };

        let think_excerpt = (!think_parts.is_empty()).then(|| think_parts.join("\n---\n"));
        let (used_provider_id, used_model) = if fell_back_count == 2 {
            (
                RULE_COACH_PROVIDER_ID.to_string(),
                RULE_COACH_MODEL_NAME.to_string(),
            )
        } else {
            (
                provider.id().to_string(),
                provider.model_name().to_string(),
            )
        };

        OrchestratedReport {
            report: CoachingReportV1 {
                schema_version: 1,
                red: red_report,
                blue: blue_report,
            },
            used_provider_id,
            used_model,
            think_excerpt,
            fell_back_to_rule: fell_back_count > 0,
            language_check_passed,
        }
    }
}

enum CornerPassOutcome {
    Success {
        report: Box<CornerCoachingReport>,
        think_excerpt: Option<String>,
    },
    Failed {
        saw_language_error: bool,
    },
    Fatal,
}

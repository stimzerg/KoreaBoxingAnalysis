use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::{CoachError, Result};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoleModelEntry {
    pub id: String,
    pub boxer_name: String,
    pub style_tags: Vec<String>,
    pub skill_tags: Vec<String>,
    pub youtube_video_id: String,
    pub title: String,
    pub start_sec: u32,
    pub coaching_focus_ko: String,
    pub embed_allowed: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(transparent)]
pub struct RoleModelCatalog {
    entries: Vec<RoleModelEntry>,
}

impl RoleModelCatalog {
    pub fn from_json_str(raw: &str) -> Result<Self> {
        let entries: Vec<RoleModelEntry> =
            serde_json::from_str(raw).map_err(|e| CoachError::InvalidCatalog(e.to_string()))?;

        let mut seen = HashSet::with_capacity(entries.len());
        for entry in &entries {
            let trimmed = entry.id.trim();
            if trimmed.is_empty() {
                return Err(CoachError::InvalidCatalog(
                    "catalog entry has an empty id".to_string(),
                ));
            }
            if !seen.insert(trimmed.to_string()) {
                return Err(CoachError::InvalidCatalog(format!(
                    "duplicate catalog entry id '{trimmed}'"
                )));
            }
        }

        Ok(Self { entries })
    }

    pub fn from_entries(entries: Vec<RoleModelEntry>) -> Self {
        Self { entries }
    }

    pub fn entries(&self) -> &[RoleModelEntry] {
        &self.entries
    }

    pub fn match_tags(&self, tags: &[String], limit: usize) -> Vec<&RoleModelEntry> {
        if limit == 0 || tags.is_empty() {
            return Vec::new();
        }

        let query_tags: HashSet<String> = tags
            .iter()
            .map(|t| t.trim().to_ascii_lowercase())
            .filter(|t| !t.is_empty())
            .collect();
        if query_tags.is_empty() {
            return Vec::new();
        }

        let mut scored: Vec<(usize, usize, &RoleModelEntry)> = self
            .entries
            .iter()
            .enumerate()
            .filter_map(|(idx, entry)| {
                let skill_hits = entry
                    .skill_tags
                    .iter()
                    .filter(|t| query_tags.contains(&t.trim().to_ascii_lowercase()))
                    .count();
                let style_hits = entry
                    .style_tags
                    .iter()
                    .filter(|t| query_tags.contains(&t.trim().to_ascii_lowercase()))
                    .count();
                let score = skill_hits * 2 + style_hits;
                if score > 0 {
                    Some((score, idx, entry))
                } else {
                    None
                }
            })
            .collect();

        scored.sort_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| b.2.embed_allowed.cmp(&a.2.embed_allowed))
                .then_with(|| a.1.cmp(&b.1))
        });

        scored.into_iter().take(limit).map(|(_, _, entry)| entry).collect()
    }

    pub fn valid_ids(&self) -> HashSet<String> {
        self.entries.iter().map(|e| e.id.clone()).collect()
    }
}

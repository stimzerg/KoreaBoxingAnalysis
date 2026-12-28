use boxing_domain::DateSource;
use chrono::{DateTime, FixedOffset, NaiveDate, NaiveDateTime, Utc};
use regex::Regex;
use std::path::Path;
use std::sync::OnceLock;

const KST_OFFSET_SECS: i32 = 9 * 3600;
const MIN_VALID_YEAR: i32 = 1970;
const MAX_VALID_YEAR: i32 = 2100;

fn kst_offset() -> FixedOffset {
    FixedOffset::east_opt(KST_OFFSET_SECS).expect("valid +09:00 KST offset")
}

fn filename_date_regexes() -> &'static [Regex] {
    static REGEXES: OnceLock<Vec<Regex>> = OnceLock::new();
    REGEXES.get_or_init(|| {
        vec![
            Regex::new(r"(\d{4})-(\d{2})-(\d{2})[ _]\d{2}-\d{2}-\d{2}").expect("valid regex"),
            Regex::new(r"(\d{4})-(\d{2})-(\d{2})").expect("valid regex"),
            Regex::new(r"(\d{4})\.(\d{2})\.(\d{2})").expect("valid regex"),
            Regex::new(r"(\d{4})(\d{2})(\d{2})").expect("valid regex"),
        ]
    })
}

fn parse_creation_time_to_kst(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }

    let kst = kst_offset();
    if let Ok(dt) = DateTime::parse_from_rfc3339(trimmed) {
        return Some(dt.with_timezone(&kst).format("%Y-%m-%d").to_string());
    }

    let without_z = trimmed.strip_suffix('Z').unwrap_or(trimmed);
    for fmt in [
        "%Y-%m-%d %H:%M:%S%.f",
        "%Y-%m-%dT%H:%M:%S%.f",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S",
    ] {
        if let Ok(naive) = NaiveDateTime::parse_from_str(without_z, fmt) {
            let utc = DateTime::<Utc>::from_naive_utc_and_offset(naive, Utc);
            return Some(utc.with_timezone(&kst).format("%Y-%m-%d").to_string());
        }
    }

    None
}

fn has_digit_boundary(text: &str, start: usize, end: usize) -> bool {
    let prev_is_digit = text[..start]
        .chars()
        .next_back()
        .is_some_and(|c| c.is_ascii_digit());
    let next_is_digit = text[end..]
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_digit());
    !prev_is_digit && !next_is_digit
}

fn extract_date_from_text(text: &str) -> Option<String> {
    for re in filename_date_regexes() {
        let mut offset = 0;
        while offset <= text.len() {
            let Some(caps) = re.captures_at(text, offset) else {
                break;
            };
            let full = caps.get(0)?;
            if has_digit_boundary(text, full.start(), full.end()) {
                let year: i32 = caps.get(1)?.as_str().parse().ok()?;
                let month: u32 = caps.get(2)?.as_str().parse().ok()?;
                let day: u32 = caps.get(3)?.as_str().parse().ok()?;
                if (MIN_VALID_YEAR..=MAX_VALID_YEAR).contains(&year)
                    && NaiveDate::from_ymd_opt(year, month, day).is_some()
                {
                    return Some(format!("{year:04}-{month:02}-{day:02}"));
                }
            }
            let step = text[full.start()..]
                .chars()
                .next()
                .map_or(1, char::len_utf8);
            offset = full.start() + step;
        }
    }
    None
}

fn format_unix_kst(unix_secs: i64) -> Option<String> {
    let kst = kst_offset();
    DateTime::<Utc>::from_timestamp(unix_secs, 0)
        .map(|dt| dt.with_timezone(&kst).format("%Y-%m-%d").to_string())
}

/// Resolves the recorded date (`YYYY-MM-DD` in KST +09:00) using priority:
/// 1. container `creation_time` metadata (KST)
/// 2. filename date patterns (`YYYY-MM-DD[ _]HH-MM-SS`, `YYYY-MM-DD`, `YYYY.MM.DD`, `YYYYMMDD`)
/// 3. file `mtime` (KST)
/// 4. current KST date as fallback
pub fn resolve_recorded_date(
    creation_time: Option<&str>,
    file_path: &Path,
    mtime_unix: Option<i64>,
) -> (String, DateSource) {
    if let Some(date) = creation_time.and_then(parse_creation_time_to_kst) {
        return (date, DateSource::Metadata);
    }

    let name = file_path
        .file_stem()
        .or_else(|| file_path.file_name())
        .map(|s| s.to_string_lossy());
    if let Some(date) = name.as_deref().and_then(extract_date_from_text) {
        return (date, DateSource::Filename);
    }

    if let Some(date) = mtime_unix.and_then(format_unix_kst) {
        return (date, DateSource::Mtime);
    }

    let today = Utc::now()
        .with_timezone(&kst_offset())
        .format("%Y-%m-%d")
        .to_string();
    (today, DateSource::Mtime)
}

-- Phase 1 initial schema (SQLite WAL, PostgreSQL-compatible tenant_id design).
-- All major tables include tenant_id TEXT NOT NULL DEFAULT 'local'.

CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL DEFAULT 'local',
    email TEXT,
    display_name TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'member' CHECK (role IN ('member', 'coach', 'admin')),
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS boxer_profiles (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL DEFAULT 'local',
    owner_user_id TEXT REFERENCES users(id),
    name TEXT NOT NULL,
    stance TEXT NOT NULL DEFAULT 'unknown' CHECK (stance IN ('orthodox', 'southpaw', 'unknown')),
    weight_class TEXT,
    notes TEXT,
    is_anonymous INTEGER NOT NULL DEFAULT 0 CHECK (is_anonymous IN (0, 1)),
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS ring_presets (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL DEFAULT 'local',
    name TEXT NOT NULL,
    corners_json TEXT NOT NULL,
    roi_polygon_json TEXT,
    ring_width_m REAL NOT NULL DEFAULT 5.5,
    ring_height_m REAL NOT NULL DEFAULT 5.5,
    red_post_json TEXT NOT NULL,
    blue_post_json TEXT NOT NULL,
    timer_fingerprint_blob BLOB,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS sparring_sessions (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL DEFAULT 'local',
    owner_user_id TEXT REFERENCES users(id),
    video_path TEXT NOT NULL,
    proxy_path TEXT,
    video_hash TEXT,
    recorded_date TEXT NOT NULL,
    date_source TEXT NOT NULL CHECK (date_source IN ('metadata', 'filename', 'mtime', 'manual')),
    duration_ms INTEGER NOT NULL DEFAULT 0,
    fps REAL NOT NULL DEFAULT 0.0,
    width INTEGER NOT NULL DEFAULT 0,
    height INTEGER NOT NULL DEFAULT 0,
    red_profile_id TEXT REFERENCES boxer_profiles(id),
    blue_profile_id TEXT REFERENCES boxer_profiles(id),
    red_display_name TEXT NOT NULL DEFAULT '홍프로',
    blue_display_name TEXT NOT NULL DEFAULT '청프로',
    primary_corner TEXT CHECK (primary_corner IS NULL OR primary_corner IN ('red', 'blue')),
    ring_preset_id TEXT REFERENCES ring_presets(id),
    calibration_json TEXT,
    pose_cache_path TEXT,
    pose_model_id TEXT,
    status TEXT NOT NULL DEFAULT 'registered',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_sparring_sessions_tenant_date
    ON sparring_sessions (tenant_id, recorded_date);

CREATE TABLE IF NOT EXISTS rounds (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL DEFAULT 'local',
    session_id TEXT NOT NULL REFERENCES sparring_sessions(id) ON DELETE CASCADE,
    round_number INTEGER NOT NULL,
    label TEXT NOT NULL,
    start_ms INTEGER NOT NULL,
    end_ms INTEGER NOT NULL,
    is_partial INTEGER NOT NULL DEFAULT 0 CHECK (is_partial IN (0, 1)),
    detect_source TEXT NOT NULL,
    confidence REAL NOT NULL DEFAULT 0.0,
    corner_swapped INTEGER NOT NULL DEFAULT 0 CHECK (corner_swapped IN (0, 1))
);

CREATE INDEX IF NOT EXISTS idx_rounds_session_number
    ON rounds (session_id, round_number);

CREATE TABLE IF NOT EXISTS round_metrics (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL DEFAULT 'local',
    round_id TEXT NOT NULL REFERENCES rounds(id) ON DELETE CASCADE,
    corner TEXT NOT NULL CHECK (corner IN ('red', 'blue')),
    punch_total INTEGER NOT NULL DEFAULT 0,
    punches_per_min REAL NOT NULL DEFAULT 0.0,
    punch_breakdown_json TEXT NOT NULL,
    wrist_speed_avg_mps REAL NOT NULL DEFAULT 0.0,
    wrist_speed_max_mps REAL NOT NULL DEFAULT 0.0,
    speed_unit TEXT NOT NULL DEFAULT 'm/s',
    distance_moved_m REAL NOT NULL DEFAULT 0.0,
    center_control_pct REAL NOT NULL DEFAULT 0.0,
    range_dist_json TEXT NOT NULL,
    guard_keep_pct REAL NOT NULL DEFAULT 0.0,
    guard_drop_count INTEGER NOT NULL DEFAULT 0,
    recoil_avg_ms REAL NOT NULL DEFAULT 0.0,
    slip_weave_count INTEGER NOT NULL DEFAULT 0,
    near_exchange_rate REAL NOT NULL DEFAULT 0.0,
    fatigue_delta_pct REAL,
    offense_score REAL NOT NULL DEFAULT 0.0,
    defense_score REAL NOT NULL DEFAULT 0.0,
    total_score REAL NOT NULL DEFAULT 0.0,
    score_breakdown_json TEXT NOT NULL,
    confidence TEXT NOT NULL CHECK (confidence IN ('high', 'medium', 'low')),
    UNIQUE (round_id, corner)
);

CREATE TABLE IF NOT EXISTS key_events (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL DEFAULT 'local',
    session_id TEXT NOT NULL REFERENCES sparring_sessions(id) ON DELETE CASCADE,
    round_id TEXT NOT NULL REFERENCES rounds(id) ON DELETE CASCADE,
    corner TEXT NOT NULL CHECK (corner IN ('red', 'blue')),
    event_type TEXT NOT NULL,
    start_ms INTEGER NOT NULL,
    end_ms INTEGER NOT NULL,
    peak_ms INTEGER NOT NULL,
    metric_value REAL NOT NULL,
    severity TEXT NOT NULL,
    summary_hint TEXT NOT NULL,
    keyframe_path TEXT
);

CREATE INDEX IF NOT EXISTS idx_key_events_session_round
    ON key_events (session_id, round_id);

CREATE TABLE IF NOT EXISTS coaching_reports (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL DEFAULT 'local',
    session_id TEXT NOT NULL REFERENCES sparring_sessions(id) ON DELETE CASCADE,
    provider_id TEXT NOT NULL,
    model_name TEXT NOT NULL,
    inference_params_json TEXT NOT NULL DEFAULT '{}',
    raw_think_excerpt TEXT,
    report_json TEXT NOT NULL,
    language_check_passed INTEGER NOT NULL DEFAULT 1 CHECK (language_check_passed IN (0, 1)),
    is_active INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1)),
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_coaching_reports_session_active
    ON coaching_reports (session_id, is_active);

CREATE TABLE IF NOT EXISTS training_missions (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL DEFAULT 'local',
    session_id TEXT NOT NULL REFERENCES sparring_sessions(id) ON DELETE CASCADE,
    profile_id TEXT NOT NULL REFERENCES boxer_profiles(id),
    corner TEXT NOT NULL CHECK (corner IN ('red', 'blue')),
    title TEXT NOT NULL,
    metric_key TEXT NOT NULL,
    operator TEXT NOT NULL CHECK (operator IN ('<=', '>=')),
    target_value REAL NOT NULL,
    baseline_value REAL NOT NULL,
    eval_session_id TEXT REFERENCES sparring_sessions(id),
    eval_value REAL,
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'achieved', 'partial', 'missed')),
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_training_missions_profile_status
    ON training_missions (profile_id, status);

CREATE TABLE IF NOT EXISTS role_model_catalog (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL DEFAULT 'local',
    boxer_name TEXT NOT NULL,
    style_tags_json TEXT NOT NULL DEFAULT '[]',
    skill_tags_json TEXT NOT NULL DEFAULT '[]',
    youtube_video_id TEXT NOT NULL,
    title TEXT NOT NULL,
    start_sec INTEGER NOT NULL DEFAULT 0,
    coaching_focus_ko TEXT NOT NULL,
    embed_allowed INTEGER NOT NULL DEFAULT 1 CHECK (embed_allowed IN (0, 1)),
    last_verified_at TEXT
);

-- Stores ONLY OS keyring references (secret_ref); plaintext API keys are forbidden.
CREATE TABLE IF NOT EXISTS ai_provider_configs (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL DEFAULT 'local',
    provider_type TEXT NOT NULL,
    display_name TEXT NOT NULL,
    base_url TEXT,
    default_model TEXT,
    supports_vision INTEGER NOT NULL DEFAULT 0 CHECK (supports_vision IN (0, 1)),
    default_params_json TEXT NOT NULL DEFAULT '{}',
    secret_ref TEXT,
    enabled INTEGER NOT NULL DEFAULT 1 CHECK (enabled IN (0, 1)),
    priority INTEGER NOT NULL DEFAULT 100,
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Default local tenant seeds.
INSERT OR IGNORE INTO users (id, tenant_id, email, display_name, role)
VALUES ('local-user', 'local', NULL, '로컬 사용자', 'admin');

INSERT OR IGNORE INTO boxer_profiles (id, tenant_id, owner_user_id, name, stance, is_anonymous)
VALUES ('default-red', 'local', 'local-user', '홍프로', 'unknown', 1);

INSERT OR IGNORE INTO boxer_profiles (id, tenant_id, owner_user_id, name, stance, is_anonymous)
VALUES ('default-blue', 'local', 'local-user', '청프로', 'unknown', 1);

-- Phase 11 performance indexes for calendar, missions, and event lookups.
CREATE INDEX IF NOT EXISTS idx_training_missions_session_status
    ON training_missions (session_id, status);

CREATE INDEX IF NOT EXISTS idx_key_events_session_start
    ON key_events (session_id, start_ms, peak_ms);

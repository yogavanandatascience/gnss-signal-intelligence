CREATE INDEX IF NOT EXISTS idx_observations_time
ON gnss_observations(time);

CREATE INDEX IF NOT EXISTS idx_observations_label
ON gnss_observations(label);

CREATE INDEX IF NOT EXISTS idx_observations_group
ON gnss_observations(group_id);

CREATE INDEX IF NOT EXISTS idx_windows_recording
ON window_metadata(recording_id);

CREATE INDEX IF NOT EXISTS idx_windows_group
ON window_metadata(group_id);

CREATE INDEX IF NOT EXISTS idx_windows_label
ON window_metadata(label);

CREATE INDEX IF NOT EXISTS idx_events_recording
ON attack_events(recording_id);

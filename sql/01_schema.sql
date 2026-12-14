BEGIN;

CREATE TABLE IF NOT EXISTS recordings (
    recording_id TEXT PRIMARY KEY,
    scenario_id TEXT NOT NULL,
    attack_type TEXT NOT NULL,
    metadata_attack_type TEXT,
    rover_state TEXT,
    date DATE,
    rf_rows INTEGER,
    start_time TIMESTAMP,
    end_time TIMESTAMP,
    invalid_timestamps INTEGER,
    duplicate_timestamps INTEGER,
    block_01 TEXT,
    block_02 TEXT,
    has_pvt BOOLEAN,
    has_rinex BOOLEAN
);

CREATE TABLE IF NOT EXISTS gnss_observations (
    observation_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    time TIMESTAMP NOT NULL,
    "agcCnt_01" DOUBLE PRECISION,
    "agcCnt_02" DOUBLE PRECISION,
    "noisePerMS_01" DOUBLE PRECISION,
    "noisePerMS_02" DOUBLE PRECISION,
    "magI_01" DOUBLE PRECISION,
    "magI_02" DOUBLE PRECISION,
    "magQ_01" DOUBLE PRECISION,
    "magQ_02" DOUBLE PRECISION,
    "ofsI_01" DOUBLE PRECISION,
    "ofsI_02" DOUBLE PRECISION,
    "ofsQ_01" DOUBLE PRECISION,
    "ofsQ_02" DOUBLE PRECISION,
    "jamInd_01" DOUBLE PRECISION,
    "jamInd_02" DOUBLE PRECISION,
    "jammingState_01" DOUBLE PRECISION,
    "jammingState_02" DOUBLE PRECISION,
    "fixType" INTEGER,
    "numSV" INTEGER,
    "hAcc" DOUBLE PRECISION,
    "vAcc" DOUBLE PRECISION,
    "pDOP" DOUBLE PRECISION,
    "sAcc" DOUBLE PRECISION,
    "tAcc" DOUBLE PRECISION,
    recording_id TEXT NOT NULL REFERENCES recordings(recording_id),
    scenario_id TEXT NOT NULL,
    group_id TEXT NOT NULL,
    label TEXT NOT NULL,
    rover_state TEXT,
    observed_satellites DOUBLE PRECISION,
    "snr_L1_mean" DOUBLE PRECISION,
    "snr_L1_std" DOUBLE PRECISION,
    "snr_L1_min" DOUBLE PRECISION,
    "snr_L2_mean" DOUBLE PRECISION,
    "snr_L2_std" DOUBLE PRECISION,
    "doppler_L1_std" DOUBLE PRECISION,
    "doppler_L2_std" DOUBLE PRECISION,
    "snr_L2_coverage" DOUBLE PRECISION,
    UNIQUE (recording_id, time)
);

CREATE TABLE IF NOT EXISTS attack_events (
    event_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    recording_id TEXT NOT NULL REFERENCES recordings(recording_id),
    scenario_id TEXT,
    event_time_utc TIMESTAMPTZ,
    event TEXT
);

CREATE TABLE IF NOT EXISTS window_metadata (
    window_id BIGINT PRIMARY KEY,
    recording_id TEXT NOT NULL REFERENCES recordings(recording_id),
    group_id TEXT NOT NULL,
    scenario_id TEXT NOT NULL,
    label TEXT NOT NULL,
    start_time TIMESTAMP NOT NULL,
    end_time TIMESTAMP NOT NULL,
    "jamInd_01_max" DOUBLE PRECISION,
    "jamInd_02_max" DOUBLE PRECISION,
    "jammingState_01_max" DOUBLE PRECISION,
    "jammingState_02_max" DOUBLE PRECISION,
    CHECK (end_time >= start_time)
);

CREATE TABLE IF NOT EXISTS ml_features (
    window_id BIGINT PRIMARY KEY REFERENCES window_metadata(window_id),
    features JSONB NOT NULL
);

COMMIT;

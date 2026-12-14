
-- 1. Interference class distribution

SELECT
    label,
    COUNT(*) AS observations,
    COUNT(DISTINCT recording_id) AS recordings,
    COUNT(DISTINCT group_id) AS scenario_groups,
    ROUND(
        100.0 * COUNT(*) / SUM(COUNT(*)) OVER (),
        2
    ) AS percentage
FROM gnss_observations
GROUP BY label
ORDER BY observations DESC;


-- 2. RF characteristics by interference category

SELECT
    label,
    ROUND(AVG("agcCnt_01")::numeric, 2) AS avg_agc,
    ROUND(AVG("noisePerMS_01")::numeric, 2) AS avg_noise,
    ROUND(AVG("jamInd_01")::numeric, 2) AS avg_jamming,
    ROUND(AVG("snr_L1_mean")::numeric, 2) AS avg_snr
FROM gnss_observations
GROUP BY label;


-- 3. Navigation quality under interference

SELECT
    label,
    ROUND(AVG("numSV")::numeric, 2) AS avg_satellites,
    ROUND(AVG("hAcc")::numeric, 2) AS avg_horizontal_accuracy,
    ROUND(AVG("vAcc")::numeric, 2) AS avg_vertical_accuracy,
    ROUND(AVG("pDOP")::numeric, 4) AS avg_pdop
FROM gnss_observations
GROUP BY label;


-- 4. Missing data quality assessment

SELECT
    label,
    COUNT(*) AS total_observations,
    ROUND(
        100.0 * COUNT(*) FILTER (
            WHERE "snr_L1_mean" IS NULL
        ) / COUNT(*), 2
    ) AS missing_snr_l1_pct,
    ROUND(
        100.0 * COUNT(*) FILTER (
            WHERE "snr_L2_mean" IS NULL
        ) / COUNT(*), 2
    ) AS missing_snr_l2_pct
FROM gnss_observations
GROUP BY label;


-- 5. Feature window distribution

SELECT
    label,
    COUNT(*) AS windows,
    COUNT(DISTINCT group_id) AS scenario_groups
FROM window_metadata
GROUP BY label
ORDER BY windows DESC;


-- 6. Recording and observation reconciliation

SELECT
    r.attack_type,
    COUNT(DISTINCT r.recording_id) AS recordings,
    COUNT(o.observation_id) AS observations
FROM recordings r
JOIN gnss_observations o
    ON r.recording_id = o.recording_id
GROUP BY r.attack_type;


-- 7. Verify ML feature dimensions

SELECT
    COUNT(*) AS feature_windows,
    MIN(feature_count) AS min_features,
    MAX(feature_count) AS max_features
FROM (
    SELECT
        window_id,
        COUNT(*) AS feature_count
    FROM ml_features
    CROSS JOIN LATERAL jsonb_object_keys(features)
    GROUP BY window_id
) AS feature_dimensions;


-- 8. Check scenario groups for conflicting class labels

SELECT
    group_id,
    COUNT(DISTINCT label) AS distinct_labels
FROM window_metadata
GROUP BY group_id
HAVING COUNT(DISTINCT label) > 1;


from sqlalchemy import text

from src.database import get_engine


def test_database_connection():

    engine = get_engine()

    try:
        with engine.connect() as conn:

            result = conn.execute(
                text("SELECT current_database()")
            ).scalar_one()

            assert result == "gnss_intelligence"

    finally:
        engine.dispose()


def test_database_row_counts():

    expected = {
        "recordings": 24,
        "gnss_observations": 44628,
        "attack_events": 66,
        "window_metadata": 1430,
        "ml_features": 1430
    }

    engine = get_engine()

    try:
        with engine.connect() as conn:

            for table, count in expected.items():

                actual = conn.execute(
                    text(f"SELECT COUNT(*) FROM {table}")
                ).scalar_one()

                assert actual == count

    finally:
        engine.dispose()


def test_ml_feature_count():

    engine = get_engine()

    try:
        with engine.connect() as conn:

            result = conn.execute(text("""
                SELECT COUNT(*)
                FROM (
                    SELECT window_id
                    FROM ml_features
                    CROSS JOIN LATERAL
                        jsonb_object_keys(features)
                    GROUP BY window_id
                    HAVING COUNT(*) <> 190
                ) AS invalid_windows
            """)).scalar_one()

            assert result == 0

    finally:
        engine.dispose()

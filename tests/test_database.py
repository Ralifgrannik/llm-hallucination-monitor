from app.database import PredictionDatabase
from app.ml.predictor import PredictionResult


def test_database_stores_hashes_instead_of_raw_text() -> None:
    database = PredictionDatabase(enabled=True, url="sqlite+pysqlite:///:memory:")
    database.initialize()
    result = PredictionResult(
        label="hallucinated",
        probability=0.75,
        model_version="test",
        latency_ms=10.0,
    )
    database.log_prediction("secret prompt", "secret response", result)

    assert database._session_factory is not None
    with database._session_factory() as session:
        from app.database import PredictionRecord

        record = session.query(PredictionRecord).one()
        assert record.prompt_hash != "secret prompt"
        assert record.response_hash != "secret response"
        assert len(record.prompt_hash) == 64
        assert record.prompt_length == len("secret prompt")
    database.close()

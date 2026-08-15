import hashlib
import logging
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import DateTime, Float, Integer, String, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

logger = logging.getLogger(__name__)


class Base(DeclarativeBase):
    pass


class PredictionRecord(Base):
    __tablename__ = "prediction_records"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC), index=True
    )
    prompt_hash: Mapped[str] = mapped_column(String(64), index=True)
    response_hash: Mapped[str] = mapped_column(String(64), index=True)
    prompt_length: Mapped[int] = mapped_column(Integer)
    response_length: Mapped[int] = mapped_column(Integer)
    label: Mapped[str] = mapped_column(String(32), index=True)
    probability: Mapped[float] = mapped_column(Float)
    model_version: Mapped[str] = mapped_column(String(64))
    latency_ms: Mapped[float] = mapped_column(Float)


class PredictionDatabase:
    """Store privacy-preserving prediction metadata; never store raw text."""

    def __init__(self, enabled: bool, url: str) -> None:
        self.enabled = enabled
        self.url = url
        self._engine: Any | None = None
        self._session_factory: sessionmaker[Session] | None = None

    def initialize(self) -> None:
        if not self.enabled:
            return
        self._engine = create_engine(self.url, pool_pre_ping=True)
        Base.metadata.create_all(self._engine)
        self._session_factory = sessionmaker(self._engine, expire_on_commit=False)
        logger.info("Prediction metadata database initialized")

    def log_prediction(self, prompt: str, response: str, result: Any) -> None:
        if not self.enabled or self._session_factory is None:
            return
        record = PredictionRecord(
            prompt_hash=self._hash(prompt),
            response_hash=self._hash(response),
            prompt_length=len(prompt),
            response_length=len(response),
            label=result.label,
            probability=result.probability,
            model_version=result.model_version,
            latency_ms=result.latency_ms,
        )
        try:
            with self._session_factory.begin() as session:
                session.add(record)
        except Exception:
            logger.exception("Unable to persist prediction metadata")

    def close(self) -> None:
        if self._engine is not None:
            self._engine.dispose()

    @staticmethod
    def _hash(value: str) -> str:
        return hashlib.sha256(value.encode("utf-8")).hexdigest()

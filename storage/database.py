"""SQLAlchemy database layer for storing speeding infractions."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    Column,
    DateTime,
    Float,
    Index,
    Integer,
    String,
    create_engine,
)
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker


class Base(DeclarativeBase):
    pass


class Infraction(Base):
    __tablename__ = "infractions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, nullable=False, index=True)
    speed_mph = Column(Float, nullable=False)
    speed_limit = Column(Integer, nullable=False, default=25)
    overspeed_mph = Column(Float, nullable=False)
    tier = Column(String, nullable=False, index=True)  # tier1/tier2/tier3/extreme
    plate_text = Column(String, index=True)
    plate_confidence = Column(Float)
    vehicle_class = Column(String)
    direction = Column(String)
    video_path = Column(String)
    plate_img_path = Column(String)
    vehicle_img_path = Column(String)
    face_img_path = Column(String)
    created_at = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (Index("ix_tier_timestamp", "tier", "timestamp"),)


class InfractionStore:
    def __init__(self, db_path: str):
        url = f"sqlite:///{db_path}"
        self._engine = create_engine(url, connect_args={"check_same_thread": False})
        Base.metadata.create_all(self._engine)
        self._Session = sessionmaker(bind=self._engine)

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def save(
        self,
        timestamp: datetime,
        speed_mph: float,
        speed_limit: int,
        tier: str,
        vehicle_class: str = "",
        direction: str = "",
        plate_text: str = "",
        plate_confidence: float = 0.0,
        video_path: str = "",
        plate_img_path: str = "",
        vehicle_img_path: str = "",
        face_img_path: str = "",
    ) -> int:
        rec = Infraction(
            timestamp=timestamp,
            speed_mph=round(speed_mph, 1),
            speed_limit=speed_limit,
            overspeed_mph=round(speed_mph - speed_limit, 1),
            tier=tier,
            vehicle_class=vehicle_class,
            direction=direction,
            plate_text=plate_text or None,
            plate_confidence=plate_confidence or None,
            video_path=video_path or None,
            plate_img_path=plate_img_path or None,
            vehicle_img_path=vehicle_img_path or None,
            face_img_path=face_img_path or None,
        )
        with self._Session() as session:
            session.add(rec)
            session.commit()
            return rec.id

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def get_all(self, tier: str | None = None, limit: int = 200) -> list[Infraction]:
        with self._Session() as session:
            q = session.query(Infraction)
            if tier:
                q = q.filter(Infraction.tier == tier)
            return q.order_by(Infraction.timestamp.desc()).limit(limit).all()

    def get_by_id(self, infraction_id: int) -> Infraction | None:
        with self._Session() as session:
            return session.get(Infraction, infraction_id)

    def tier_counts(self) -> dict[str, int]:
        with self._Session() as session:
            rows = session.query(Infraction.tier, Infraction.id).all()
        counts: dict[str, int] = {"tier1": 0, "tier2": 0, "tier3": 0, "extreme": 0}
        for tier, _ in rows:
            if tier in counts:
                counts[tier] += 1
        return counts

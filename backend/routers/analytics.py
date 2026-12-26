"""Analytics + alerts endpoints (all computed from the database)."""
from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from backend.auth import require_user
from backend.database import get_db
from backend.models import Sample, User
from backend.services import analytics_service as svc

router = APIRouter(prefix="/api/analytics", tags=["analytics"])


@router.get("/overview")
def overview(db: Annotated[Session, Depends(get_db)], user: Annotated[User, Depends(require_user)]):
    return svc.overview(db, user.id)


@router.get("/distribution")
def distribution(db: Annotated[Session, Depends(get_db)], user: Annotated[User, Depends(require_user)],
                 location: str | None = None):
    return svc.distribution(db, user.id, location)


@router.get("/timeseries")
def timeseries(db: Annotated[Session, Depends(get_db)], user: Annotated[User, Depends(require_user)],
               location: str | None = None, limit: int = Query(60, ge=2, le=500)):
    return svc.timeseries(db, user.id, location, limit)


@router.get("/confidence")
def confidence(db: Annotated[Session, Depends(get_db)], user: Annotated[User, Depends(require_user)],
               bins: int = Query(10, ge=4, le=25)):
    return svc.confidence_histogram(db, user.id, bins)


@router.get("/recurring-unknowns")
def recurring(db: Annotated[Session, Depends(get_db)], user: Annotated[User, Depends(require_user)],
              limit: int = Query(60, ge=2, le=500)):
    return svc.recurring_unknowns(db, user.id, limit)


@router.get("/compare")
def compare(db: Annotated[Session, Depends(get_db)], user: Annotated[User, Depends(require_user)],
            a: str, b: str):
    sa = db.query(Sample).filter(Sample.created_by_id == user.id, Sample.sample_id == a, Sample.status == "completed").first()
    sb = db.query(Sample).filter(Sample.created_by_id == user.id, Sample.sample_id == b, Sample.status == "completed").first()
    if not sa or not sb:
        raise HTTPException(404, detail={"code": "not_found", "message": "One or both samples not found / not completed."})
    return svc.compare_samples(db, sa, sb)


@router.get("/alerts")
def alerts(db: Annotated[Session, Depends(get_db)], user: Annotated[User, Depends(require_user)]):
    return {"items": svc.alerts(db, user.id)}

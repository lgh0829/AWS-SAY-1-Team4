from fastapi import APIRouter, HTTPException
from typing import List, Optional
from app.service import db
from app.model.schema import AnalysisResponse

router = APIRouter(prefix="/api/v1/analysis", tags=["analysis"])

@router.get("/{study_uid}", response_model=AnalysisResponse)
async def get_analysis(study_uid: str):
    """특정 study_uid의 분석 결과 조회"""
    result = db.get_full_result(study_uid)
    if not result:
        raise HTTPException(status_code=404, detail="Analysis result not found")
    return result

@router.get("/", response_model=List[AnalysisResponse])
async def list_analyses(limit: int = 10, offset: int = 0):
    """분석 결과 목록 조회"""
    results = db.list_results(limit=limit, offset=offset)
    return results

@router.get("/search/{query}", response_model=List[AnalysisResponse])
async def search_analyses(
    query: str,
    label: Optional[str] = None,
    min_confidence: Optional[float] = None
):
    """분석 결과 검색"""
    results = db.search_results(
        query=query,
        label=label,
        min_confidence=min_confidence
    )
    return results

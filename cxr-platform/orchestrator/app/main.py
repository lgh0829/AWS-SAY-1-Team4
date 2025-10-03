from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from app.api import webhook
from app.service import db
import logging

logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

app = FastAPI()

# CORS 설정 추가
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 실제 운영 환경에서는 특정 도메인만 허용하도록 수정
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(webhook.router, prefix="/api/webhook", tags=["webhook"])

@app.get("/")
def read_root():
    return {"message": "Hello, FastAPI is working!"}

@app.get("/healthz")
def health_check():
    return {"status": "ok"}

@app.get("/api/v1/analysis/list")
async def get_analysis_list():
    # 모든 분석 결과 조회
    return db.list_results()

@app.get("/api/v1/analysis/{study_uid}")
async def get_analysis(study_uid: str):
    # 특정 study_uid의 분석 결과 조회
    result = db.get_full_result(study_uid)
    
    if not result:
        # 데이터가 없는 경우 404 에러
        raise HTTPException(status_code=404, detail="Analysis not found")
    
    return result

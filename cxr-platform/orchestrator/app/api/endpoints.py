from fastapi import APIRouter, HTTPException
from app.model.schema import (
    WebhookPayload,
    WebhookResponse,
    SegmentationPayload,
    SegmentationResult,
    ClassificationPayload,
    ClassificationResult
)
from app.service import pipeline
from pathlib import Path
import logging

router = APIRouter()

@router.post("/webhook", 
    response_model=WebhookResponse,
    summary="Orthanc Webhook 엔드포인트",
    description="Orthanc에서 DICOM이 저장될 때 호출되는 webhook 엔드포인트")
async def handle_webhook(payload: WebhookPayload):
    try:
        # 임시 output 디렉토리 생성
        output_dir = Path("/tmp/cxr-output")
        output_dir.mkdir(exist_ok=True)
        
        # 파이프라인 실행
        result = await pipeline.run_inference_pipeline(
            orthanc_id=payload.OrthancStudyID,
            dicom_study_uid=payload.StudyInstanceUID,
            output_dir=output_dir
        )
        return WebhookResponse(message=f"Successfully processed study {payload.StudyInstanceUID}")
    except Exception as e:
        logging.error(f"Error processing webhook: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/segment", 
    response_model=SegmentationResult,
    summary="세분화 모델 추론",
    description="이미지에 대한 세분화 모델 추론을 수행합니다.")
async def segment_image(payload: SegmentationPayload):
    try:
        # 세분화 모델 호출 로직
        result = SegmentationResult(
            mask="s3://bucket/mask.png",
            overlay="s3://bucket/overlay.png"
        )
        return result
    except Exception as e:
        logging.error(f"Error in segmentation: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/classify", 
    response_model=ClassificationResult,
    summary="분류 모델 추론",
    description="세분화된 이미지에 대한 분류 모델 추론을 수행합니다.")
async def classify_image(payload: ClassificationPayload):
    try:
        # 분류 모델 호출 로직
        result = ClassificationResult(
            class_id=1,
            class_name="pneumonia",
            confidence=0.8048970699310303,
            probabilities={
                "normal": 0.1447647213935852,
                "pneumonia": 0.8048970699310303,
                "abnormal": 0.050338245928287506
            },
            heatmap_s3_path="s3://example-bucket/heatmap.png"
        )
        return result
    except Exception as e:
        logging.error(f"Error in classification: {e}")
        raise HTTPException(status_code=500, detail=str(e))

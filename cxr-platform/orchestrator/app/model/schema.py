from pydantic import BaseModel, Field
from typing import Dict, List, Optional

class WebhookPayload(BaseModel):
    StudyInstanceUID: str
    OrthancStudyID: Optional[str] = None
    Status: Optional[str] = None
    
    class Config:
        allow_population_by_field_name = True

class WebhookResponse(BaseModel):
    message: str

class SegmentationResult(BaseModel):
    mask: str = Field(..., description="S3 URI of the segmentation mask")
    overlay: str = Field(..., description="S3 URI of the segmentation overlay")

class SegmentationPayload(BaseModel):
    image: str  # base64 인코딩된 문자열
    s3_bucket: str
    s3_prefix: str

class ClassificationPayload(BaseModel):
    primary_image: str  # base64 인코딩된 문자열
    background_image: str  # base64 인코딩된 문자열
    s3_bucket: str
    s3_prefix: str

class ClassificationResult(BaseModel):
    class_id: int = Field(..., description="분류된 클래스의 ID (예: 0=normal, 1=pneumonia, 2=abnormal)")
    class_name: str = Field(..., description="분류된 클래스의 이름")
    confidence: float = Field(..., description="예측 확신도 (0~1)")
    probabilities: Dict[str, float] = Field(..., description="각 클래스별 확률 dictionary")
    heatmap_s3_path: str = Field(..., description="XAI 히트맵 이미지의 S3 경로")
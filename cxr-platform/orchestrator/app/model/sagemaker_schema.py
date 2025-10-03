from pydantic import BaseModel, Field
from typing import Dict, Optional, List

class SegmentationResult(BaseModel):
    """SageMaker 세분화 모델의 결과"""
    mask_uri: str = Field(..., description="S3 URI of the segmentation mask")
    overlay_uri: str = Field(..., description="S3 URI of the segmentation overlay")
    lesion_area: float = Field(..., description="병변 영역의 넓이 (픽셀 수)")
    lung_area: float = Field(..., description="폐 영역의 전체 넓이 (픽셀 수)")
    lesion_ratio: float = Field(..., description="병변 영역 비율 (lesion_area / lung_area)")

class ClassificationResult(BaseModel):
    """SageMaker 분류 모델의 결과"""
    class_name: str = Field(..., description="예측된 클래스 이름 (예: normal, pneumonia, abnormal)")
    confidence: float = Field(..., description="예측 확신도 (0~1)")
    probabilities: Dict[str, float] = Field(..., description="각 클래스별 확률")
    quadrant: str = Field(..., description="병변의 사분면 코드 (예: LU, LL, RU, RL)")
    quadrant_phrase: str = Field(..., description="사분면의 설명 (예: left upper lobe)")
    qconf: float = Field(..., description="사분면 확신도")
    xai_uri: str = Field(..., description="S3 URI of the XAI heatmap")
    view: str = Field(default="PA", description="촬영 뷰 (기본값: PA)")

class ModelInferenceResponse(BaseModel):
    """전체 추론 파이프라인의 응답"""
    study_id: str = Field(..., description="DICOM StudyInstanceUID")
    instance_id: str = Field(..., description="DICOM SOPInstanceUID")
    status: str = Field(default="success", description="처리 상태")
    files: Dict[str, str] = Field(..., description="생성된 파일들의 S3 URI (raw_jpg, mask, overlay, xai 등)")
    segmentation: SegmentationResult
    classification: ClassificationResult
    metadata: Dict[str, str] = Field(default_factory=dict, description="추가 메타데이터")
    
    class Config:
        json_schema_extra = {
            "example": {
                "study_id": "1.2.3.4.5.6.7.8",
                "instance_id": "1.2.3.4.5.6.7.8.9",
                "status": "success",
                "files": {
                    "raw_jpg": "s3://bucket/raw/1234.jpg",
                    "mask": "s3://bucket/segmentation/1234_mask.png",
                    "overlay": "s3://bucket/segmentation/1234_overlay.png",
                    "xai": "s3://bucket/xai/1234_gradcam.jpg"
                },
                "segmentation": {
                    "mask_uri": "s3://bucket/segmentation/1234_mask.png",
                    "overlay_uri": "s3://bucket/segmentation/1234_overlay.png",
                    "lesion_area": 12500,
                    "lung_area": 50000,
                    "lesion_ratio": 0.25
                },
                "classification": {
                    "class_name": "pneumonia",
                    "confidence": 0.95,
                    "probabilities": {
                        "normal": 0.02,
                        "pneumonia": 0.95,
                        "abnormal": 0.03
                    },
                    "quadrant": "LU",
                    "quadrant_phrase": "left upper lobe",
                    "qconf": 0.88,
                    "xai_uri": "s3://bucket/xai/1234_gradcam.jpg",
                    "view": "PA"
                },
                "metadata": {
                    "model_version": "v1.0.0",
                    "processing_time": "2023-08-25T12:34:56Z"
                }
            }
        }

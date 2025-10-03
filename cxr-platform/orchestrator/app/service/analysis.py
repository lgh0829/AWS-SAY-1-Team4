import numpy as np
import cv2
from PIL import Image
import torch
import torch.nn.functional as F
from pathlib import Path
from typing import Dict, List, Tuple
import io
import base64
import boto3
from app.model.schema import SegmentationResult, ClassificationResult
from app.core.config import settings

def download_image_from_s3(s3_uri: str) -> Image.Image:
    """S3에서 이미지를 다운로드하여 PIL Image로 반환"""
    import logging
    import numpy as np
    logger = logging.getLogger(__name__)
    
    try:
        logger.debug(f"Downloading from S3 URI: {s3_uri}")
        s3 = boto3.client('s3')
        
        # s3://bucket-name/key 형식 파싱
        if not s3_uri.startswith('s3://'):
            logger.error(f"S3 URI must start with 's3://', got: {s3_uri}")
            raise ValueError(f"Invalid S3 URI format: {s3_uri}")
            
        parts = s3_uri[5:].split('/')
        if len(parts) < 2:
            logger.error(f"Invalid S3 URI format. Expected 's3://bucket/key', got: {s3_uri}")
            raise ValueError(f"Invalid S3 URI format: {s3_uri}")
            
        bucket = parts[0]
        key = '/'.join(parts[1:])
        
        logger.debug(f"Attempting to download - Bucket: {bucket}, Key: {key}")
        
        try:
            response = s3.get_object(Bucket=bucket, Key=key)
        except Exception as s3_error:
            logger.error(f"S3 download failed - Bucket: {bucket}, Key: {key}, Error: {str(s3_error)}")
            raise
            
        image_bytes = response['Body'].read()
        logger.debug(f"Downloaded {len(image_bytes)} bytes from S3")
        
        content_type = response.get('ContentType', 'unknown')
        logger.debug(f"Content-Type from S3: {content_type}")
        
        # 먼저 일반적인 이미지 형식으로 열어보기
        try:
            return Image.open(io.BytesIO(image_bytes))
        except Exception as img_error:
            logger.debug(f"Failed to open as normal image: {str(img_error)}")
            
            # numpy array로 변환 시도 (바이너리 마스크의 경우)
            try:
                # 바이너리 데이터를 numpy array로 변환
                arr = np.frombuffer(image_bytes, dtype=np.uint8)
                logger.debug(f"Converted to numpy array, shape before reshape: {arr.shape}")
                
                # 마지막 차원이 완전한 정사각형이 되도록 reshape
                size = int(np.sqrt(arr.size))
                if size * size == arr.size:  # 완전한 정사각형인 경우
                    arr = arr.reshape(size, size)
                else:
                    # 가장 가까운 정사각형 크기 찾기
                    size = int(np.sqrt(arr.size))
                    while size * size > arr.size:
                        size -= 1
                    arr = arr[:size*size].reshape(size, size)
                
                logger.debug(f"Reshaped array to: {arr.shape}")
                
                # numpy array를 PIL Image로 변환
                return Image.fromarray(arr)
                
            except Exception as np_error:
                logger.error(f"Failed to process as binary mask: {str(np_error)}")
                logger.error(f"First 16 bytes: {image_bytes[:16].hex()}")
                raise ValueError(f"Unable to process file as image or binary mask - Content-Type: {content_type}")
        
    except Exception as e:
        logger.error(f"Error in download_image_from_s3: {str(e)}")
        raise

def analyze_segmentation_result(segmentation: SegmentationResult) -> Dict:
    """세분화 결과에서 병변/폐 영역 계산"""
    import logging
    logger = logging.getLogger(__name__)
    
    # 마스크 이미지 다운로드
    mask_img = download_image_from_s3(segmentation.mask)
    logger.debug(f"Loaded mask image, size: {mask_img.size}")
    
    # 폐 영역 이미지 다운로드
    lung_img = download_image_from_s3(segmentation.overlay)
    logger.debug(f"Loaded lung overlay image, size: {lung_img.size}")
    
    # 마스크를 폐 영역 이미지 크기에 맞게 리사이즈
    mask_img = mask_img.resize(lung_img.size, Image.NEAREST)
    logger.debug(f"Resized mask image to: {mask_img.size}")
    
    # numpy array로 변환 및 이진화
    mask_np = np.array(mask_img.convert('L'))
    lung_np = np.array(lung_img.convert('L'))
    
    # 병변과 폐 영역 계산
    lesion_mask = mask_np > 127  # 이진화
    lung_mask = lung_np > 0
    
    lesion_area = float(np.sum(lesion_mask & lung_mask))  # 폐 영역 내의 병변
    lung_area = float(np.sum(lung_mask))
    lesion_ratio = lesion_area / max(1, lung_area)
    
    logger.debug(f"Calculated areas - Lesion: {lesion_area}, Lung: {lung_area}, Ratio: {lesion_ratio:.4f}")
    
    return {
        "lesion_area": lesion_area,
        "lung_area": lung_area,
        "lesion_ratio": lesion_ratio,
        "lesion_mask": lesion_mask,
        "lung_mask": lung_mask
    }

def quadrant_from_mask(mask: np.ndarray) -> Tuple[List[str], List[str]]:
    """마스크 이미지에서 병변의 위치한 사분면들을 분석"""
    H, W = mask.shape
    if np.sum(mask) == 0:
        return ["LL"], ["left lower lobe"]
    
    # 이미지를 4분면으로 나누고 각 분면의 병변 픽셀 수 계산
    h_mid = H // 2
    w_mid = W // 2
    
    # 각 사분면의 병변 픽셀 수 계산
    lu_count = np.sum(mask[:h_mid, :w_mid])
    ll_count = np.sum(mask[h_mid:, :w_mid])
    ru_count = np.sum(mask[:h_mid, w_mid:])
    rl_count = np.sum(mask[h_mid:, w_mid:])
    
    # 전체 병변 픽셀 수의 20% 이상을 차지하는 사분면 선택
    total_pixels = np.sum(mask)
    threshold = total_pixels * 0.2
    
    codes = []
    phrases = []
    
    if lu_count >= threshold:
        codes.append("LU")
        phrases.append("left upper lobe")
    if ll_count >= threshold:
        codes.append("LL")
        phrases.append("left lower lobe")
    if ru_count >= threshold:
        codes.append("RU")
        phrases.append("right upper lobe")
    if rl_count >= threshold:
        codes.append("RL")
        phrases.append("right lower lobe")
    
    # 아무 영역도 임계값을 넘지 않으면 가장 많은 픽셀수가 있는 영역 선택
    if not codes:
        max_count = max(lu_count, ll_count, ru_count, rl_count)
        if max_count == lu_count:
            codes = ["LU"]
            phrases = ["left upper lobe"]
        elif max_count == ll_count:
            codes = ["LL"]
            phrases = ["left lower lobe"]
        elif max_count == ru_count:
            codes = ["RU"]
            phrases = ["right upper lobe"]
        else:
            codes = ["RL"]
            phrases = ["right lower lobe"]
    
    return codes, phrases

def create_visualization(
    original_image: Image.Image,
    lesion_mask: np.ndarray,
    lung_mask: np.ndarray,
    lesion_ratio: float,
    output_path: Path
) -> str:
    """분석 결과 시각화 이미지 생성"""
    # 이미지를 numpy로 변환
    img_np = np.array(original_image.convert('RGB'))
    H, W = img_np.shape[:2]
    
    # 오버레이 이미지 생성
    overlay = img_np.copy()
    
    # 폐 마스크 시각화 (파란색 반투명)
    lung_overlay = np.zeros_like(img_np)
    lung_overlay[lung_mask > 0] = [0, 0, 255]  # 파란색
    overlay = cv2.addWeighted(overlay, 1, lung_overlay, 0.2, 0)
    
    # 병변 마스크 시각화 (빨간색 반투명)
    lesion_overlay = np.zeros_like(img_np)
    lesion_overlay[lesion_mask] = [255, 0, 0]  # 빨간색
    overlay = cv2.addWeighted(overlay, 1, lesion_overlay, 0.3, 0)
    
    # 비율 텍스트 추가
    font = cv2.FONT_HERSHEY_SIMPLEX
    text = f"Lesion Ratio: {lesion_ratio:.3f}"
    cv2.putText(overlay, text, (10, H-20), font, 1, (255, 255, 255), 2)
    
    # 결과 저장
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    
    return str(output_path)

def analyze_results(
    segmentation: SegmentationResult,
    classification: ClassificationResult,
    original_image_path: Path,
    output_dir: Path
) -> Dict:
    """세분화와 분류 결과를 종합 분석"""
    import logging
    logger = logging.getLogger(__name__)
    
    # 1. 세분화 결과 분석
    seg_analysis = analyze_segmentation_result(segmentation)
    
    # 2. 사분면 분석
    quad_codes, quad_phrases = quadrant_from_mask(seg_analysis["lesion_mask"])
    
    # 3. JPEG 이미지 로드
    try:
        original_img = Image.open(original_image_path).convert('RGB')
        logger.debug(f"Successfully loaded image, size: {original_img.size}")
    except Exception as e:
        logger.error(f"Failed to load image {original_image_path}: {str(e)}")
        raise
    except Exception as e:
        logger.error(f"Failed to load DICOM file {original_image_path}: {str(e)}")
        # DICOM 파일 메타데이터 로깅
        try:
            dcm = pydicom.dcmread(str(original_image_path))
            logger.error(f"DICOM metadata: TransferSyntax={getattr(dcm, 'TransferSyntaxUID', 'N/A')}, "
                        f"Modality={getattr(dcm, 'Modality', 'N/A')}, "
                        f"BitsStored={getattr(dcm, 'BitsStored', 'N/A')}")
        except:
            logger.error("Could not read DICOM metadata")
        raise ValueError(f"Failed to process DICOM image: {str(e)}")
    vis_path = output_dir / f"{original_image_path.stem}_analysis.png"
    vis_file = create_visualization(
        original_image=original_img,
        lesion_mask=seg_analysis["lesion_mask"],
        lung_mask=seg_analysis["lung_mask"],
        lesion_ratio=seg_analysis["lesion_ratio"],
        output_path=vis_path
    )
    
    # 4. 결과 통합
    # 사분면 텍스트 생성
    quad_text = ", ".join(quad_phrases)
    
    # 결과 보고서 생성
    content = f"{classification.class_name} with confidence {classification.confidence:.3f}. Quadrant: {quad_text}."
    
    analysis_result = {
        "study_id": original_image_path.stem,  # 파일명을 study_id로 사용
        "content": content,
        "metadata": {
            "label": classification.class_name,
            "confidence": classification.confidence,
            "class_probs": classification.probabilities,
            "view": "PA",  # 기본값으로 PA 설정
            "quadrants": quad_codes,
            "quadrant_phrases": quad_phrases,
            "qconf": classification.confidence,  # qconf는 classification confidence로 설정
            "lesion_area": float(seg_analysis["lesion_area"]),
            "lung_area": float(seg_analysis["lung_area"]),
            "lesion_ratio": float(seg_analysis["lesion_ratio"])
        }
    }
    
    return analysis_result

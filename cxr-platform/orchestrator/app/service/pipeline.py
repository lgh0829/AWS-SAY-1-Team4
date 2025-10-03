"""
Medical Image Analysis Pipeline Module.

This module implements the main pipeline for processing medical images,
including DICOM handling, AI inference, and report generation.
"""

from pathlib import Path
import logging
from typing import Dict, Any

from app.service import orthanc, s3, sagemaker, convert, db, kbretrieval, analysis
import pydicom
import numpy as np
import cv2

logger = logging.getLogger(__name__)

async def run_inference_pipeline(orthanc_id: str, dicom_study_uid: str, output_dir: Path) -> Dict[str, Any]:
    """
    Run the complete medical image analysis pipeline.
    
    Args:
        orthanc_id: The Orthanc instance ID
        dicom_study_uid: The DICOM study instance UID
        output_dir: Directory for temporary file storage
        
    Returns:
        Dict containing the analysis results
    """
    logger.info(f"Starting inference pipeline for Orthanc ID: {orthanc_id}")
    
    try:
        # Get DICOM instance information
        instance_uid = await orthanc.get_instance_info(orthanc_id)
        if not instance_uid:
            raise ValueError(f"No instance found for Orthanc ID: {orthanc_id}")
        logger.debug(f"Found instance UID: {instance_uid}")

        # Download DICOM file
        dcm_path = await orthanc.download_dicom(instance_uid, output_dir)
        logger.debug(f"Downloaded DICOM to: {dcm_path}")

        # Convert to JPEG
        jpg_path = output_dir / f"{dcm_path.stem}.jpg"
        convert.convert_dcm2jpg(dcm_path, jpg_path)
        logger.debug(f"Converted DICOM to JPEG: {jpg_path}")

        # Upload to S3
        s3.upload_file(
            local_path=jpg_path,
            study_uid=dicom_study_uid,
            subfolder="raw",
            filename=f"{instance_uid}.jpg"
        )

        # Run segmentation inference
        logger.info("Starting segmentation inference")
        segmentation_result = sagemaker.invoke_segmentation(jpg_path, dicom_study_uid)
        logger.debug(f"Segmentation complete - Mask URI: {segmentation_result.mask}")
        logger.debug(f"Segmentation complete - Overlay URI: {segmentation_result.overlay}")

        # Download segmentation overlay
        overlay_path = s3.download_file(segmentation_result.overlay, output_dir)
        logger.debug(f"Downloaded segmentation overlay to: {overlay_path}")

        # Run classification inference
        logger.info("Starting classification inference")
        classification_result = sagemaker.invoke_classification(
            overlay_path,
            jpg_path,
            dicom_study_uid
        )
        logger.debug(f"Classification complete: {classification_result}")

        # Process XAI results
        logger.info("Processing XAI results")
        xai_path = s3.download_file(classification_result.heatmap_s3_path, output_dir)
        dcm_path = convert.convert_jpg2dcm(
            xai_path,
            output_dir / f"{instance_uid}_xai.dcm",
            dicom_study_uid,
            original_dcm_path=dcm_path
        )
        logger.debug(f"XAI result saved to: {xai_path}")
        logger.debug(f"XAI DICOM saved to: {dcm_path}")

        # Update DICOM metadata and upload to Orthanc
        logger.info("Updating DICOM metadata and uploading to Orthanc")
        modified_dcm_path = output_dir / f"{instance_uid}_xai_modified.dcm"
        modified_dcm_path = convert.modify_dicom_for_existing_study(
            dcm_path,
            modified_dcm_path,
            dicom_study_uid
        )

        # Add AI processing tag
        ds = pydicom.dcmread(str(modified_dcm_path))
        ds.add_new([0x0071, 0x0001], "CS", "PROCESSED_BY_AI")
        ds.save_as(modified_dcm_path)

        # Upload to Orthanc and mark as processed
        await orthanc.upload_dicom(modified_dcm_path)
        await orthanc.mark_study_as_processed(orthanc_id)
        logger.debug("DICOM uploaded and marked as processed")

        # Analyze results
        logger.info("Analyzing results and generating report")
        analysis_result = analysis.analyze_results(
            segmentation=segmentation_result,
            classification=classification_result,
            original_image_path=jpg_path,  # JPEG 이미지 사용
            output_dir=output_dir
        )
        
        # Store analysis results
        db.insert_analysis_result(dicom_study_uid, analysis_result)
        logger.debug(f"Analysis results stored: {analysis_result}")

        # Generate and store report
        report_result = await kbretrieval.generate_report(analysis_result)
        db.insert_report(dicom_study_uid, report_result)
        logger.debug(f"Report generated and stored: {report_result}")

        logger.info(f"Pipeline completed successfully for study: {dicom_study_uid}")
        return {
            "analysis": analysis_result,
            "report": report_result
        }

    except Exception as e:
        logger.error(f"Pipeline failed: {str(e)}", exc_info=True)
        raise

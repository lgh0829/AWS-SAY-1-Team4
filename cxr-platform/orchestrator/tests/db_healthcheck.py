from app.service import db


# 분석 결과 저장 테스트
result = {
    "study_id": "test_id",
    "content": "test_content",
    "metadata": {"label": "test", "confidence": 0.99}
}
db.insert_analysis_result("test_uid", result)

# 리포트 저장 테스트
report_result = {
    "report": "테스트 리포트 내용",
    "retrieval": {"source": "bedrock", "info": "테스트"}
}
db.insert_report("test_uid", report_result)

# 분석 결과 조회 테스트
print("[Analysis Result]")
print(db.get_analysis_result("test_uid"))

# 리포트 조회 테스트
print("[Report Result]")
print(db.get_report("test_uid"))

# 전체 목록 조회
print("[Full List]")
print(db.list_results())
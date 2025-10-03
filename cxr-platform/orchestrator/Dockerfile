# 베이스 이미지 (CUDA 미사용 환경 기준)
FROM python:3.10-slim

# 작업 디렉토리 생성
WORKDIR /app

# OpenCV 및 기타 시스템 의존성 설치
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    sqlite3 \
    && rm -rf /var/lib/apt/lists/*

# 의존성 복사 및 설치
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 전체 코드 복사
COPY app/ app/

# 포트 노출 (FastAPI 기본 포트)
EXPOSE 8000

# 앱 실행
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
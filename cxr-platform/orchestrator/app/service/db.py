import sqlite3
import json
import time
from pathlib import Path
from typing import Dict, Optional, List
import logging
from contextlib import contextmanager

# DB 설정
from app.core.config import settings

# DB 파일 경로 설정 (settings에서 가져오거나 기본값 사용)
DB_DIR = Path(getattr(settings, 'DB_DIR', '/var/lib/cxr-platform/db'))
DB_PATH = DB_DIR / 'cxr_analysis.db'

# SQLite 동시 접근 설정
SQLITE_TIMEOUT = 30.0  # 30초 타임아웃
SQLITE_RETRY_COUNT = 3  # 재시도 횟수

def init_db():
    """데이터베이스 초기화 및 테이블 생성"""
    with get_db() as conn:
        cursor = conn.cursor()
        
        # 분석 결과 테이블
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS analysis_results (
            study_uid TEXT PRIMARY KEY,
            study_id TEXT,
            content TEXT,
            metadata JSON,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        ''')
        
        # 리포트 테이블
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS reports (
            study_uid TEXT PRIMARY KEY,
            report_text TEXT,
            retrieval_info JSON,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (study_uid) REFERENCES analysis_results(study_uid)
        )
        ''')
        
        conn.commit()

@contextmanager
def get_db():
    """데이터베이스 연결 컨텍스트 매니저"""
    # DB 디렉토리 생성
    if not DB_PATH.parent.exists():
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        # 디렉토리 권한 설정 (그룹 쓰기 권한 추가)
        DB_PATH.parent.chmod(0o775)
    
    retry_count = 0
    last_error = None
    
    while retry_count < SQLITE_RETRY_COUNT:
        try:
            # timeout 설정으로 동시 접근 처리
            conn = sqlite3.connect(str(DB_PATH), timeout=SQLITE_TIMEOUT)
            conn.row_factory = sqlite3.Row  # 딕셔너리 형태로 결과 반환
            
            # Write-Ahead Logging 모드 활성화 (동시 읽기/쓰기 개선)
            conn.execute('PRAGMA journal_mode=WAL')
            # 외래 키 제약 활성화
            conn.execute('PRAGMA foreign_keys=ON')
            
            try:
                yield conn
                conn.commit()
            except Exception as e:
                conn.rollback()
                raise e
            finally:
                conn.close()
            
            return  # 성공적으로 처리됨
            
        except sqlite3.OperationalError as e:
            last_error = e
            retry_count += 1
            if retry_count < SQLITE_RETRY_COUNT:
                logging.warning(f"DB access retry {retry_count}/{SQLITE_RETRY_COUNT}: {e}")
                time.sleep(1.0)  # 재시도 전 잠시 대기
            continue
            
    # 모든 재시도 실패
    raise RuntimeError(f"Failed to access database after {SQLITE_RETRY_COUNT} retries: {last_error}")

def insert_analysis_result(study_uid: str, result: Dict) -> bool:
    """분석 결과 저장"""
    try:
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute('''
            INSERT OR REPLACE INTO analysis_results 
            (study_uid, study_id, content, metadata)
            VALUES (?, ?, ?, ?)
            ''', (
                study_uid,
                result.get("study_id"),
                result.get("content"),
                json.dumps(result.get("metadata", {}))
            ))
        return True
    except Exception as e:
        logging.error(f"Failed to insert analysis result: {e}")
        return False

def insert_report(study_uid: str, report_result: Dict) -> bool:
    """리포트 결과 저장"""
    try:
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute('''
            INSERT OR REPLACE INTO reports
            (study_uid, report_text, retrieval_info)
            VALUES (?, ?, ?)
            ''', (
                study_uid,
                report_result.get("report"),
                json.dumps(report_result.get("retrieval", {}))
            ))
        return True
    except Exception as e:
        logging.error(f"Failed to insert report: {e}")
        return False

def get_analysis_result(study_uid: str) -> Optional[Dict]:
    """분석 결과 조회"""
    try:
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute('''
            SELECT study_uid, study_id, content, metadata, created_at
            FROM analysis_results
            WHERE study_uid = ?
            ''', (study_uid,))
            
            row = cursor.fetchone()
            if not row:
                return None
            
            return {
                "study_uid": row["study_uid"],
                "study_id": row["study_id"],
                "content": row["content"],
                "metadata": json.loads(row["metadata"]),
                "created_at": row["created_at"]
            }
    except Exception as e:
        logging.error(f"Failed to get analysis result: {e}")
        return None

def get_report(study_uid: str) -> Optional[Dict]:
    """리포트 조회"""
    try:
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute('''
            SELECT study_uid, report_text, retrieval_info, created_at
            FROM reports
            WHERE study_uid = ?
            ''', (study_uid,))
            
            row = cursor.fetchone()
            if not row:
                return None
            
            return {
                "study_uid": row["study_uid"],
                "report": row["report_text"],
                "retrieval": json.loads(row["retrieval_info"]),
                "created_at": row["created_at"]
            }
    except Exception as e:
        logging.error(f"Failed to get report: {e}")
        return None

def get_full_result(study_uid: str) -> Optional[Dict]:
    """분석 결과와 리포트를 함께 조회"""
    analysis = get_analysis_result(study_uid)
    report = get_report(study_uid)
    
    if not analysis:
        return None
    
    return {
        **analysis,
        "report_result": report
    }

def list_results(limit: int = 10, offset: int = 0) -> List[Dict]:
    """분석 결과 목록 조회"""
    try:
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute('''
            SELECT ar.study_uid, ar.study_id, ar.content, ar.metadata,
                   r.report_text, r.retrieval_info, ar.created_at
            FROM analysis_results ar
            LEFT JOIN reports r ON ar.study_uid = r.study_uid
            ORDER BY ar.created_at DESC
            LIMIT ? OFFSET ?
            ''', (limit, offset))
            
            results = []
            for row in cursor.fetchall():
                results.append({
                    "study_uid": row["study_uid"],
                    "study_id": row["study_id"],
                    "content": row["content"],
                    "metadata": json.loads(row["metadata"]),
                    "created_at": row["created_at"],
                    "report_result": {
                        "report": row["report_text"],
                        "retrieval": json.loads(row["retrieval_info"]) if row["retrieval_info"] else None
                    } if row["report_text"] else None
                })
            return results
    except Exception as e:
        logging.error(f"Failed to list results: {e}")
        return []

def search_results(
    query: str,
    label: Optional[str] = None,
    min_confidence: Optional[float] = None
) -> List[Dict]:
    """분석 결과 검색"""
    try:
        with get_db() as conn:
            cursor = conn.cursor()
            
            # 기본 쿼리
            sql = '''
            SELECT ar.study_uid, ar.study_id, ar.content, ar.metadata,
                   r.report_text, r.retrieval_info, ar.created_at
            FROM analysis_results ar
            LEFT JOIN reports r ON ar.study_uid = r.study_uid
            WHERE 1=1
            '''
            params = []
            
            # 검색어로 필터링
            if query:
                sql += ' AND (ar.content LIKE ? OR ar.metadata LIKE ?)'
                params.extend([f'%{query}%', f'%{query}%'])
            
            # 라벨로 필터링
            if label:
                sql += ' AND json_extract(ar.metadata, "$.label") = ?'
                params.append(label)
            
            # 신뢰도로 필터링
            if min_confidence is not None:
                sql += ' AND CAST(json_extract(ar.metadata, "$.confidence") AS FLOAT) >= ?'
                params.append(min_confidence)
            
            # 정렬 및 실행
            sql += ' ORDER BY ar.created_at DESC'
            cursor.execute(sql, params)
            
            results = []
            for row in cursor.fetchall():
                results.append({
                    "study_uid": row["study_uid"],
                    "study_id": row["study_id"],
                    "content": row["content"],
                    "metadata": json.loads(row["metadata"]),
                    "created_at": row["created_at"],
                    "report_result": {
                        "report": row["report_text"],
                        "retrieval": json.loads(row["retrieval_info"]) if row["retrieval_info"] else None
                    } if row["report_text"] else None
                })
            return results
    except Exception as e:
        logging.error(f"Failed to search results: {e}")
        return []

def delete_study(study_uid: str) -> bool:
    """study_uid에 해당하는 모든 데이터 삭제"""
    try:
        with get_db() as conn:
            cursor = conn.cursor()
            # 외래 키 제약으로 인해 reports 테이블부터 삭제
            cursor.execute("DELETE FROM reports WHERE study_uid = ?", (study_uid,))
            cursor.execute("DELETE FROM analysis_results WHERE study_uid = ?", (study_uid,))
        return True
    except Exception as e:
        logging.error(f"Failed to delete study: {e}")
        return False

# DB 초기화
init_db()

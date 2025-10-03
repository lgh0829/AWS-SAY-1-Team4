import os, json, re
import boto3
from typing import Any, Dict, List, Optional, Tuple
from botocore.config import Config
from app.core.config import settings
import logging

AWS_REGION = settings.AWS_REGION
BEDROCK_KB_ID = settings.BEDROCK_KB_ID
BEDROCK_MODEL_ID = settings.BEDROCK_MODEL_ID

# Constants
TOPK_DEFAULT = 5
MAX_TOKENS = 200
TEMP = 0.1
TOP_P = 0.8

# Quadrant mapping
_QMAP = {
    "rll": "right_lower", "rl": "right_lower", "right_lower": "right_lower",
    "rul": "right_upper", "ru": "right_upper", "right_upper": "right_upper",
    "lll": "left_lower",  "ll": "left_lower",  "left_lower": "left_lower",
    "lul": "left_upper",  "lu": "left_upper",  "left_upper": "left_upper",
    "right_lower_lobe": "right_lower",
    "right_upper_lobe": "right_upper",
    "left_lower_lobe": "left_lower",
    "left_upper_lobe": "left_upper",
}

def _norm_quad(x: str) -> str:
    s = (x or "").strip().lower().replace(" ", "_")
    return _QMAP.get(s, s)

def _norm_quads(qs) -> List[str]:
    if qs is None: return []
    if isinstance(qs, str):
        parts = [p for p in re.split(r"[,\s/]+", qs) if p]
    else:
        parts = [str(p) for p in qs if p]
    out = []
    for p in parts:
        v = _norm_quad(p)
        if v and v not in out: out.append(v)
    return out

def _expand_quadrant_aliases(quads: List[str]) -> List[str]:
    aliases = set()
    for q in quads:
        if not q: continue
        aliases.add(q)
        aliases.add(f"{q}_lobe")
    return sorted(aliases)

def build_text_query(result: Dict[str, Any]) -> str:
    """분석 결과로부터 검색 쿼리 생성"""
    parts: List[str] = []
    meta = result.get("metadata", {})
    
    # 라벨 추가
    label = meta.get("label", "").lower()
    if label: parts.append(label)
    
    # 사분면 정보 추가
    quads = meta.get("quadrants", [])
    if quads:
        parts.extend([q.lower() for q in quads])
    
    if not parts:
        parts = ["chest radiograph"]
    
    # 중복 제거하되 순서 유지
    seen = set()
    query = " ".join([p for p in parts if not (p in seen or seen.add(p))])
    return query

def build_filter(result: Dict[str, Any]) -> Optional[Dict]:
    """메타데이터 필터 생성"""
    meta = result.get("metadata", {})
    label = (meta.get("label") or "").strip().lower() or None
    raw_quads = meta.get("quadrants", [])
    base_quads = _norm_quads(raw_quads)
    quad_aliases = _expand_quadrant_aliases(base_quads)
    
    clauses = []
    if label:
        clauses.append({"equals": {"key": "label", "value": label}})
    
    if len(quad_aliases) == 1:
        clauses.append({"contains": {"key": "quadrant", "value": quad_aliases[0]}})
    elif len(quad_aliases) >= 2:
        clauses.append({"in": {"key": "quadrant", "value": quad_aliases}})
    
    return {"andAll": clauses} if clauses else None

def extract_text_from_content(content: Any) -> Optional[str]:
    """KB 검색 결과에서 텍스트 추출"""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        if isinstance(content.get("text"), str):
            return content["text"]
        if "row" in content:
            try:
                return " | ".join(f"{c['columnName']}={c['columnValue']}" for c in content["row"])
            except Exception:
                return None
    if isinstance(content, list):
        for it in content:
            t = extract_text_from_content(it)
            if t:
                return t
    return None

def build_context(hits: List[Dict[str, Any]], topk: int) -> Tuple[str, List[Tuple[int, str]]]:
    """검색 결과로부터 컨텍스트 구성"""
    ctx_chunks: List[str] = []
    sources: List[Tuple[int, str]] = []
    
    for i, r in enumerate(hits[:topk], 1):
        txt = extract_text_from_content(r.get("content"))
        if txt:
            ctx_chunks.append(f"[{i}] {txt.strip()}")
        uri = r.get("location", {}).get("s3Location", {}).get("uri")
        if uri:
            sources.append((i, uri))
    
    context = "\n---\n".join(ctx_chunks)
    return context, sources



def build_prompt_en(context: str, query: str) -> Tuple[List[Dict[str,str]], List[Dict[str,str]]]:
    """LLM 프롬프트 생성"""
    system = [{
        "text": "You are a radiology drafting assistant. Write terse English radiology findings as bullet points. No narrative sentences."
    }]
    
    user = [{
        "text":f"""
        "You are an assistant that drafts concise chest X-ray Findings.\n"
        "- You are given a set of retrieved 'Context' texts.\n"
        "- Output 3–5 bullet lines, each a short noun-phrase style statement.\n"
        "- Prefer radiology phrasing (e.g., 'Right lower lobe consolidation', 'No pleural effusion').\n"
        "- Do not include Impression/diagnosis or recommendations.\n"
        "- No introductory header; just the bullet list.\n"
        "- English only.\n"
        If Context is empty, reply exactly:
        <final>
        - Insufficient evidence: no retrieved context
        </final>

        [Query]
        {query}

        [Context]
        {context}
        """
    }]
    return system, user

logger = logging.getLogger(__name__)

def generate_findings(region: str, model_id: str, sys_msgs: List[Dict], user_msgs: List[Dict]) -> str:
    """Bedrock을 사용하여 리포트 생성"""
    brt = boto3.client("bedrock-runtime", region_name=region)
    raw = ""
    
    try:
        resp = brt.converse(
            modelId=model_id,
            system=sys_msgs,
            messages=[{"role": "user", "content": user_msgs}],
            inferenceConfig={
                "maxTokens": MAX_TOKENS,
                "temperature": TEMP,
                "topP": TOP_P
            },
        )
        raw = resp["output"]["message"]["content"][0]["text"]
        logger.info(f"Bedrock LLM raw response: {resp}")
        logger.info(f"Bedrock prompt: {user_msgs}")
        logger.info(f"Bedrock findings: {raw}")
    except Exception as e:
        logger.error(f"Bedrock inference failed: {e}")
        raise
    m = re.search(r"<final>\s*(.*?)\s*</final>", raw, flags=re.S|re.I)
    return (m.group(1).strip() if m else raw.strip())

async def generate_report(result: Dict[str, Any], kb_id: str = BEDROCK_KB_ID, model_id: str = BEDROCK_MODEL_ID) -> Dict[str, Any]:
    """분석 결과로부터 KB 검색 및 리포트 생성"""
    # 1. Build query and filter
    query = build_text_query(result)
    filter_dict = build_filter(result)
    
    # 2. KB 검색
    agent_rt = boto3.client("bedrock-agent-runtime", region_name=AWS_REGION)
    hits = agent_rt.retrieve(
        knowledgeBaseId=kb_id,
        retrievalQuery={"text": query},
        retrievalConfiguration={
            "vectorSearchConfiguration": {
                "numberOfResults": TOPK_DEFAULT,
                **({"filter": filter_dict} if filter_dict else {})
            }
        }
    ).get("retrievalResults", [])
    
    # 3. Build context
    context, sources = build_context(hits, TOPK_DEFAULT)
    
    # 4. Generate report
    sys_msgs, user_msgs = build_prompt_en(context, query)
    findings = generate_findings(AWS_REGION, model_id, sys_msgs, user_msgs)
    
    # 5. Return results
    return {
        "report": findings,
        "retrieval": {
            "query": query,
            "filter": filter_dict,
            "sources": [{"index": idx, "uri": uri} for idx, uri in sources]
        }
    }
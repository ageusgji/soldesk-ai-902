"""FastAPI 백엔드

실행 (프로젝트 루트에서): python backend/main.py
      또는 uvicorn backend.main:app --host 127.0.0.1 --port 8008
문서: http://127.0.0.1:8008/docs

GET  /health       벡터 DB와 Ollama 상태 (준비되면 200, 아니면 503)
POST /chat         {"question": "..."} -> 완성된 답변 JSON
POST /chat/stream  {"question": "..."} -> SSE
  event: status  {"step", "message"}   진행 단계
  event: token   {"text"}              답변 조각
  event: done    /chat과 같은 JSON     최종 답변. 화면의 답변을 이 answer로 바꿔야 한다
  event: error   {"message"}           실패 (이후 종료)
"""
from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any

import requests
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from langchain_core.messages import AIMessageChunk
from pydantic import BaseModel, StringConstraints

if __package__:
    from .agent import EMBED_MODEL, LLM_MODEL, OLLAMA_URL, AgentError, get_vectorstore, graph, run_agent
else:  # python backend/main.py 로 직접 실행
    from agent import EMBED_MODEL, LLM_MODEL, OLLAMA_URL, AgentError, get_vectorstore, graph, run_agent

# H200 서버에서 배정받은 포트: 실습 8008(백엔드)/8508(프런트엔드), 배포 8108/8608
# 공용 서버에서 외부에 열리지 않도록 기본은 로컬 전용. Docker에서는 HOST=0.0.0.0으로 바꾼다
HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "8008"))

STEP_MESSAGES = {
    "analyze_query": "질문을 분석했어요",
    "retrieve_rag": "규칙 문서를 찾았어요",
    "rag_grader": "찾은 문서를 확인했어요",
    "tool_node": "도구를 실행했어요",
}

logger = logging.getLogger("uvicorn.error")


# ---------- 스키마 ----------
class ChatRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]


class ToolCall(BaseModel):
    tool: str
    args: dict[str, Any]
    output: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[str]
    tools: list[ToolCall]
    logs: list[str]
    seconds: float


def to_response(state: dict[str, Any], started: float) -> ChatResponse:
    return ChatResponse(
        answer=state["answer"],
        sources=state["sources"],
        tools=state.get("tool_results", []),
        logs=state["logs"],
        seconds=round(time.perf_counter() - started, 1),
    )


def describe_error(error: Exception) -> tuple[int, str]:
    """(HTTP 상태, 사용자용 메시지). 내부 오류 내용은 서버 로그에만 남긴다."""
    if isinstance(error, AgentError):
        return 503, str(error)
    logger.error("답변 생성 실패", exc_info=error)
    return 502, "답변을 만들지 못했습니다. Ollama 서버 상태(/health)를 확인하고 다시 시도하세요."


# ---------- 앱 ----------
@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    try:
        get_vectorstore()  # 첫 질문이 느려지지 않게 미리 연다
    except AgentError as e:
        logger.warning("%s", e)  # 서버는 띄우고 /health에서 알린다
    yield


app = FastAPI(title="gwt-nz-agent", description="GWT: 뉴질랜드 룰·전략 도우미", lifespan=lifespan)


@app.get("/health")
def health() -> JSONResponse:
    checks: dict[str, Any] = {}
    try:
        checks["vector_db"] = {"ok": True, "chunks": len(get_vectorstore().get(include=[])["ids"])}
    except Exception as e:
        message = str(e) if isinstance(e, AgentError) else "벡터 DB를 읽지 못했습니다. 재빌드했다면 백엔드를 재시작하세요."
        checks["vector_db"] = {"ok": False, "message": message}
    try:
        response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        response.raise_for_status()
        names = {m["name"].removesuffix(":latest") for m in response.json()["models"]}
        missing = [m for m in (LLM_MODEL, EMBED_MODEL) if m not in names]
        checks["ollama"] = {"ok": not missing, "missing_models": missing}
    except (requests.RequestException, KeyError, ValueError):
        checks["ollama"] = {"ok": False, "message": "Ollama에 연결하지 못했습니다."}
    ready = all(c["ok"] for c in checks.values())
    return JSONResponse({"status": "ok" if ready else "unavailable", **checks}, status_code=200 if ready else 503)


@app.post("/chat")
def chat(request: ChatRequest) -> ChatResponse:
    started = time.perf_counter()
    try:
        return to_response(run_agent(request.question), started)
    except Exception as e:
        status, message = describe_error(e)
        raise HTTPException(status, message) from e


def sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def stream_events(question: str) -> AsyncIterator[str]:
    started = time.perf_counter()
    state: dict[str, Any] = {}
    try:
        # values: 단계가 끝날 때마다 전체 State / updates: 방금 끝난 노드 / messages: LLM 토큰
        async for mode, data in graph.astream({"question": question}, stream_mode=["values", "updates", "messages"]):
            if mode == "values":
                state = data
            elif mode == "updates":
                for node in data:
                    if node in STEP_MESSAGES:
                        yield sse("status", {"step": node, "message": STEP_MESSAGES[node]})
            else:
                chunk, metadata = data
                # 질문 분석이나 채점에 쓰는 JSON 토큰은 내보내지 않는다
                if metadata.get("langgraph_node") == "generate_answer" and isinstance(chunk, AIMessageChunk) and chunk.content:
                    yield sse("token", {"text": chunk.content})
        # 토큰은 모델의 원본이고, 지어낸 링크 등을 지운 최종 답변은 여기서 보낸다
        yield sse("done", to_response(state, started).model_dump())
    except Exception as e:
        yield sse("error", {"message": describe_error(e)[1]})


@app.post("/chat/stream")
async def chat_stream(request: ChatRequest) -> StreamingResponse:
    return StreamingResponse(
        stream_events(request.question),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},  # 프록시 버퍼링 방지
    )


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT)

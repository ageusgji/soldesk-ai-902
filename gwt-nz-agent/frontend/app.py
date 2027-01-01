"""Streamlit 채팅 화면

실행 (프로젝트 루트에서, 백엔드를 먼저 켠 뒤):
  streamlit run frontend/app.py
주소와 포트(8508)는 .streamlit/config.toml에 있다.
백엔드 주소는 환경 변수 BACKEND_URL로 바꾼다 (기본 http://127.0.0.1:8008).
"""
from __future__ import annotations

import json
import os
from collections.abc import Iterator
from typing import Any

import requests
import streamlit as st

BACKEND_URL = os.environ.get("BACKEND_URL", "http://127.0.0.1:8008").rstrip("/")
TIMEOUT = (5, 180)  # 연결, 응답 대기 (초)
MAX_QUESTION = 500  # 백엔드 ChatRequest와 같은 값

MODE_STREAM, MODE_NORMAL = "스트리밍 (SSE)", "일반"
EXAMPLES = [
    "중립 건물 F에 가면 뭐 해?",
    "교환 토큰은 어디에 쓸 수 있어?",
    "1인 모드에서 사라는 어떤 길로 움직여?",
]


class BackendError(Exception):
    """화면에 그대로 보여 줄 수 있는 실패 메시지."""


# ---------- 백엔드 호출 ----------
def request_backend(path: str, question: str, stream: bool) -> requests.Response:
    try:
        response = requests.post(f"{BACKEND_URL}{path}", json={"question": question}, timeout=TIMEOUT, stream=stream)
    except requests.Timeout as e:
        raise BackendError("응답이 너무 오래 걸립니다. 잠시 후 다시 시도하세요.") from e
    except requests.RequestException as e:
        raise BackendError("백엔드에 연결하지 못했습니다. `python backend/main.py`가 켜져 있는지 확인하세요.") from e
    if response.ok:
        return response
    try:
        detail = response.json()["detail"]
    except (ValueError, KeyError, TypeError):
        detail = None
    raise BackendError(detail if isinstance(detail, str) else f"요청이 실패했습니다 (HTTP {response.status_code}).")


def ask(question: str) -> dict[str, Any]:
    return request_backend("/chat", question, stream=False).json()


def ask_stream(question: str) -> Iterator[tuple[str, dict[str, Any]]]:
    """SSE를 (event, data)로 하나씩 돌려준다."""
    with request_backend("/chat/stream", question, stream=True) as response:
        event = ""
        try:
            for raw in response.iter_lines(chunk_size=None):
                line = raw.decode("utf-8")
                if line.startswith("event: "):
                    event = line[7:]
                elif line.startswith("data: "):
                    yield event, json.loads(line[6:])
        except requests.RequestException as e:
            raise BackendError("답변을 받는 도중 연결이 끊겼습니다. 다시 시도하세요.") from e


@st.cache_data(ttl=15, show_spinner=False)
def check_health() -> tuple[bool, list[str]]:
    """(준비 여부, 문제 목록)"""
    try:
        body = requests.get(f"{BACKEND_URL}/health", timeout=8).json()
        database, ollama = body["vector_db"], body["ollama"]
    except (requests.RequestException, ValueError, KeyError):
        return False, ["백엔드에 연결하지 못했습니다."]
    problems = [c["message"] for c in (database, ollama) if c.get("message")]
    if ollama.get("missing_models"):
        problems.append(f"Ollama에 없는 모델: {', '.join(ollama['missing_models'])}")
    return body["status"] == "ok", problems


# ---------- 화면 ----------
def as_markdown(text: str) -> str:
    """'A~H', '1~2칸'의 물결표가 취소선으로 바뀌지 않게 한다."""
    return text.replace("~", "\\~")


def show_details(result: dict[str, Any]) -> None:
    st.caption(f"{result['seconds']}초")
    if result["sources"]:
        with st.expander(f"출처 {len(result['sources'])}개"):
            for source in result["sources"]:
                # 대괄호 표기가 링크로 해석되지 않도록 문서 출처는 일반 글자로 보여 준다
                if source.startswith("http"):
                    st.markdown(f"<{source}>")
                else:
                    st.text(source)
    if result["tools"]:
        with st.expander(f"사용한 도구 {len(result['tools'])}개"):
            for call in result["tools"]:
                arguments = ", ".join(str(v) for v in call["args"].values())
                st.code(f"{call['tool']}({arguments})\n{call['output']}", language=None, wrap_lines=True)
    with st.expander("처리 과정"):
        st.code("\n".join(result["logs"]), language=None, wrap_lines=True)


def answer_normal(question: str) -> dict[str, Any]:
    with st.spinner("답변을 만들고 있어요"):
        return ask(question)


def answer_stream(question: str) -> dict[str, Any]:
    status, box, text = st.empty(), st.empty(), ""
    status.caption("질문을 보냈어요")
    try:
        for event, data in ask_stream(question):
            if event == "status":
                status.caption(data["message"])
            elif event == "token":
                text += data["text"]
                box.markdown(as_markdown(text) + "▌")
            elif event == "error":
                raise BackendError(data["message"])
            elif event == "done":
                return data  # 지어낸 링크 등을 지운 최종 답변
        raise BackendError("답변이 끝나기 전에 연결이 끊겼습니다. 다시 시도하세요.")
    finally:
        status.empty()
        box.empty()


def respond(question: str, mode: str) -> None:
    messages = st.session_state.messages
    messages.append({"role": "user", "text": question})
    with st.chat_message("user"):
        st.text(question)
    with st.chat_message("assistant"):
        try:
            result = (answer_stream if mode == MODE_STREAM else answer_normal)(question)
        except BackendError as e:
            messages.append({"role": "assistant", "error": str(e)})
            st.error(str(e))
            return
        messages.append({"role": "assistant", "result": result})
        st.markdown(as_markdown(result["answer"]))
        show_details(result)


def show_history() -> None:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if "text" in message:
                st.text(message["text"])
            elif "error" in message:
                st.error(message["error"])
            else:
                st.markdown(as_markdown(message["result"]["answer"]))
                show_details(message["result"])


def sidebar() -> str:
    with st.sidebar:
        mode = st.radio("응답 방식", [MODE_STREAM, MODE_NORMAL], help="스트리밍은 답변을 만드는 대로 보여 줍니다.")
        st.divider()
        ready, problems = check_health()
        if ready:
            st.success("서버 준비됨")
        else:
            st.error("\n\n".join(problems) or "서버가 준비되지 않았습니다.")
        if st.button("상태 다시 확인", width="stretch"):
            check_health.clear()
            st.rerun()
        if st.button("대화 지우기", width="stretch"):
            st.session_state.messages = []
            st.rerun()
    return mode


def main() -> None:
    st.set_page_config(page_title="GWT 뉴질랜드 도우미", page_icon="🐑")
    st.title("GWT 뉴질랜드 도우미")
    st.caption("그레이트 웨스턴 트레일: 뉴질랜드의 규칙과 전략을 물어보세요. 질문마다 따로 답하며 이전 대화는 기억하지 않아요.")
    st.session_state.setdefault("messages", [])

    mode = sidebar()
    question = st.chat_input("규칙이나 전략을 물어보세요", max_chars=MAX_QUESTION)
    examples = st.empty()
    if not st.session_state.messages and not question:
        with examples.container():
            for example in EXAMPLES:
                if st.button(example, width="stretch"):
                    question = example
    if question:
        examples.empty()
    show_history()
    if question and question.strip():
        respond(question.strip(), mode)


if __name__ == "__main__":
    main()

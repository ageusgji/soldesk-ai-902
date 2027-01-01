"""Ragas 평가: eval/eval_set.csv 질문을 에이전트에 넣고 채점한다.

실행: python backend/eval_ragas.py            # 전체
      python backend/eval_ragas.py --limit 2  # 앞의 2문항만
      python backend/eval_ragas.py --set eval/holdout_set.csv  # 튜닝에 쓰지 않은 확인용 질문
결과: 콘솔 요약 + eval/ragas_result.csv (답변, 문서, 문항별 점수)
      다른 평가셋은 eval/ragas_result_<파일명>.csv에 따로 저장한다.

eval_set.csv의 type에 따라 채점 지표가 달라진다.
  docs   정답 근거가 문서에 있음 -> 전체 지표
  answer 정답은 있지만 문서 근거가 필요 없음(단순 계산) -> 검색 지표 제외
  open   정답이 하나가 아님(전략) -> 정답 비교 지표 제외

Ragas 점수는 심판이 4b 모델이라 실행마다 흔들린다. 그래서 모델 없이 판정하는 두 항목을 함께 본다.
  문서  doc_key(정규식)에 맞는 문서를 찾았는가
  정답  answer_key(정규식, ' && '로 여러 개)가 답변에 모두 있는가
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")  # 사용 통계 전송 끄기

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama, OllamaEmbeddings
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms.base import InstructorBaseRagasLLM
from ragas.metrics.collections import (
    AnswerAccuracy,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)

if __package__:
    from .agent import EMBED_MODEL, LLM_MODEL, OLLAMA_URL, ROOT, AgentError, run_agent
else:  # python backend/eval_ragas.py 로 직접 실행
    from agent import EMBED_MODEL, LLM_MODEL, OLLAMA_URL, ROOT, AgentError, run_agent

EVAL_SET = ROOT / "eval" / "eval_set.csv"
RESULT_FILE = ROOT / "eval" / "ragas_result.csv"

FAITH, RELEVANCY = "faithfulness", "answer_relevancy"
PRECISION, RECALL, ACCURACY = "context_precision", "context_recall", "answer_accuracy"
METRICS = [FAITH, RELEVANCY, PRECISION, RECALL, ACCURACY]
METRICS_BY_TYPE = {
    "docs": METRICS,
    "answer": [FAITH, RELEVANCY, ACCURACY],
    "open": [FAITH, RELEVANCY],
}

JUDGE_SYSTEM = (
    "You are a strict evaluator. Follow the instruction and return only JSON. "
    "Write every free-text field (question, statements, reason) in Korean."
)


# ---------- Ragas <-> Ollama 어댑터 ----------
# Ollama의 OpenAI 호환 API로는 num_ctx를 지정할 수 없어, ChatOllama를 Ragas 인터페이스에 직접 연결한다.
# 출력은 Ollama의 JSON 스키마 강제 기능을 쓰므로 4b 모델도 형식을 지킨다.
class OllamaJudge(InstructorBaseRagasLLM):
    def __init__(self) -> None:
        self.llm = ChatOllama(
            model=LLM_MODEL,
            base_url=OLLAMA_URL,
            temperature=0,
            num_ctx=16384,  # 예시가 포함된 Ragas 프롬프트 + 문서 4개
            num_predict=4096,
            reasoning=False,
        )

    def _messages(self, prompt: str) -> list:
        return [SystemMessage(JUDGE_SYSTEM), HumanMessage(prompt)]

    def generate(self, prompt: str, response_model: type) -> Any:
        return self.llm.with_structured_output(response_model).invoke(self._messages(prompt))

    async def agenerate(self, prompt: str, response_model: type) -> Any:
        return await self.llm.with_structured_output(response_model).ainvoke(self._messages(prompt))


class OllamaRagasEmbedding(BaseRagasEmbedding):
    def __init__(self) -> None:
        super().__init__()
        self.model = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_URL)

    def embed_text(self, text: str, **kwargs: Any) -> list[float]:
        return self.model.embed_query(text)

    async def aembed_text(self, text: str, **kwargs: Any) -> list[float]:
        return await self.model.aembed_query(text)


# ---------- 1. 에이전트 실행 ----------
def load_eval_set(path: Path, limit: int | None) -> list[dict[str, str]]:
    if not path.is_file():
        sys.exit(f"[실패] 평가셋이 없습니다: {path}")
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for i, row in enumerate(rows, 1):
        if row["type"] not in METRICS_BY_TYPE:
            sys.exit(f"[실패] {path.name} {i}번 문항의 type이 잘못되었습니다: {row['type']}")
    return rows[:limit]


def matches(key: str, text: str) -> bool | None:
    """key가 비어 있으면 None(해당 없음). 답변의 띄어쓰기와 굵은 글씨 표시는 무시한다."""
    if not key:
        return None
    compact = re.sub(r"[\s*]", "", text)
    return all(re.search(re.sub(r"\s", "", part), compact) for part in key.split(" && "))


def collect(row: dict[str, str]) -> dict[str, Any]:
    """질문 하나를 실행해 답변과 컨텍스트를 모은다."""
    started = time.perf_counter()
    state = run_agent(row["question"])
    tools = state.get("tool_results", [])
    used = [r["tool"] for r in tools]
    expected = row["expected_tool"]
    return {
        **row,
        "answer": state["answer"],
        "docs": [d.page_content for d in state["retrieved_docs"]],
        "tool_outputs": [f"{r['tool']} 결과: {r['output']}" for r in tools],
        "sources": state["sources"],
        "used_tools": used,
        "tool_ok": not used if expected == "none" else expected in used,
        "doc_ok": matches(row["doc_key"], "\n".join(d.page_content for d in state["retrieved_docs"])),
        "answer_ok": matches(row["answer_key"], state["answer"]),
        "logs": state["logs"],
        "leaked": bool(row["forbidden"] and re.search(row["forbidden"], state["answer"])),
        "seconds": time.perf_counter() - started,
    }


# ---------- 2. 채점 ----------
def build_metrics() -> dict[str, Any]:
    judge, embedding = OllamaJudge(), OllamaRagasEmbedding()
    return {
        FAITH: Faithfulness(llm=judge),
        # temperature=0이라 여러 번 생성해도 같은 질문이 나오므로 1회만
        RELEVANCY: AnswerRelevancy(llm=judge, embeddings=embedding, strictness=1),
        PRECISION: ContextPrecision(llm=judge),
        RECALL: ContextRecall(llm=judge),
        ACCURACY: AnswerAccuracy(llm=judge),
    }


async def score_one(name: str, metric: Any, s: dict[str, Any]) -> tuple[float, str]:
    """(점수, 오류) 반환. 채점에 실패한 지표는 NaN으로 두고 평균에서 뺀다."""
    question, answer, truth = s["question"], s["answer"], s["ground_truth"]
    # 검색 지표는 retrieved_docs만 보고, faithfulness는 답변의 실제 근거인 도구 결과까지 본다
    if name in (PRECISION, RECALL):
        if not s["docs"]:
            return 0.0, ""  # 문서에 답이 있는데 하나도 못 찾았으므로 검색 실패
        args = {"user_input": question, "reference": truth, "retrieved_contexts": s["docs"]}
    elif name == FAITH:
        contexts = s["docs"] + s["tool_outputs"]
        if not contexts:
            return math.nan, "근거 자료 없음"
        args = {"user_input": question, "response": answer, "retrieved_contexts": contexts}
    elif name == ACCURACY:
        args = {"user_input": question, "response": answer, "reference": truth}
    else:
        args = {"user_input": question, "response": answer}
    try:
        value = float((await metric.ascore(**args)).value)
    except Exception as e:
        return math.nan, f"{type(e).__name__}: {str(e).splitlines()[0][:120] if str(e) else ''}"
    return value, "채점 결과 없음" if math.isnan(value) else ""


async def score_all(samples: list[dict[str, Any]]) -> None:
    metrics = build_metrics()
    for i, s in enumerate(samples, 1):
        names = METRICS_BY_TYPE[s["type"]]
        results = await asyncio.gather(*(score_one(n, metrics[n], s) for n in names))
        s["scores"] = {n: value for n, (value, _) in zip(names, results)}
        s["errors"] = [f"{n}: {error}" for n, (_, error) in zip(names, results) if error]
        print(f"  {i:>2}/{len(samples)} 채점 완료", flush=True)


# ---------- 3. 출력 ----------
def mean(values: list[float]) -> float:
    valid = [v for v in values if not math.isnan(v)]
    return sum(valid) / len(valid) if valid else math.nan


def cell(value: float | None) -> str:
    if value is None:
        return "-"
    return "실패" if math.isnan(value) else f"{value:.2f}"


def mark(ok: bool | None) -> str:
    return "-" if ok is None else "O" if ok else "X"


def count(samples: list[dict[str, Any]], key: str) -> str:
    values = [s[key] for s in samples if s[key] is not None]
    return f"{sum(values)}/{len(values)}"


def print_report(samples: list[dict[str, Any]]) -> None:
    short = ["faith", "relev", "prec", "recall", "accur"]
    print("\n[3/3] 결과 (0~1, 높을수록 좋음 / -: 해당 없음)")
    print("  " + "번호".ljust(4) + "".join(h.rjust(8) for h in short) + "    문서 정답 도구  분류 | 질문")
    for i, s in enumerate(samples, 1):
        cells = "".join(cell(s["scores"].get(m)).rjust(8) for m in METRICS)
        print(f"  {i:<6}{cells}    {mark(s['doc_ok'])}    {mark(s['answer_ok'])}    {mark(s['tool_ok'])}     {s['category']} | {s['question']}")

    print("\n  평균")
    for m in METRICS:
        values = [s["scores"][m] for s in samples if m in s["scores"]]
        failed = sum(math.isnan(v) for v in values)
        note = f", 채점 실패 {failed}" if failed else ""
        print(f"    {m:<18} {cell(mean(values)) if values else '-':>5}  ({len(values)}문항{note})")
    print(f"    정답 문서 찾음      {count(samples, 'doc_ok')}")
    print(f"    정답 키워드 포함    {count(samples, 'answer_ok')}")
    print(f"    도구 선택 정확도    {count(samples, 'tool_ok')}")
    print(f"    평균 응답 시간      {mean([s['seconds'] for s in samples]):.1f}초")

    for i, s in enumerate(samples, 1):
        if s["leaked"]:
            print(f"  [경고] {i}번: 답변에 금지 표현이 있음 ({s['forbidden']})")
        if not s["tool_ok"]:
            print(f"  [확인] {i}번: 기대 도구 {s['expected_tool']}, 실제 {', '.join(s['used_tools']) or 'none'}")
        for error in s["errors"]:
            print(f"  [채점 실패] {i}번 {error}")


def save_results(samples: list[dict[str, Any]], path: Path) -> None:
    columns = ["category", "question", "answer", "ground_truth", *METRICS,
               "doc_ok", "answer_ok", "used_tools", "tool_ok", "leaked", "logs", "sources", "docs", "tool_outputs", "errors", "seconds"]
    with path.open("w", encoding="utf-8-sig", newline="") as f:  # Excel에서 바로 열리도록 BOM
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for s in samples:
            row = {k: "\n---\n".join(v) if isinstance(v, list) else v for k, v in s.items()}
            scores = {m: "" if math.isnan(v) else round(v, 4) for m, v in s["scores"].items()}
            writer.writerow({**row, **scores, "seconds": round(s["seconds"], 1)})


def main() -> None:
    parser = argparse.ArgumentParser(description="gwt-nz-agent Ragas 평가")
    parser.add_argument("--limit", type=int, help="앞에서부터 평가할 문항 수")
    parser.add_argument("--set", type=Path, default=EVAL_SET, help="평가셋 CSV 경로")
    args = parser.parse_args()
    rows = load_eval_set(args.set, args.limit)
    is_default = args.set.resolve() == EVAL_SET.resolve()
    result_file = RESULT_FILE if is_default else RESULT_FILE.with_name(f"ragas_result_{args.set.stem}.csv")

    print(f"[1/3] 에이전트 실행 ({len(rows)}문항, {LLM_MODEL} @ {OLLAMA_URL})")
    samples = []
    for i, row in enumerate(rows, 1):
        samples.append(collect(row))
        print(f"  {i:>2}/{len(rows)} {samples[-1]['seconds']:5.1f}초  {row['question']}", flush=True)

    print(f"[2/3] Ragas 채점 (심판 {LLM_MODEL}, 임베딩 {EMBED_MODEL})")
    asyncio.run(score_all(samples))

    print_report(samples)
    save_results(samples, result_file)
    print(f"\n상세 결과: {result_file}")


if __name__ == "__main__":
    try:
        main()
    except AgentError as e:
        sys.exit(f"[실패] {e}")
    except Exception as e:
        sys.exit(f"[실패] {type(e).__name__}: {e}\n  Ollama 주소({OLLAMA_URL})와 모델({LLM_MODEL}, {EMBED_MODEL})을 확인하세요.")

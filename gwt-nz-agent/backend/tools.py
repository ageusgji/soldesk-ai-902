"""에이전트 도구 3종: calculator, web_search, wiki_search

단독 테스트: python backend/tools.py
"""
from __future__ import annotations

import ast
import math
import operator
import re
from types import SimpleNamespace

import requests
import wikipedia
from ddgs import DDGS
from ddgs.exceptions import DDGSException
from langchain_core.tools import tool

HTTP_TIMEOUT = 10
SNIPPET_CHARS = 300  # num_ctx 8192 안에 문서와 함께 들어가도록 제한
ERROR_CHARS = 150

wikipedia.set_lang("ko")
wikipedia.wikipedia.API_URL = "https://ko.wikipedia.org/w/api.php"  # 라이브러리 기본값은 http
wikipedia.set_user_agent("gwt-nz-agent/0.1 (educational project)")


def _wiki_get(url: str, **kwargs) -> requests.Response:
    """wikipedia 1.4.0은 timeout이 없고 429 같은 오류 응답도 JSON으로 읽으려 하므로 보완한다."""
    response = requests.get(url, timeout=HTTP_TIMEOUT, **kwargs)
    response.raise_for_status()
    return response


wikipedia.wikipedia.requests = SimpleNamespace(get=_wiki_get)

# ---------- calculator ----------
MAX_EXPRESSION = 200
_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_SYMBOLS = str.maketrans({"×": "*", "÷": "/", "−": "-", "–": "-", "（": "(", "）": ")"})


def _evaluate(node: ast.AST) -> int | float:
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):  # bool 제외
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        return _BINARY[type(node.op)](_evaluate(node.left), _evaluate(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_evaluate(node.operand))
    raise ValueError("숫자와 + - * / // % 괄호만 사용할 수 있습니다")


@tool
def calculator(expression: str) -> str:
    """사칙연산 수식을 계산한다.
    점수 합계, 건물·양 카드 비용, 달러·골드 같은 자원 계산처럼 숫자 계산이 필요할 때 사용한다.
    Args:
        expression: 숫자와 + - * / // % 괄호로만 된 수식. 예: "3*4 + 12//5"
    """
    try:
        normalized = expression.translate(_SYMBOLS).strip()
        normalized = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", normalized)  # 1,000 -> 1000
        if len(normalized) > MAX_EXPRESSION:
            raise ValueError(f"수식이 너무 깁니다 (최대 {MAX_EXPRESSION}자)")
        result = _evaluate(ast.parse(normalized, mode="eval"))
        if not math.isfinite(result):
            raise ValueError("계산할 수 있는 범위를 넘었습니다")
        if isinstance(result, float):
            result = round(result, 6)  # 0.1+0.2 오차 제거
            result = int(result) if result.is_integer() else result
        return f"{normalized} = {result}"
    except ZeroDivisionError:
        return "도구 오류: 0으로 나눌 수 없습니다"
    except SyntaxError:
        return f"도구 오류: 수식 형식이 잘못되었습니다: {expression}"
    except Exception as e:
        return f"도구 오류: {e}"


# ---------- web_search ----------
GAME_EN = "Great Western Trail New Zealand"
# 한국어 검색이 비었을 때 쓸 영문 키워드. 왼쪽 표현이 검색어에 있으면 오른쪽을 붙인다.
KEYWORDS_EN = {
    r"초반|오프닝": "opening",
    r"초보|입문|처음": "beginner",
    r"전략|공략|팁|운영": "strategy",
    r"후기|리뷰|평가": "review",
    r"1인|솔로|사라": "solo mode",
    r"확장": "expansion",
    r"룰|규칙|에라타": "rules",
    r"점수|승점": "scoring",
    r"건물": "buildings",
    r"일꾼|양치기|건축가|항해사|양털깎이": "workers",
    r"디자이너|작가": "designer",
}


def _english_query(query: str) -> str:
    words = [en for pattern, en in KEYWORDS_EN.items() if re.search(pattern, query)]
    return " ".join([GAME_EN, *(words[:3] or ["strategy"])])


def _search(query: str, region: str, backend: str = "duckduckgo") -> list[dict]:
    """결과가 없으면 빈 목록. 그 밖의 오류는 그대로 올린다."""
    try:
        return DDGS(timeout=HTTP_TIMEOUT).text(
            query, region=region, max_results=3, backend=backend
        )
    except DDGSException as e:
        if "No results" in str(e):
            return []
        raise


@tool
def web_search(query: str) -> str:
    """DuckDuckGo로 웹을 검색한다.
    룰북에 없는 최신 정보, 전략·공략, 플레이어 후기, 확장판 소식이 필요할 때 사용한다.

    Args:
        query: 게임 이름을 포함한 검색어. 예: "그레이트 웨스턴 트레일 뉴질랜드 초반 전략"
    """
    try:
        notice = ""
        results = _search(query, "kr-kr")
        if not results:
            english = _english_query(query)
            # DuckDuckGo가 일시적으로 빈 결과를 줄 때가 있어, 마지막에는 ddgs의 다른 검색 엔진도 쓴다
            results = _search(english, "us-en") or _search(english, "us-en", backend="auto")
            if not results:
                return f"검색 결과 없음: {query} / {english}"
            notice = f"(한국어 결과가 없어 영문으로 검색함: {english})\n\n"
        return notice + "\n\n".join(
            f"[{i}] {r.get('title', '')}\n{r.get('body', '')[:SNIPPET_CHARS]}\nURL: {r.get('href', '')}"
            for i, r in enumerate(results, 1)
        )
    except Exception as e:
        return f"도구 오류: 웹 검색 실패 ({str(e)[:ERROR_CHARS]})"


# ---------- wiki_search ----------
@tool
def wiki_search(keyword: str) -> str:
    """한국어 위키백과에서 표제어의 요약을 가져온다.
    게임 배경이 되는 지명·역사·동물이나 디자이너 등 일반 상식 설명이 필요할 때 사용한다. 게임 룰에는 쓰지 않는다.

    Args:
        keyword: 문장이 아닌 위키백과 표제어 하나. 예: "웰링턴"
    """
    try:
        summary = wikipedia.summary(keyword, sentences=3, auto_suggest=False)
        url = f"https://ko.wikipedia.org/wiki/{requests.utils.quote(keyword.replace(' ', '_'))}"
        return f"{summary}\nURL: {url}"
    except wikipedia.DisambiguationError as e:
        return f"'{keyword}'은(는) 뜻이 여러 개입니다. 후보: {', '.join(e.options[:5])}"
    except wikipedia.PageError:
        return f"검색 결과 없음: 위키백과에 '{keyword}' 문서가 없습니다"
    except requests.HTTPError as e:
        return f"도구 오류: 위키백과 응답 오류 (HTTP {e.response.status_code}, 429면 잠시 후 재시도)"
    except Exception as e:
        return f"도구 오류: 위키백과 검색 실패 ({str(e)[:ERROR_CHARS]})"


TOOLS = [calculator, web_search, wiki_search]


if __name__ == "__main__":
    for t, arg in [
        (calculator, "3*4 + 12//5"),
        (calculator, "__import__('os')"),
        (web_search, "그레이트 웨스턴 트레일 뉴질랜드 전략"),
        (wiki_search, "웰링턴"),
    ]:
        print(f"\n[{t.name}] {arg}\n{t.invoke({next(iter(t.args)): arg})}")

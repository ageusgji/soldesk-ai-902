"""RAG DB 사전 빌드: data/{rulebook,faq,errata} -> chroma_db (컬렉션 gwt_nz)

실행: python backend/build_db.py
"""
from __future__ import annotations

import csv
import io
import os
import re
import shutil
import sqlite3
import sys
import unicodedata
import uuid
from collections import Counter
from contextlib import closing
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
CHROMA_DIR = ROOT / "chroma_db"
COLLECTION = "gwt_nz"
STAGING = f"{COLLECTION}_building"

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
EMBED_MODEL = "bge-m3"

CHUNK_SIZE = 600
CHUNK_OVERLAP = 100
BATCH_SIZE = 64

# doc_type(=폴더명) -> (priority, 허용 확장자)
SOURCES: dict[str, tuple[int, set[str]]] = {
    "rulebook": (1, {".pdf", ".txt"}),
    "faq": (2, {".pdf", ".txt", ".csv"}),
    "errata": (3, {".pdf", ".txt"}),
}


class BuildError(Exception):
    """사용자가 조치할 수 있는 빌드 실패."""


def clean(text: str) -> str:
    # macOS에서 온 자모 분리(NFD) 한글을 합치고, 일부 PDF가 내뱉는 NUL 제거
    return unicodedata.normalize("NFC", text).replace("\x00", "").strip()


def read_text(path: Path) -> str:
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "cp949"):  # cp949: 한글 Excel에서 저장한 CSV
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("UTF-8 또는 CP949로 읽을 수 없는 파일")

import pymupdf

def load_pdf(path: Path) -> list[tuple[str, dict]]:
    """페이지당 1문서. page는 1부터 시작."""
    with pymupdf.open(path) as doc:
        return [(page.get_text("text") or "", {"page": n}) for n, page in enumerate(doc, 1)]


def load_txt(path: Path) -> list[tuple[str, dict]]:
    return [(read_text(path), {})]


def load_csv(path: Path) -> list[tuple[str, dict]]:
    """행당 1문서. '헤더: 값' 형태로 합쳐 질문과 답변이 같은 문서에 남게 한다."""
    reader = csv.DictReader(io.StringIO(read_text(path), newline=""), restval="")
    rows = []
    for row in reader:
        # 헤더보다 열이 많은 행은 key가 None이고 값이 list
        extra = row.pop(None, [])
        lines = [f"{k}: {v.strip()}" for k, v in row.items() if v.strip()]
        lines += [v.strip() for v in extra if v.strip()]
        rows.append(("\n".join(lines), {}))
    return rows


LOADERS = {".pdf": load_pdf, ".txt": load_txt, ".csv": load_csv}


def load_folder(doc_type: str) -> tuple[list[Document], int, list[str]]:
    """(문서 목록, 읽은 파일 수, 경고) 반환."""
    priority, extensions = SOURCES[doc_type]
    folder = DATA_DIR / doc_type
    docs: list[Document] = []
    warnings: list[str] = []
    file_count = 0

    if not folder.is_dir():
        return docs, 0, [f"폴더 없음: data/{doc_type}"]

    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.name.startswith((".", "~$")):
            continue
        source = unicodedata.normalize("NFC", path.name)
        suffix = path.suffix.lower()
        if suffix not in extensions:
            warnings.append(f"지원하지 않는 형식이라 건너뜀: {doc_type}/{source}")
            continue
        try:
            loaded = LOADERS[suffix](path)
        except Exception as e:
            raise BuildError(f"{doc_type}/{source} 로드 실패: {e}") from e

        file_docs = [
            Document(
                page_content=text,
                metadata={
                    "source": source,
                    "doc_type": doc_type,
                    "priority": priority,
                    **extra,
                },
            )
            for raw, extra in loaded
            if (text := clean(raw))
        ]
        if not file_docs:
            warnings.append(f"텍스트 없음(스캔 PDF면 OCR 필요): {doc_type}/{source}")
            continue
        if suffix == ".pdf" and len(file_docs) < len(loaded):
            blank = len(loaded) - len(file_docs)
            warnings.append(
                f"{doc_type}/{source}: {len(loaded)}쪽 중 {blank}쪽에서 텍스트를 못 읽음"
            )
        file_count += 1
        docs.extend(file_docs)

    if not docs:
        warnings.append(f"로드된 문서 없음: data/{doc_type}")
    return docs, file_count, warnings


HEADING = re.compile(r"^(?:=+ .+ =+|\d+\. .+|\[.+\])$")
SUB_HEADING = re.compile(r"^\[.{1,10}\]$")  # [a면], [b면]


def split_rules(text: str) -> list[str]:
    """규칙 하나가 청크 하나가 되도록 나눈다. 여러 규칙이 섞인 청크는 임베딩이 흐려져 검색에서 밀린다.

    - 'Q: ... A: ...'는 질문과 답 한 쌍
    - '- ' 항목은 들여쓴 하위 줄까지 묶고, 앞에 제목을 붙여 어떤 규칙인지 알 수 있게 한다
    이런 구조가 없는 글은 나누지 않고 그대로 돌려준다."""
    if re.search(r"^Q:", text, re.MULTILINE):
        return [part.strip() for part in re.split(r"\n(?=Q:)", text) if part.strip()]
    if not re.search(r"^- ", text, re.MULTILINE):
        return [text]

    units: list[str] = []
    heading = sub = ""
    body: list[str] = []

    def flush() -> None:
        if body:
            units.append("\n".join([h for h in (heading, sub) if h] + body))
            body.clear()

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            flush()
        elif SUB_HEADING.match(line):
            flush()
            sub = stripped
        elif HEADING.match(line):
            flush()
            heading, sub = stripped, ""
        else:
            if line.startswith("- "):
                flush()
            body.append(line.rstrip())
    flush()
    return units


def split(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    units = [
        Document(page_content=unit, metadata=doc.metadata)
        for doc in docs
        for unit in split_rules(doc.page_content)
    ]
    return splitter.split_documents(units)  # 600자를 넘는 규칙만 다시 나뉜다


def drop_collection(client, name: str) -> None:
    if name in {c.name for c in client.list_collections()}:
        client.delete_collection(name)


def remove_orphan_segments() -> None:
    """Chroma는 컬렉션을 지워도 인덱스 폴더(UUID 이름)를 남기므로, 미사용 폴더를 정리한다."""
    db_file = CHROMA_DIR / "chroma.sqlite3"
    if not db_file.is_file():
        return
    try:
        with closing(sqlite3.connect(db_file)) as conn:
            used = {row[0] for row in conn.execute("SELECT id FROM segments")}
    except sqlite3.Error:
        return  # 용량 정리일 뿐이므로 실패해도 빌드는 계속
    for path in CHROMA_DIR.iterdir():
        try:
            uuid.UUID(path.name)
        except ValueError:
            continue
        if path.is_dir() and path.name not in used:
            shutil.rmtree(path, ignore_errors=True)


def build_index(chunks: list[Document]) -> int:
    """임시 컬렉션에 전부 적재한 뒤 교체한다. 도중에 실패하면 기존 DB는 그대로 남는다."""
    embeddings = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_URL)
    try:
        embeddings.embed_query("연결 확인")
    except Exception as e:
        raise BuildError(
            f"임베딩 호출 실패 ({OLLAMA_URL}, {EMBED_MODEL}): {e}\n"
            f"  Ollama 실행 여부와 `ollama pull {EMBED_MODEL}`을 확인하세요."
        ) from e

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    remove_orphan_segments()
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    drop_collection(client, STAGING)  # 이전 빌드가 중단되며 남긴 것

    store = Chroma(
        client=client,
        collection_name=STAGING,
        embedding_function=embeddings,
        collection_metadata={"hnsw:space": "cosine"},
    )
    try:
        for start in range(0, len(chunks), BATCH_SIZE):
            store.add_documents(chunks[start : start + BATCH_SIZE])
            print(f"\r  임베딩 {min(start + BATCH_SIZE, len(chunks))}/{len(chunks)}", end="", flush=True)
        print()
    except BaseException as e:  # Ctrl+C 포함
        print()
        drop_collection(client, STAGING)
        if isinstance(e, Exception):
            raise BuildError(f"적재 중 실패, 기존 DB는 그대로입니다: {e}") from e
        raise

    drop_collection(client, COLLECTION)
    client.get_collection(STAGING).modify(name=COLLECTION)
    return client.get_collection(COLLECTION).count()


def main() -> int:
    print("[1/3] 문서 로드")
    docs: list[Document] = []
    warnings: list[str] = []
    for doc_type, (priority, _) in SOURCES.items():
        folder_docs, files, folder_warnings = load_folder(doc_type)
        docs += folder_docs
        warnings += folder_warnings
        print(f"  {doc_type:<9} priority={priority}  파일 {files:>3}개  문서 {len(folder_docs):>4}개")
    print(f"  합계 문서 {len(docs)}개 (PDF는 쪽, CSV는 행, TXT는 파일 단위)")
    for warning in warnings:
        print(f"  [경고] {warning}")
    if not docs:
        raise BuildError("로드된 문서가 없어 중단합니다. 기존 DB는 그대로입니다.")

    print(f"[2/3] 청킹 (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    chunks = split(docs)
    counts = Counter(c.metadata["doc_type"] for c in chunks)
    for doc_type in SOURCES:
        print(f"  {doc_type:<9} 청크 {counts[doc_type]:>5}개")
    print(f"  전체 청크 {len(chunks)}개")

    print(f"[3/3] 벡터 DB 빌드 ({EMBED_MODEL} @ {OLLAMA_URL})")
    total = build_index(chunks)
    print(f"완료: {CHROMA_DIR} / 컬렉션 {COLLECTION} / {total}개 저장")
    return 0


if __name__ == "__main__":
    # Windows 콘솔(cp949)에서 출력 불가 문자 때문에 죽지 않게 함
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")
    try:
        sys.exit(main())
    except BuildError as e:
        print(f"[실패] {e}", file=sys.stderr)
        sys.exit(1)

## gwt-nz-agent 개발 진행 및 Ragas 평가 결과 (2026-12-30)

### 1. 구현 현황
- **데이터 구축**: 한국어판 룰북·부록(`gwt_nz_appendix.txt`), 1인 모드(`gwt_nz_solo_mode.txt`), FAQ 등 총 17개 청크 ChromaDB(`gwt_nz`, `bge-m3`) 적재 완료
- **에이전트 파이프라인**: `analyze_query → retrieve_rag → rag_grader → tool_node → generate_answer` (LangGraph, `qwen3.5:4b`)
- **도구 연동**: `calculator`, `web_search` (한글/영문 fallback), `wiki_search`

### 2. Ragas 평가 추이 (11문항)
| 지표 | 1차 (v1) | 2차 (v2) | 3차 (v3) | 비고 |
| :--- | :---: | :---: | :---: | :--- |
| 도구 선택 정확도 | 7/11 | 9/11 | **10/11** | 4번 외 전 문항 정상 라우팅 |
| faithfulness | 0.50 | 0.50 | **0.66** | +0.16 상승 |
| answer_relevancy | 0.44 | 0.54 | **0.56** | +0.12 상승 |
| context_recall | 0.76 | **0.83** | 0.74 | 검색 재현율 양호 |
| context_precision | **0.72** | 0.68 | 0.52 | 4B 리랭킹 변동성 존재 |
| answer_accuracy | 0.53 | **0.65** | 0.47 | 4·5·6·8번 변동 확인 |
| 평균 응답 시간 | 10.5초 | 12.3초 | 11.8초 | H200 Ollama 기준 |

### 3. 주요 개선 및 다음 작업
- **완료**: 한국어판 공식 용어 통일(`파운드 → 달러`, `장인 → 건축가`, `선원 → 항해사`), 11번 전략 질문의 1인 모드('사라') 규칙 혼용 경고 제거
- **진행 중**: 4·6번 비용 질문의 `calculator` 오호출 및 `clear_match` 이후 5번 정확도 하락 원인 보완
- **다음 단계**: FastAPI SSE 스트리밍 백엔드 + Streamlit 프론트엔드 연결, Docker Compose 및 GitHub Actions 배포

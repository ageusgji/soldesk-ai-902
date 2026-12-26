# travel-mini

19일차 여행사 RAG를 Docker 실습용으로 가볍게 줄인 프로젝트입니다. (FastAPI 백엔드 + Streamlit 화면, 벡터 DB · 재순위 없음)

```
travel-mini/
├─ backend/   main.py (FastAPI) · rag_core.py (검색 함수) · requirements.txt · Dockerfile
├─ frontend/  app.py (Streamlit) · requirements.txt · Dockerfile
├─ data/      여행 문서 11개 (이미지 안 /data 로 복사)
├─ tests/     단위 테스트 (예제 109 CI 가 자동으로 돌림)
├─ ci/        deploy.yml (GitHub 저장소의 .github/workflows/deploy.yml 로 만든다)
├─ docker-compose.yml · .env.example · .dockerignore · .gitignore · setup.cfg (flake8 설정)
```

## 포트

| 용도 | 백엔드 | 화면 | 예: 3번 | 강사 |
|---|---|---|---|---|
| 테스트 (python · streamlit 직접 실행) | 80XX | 85XX | 8003 · 8503 | 8016 · 8516 |
| Docker 배포 (테스트 + 100) | 81XX | 86XX | 8103 · 8603 | 8100 · 8600 |

## 모델 (수업용 Ollama 컨테이너)

컨테이너에서는 서버 OS의 Ollama(11434)에 닿지 않습니다(방화벽).
강사가 띄운 수업용 Ollama 컨테이너 `sdt-ollama-class` 를 네트워크 `sdt-class-net` 으로 함께 씁니다.
백엔드 · 화면 컨테이너는 GPU를 쓰지 않습니다.

```bash
docker network ls | grep sdt-class-net        # 있어야 함
docker ps | grep sdt-ollama-class             # Up 이어야 함
```

## 예제 106 · 첫 컨테이너와 포트 연결 (Docker 기초)

```bash
docker pull python:3.11-slim
docker run --rm python:3.11-slim python -c "print('컨테이너 안에서 실행')"
docker images | grep python
docker run -d --name porttest-$USER -p 81XX:8000 python:3.11-slim python -m http.server 8000
curl -s localhost:81XX | head -3
docker rm -f porttest-$USER
```

## 예제 107 · 백엔드 컨테이너 하나 (travel-mini 폴더에서)

Ollama 없이도 서버는 켜집니다. `/health` 의 `"ollama"` 가 `not_connected` 이면 `--network sdt-class-net` 을 빠뜨린 것입니다.

```bash
docker build -t travel-mini-backend:$USER -f backend/Dockerfile .
docker images | grep travel-mini
# ① Ollama 없이 먼저: /health · /docs 확인
docker run -d --name mini-backend-$USER -p 81XX:8000 travel-mini-backend:$USER
curl localhost:81XX/health                 # "ollama": "not_connected"
docker rm -f mini-backend-$USER
# ② 수업용 Ollama 네트워크에 붙여서: /chat 까지
docker run -d --name mini-backend-$USER -p 81XX:8000 --network sdt-class-net travel-mini-backend:$USER
docker logs -f mini-backend-$USER          # [준비] 문서 조각 37개 임베딩 완료 가 나오면 Ctrl + C (로그 보기만 끝남)
curl localhost:81XX/health                 # 브라우저: localhost:81XX/docs
docker rm -f mini-backend-$USER            # 끝낼 때 (compose 전에 꼭)
```

## 예제 108 · compose 로 백엔드 + 화면

```bash
cp .env.example .env        # sXX · 81XX · 86XX 를 내 번호로 바꾼다
docker compose config | grep -E "published|container_name"   # 내 포트 · 이름 확인
docker compose up -d          # 백엔드는 예제 107 이미지 그대로 · 화면만 처음 한 번 빌드
                              # (Dockerfile · requirements.txt 를 고쳤을 때만 --build)
docker compose ps
docker compose logs -f backend
# 브라우저: localhost:86XX (화면) · localhost:81XX/docs (백엔드)
docker compose down          # 끝낼 때 (내 이미지까지 지우려면 docker compose down --rmi all)
```

prune 명령(system · image · container · volume · network prune)은 서버 전체를 지우므로 쓰지 않습니다.
`docker ps` 에 보이는 다른 과정의 컨테이너는 건드리지 않습니다.

## 단위 테스트

```bash
pip install pytest numpy
pytest -q
```

## 강사 준비 (수업용 Ollama 컨테이너, 처음 한 번)

```bash
docker network create sdt-class-net
docker run -d --name sdt-ollama-class --runtime=nvidia \
  --gpus 'device=GPU-2ea06ff7-0024-5a60-ccd7-10a5663c5f44' \
  --network sdt-class-net -p 127.0.0.1:11800:11434 \
  -v sdt-ollama-class:/root/.ollama \
  -e OLLAMA_MAX_LOADED_MODELS=2 -e OLLAMA_NUM_PARALLEL=4 \
  --restart=no ollama/ollama:0.32.3
docker exec sdt-ollama-class ollama pull qwen3.5:4b
docker exec sdt-ollama-class ollama pull bge-m3
```

수업 전 `docker start sdt-ollama-class` · 수업 후 `docker stop sdt-ollama-class` (사용 후 GPU 반환).

## 예제 109 · GitHub Actions CI (자동 검사)

내 PC에서 먼저 확인 (travel-mini 폴더):

```bash
pip install flake8 pytest numpy
flake8 .        # 아무것도 안 나오면 통과
pytest -q       # 4 passed
```

GitHub 에 올리기 (웹 화면만 사용):

1. GitHub → New repository → 이름 `travel-mini` → Create
2. uploading an existing file → travel-mini 폴더 안의 파일 · 폴더를 끌어다 놓기 (`.env` 는 올리지 않음) → Commit changes
3. Add file → Create new file → 이름 칸에 `.github/workflows/deploy.yml` → `ci/deploy.yml` 내용 붙여 넣기 → Commit changes
4. Actions 탭 → `travel-mini CI` → 초록 체크 확인 (실패하면 빨간 X 를 눌러 어느 단계인지 본다)

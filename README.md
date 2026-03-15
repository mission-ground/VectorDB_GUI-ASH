# Vector Database Explorer

RAG(Retrieval-Augmented Generation) 시스템에서 사용하는 벡터 데이터베이스를 손쉽게 점검하고 디버깅하기 위한 Streamlit 기반 GUI 도구입니다. 현재 버전은 FAISS와 Chroma를 함께 지원하며, 이후 Qdrant, Milvus 같은 백엔드도 같은 구조로 확장할 수 있도록 설계했습니다.

## 주요 기능

- FAISS 컬렉션(인덱스) 목록 조회
- Chroma Persistent DB 컬렉션 목록 조회
- 벡터 개수, 차원 수, 인덱스/거리 공간 정보 확인
- `sentence-transformers/all-MiniLM-L6-v2` 기반 의미 검색
- 검색 결과의 문서 청크, 메타데이터, 유사도 점수 확인
- 간단한 벡터 통계 및 임베딩 분포 확인

## 프로젝트 구조

```text
frontend/
  app.py
  pages/
    collections.py
    search.py
    documents.py
    stats.py
backend/
  services/
    vector_service.py
    explorer_service.py
    faiss_service.py
    chroma_service.py
    embedding_service.py
  models/
    document.py
data/
  sample_index/
    documents.json
utils/
  config.py
requirements.txt
README.md
```

## 아키텍처

프로젝트는 아래와 같은 계층 구조를 사용합니다.

```text
Streamlit 프론트엔드
  -> 서비스 레이어
    -> 벡터 DB 어댑터(FAISS, Chroma)
```

현재 구현된 어댑터:

- `FaissService`
- `ChromaService`

추후 확장 예정:

- `QdrantService`
- `MilvusService`

## 설치 방법

1. 가상환경을 생성하고 활성화합니다.
2. 의존성을 설치합니다.

```bash
pip install -r requirements.txt
```

## 실행 방법

```bash
streamlit run frontend/app.py
```

## 지원하는 데이터 배치 방식

앱은 기본적으로 `data/` 아래를 스캔합니다.

### 1. FAISS 컬렉션

각 컬렉션은 폴더 하나로 구성합니다.

예시:

```text
data/
  sample_index/
    documents.json
    index.faiss        # 없으면 첫 접근 시 자동 생성
    embeddings.npy     # 없으면 첫 접근 시 자동 생성
```

`documents.json` 예시:

```json
{
  "documents": [
    {
      "document_id": "chunk-001",
      "text": "문서 청크 내용",
      "metadata": {
        "source": "manual.pdf",
        "page": 10,
        "document_id": "chunk-001"
      }
    }
  ]
}
```

### 2. Chroma Persistent DB

Chroma 영속 DB는 `chroma.sqlite3` 파일이 있는 폴더를 자동으로 감지합니다.

예시:

```text
data/
  my_chroma_db/
    chroma.sqlite3
    ...기타 Chroma 내부 파일들...
```

앱은 해당 DB 안의 컬렉션들을 자동으로 읽어서 사이드바에 `[CHROMA] my_chroma_db/컬렉션명` 형태로 표시합니다.

## 샘플 데이터 동작 방식

저장소에는 `data/sample_index/documents.json` 파일로 작은 FAISS 샘플 메타데이터가 포함되어 있습니다.

앱을 처음 실행하면 다음 순서로 동작합니다.

1. 샘플 문서를 로드합니다.
2. `all-MiniLM-L6-v2` 임베딩 모델이 로컬에 없으면 내려받습니다.
3. 정규화된 임베딩을 생성합니다.
4. `data/sample_index/index.faiss` 파일을 생성합니다.
5. 통계 및 벡터 미리보기를 위해 `data/sample_index/embeddings.npy`를 저장합니다.

## 설정

기본 데이터 루트는 `data/` 입니다. 다른 위치를 쓰고 싶다면 아래 환경 변수를 사용할 수 있습니다.

- `VECTOR_EXPLORER_DATA_DIR`: 스캔할 데이터 루트 경로
- `VECTOR_EXPLORER_EMBEDDING_MODEL`: 검색용 임베딩 모델 이름
- `VECTOR_EXPLORER_TOP_K`: 기본 Top K 값

## 참고 사항

- FAISS는 `documents.json` 순서와 벡터 삽입 순서가 일치해야 합니다.
- Chroma는 저장된 컬렉션 거리 공간에 따라 화면용 점수를 계산합니다.
- 프론트엔드는 `ExplorerService`를 통해 백엔드별 구현을 모른 채 동작합니다.
- 앞으로 다른 벡터 DB 백엔드를 추가하더라도 Streamlit 페이지는 거의 바꾸지 않도록 설계했습니다.

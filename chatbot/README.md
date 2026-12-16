# 🔐 가명처리 가이드 챗봇

「가명정보 처리 가이드라인」과 분야별 가이드라인·안내서를 근거로 가명처리·비식별 조치에 대한 질문에 답변하는 RAG(Retrieval-Augmented Generation) 기반 챗봇입니다.

## 1. 프로젝트 배경 (Background)

- 데이터·AI 활용이 늘면서 개인정보를 가명처리해 활용하는 수요가 증가하고 있으나, 가이드라인 분량이 많고 절차가 복잡해 실무자·학생이 필요한 내용을 바로 찾기 어려움
- 가이드라인은 2024년(비정형데이터 가명처리 기준 추가), 2026년(위험도 기반 판단체계 도입) 등 계속 개정되고 있어, 일반 LLM은 최신 기준을 모르거나 예전 기준으로 답할 위험이 있음
- **RAG**를 적용해 최신 가이드라인 원문을 검색한 뒤 그 내용을 근거로 답변하고, 출처(파일명·페이지)를 함께 제시하여 신뢰성을 확보

## 2. 프로젝트 목표 (Objectives)

- 가이드라인 PDF 로딩, 분할, 임베딩 및 벡터 DB 구축
- Query Augmentation을 통한 멀티턴 문맥 반영 검색 ("그 다음 단계는?" 같은 후속 질문 처리)
- 문서 기반 답변 생성, 출처 표시, 문서에 없는 내용에 대한 환각 방지
- Streamlit 기반 웹 챗봇 구현

## 3. 개발 환경 (Development Environment)

| 구분 | 기술 |
|---|---|
| Language | Python 3.11+ |
| IDE | Visual Studio Code |
| LLM | Google Gemini 3.5 Flash-Lite (무료 티어) / Ollama / OpenAI 선택 |
| Framework | LangChain |
| Embedding | jhgan/ko-sroberta-multitask (HuggingFace, 로컬 실행) |
| Vector Database | ChromaDB |
| Web Framework | Streamlit |

## 4. 프로젝트 구성 (Project Structure)

| 파일 및 폴더 | 설명 |
|---|---|
| `config.py` | 경로, 모델 종류, 청크 크기, 챗봇 문구·예시 질문 등 공통 설정 |
| `models.py` | 설정에 따라 임베딩 모델 / LLM 생성 |
| `build_vectordb.py` | PDF 로딩 → 분할 → 임베딩 → ChromaDB 저장 |
| `hybrid_search.py` | BM25 키워드 검색 + 벡터 검색을 결합한 하이브리드 검색 |
| `retriever.py` | Retriever, 답변 생성 Chain, 질문 보강 Chain 구성 |
| `ui_style.py` | 챗봇 화면 디자인 (CSS, 헤더·근거 문서 카드·사이드바 HTML) |
| `.streamlit/config.toml` | Streamlit 테마 색상 설정 |
| `rag.py` | Streamlit 기반 RAG 챗봇 |
| `data/` | 가이드라인 PDF |
| `chroma_store/` | 임베딩된 문서의 벡터 데이터베이스 (자동 생성) |
| `requirements.txt` | Python 라이브러리 목록 |
| `.env.example` | API 키 설정 예시 |

## 5. RAG 시스템 구조 (RAG Architecture)

**벡터 데이터베이스 구축**

가이드라인 PDF → PDF Loader → Text Splitter (1000자 / 200자 중첩) → Embedding → ChromaDB

**질의응답 시스템**

User Query → Query Augmentation → Hybrid Retriever (BM25 키워드 + 벡터, RRF 결합, Top-5) → Relevant Documents → LLM → Answer (+ 출처)

## 6. 주요 기능 (Features)

- **하이브리드 검색**: 벡터 검색(의미 유사도)과 BM25 키워드 검색(조사 제거 + 글자 bigram)을 RRF로 결합해, "익명정보" 같은 정확한 용어 질문도 놓치지 않음
- **가이드라인 근거 답변**: 검색된 가이드라인 내용만으로 답변하고, 없으면 "찾을 수 없습니다"라고 응답
- **분야별 가이드라인 구분**: 일반 질문은 가명정보 처리 가이드라인, 의료·교육·합성데이터·생성형 AI 질문은 해당 분야 문서 기준으로 답하고 근거 문서를 명시
- **버전 관리**: 같은 가이드라인의 여러 버전이 검색되면 최신 버전 기준으로 답하고 변경점 안내
- **출처 표시**: 답변마다 (파일명, 페이지) 표시, 검색된 원문을 펼쳐서 확인 가능
- **멀티턴 대화**: 이전 대화를 참고해 후속 질문을 구체적인 질문으로 변환 후 검색
- **예시 질문 카드**: 기본 개념 / 처리 방법 / 분야별 활용 3가지 분류의 질문 카드를 클릭 한 번으로 질문
- **근거 문서 카드**: 답변 아래에 근거 문서(문서명·페이지)를 카드로 표시하고, 질문 키워드를 형광펜으로 강조, 클릭하면 원문 펼치기
- **UI 디자인**: 네이비·블루 톤의 커스텀 테마, Pretendard 폰트, 상태 칩(문서 수·청크 수·검색 방식·모델)이 있는 헤더
- **면책 안내**: 법률 자문이 아닌 참고 정보임을 화면에 표시
- **무료 실행**: 임베딩은 로컬 HuggingFace 모델, 답변은 Gemini 무료 티어 사용
- **모델 교체**: `config.py`의 `LLM_PROVIDER`, `EMBEDDING_PROVIDER`만 바꾸면 Gemini / Ollama / OpenAI 전환 가능
  (임베딩 모델을 바꾸면 `build_vectordb.py`를 다시 실행해야 함)

## 7. 설치 및 실행 (Installation & Execution)

### Step 1. 가상환경 생성 및 활성화

    python -m venv venv
    .\venv\Scripts\Activate.ps1

### Step 2. 라이브러리 설치

    pip install -r requirements.txt

### Step 3. API 키 설정

[Google AI Studio](https://aistudio.google.com/apikey)에서 무료 API 키를 발급받고, `.env.example`을 복사해 `.env` 파일을 만들어 입력합니다.

    GOOGLE_API_KEY=your_google_api_key

### Step 4. 가이드라인 PDF 넣고 벡터 DB 구축

아래 PDF를 `data/` 폴더에 넣은 후 실행합니다. (파일명에 발행 연도를 남겨두면 최신 버전 판단에 활용됨)
- [개인정보보호위원회 가명정보 안내 페이지](https://pipc.go.kr/np/default/page.do?mCode=D040010000)의 「가명정보 처리 가이드라인」
- 분야별 가이드라인·안내서: [KISA 가이드라인](https://www.kisa.or.kr/2060207), [KISA 안내서](https://www.kisa.or.kr/2060301) 게시판
처음 실행 시 한국어 임베딩 모델(약 400MB)이 자동으로 다운로드됩니다.

    python build_vectordb.py

### Step 5. 챗봇 실행

    python -m streamlit run rag.py

## 8. 데이터 (Dataset)

| 문서 | 발행 | 역할 |
|---|---|---|
| 가명정보 처리 가이드라인 (2026.03.) | 개인정보보호위원회 | 핵심 개념·절차·처리 방법 (메인) |
| 보건의료데이터 활용 가이드라인 (2024.01.) | 보건복지부·개인정보보호위원회 | 보건의료 분야 |
| 교육분야 가명·익명정보 처리 가이드라인 (2025) | 교육부 | 교육 분야 |
| 합성데이터 생성·활용 안내서 | 개인정보보호위원회 | 합성데이터 |
| 생성형 AI 개발·활용을 위한 개인정보 처리 안내서 (2025.08.) | 개인정보보호위원회 | AI 학습 데이터 |

※ 가이드라인 원문의 저작권은 각 발행 기관에 있으며, 본 저장소는 교육 목적으로 활용합니다.

## 9. 한계 및 개선 방향 (Limitations & Future Work)

- PDF의 표·점검표는 텍스트 추출 시 구조가 깨질 수 있어 표 관련 질문의 정확도가 낮을 수 있음 → 표 전용 파서 적용 예정
- 답변은 법률 자문이 아니며 최종 판단은 원문 및 개인정보보호위원회 공식 안내 확인 필요
- 향후 개선: 형태소 분석기 기반 키워드 검색, 재순위화(Re-ranking), 답변 근거 문장 하이라이트, 가명처리 실습 도구 연동

## 10. 참고 자료 (References)

- [개인정보보호위원회](https://www.pipc.go.kr/)
- [LangChain](https://www.langchain.com/)
- [ChromaDB](https://www.trychroma.com/)
- [Streamlit](https://streamlit.io/)
- GPT_AGENT_2025 실습 저장소 (한라대학교 AI정보보안학과)

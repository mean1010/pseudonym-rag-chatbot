# 🔐 가명처리 가이드 챗봇 (RAG 기반)

개인정보보호위원회 「가명정보 처리 가이드라인」과 분야별 가이드라인·안내서를 검색해, **문서를 근거로 가명처리·비식별 조치 질문에 답하는 RAG 챗봇**입니다. 답변마다 근거 문서와 쪽 번호를 함께 보여 줍니다.

> **작성자**: 진민경 (한라대학교 AI정보보안학과) · RAG 기반 챗봇 과제
>
> 교수님 실습 저장소 [GPT_AGENT_2025](https://github.com/jiyeonlee-2930/GPT_AGENT_2025)의 구조를 바탕으로 제작했습니다.

![챗봇 첫 화면](images/screenshot_home.png)

## 📦 저장소 구성

| 항목 | 설명 |
|---|---|
| [`report/가명처리_가이드_챗봇_설명보고서.docx`](report/) | 설명 보고서 (개요, 구조, 구현 상세, 문제 해결 과정, 실행 방법) |
| [`rag_chatbot.zip`](rag_chatbot.zip) | 챗봇 전체 압축파일 (코드 + 가이드라인 PDF, 내려받아 바로 실행 가능) |
| [`chatbot/`](chatbot/) | 챗봇 소스 코드 (모든 파일에 상세 주석) |
| [`images/`](images/) | README용 화면 캡처, 구조도 |
| [`코드_주석달기_과제/`](코드_주석달기_과제/) | 코드 주석달기 과제: LSTM, Transformer Encoder, BERT 실습 코드에 주석 추가 |

## 🧭 주제 선정 배경

- 가명정보 처리 가이드라인은 2024년 2월(비정형데이터 기준 추가), 2026년 3월('위험도 기반' 판단 체계로 전면 개정)처럼 계속 개정됩니다.
- 일반 LLM은 학습 이후의 개정 내용을 모르거나 예전 기준으로 답할 수 있습니다. 최신 원문을 검색해 근거로 넘겨주는 **RAG**가 이 문제에 적합합니다.
- 가이드라인은 분량이 많아(2026년판 334쪽) 필요한 내용을 질문으로 바로 찾을 수 있으면 실무자와 학생 모두에게 유용합니다.

## 🏗️ 시스템 구조

![RAG 시스템 구조](images/architecture.png)

| 구분 | 기술 |
|---|---|
| Language | Python 3.13 |
| Framework | LangChain 1.5 |
| LLM | Google Gemini `gemini-3.5-flash-lite` (무료 티어) |
| Embedding | `jhgan/ko-sroberta-multitask` (HuggingFace, 로컬 실행) |
| Vector DB | ChromaDB |
| 검색 | 하이브리드 검색 (BM25 키워드 + 벡터, RRF 결합) |
| Web | Streamlit |

## ✨ 주요 기능

- **하이브리드 검색**: 벡터 검색(의미)과 BM25 키워드 검색(조사 제거 + 글자 bigram)을 RRF로 결합해 "익명정보" 같은 정확한 용어 질문도 놓치지 않음
- **질문 보강**: "그럼 두 번째 단계는?" 같은 후속 질문을 이전 대화를 반영한 완전한 질문으로 바꿔 검색
- **근거 기반 답변**: 문서에 없는 내용은 "찾을 수 없습니다"라고 답하고, 답변마다 (파일명, 쪽) 출처 표시
- **근거 문서 카드**: 답변 아래에 근거 청크를 카드로 보여 주고 질문 키워드를 형광펜으로 강조, 클릭하면 원문 펼치기
- **무료 실행**: 임베딩은 PC에서, 답변은 Gemini 무료 API로 실행 (`config.py`에서 Ollama·OpenAI로 교체 가능)

## 📚 데이터

| 문서 | 발행 | 역할 |
|---|---|---|
| 가명정보 처리 가이드라인 (2026.03.) | 개인정보보호위원회 | 핵심 개념·절차·처리 방법 |
| 보건의료데이터 활용 가이드라인 (2024.01.) | 보건복지부·개인정보보호위원회 | 보건의료 분야 |
| 합성데이터 생성·활용 안내서 (2024.12.) | 개인정보보호위원회 | 합성데이터 |

※ 가이드라인 원문의 저작권은 각 발행 기관에 있으며, 본 저장소는 교육 목적으로 활용합니다. 원문은 [개인정보보호위원회](https://pipc.go.kr/np/default/page.do?mCode=D040010000), [KISA 가이드라인](https://www.kisa.or.kr/2060207) 게시판에서도 받을 수 있습니다.

## 🚀 실행 방법 (Windows PowerShell)

```powershell
# 1. 저장소 받기 (또는 rag_chatbot.zip을 내려받아 압축 해제)
git clone https://github.com/mean1010/pseudonym-rag-chatbot.git
cd pseudonym-rag-chatbot/chatbot

# 2. 가상환경 생성·활성화
python -m venv venv
Set-ExecutionPolicy -Scope Process RemoteSigned
.\venv\Scripts\Activate.ps1

# 3. 라이브러리 설치
pip install -r requirements.txt

# 4. API 키 설정: .env.example을 복사해 .env를 만들고 Gemini 무료 키 입력
#    (https://aistudio.google.com/apikey 에서 발급)
copy .env.example .env

# 5. 벡터 DB 구축 (처음 한 번, PDF를 바꿨을 때만)
python build_vectordb.py

# 6. 챗봇 실행
python -m streamlit run rag.py
```

## 🛠️ 개발 중 해결한 문제

| 문제 | 해결 |
|---|---|
| OpenAI 크레딧 부족 (`429`) | 로컬 임베딩 + Gemini 무료 API로 전환 |
| Gemini 모델 `404 NOT_FOUND` | 신규 사용자용 `gemini-3.5-flash-lite`로 변경 |
| PDF 깨진 문자로 임베딩 중단 (`TypeError`) | PDF 로딩 시 깨진 문자·제어문자 정제 단계 추가 |
| 챗봇 실행 중 DB 재구축 시 "검색된 문서 0개" | "DB 다시 불러오기" 버튼, 컬렉션 단위 재구축 |
| "익명정보" 질문을 찾지 못함 | BM25 키워드 검색을 더한 하이브리드 검색 도입 |
| 첫 로딩 지연 | 모델이 PC에 있으면 오프라인 모드로 로딩 |

자세한 내용은 [설명 보고서](report/)를 참고하세요.

## ⚠️ 면책

이 챗봇의 답변은 가이드라인 문서를 요약한 참고 정보이며 법률 자문이 아닙니다. 실제 업무 적용 시에는 원문과 개인정보보호위원회 공식 안내를 확인하세요.

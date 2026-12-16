"""
===========================================================================
 프로젝트 공통 설정  —  config.py
===========================================================================
 경로, 사용할 모델, 검색 파라미터, 화면 문구를 한곳에 모아 둔 파일.
 다른 파일들은 모두 `import config`로 이 값을 읽어 쓴다.

 - 이 파일 위치를 기준으로 한 상대경로를 쓰므로 어느 PC에서든 그대로 실행된다.
   (교수님 예제는 D:/... 절대경로라 다른 PC에서 실행이 안 됐음)
 - 모델이나 청크 크기를 바꾸고 싶으면 이 파일만 수정하면 된다.
 - API 키는 코드에 직접 쓰지 않고 .env 파일에서 읽는다. (.env는 깃허브에 올리지 않음)
===========================================================================
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# 이 파일(config.py)이 있는 폴더 = 프로젝트 폴더
BASE_DIR = Path(__file__).resolve().parent

# .env 파일의 내용(GOOGLE_API_KEY=... 등)을 환경변수로 불러온다.
# 키를 코드에 직접 쓰면 깃허브에 올릴 때 유출되므로 반드시 .env에 둔다.
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"                  # PDF를 넣는 폴더
PERSIST_DIR = str(BASE_DIR / "chroma_store")  # 벡터DB 저장 폴더
COLLECTION_NAME = "rag_docs"                  # ChromaDB 안에서 데이터 묶음의 이름

# ---------------- 임베딩 모델 ----------------
# "huggingface": 내 PC에서 실행 (무료, 첫 실행 시 모델 자동 다운로드 약 400MB)
# "openai"     : OpenAI API (유료, OPENAI_API_KEY 필요)
EMBEDDING_PROVIDER = "huggingface"
HF_EMBEDDING_MODEL = "jhgan/ko-sroberta-multitask"   # 한국어 특화 문장 임베딩 모델
OPENAI_EMBEDDING_MODEL = "text-embedding-3-large"

# ---------------- 답변 생성 LLM ----------------
# "gemini": Google Gemini API 무료 티어 (GOOGLE_API_KEY 필요)
# "ollama": 내 PC에서 실행 (Ollama 설치 필요, 완전 무료/오프라인)
# "openai": OpenAI API (유료, OPENAI_API_KEY 필요)
LLM_PROVIDER = "gemini"
GEMINI_MODEL = "gemini-3.5-flash-lite"   # 오류 시 AI Studio에서 사용 가능한 모델명으로 변경
OLLAMA_MODEL = "qwen2.5:7b"          # 사양이 낮으면 qwen2.5:3b
OPENAI_LLM_MODEL = "gpt-4o-mini"

# ---------------- RAG 파라미터 ----------------
# 가이드라인은 절차·조항 설명이 길게 이어지므로 청크를 조금 크게 잡음
CHUNK_SIZE = 1000     # 청크 하나의 글자 수
CHUNK_OVERLAP = 200   # 청크끼리 겹치는 글자 수 (문맥 끊김 방지)
TOP_K = 5             # 검색해서 LLM에 근거로 넘길 청크 개수 (너무 적으면 정보 부족, 너무 많으면 답이 흐려짐)
USE_HYBRID = True     # True: 키워드(BM25) + 벡터 하이브리드 검색 / False: 벡터 검색만

# ---------------- 챗봇 화면 설정 ----------------
CHATBOT_NAME = "가명처리 가이드 챗봇"
CHATBOT_TAGLINE = "PSEUDONYMIZATION GUIDE ASSISTANT"
CHATBOT_SUBTITLE = "「가명정보 처리 가이드라인」과 분야별 가이드라인·안내서를 근거로 가명처리·비식별 조치에 대해 답변합니다."
GREETING = (
    "안녕하세요! 가명정보 처리 가이드라인을 바탕으로 답변하는 챗봇입니다.\n\n"
    "가명처리 절차, 항목별 처리 방법, 비정형데이터, 보건의료데이터 가명처리 등 궁금한 점을 물어보세요."
)
# 처음 화면에 보여줄 예시 질문 (분류: (아이콘, 질문 목록))
EXAMPLE_QUESTIONS = {
    "기본 개념": ("📘", [
        "가명정보와 익명정보의 차이는?",
        "위험도 기반 판단 기준이 뭐야?",
        "가명처리 절차를 단계별로 알려줘",
    ]),
    "처리 방법": ("🛠️", [
        "주민등록번호는 어떻게 가명처리해야 해?",
        "텍스트 같은 비정형데이터는 어떻게 가명처리해?",
        "진료기록 같은 의료 데이터는 어떻게 가명처리해?",
    ]),
    "분야별 활용": ("🧭", [
        "보건의료데이터를 가명처리할 때 데이터심의위원회는 뭘 해?",
        "합성데이터는 가명정보랑 뭐가 달라?",
        "생성형 AI 학습에 개인정보를 쓰려면 뭘 지켜야 해?",
    ]),
}
DISCLAIMER = (
    "이 챗봇의 답변은 가이드라인 문서를 요약한 참고 정보이며 법률 자문이 아닙니다. "
    "실제 업무 적용 시에는 원문과 개인정보보호위원회 공식 안내를 확인하세요."
)


# ---------------- API 키 확인 ----------------
# 필요한 키가 .env에 없으면, 나중에 알 수 없는 오류가 나기 전에 여기서 바로 알려준다.
def _require_key(name: str, url: str):
    if not os.getenv(name):
        raise ValueError(f"{name}를 찾을 수 없습니다. .env 파일에 추가해 주세요. (발급: {url})")


if EMBEDDING_PROVIDER == "openai" or LLM_PROVIDER == "openai":
    _require_key("OPENAI_API_KEY", "https://platform.openai.com/api-keys")
if LLM_PROVIDER == "gemini":
    _require_key("GOOGLE_API_KEY", "https://aistudio.google.com/apikey")

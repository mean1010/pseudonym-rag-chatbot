"""
===========================================================================
 모델 생성  —  models.py
===========================================================================
 config.py의 설정을 보고 '임베딩 모델'과 '답변 생성 LLM'을 만들어 주는 파일.
 build_vectordb.py(DB 구축)와 retriever.py(챗봇)에서 공통으로 사용한다.

   get_embedding() : 문장 → 벡터로 바꾸는 임베딩 모델
                     (DB를 만들 때와 검색할 때 반드시 같은 모델이어야 함)
   get_llm()       : 검색된 문서를 읽고 답변을 쓰는 LLM

 모델 종류를 바꾸려면 config.py의 EMBEDDING_PROVIDER, LLM_PROVIDER만 바꾸면 된다.
 (임베딩 모델을 바꾸면 벡터 형태가 달라지므로 build_vectordb.py를 다시 실행해야 함)
===========================================================================
"""
import os
from pathlib import Path

import config


def _use_offline_if_cached(model_name: str):
    """임베딩 모델이 이미 PC에 받아져 있으면 HuggingFace 서버 확인을 건너뛴다.

    HuggingFace 라이브러리는 모델을 불러올 때마다 서버에 '새 버전이 있는지' 확인한다.
    네트워크가 느리거나 막혀 있으면 이 확인만으로 몇 분씩 멈출 수 있어서,
    모델 파일이 PC 캐시 폴더에 있으면 오프라인 모드로 바로 불러오게 한다.
    """
    # HuggingFace 캐시 폴더 위치 (기본값: 사용자 폴더/.cache/huggingface/hub)
    hf_home = os.getenv("HF_HOME") or str(Path.home() / ".cache" / "huggingface")
    hub_dir = os.getenv("HF_HUB_CACHE") or os.path.join(hf_home, "hub")
    # 'jhgan/ko-sroberta-multitask' → 'models--jhgan--ko-sroberta-multitask' 폴더에 저장됨
    cached = Path(hub_dir) / ("models--" + model_name.replace("/", "--")) / "snapshots"
    if cached.exists() and any(cached.iterdir()):
        os.environ["HF_HUB_OFFLINE"] = "1"         # 서버 확인 생략
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        return True
    return False


def get_embedding():
    """임베딩 모델 생성 (문장 → 숫자 벡터)"""
    if config.EMBEDDING_PROVIDER == "huggingface":
        # 무료: 한국어 문장 임베딩 모델을 내 PC(CPU)에서 실행
        # 처음 실행할 때 모델(약 400MB)을 자동으로 내려받고, 이후에는 캐시에서 불러온다.
        if _use_offline_if_cached(config.HF_EMBEDDING_MODEL):
            print("[로딩] 임베딩 모델이 PC에 있어 오프라인 모드로 불러옵니다")
        from langchain_huggingface import HuggingFaceEmbeddings   # 필요할 때만 불러옴 (로딩 시간 절약)
        return HuggingFaceEmbeddings(
            model_name=config.HF_EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},                  # GPU가 없어도 동작하도록 CPU 사용
            encode_kwargs={"normalize_embeddings": True},    # 벡터 길이를 1로 맞춤 → 코사인 유사도 검색에 적합
        )
    if config.EMBEDDING_PROVIDER == "openai":
        # 유료: OpenAI 임베딩 API (교수님 예제와 같은 방식, OPENAI_API_KEY 필요)
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(model=config.OPENAI_EMBEDDING_MODEL)
    raise ValueError(f"알 수 없는 EMBEDDING_PROVIDER: {config.EMBEDDING_PROVIDER}")


def get_llm():
    """답변 생성 LLM 생성

    temperature=0 : 같은 질문에 최대한 같은 답을 내도록 무작위성을 끈다.
                    (문서 근거로 정확하게 답해야 하는 챗봇이므로 창의성보다 일관성이 중요)
    """
    if config.LLM_PROVIDER == "gemini":
        # Google Gemini 무료 티어 (GOOGLE_API_KEY 필요, 분당·일일 요청 수 제한 있음)
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=config.GEMINI_MODEL, temperature=0)
    if config.LLM_PROVIDER == "ollama":
        # Ollama: 내 PC에서 직접 실행하는 LLM (인터넷·API 키 불필요, 대신 PC 사양 필요)
        from langchain_ollama import ChatOllama
        return ChatOllama(model=config.OLLAMA_MODEL, temperature=0)
    if config.LLM_PROVIDER == "openai":
        # OpenAI API (유료)
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=config.OPENAI_LLM_MODEL, temperature=0)
    raise ValueError(f"알 수 없는 LLM_PROVIDER: {config.LLM_PROVIDER}")


def llm_name():
    """화면(헤더·사이드바)에 표시할 LLM 이름"""
    return {
        "gemini": config.GEMINI_MODEL,
        "ollama": config.OLLAMA_MODEL,
        "openai": config.OPENAI_LLM_MODEL,
    }[config.LLM_PROVIDER]


def embedding_name():
    """화면에 표시할 임베딩 모델 이름"""
    return config.HF_EMBEDDING_MODEL if config.EMBEDDING_PROVIDER == "huggingface" else config.OPENAI_EMBEDDING_MODEL

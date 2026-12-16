"""
===========================================================================
 [1단계] 벡터 데이터베이스 구축  —  build_vectordb.py
===========================================================================
 RAG(검색 증강 생성)에서 "검색"을 하려면, 먼저 문서를 검색 가능한 형태로
 저장해 두어야 한다. 이 파일은 그 준비 작업을 한 번에 수행한다.

   PDF 파일 ──▶ 텍스트 추출·정제 ──▶ 청크로 분할 ──▶ 임베딩(벡터 변환) ──▶ ChromaDB 저장
   (data/)        (load_pdfs)          (split_documents)   (get_embedding)      (chroma_store/)

 실행 방법:  python build_vectordb.py
   - data/ 폴더 안의 모든 PDF를 읽어서 chroma_store/ 폴더에 저장한다.
   - PDF를 바꾸거나 추가했을 때만 다시 실행하면 된다. (기존 DB는 지우고 새로 만듦)
   - 챗봇(rag.py)은 여기서 만든 DB를 읽기만 한다.
===========================================================================
"""
from pathlib import Path

from pypdf import PdfReader                                          # PDF에서 텍스트를 뽑는 라이브러리
from langchain_core.documents import Document                         # LangChain의 문서 단위(본문 + 메타데이터)
from langchain_text_splitters import RecursiveCharacterTextSplitter   # 긴 글을 일정 크기로 자르는 도구
from langchain_chroma import Chroma                                   # 벡터 DB(ChromaDB)를 LangChain에서 쓰기 위한 연결

import logging
import re
import unicodedata

import config                      # 경로·청크 크기 등 공통 설정 (config.py)
from models import get_embedding   # 임베딩 모델 생성 함수 (models.py)

# pypdf가 PDF 글꼴을 읽을 때 "fontTools is required..." 경고를 수백 줄 출력하는 경우가 있다.
# 텍스트 추출 결과에는 영향이 없으므로 오류(ERROR) 수준만 보이게 한다.
logging.getLogger("pypdf").setLevel(logging.ERROR)


# ---------------------------------------------------------------------------
# 1) 텍스트 정제
# ---------------------------------------------------------------------------
def clean_text(text: str) -> str:
    """PDF에서 추출한 텍스트에서 '깨진 문자'를 지우고 공백을 정리한다.

    왜 필요한가?
      PDF는 글꼴 정보에 따라 텍스트 추출 시 이상한 문자가 섞여 나올 수 있다.
      실제로 2026년 가명정보 가이드라인 66쪽에서 서로게이트 문자가 나왔고,
      임베딩 모델의 토크나이저가 이 문자를 만나면 TypeError를 내고 멈췄다.

    제거하는 문자 (유니코드 분류 기준)
      - Cs: 서로게이트(짝이 맞지 않는 깨진 문자)
      - Co: 사용자 정의 영역(PUA, 글꼴 전용 기호)
      - Cn: 아직 할당되지 않은 문자
      - Cc: 제어문자(줄바꿈 \\n, 탭 \\t 제외) → 공백으로 바꿈
    """
    # 한글이 자모 단위로 쪼개져 저장된 경우(ㄱ+ㅏ)를 완성형(가)으로 합친다.
    text = unicodedata.normalize("NFC", text)

    cleaned = []
    for ch in text:
        cat = unicodedata.category(ch)   # 문자의 유니코드 분류 (예: 'Lo' = 한글 등 글자)
        if ch in "\n\t":                 # 줄바꿈·탭은 문단 구분에 필요하므로 유지
            cleaned.append(ch)
        elif cat in ("Cs", "Co", "Cn"):  # 깨진 문자 / 사용자 정의 / 미할당 → 버림
            continue
        elif cat == "Cc":                # 그 밖의 제어문자 → 공백으로 대체
            cleaned.append(" ")
        else:                            # 정상 문자는 그대로
            cleaned.append(ch)
    text = "".join(cleaned)

    text = re.sub(r"[ \t]+", " ", text)          # 연속된 공백·탭을 공백 하나로
    text = re.sub(r"\n\s*\n+", "\n\n", text)     # 빈 줄이 여러 개면 하나로 (문단 구분만 남김)
    return text.strip()


# ---------------------------------------------------------------------------
# 2) PDF 불러오기 (Document Loader)
# ---------------------------------------------------------------------------
def load_pdfs(data_dir: Path):
    """data 폴더의 모든 PDF를 '페이지 1장 = Document 1개'로 불러온다.

    각 Document에는 본문(page_content)과 함께 메타데이터를 붙인다.
      - source     : 파일 이름  → 답변의 출처 표시에 사용
      - page       : 0부터 세는 실제 페이지 번호
      - page_label : 문서에 인쇄된 쪽 번호 (표지·목차 때문에 실제 번호와 다를 수 있음)
    """
    pdf_files = sorted(data_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"{data_dir} 폴더에 PDF가 없습니다.")

    documents = []
    for pdf in pdf_files:
        reader = PdfReader(str(pdf))
        labels = reader.page_labels  # PDF에 인쇄된 페이지 번호 목록 (없으면 1, 2, 3...)
        for i, page in enumerate(reader.pages):
            documents.append(Document(
                page_content=clean_text(page.extract_text() or ""),   # 추출 후 바로 정제
                metadata={
                    "source": pdf.name,  # 전체 경로 대신 파일명만 (화면에 보기 좋게)
                    "page": i,
                    "page_label": labels[i] if i < len(labels) else str(i + 1),
                },
            ))
        print(f"[로드] {pdf.name}: {len(reader.pages)}페이지")
    return documents


# ---------------------------------------------------------------------------
# 3) 청크로 분할 (Text Splitter)
# ---------------------------------------------------------------------------
def split_documents(documents):
    """긴 페이지를 검색하기 좋은 크기의 조각(청크)으로 자른다.

    왜 자르나?
      - 페이지 전체를 넣으면 여러 주제가 섞여 검색 정확도가 떨어지고,
        LLM에 넘길 때 글자 수도 너무 많아진다.
      - 너무 작게 자르면 문맥이 끊긴다. → 1,000자 단위 + 200자 겹침(config.py)

    separators: 자를 위치의 우선순위
      빈 줄(문단) → 줄바꿈 → 문장 끝 → 공백 → 글자 단위 순으로,
      가능한 한 문단·문장 경계에서 자르도록 한다.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,        # 청크 하나의 최대 글자 수 (1000)
        chunk_overlap=config.CHUNK_OVERLAP,  # 앞뒤 청크가 겹치는 글자 수 (200)
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)   # 메타데이터(출처·쪽)는 청크에 그대로 복사됨

    # 이미지만 있는 페이지 등에서 생긴 빈 청크는 검색에 쓸모가 없으므로 제거
    chunks = [c for c in chunks if c.page_content.strip()]
    print(f"[분할] 총 {len(chunks)}개 청크")
    return chunks


# ---------------------------------------------------------------------------
# 4) 임베딩 후 ChromaDB에 저장
# ---------------------------------------------------------------------------
def build_vectorstore(chunks):
    """각 청크를 임베딩 모델로 숫자 벡터로 바꾼 뒤 ChromaDB에 저장한다.

    임베딩이란?
      문장의 '의미'를 숫자 목록(벡터)으로 바꾸는 것.
      의미가 비슷한 문장일수록 벡터끼리 가까워지므로,
      질문 벡터와 가까운 청크를 찾으면 관련 내용을 검색할 수 있다.
    """
    print("[임베딩] 모델 로딩 중... (처음 실행 시 모델 다운로드로 시간이 걸릴 수 있음)")
    embedding = get_embedding()   # config.py 설정에 따라 HuggingFace(로컬) 또는 OpenAI 모델

    # 기존 데이터 삭제
    # 폴더를 통째로 지우면 Windows에서 '파일이 사용 중' 오류가 나거나,
    # 실행 중인 챗봇이 지워진 DB를 계속 붙잡는 문제가 생겼다.
    # → 폴더는 그대로 두고 '컬렉션(데이터 묶음)'만 삭제한다.
    old = Chroma(
        persist_directory=config.PERSIST_DIR,
        embedding_function=embedding,
        collection_name=config.COLLECTION_NAME,
    )
    old.delete_collection()
    print("[초기화] 기존 벡터DB 컬렉션 삭제")

    # 모든 청크를 임베딩해서 새 컬렉션에 저장 (청크 수에 따라 몇 분 걸릴 수 있음)
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding,
        persist_directory=config.PERSIST_DIR,   # 디스크에 저장 → 챗봇을 껐다 켜도 유지
        collection_name=config.COLLECTION_NAME,
    )
    print(f"[저장] {config.PERSIST_DIR} 에 {vectorstore._collection.count()}개 벡터 저장 완료")
    print("※ 챗봇(Streamlit)이 켜져 있었다면 Ctrl+C로 끄고 다시 실행하세요.")
    return vectorstore


# ---------------------------------------------------------------------------
# 실행 부분: python build_vectordb.py 로 실행했을 때만 동작
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    docs = load_pdfs(config.DATA_DIR)    # 1) PDF → 페이지별 Document
    chunks = split_documents(docs)       # 2) Document → 청크
    vs = build_vectorstore(chunks)       # 3) 청크 → 벡터 → ChromaDB

    # 저장이 잘 됐는지 간단히 검색해 보기 (가장 가까운 청크 2개 출력)
    test_query = "이 문서의 주요 내용은?"
    results = vs.similarity_search(test_query, k=2)
    print(f"\n[테스트 검색] '{test_query}'")
    for r in results:
        print(f"- {r.metadata.get('source')} p.{r.metadata.get('page', 0) + 1}: {r.page_content[:80]}...")

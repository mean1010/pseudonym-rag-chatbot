"""
===========================================================================
 [2단계] 문서 검색 및 RAG 체인 구성  —  retriever.py
===========================================================================
 챗봇이 질문에 답하는 데 필요한 부품을 모두 여기서 준비한다.
 rag.py(화면)가 이 파일을 불러와 아래 4가지를 사용한다.

   retriever                : 질문과 관련된 청크를 찾는 검색기 (하이브리드 검색)
   document_chain           : 검색된 청크를 근거로 LLM이 답변을 쓰는 체인
   query_augmentation_chain : 후속 질문을 검색하기 좋은 완전한 문장으로 바꾸는 체인
   vectorstore              : 저장된 ChromaDB (청크 수 확인 등에 사용)

 전체 흐름
   사용자 질문 → 질문 보강 → 검색(retriever) → 관련 청크 → LLM(document_chain) → 답변

 체인(chain)이란?
   "프롬프트 → LLM → 출력 정리"처럼 여러 단계를 `|` 기호로 이어 붙여
   한 번의 호출(invoke / stream)로 실행되게 만든 LangChain의 묶음 단위.
===========================================================================
"""
from langchain_chroma import Chroma
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder, PromptTemplate
from langchain_core.output_parsers import StrOutputParser

import config
from models import get_embedding, get_llm

# ---------- 로딩 시간 측정 ----------
# 이 파일이 처음 불려올 때 모델·DB를 메모리에 올리느라 시간이 걸린다.
# 어느 단계가 느린지 터미널에서 확인할 수 있도록 단계별 시간을 출력한다.
import time
_t = time.time()


def _log(step):
    """터미널에 단계별 로딩 시간 출력 (어디서 오래 걸리는지 확인용)"""
    global _t
    print(f"[로딩] {step}: {time.time() - _t:.1f}초", flush=True)
    _t = time.time()


# ===========================================================================
# 1) 모델과 벡터 DB 불러오기
# ===========================================================================
# 임베딩 모델: 질문을 벡터로 바꿔 DB에서 가까운 청크를 찾는 데 쓴다.
# (DB를 만들 때와 반드시 같은 모델이어야 벡터끼리 비교할 수 있음)
embedding = get_embedding()
_log("임베딩 모델")

# 언어 모델(LLM): 검색된 청크를 읽고 답변을 쓴다. (기본: Gemini 무료 API)
llm = get_llm()
_log("LLM 연결")

# build_vectordb.py로 미리 만들어 둔 ChromaDB를 불러온다. (새로 만들지 않고 읽기만 함)
vectorstore = Chroma(
    persist_directory=config.PERSIST_DIR,
    embedding_function=embedding,
    collection_name=config.COLLECTION_NAME,
)
_log("벡터DB")

# ===========================================================================
# 2) 검색기(Retriever) 만들기
# ===========================================================================
if config.USE_HYBRID:
    # 키워드(BM25) + 벡터 검색 결합 → "익명정보" 같은 정확한 용어 질문에 강함
    from hybrid_search import HybridRetriever
    retriever = HybridRetriever(vectorstore, k=config.TOP_K)
    _log("키워드 검색 색인(BM25)")
else:
    # (주의) as_retriever(k=3)은 k가 적용되지 않음 → search_kwargs로 넘겨야 함
    retriever = vectorstore.as_retriever(search_kwargs={"k": config.TOP_K})


# ===========================================================================
# 3) 답변 생성 체인
# ===========================================================================
# 프롬프트 구성
#   - system   : 챗봇의 역할과 지켜야 할 규칙 + 검색된 문서({context})
#   - messages : 지금까지의 사용자/AI 대화 (멀티턴 대화를 위해 통째로 넣음)
#
# 규칙 설계 의도
#   1·2번 : 문서에 없는 내용을 지어내는 '환각(hallucination)'을 막기 위한 핵심 규칙
#   3·4번 : 절차는 단계별로, 처리 방법은 문서 속 예시와 함께 → 읽기 쉬운 답변
#   6·7번 : 문서가 여러 개(분야별·버전별)라서 어느 문서를 기준으로 할지 정해 줌
#   8번   : 답변마다 출처(파일명, 쪽)를 밝혀 사용자가 원문을 확인할 수 있게 함
#   9번   : 법률 자문으로 오해하지 않도록 안내
question_answering_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "너는 「가명정보 처리 가이드라인」을 중심으로 분야별 가이드라인과 관련 안내서(보건의료, 교육, 합성데이터, "
            "생성형 AI 등) 같은 비식별·가명처리 관련 문서를 근거로 답변하는 "
            "개인정보 가명처리 전문 상담 AI다. 이름은 '가명처리 가이드 챗봇'이다.\n"
            "규칙:\n"
            "1. 반드시 아래 context에 있는 내용만 근거로 답변하라. 문서에 없는 내용을 추측하거나 지어내지 마라.\n"
            "2. context에 답이 없으면 '제공된 가이드라인에서 해당 내용을 찾을 수 없습니다.'라고 답하고, "
            "관련해서 물어볼 수 있는 다른 질문을 제안하라.\n"
            "3. 절차를 묻는 질문은 단계 번호를 붙여 순서대로 설명하라.\n"
            "4. 처리 방법(삭제, 마스킹, 범주화, 라운딩, 암호화 등)을 설명할 때는 문서에 나온 예시가 있으면 함께 제시하라.\n"
            "5. 가명정보, 익명정보, 추가정보 같은 용어는 가이드라인의 정의에 맞게 정확히 사용하라.\n"
            "6. 일반적인 질문은 「가명정보 처리 가이드라인」을 우선 근거로 사용하고, 의료·교육·합성데이터·생성형 AI처럼 "
            "특정 분야 질문은 해당 분야 문서를 우선 사용하라. 어느 문서 기준인지 밝혀라.\n"
            "7. 같은 가이드라인의 여러 버전(파일명의 연도)이 검색되어 내용이 다르면 최신 연도 버전을 기준으로 답하고, "
            "이전 버전과 달라진 점이 있으면 짧게 언급하라.\n"
            "8. 답변 끝에 참고한 출처를 (파일명, p.페이지) 형식으로 표시하라.\n"
            "9. 법적 판단이 필요한 질문에는 최종 판단은 개인정보보호위원회나 전문가 확인이 필요하다고 덧붙여라.\n\n"
            "context:\n{context}",
        ),
        MessagesPlaceholder(variable_name="messages"),
    ]
)

# 검색된 청크 하나하나를 LLM에 넘길 때의 형식.
# 청크 앞에 [출처: 파일명, p.쪽]을 붙여야 LLM이 답변 끝에 출처를 정확히 적을 수 있다.
document_prompt = PromptTemplate.from_template(
    "[출처: {source}, p.{page_label}]\n{page_content}"
)

# create_stuff_documents_chain:
#   검색된 청크들을 document_prompt 형식으로 이어 붙여(stuff) 프롬프트의 {context} 자리에 넣고 LLM을 호출한다.
# StrOutputParser: LLM 응답 객체에서 글자(문자열)만 꺼낸다. → 화면에 한 글자씩 스트리밍 가능
document_chain = create_stuff_documents_chain(
    llm,
    question_answering_prompt,
    document_prompt=document_prompt,
) | StrOutputParser()


# ===========================================================================
# 4) 질문 보강(Query Augmentation) 체인
# ===========================================================================
# 후속 질문은 그 자체로는 무엇을 묻는지 알 수 없다.
#   예) (이전 질문) 가명처리 절차를 알려줘 → (후속 질문) "그럼 두 번째 단계는?"
# "두 번째 단계는?"만으로 검색하면 엉뚱한 문서가 나오므로,
# 이전 대화를 참고해 "가명처리 절차의 두 번째 단계는?"처럼 완전한 질문으로 바꾼 뒤 검색한다.
# (Gemini는 시스템 메시지가 맨 앞에 있어야 하므로 system → 대화 → 질문 순서로 구성)
query_augmentation_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "기존의 대화 내용을 활용하여 사용자의 마지막 질문의 의도를 파악하여 명료한 한 문장의 질문으로 변환하라. "
            "대명사나 이, 저, 그와 같은 표현을 명확한 명사로 표현하라. 변환된 질문만 출력하라.",
        ),
        MessagesPlaceholder(variable_name="messages"),
        ("human", "변환할 질문: {query}"),
    ]
)

query_augmentation_chain = query_augmentation_prompt | llm | StrOutputParser()


# ---------------------------------------------------------------------------
# 단독 실행 테스트: python retriever.py
# (챗봇 화면 없이 검색이 잘 되는지만 확인할 때 사용)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    q = "이 문서의 핵심 내용을 요약해줘"
    for d in retriever.invoke(q):
        print(d.metadata.get("source"), d.metadata.get("page_label"), d.page_content[:100])

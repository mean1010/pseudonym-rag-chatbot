"""
===========================================================================
 [3단계] Streamlit 챗봇 화면  —  rag.py
===========================================================================
 실행 방법:  python -m streamlit run rag.py   (가상환경을 켠 상태에서)
            → 브라우저에 챗봇 화면이 열린다.

 이 파일이 하는 일
   1. retriever.py에서 검색기·체인을 불러온다. (처음 한 번만)
   2. 사이드바, 헤더, 예시 질문 카드를 그린다.
   3. 질문이 들어오면  질문 보강 → 문서 검색 → 답변 생성(스트리밍) → 근거 카드 표시  순서로 처리한다.

 Streamlit 동작 방식 (알아두면 코드가 이해됨)
   - 버튼을 누르거나 질문을 입력할 때마다 이 파일 전체가 위에서부터 다시 실행된다.
   - 그래서 대화 기록처럼 계속 유지해야 하는 값은 st.session_state에 저장하고,
     무거운 모델 로딩은 @st.cache_resource로 처음 한 번만 실행되게 한다.
 화면 디자인(CSS, HTML 조각)은 ui_style.py에 분리해 두었다.
===========================================================================
"""
import os
import sys

import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage

import config
import models
import ui_style as ui

# 브라우저 탭 제목·아이콘 설정 (반드시 다른 st 명령보다 먼저 호출)
st.set_page_config(page_title=config.CHATBOT_NAME, page_icon="🔐", layout="centered")
# 커스텀 디자인(CSS) 적용 — unsafe_allow_html=True 여야 <style> 태그가 그대로 들어감
st.markdown(ui.CSS, unsafe_allow_html=True)

# 말풍선 옆에 표시할 아바타 이모지
AVATAR_BOT = "🔐"
AVATAR_USER = "🙋"

# 벡터DB가 없으면 안내 후 중단
if not os.path.exists(config.PERSIST_DIR):
    st.error("벡터DB가 없습니다. 먼저 `python build_vectordb.py`를 실행해 주세요.")
    st.stop()


# 모델/DB 로딩은 처음 한 번만 (Streamlit은 입력마다 스크립트를 재실행하기 때문)
@st.cache_resource(show_spinner="모델과 벡터DB를 불러오는 중...")
def load_chains():
    import retriever
    return retriever


rt = load_chains()   # rt.retriever, rt.document_chain, rt.query_augmentation_chain, rt.vectorstore 사용

# 벡터 DB에 저장된 청크 수 (0이면 DB가 비었거나 잘못 불러온 것 → 아래에서 경고 표시)
try:
    db_count = rt.vectorstore._collection.count()
except Exception:
    db_count = 0

# 사이드바·헤더에 표시할 참고 문서 목록
pdf_names = sorted(p.name for p in config.DATA_DIR.glob("*.pdf"))


def get_ai_response(messages, docs):
    """LLM 답변을 조각(chunk) 단위로 하나씩 내보낸다. → st.write_stream이 타자 치듯 화면에 표시"""
    for chunk in rt.document_chain.stream({"messages": messages, "context": docs}):
        yield chunk


def to_sources(docs):
    """검색된 Document → 화면 표시용 dict (대화 기록에 함께 저장)"""
    return [{
        "source": d.metadata.get("source", "알 수 없음"),
        "page": d.metadata.get("page_label", d.metadata.get("page", "")),
        "text": d.page_content,
    } for d in docs]


def user_bubble(text):
    """사용자 질문 말풍선 (msg-user 표시를 넣어 CSS에서 오른쪽·파란색 말풍선으로 꾸밈)"""
    with st.chat_message("user", avatar=AVATAR_USER):
        st.markdown('<span class="msg-user"></span>', unsafe_allow_html=True)  # 말풍선 색 구분용 표시
        st.markdown(text)


# ---------- 대화 상태 ----------
# messages: 사용자/AI 대화 (시스템 프롬프트는 retriever.py에 있음)
# sources : AI 답변 위치(index) → 그 답변의 근거 문서
if "messages" not in st.session_state:
    st.session_state["messages"] = []
    st.session_state["sources"] = {}


# ===========================================================================
# 사이드바: 대화 관리 버튼, 참고 문서, 시스템 정보, 면책 안내
# ===========================================================================
with st.sidebar:
    st.markdown(ui.sidebar_brand_html(), unsafe_allow_html=True)
    if st.button("✨  새 대화 시작", use_container_width=True):
        st.session_state["messages"] = []
        st.session_state["sources"] = {}
        st.rerun()
    if st.button("🔄  DB 다시 불러오기", use_container_width=True):
        # build_vectordb.py를 다시 실행한 뒤 눌러주면 새 DB를 읽어옴
        st.cache_resource.clear()
        sys.modules.pop("retriever", None)
        st.rerun()
    show_docs = st.toggle("답변 근거 문서 보기", value=True)

    st.markdown(ui.sidebar_docs_html(pdf_names), unsafe_allow_html=True)
    st.markdown(ui.sidebar_info_html([
        ("LLM", models.llm_name()),
        ("임베딩", models.embedding_name().split("/")[-1]),
        ("검색", "BM25 + 벡터" if config.USE_HYBRID else "벡터"),
        ("Top-K", config.TOP_K),
        ("청크 수", f"{db_count:,}"),
    ]), unsafe_allow_html=True)
    st.markdown(ui.sidebar_note_html(config.DISCLAIMER), unsafe_allow_html=True)


# ===========================================================================
# 본문 상단: 헤더(챗봇 이름 + 상태 칩)
# ===========================================================================
st.markdown(ui.hero_html(len(pdf_names), db_count, models.llm_name(), config.USE_HYBRID), unsafe_allow_html=True)

if db_count == 0:
    st.warning("벡터DB를 불러오지 못했습니다. 사이드바의 'DB 다시 불러오기'를 누르거나 챗봇을 재시작하세요. "
               "그래도 안 되면 `python build_vectordb.py`를 다시 실행하세요.")

# 입력창 (화면 맨 아래 고정) / 예시 카드로 들어온 질문도 함께 처리
typed = st.chat_input("가명처리에 대해 질문하세요  (예: 생년월일은 어떻게 처리해?)")
prompt = typed or st.session_state.pop("pending_question", None)

# ===========================================================================
# 첫 화면 (대화가 아직 없을 때): 인사말 + 예시 질문 카드
# ===========================================================================
# 카드를 누르면 질문을 session_state에 잠시 저장하고 화면을 다시 실행(rerun)한다.
# → 다음 실행에서 위의 pending_question을 꺼내 일반 질문처럼 처리한다.
if not st.session_state.messages and not prompt:
    with st.chat_message("assistant", avatar=AVATAR_BOT):
        st.markdown(config.GREETING)

    st.markdown('<div class="section-title">💡 이런 걸 물어볼 수 있어요</div>'
                '<div class="section-desc">카드를 누르면 바로 질문합니다.</div>', unsafe_allow_html=True)
    with st.container(key="examples"):
        cols = st.columns(len(config.EXAMPLE_QUESTIONS), gap="small")
        for col, (cat, (icon, questions)) in zip(cols, config.EXAMPLE_QUESTIONS.items()):
            with col:
                st.markdown(f'<div class="cat-label">{icon} {cat}</div>', unsafe_allow_html=True)
                for j, q in enumerate(questions):
                    if st.button(q, key=f"ex_{cat}_{j}", use_container_width=True):
                        st.session_state["pending_question"] = q
                        st.rerun()

# ===========================================================================
# 지난 대화 다시 그리기 (Streamlit은 매번 처음부터 다시 실행되므로)
# ===========================================================================
for i, msg in enumerate(st.session_state.messages):
    if isinstance(msg, HumanMessage):
        user_bubble(msg.content)
    else:
        with st.chat_message("assistant", avatar=AVATAR_BOT):
            st.markdown(msg.content)
            saved = st.session_state["sources"].get(i)
            if show_docs and saved:
                st.markdown(ui.sources_html(saved["docs"], saved["query"]), unsafe_allow_html=True)


# ===========================================================================
# 새 질문 처리:  질문 보강 → 문서 검색 → 답변 생성(스트리밍) → 근거 카드
# ===========================================================================
if prompt:
    user_bubble(prompt)
    st.session_state.messages.append(HumanMessage(prompt))

    try:
        with st.chat_message("assistant", avatar=AVATAR_BOT):
            # 1) 질문 보강 (이전 대화가 있을 때만)
            history = st.session_state["messages"][:-1]
            with st.spinner("관련 가이드라인을 찾는 중..."):
                if history:
                    augmented_query = rt.query_augmentation_chain.invoke({
                        "messages": history,
                        "query": prompt,
                    }).strip()
                else:
                    augmented_query = prompt

                # 2) 관련 문서 검색 (원래 질문 + 보강된 질문)
                docs = rt.retriever.invoke(f"{prompt}\n{augmented_query}")

            # 3) 답변 생성 (스트리밍)
            result = st.write_stream(get_ai_response(st.session_state["messages"], docs))

            sources = to_sources(docs)
            if show_docs and sources:
                st.markdown(ui.sources_html(sources, augmented_query), unsafe_allow_html=True)

        # 답변과 그 근거를 대화 기록에 저장 → 다음 질문을 해도 이전 답변의 근거 카드가 남음
        st.session_state["messages"].append(AIMessage(result))
        st.session_state["sources"][len(st.session_state["messages"]) - 1] = {"docs": sources, "query": augmented_query}

    except Exception as e:
        # 오류 종류별로 사용자가 이해하기 쉬운 안내를 보여 준다.
        st.session_state["messages"].pop()  # 실패한 질문은 기록에서 제거
        msg = str(e)
        if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
            st.error("API 무료 사용량 한도를 초과했습니다. 잠시 후 다시 시도해 주세요.")
        elif "collection" in msg.lower():
            st.error("벡터DB가 새로 만들어졌습니다. 사이드바의 'DB 다시 불러오기'를 눌러주세요.")
        else:
            st.error(f"오류가 발생했습니다: {msg}")

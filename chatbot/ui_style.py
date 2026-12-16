"""
===========================================================================
 챗봇 화면 디자인  —  ui_style.py
===========================================================================
 Streamlit 기본 화면을 꾸미기 위한 CSS와 HTML 조각을 모아 둔 파일.
 rag.py에서 `import ui_style as ui`로 불러와 st.markdown(..., unsafe_allow_html=True)로 넣는다.

   CSS               : 전체 디자인 (색상, 글꼴, 말풍선, 카드, 사이드바)
   hero_html()       : 상단 헤더 (챗봇 이름 + 상태 칩)
   sources_html()    : 답변 아래 '근거 문서 카드' (키워드 형광펜, 원문 펼치기)
   sidebar_*_html()  : 사이드바의 로고, 참고 문서 목록, 시스템 정보, 면책 안내

 색상을 바꾸고 싶으면 CSS 맨 위의 :root 변수만 수정하면 된다.
 (예: --primary 를 바꾸면 버튼·강조색이 한꺼번에 바뀜)

 HTML에 문서 내용을 넣을 때는 html.escape()로 특수문자를 바꿔서,
 PDF 속 '<', '>' 같은 글자가 화면을 깨뜨리지 않게 했다.
===========================================================================
"""
import html
import re

from hybrid_search import STOPWORDS, strip_josa

CSS = """
<style>
@import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/static/pretendard.min.css');

:root {
  --navy: #0F1B3D;
  --navy-2: #1B2C66;
  --primary: #2747D0;
  --primary-soft: #EAEFFE;
  --teal: #12B3A8;
  --bg: #F4F6FB;
  --card: #FFFFFF;
  --line: #E2E7F1;
  --text: #18213A;
  --muted: #5F6B85;
  --mark: #FFF1B8;
  --radius: 16px;
}

html, body, [class*="css"], .stMarkdown, .stChatMessage, button, input, textarea {
  font-family: 'Pretendard', -apple-system, 'Apple SD Gothic Neo', 'Malgun Gothic', sans-serif !important;
}

/* 기본 상단 바 / 여백 정리 */
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"], .block-container {
  max-width: 880px; padding-top: 2.2rem; padding-bottom: 7rem;
}

/* ---------- 헤더(히어로) ---------- */
.hero {
  position: relative; overflow: hidden;
  background: linear-gradient(135deg, var(--navy) 0%, var(--navy-2) 60%, #23408F 100%);
  border-radius: 22px; padding: 30px 32px 26px; color: #fff;
  box-shadow: 0 18px 40px -18px rgba(15, 27, 61, .55);
  margin-bottom: 22px;
}
.hero::after {               /* 배경 격자 패턴 */
  content: ""; position: absolute; inset: 0;
  background-image: linear-gradient(rgba(255,255,255,.05) 1px, transparent 1px),
                    linear-gradient(90deg, rgba(255,255,255,.05) 1px, transparent 1px);
  background-size: 26px 26px; pointer-events: none;
  mask-image: linear-gradient(120deg, transparent 30%, #000 100%);
}
.hero-top { display: flex; align-items: center; gap: 16px; position: relative; z-index: 1; }
.hero-icon {
  width: 56px; height: 56px; border-radius: 16px; flex-shrink: 0;
  display: grid; place-items: center; font-size: 28px;
  background: linear-gradient(145deg, rgba(255,255,255,.18), rgba(255,255,255,.06));
  border: 1px solid rgba(255,255,255,.22);
}
.hero-tag { font-size: 11px; letter-spacing: .18em; color: #8FE3DC; font-weight: 700; margin-bottom: 4px; }
.hero h1 { font-size: 27px !important; font-weight: 800 !important; color: #fff !important; margin: 0 !important; padding: 0 !important; line-height: 1.25 !important; }
.hero-sub { position: relative; z-index: 1; margin: 14px 0 16px; color: #C9D3F0; font-size: 14.5px; line-height: 1.6; }
.chips { display: flex; flex-wrap: wrap; gap: 8px; position: relative; z-index: 1; }
.chip {
  display: inline-flex; align-items: center; gap: 6px;
  padding: 6px 12px; border-radius: 999px; font-size: 12.5px; font-weight: 600;
  background: rgba(255,255,255,.10); border: 1px solid rgba(255,255,255,.18); color: #EEF2FF;
}
.chip .dot { width: 7px; height: 7px; border-radius: 50%; background: var(--teal); box-shadow: 0 0 0 3px rgba(18,179,168,.25); }
.chip.warn .dot { background: #F59E0B; box-shadow: 0 0 0 3px rgba(245,158,11,.25); }

/* ---------- 예시 질문 카드 ---------- */
.section-title { font-size: 15px; font-weight: 800; color: var(--text); margin: 6px 0 2px; }
.section-desc { font-size: 13px; color: var(--muted); margin-bottom: 12px; }
.cat-label {
  display: flex; align-items: center; gap: 8px; font-weight: 700; font-size: 13.5px; color: var(--navy-2);
  padding: 2px 2px 8px; border-bottom: 2px solid var(--primary-soft); margin-bottom: 8px;
}
.st-key-examples .stButton > button {
  width: 100%; min-height: 64px; text-align: left; justify-content: flex-start;
  background: var(--card); color: var(--text); font-size: 13.5px; font-weight: 500; line-height: 1.45;
  border: 1px solid var(--line); border-radius: 14px; padding: 12px 14px;
  box-shadow: 0 1px 2px rgba(16, 24, 40, .04);
  transition: all .15s ease;
}
.st-key-examples .stButton > button > div { width: 100%; justify-content: flex-start; }
.st-key-examples .stButton > button p,
.st-key-examples .stButton > button .stMarkdownEllipsis {
  text-align: left; white-space: normal !important; overflow: visible !important; text-overflow: clip !important;
}
.st-key-examples .stButton > button:hover {
  border-color: var(--primary); color: var(--primary); background: #F8FAFF;
  transform: translateY(-2px); box-shadow: 0 8px 18px -10px rgba(39, 71, 208, .45);
}

/* ---------- 채팅 말풍선 ---------- */
[data-testid="stChatMessage"] {
  background: var(--card); border: 1px solid var(--line); border-radius: var(--radius);
  padding: 16px 18px; margin-bottom: 12px; box-shadow: 0 1px 3px rgba(16, 24, 40, .05);
}
[data-testid="stChatMessage"]:has(.msg-user) {
  background: var(--primary-soft); border-color: #D3DCFB; width: 86%; margin-left: auto;
}
[data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li { font-size: 15px; line-height: 1.75; }
[data-testid="stChatMessage"] strong { color: var(--navy-2); }
/* 아바타 (이모지 아바타는 말풍선의 첫 번째 칸) */
[data-testid="stChatMessage"] > div:first-child:not([data-testid="stChatMessageContent"]) {
  width: 36px; height: 36px; border-radius: 11px; display: grid; place-items: center; font-size: 18px;
  background: var(--navy); border: none;
}
[data-testid="stChatMessage"]:has(.msg-user) > div:first-child:not([data-testid="stChatMessageContent"]) {
  background: var(--primary);
}

/* ---------- 근거 문서 카드 ---------- */
.src-head { display: flex; align-items: center; justify-content: space-between; margin: 14px 0 8px; padding-top: 12px; border-top: 1px dashed var(--line); }
.src-title { font-size: 13px; font-weight: 800; color: var(--navy-2); letter-spacing: .02em; }
.src-query { font-size: 12px; color: var(--muted); }
.src-query b { color: var(--primary); font-weight: 600; }
.src-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); gap: 10px; align-items: start; }
.src-card {
  background: #FAFBFE; border: 1px solid var(--line); border-radius: 12px; padding: 10px 12px;
  font-size: 12.5px; color: var(--text);
}
.src-card summary { list-style: none; cursor: pointer; }
.src-card summary::-webkit-details-marker { display: none; }
.src-meta { display: flex; align-items: center; gap: 6px; margin-bottom: 6px; }
.src-num {
  width: 20px; height: 20px; border-radius: 6px; display: grid; place-items: center; flex-shrink: 0;
  background: var(--navy); color: #fff; font-size: 11px; font-weight: 700;
}
.src-doc { font-weight: 700; color: var(--navy-2); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; flex: 1; }
.src-page { background: var(--primary-soft); color: var(--primary); border-radius: 6px; padding: 1px 7px; font-weight: 700; font-size: 11px; flex-shrink: 0; }
.src-snippet { color: #46506A; line-height: 1.6; display: -webkit-box; -webkit-line-clamp: 3; -webkit-box-orient: vertical; overflow: hidden; }
.src-card[open] .src-snippet { display: none; }
.src-full { line-height: 1.65; color: #2A3350; max-height: 320px; overflow-y: auto; margin-top: 4px; }
.src-more { color: var(--primary); font-size: 11.5px; font-weight: 600; margin-top: 4px; }
.src-card[open] .src-more::after { content: " ▲ 접기"; }
.src-card:not([open]) .src-more::after { content: " ▼ 원문 펼치기"; }
mark { background: var(--mark); color: inherit; padding: 0 2px; border-radius: 3px; }

/* ---------- 입력창 ---------- */
[data-testid="stChatInput"] {
  border-radius: 16px !important; border: 1.5px solid #CBD4EA !important;
  box-shadow: 0 10px 28px -14px rgba(15, 27, 61, .35);
}
[data-testid="stChatInput"]:focus-within { border-color: var(--primary) !important; }
[data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] { background: var(--bg); }

/* ---------- 사이드바 ---------- */
[data-testid="stSidebar"] { background: var(--navy); }
[data-testid="stSidebar"] * { color: #DCE3F7; }
[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.12); }
.sb-brand { display: flex; align-items: center; gap: 10px; margin: 4px 0 18px; }
.sb-logo { width: 38px; height: 38px; border-radius: 11px; display: grid; place-items: center; font-size: 19px;
  background: linear-gradient(145deg, var(--primary), var(--teal)); }
.sb-name { font-weight: 800; font-size: 15px; color: #fff !important; line-height: 1.2; }
.sb-ver { font-size: 11px; color: #8E9BC4 !important; }
.sb-label { font-size: 11px; font-weight: 700; letter-spacing: .14em; color: #8E9BC4 !important; margin: 18px 0 8px; }
.sb-doc { display: flex; gap: 10px; align-items: flex-start; padding: 9px 10px; border-radius: 10px;
  background: rgba(255,255,255,.05); border: 1px solid rgba(255,255,255,.08); margin-bottom: 6px; font-size: 12.5px; line-height: 1.4; }
.sb-doc .ic { font-size: 15px; }
.sb-doc .yr { display: block; font-size: 11px; color: #8E9BC4 !important; margin-top: 2px; }
.sb-info { display: grid; grid-template-columns: auto 1fr; gap: 6px 12px; font-size: 12px; }
.sb-info .k { color: #8E9BC4 !important; }
.sb-info .v { color: #fff !important; font-weight: 600; word-break: break-all; }
.sb-note { margin-top: 18px; padding: 12px; border-radius: 12px; font-size: 11.5px; line-height: 1.6;
  background: rgba(245, 158, 11, .10); border: 1px solid rgba(245, 158, 11, .30); color: #F6D9A8 !important; }
[data-testid="stSidebar"] .stButton > button {
  width: 100%; background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.16); border-radius: 10px;
  justify-content: flex-start;
}
[data-testid="stSidebar"] .stButton > button:hover { background: rgba(255,255,255,.14); border-color: var(--teal); }
[data-testid="stSidebar"] .stButton > button p { color: #fff; }
</style>
"""


# ---------------------------------------------------------------------------
# 문서 이름 정리
# ---------------------------------------------------------------------------
def short_doc_name(filename: str):
    """'★합성데이터 생성·활용 안내서(2024.12).pdf' → ('합성데이터 생성·활용 안내서', '2024.12')"""
    name = re.sub(r"\.pdf$", "", filename, flags=re.I)
    name = re.sub(r"\s*\(\d+\)$", "", name)  # 중복 다운로드 표시 (2) 제거
    year = ""
    m = re.search(r"\((\d{4}[.\d]*)\.?\)", name)
    if m:
        year = m.group(1).rstrip(".")
        name = name[: m.start()]
    name = name.replace("+", " ").replace("★", "").replace("「", "").replace("」", "")
    name = re.sub(r"\s*\(.*?\)\s*$", "", name)
    return name.strip(), year


# ---------------------------------------------------------------------------
# 헤더
# ---------------------------------------------------------------------------
def hero_html(doc_count: int, chunk_count: int, llm_name: str, hybrid: bool) -> str:
    """상단 배너: 챗봇 이름·설명과 상태 칩(문서 수, 청크 수, 검색 방식, 모델)"""
    import config
    db_chip = (f'<span class="chip"><span class="dot"></span>청크 {chunk_count:,}개 색인됨</span>'
               if chunk_count else '<span class="chip warn"><span class="dot"></span>벡터DB 비어 있음</span>')
    return f"""
<div class="hero">
  <div class="hero-top">
    <div class="hero-icon">🔐</div>
    <div>
      <div class="hero-tag">{config.CHATBOT_TAGLINE}</div>
      <h1>{config.CHATBOT_NAME}</h1>
    </div>
  </div>
  <div class="hero-sub">{html.escape(config.CHATBOT_SUBTITLE)}</div>
  <div class="chips">
    <span class="chip">📄 참고 문서 {doc_count}종</span>
    {db_chip}
    <span class="chip">🔎 {'하이브리드 검색 (BM25 + 벡터)' if hybrid else '벡터 검색'}</span>
    <span class="chip">⚡ {html.escape(llm_name)}</span>
  </div>
</div>"""


# PDF 글꼴 문제로 깨져 나온 기호(다른 나라 문자 등)를 화면에서만 숨김
_ALLOWED = (
    (0x0020, 0x024F), (0x2000, 0x2BFF), (0x3000, 0x303F), (0x3130, 0x318F), (0x1100, 0x11FF),
    (0xAC00, 0xD7A3), (0x4E00, 0x9FFF), (0xFF00, 0xFFEF), (0x00B7, 0x00B7), (0x3200, 0x32FF),
)


def clean_display(text: str) -> str:
    """화면 표시용 정리: 허용 범위(한글·영문·숫자·문장부호 등) 밖의 깨진 글자를 숨긴다.
    (벡터 DB 자체는 바꾸지 않으므로 DB를 다시 만들 필요가 없음)"""
    out = []
    for ch in text:
        o = ord(ch)
        if ch in "\n\t" or any(a <= o <= b for a, b in _ALLOWED):
            out.append(ch)
    text = "".join(out)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text)


# ---------------------------------------------------------------------------
# 근거 문서 카드 (키워드 형광펜)
# ---------------------------------------------------------------------------
def query_keywords(query: str):
    """검색 질문에서 형광펜으로 칠할 키워드를 뽑는다. (조사 제거, 2글자 이상, 긴 단어 먼저)"""
    words = re.findall(r"[가-힣]+|[a-zA-Z]+|\d+", query)
    out = []
    for w in words:
        if w in STOPWORDS:
            continue
        w = strip_josa(w)
        if len(w) >= 2 and w not in out:
            out.append(w)
    return sorted(out, key=len, reverse=True)


def highlight(text: str, keywords) -> str:
    """HTML 이스케이프 + 키워드 형광펜 + 줄바꿈을 <br>로
    (원문 줄바꿈이 그대로 남으면 Streamlit 마크다운이 HTML을 깨뜨릴 수 있음)"""
    escaped = html.escape(text)
    if keywords:
        pattern = "|".join(re.escape(html.escape(k)) for k in keywords)
        escaped = re.sub(f"({pattern})", r"<mark>\1</mark>", escaped)
    return re.sub(r"\s*\n\s*", "<br>", escaped.strip())


def sources_html(sources, search_query: str) -> str:
    """sources: [{'source':..., 'page':..., 'text':...}, ...]"""
    kws = query_keywords(search_query)
    cards = []
    for i, s in enumerate(sources, 1):
        doc, year = short_doc_name(s["source"])
        title = f"{doc} ({year})" if year else doc
        text = clean_display(s["text"]).strip()
        cards.append(f"""
<details class="src-card">
  <summary>
    <div class="src-meta">
      <span class="src-num">{i}</span>
      <span class="src-doc" title="{html.escape(title)}">{html.escape(doc)}</span>
      <span class="src-page">p.{html.escape(str(s['page']))}</span>
    </div>
    <div class="src-snippet">{highlight(" ".join(text[:260].split()), kws)}</div>
    <div class="src-more"></div>
  </summary>
  <div class="src-full">{highlight(text, kws)}</div>
</details>""")
    out = f"""
<div class="src-head">
  <span class="src-title">📚 답변 근거 {len(sources)}건</span>
  <span class="src-query">검색 질문: <b>{html.escape(search_query)}</b></span>
</div>
<div class="src-grid">{''.join(cards)}</div>"""
    return "".join(line.strip() for line in out.splitlines())


# ---------------------------------------------------------------------------
# 사이드바 조각들
# ---------------------------------------------------------------------------
def sidebar_brand_html() -> str:
    import config
    return f"""
<div class="sb-brand">
  <div class="sb-logo">🔐</div>
  <div><div class="sb-name">{config.CHATBOT_NAME}</div><div class="sb-ver">RAG · LangChain · Chroma</div></div>
</div>"""


def sidebar_docs_html(pdf_names) -> str:
    items = []
    for n in pdf_names:
        doc, year = short_doc_name(n)
        yr = f'<span class="yr">{html.escape(year)}</span>' if year else ""
        items.append(f'<div class="sb-doc"><span class="ic">📄</span><div>{html.escape(doc)}{yr}</div></div>')
    return '<div class="sb-label">REFERENCE DOCS</div>' + "".join(items)


def sidebar_info_html(rows) -> str:
    cells = "".join(f'<span class="k">{html.escape(k)}</span><span class="v">{html.escape(str(v))}</span>' for k, v in rows)
    return f'<div class="sb-label">SYSTEM</div><div class="sb-info">{cells}</div>'


def sidebar_note_html(text: str) -> str:
    return f'<div class="sb-note">⚠️ {html.escape(text)}</div>'

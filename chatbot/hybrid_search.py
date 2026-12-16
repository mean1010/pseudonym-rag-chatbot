"""
===========================================================================
 하이브리드 검색 (BM25 키워드 검색 + 벡터 검색)  —  hybrid_search.py
===========================================================================
 왜 만들었나?
   처음에는 벡터 검색만 썼는데, "가명정보와 익명정보의 차이는?"이라는 질문에
   문서에 내용이 있는데도 "찾을 수 없습니다"라는 답이 나왔다.
   벡터 검색은 '의미가 비슷한 문장'은 잘 찾지만,
   "익명정보" 같은 '정확한 용어'가 핵심인 질문은 놓칠 수 있기 때문이다.

 해결 방법
   - 벡터 검색  : 의미가 비슷한 청크를 찾는다.
   - BM25 검색  : 질문의 단어가 실제로 많이 들어 있는 청크를 찾는다. (키워드 검색)
   - 두 결과를 RRF(Reciprocal Rank Fusion)로 합쳐 양쪽 장점을 모두 쓴다.

 한국어 처리
   한국어는 단어 뒤에 조사가 붙어서("익명정보의", "익명정보와") 띄어쓰기 단위로는
   같은 단어로 인식되지 않는다. 형태소 분석기 없이 다음 두 가지로 해결했다.
     1) 조사 제거   : "익명정보의" → "익명정보"
     2) 글자 bigram : "익명정보" → "익명", "명정", "정보" 도 함께 색인
===========================================================================
"""
import math
import re
from collections import Counter

from langchain_core.documents import Document


# ---------------------------------------------------------------------------
# 1) 한국어 토큰화 (문장 → 검색용 단어 목록)
# ---------------------------------------------------------------------------

# 단어 끝에 자주 붙는 조사/어미 목록.
# 긴 것부터 검사해야 "에서는"이 "는"으로 잘못 잘리지 않는다. → 길이 역순 정렬
JOSA = sorted([
    "으로서", "으로써", "에서는", "이라는", "이란", "에서", "으로", "에게", "까지", "부터", "처럼", "보다", "이랑",
    "하고", "와", "과", "의", "는", "은", "이", "가", "을", "를", "에", "로", "도", "만", "랑", "란",
], key=len, reverse=True)

# 질문에 자주 나오지만 어떤 문서를 찾을지에는 도움이 안 되는 말 (불용어)
STOPWORDS = {"어떻게", "무엇", "뭐", "뭐야", "알려줘", "알려", "줘", "해야", "해", "하는", "있어", "대해", "관련", "차이는"}


def strip_josa(word: str) -> str:
    """단어 끝의 조사를 떼어 낸다. 예) '익명정보의' → '익명정보'

    조사를 뗀 뒤 2글자 이상 남을 때만 뗀다.
    ('정보'의 '보'처럼 단어 자체의 글자를 조사로 착각해 지우는 것을 막기 위함)
    """
    for j in JOSA:
        if word.endswith(j) and len(word) - len(j) >= 2:
            return word[: -len(j)]
    return word


def tokenize(text: str):
    """문장을 검색용 토큰 목록으로 바꾼다. (조사를 뗀 단어 + 글자 bigram)

    예) "가명정보와 익명정보의 차이는?"
        → ['가명정보', '가명', '명정', '정보', '익명정보', '익명', '명정', '정보']
           ('차이는'은 불용어라 제외)
    """
    # 한글 덩어리 / 영어 단어 / 숫자만 뽑는다. (문장부호는 버림)
    words = re.findall(r"[가-힣]+|[a-zA-Z]+|\d+", text.lower())
    tokens = []
    for w in words:
        if w in STOPWORDS:
            continue
        w = strip_josa(w)
        tokens.append(w)                      # 조사를 뗀 단어 전체
        if re.match(r"[가-힣]", w) and len(w) >= 2:
            # 한글 단어는 두 글자씩 겹쳐 자른 조각(bigram)도 추가
            # → 복합어 일부만 일치해도 점수를 받을 수 있음 ('정보주체' ↔ '정보')
            tokens.extend(w[i:i + 2] for i in range(len(w) - 1))
    return tokens


# ---------------------------------------------------------------------------
# 2) BM25 키워드 검색 (직접 구현)
# ---------------------------------------------------------------------------
class BM25:
    """BM25: 검색 엔진에서 널리 쓰는 키워드 검색 점수 계산 방식.

    한 청크의 점수는 질문의 각 단어에 대해 다음을 곱해 더한 값이다.
      - IDF : 그 단어가 드문 단어일수록 큰 값 ('익명정보'는 드물어서 중요, '정보'는 흔해서 덜 중요)
      - TF  : 그 청크에 단어가 많이 나올수록 큰 값 (단, k1으로 너무 커지지 않게 제한)
      - 길이 보정 : 긴 청크가 단어를 많이 포함해 유리해지는 것을 b로 보정

    k1=1.5, b=0.75는 BM25에서 흔히 쓰는 기본값이다.
    """

    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = docs
        self.k1, self.b = k1, b

        # 청크마다 단어별 등장 횟수(TF)를 미리 세어 둔다.
        self.tfs = [Counter(tokenize(d.page_content)) for d in docs]
        self.lens = [sum(tf.values()) for tf in self.tfs]           # 청크별 토큰 수
        self.avg_len = sum(self.lens) / max(len(self.lens), 1)      # 평균 길이 (길이 보정에 사용)

        # 각 단어가 몇 개의 청크에 나오는지(DF) 세고, 이를 IDF로 바꾼다.
        df = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query, k=10):
        """질문과 키워드가 가장 잘 맞는 청크 k개를 점수 순으로 돌려준다."""
        q = tokenize(query)
        scores = []
        for i, tf in enumerate(self.tfs):
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]   # 이 청크에서 단어 t가 나온 횟수
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg_len))
            scores.append(s)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self.docs[i] for i in ranked[:k] if scores[i] > 0]   # 점수 0(단어가 하나도 안 맞음)은 제외


# ---------------------------------------------------------------------------
# 3) 하이브리드 검색기 (벡터 + BM25 → RRF로 결합)
# ---------------------------------------------------------------------------
class HybridRetriever:
    """LangChain retriever와 똑같이 retriever.invoke(질문)으로 사용한다.

    동작 순서
      1. 벡터 검색으로 후보 10개, BM25 검색으로 후보 10개를 뽑는다.
      2. RRF 점수 = Σ 1 / (rrf_k + 순위)  로 두 결과를 합친다.
         - 각 검색에서 순위가 높을수록 점수를 많이 받는다.
         - 두 검색 모두에 나온 청크는 점수가 더해져 위로 올라간다.
         - 점수 '값'이 아니라 '순위'만 쓰므로, 단위가 다른 두 검색 점수를 공정하게 합칠 수 있다.
      3. 최종 점수가 높은 k개(Top-K)를 돌려준다.
    """

    def __init__(self, vectorstore, k=5, candidates=10, rrf_k=60):
        self.vectorstore = vectorstore
        self.k = k                    # 최종으로 돌려줄 청크 수 (config.TOP_K)
        self.candidates = candidates  # 각 검색에서 뽑을 후보 수
        self.rrf_k = rrf_k            # RRF 상수 (보통 60, 클수록 순위 차이의 영향이 완만해짐)

        # 벡터 DB에 저장된 전체 청크를 꺼내 BM25 색인을 만든다. (챗봇 시작 시 한 번만)
        data = vectorstore.get(include=["documents", "metadatas"])
        docs = [Document(page_content=t, metadata=m or {}) for t, m in zip(data["documents"], data["metadatas"])]
        self.bm25 = BM25(docs)

    def invoke(self, query: str):
        vector_docs = self.vectorstore.similarity_search(query, k=self.candidates)   # 의미 검색
        keyword_docs = self.bm25.search(query, k=self.candidates)                    # 키워드 검색

        # RRF 결합: 같은 청크는 본문(page_content)으로 구분한다.
        scores, pool = {}, {}
        for docs in (vector_docs, keyword_docs):
            for rank, d in enumerate(docs):        # rank는 0부터 시작하므로 +1
                key = d.page_content
                pool[key] = d
                scores[key] = scores.get(key, 0) + 1 / (self.rrf_k + rank + 1)
        best = sorted(scores, key=scores.get, reverse=True)[: self.k]
        return [pool[key] for key in best]

"""多路混合检索：BM25 稀疏 + 稠密向量 + RRF 融合 + MMR 去重 + 查询改写。

对应简历里的这句：
  "针对电商黑话（如平替、踩雷）及短文本查询，设计 BM25（稀疏）+ BGE（稠密）
   双路召回架构，引入 RRF 融合与 MMR 去重策略"

实现说明（诚实版）：
- 原生产工程用的是 BGE 词向量 + FAISS；离线演示为了不下载几百 MB 模型，
  稠密路改用「字符 2-gram TF-IDF + 余弦相似度」的本地稠密表示。
  算法结构完全一致（都是稠密向量召回），只是 embedding 换了轻量实现。
- BM25 / RRF / MMR 都是标准公式的真实实现，不是查表。
- `strategy="bm25_baseline"` 是 A/B 实验的对照组：纯 BM25、不改写、不融合、不去重。
"""

from __future__ import annotations

import math
import re
from collections import Counter

from .catalog import SYNONYMS, build_documents

K1 = 1.5
B = 0.75
RRF_K = 60          # RRF 阻尼常数，来自原始论文
MMR_LAMBDA = 0.72   # 相关性 vs 多样性的权衡


def tokenize(text: str) -> list[str]:
    """中文友好的切分：字符 2-gram + 单字 + 英文数字词。

    不用 jieba 这类第三方分词器，现场断网也能跑；2-gram 对「记忆枕」
    「降噪」「价保」这类电商词已经足够表达局部语义。
    """
    text = (text or "").lower()
    tokens: list[str] = []
    for seg in re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", text):
        if re.match(r"[a-z0-9]+", seg):
            tokens.append(seg)
            continue
        for ch in seg:
            tokens.append(ch)
        for i in range(len(seg) - 1):
            tokens.append(seg[i:i + 2])
    return tokens


def expand_query(query: str) -> tuple[str, list[str]]:
    """电商黑话查询改写：把口语词映射成商品/政策文档里真实存在的词。

    返回 (扩展后的查询文本, 命中的同义词规则列表)，后者用于前端展示
    "Agent 为什么能听懂黑话"，也是评测里可解释性的一部分。
    """
    q = query or ""
    hits: list[str] = []
    extra: list[str] = []
    for slang, standards in SYNONYMS.items():
        if slang in q:
            hits.append(slang)
            extra.extend(standards)
    if extra:
        # 原查询重复 3 份、扩展词只 1 份：用户真实意图始终压过改写信号。
        # 吃过亏的坑：扩展词等权甚至重复追加时，「平价/性价比」这类通用词
        # 会把一堆不相干商品顶到前面，口语化查询反而越改越不准。
        return " ".join([q, q, q, " ".join(extra)]), hits
    return q, hits


class HybridRetriever:
    """在商品 + 售后政策文档上做双路召回。"""

    def __init__(self, documents=None):
        self.docs = documents or build_documents()   # [(doc_id, text, meta)]
        self.doc_ids = [d[0] for d in self.docs]
        self.doc_tokens = [Counter(tokenize(d[1])) for d in self.docs]
        self.doc_len = [sum(c.values()) for c in self.doc_tokens]
        self.avg_len = sum(self.doc_len) / max(1, len(self.doc_len))
        self.N = len(self.docs)

        # BM25 倒排：token -> {doc_index: tf}
        self.df: Counter = Counter()
        self.inverted: dict[str, dict[int, int]] = {}
        for idx, counter in enumerate(self.doc_tokens):
            for tok, tf in counter.items():
                self.df[tok] += 1
                self.inverted.setdefault(tok, {})[idx] = tf

        # 稠密路：字符 2-gram 的 TF-IDF 稀疏向量（离线等价于本地 embedding）
        self.dense_vectors = [self._tfidf(counter) for counter in self.doc_tokens]

    def _idf(self, tok: str) -> float:
        # BM25 的 IDF，做 +0.5 平滑并截断到正数
        return max(0.01, math.log(1 + (self.N - self.df.get(tok, 0) + 0.5)
                                  / (self.df.get(tok, 0) + 0.5)))

    def _tfidf(self, counter: Counter) -> dict[str, float]:
        vec = {}
        total = sum(counter.values()) or 1
        for tok, tf in counter.items():
            vec[tok] = (tf / total) * self._idf(tok)
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {k: v / norm for k, v in vec.items()}

    def _query_vector(self, query: str) -> dict[str, float]:
        return self._tfidf(Counter(tokenize(query)))

    @staticmethod
    def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
        if len(a) > len(b):
            a, b = b, a
        return sum(v * b.get(k, 0.0) for k, v in a.items())

    # ------------------------------------------------------------ 两路召回
    def _bm25_scores(self, query: str) -> list[float]:
        scores = [0.0] * self.N
        for tok, qtf in Counter(tokenize(query)).items():
            postings = self.inverted.get(tok)
            if not postings:
                continue
            idf = self._idf(tok)
            for idx, tf in postings.items():
                dl = self.doc_len[idx] or 1
                denom = tf + K1 * (1 - B + B * dl / self.avg_len)
                scores[idx] += idf * (tf * (K1 + 1)) / denom * min(qtf, 3)
        return scores

    def _dense_scores(self, query: str) -> list[float]:
        qv = self._query_vector(query)
        return [self._cosine(qv, dv) for dv in self.dense_vectors]

    @staticmethod
    def _ranked(scores: list[float], limit: int) -> list[int]:
        """按分数降序取前 limit，过滤零分，分数相同按 doc 下标（可复现）。"""
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        return [i for i in order if scores[i] > 0][:limit]

    @staticmethod
    def _rrf(ranked_lists: list[list[int]], weights=None) -> list[tuple[int, float]]:
        """Reciprocal Rank Fusion：score(d) = Σ w_i / (k + rank_i(d))。"""
        if weights is None:
            weights = [1.0] * len(ranked_lists)
        fused: dict[int, float] = {}
        for w, ranked in zip(weights, ranked_lists):
            for rank, idx in enumerate(ranked, start=1):
                fused[idx] = fused.get(idx, 0.0) + w / (RRF_K + rank)
        return sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))

    def _mmr(self, candidates: list[tuple[int, float]], top_k: int) -> list[int]:
        """MMR：在相关性与多样性之间权衡，避免前几名全是同款同类商品。"""
        if not candidates:
            return []
        max_score = max(s for _, s in candidates) or 1.0
        selected: list[int] = []
        pool = list(candidates)
        while pool and len(selected) < top_k:
            best_pos, best_val = 0, -1e9
            for pos, (idx, score) in enumerate(pool):
                rel = score / max_score
                redundancy = 0.0
                a = set(self.doc_tokens[idx])
                for sel_idx in selected:
                    b = set(self.doc_tokens[sel_idx])
                    inter = len(a & b)
                    union = len(a | b) or 1
                    redundancy = max(redundancy, inter / union)
                value = MMR_LAMBDA * rel - (1 - MMR_LAMBDA) * redundancy
                if value > best_val:
                    best_val, best_pos = value, pos
            selected.append(pool.pop(best_pos)[0])
        return selected

    # ------------------------------------------------------------ 对外接口
    def search(self, query: str, top_k: int = 5, strategy: str = "hybrid",
               pool_size: int = 12) -> dict:
        """返回检索结果与可解释的链路信息（前端要展示双路召回过程）。

        strategy:
          - "hybrid"         查询改写 + BM25/稠密双路 + RRF + MMR（线上方案）
          - "bm25_baseline"  纯 BM25，无改写/无融合/无去重（A/B 对照组）
        """
        if strategy == "bm25_baseline":
            q = query
            rewrite_hits: list[str] = []
            bm = self._bm25_scores(q)
            ranked = self._ranked(bm, top_k)
            items = [(i, bm[i]) for i in ranked]
            return {
                "strategy": strategy,
                "query": q,
                "rewrite_hits": rewrite_hits,
                "bm25_top": [self.doc_ids[i] for i in self._ranked(bm, 5)],
                "dense_top": [],
                "fused_top": [self.doc_ids[i] for i in ranked],
                "results": [self._pack(i, s, rank + 1)
                            for rank, (i, s) in enumerate(items)],
            }

        q, rewrite_hits = expand_query(query)
        bm = self._bm25_scores(q)
        dense = self._dense_scores(q)
        bm_list = self._ranked(bm, pool_size)
        dense_list = self._ranked(dense, pool_size)
        fused = self._rrf([bm_list, dense_list], weights=[1.0, 1.0])[:pool_size]
        picked = self._mmr(fused, top_k)
        score_map = dict(fused)
        return {
            "strategy": "hybrid",
            "query": q,
            "rewrite_hits": rewrite_hits,
            "bm25_top": [self.doc_ids[i] for i in bm_list[:5]],
            "dense_top": [self.doc_ids[i] for i in dense_list[:5]],
            "fused_top": [self.doc_ids[i] for i, _ in fused[:5]],
            "results": [self._pack(i, score_map.get(i, 0.0), rank + 1)
                        for rank, i in enumerate(picked)],
        }

    def _pack(self, idx: int, score: float, rank: int) -> dict:
        doc_id, text, meta = self.docs[idx]
        return {
            "doc_id": doc_id,
            "rank": rank,
            "score": round(float(score), 6),
            "type": meta["type"],
            "text": text,
            "payload": meta["payload"],
        }

    @property
    def size(self) -> int:
        return self.N

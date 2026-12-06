"""ReAct 意图路由 + Function Calling 工具编排 + 幻觉拦截。

对应简历：
  "基于 ReAct 架构与 LangChain 构建 Agent ... 实现用户复杂意图
   （比价、查物流、售后政策）的自动化多步拆解与动态路由，防止越权与无关工具调用"
  "构建 100 题真实电商场景 Benchmark ... 成功拦截大模型幻觉"

离线说明（诚实版）：
生产环境里"选哪个工具"由大模型 Function Calling 决定；离线演示由
`_classify()` 这个可解释的规则化 Planner 扮演，工具注册表（tools.py）
仍是标准 JSON Schema，接真实 LLM 时不需要重写工具层。
答案生成同理：离线用基于检索证据的模板组装（保证忠实、可溯源、不编造），
接真实 LLM 时把 `_compose_answer()` 换成一次 LLM 调用即可，证据链不变。

事件协议（server.py 直接翻译成 SSE 帧）：
  meta -> thought -> tool_call -> tool_result -> sources -> guard? -> delta* -> done
"""

from __future__ import annotations

import re
import time
import uuid
from typing import Iterator

from .catalog import OUT_OF_SCOPE_HINTS
from .retrieval import HybridRetriever, expand_query, tokenize
from .tools import ToolBox, order_id_in, policy_by_id

# ---------------------------------------------------------------- 意图关键词

ORDER_WORDS = ("订单", "物流", "快递", "到哪", "几天到", "啥时候到", "发货",
               "签收", "运单", "配送", "我的货", "到货", "退款进度")
POLICY_WORDS = ("退", "换货", "退款", "保修", "质保", "发票", "开票", "价保",
                "降价", "运费", "包邮", "优惠券", "满减", "坏了", "售后",
                "七天无理由", "不想要了", "怎么寄回",
                "发货", "预售", "几天能到", "什么时候发货", "什么时候到", "物流")
PRODUCT_WORDS = ("推荐", "有没有", "想买", "找", "平替", "踩雷", "学生党",
                 "打工人", "性价比", "好物", "哪款", "入手", "种草", "便宜",
                 "送人", "送礼", "适合", "选", "买")
COMPARE_WORDS = ("对比", "比一下", "哪个好", "哪个更", "买哪个", "区别", "选哪个", "还是")

CHITCHAT = ("你好", "在吗", "嗨", "谢谢", "你是谁")

REFUSAL_PRODUCT = (
    "抱歉，当前商品库与售后政策资料里没有能支撑这个问题的内容，"
    "我不能凭空给你编一个答案。你可以换个说法（比如换成具体品类或预算），"
    "或联系人工客服确认。"
)
REFUSAL_ORDER = (
    "我没查到这个订单号，出于账号隐私和越权防护，不会去猜测或返回其他订单。"
    "请提供 12 位订单号后再试（演示可用 202611280001）。"
)
REFUSAL_SCOPE = (
    "这个问题超出了电商导购与售后的业务范围，我不做回答，也不会调用任何业务工具。"
)

# 相关性兜底阈值：问题里的 2-gram 与 Top 命中文档几乎不重合时判定"无依据"，
# 触发拒答。这是幻觉拦截最关键的一道闸——检索"有结果"不等于"答得对"。
RELEVANCE_THRESHOLD = 0.10


class CommerceAgent:
    """一次对话 = 一次 ReAct 循环：Thought -> Action(Tool) -> Observation -> Answer。"""

    def __init__(self, retriever: HybridRetriever | None = None):
        self.toolbox = ToolBox(retriever)
        self.retriever = self.toolbox.retriever

    # ------------------------------------------------------------ Planner
    @staticmethod
    def _classify(q: str) -> dict:
        """可解释的意图分类。返回 {intent, steps, reason}。

        steps 是工具调用计划，支持一条问题拆成多步（复合意图）。
        """
        low = q.lower()
        if any(h in q for h in OUT_OF_SCOPE_HINTS):
            return {"intent": "out_of_scope", "steps": [],
                    "reason": "命中业务边界黑名单，直接拒答且不调用任何工具"}
        if any(w in q for w in CHITCHAT) and len(q) <= 8:
            return {"intent": "chitchat", "steps": [],
                    "reason": "纯寒暄，无需工具"}

        oid = order_id_in(q)
        has_product = any(w in q for w in PRODUCT_WORDS)
        has_policy = any(w in q for w in POLICY_WORDS)
        has_compare = any(w in q for w in COMPARE_WORDS)
        # 订单意图的强信号：带订单号，或"订单 + 物流/状态"组合，或明确物流词。
        # 只用「签收」这种弱词会误伤"签收后降价能退差价吗"这类售后政策问题。
        has_order_strong = (
            bool(oid)
            or ("订单" in q and any(w in q for w in
                ("到哪", "几天", "啥时候", "进度", "发货", "签收", "状态", "查询", "到货",
                 "物流", "快递")))
            or any(w in q for w in ("到哪了", "啥时候到", "运单号", "几天到货"))
        )
        # 复合意图用「连接词 + 第二个诉求」判定，比单看关键词稳：
        # 不会把"202612030003 什么时候发货"这种纯订单问题误判成多步。
        multi_markers = ("顺便", "另外", "再推荐", "再查", "也讲一下", "讲一下",
                         "同时", "还有", "外加")

        # 复合意图：既要查订单，又要找货 / 问政策 -> 两步动态路由
        if oid and any(m in q for m in multi_markers):
            return {
                "intent": "multi", "order_id": oid,
                "steps": [
                    ("query_order", {"order_id": oid}),
                    ("search_products", {"query": q, "top_k": 3}),
                ],
                "reason": "识别到「查物流 + 找商品」复合意图，拆解为两个 Tool 依次执行",
            }
        if has_order_strong:
            return {
                "intent": "order", "order_id": oid,
                "steps": [("query_order", {"order_id": oid or ""})],
                "reason": "识别到订单/物流类意图，路由到结构化订单查询 Tool",
            }
        if has_policy:
            return {
                "intent": "policy",
                "steps": [("search_products", {"query": q, "top_k": 3})],
                "reason": "识别到售后政策意图，路由到混合检索 Tool（政策库）",
            }
        if has_compare:
            return {
                "intent": "compare",
                "steps": [("search_products", {"query": q, "top_k": 4})],
                "reason": "识别到比价意图，先召回候选商品再对比",
            }
        if has_product or len(q) >= 3:
            return {
                "intent": "product",
                "steps": [("search_products", {"query": q, "top_k": 3})],
                "reason": "默认导购意图，路由到 BM25+稠密双路混合检索 Tool",
            }
        return {"intent": "chitchat", "steps": [], "reason": "无法识别业务意图"}

    # ------------------------------------------------------------ 相关性兜底
    @staticmethod
    def _relevance_ok(query: str, hits: list[dict]) -> bool:
        """判断检索结果与问题是否真的相关，防止"检索到东西就硬答"。

        用查询（含黑话改写后的扩展词）与 Top 命中文档的 2-gram 重合率做判据。
        例："卖不卖苹果手机" 在商品库里一个 2-gram 都对不上 -> 判无依据 -> 拒答。
        """
        if not hits:
            return False
        expanded, _ = expand_query(query)
        q_bi = {t for t in tokenize(expanded) if len(t) == 2}
        if not q_bi:
            return True
        best = 0.0
        for h in hits[:3]:
            p = h.get("payload", {}) or {}
            text = " ".join([
                str(p.get("name", "")), str(p.get("title", "")),
                str(p.get("desc", "")), str(p.get("text", "")),
                " ".join(p.get("tags", []) or []),
            ])
            d_bi = {t for t in tokenize(text) if len(t) == 2}
            best = max(best, len(q_bi & d_bi) / len(q_bi))
        return best >= RELEVANCE_THRESHOLD

    # ------------------------------------------------------------ 答案组装
    @staticmethod
    def _compose_answer(intent: str, observations: list[dict]) -> tuple[str, bool]:
        """基于工具返回的证据组装答案。返回 (答案, 是否成功落地)。

        只使用 observation 里真实存在的数据 —— 这就是"忠实度 / 幻觉拦截"的
        实现：没有证据就不写事实，宁可拒答。
        """
        product_obs = [o for o in observations
                       if o.get("tool") == "search_products" and o.get("ok")]
        order_obs = [o for o in observations
                     if o.get("tool") == "query_order" and o.get("ok")]

        parts: list[str] = []

        if order_obs:
            order = order_obs[0]["order"]
            parts.append(
                f"订单 {order['order_id']} 当前状态：**{order['status']}**。\n"
                f"承运：{order['carrier']}"
                + (f"（运单 {order['tracking']}）" if order["tracking"] else "")
                + f"\n{order['eta']}\n物流轨迹：\n"
                + "\n".join(f"  · {t} {e}" for t, e in order["timeline"])
            )

        if product_obs:
            hits = product_obs[0]["hits"]
            if intent == "compare":
                goods = [h for h in hits if h["type"] == "product"][:2]
                if len(goods) >= 2:
                    a, b = goods[0]["payload"], goods[1]["payload"]
                    parts.append(
                        f"给你对比这两款（依据商品库检索结果）：\n"
                        f"  · {a['name']}：¥{a['price']}，{'、'.join(a['tags'])}\n"
                        f"  · {b['name']}：¥{b['price']}，{'、'.join(b['tags'])}\n"
                        f"价差 ¥{abs(a['price'] - b['price'])}，"
                        f"更便宜的是 {a['name'] if a['price'] <= b['price'] else b['name']}。"
                        f"具体选哪款看你的使用场景，我只依据商品页信息，不替你编参数。"
                    )
                elif hits:
                    parts.append(CommerceAgent._render_hits(hits, "商品"))
                else:
                    return REFUSAL_PRODUCT, False
            elif intent == "policy":
                pols = [h for h in hits if h["type"] == "policy"][:2]
                if pols:
                    body = "\n\n".join(
                        f"【{h['payload']['title']}】{h['payload']['text']}"
                        for h in pols
                    )
                    parts.append(f"按平台售后政策（来源：{', '.join(h['doc_id'] for h in pols)}）：\n\n{body}")
                else:
                    return REFUSAL_PRODUCT, False
            else:
                goods = [h for h in hits if h["type"] == "product"][:3]
                pols = [h for h in hits if h["type"] == "policy"][:1]
                if goods:
                    parts.append(CommerceAgent._render_hits(goods, "商品推荐"))
                if pols:
                    parts.append(f"另外，相关售后政策：{pols[0]['payload']['title']} —— {pols[0]['payload']['text']}")
                if not goods and not pols:
                    return REFUSAL_PRODUCT, False

        if not parts:
            return REFUSAL_PRODUCT if intent in ("product", "policy", "compare") else "", True
        return "\n\n".join(parts), True

    @staticmethod
    def _render_hits(hits: list[dict], title: str) -> str:
        lines = [f"{title}（按混合检索相关性排序，来源可溯源）："]
        for h in hits:
            p = h["payload"]
            if h["type"] == "product":
                lines.append(
                    f"  · {p['name']}  ¥{p['price']}  [{'、'.join(p['tags'])}]  "
                    f"(销量 {p['sales']}, 依据 {h['doc_id']})"
                )
            else:
                lines.append(f"  · {p['title']} (依据 {h['doc_id']})")
        return "\n".join(lines)

    # ------------------------------------------------------------ 流式主链路
    def run_stream(self, question: str, session_id: str = "demo") -> Iterator[dict]:
        q = (question or "").strip()
        started = time.perf_counter()
        request_id = uuid.uuid4().hex[:12]
        yield {"event": "meta", "data": {
            "question": q, "session_id": session_id, "request_id": request_id,
        }}

        if not q:
            yield {"event": "guard", "data": {"type": "validation", "reason": "问题为空"}}
            yield {"event": "done", "data": {"answer": "请先输入问题。", "intent": "invalid",
                                             "tools_used": [], "timing": {}, "cache_hit": False}}
            return

        plan = self._classify(q)
        yield {"event": "thought", "data": {
            "text": f"Thought：{plan['reason']}（intent={plan['intent']}）",
            "intent": plan["intent"], "steps": [s[0] for s in plan["steps"]],
        }}

        # 越权 / 边界：不调用任何工具，直接拒答
        if plan["intent"] == "out_of_scope":
            yield {"event": "guard", "data": {"type": "out_of_scope", "reason": plan["reason"]}}
            answer, grounded = REFUSAL_SCOPE, True
            observations: list[dict] = []
            tools_used: list[str] = []
        elif plan["intent"] == "chitchat":
            answer = "你好，我是电商导购与售后助手。可以帮你找商品、比价、查物流、问售后政策～"
            grounded, observations, tools_used = True, [], []
        else:
            observations, tools_used = [], []
            for name, args in plan["steps"]:
                yield {"event": "tool_call", "data": {"name": name, "arguments": args}}
                result, elapsed = self.toolbox.call(name, args)
                observations.append({**result, "tool": name})
                tools_used.append(name)
                summary = self._summarize(name, result)
                yield {"event": "tool_result", "data": {
                    "name": name, "ok": bool(result.get("ok")),
                    "elapsed_ms": elapsed, "summary": summary,
                }}
                if name == "search_products" and result.get("ok"):
                    yield {"event": "sources", "data": {
                        "rewrite_hits": result.get("rewrite_hits", []),
                        "bm25_top": result.get("bm25_top", []),
                        "dense_top": result.get("dense_top", []),
                        "fused_top": result.get("fused_top", []),
                        "hits": result.get("hits", []),
                    }}

            answer, grounded = self._compose_answer(plan["intent"], observations)
            guard_reason = "检索证据不足 / 结果类型不匹配，触发拒答，不生成无依据事实"

            # 幻觉拦截：检索"有结果"不等于"答得对"。
            # 商品/政策/比价三类意图都要过相关性闸，无依据就拒答。
            if plan["intent"] in ("product", "policy", "compare"):
                rel_hits = [
                    h for o in observations
                    if o.get("tool") == "search_products" and o.get("ok")
                    for h in o.get("hits", [])
                ]
                if not self._relevance_ok(q, rel_hits):
                    grounded = False
                    answer = REFUSAL_PRODUCT
                    guard_reason = "检索结果与问题相关性过低，判定知识库无依据，触发拒答（幻觉拦截）"

            if not grounded:
                yield {"event": "guard", "data": {
                    "type": "hallucination_blocked", "reason": guard_reason,
                }}
            if plan["intent"] == "order" and not any(o.get("ok") for o in observations
                                                      if o.get("tool") == "query_order"):
                answer = REFUSAL_ORDER

        # ---- 流式输出：把答案切成小块逐块下发（SSE 真流式）----
        for piece in self._chunks(answer):
            yield {"event": "delta", "data": {"text": piece}}

        total_ms = round((time.perf_counter() - started) * 1000, 2)
        yield {"event": "done", "data": {
            "answer": answer,
            "intent": plan["intent"],
            "tools_used": tools_used,
            "agent_trace": ["planner"] + tools_used + ["generation"],
            "grounded": grounded,
            "request_id": request_id,
            "timing": {"total_ms": total_ms},
        }}

    @staticmethod
    def _chunks(text: str, size: int = 6) -> list[str]:
        """按语义标点优先切块，避免把一个词劈开；同时让流式效果明显。"""
        if not text:
            return []
        pieces = re.findall(r"[^\n。！？；，、]{1,8}[\n。！？；，、]?|\n", text)
        out, buf = [], ""
        for p in pieces:
            buf += p
            if len(buf) >= size:
                out.append(buf)
                buf = ""
        if buf:
            out.append(buf)
        return out or [text]

    @staticmethod
    def _summarize(name: str, result: dict) -> str:
        if not result.get("ok"):
            return f"调用失败/被拦截：{result.get('error', '未知原因')}"
        if name == "search_products":
            hits = result.get("hits", [])
            rw = result.get("rewrite_hits", [])
            return (f"双路召回完成，返回 {len(hits)} 条；"
                    f"查询改写命中黑话 {rw or '无'}；"
                    f"BM25 首条 {result.get('bm25_top', ['-'])[0]}，"
                    f"稠密首条 {result.get('dense_top', ['-'])[0]}")
        if name == "query_order":
            o = result["order"]
            return f"订单 {o['order_id']}：{o['status']}，{o['eta']}"
        return "调用成功"

    # ------------------------------------------------------------ 评测用同步接口
    def run(self, question: str, session_id: str = "eval") -> dict:
        """把流式事件收拢成一次完整结果，供离线评测脚本直接调用。"""
        events = list(self.run_stream(question, session_id))
        done = next((e["data"] for e in events if e["event"] == "done"), {})
        sources = next((e["data"] for e in events if e["event"] == "sources"), {})
        guards = [e["data"] for e in events if e["event"] == "guard"]
        thought = next((e["data"] for e in events if e["event"] == "thought"), {})
        return {
            "question": question,
            "answer": done.get("answer", ""),
            "intent": done.get("intent", thought.get("intent", "")),
            "tools_used": done.get("tools_used", []),
            "hits": sources.get("hits", []),
            "rewrite_hits": sources.get("rewrite_hits", []),
            "guards": guards,
            "grounded": done.get("grounded", True),
            "timing": done.get("timing", {}),
        }


# 模块级单例：HTTP 服务与评测共用同一份索引，避免重复构建
_agent: CommerceAgent | None = None


def get_agent() -> CommerceAgent:
    global _agent
    if _agent is None:
        _agent = CommerceAgent()
    return _agent

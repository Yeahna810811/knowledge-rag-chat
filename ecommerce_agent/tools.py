"""Function Calling 工具层：把业务能力封装成 Agent 可调用的 Tool 节点。

对应简历：
  "将『混合 RAG 商品检索』与『订单状态查询』封装为 Tool 节点。
   通过 Function Calling 机制，实现用户复杂意图（比价、查物流、售后政策）
   的自动化多步拆解与动态路由，防止越权与无关工具调用。"

工具定义按 OpenAI Function Calling 的 JSON Schema 写，方便以后直接把
同一份 spec 交给真实大模型做 function calling；离线演示由 agent.py 里的
规则化 Planner 扮演"模型选工具"这一步。
"""

from __future__ import annotations

import time

from .catalog import POLICIES, ORDERS, find_order, get_product
from .retrieval import HybridRetriever

# ---------------------------------------------------------------- Tool Specs

TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "search_products",
            "description": "混合检索商品库与售后政策。用于找货、推荐、比价素材、售后政策问答。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "用户原始问题或改写后的检索词"},
                    "top_k": {"type": "integer", "description": "返回条数，默认 3"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_order",
            "description": "按订单号查询订单状态、物流轨迹与预计送达时间。必须提供 12 位订单号。",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "12 位订单号"},
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_products",
            "description": "对两个商品做价格、卖点、适用人群对比。",
            "parameters": {
                "type": "object",
                "properties": {
                    "product_id_a": {"type": "string"},
                    "product_id_b": {"type": "string"},
                },
                "required": ["product_id_a", "product_id_b"],
            },
        },
    },
]

TOOL_NAMES = {spec["function"]["name"] for spec in TOOL_SPECS}


class ToolBox:
    """工具执行器。每次调用都返回 (结果, 耗时ms)，便于流式展示 tool_call。"""

    def __init__(self, retriever: HybridRetriever | None = None):
        self.retriever = retriever or HybridRetriever()

    def call(self, name: str, arguments: dict) -> tuple[dict, float]:
        if name not in TOOL_NAMES:
            # 越权防护：Planner 只允许产出注册表里的工具名
            return {"ok": False, "error": f"未注册的工具：{name}"}, 0.0
        started = time.perf_counter()
        try:
            result = getattr(self, f"_tool_{name}")(arguments)
        except Exception as exc:  # noqa: BLE001 - 工具失败不能拖垮整条 Agent 链路
            result = {"ok": False, "error": str(exc)}
        elapsed = round((time.perf_counter() - started) * 1000, 2)
        result["elapsed_ms"] = elapsed
        return result, elapsed

    # ------------------------------------------------------------ 工具实现
    def _tool_search_products(self, args: dict) -> dict:
        query = str(args.get("query", "")).strip()
        top_k = int(args.get("top_k", 3))
        if not query:
            return {"ok": False, "error": "query 不能为空"}
        search = self.retriever.search(query, top_k=top_k, strategy="hybrid")
        return {
            "ok": True,
            "tool": "search_products",
            "query": query,
            "rewrite_hits": search["rewrite_hits"],
            "bm25_top": search["bm25_top"],
            "dense_top": search["dense_top"],
            "fused_top": search["fused_top"],
            "hits": [
                {
                    "doc_id": r["doc_id"], "rank": r["rank"], "score": r["score"],
                    "type": r["type"], "payload": r["payload"],
                }
                for r in search["results"]
            ],
        }

    def _tool_query_order(self, args: dict) -> dict:
        oid = str(args.get("order_id", "")).strip()
        # 越权防护：没有合法订单号就不查，绝不返回"所有订单"或猜一个订单
        if not oid or oid not in ORDERS:
            return {
                "ok": False, "tool": "query_order",
                "error": "订单号缺失或不存在，出于隐私与越权防护不执行查询",
                "hint": "可提供演示订单号，例如 202611280001",
            }
        return {"ok": True, "tool": "query_order", "order": ORDERS[oid]}

    def _tool_compare_products(self, args: dict) -> dict:
        a = get_product(str(args.get("product_id_a", "")))
        b = get_product(str(args.get("product_id_b", "")))
        if not a or not b:
            return {"ok": False, "error": "对比的商品 ID 不存在"}
        return {
            "ok": True, "tool": "compare_products",
            "items": [a, b],
            "price_gap": abs(a["price"] - b["price"]),
            "cheaper": a["id"] if a["price"] <= b["price"] else b["id"],
        }


def order_id_in(text: str) -> str | None:
    """从话语里抽订单号；抽不到返回 None。"""
    order = find_order(text)
    return order["order_id"] if order else None


def policy_by_id(pid: str):
    for p in POLICIES:
        if p["id"] == pid:
            return p
    return None

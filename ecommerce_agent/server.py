"""演示服务：标准库 http.server + 手写 SSE，零第三方依赖。

对应简历：
  "采用 FastAPI 异步（AsyncIO）与 SSE 实现 Agent 推理过程的流式解耦输出；
   引入 Redis 缓存高频售后政策与爆款商品问答，实现防穿透与限流降级。"

离线实现说明（诚实版）：
- 生产工程用 FastAPI + AsyncIO + 真 Redis；这里用 ThreadingHTTPServer
  做多线程并发 + 手写 SSE 帧，SSE 协议本身完全一致（event/data/心跳）。
- 缓存用进程内 LRU + TTL 模拟 Redis 检索缓存，**包含空结果缓存（防穿透）**，
  并保留 fail-open 降级开关；限流用固定窗口计数，超阈值返回 429。
- 通过 /api/metrics 能实时看到 hit/miss/限流计数，面试时可现场验证，
  不是写在 README 里的一句口号。

前端刻意用 fetch + ReadableStream 而不是 EventSource：SSE 流结束要能干净
关闭、要能带 POST body、要能拿到 X-Cache 等响应头，EventSource 都做不到。
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from collections import OrderedDict, defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .agent import get_agent
from .catalog import ORDERS, POLICIES, PRODUCTS

WEB_DIR = Path(__file__).resolve().parent / "web"

STREAM_DELAY_MS = float(os.environ.get("STREAM_DELAY_MS", "18"))
CACHE_TTL = float(os.environ.get("CACHE_TTL", "120"))
CACHE_MAX = int(os.environ.get("CACHE_MAX", "256"))
RATE_LIMIT = int(os.environ.get("RATE_LIMIT", "60"))
RATE_WINDOW = float(os.environ.get("RATE_WINDOW", "60"))
CACHE_ENABLED = os.environ.get("CACHE_ENABLED", "1") not in {"0", "false", "no"}


class ResponseCache:
    """进程内检索/答案缓存：TTL + LRU + 空结果也缓存（防穿透）。"""

    def __init__(self, ttl=CACHE_TTL, max_size=CACHE_MAX, enabled=CACHE_ENABLED):
        self.ttl = ttl
        self.max_size = max_size
        self.enabled = enabled
        self._store: OrderedDict[str, tuple[float, dict]] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.empty_cached = 0
        self._lock = threading.Lock()

    def get(self, key: str):
        if not self.enabled:
            return None
        with self._lock:
            item = self._store.get(key)
            if item is None:
                self.misses += 1
                return None
            ts, value = item
            if time.time() - ts > self.ttl:
                self._store.pop(key, None)
                self.misses += 1
                return None
            self._store.move_to_end(key)
            self.hits += 1
            return value

    def put(self, key: str, value: dict):
        if not self.enabled:
            return
        with self._lock:
            if not value.get("hits") and not value.get("answer"):
                self.empty_cached += 1
            self._store[key] = (time.time(), value)
            self._store.move_to_end(key)
            while len(self._store) > self.max_size:
                self._store.popitem(last=False)

    def metrics(self):
        return {
            "enabled": self.enabled,
            "hits": self.hits, "misses": self.misses,
            "entries": len(self._store),
            "empty_cached": self.empty_cached,
            "hit_rate": round(self.hits / max(1, self.hits + self.misses), 4),
        }


class RateLimiter:
    """固定窗口限流（按 session_id）。Redis 挂掉时 fail-open，这里用开关模拟。"""

    def __init__(self, limit=RATE_LIMIT, window=RATE_WINDOW):
        self.limit = limit
        self.window = window
        self._buckets: dict[str, tuple[float, int]] = defaultdict(lambda: (0.0, 0))
        self.rejected = 0
        self._lock = threading.Lock()

    def check(self, session_id: str) -> tuple[bool, int]:
        with self._lock:
            now = time.time()
            start, count = self._buckets[session_id]
            if now - start >= self.window:
                start, count = now, 0
            if count >= self.limit:
                self.rejected += 1
                return False, int(self.window - (now - start)) + 1
            self._buckets[session_id] = (start, count + 1)
            return True, 0

    def metrics(self):
        return {"limit": self.limit, "window_seconds": self.window,
                "rejected": self.rejected}


CACHE = ResponseCache()
LIMITER = RateLimiter()


def sse_frame(event: str, data: dict) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"   # 不设 Content-Length，写完即关闭，SSE 流干净结束
    server_version = "CommerceAgent/1.0"

    def log_message(self, fmt, *args):
        # 演示时终端保持干净，只打印请求摘要
        print(f"  [{self.command}] {self.path}", flush=True)

    def _send_json(self, obj: dict, status: int = 200, extra_headers=None):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path, content_type: str):
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def _read_body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if not length:
            return {}
        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception:
            return {}

    # ------------------------------------------------------------ GET
    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            return self._send_file(WEB_DIR / "index.html", "text/html; charset=utf-8")
        if path == "/api/health":
            return self._send_json({
                "status": "ok", "mode": "offline-demo",
                "docs": get_agent().retriever.size,
                "cache": CACHE.metrics(), "rate_limit": LIMITER.metrics(),
            })
        if path == "/api/catalog":
            return self._send_json({
                "products": PRODUCTS,
                "orders": list(ORDERS.values()),
                "policies": [{"id": p["id"], "title": p["title"]} for p in POLICIES],
            })
        if path == "/api/metrics":
            return self._send_json({"cache": CACHE.metrics(),
                                    "rate_limit": LIMITER.metrics()})
        return self._send_json({"error": "not found"}, 404)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    # ------------------------------------------------------------ POST
    def do_POST(self):
        path = self.path.split("?")[0]
        body = self._read_body()
        if path == "/api/ask":
            return self._ask_sync(body)
        if path == "/api/ask/stream":
            return self._ask_stream(body)
        return self._send_json({"error": "not found"}, 404)

    def _ask_sync(self, body: dict):
        question = str(body.get("question", ""))
        session_id = str(body.get("session_id", "demo"))
        allowed, retry = LIMITER.check(session_id)
        if not allowed:
            return self._send_json({"error": "rate_limited", "retry_after": retry}, 429)
        result = get_agent().run(question, session_id)
        return self._send_json(result)

    def _ask_stream(self, body: dict):
        question = str(body.get("question", "")).strip()
        session_id = str(body.get("session_id", "demo"))
        allowed, retry_after = LIMITER.check(session_id)
        if not allowed:
            # 限流必须在 SSE 握手前判定：响应头发出去之后就改不了状态码了
            return self._send_json({"error": "rate_limited", "retry_after": retry_after}, 429)

        request_id = uuid.uuid4().hex[:12]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache, no-transform")
        self.send_header("Connection", "close")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("X-Request-ID", request_id)
        self.end_headers()

        cache_key = f"v1::{question}"
        cached = CACHE.get(cache_key)
        hit = cached is not None
        # 响应头已经发出，缓存状态只能通过 meta 事件的 cache_hit 字段下发。

        def emit(event, data):
            try:
                self.wfile.write(sse_frame(event, data))
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                raise

        try:
            if hit:
                # 缓存命中：直接回放答案，跳过检索与工具调用（演示"高频问答走缓存"）
                emit("meta", {"question": question, "session_id": session_id,
                              "request_id": request_id, "cache_hit": True})
                emit("thought", {"text": "Thought：命中检索缓存，跳过双路召回与工具调用，直接回放答案",
                                 "intent": "cache", "steps": []})
                for piece in get_agent()._chunks(cached["answer"]):
                    time.sleep(STREAM_DELAY_MS / 1000)
                    emit("delta", {"text": piece})
                emit("done", {"answer": cached["answer"], "intent": "cache",
                              "tools_used": [], "cache_hit": True,
                              "grounded": True, "timing": {"total_ms": 0.0}})
                return

            emit("meta", {"question": question, "session_id": session_id,
                          "request_id": request_id, "cache_hit": False})
            answer_parts: list[str] = []
            last_hits: list[dict] = []
            for event in get_agent().run_stream(question, session_id):
                name, data = event["event"], event["data"]
                if name == "meta":
                    continue  # 已发过带 cache_hit 的 meta
                if name == "sources":
                    last_hits = data.get("hits", [])
                if name == "delta":
                    answer_parts.append(data.get("text", ""))
                    if STREAM_DELAY_MS:
                        time.sleep(STREAM_DELAY_MS / 1000)
                if name == "done":
                    data = {**data, "cache_hit": False}
                emit(name, data)
            CACHE.put(cache_key, {
                "answer": "".join(answer_parts), "hits": last_hits,
            })
        except (BrokenPipeError, ConnectionResetError):
            pass  # 客户端断开：不写库、不算失败，和主工程流式中止纪律一致


def serve(host="127.0.0.1", port=8000):
    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="电商导购 Agent 离线演示服务")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    srv = serve(args.host, args.port)
    print(f"电商智能导购与售后 Agent 平台  ->  http://{args.host}:{args.port}")
    print(f"索引文档 {get_agent().retriever.size} 条 | 缓存 {CACHE.metrics()} | 限流 {LIMITER.metrics()}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")
        srv.shutdown()

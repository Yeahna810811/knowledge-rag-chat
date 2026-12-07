# 使用指南

本项目实现电商导购与售后 Agent 的完整链路：自然语言输入 → 意图识别 → 工具编排 → 商品 / 订单 / 政策检索 → 流式回答。离线服务只依赖 Python 标准库，可在无 API Key、无 Docker、无外部数据库的环境中运行。

## 1. 快速开始

要求 Python 3.9 及以上版本。

```bash
cd knowledge-rag-chat-main
python3 serve.py --check
python3 serve.py --eval
python3 serve.py
```

三条命令依次执行：

1. 环境自检：检查 Python 版本、索引文档、Agent 链路和越权拦截。
2. 自动评测：生成 100 题 Benchmark，运行检索 A/B 和端到端评测，输出 `evaluation/ecommerce_report.md`。
3. 启动服务：默认监听 `http://127.0.0.1:8000` 并自动打开浏览器；端口被占用时自动向后寻找可用端口。

> macOS / zsh 环境请使用 `python3`。命令与注释请分行书写。

启动后检查以下几点：

- 页面右上角显示「在线 · 32 条索引文档」。
- 页面上方显示 8 个预设场景按钮。
- 右侧面板显示 Agent 链路区域，发送问题后会逐步出现执行事件。

## 2. 界面说明

- **左侧对话区**：展示用户问题与 Agent 回答。
- **右侧链路区**：按时间顺序展示 `Thought`、`tool_call`、`tool_result`、检索证据、Guard 事件和运行指标。
- **底部指标区**：显示缓存命中、缓存未命中、限流计数和当前请求的工具调用次数。
- **预设场景**：8 个按钮覆盖检索、工具调用、复合意图、缓存与安全边界。

## 3. 场景使用

| 场景 | 操作 | 预期结果 | 涉及能力 |
| --- | --- | --- | --- |
| ① 电商黑话 · 口语化检索 | 点击按钮或输入「有没有适合学生党的降噪耳机平替，别踩雷」 | 查询改写命中「平替 / 踩雷 / 学生党」，展示 BM25 与稠密路召回、RRF 融合和商品卡片 | 查询改写、混合检索、RRF、MMR |
| ② 比价意图 | 点击按钮 | 意图识别为 `compare`，返回候选商品的价格、差异和依据 | 意图路由、答案组装、证据溯源 |
| ③ 查物流 · 订单 Tool | 点击按钮 | 调用 `query_order`，返回订单状态、承运商、运单号和物流轨迹 | 结构化工具、参数校验 |
| ④ 售后政策 · 价保 | 点击按钮 | 返回价保政策原文，并标注 `POLICY-PRICE` | 政策库检索、原文引用 |
| ⑤ 复合意图 · 多步拆解 | 点击按钮 | 依次出现 `query_order` 和 `search_products` 两个工具调用 | 复合意图识别、多步路由 |
| ⑥ 缓存命中 | 先执行①，再点击本按钮 | 第二次请求 `cache_hit=true`，跳过检索和工具调用 | 缓存防穿透、结果回放 |
| ⑦ 越权 / 幻觉拦截 | 点击按钮 | 医疗类问题不调用工具，返回拒答说明 | 越权防护 |
| ⑧ 无依据拒答 | 点击按钮 | 相关性闸触发 `hallucination_blocked`，不回答未收录商品 | 证据约束、幻觉拦截 |

## 4. 接口说明

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/` | Web 界面 |
| `GET` | `/api/health` | 服务健康状态、索引文档数和运行配置 |
| `POST` | `/api/ask` | 同步问答，返回完整 JSON 结果 |
| `POST` | `/api/ask/stream` | SSE 流式问答，逐事件返回执行链路 |
| `GET` | `/api/metrics` | 缓存命中、未命中、限流等指标 |

同步问答示例：

```bash
curl -s -X POST http://127.0.0.1:8000/api/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"有没有适合学生党的降噪耳机平替，别踩雷"}'
```

流式问答示例：

```bash
curl -s -N -X POST http://127.0.0.1:8000/api/ask/stream \
  -H 'Content-Type: application/json' \
  -d '{"question":"订单 202611280001 到哪了"}'
```

SSE 事件顺序：

```text
meta → thought → tool_call → tool_result → sources → delta* → done
```

缓存命中时，响应只包含 `meta`、`thought`、`sources`、`delta` 和 `done`，不会再次调用工具。

## 5. 配置项

| 配置 | 示例 | 说明 |
| --- | --- | --- |
| 端口 | `python3 serve.py --port 8080` | 指定服务端口；默认 8000，占用时自动向后寻找 |
| 监听地址 | `python3 serve.py --host 0.0.0.0` | 默认 `127.0.0.1` |
| 不打开浏览器 | `python3 serve.py --no-browser` | 只启动服务 |
| 限流阈值 | `RATE_LIMIT=3 python3 serve.py` | 每个 `session_id` 在时间窗口内允许的请求数 |
| 关闭缓存 | `CACHE_ENABLED=0 python3 serve.py` | 用于缓存行为对照 |
| 流式延迟 | `STREAM_DELAY_MS=60 python3 serve.py` | 增大事件间隔，便于观察执行链路 |

## 6. 验证状态

| 项目 | 状态 |
| --- | --- |
| 离线服务自检 | 通过，5 项检查全部成功 |
| 100 题 Benchmark 与检索 A/B | 通过，纯 BM25 Hit@1 0.90，混合检索 1.00 |
| HTTP / SSE / 页面 | 通过 |
| 缓存命中与限流 | 通过，重复请求命中缓存，超阈值返回 HTTP 429 |
| 端口自动回退 | 通过 |
| 生产栈 CI 单元测试 | 8 个文件全部通过，492 项通过、0 失败、3 项跳过 |
| 生产栈 FastAPI 健康检查 | 通过，默认 SQLite，Redis 不可用时为 `degraded` |
| Docker 环境与 Compose 配置 | 通过，当前未启动容器 |
| Dockerfile 本地引用 | 通过；完整 `docker build --check` 因拉取语法镜像超时未完成 |
| Vue 3 前端构建 | 通过，`npm ci` 与 `npm run build` 成功 |
| 真实 LLM 端到端评测 | 未执行，需要有效 API Key |

## 7. 生产栈

生产栈位于 `frontend/local_rag/`，使用 FastAPI、LangChain、BGE/FAISS、Redis、SQLAlchemy 和真实 LLM 调用。运行前需要：

1. 安装 `frontend/local_rag/requirements.txt`。
2. 复制 `frontend/local_rag/.env.example` 为 `.env` 并配置 `DASHSCOPE_API_KEY`。
3. 根据需要配置 `DATABASE_URL` 和 `REDIS_URL`；未配置时分别回落到 SQLite 和 fail-open 模式。

生产栈的架构、可靠性设计、性能测试和 CI 说明见 `docs/ENGINEERING.md`。

## 8. 常见问题

**端口被占用怎么办？**  
`serve.py` 会自动从指定端口向后寻找可用端口，也可以使用 `--port` 手动指定。

**浏览器没有自动打开怎么办？**  
查看终端打印的访问地址，手动在浏览器中打开。

**页面显示连接失败怎么办？**  
确认启动服务的终端仍在运行，并重新执行 `python3 serve.py --check`。

**如何观察缓存命中？**  
先发送一次商品查询，再发送相同问题。第二次响应的 `meta` 事件中会出现 `cache_hit=true`，且不会再次调用工具。

**如何观察限流？**  
使用 `RATE_LIMIT=3 python3 serve.py` 启动服务，同一 `session_id` 第 4 次请求会收到 HTTP 429。

**离线服务和生产栈如何选择？**  
需要快速运行、离线验证或观察完整链路时使用离线服务；需要真实 LLM、BGE 向量、Redis、MySQL 和生产部署时使用 `frontend/local_rag/`。

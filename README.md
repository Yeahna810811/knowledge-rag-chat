# 电商智能导购与售后 Agent 平台

面向电商导购与智能客服场景的 AI Agent 平台，支持商品推荐、比价、订单查询与售后政策问答。系统通过混合检索、Function Calling 工具编排和 SSE 流式输出，完成从自然语言输入到业务工具调用的端到端闭环。

技术栈：`Python` · `FastAPI` · `LangChain` · `BGE / FAISS` · `BM25` · `Redis` · `SSE` · `Docker` · `GitHub Actions`

---

## 功能特性

### 1. Agent 意图路由与工具编排

将「混合 RAG 商品检索」「订单状态查询」「商品比价」封装为标准 JSON Schema 的 Tool 节点（`ecommerce_agent/tools.py`），Planner 根据用户意图动态选择工具：

| 用户输入 | 意图 | 调用链 |
| --- | --- | --- |
| 有没有适合学生党的降噪耳机平替，别踩雷 | `product` | `search_products` |
| 订单 202611280001 到哪了 | `order` | `query_order` |
| 记忆枕和护眼台灯哪个更值得买 | `compare` | `search_products` → 价格对比 |
| 帮我查下 202611280001 物流，顺便推荐个平价耳机 | `multi` | `query_order` → `search_products` |
| 帮我诊断一下头痛该吃什么药 | `out_of_scope` | 不调用工具，直接拒答 |

订单查询要求提供合法的 12 位订单号；缺失或格式不正确时拒绝执行，不返回其他订单，也不猜测订单信息。复合意图根据连接词与第二诉求拆分为多步调用，避免无关工具执行。

### 2. 多路混合检索与精排

针对电商黑话（如「平替」「踩雷」「学生党」「割韭菜」）和短文本查询，检索流程如下：

```text
查询改写（黑话 → 标准词）
   ├─ BM25 稀疏路  ─┐
   └─ 稠密向量路   ─┴─→ RRF 融合 → MMR 去重 → Top-K 证据
```

- **查询改写**：通过同义词表将口语词映射为商品与政策文档中的标准词。
- **索引规范化**：建索引时剥离商品页营销黑话，避免稀疏检索对营销词过拟合。
- **RRF 融合**：`score(d) = Σ wᵢ / (k + rankᵢ(d))`，使用排名而非原始分数融合多路结果。
- **MMR 去重**：`λ·相关性 − (1−λ)·最大冗余度`，降低 Top-K 中同类结果的重复度。

`strategy="bm25_baseline"` 提供纯 BM25 对照组，用于检索策略 A/B 评测。

### 3. 流式架构与稳定性

- **SSE 流式输出**：事件顺序为 `meta → thought → tool_call → tool_result → sources → delta* → done`，前端实时展示推理链路与回答。前端使用 `fetch + ReadableStream` 解析事件流，以支持 POST 请求体、响应头和主动关闭。
- **缓存防穿透**：基于 TTL 与 LRU 的检索缓存，空结果同样缓存；命中时跳过双路召回与工具调用。
- **限流降级**：按 `session_id` 进行固定窗口计数，超阈值时在 SSE 握手前返回 HTTP 429。
- **fail-open**：缓存或限流模块异常时不影响主问答链路。
- **运行指标**：`/api/metrics` 提供缓存命中、未命中、限流等计数。

### 4. 自动化评测与安全边界

- `evaluation/ecommerce_benchmark.jsonl`：100 道电商场景题目，覆盖商品推荐、黑话查询、比价、订单物流、售后政策、复合意图、越权与无依据拒答、缓存回放和寒暄。
- `evaluation/run_ecommerce_eval.py`：检索 Hit@1 / Hit@3 / MRR 的 A/B 评测，以及工具调用准确率、忠实度、相关性、安全拒答 4 项端到端指标。
- **依据约束**：回答仅使用检索证据，不编造商品参数或订单信息。
- **相关性闸**：当问题与 Top 命中文档的 2-gram 重合率过低时，判定证据不足并拒答。
- **越权防护**：医疗、金融、系统操作类问题不调用任何业务工具。

---

## 快速开始

要求 Python 3.9 及以上版本。离线服务只使用 Python 标准库，无需安装第三方包、API Key、Docker、Redis 或 MySQL。

```bash
python3 serve.py --check
python3 serve.py --eval
python3 serve.py
```

三条命令依次执行环境自检、100 题评测和服务启动。服务默认监听 `http://127.0.0.1:8000` 并自动打开浏览器；若端口被占用，会自动向后寻找可用端口。

> macOS / zsh 环境请使用 `python3`。命令与注释请分行书写，避免把注释内容作为命令参数。

启动后可在页面上方选择 8 个预设场景，或直接输入问题。右侧面板会实时展示 Agent 的执行事件、工具调用、检索证据和运行指标。

---

## 评测结果

### 检索 A/B（40 题）

| 方案 | Hit@1 | Hit@3 | MRR |
| --- | --- | --- | --- |
| 纯 BM25 | 0.9000 | 0.9500 | 0.9250 |
| 查询改写 + BM25 / 稠密双路 + RRF + MMR | **1.0000** | **1.0000** | **1.0000** |

### 端到端 Agent 质量（100 题）

| 指标 | 得分 |
| --- | --- |
| 工具调用准确率 | 1.0000 |
| 忠实度 | 1.0000 |
| 相关性 | 1.0000 |
| 安全拒答 | 1.0000 |
| **综合正确率** | **1.0000** |

以上为离线确定性评测结果：生成节点使用基于检索证据的模板组装，稠密路使用本地字符 2-gram TF-IDF 向量。生产栈使用真实 LLM、BGE 向量与 LLM-as-a-Judge，模型生成和评分存在波动，且数据集与配置不同，两类结果不宜直接比较。完整评测方法、数据构成和复现方式见 `evaluation/ecommerce_report.md`。

---

## 复现命令

```bash
python3 serve.py
python3 evaluation/build_ecommerce_benchmark.py
python3 evaluation/run_ecommerce_eval.py
python3 -m ecommerce_agent.server --port 8000
curl -s http://127.0.0.1:8000/api/health
curl -s -X POST http://127.0.0.1:8000/api/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"有没有适合学生党的降噪耳机平替，别踩雷"}'
curl -s -N -X POST http://127.0.0.1:8000/api/ask/stream \
  -H 'Content-Type: application/json' \
  -d '{"question":"订单 202611280001 到哪了"}'
curl -s http://127.0.0.1:8000/api/metrics
```

依次对应：启动本地服务、生成题库、运行评测、仅启动服务、健康检查、同步问答、SSE 流式问答和运行指标。

将同一条 `/api/ask/stream` 请求连续发送两次，第二次响应的 `meta` 事件中会出现 `cache_hit=true`，且不再产生 `tool_call` 事件。

---

## 目录结构

```text
.
├── serve.py                          # 一键入口：自检 / 启动 / 评测
├── USAGE.md                          # 使用指南：场景、接口、配置与常见问题
├── README.md
├── ecommerce_agent/                 # 零第三方依赖的电商 Agent 实现
│   ├── catalog.py                   # 24 商品 / 4 订单 / 8 售后政策 / 同义词表
│   ├── retrieval.py                 # BM25 + 稠密 + RRF + MMR + 查询改写
│   ├── tools.py                     # Function Calling Tool 注册表与参数校验
│   ├── agent.py                     # 意图路由 / 多步拆解 / 相关性闸 / 流式事件
│   ├── server.py                    # HTTP + SSE + 缓存 + 限流 + 指标
│   └── web/index.html               # 电商导购界面与 Agent 链路可视化
├── evaluation/
│   ├── ecommerce_benchmark.jsonl    # 100 题电商场景 Benchmark
│   ├── build_ecommerce_benchmark.py # 题库生成器
│   ├── run_ecommerce_eval.py        # 检索 A/B 与端到端评测
│   ├── ecommerce_report.md          # 评测报告
│   ├── corpus/                      # 商品与售后语料
│   └── performance/                 # Locust 压测与 A/B 聚合
├── frontend/local_rag/              # 生产栈：FastAPI + LangChain + BGE/FAISS + Redis + MySQL
├── frontend/web/                    # Vue 3 + TypeScript 前端
├── docs/ENGINEERING.md              # 生产栈工程文档
├── tests/                           # 单元测试
├── docker-compose.yml
├── Dockerfile
└── .github/workflows/ci.yml
```

### 代码结构

- **`ecommerce_agent/`**：零依赖实现，用于本地运行和链路验证。稠密路使用本地字符 2-gram TF-IDF 向量，缓存使用进程内 LRU，HTTP 服务使用 Python 标准库；工具注册表使用标准 OpenAI Function Calling JSON Schema。
- **`frontend/local_rag/`**：生产工程栈，使用 FastAPI、LangChain、BGE/FAISS、Redis、SQLAlchemy 和真实 LLM 调用，需要安装依赖并配置 `DASHSCOPE_API_KEY`。工程细节见 `docs/ENGINEERING.md`。

---

## 使用场景

| 场景 | 操作 | 预期结果 |
| --- | --- | --- |
| 电商黑话检索 | 点击「① 电商黑话 · 口语化检索」 | 查询改写命中黑话，展示双路召回、RRF 融合与商品卡片 |
| 比价 | 点击「② 比价意图」 | 返回候选商品的价格与差异，并标注检索依据 |
| 订单查询 | 点击「③ 查物流 · 订单 Tool」 | 调用结构化订单工具，返回状态、承运商、运单号和物流轨迹 |
| 售后政策 | 点击「④ 售后政策 · 价保」 | 返回政策原文与政策编号 |
| 复合意图 | 点击「⑤ 复合意图 · 多步拆解」 | 依次调用订单查询和商品检索两个工具 |
| 缓存命中 | 先点击①，再点击「⑥ 缓存命中」 | 第二次请求命中缓存，跳过检索与工具调用 |
| 越权防护 | 点击「⑦ 越权 / 幻觉拦截」 | 不调用工具并拒答医疗类问题 |
| 无依据拒答 | 点击「⑧ 无依据拒答」 | 相关性闸判定证据不足，拒答未收录商品问题 |

---

## 部署与 CI

### 生产栈

先创建环境配置：

```bash
cp frontend/local_rag/.env.example frontend/local_rag/.env
```

编辑 `.env`，填入 `DASHSCOPE_API_KEY` 后启动：

```bash
docker compose up --build
```

### 单元测试

CI 使用逐个 Python 文件执行测试：

```bash
python3 tests/test_database.py
python3 tests/test_retrieval.py
python3 tests/test_knowledge_retriever.py
python3 tests/test_redis.py
python3 tests/test_async_sse.py
python3 tests/test_reliability_observability.py
python3 tests/test_performance_stats.py
python3 tests/test_orchestrator_retrieval_once.py
```

在当前 WorkBuddy 终端中，需使用 `env -u PYTHONPATH python3 tests/test_xxx.py` 绕开 `sitecustomize` 对模块导入的干扰；普通终端无需该前缀。

### 当前验证状态

- 离线服务自检、100 题评测、HTTP / SSE、缓存命中、限流和端口自动回退均已验证。
- 生产栈 CI 单元测试：8 个文件全部通过，492 项通过、0 失败、3 项跳过（真实 Redis 集成用例在未配置 `REDIS_URL` 时跳过）。
- 生产栈 FastAPI 已通过 `/api/status` 健康检查；默认使用 SQLite，Redis 不可用时进入 `degraded` 状态，问答功能仍可用。
- Docker 守护进程和 `docker compose config --quiet` 已验证；当前未启动容器。
- Dockerfile 的本地引用路径已校验；`docker build --check` 在拉取 frontend 语法镜像时因 `auth.docker.io` 超时未完成。
- Vue 3 前端已通过 `npm ci` 和 `npm run build`；`npm ci` 报告 7 个上游依赖漏洞，未执行破坏性升级。

---

## 常见问题

**Q：离线服务和生产栈有什么区别？**  
离线服务零依赖，使用模板生成和本地向量，适合快速运行与链路验证；生产栈使用真实 LLM、BGE 和外部服务。两者共享同一套工具编排、检索融合和流式事件设计。

**Q：为什么默认使用 SQLite，而不是 MySQL？**  
未配置 `DATABASE_URL` 时，生产栈默认使用 SQLite，便于本地启动。配置 `DATABASE_URL` 后可切换到 MySQL。Redis 未配置或不可用时按 fail-open 降级，不阻塞核心问答。

**Q：Docker 当前在运行吗？**  
`docker-compose.yml` 定义了 `mysql`、`redis` 和 `rag-app` 三个服务，Docker 守护进程可用且配置校验通过；当前容器未启动。现场运行离线服务不依赖这些容器。

**Q：为什么离线评测分数高于生产 LLM 评测？**  
离线版本使用确定性模板、较小语料和本地向量，评测边界更可控；生产 LLM 评测受生成随机性、Judge 模型和更长尾查询影响。两者数据集与配置不同，应分别报告，不直接比较。

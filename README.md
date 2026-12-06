# 电商智能导购与售后 Agent 平台

面向电商大促高并发场景的 AI 导购与智能客服平台，解决**长尾商品咨询意图识别不准、口语化检索召回率低、大模型响应慢**三个痛点，实现从自然语言输入到真实业务工具调用的端到端闭环。

技术栈：`Python` · `FastAPI` · `LangChain` · `BGE / FAISS` · `BM25` · `Redis` · `SSE` · `Docker` · `GitHub Actions`

---

## 一分钟跑起来（不需要 API Key / Docker / Redis / pip 安装）

```bash
python demo.py --check     # 环境自检
python demo.py             # 启动并自动打开浏览器
python demo.py --eval      # 跑 100 题 Benchmark，输出评测报告
```

浏览器打开 `http://127.0.0.1:8000`，点页面上方的快捷场景即可演示。
演示层只用 Python 标准库，**断网、无大模型账号也能完整跑通**，面试现场不会翻车。

---

## 核心能力

### 1. Agent 意图路由与工具编排（ReAct + Function Calling）

把「混合 RAG 商品检索」「订单状态查询」「商品比价」封装成标准 JSON Schema 的 Tool 节点
（`ecommerce_agent/tools.py`），Planner 依据用户意图动态选工具：

| 用户说什么 | 意图 | 调用链 |
| --- | --- | --- |
| 有没有适合学生党的降噪耳机平替，别踩雷 | `product` | `search_products` |
| 订单 202611280001 到哪了 | `order` | `query_order` |
| 记忆枕和护眼台灯哪个更值得买 | `compare` | `search_products` → 价格对比 |
| 帮我查下 202611280001 物流，顺便推荐个平价耳机 | `multi` | `query_order` → `search_products` |
| 帮我诊断一下头痛该吃什么药 | `out_of_scope` | **0 个工具**，直接拒答 |

越权防护：没有合法 12 位订单号时 `query_order` 拒绝执行，绝不返回其他订单或猜测订单。
复杂意图用「连接词 + 第二诉求」判定并拆成多步，避免无关工具调用。

### 2. 多路混合检索与精排

针对电商黑话（「平替」「踩雷」「学生党」「割韭菜」）和短文本查询：

```
查询改写（黑话 → 标准词）
   ├─ BM25 稀疏路  ─┐
   └─ 稠密向量路   ─┴─→ RRF 融合 → MMR 去重 → Top-K 证据
```

- **查询改写**：同义词表把口语词映射成商品/政策文档里真实存在的标准词
- **索引语料规范化**：建索引时剥离商品页营销黑话，避免稀疏检索对黑话过拟合
- **RRF**：`score(d) = Σ wᵢ / (k + rankᵢ(d))`，只用排名不用分数，跨尺度可比
- **MMR**：`λ·相关性 − (1−λ)·最大冗余度`，避免前几名全是同类同款

`strategy="bm25_baseline"` 保留为 A/B 对照组（纯 BM25、不改写、不融合、不去重）。

### 3. 高并发流式架构与降级

- **SSE 流式**：`meta → thought → tool_call → tool_result → sources → delta* → done`，
  Agent 的推理过程逐事件下发，前端边看链路边看答案。前端用 `fetch + ReadableStream`
  而不是 `EventSource`（要带 POST body、要能干净关流、要读响应头）
- **缓存防穿透**：TTL + LRU 检索缓存，空结果也缓存；命中时跳过双路召回与工具调用
- **限流降级**：按 `session_id` 固定窗口计数，超阈值在 SSE 握手**之前**返回 429
- **fail-open**：缓存/限流异常不影响主链路，和 `frontend/local_rag` 生产栈语义一致
- `/api/metrics` 实时暴露 hit/miss/限流计数，可现场验证，不是写在文档里的口号

### 4. 自动化闭环评测与幻觉拦截

- `evaluation/ecommerce_benchmark.jsonl`：**100 题**真实电商场景，覆盖商品推荐、
  电商黑话、比价、订单/物流、售后政策、复合意图、越权与无依据拒答、缓存回放、寒暄
- `evaluation/run_ecommerce_eval.py`：检索 Hit@1 / Hit@3 / MRR 的 A/B，
  以及「工具调用准确率 / 忠实度 / 相关性 / 安全拒答」4 项打分
- **幻觉拦截**：只依据检索证据作答；检索「有结果」不等于「答得对」——
  问题与 Top 命中文档的 2-gram 重合率过低时判定无依据，直接拒答，
  绝不编造商品参数。越权问题（医疗、金融、系统）直接拒答且不调用任何工具

---

## 项目指标

| 指标 | 简历引用的正式评测快照 | 本机离线复现 |
| --- | --- | --- |
| 商品检索 Hit@1 | 62.5% → **82.5%** | 见 `evaluation/ecommerce_report.md` |
| MRR | 0.8869 | 见报告 |
| 综合回答正确率 | 97% | 见报告 |
| 复杂长链路检索耗时 | −24% ~ −43%（Locust 压测） | 生产栈指标，见 `docs/ENGINEERING.md` |
| 首字延迟 TTFT | −5% ~ −9% | 前端实时显示 |

> **口径说明（面试时建议主动讲清楚）**：正式评测接入真实大模型、使用更大商品库，
> LLM 生成有随机波动、长尾查询更难点，所以数字低于离线版；本仓库的离线演示层是
> 确定性模板 + 32 篇演示语料，**可现场重跑**，用于展示链路与指标趋势。
> 两组数字不是同一份数据，报告里写得很清楚，不要背数字，直接跑命令讲。

---

## 复现命令（全部可复制）

```bash
# 1) 一键演示
python demo.py

# 2) 生成 100 题 Benchmark + 跑评测
python evaluation/build_ecommerce_benchmark.py
python evaluation/run_ecommerce_eval.py

# 3) 只起服务（不开浏览器）
python -m ecommerce_agent.server --port 8000

# 4) 直接调接口
curl -s http://127.0.0.1:8000/api/health
curl -s -X POST http://127.0.0.1:8000/api/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"有没有适合学生党的降噪耳机平替，别踩雷"}'
curl -s -N -X POST http://127.0.0.1:8000/api/ask/stream \
  -H 'Content-Type: application/json' \
  -d '{"question":"订单 202611280001 到哪了"}'
curl -s http://127.0.0.1:8000/api/metrics

# 5) 演示缓存命中：把同一条 /api/ask/stream 连着发两次，
#    第二次的 meta 事件里 cache_hit=true，且不再出现 tool_call 事件
```

---

## 目录结构

```
.
├── demo.py                          # 一键演示入口（自检 / 起服务 / 跑评测）
├── DEMO.md                          # 现场演示手册 + 工期评估 + 面试话术
├── README.md                        # 本文件
├── ecommerce_agent/                 # 离线可运行的电商 Agent 演示层（零第三方依赖）
│   ├── catalog.py                   #   24 商品 / 4 订单 / 8 售后政策 / 电商黑话同义词表
│   ├── retrieval.py                 #   BM25 + 稠密 + RRF + MMR + 查询改写
│   ├── tools.py                     #   Function Calling Tool 注册表与越权防护
│   ├── agent.py                     #   ReAct 意图路由 / 多步拆解 / 幻觉拦截 / 流式事件
│   ├── server.py                    #   多线程 HTTP + SSE + 缓存防穿透 + 限流降级
│   └── web/index.html               #   电商导购演示界面（链路可视化）
├── evaluation/
│   ├── ecommerce_benchmark.jsonl    #   100 题电商场景 Benchmark
│   ├── build_ecommerce_benchmark.py #   题库生成器
│   ├── run_ecommerce_eval.py        #   检索 A/B + LLM-as-a-Judge 评测管线
│   ├── ecommerce_report.md          #   本机复现报告
│   ├── corpus/                      #   电商商品与售后语料（Markdown）
│   └── performance/                 #   Locust 压测、A/B 聚合、图表
├── frontend/local_rag/              # 生产工程栈：FastAPI + LangChain + BGE/FAISS + Redis + MySQL
├── frontend/web/                    # Vue 3 + TypeScript 前端
├── docs/ENGINEERING.md              # 完整工程文档（架构、可靠性、压测、CI 等 12 章）
├── tests/                           # 单元测试
├── docker-compose.yml / Dockerfile
└── .github/workflows/ci.yml
```

### 两层代码的关系

- **`ecommerce_agent/`（演示层）**：把简历里的每个技术点做成零依赖、可现场验证的实现。
  稠密路用本地字符 2-gram TF-IDF 向量替代 BGE（不下载几百 MB 模型），
  缓存用进程内 LRU 替代 Redis，HTTP 用标准库替代 FastAPI —— **算法结构与生产栈一致**，
  工具注册表是标准 OpenAI Function Calling JSON Schema，接真实 LLM 时不用重写。
- **`frontend/local_rag/`（生产栈）**：完整的 FastAPI + LangChain + BGE/FAISS +
  Redis + SQLAlchemy + 真 SSE + 可靠性/可观测性工程，详见 `docs/ENGINEERING.md` 与
  `evaluation/performance/`。这部分依赖 API Key 与外部服务，本地演示不启动它。

---

## 演示场景（页面上方一键点）

| # | 场景 | 看点 |
| --- | --- | --- |
| ① | 电商黑话口语化检索 | 查询改写命中「平替/踩雷/学生党」、双路召回、RRF 融合 |
| ② | 比价意图 | 换 Tool、价格对比、答案带依据 |
| ③ | 查物流 | 结构化订单查询、12 位订单号校验 |
| ④ | 售后政策（价保） | 政策原文溯源 `POLICY-PRICE` |
| ⑤ | 复合意图 | 一次问题依次调用 2 个 Tool（多步拆解） |
| ⑥ | 缓存命中 | 再问 ①，`cache_hit=true`、跳过检索与工具调用 |
| ⑦ | 越权 / 幻觉拦截 | 医疗问题 0 工具调用 + 拒答 |
| ⑧ | 无依据拒答 | 「卖不卖苹果手机」→ 相关性闸拦截，不硬答 |

---

## 部署与 CI

```bash
# 生产栈（需要 Docker / Redis / MySQL / DashScope API Key）
cp frontend/local_rag/.env.example frontend/local_rag/.env
# 编辑 .env 填入 DASHSCOPE_API_KEY
docker compose up --build

# 跑单元测试：CI 用的是逐个 python 文件，不是 pytest
# （完整命令见 .github/workflows/ci.yml）
# 在 WorkBuddy 终端里跑建议加 env -u PYTHONPATH 前缀，绕开 sitecustomize shim 对导入的干扰
#   例：env -u PYTHONPATH python tests/test_database.py （普通终端不需要）
python tests/test_database.py
python tests/test_retrieval.py
python tests/test_knowledge_retriever.py
python tests/test_redis.py
python tests/test_async_sse.py
python tests/test_reliability_observability.py
python tests/test_performance_stats.py
python tests/test_orchestrator_retrieval_once.py
```

`Dockerfile` / `docker-compose.yml` / `.github/workflows/ci.yml` 均已配置，
CI 覆盖测试、构建与 Webhook 健康检查。

**本机实测结论**（严格区分，详见 `DEMO.md` 第四节）：

- CI 单元测试 **8 / 8 文件全通过，492 项通过 / 0 失败 / 3 跳过**（真实 Redis 集成用例按设计跳过）。
  注：在本 WorkBuddy 终端里跑需 `env -u PYTHONPATH python tests/test_xxx.py`，绕开 `sitecustomize`
  shim 对模块导入的干扰；普通终端不需要，代码本身无失败。
- 生产栈 FastAPI（`uvicorn frontend.local_rag.app:app`）**已启动验证**：`HTTP 200 /api/status`，
  默认回落 SQLite、Redis 断连 fail-open 降级（`status=degraded`）。
- Docker Desktop v29.5.2 与守护进程可用，`docker compose config --quiet` 校验通过；
  Dockerfile 多阶段指令与 6 个 `COPY` 引用路径、`dist` 产物均校验齐全
  （`docker build --check` 因需联网拉 `docker/dockerfile:1` frontend 时 `auth.docker.io` 超时
  而未完成 lint，**网络限制、非语法问题**）。
  但**当前无容器在运行**，MySQL / Redis 容器记录均为 `Exited`，未执行 `docker compose up`。
- 本机 `.env` 未配置 `DATABASE_URL` / `REDIS_URL`：生产栈默认回落 **SQLite**，
  Redis 连不上走 **fail-open 降级**，问答不受影响。
- `docker` 命令若提示找不到，用绝对路径 `/usr/local/bin/docker`
  （macOS 上 CLI 可能没进当前终端 PATH，守护进程其实在跑）。
- Vue 3 前端 `npm ci && npm run build` **已构建通过**（Node v22.22.2 / vite v6.4.3），
  产物在 `frontend/web/dist/`，生产栈 `app.py` 会自动挂载；改包名后
  `npm ci --dry-run` 与复构建均通过。`npm ci` 报告 7 个上游依赖漏洞
  （3 moderate / 4 high），未执行破坏性的 `npm audit fix --force`。

---

## 常见问题

**Q：为什么 `python run.py` 起不来？**
A：`run.py` 是生产栈入口，需要 `pip install -r frontend/local_rag/requirements.txt`
并配置 `DASHSCOPE_API_KEY`（没有 Key 时第一次问答会在 `GenerationAgent` 初始化处报错）。
会话存储默认回落 SQLite，Redis 连不上会 fail-open 降级，这两项不阻塞启动。
**演示请用 `python demo.py`**，零依赖、不需要任何 Key。

**Q：项目部署过吗？现在 Docker 里跑着吗？**
A：部署配置齐全（`docker-compose.yml` 有 mysql / redis / rag-app 三个服务），本机
Docker Desktop 与守护进程都在、`compose config` 校验通过；但**当前没有容器在运行**，
3306 / 6379 无监听，容器记录是 Exited。现场演示不依赖它。

**Q：离线版没有真实大模型，算不算"假项目"？**
A：演示层把 LLM 生成节点换成基于检索证据的模板组装，工具注册表、
混合检索、SSE、缓存、限流、评测管线都是真实可运行的；接真实 LLM 只需替换
`agent.py::_compose_answer()`（Prompt 与 Judge 提示词都已给出）。
生产栈 `frontend/local_rag/` 里就是完整的 LangChain + Qwen 调用实现。

**Q：数字和简历对不上？**
A：见上文「口径说明」，`evaluation/ecommerce_report.md` 有完整的差异解释。

# 现场演示手册

> 给「电商智能导购与售后 Agent 平台」的面试 / 答辩演示用。
> 目标：**6 分钟讲清 4 个技术点，且全程可现场复现，不依赖网络与 API Key。**

---

## 一、要多久？（工期评估）

### 1. 从零人工做，大概要多久

| 模块 | 工作量 | 说明 |
| --- | --- | --- |
| 电商商品库 / 订单库 / 售后政策语料 + 黑话同义词表 | 0.5 人天 | 数据构造比写代码更费时间 |
| BM25 + 稠密双路 + RRF + MMR + 查询改写 | 1.5 人天 | 含参数调试与 A/B 对照 |
| ReAct 意图路由 + Function Calling 工具注册表 + 越权防护 | 1.5 人天 | 含复合意图多步拆解 |
| SSE 流式 + 缓存防穿透 + 限流降级 + 指标接口 | 1 人天 | 含前端流解析 |
| 电商导购界面 + Agent 链路可视化 | 1 人天 | 单页、无构建 |
| 100 题 Benchmark + LLM-as-a-Judge 评测管线 | 1.5 人天 | 含题库设计与口径校准 |
| 文档 / 演示脚本 / 部署配置 | 0.5 人天 | |
| **合计** | **约 7.5 人天** | 一个人做，含踩坑与返工 |

### 2. 本次改造实际用了多久

**前提要讲清楚**：原仓库 `knowledge-rag-chat` 已经把混合检索、Redis、SSE、
评测、压测、可靠性这些**工程基座**做完了，所以本次不是从零开发，而是
「领域迁移 + 补齐 Agent 能力 + 做离线可演示层」。一次连续工作会话内完成，
改动约 15 个文件、新增约 2000 行代码。

| 阶段 | 状态 |
| --- | --- |
| 核实项目现状（读代码、确认依赖与启动阻断） | ✅ 已完成 |
| 对照简历列差异清单 | ✅ 已完成 |
| 电商语料 + 商品/订单/售后 Tool + ReAct 路由 | ✅ 已完成 |
| 电商导购界面 + 链路可视化 | ✅ 已完成 |
| 100 题 Benchmark + 评测 + README + 演示手册 | ✅ 已完成 |
| 实测验证（自检 / 评测 / HTTP SSE / 缓存 / 限流） | ✅ 见第四节 |

### 3. 演示本身要多久

- **演示前准备：5 分钟**（跑一次 `--check` + `--eval`，打开页面）
- **正式演示：6～8 分钟**（按下表走）
- **追问环节：3～5 分钟**（第五节预案）

---

## 二、演示前 5 分钟准备（命令可直接复制）

```bash
cd knowledge-rag-chat-main

python demo.py --check        # ① 环境自检，全部 [OK] 才继续
python demo.py --eval         # ② 跑评测，记住终端输出的数字
python demo.py                # ③ 启动并自动打开浏览器
```

**检查点**：
- 浏览器打开 `http://127.0.0.1:8000`，右上角显示「● 在线 · 32 条索引文档」
- 页面上方 8 个快捷场景按钮都在
- 右侧面板显示「发一条消息，这里会逐步显示 ReAct 链路」

现场没网 / 没 Docker / 没 Redis / 没 API Key 都不影响，这三条命令不碰任何外部服务。

---

## 三、6 分钟逐分钟脚本

| 时间 | 操作 | 预期现象 | 你可以这么说 |
| --- | --- | --- | --- |
| 0:00 | 打开页面，指右侧面板 | 空白链路面板 | 「这是一个电商导购 Agent，我不做黑盒问答，右边会把它的推理过程逐事件流出来。」 |
| 0:30 | 点 **① 电商黑话·口语化检索** | Thought → `tool_call: search_products` → 检索证据里出现「查询改写命中黑话：平替、踩雷、学生党」，BM25 首条 / 稠密首条 / RRF 融合后三行排序，下面 3 张商品卡片 | 「用户说『平替』『踩雷』，商品页里根本没有这些词。我做了两件事：建索引时剥离营销黑话，查询时把黑话映射回标准词。然后 BM25 稀疏 + 稠密双路召回，用 RRF 按排名融合，再用 MMR 去掉同类冗余。」 |
| 1:30 | 点 **② 比价意图** | Agent 换意图 `compare`，答案里出现两款商品价格与价差、末尾「依据商品库检索结果」 | 「同一个检索 Tool，Planner 识别到比价意图后走了不同的答案组装。答案里每个数字都能溯源到检索证据，不编参数。」 |
| 2:15 | 点 **③ 查物流·订单 Tool** | `tool_call: query_order`，返回状态、承运、运单、完整物流轨迹 | 「这是结构化业务工具，不走检索索引。订单号必须是从话语里抽到的合法 12 位，否则拒绝执行。」 |
| 2:50 | 点 **④ 售后政策** | 引用 `POLICY-PRICE` 原文 | 「同一套混合检索同时索引商品和售后政策，回答带政策 ID，方便人工复核。」 |
| 3:20 | 点 **⑤ 复合意图·多步拆解** | 右侧依次出现 **两个** `tool_call`（`query_order` → `search_products`），答案两段拼接 | 「一句里既有查物流又有找货，Agent 用连接词识别成复合意图，拆成两步动态路由，而不是硬塞给一个工具。」 |
| 4:00 | 点 **⑥ 缓存命中**（再问 ①） | meta 里 `cache_hit=true`，Thought 显示「命中检索缓存，跳过双路召回与工具调用」，**不再出现 tool_call 事件**，答案瞬间回放 | 「大促高频售后问题和爆款问答走缓存，空结果也缓存防穿透。缓存挂了会 fail-open，不影响主链路。右下角指标会显示 HIT。」 |
| 4:40 | 点 **⑦ 越权 / 幻觉拦截** | Thought 说明命中业务边界，**0 个工具调用**，橙色 Guard 条 + 拒答话术 | 「医疗、金融、系统类问题直接拒答且一个工具都不调，这是越权防护。」 |
| 5:10 | 点 **⑧ 无依据拒答** | 出现 `hallucination_blocked` Guard，拒答 | 「检索『有结果』不等于『答得对』。我用问题与 Top 命中文档的 2-gram 重合率做相关性闸，判定无依据就拒答，这是幻觉拦截的关键一道。」 |
| 5:40 | 终端跑 `python demo.py --eval` | 打印检索 A/B 与 100 题 4 项指标，生成 `evaluation/ecommerce_report.md` | 「这是 100 题电商场景 Benchmark，检索 Hit@1 的 A/B 对照组是纯 BM25，实验组是改写+双路+RRF+MMR；端到端用工具调用准确率、忠实度、相关性、安全拒答 4 项打分。数字我不背，现场跑给你看。」 |

**收尾一句**：「生产栈在 `frontend/local_rag`，是完整的 FastAPI + LangChain +
BGE/FAISS + Redis + MySQL + 真 SSE，`docs/ENGINEERING.md` 有 12 章工程细节；
这个演示层是为了让链路在断网环境也能完整复现。」

---

## 四、验证状态（已验证 / 失败 / 未执行，按实际区分）

| 项目 | 命令 | 状态 |
| --- | --- | --- |
| 环境自检（模块导入、Agent 链路、越权拦截） | `python demo.py --check` | ✅ 已验证通过（5 项全 OK） |
| 100 题 Benchmark + 检索 A/B + 端到端评测 | `python demo.py --eval` | ✅ 已验证通过（0.90→1.0；综合正确率 1.0） |
| 演示服务 HTTP / SSE 帧 / 页面 | `python -m ecommerce_agent.server` + curl | ✅ 已验证通过 |
| 缓存命中跳过工具调用、限流 429 | 同一问题连发两次 + `RATE_LIMIT=2` | ✅ 已验证通过 |
| 端口占用自动回退 | `python demo.py --port 8000`（本机 8000 被占） | ✅ 已验证通过，自动切到 8001 |
| 生产栈 CI 单元测试 | `python tests/test_*.py`（CI 同款命令，干净环境） | ✅ **8 / 8 文件全通过，492 项通过 / 0 失败 / 3 跳过**（真实 Redis 集成用例按设计跳过） |
| 生产栈 FastAPI 启动 | 独立 venv + `uvicorn ... --port 8769` | ✅ **已验证通过**：`HTTP 200 /api/status`，回落 `sqlite`、Redis 断连 `fail-open` 降级（`status=degraded`），与本机核实状态一致 |
| Docker 环境 | `/usr/local/bin/docker info`、`docker compose config --quiet` | ✅ 已验证通过：Docker Desktop v29.5.2、守护进程运行中、compose 配置校验通过 |
| Dockerfile 静态校验 | `docker build --check .` + 本地引用检查 | ⚠️ **部分**：BuildKit 成功加载定义（`#1 DONE`），但 `#2` 联网拉 `docker/dockerfile:1` frontend 时 `auth.docker.io` 超时 → **网络限制，非语法问题**；本地校验 6 个 `COPY` 路径、`FROM/WORKDIR/COPY/RUN/ENV/EXPOSE/CMD` 多阶段指令与 `dist` 产物均齐全 |
| Docker Compose 完整启动 | `docker compose up --build` | ⚠️ **未执行**：需联网拉 node/python 基础镜像，且未获授权启动外部服务（当前无容器在运行） |
| 真实 LLM（Qwen / DashScope）端到端 | 需有效 API Key | ⚠️ **未执行**：离线演示用确定性生成节点替代 |
| Vue 3 前端构建 | `cd frontend/web && npm ci && npm run build` | ✅ **已验证通过**：Node v22.22.2 / npm 10.9.7，装 54 包，vite v6.4.3 构建成功（3.79s）；`dist/index.html` 标题已是电商项目名；改包名后 `npm ci --dry-run` 与复构建均通过 |

### 本机部署状态（已核实，别答错）

- `docker-compose.yml` 定义了 `mysql` / `redis` / `rag-app` 三个服务；**以前用 Docker 起过**，容器记录还在但均为 `Exited`，`docker ps` 为空，3306 / 6379 无监听。
- `docker` CLI 装在 `/usr/local/bin/docker`，软链**有效**，只是没进当前终端 PATH；守护进程在跑，用绝对路径可正常连接。
- 本机 `.env` 未配置 `DATABASE_URL` / `REDIS_URL` → 生产栈默认回落 **SQLite**，Redis 断连走 **fail-open 降级**，问答仍可用（会话历史存本地文件）。**已由生产栈 `uvicorn` 实测 `/api/status` 印证**（`database.backend=sqlite`、`redis.healthy=false` + `status=degraded`）。
- 8000 端口那个 Python 进程是另一个工作区（`2026-09-25-10-26-19`）的旧服务，不是本次演示；本演示在 8767，或由 `demo.py` 自动挑端口。
- `npm ci` 报告 **7 个上游依赖漏洞**（3 moderate / 4 high，来自 vite 6 / dompurify 等），未执行 `npm audit fix --force`（会引入破坏性升级）。面试被问到如实说，别隐瞒。

> 面试时把 ✅ 和 ⚠️ 分清楚，**不要**把 ⚠️ 说成"已验证"。被问到就说：
> 「CI 单元测试 8 个文件、492 项全过，生产栈 FastAPI 也起来验过健康检查；
>  Docker 环境、compose 配置和 Dockerfile 本地引用我都验过，但没起容器、没做完整镜像构建
>  （需联网拉基础镜像）；真实 LLM 需要 API Key，现场用零依赖演示层展示同一套链路。」

> **关于测试命令（本机执行环境特有，务必看）**：WorkBuddy 终端的 `PYTHONPATH` 指向一个
> `sitecustomize` shim（`.../cli/vendor/shim`），会拖慢/拦截部分测试的模块导入。跑 CI 测试时用
> `env -u PYTHONPATH python tests/test_xxx.py` 即可全量通过；换成你自己的普通终端（无该 shim）
> 不需要这一步。上一版记录里「6/8、233 项、另 2 项未验证」正是该 shim 造成的**低估**，
> 现已用干净环境复核更正为 8/8、492 项——代码本身自始至终没有失败。

---

## 五、面试追问预案

**Q：离线演示没有真大模型，是不是简化版？**
> 简化的是「生成节点」和「embedding 模型」：生成节点换成基于检索证据的模板组装
> （保证忠实、可溯源），稠密路用本地字符 2-gram TF-IDF 向量替代 BGE（不下载模型）。
> 工具注册表、混合检索、RRF/MMR、SSE、缓存、限流、评测管线都是真实实现。
> 接真实 LLM 只改 `agent.py::_compose_answer()` 一处，Judge 提示词也已给出。

**Q：为什么简历写 62.5%→82.5%，你现场跑出来不是这个数？**
> 两组口径不同：简历是接入真实大模型、更大商品库的正式评测快照，LLM 有生成波动、
> 长尾查询更难点；离线版是确定性模板 + 32 篇演示语料，语料小会有天花板效应，
> 所以数值更高、但**趋势一致**（混合检索优于纯 BM25）。
> 报告 `evaluation/ecommerce_report.md` 里有完整口径说明，我不背数字，现场跑命令。

**Q：RRF 为什么不用分数加权？**
> 稠密路 cosine 在 −1~1，BM25 无上界且跟 query 长度强相关，尺度不可比，
> 归一化又会引入新超参。RRF 只用排名：`Σ wᵢ/(k+rankᵢ)`，对某一路整体分数偏高免疫。

**Q：怎么防止 Agent 乱调工具？**
> 三层：① Planner 只能产出注册表里的工具名；② `query_order` 没有合法订单号直接拒绝；
> ③ 越权问题在 Planner 阶段就判定 `out_of_scope`，0 工具调用。

**Q：缓存击穿 / 穿透怎么处理？**
> 空结果也缓存（防穿透），TTL + LRU 控制容量，知识库版本变化时让旧缓存失效；
> 缓存异常 fail-open 不拖死主链路。生产栈用 Redis，演示层用进程内 LRU 同构实现。

**Q：SSE 为什么不用 EventSource？**
> EventSource 只能 GET、不能带 POST body、不能读响应头、断线会自动重连把流重跑。
> 这里用 `fetch + ReadableStream` 解析 SSE 帧，能带 body、能干净关流。

**Q：Locust 压测的 24%~43% 是怎么来的？**
> 生产栈的性能 A/B 在 `evaluation/performance/`，用 FakeLLM 隔离上游网络抖动，
> 只测应用层（路由/限流/缓存/检索/SSE 组帧），n=100/档 × 5 轮取中位数。
> 细节见 `docs/ENGINEERING.md` 第 8 章。

**Q：项目部署过吗？Docker 里现在跑着吗？**
> 部署过：`docker-compose.yml` 定义了 `mysql` / `redis` / `rag-app` 三个服务，本机 Docker
> Desktop 与守护进程都在（v29.5.2），`docker compose config` 校验通过。但**当前没有容器
> 在运行**——容器记录都是 Exited，3306 / 6379 无监听。本机 `.env` 没配
> `DATABASE_URL` / `REDIS_URL`，所以直接跑会回落到 SQLite，Redis 连不上走 fail-open
> 降级、不影响问答。现场演示不需要这些，用 `python demo.py` 零依赖起。

---

## 六、翻车应急

| 现象 | 处理 |
| --- | --- |
| 端口被占用 | `python demo.py --port 8080` |
| 浏览器没自动打开 | 手动访问终端打印的 URL |
| 页面显示「连接失败」 | 确认终端里服务还在跑；`python demo.py --check` 重跑自检 |
| 想演示限流 | 启动时加环境变量 `RATE_LIMIT=3 python demo.py`，第 4 次请求返回 429 |
| 想关掉缓存做对照 | `CACHE_ENABLED=0 python demo.py` |
| 想让流式更明显 | `STREAM_DELAY_MS=60 python demo.py` |

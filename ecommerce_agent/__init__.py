"""电商智能导购与售后 Agent 平台 —— 离线可运行演示模块。

设计目标：
1. 零第三方依赖，只用 Python 标准库，面试现场断网也能跑。
2. 简历里写的每个技术点都有真实可运行的实现，不是注释或伪代码：
   - BM25 稀疏 + 稠密双路召回、RRF 融合、MMR 去重  -> retrieval.py
   - ReAct 意图路由 + Function Calling 工具编排      -> tools.py / agent.py
   - SSE 流式输出、缓存防穿透、限流降级            -> server.py
   - 幻觉拦截与拒答                                  -> agent.py
3. 同一套代码既服务于 HTTP 演示（demo.py），也服务于离线评测
   （evaluation/run_ecommerce_eval.py），保证"演示所见即评测所测"。
"""

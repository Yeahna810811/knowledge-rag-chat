# Agent 工具注册表与意图路由

Agent 基于 ReAct 架构，把业务能力封装为 Function Calling 工具节点：
search_products（混合检索商品与售后政策）、query_order（订单状态查询）、
compare_products（两商品比价）。

意图分为导购、比价、订单、售后政策、复合意图、越权、寒暄。
复合意图通过连接词加第二诉求识别，一次问题可依次调用两个工具。
越权问题在规划阶段直接拒答，不调用任何工具；订单查询缺少合法订单号时拒绝执行。

推理过程以 SSE 事件逐帧下发：meta、thought、tool_call、tool_result、
sources、guard、delta、done。前端用 fetch 与 ReadableStream 解析，
可实时展示 Thought 与工具调用链。

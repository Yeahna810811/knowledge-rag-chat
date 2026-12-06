"""一键演示入口：零第三方依赖，断网也能跑。

    python demo.py                 # 启动 + 自动打开浏览器
    python demo.py --port 8080     # 换端口
    python demo.py --no-browser    # 只起服务，不打开浏览器
    python demo.py --eval          # 不启动服务，只跑 100 题评测
    python demo.py --check         # 只做自检，不启动

现场演示前建议先跑 `python demo.py --check`，确认环境没问题。
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# 日志重定向到文件 / 非 tty 时 Python 默认块缓冲，启动 URL 会一直憋在缓冲区里。
# 演示脚本必须让用户立刻看到访问地址，所以强制行缓冲。
try:
    sys.stdout.reconfigure(line_buffering=True)
except (AttributeError, ValueError):
    pass

PY = sys.executable


def check() -> bool:
    print("=== 环境自检 ===")
    print(f"Python: {sys.version.split()[0]}  ({PY})")
    ok = sys.version_info >= (3, 9)
    print(f"  [{'OK' if ok else 'FAIL'}] Python >= 3.9")
    try:
        from ecommerce_agent.agent import get_agent
        from ecommerce_agent.server import serve
        agent = get_agent()
        print(f"  [OK] 索引文档 {agent.retriever.size} 条（24 商品 + 8 售后政策）")
        r = agent.run("有没有适合学生党的降噪耳机平替，别踩雷")
        print(f"  [OK] Agent 链路：intent={r['intent']} tools={r['tools_used']} "
              f"改写={r['rewrite_hits']}")
        assert r["intent"] == "product" and "search_products" in r["tools_used"]
        r2 = agent.run("帮我诊断一下头痛该吃什么药")
        print(f"  [OK] 越权拦截：intent={r2['intent']} tools={r2['tools_used']}")
        assert r2["tools_used"] == []
    except Exception as exc:  # noqa: BLE001
        print(f"  [FAIL] 模块自检失败：{exc}")
        return False
    print("  [OK] 不需要 API Key / Docker / Redis / 任何 pip 包")
    return ok


def run_eval() -> bool:
    print("=== 跑 100 题电商场景 Benchmark ===")
    cmds = [
        [PY, str(ROOT / "evaluation" / "build_ecommerce_benchmark.py")],
        [PY, str(ROOT / "evaluation" / "run_ecommerce_eval.py")],
    ]
    for cmd in cmds:
        proc = subprocess.run(cmd, cwd=str(ROOT))
        if proc.returncode != 0:
            print(f"[FAIL] 命令失败：{' '.join(cmd)}")
            return False
    print("\n报告：evaluation/ecommerce_report.md")
    return True


DEMO_SCRIPT = """
==========================================================
 电商智能导购与售后 Agent 平台 · 现场演示脚本（约 6 分钟）
==========================================================
 1  点「① 电商黑话·口语化检索」→ 右侧看 Thought / 双路召回 /
    查询改写命中「平替、踩雷、学生党」/ RRF 融合 / 商品卡片
 2  点「② 比价意图」→ 看 Agent 换 Tool、答案带价格对比与依据
 3  点「③ 查物流·订单 Tool」→ 看结构化订单查询、越权防护
 4  点「④ 售后政策」→ 看政策原文溯源（POLICY-PRICE 等）
 5  点「⑤ 复合意图·多步拆解」→ 一次问题依次调用 2 个 Tool
 6  点「⑥ 缓存命中」→ 再问 ①，看 Thought 直接回放、跳过检索
 7  点「⑦ 越权/幻觉拦截」→ 看 0 工具调用 + 拒答
 8  终端另开窗口跑：python demo.py --eval  → 展示 100 题评测数字

 详细话术与追问预案见 DEMO.md
==========================================================
"""


def main():
    ap = argparse.ArgumentParser(description="电商导购 Agent 一键演示")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--eval", action="store_true", help="只跑评测，不启动服务")
    ap.add_argument("--check", action="store_true", help="只做自检")
    args = ap.parse_args()

    if args.check:
        return 0 if check() else 1
    if args.eval:
        return 0 if run_eval() else 1
    if not check():
        print("自检未通过，已中止。")
        return 1

    from ecommerce_agent.server import serve

    # 现场演示最怕端口被占：自动向后找可用端口，不让启动直接崩掉。
    srv, port = None, None
    for candidate in range(args.port, args.port + 20):
        try:
            srv = serve(args.host, candidate)
            port = candidate
            break
        except OSError:
            continue
    if srv is None:
        print(f"[FAIL] {args.port} ~ {args.port + 19} 端口都被占用，请用 --port 指定其它端口")
        return 1
    if port != args.port:
        print(f"提示：端口 {args.port} 已被占用，已自动改用 {port}")
    url = f"http://{args.host}:{port}"
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    print(f"\n服务已启动：{url}")
    print(DEMO_SCRIPT)

    if not args.no_browser:
        threading.Thread(
            target=lambda: (time.sleep(0.8), webbrowser.open(url)), daemon=True
        ).start()

    try:
        while thread.is_alive():
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n正在停止…")
    finally:
        srv.shutdown()
        print("已停止。")
    return 0


if __name__ == "__main__":
    sys.exit(main())

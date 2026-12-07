"""本地服务入口：零第三方依赖，断网也能跑。

常用命令：

    python3 serve.py
    python3 serve.py --port 8080
    python3 serve.py --no-browser
    python3 serve.py --eval
    python3 serve.py --check

默认启动并打开浏览器；--port 指定端口；--no-browser 不打开浏览器；
--eval 只运行评测；--check 只执行环境自检。macOS / zsh 请使用 python3。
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
# 使用流程必须让用户立刻看到访问地址，所以强制行缓冲。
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


USAGE_TEXT = """
==========================================================
 电商智能导购与售后 Agent 平台
==========================================================
 服务启动后，可在页面输入问题，或使用预设场景按钮。
 示例问题：
   有没有适合学生党的降噪耳机平替，别踩雷
   订单 202611280001 到哪了
   签收后降价了能退差价吗

 运行评测：python3 serve.py --eval
 完整使用说明：USAGE.md
==========================================================
"""


def main():
    ap = argparse.ArgumentParser(description="电商导购 Agent 本地服务")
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

    # 端口被占用时自动向后查找可用端口，避免启动失败。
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
    print(USAGE_TEXT)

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

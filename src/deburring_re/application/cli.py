"""独立分析入口，命令只选择工序/配置/结果目录，不执行设备动作。"""

from __future__ import annotations

import argparse
import json
import os
import signal
from pathlib import Path
import sys

from deburring_re.configuration import AnalysisError, ROOT, load_settings
from deburring_re.infrastructure.io import plain


def interrupt_analysis(signum: int, frame: object) -> None:
    """将终止信号转成可落盘的中断；强制终止由下次恢复处理。"""
    raise KeyboardInterrupt


def main() -> int:
    """提供运行前检查、建图、分析/恢复和离线报告命令。"""
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
    parser = argparse.ArgumentParser(
        description="JAKA A12泡沫修边离线可达性分析（三平移或六方向安装）"
    )
    parser.add_argument(
        "--config", type=Path, help="分析YAML绝对路径，默认本工程config/analysis.yaml"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="核验真实配置、模型、Phi及GPU，保存preflight.json")
    sub.add_parser("build-map", help="用实际A12项目模型构建RM4D（CPU）")
    run = sub.add_parser("run", help="从零分析，或显式恢复同身份结果")
    run.add_argument(
        "--resume", type=Path, help="同一配置/源码身份下的已有analysis目录"
    )
    run.add_argument(
        "--plan-only",
        action="store_true",
        help="仅生成六方向全域候选与范围，不运行逐位姿 IK/完整规划",
    )
    report = sub.add_parser("report", help="只读取已有结果，重建HTML和PNG")
    report.add_argument("result_dir", type=Path)
    report.add_argument(
        "--output", type=Path, help="将派生报告写入另一目录，源结果保持只读"
    )
    replay_parser = sub.add_parser("replay", help="用实际保存轨迹回放MuJoCo或导出MJCF")
    replay_parser.add_argument("result_dir", type=Path)
    replay_parser.add_argument("--base", required=True)
    replay_parser.add_argument("--case", default="baseline")
    replay_parser.add_argument("--allow-partial", action="store_true")
    replay_parser.add_argument("--export-xml", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "report":
            from deburring_re.reporting.export import build_report

            result = build_report(
                args.result_dir.resolve(),
                destination=args.output.resolve() if args.output else None,
            )
            print(result)
            return 0
        if args.command == "replay":
            from deburring_re.reporting.replay import replay

            print(
                replay(
                    args.result_dir.resolve(),
                    args.base,
                    args.case,
                    allow_partial=args.allow_partial,
                    export_only=args.export_xml,
                )
            )
            return 0
        settings = load_settings(args.config)
        from deburring_re.application.workflow import (
            analyze,
            build_project_map,
            preflight,
        )

        if args.command == "check":
            report, *_ = preflight(settings, require_gpu=False)
            compact = {k: v for k, v in report.items() if k != "environment"}
            compact["environment"] = {
                k: v for k, v in report["environment"].items() if k != "packages"
            }
            print(json.dumps(plain(compact), ensure_ascii=False, indent=2))
            return 0 if report["run_requirements_satisfied"] else 2
        if args.command == "build-map":
            print(json.dumps(build_project_map(settings), ensure_ascii=False, indent=2))
            return 0
        signal.signal(signal.SIGTERM, interrupt_analysis)
        print(analyze(settings, args.resume, plan_only=args.plan_only))
        return 0
    except KeyboardInterrupt:
        print("分析已中断，已完成结果保留。", file=sys.stderr)
        return 130
    except (AnalysisError, OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

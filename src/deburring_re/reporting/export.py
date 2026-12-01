"""reporting.export：从既有实现迁移，保留算法及证据语义。"""

from __future__ import annotations
from collections import Counter
import json
from pathlib import Path
from datetime import datetime, timezone
from deburring_re.configuration import ROOT
from deburring_re.infrastructure.io import plain, write_json
from deburring_re.reporting.projection import project_report
from deburring_re.reporting.summaries import export_summaries
from deburring_re.reporting.figures import _static_figures


def build_report(root: Path, *, destination: Path | None = None) -> Path:
    """离线重建自包含可视化，不连接硬件，也不调用Phi/规划器。"""
    from plotly.offline import get_plotlyjs

    data = project_report(root).data
    if destination is not None:
        output = destination
    elif root.resolve().is_relative_to(ROOT):
        output = root
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        output = ROOT / "Output" / f"report_{root.name}_{stamp}"
    folder = output / "visualization"
    folder.mkdir(parents=True, exist_ok=True)
    export_summaries(data, output)
    write_json(folder / "viewer_data.json", data)
    assets = Path(__file__).parents[1] / "viewer"
    template = (assets / "index.html").read_text(encoding="utf-8")
    js = (assets / "viewer.js").read_text(encoding="utf-8")
    encoded = json.dumps(
        plain(data), ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).replace("<", "\\u003c")
    html = (
        template.replace("/*__PLOTLY__*/", get_plotlyjs())
        .replace("/*__DATA__*/", encoded)
        .replace("/*__VIEWER__*/", js)
    )
    (folder / "index.html").write_text(html, encoding="utf-8")
    _static_figures(data, folder)
    counts = Counter(row["baseline_status"] for row in data["rows"])
    placement_mode = (
        "六安装方向与三维位置"
        if data["manifest"].get("search_mode") == "global_six_axis_mounts"
        else "固定朝向三平移"
    )
    text = f'# 离线泡沫修边可达性分析\n\n分析ID：{root.name}\n\n模型：latest项目URDF；基座{placement_mode}，未连接控制器或发送运动。\n\n共保存{len(data["rows"])}个位置。基准完整规划状态：{dict(counts)}。\n\n[打开交互可视化](visualization/index.html) · [逐基座摘要](base_summary.csv) · [失败明细](failure_summary.csv)\n\n相对点筛选、基准完整链、七档窗口和七档实际场景分层显示。未运行/未决保持未知；完整周期仍未核验控制器MoveJ实际曲线。\n'
    (output / "report.md").write_text(text, encoding="utf-8")
    return folder / "index.html"

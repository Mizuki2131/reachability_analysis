"""只读完整规划已保存结果，绘制部分通过基座的区域数量与三维分布。"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from deburring_re.configuration import ROOT

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
from datetime import datetime, timezone
from deburring_re.infrastructure.discovery import latest_output


def read_json(path: Path) -> Any:
    """读取已保存的真实结果。"""
    return json.loads(path.read_text(encoding="utf-8"))


def file_hash(path: Path) -> str:
    """记录绘图输入和程序的身份。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path: Path) -> list[dict[str, str]]:
    """读取带表头的UTF-8汇总表。"""
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def load_points(analysis: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """交叉核对汇总表、实际规划结果和最终验证，只统计基准完整链部分通过。"""
    summary = read_json(analysis / "summary.json")
    origin = read_json(analysis / "origin_reference.json")
    required = set(origin["required_region_ids"])
    base_rows = {
        row["query_id"]: row
        for row in read_rows(analysis / "base_summary.csv")
        if row["baseline_status"] == "partial"
    }
    selected = [
        row
        for row in read_rows(analysis / "partial_plan_summary.csv")
        if row["scope"] == "baseline_scene"
        and row["case_id"] == "camera_x_p000"
        and row["planning_status"] == "partial"
    ]
    if len(base_rows) != summary["baseline_partial_position_count"]:
        raise ValueError("基准部分通过位置数量与summary.json不一致")
    if len({row["base_candidate_id"] for row in selected}) != len(selected):
        raise ValueError("基准完整规划汇总出现重复基座")
    if {row["base_candidate_id"] for row in selected} != set(base_rows):
        raise ValueError("两个汇总表的基准部分通过位置集合不一致")
    if not selected:
        raise ValueError("本次没有基准完整链部分通过结果")
    evidence_hashes = {}
    points = []
    for row in selected:
        identifier = row["base_candidate_id"]
        base = base_rows[identifier]
        evidence = (analysis / row["evidence_path"]).resolve()
        if not evidence.is_relative_to(analysis):
            raise ValueError("证据路径超出分析目录")
        result_path = evidence / "result.json"
        validation_path = evidence / "final_validation.json"
        result = read_json(result_path)
        validation = read_json(validation_path)
        passed = set(result["passed_regions"])
        count = len(passed)
        if (
            result["evaluation_scope"] != "baseline_scene"
            or result["offset_camera_x_mm"] != 0
            or result["base_candidate_id"] != identifier
            or result["planning_status"] != "partial"
            or validation["planned_subset_trajp_status"] != "passed"
            or validation["required_region_trajp_status"] != "partial"
            or set(result["required_regions"]) != required
            or not passed < required
            or not 0 < count < len(required)
            or count != int(base["baseline_verified_region_count"])
            or count != int(row["verified_region_count"])
            or passed != set(json.loads(row["passed_regions"]))
            or set(result["missing_required_regions"]) != required - passed
        ):
            raise ValueError(f"基准规划证据与已通过区域计数不一致：{identifier}")
        world = json.loads(base["base_translation_world_mm"])
        ach = json.loads(base["position_ach_mm"])
        if len(world) != 3 or len(ach) != 3:
            raise ValueError(f"基座坐标不完整：{identifier}")
        points.append(
            {
                "query_id": identifier,
                "world_mm": world,
                "ach_mm": ach,
                "passed_region_count": count,
                "passed_regions": sorted(passed),
                "missing_required_regions": sorted(required - passed),
                "evidence_path": row["evidence_path"],
                "is_origin": all(value == 0 for value in ach),
            }
        )
        for path in (result_path, validation_path):
            evidence_hashes[str(path.relative_to(analysis))] = file_hash(path)
    points.sort(key=lambda row: (-row["passed_region_count"], *row["ach_mm"]))
    for index, row in enumerate(points, 1):
        row["plot_index"] = index
    distribution = Counter(row["passed_region_count"] for row in points)
    metadata = {
        "analysis_id": summary["analysis_id"],
        "analysis_path": str(analysis),
        "filter": {
            "scope": "baseline_scene",
            "planning_status": "partial",
            "offset_camera_x_mm": 0,
        },
        "point_count": len(points),
        "required_region_count": len(required),
        "origin_verified_region_count": origin["retained_region_count"],
        "maximum_verified_region_count": max(distribution),
        "maximum_count_positions": distribution[max(distribution)],
        "count_distribution": {
            str(i): distribution[i] for i in range(1, len(required) + 1)
        },
        "coordinate_semantics": {
            "world_mm": "base_translation_world_mm; 世界坐标基座平移量，与原页面三维图一致",
            "ach_mm": "position_ach_mm; 相机X沿向a、水平横向c、升降h搜索参数",
            "base_orientation": "fixed; no rotation search",
        },
        "count_basis": "len(final_validated_baseline_result.passed_regions)",
        "evidence_result_count": len(points),
        "final_subset_validation_passed_count": len(points),
        "source_sha256": {
            name: file_hash(analysis / name)
            for name in (
                "summary.json",
                "origin_reference.json",
                "base_summary.csv",
                "partial_plan_summary.csv",
            )
        },
        "evidence_sha256": evidence_hashes,
        "script_sha256": file_hash(Path(__file__)),
        "verification": "passed",
    }
    return points, metadata


def write_tables(
    output: Path, points: list[dict[str, Any]], metadata: dict[str, Any]
) -> None:
    """保存部分通过位置的可追溯明细及频数。"""
    with (output / "positions.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "plot_index",
                "query_id",
                "passed_region_count",
                "required_region_count",
                "world_x_mm",
                "world_y_mm",
                "world_z_mm",
                "a_mm",
                "c_mm",
                "h_mm",
                "passed_regions",
                "missing_required_regions",
                "evidence_path",
            ]
        )
        for row in points:
            writer.writerow(
                [
                    row["plot_index"],
                    row["query_id"],
                    row["passed_region_count"],
                    metadata["required_region_count"],
                    *row["world_mm"],
                    *row["ach_mm"],
                    json.dumps(row["passed_regions"], ensure_ascii=False),
                    json.dumps(row["missing_required_regions"], ensure_ascii=False),
                    row["evidence_path"],
                ]
            )
    with (output / "region_count_distribution.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(["passed_region_count", "base_position_count"])
        writer.writerows(metadata["count_distribution"].items())


def save_static(
    output: Path, points: list[dict[str, Any]], metadata: dict[str, Any]
) -> None:
    """用标准绘图工具生成可导出的中文PNG和SVG。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import colors, font_manager, ticker
    import numpy as np

    font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font.is_file():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
    plt.rcParams.update(
        {
            "axes.unicode_minus": False,
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.facecolor": "white",
        }
    )
    required = metadata["required_region_count"]
    origin_count = metadata["origin_verified_region_count"]
    counts = np.array([row["passed_region_count"] for row in points])
    norm = colors.Normalize(vmin=1, vmax=required)
    cmap = plt.get_cmap("viridis")
    x = np.arange(1, required + 1)
    frequencies = np.array([int(metadata["count_distribution"][str(i)]) for i in x])
    fig, ax = plt.subplots(figsize=(12, 6.5), layout="constrained")
    bars = ax.bar(x, frequencies, color=cmap(norm(x)), width=0.72, zorder=3)
    ax.bar_label(bars, labels=[str(n) if n else "" for n in frequencies], padding=4)
    ax.axvline(
        origin_count,
        color="#9b4a77",
        linestyle="--",
        linewidth=1.4,
        label=f"原始基座：{origin_count}个区域",
    )
    ax.set(
        xlabel=f"完整规划链最终通过区域数（目标共{required}个）",
        ylabel="基座位置数量 / 个",
        title=f"基准工况 · 完整规划链部分通过区域数量分布\n共{len(points)}个基座位置",
        xticks=x,
        ylim=(0, max(frequencies) * 1.2),
        xlim=(0.35, required + 0.65),
    )
    ax.yaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    ax.grid(axis="y", alpha=0.18, zorder=0)
    ax.legend(frameon=False)
    for extension in ("png", "svg"):
        fig.savefig(output / f"region_count_distribution.{extension}", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(18, 5.8), layout="constrained")
    index = np.arange(1, len(points) + 1)
    ax.bar(index, counts, width=0.9, color=cmap(norm(counts)), linewidth=0)
    ax.axhline(
        origin_count,
        color="#9b4a77",
        linestyle="--",
        linewidth=1.2,
        label=f"原始基座：{origin_count}个区域",
    )
    ax.set(
        xlabel="位置序号（通过区域数降序，同数量按a/c/h排序；对应positions.csv）",
        ylabel="最终通过区域数 / 个",
        title=f"基准工况 · {len(points)}个部分通过位置逐点对比",
        ylim=(0, required + 0.5),
        xlim=(0, len(points) + 1),
    )
    ax.yaxis.set_major_locator(ticker.MultipleLocator(1))
    ax.grid(axis="y", alpha=0.15)
    ax.legend(frameon=False)
    fig.savefig(output / "per_position_region_count.png", dpi=200)
    plt.close(fig)

    world = np.array([row["world_mm"] for row in points])
    fig = plt.figure(figsize=(11, 9), layout="constrained")
    ax = fig.add_subplot(projection="3d")
    cloud = ax.scatter(
        *world.T,
        c=counts,
        cmap=cmap,
        norm=norm,
        s=55,
        alpha=0.96,
        edgecolor="white",
        linewidth=0.35,
        depthshade=False,
    )
    ax.scatter(
        [0],
        [0],
        [0],
        c="#9b4a77",
        marker="x",
        s=110,
        linewidths=2,
        label=f"原始基座：{origin_count}个区域",
    )
    ax.set(
        xlabel="世界 X 基座平移 / mm",
        ylabel="世界 Y 基座平移 / mm",
        zlabel="世界 Z 基座平移 / mm",
        title=f"基准工况 · {len(points)}个完整规划链部分通过位置\n颜色为最终通过区域数 / {required}；基座朝向固定",
    )
    ax.set_box_aspect(np.maximum(np.ptp(world, axis=0), 1))
    ax.view_init(elev=24, azim=-58)
    ax.legend(loc="upper left", frameon=False)
    fig.colorbar(
        cloud,
        ax=ax,
        shrink=0.68,
        pad=0.10,
        ticks=np.arange(1, required + 1, 2),
        label="最终通过区域数 / 个",
    )
    for extension in ("png", "svg"):
        fig.savefig(output / f"base_positions_3d.{extension}", dpi=200)
    plt.close(fig)


def save_interactive(
    output: Path, points: list[dict[str, Any]], metadata: dict[str, Any]
) -> None:
    """生成可离线旋转、悬停查数和切换柱状图形式的独立HTML。"""
    from plotly.offline import get_plotlyjs

    payload = json.dumps(
        {"points": points, "metadata": metadata},
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).replace("</", "<\\/")
    template = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>基准工况 · 部分通过区域数量</title>
<style>
*{box-sizing:border-box}body{margin:0;padding:26px;background:#f2f5f9;color:#26394b;font:15px system-ui,"Noto Sans CJK SC",sans-serif}h1{font-size:26px;margin:0 0 8px}.subtitle,.note{color:#62758a;line-height:1.65}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:22px 0}.card,section{background:#fff;border:1px solid #dce4ee;border-radius:12px;padding:18px}.card span{font-size:13px;color:#62758a}.card strong{display:block;font-size:28px;margin-top:6px}section{margin-top:18px}.toolbar{display:flex;gap:18px;align-items:center;flex-wrap:wrap}h2{font-size:18px;margin:0 auto 0 0}select,button{padding:7px 10px;border:1px solid #ccd7e4;border-radius:5px;background:#fff;color:#26394b;font:inherit}#barPlot{height:510px}#positionPlot{height:720px}.details{padding:10px 14px;background:#f6f8fb;border-radius:8px;line-height:1.8;overflow-wrap:anywhere}a{color:#2766a5}footer{margin-top:16px;color:#62758a;font-size:13px}@media(max-width:800px){body{padding:12px}.cards{grid-template-columns:repeat(2,1fr)}#positionPlot{height:540px}}
</style><script>__PLOTLY__</script></head><body>
<h1>基准工况 · 完整规划链部分通过</h1><div class="subtitle" id="subtitle"></div><div class="cards" id="cards"></div>
<section><div class="toolbar"><h2>通过区域数量柱状图</h2><label>显示方式 <select id="barMode"><option value="distribution">数量分布</option><option value="positions">__POINT_COUNT__个位置逐点对比</option></select></label></div><div id="barPlot"></div><div class="note">数量分布：横轴为最终通过区域数，纵轴为对应的基座位置数。逐点对比：每根柱对应一个基座，按通过区域数降序排列。颜色与三维图使用相同的1～__REQUIRED__个区域色标。</div></section>
<section><div class="toolbar"><h2>基座位置三维着色图</h2><label>坐标 <select id="coordinates"><option value="world_mm">世界坐标基座平移量</option><option value="ach_mm">搜索参数 a / c / h</option></select></label><button id="resetView">重置视角</button></div><div id="positionPlot"></div><div class="details" id="details">悬停查看基座坐标和通过区域数；点击位置可固定查看区域列表。紫色叉号标记原始基座。</div></section>
<footer><a href="positions.csv">__POINT_COUNT__个位置明细 CSV</a> · <a href="region_count_distribution.png">柱状图 PNG</a> · <a href="base_positions_3d.png">三维图 PNG</a> · <a href="per_position_region_count.png">逐点柱状图 PNG</a><p>统计口径：基准工件位置、完整规划链、部分通过，计数来自最终验证后的原始区域ID。固定基座朝向；图中只展示这__POINT_COUNT__个部分通过位置。</p></footer>
<script>const DATA=__DATA__;
const $=id=>document.getElementById(id),points=DATA.points,meta=DATA.metadata;
const colorscale='Viridis',required=meta.required_region_count,originCount=meta.origin_verified_region_count;
const config={responsive:true,displaylogo:false,toImageButtonOptions:{format:'png',width:1600,height:1000,scale:2}};
const font={family:'system-ui, Noto Sans CJK SC, sans-serif',color:'#26394b',size:13};
const camera={eye:{x:1.65,y:-1.8,z:1.2}};
const custom=row=>[row.query_id,row.passed_region_count,...row.ach_mm,...row.world_mm,row.plot_index];
const hover='位置 %{customdata[8]} · %{customdata[0]}<br>最终通过 %{customdata[1]} / '+required+' 个区域<br>a/c/h = (%{customdata[2]}, %{customdata[3]}, %{customdata[4]}) mm<br>世界平移 = (%{customdata[5]:.2f}, %{customdata[6]:.2f}, %{customdata[7]:.2f}) mm<extra></extra>';
function renderBar(){const distribution=$('barMode').value==='distribution';let trace,layout;if(distribution){const x=Array.from({length:required},(_,i)=>i+1),y=x.map(n=>meta.count_distribution[n]);trace={type:'bar',x,y,marker:{color:x,colorscale,cmin:1,cmax:required},text:y.map(n=>n?String(n):''),textposition:'outside',cliponaxis:false,hovertemplate:'通过 %{x} 个区域<br>%{y} 个基座位置<extra></extra>'};layout={xaxis:{title:{text:'完整规划链最终通过区域数 / 个（目标共'+required+'个）'},tickmode:'linear',dtick:1,range:[.3,required+.7]},yaxis:{title:{text:'基座位置数量 / 个'},rangemode:'tozero',range:[0,Math.max(...y)*1.23],dtick:5},shapes:[{type:'line',x0:originCount,x1:originCount,y0:0,y1:1,yref:'paper',line:{color:'#9b4a77',dash:'dash',width:1.5}}],annotations:[{x:originCount+.2,y:1,yref:'paper',text:'原始基座：'+originCount+'个区域',showarrow:false,xanchor:'left',font:{color:'#9b4a77'}}]};}else{trace={type:'bar',x:points.map(r=>r.plot_index),y:points.map(r=>r.passed_region_count),customdata:points.map(custom),marker:{color:points.map(r=>r.passed_region_count),colorscale,cmin:1,cmax:required},hovertemplate:hover};layout={xaxis:{title:{text:'基座位置序号（通过区域数降序；同数量按a/c/h排序）'},range:[0,points.length+1]},yaxis:{title:{text:'最终通过区域数 / 个'},range:[0,required+.5],dtick:1},shapes:[{type:'line',x0:0,x1:1,xref:'paper',y0:originCount,y1:originCount,line:{color:'#9b4a77',dash:'dash',width:1.5}}]};}Plotly.react($('barPlot'),[trace],{...layout,font,margin:{l:65,r:40,t:32,b:65},paper_bgcolor:'#fff',plot_bgcolor:'#fff',bargap:.24},config);}
function renderPositions(){const key=$('coordinates').value,world=key==='world_mm',axis=world?['世界 X 基座平移 / mm','世界 Y 基座平移 / mm','世界 Z 基座平移 / mm']:['沿相机X方向 a / mm','水平横向 c / mm','升降 h / mm'];const trace={type:'scatter3d',mode:'markers',name:'部分通过基座',x:points.map(r=>r[key][0]),y:points.map(r=>r[key][1]),z:points.map(r=>r[key][2]),customdata:points.map(custom),marker:{size:5.8,color:points.map(r=>r.passed_region_count),colorscale,cmin:1,cmax:required,opacity:.94,line:{color:'white',width:.5},colorbar:{title:{text:'最终通过<br>区域数 / '+required},tickmode:'linear',tick0:1,dtick:2,thickness:18,len:.8}},hovertemplate:hover};const original=points.find(r=>r.is_origin),traces=[trace];if(original)traces.push({type:'scatter3d',mode:'markers',name:'原始基座：'+originCount+'个区域',x:[original[key][0]],y:[original[key][1]],z:[original[key][2]],marker:{size:10,color:'#9b4a77',symbol:'cross'},customdata:[custom(original)],hovertemplate:hover});Plotly.react($('positionPlot'),traces,{font,margin:{l:0,r:25,t:10,b:0},legend:{orientation:'h',x:.02,y:1},scene:{xaxis:{title:{text:axis[0]}},yaxis:{title:{text:axis[1]}},zaxis:{title:{text:axis[2]}},aspectmode:'data',camera},paper_bgcolor:'#fff'},config);}
function showDetails(row){const short=ids=>ids.map(id=>id.split('-region-')[1]).join(', ');$('details').textContent='位置 '+row.plot_index+' · '+row.query_id+' ｜ 最终通过 '+row.passed_region_count+' / '+required+' 个区域 ｜ 世界平移 ['+row.world_mm.map(n=>n.toFixed(2)).join(', ')+'] mm ｜ a/c/h ['+row.ach_mm.join(', ')+'] mm\n通过区域编号：'+short(row.passed_regions)+'；缺失区域编号：'+short(row.missing_required_regions);}
$('subtitle').textContent=meta.analysis_id+' · 从保存结果中提取，已交叉核对两个汇总表及全部__POINT_COUNT__份实际规划与最终验证记录';
for(const [label,value]of[['部分通过基座',points.length],['目标区域总数',required],['最多通过区域',meta.maximum_verified_region_count],['达到最多数量的位置',meta.maximum_count_positions]]){const node=document.createElement('div');node.className='card';const text=document.createElement('span'),number=document.createElement('strong');text.textContent=label;number.textContent=value;node.append(text,number);$('cards').append(node);}
$('barMode').options[1].textContent=points.length+'个位置逐点对比';$('barMode').onchange=renderBar;$('coordinates').onchange=renderPositions;$('resetView').onclick=()=>Plotly.relayout($('positionPlot'),{'scene.camera':camera});renderBar();renderPositions();
$('positionPlot').on('plotly_click',event=>{const id=event.points[0]?.customdata?.[0],row=points.find(r=>r.query_id===id);if(row)showDetails(row);});$('barPlot').on('plotly_click',event=>{if($('barMode').value==='positions'){const id=event.points[0]?.customdata?.[0],row=points.find(r=>r.query_id===id);if(row)showDetails(row);}});
</script></body></html>"""
    template = template.replace("__POINT_COUNT__", str(len(points))).replace(
        "__REQUIRED__", str(metadata["required_region_count"])
    )
    document = template.replace("__PLOTLY__", get_plotlyjs()).replace(
        "__DATA__", payload
    )
    (output / "index.html").write_text(document, encoding="utf-8")


def generate(analysis: Path, output: Path) -> Path:
    """读取结果、核对计数并导出两类图，不启动任何规划。"""
    analysis = analysis.resolve()
    output = output.resolve()
    if output in (analysis, analysis / "visualization"):
        raise ValueError("请使用独立子目录，保留原结果页面")
    points, metadata = load_points(analysis)
    output.mkdir(parents=True, exist_ok=True)
    write_tables(output, points, metadata)
    save_static(output, points, metadata)
    save_interactive(output, points, metadata)
    (output / "chart_summary.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    header = "| 通过区域数 | 基座位置数 |\n| ---: | ---: |\n"
    distribution = "\n".join(
        f"| {count} | {frequency} |"
        for count, frequency in metadata["count_distribution"].items()
    )
    (output / "README.md").write_text(
        f"# 基准完整链部分通过位置的区域数量\n\n来源：`{metadata['analysis_id']}`。仅统计基准工件位置的完整规划链部分通过结果，共{len(points)}个不同基座。逐一核对base_summary.csv、partial_plan_summary.csv、实际result.json及final_validation.json。数量按最终验证通过的原始区域ID计，不按预筛区域或恢复尝试次数计。\n\n"
        f"[交互柱状图和三维图](index.html)；[数量分布PNG](region_count_distribution.png)；[三维PNG](base_positions_3d.png)；[{len(points)}个位置逐点柱状图](per_position_region_count.png)；[位置明细](positions.csv)。\n\n"
        f"三维图默认使用世界坐标基座平移量（mm），与原页面一致，可切换到a/c/h搜索参数；基座朝向固定。原始基座最终通过{metadata['origin_verified_region_count']}个区域；最高{metadata['maximum_verified_region_count']}个，共{metadata['maximum_count_positions']}个位置达到；总目标{metadata['required_region_count']}个。色标固定为1～{metadata['required_region_count']}，不把本次最大值视为全部区域通过。\n\n"
        + header
        + distribution
        + "\n\n图表只反映已保存结果，不重新规划；所有证据文件哈希见chart_summary.json。原始结果页面保持原样。\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                key: metadata[key]
                for key in (
                    "point_count",
                    "required_region_count",
                    "maximum_verified_region_count",
                    "maximum_count_positions",
                    "count_distribution",
                    "verification",
                )
            },
            ensure_ascii=False,
        )
    )
    print(output / "index.html")
    return output


def main() -> int:
    """支持指定已有分析目录，默认选择新项目最新分析的部分通过位置。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", type=Path, nargs="?", default=None)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    analysis = arguments.analysis or latest_output("analysis")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    generate(
        analysis,
        arguments.output or ROOT / "Output" / f"partial_region_charts_{stamp}",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

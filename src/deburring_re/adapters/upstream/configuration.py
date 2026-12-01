"""adapters.upstream.configuration：从既有实现迁移，保留算法及证据语义。"""

from __future__ import annotations
from pathlib import Path
import shutil
from typing import Any
import yaml
from deburring_re.configuration import AnalysisError, ROOT, Settings
from deburring_re.infrastructure.io import write_json


def load_runtime_config(settings: Settings, output: Path) -> tuple[Any, Any]:
    """复制有效配置后交给原严格加载器，原项目YAML保持不变。"""
    from ai_trim.configuration.trim_plan import load_trim_planning_config
    from ai_trim.configuration.motion_execution import load_motion_execution_config

    folder = output / "effective_config"
    folder.mkdir(parents=True, exist_ok=True)
    raw = yaml.safe_load(
        (settings.project / settings.raw["planning_config"]).read_text(encoding="utf-8")
    )
    raw["tool_config_path"] = str(ROOT / settings.raw["tool_config"])
    raw["workflow"]["output_root"] = str(output / "planning_artifacts")
    raw["workflow"]["raw_output_root"] = str(output / "raw_unused")
    mode = yaml.safe_load(
        (settings.project / settings.raw["mode_config"]).read_text(encoding="utf-8")
    )
    if mode["source"]["type"] != "offline":
        raise AnalysisError("离线分析要求模式配置source.type=offline")
    mode["source"]["capture_dir"] = str(settings.capture)
    mode_path = folder / "mode.yaml"
    plan_path = folder / "trim_plan.yaml"
    mode_path.write_text(
        yaml.safe_dump(mode, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    plan_path.write_text(
        yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    for path in (settings.project / "config").glob("*.yaml"):
        shutil.copy2(path, folder / ("upstream_" + path.name))
    shutil.copy2(ROOT / settings.raw["tool_config"], folder / "tool.yaml")
    shutil.copy2(settings.path, folder / "analysis.yaml")
    config = load_trim_planning_config(plan_path, mode_config_path=mode_path)
    execution = load_motion_execution_config(
        common_config_path=config.common.config_path, device_config_path=mode_path
    )
    if config.common.controller_tcp_frame_id != config.tool.mounting_frame_id:
        raise AnalysisError("本分析要求项目控制器TCP与新刀具安装frame一致")
    write_json(folder / "effective_config.json", config)
    return config, execution

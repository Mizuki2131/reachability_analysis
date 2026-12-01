"""默认输入只在新项目 Output 内查找；历史输入需显式指定。"""

from pathlib import Path
from deburring_re.configuration import ROOT, AnalysisError
from deburring_re.infrastructure.io import read_json


def latest_output(prefix: str) -> Path:
    output = ROOT / "Output"
    pointer = output / f"{prefix}_latest.json"
    if pointer.is_file():
        candidate = Path(read_json(pointer)["output"]).resolve()
        if candidate.is_dir() and candidate.is_relative_to(output.resolve()):
            return candidate
    candidates = sorted(p for p in output.glob(f"{prefix}_*") if p.is_dir())
    if not candidates:
        raise AnalysisError(
            f"{output} 中没有 {prefix} 结果；请先生成或显式指定输入目录"
        )
    return candidates[-1]


def source_directory(value: str | None, prefix: str) -> Path:
    return latest_output(prefix) if value is None else (ROOT / value).resolve()

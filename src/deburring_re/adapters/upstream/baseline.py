"""限定分析适配所继承的上游实现身份，避免静默使用不兼容私有契约。"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

from ai_trim.paths import project_path

from deburring_re.configuration import AnalysisError

BASELINE_COMMIT = "4359c3765b599be69914bde6ea16dc72216d47ff"
BASELINE_FILES: dict[str, str] = {
    "src/ai_trim/execution/local_planning.py": "0e4b1a0b6a5b6320ae5969e9f8405513ac6f6e94bcd6cc8d08f052c45a440f81",
    "src/ai_trim/execution/jaka_a12_traj_p_planning.py": "6ce33d9cdd50bb406a7a7780fa2baa05db37a5f62b5ea2e5234ea5edd5399a8c",
    "src/ai_trim/planning/collision/ik_gate.py": "19b89b5ceb12ef3da19362bfeb2917880d6857839dbd0ef917f49251034a6765",
    "src/ai_trim/planning/collision/ik_policy.py": "f721cc25c98ea4fd5762636835cf6c0b833fdd608aae66ffde4b7d9531762ebd",
    "src/ai_trim/planning/collision/self_collision.py": "3f5eab5404f055d4a7ce73848723d2091a5b44150ef58adca9c09341d91d95f2",
    "src/ai_trim/workflows/post_perception_worker.py": "4ff6e2db194f410076f4c6ff62a4018bf84d13f77b91b601ba78e7a92dd6d722",
}


def verify_upstream_baseline(project: Path | None = None) -> dict[str, object]:
    """检查实际源码与4359c37完全一致；不修改源码、全局类或运行配置。

    参数
    ----
    project
        指定上游根目录；省略时检查实际导入的ai_trim工程。
    返回
    ----
    dict[str, object]
        可保存到本轮manifest的六份源码身份。
    异常
    ----
    AnalysisError
        适配边界的源码不匹配；必须重新审计适配后才能运行。
    """
    actual_project = project_path(".").resolve()
    if project is not None and project.resolve() != actual_project:
        raise AnalysisError(
            f"分析配置的上游目录({project.resolve()})与实际导入的ai_trim工程"
            f"({actual_project})不一致；请在CODE/deburring_re执行"
            " python3 tools/setup_runtime.py，重新绑定固定版本依赖。"
        )
    mismatches = []
    for relative, expected in BASELINE_FILES.items():
        path = actual_project / relative
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != expected:
            mismatches.append(relative)
    if mismatches:
        raise AnalysisError(
            "可达性适配要求4359c37源码；以下文件身份不匹配："
            + "，".join(mismatches)
            + f"。实际导入目录：{actual_project}；请在CODE/deburring_re执行"
            " python3 tools/setup_runtime.py，创建并绑定独立固定副本；不要直接放宽哈希检查。"
        )
    return {
        "commit": BASELINE_COMMIT,
        "project": str(actual_project),
        "files": dict(BASELINE_FILES),
    }


__all__ = ["BASELINE_COMMIT", "BASELINE_FILES", "verify_upstream_baseline"]

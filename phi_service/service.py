"""CPython3.12供应方候选服务：只调用指定Phi wheel，不连接控制器。"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time
import zipfile

import numpy as np

PREFIX = "DEBURRING_PHI "


def emit(value: dict[str, object]) -> None:
    """协议带前缀，原生日志不参与响应解析。"""
    print(PREFIX + json.dumps(value, allow_nan=False), flush=True)


def verify_wheel(path: Path) -> dict[str, object]:
    """对照指定wheel实际核对已安装Python/扩展代码字节。"""
    distribution = importlib.metadata.distribution("phi-ik")
    checked = 0
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            installed_name = name.split(".data/purelib/", 1)[-1]
            if installed_name.startswith(
                ("phi_ik/", "_ika/", "Manipulator_Structures/")
            ) and installed_name.endswith((".py", ".so", ".urdf")):
                actual = Path(distribution.locate_file(installed_name))
                if (
                    not actual.is_file()
                    or hashlib.sha256(actual.read_bytes()).digest()
                    != hashlib.sha256(archive.read(name)).digest()
                ):
                    raise RuntimeError("Phi安装代码与指定wheel不符：" + name)
                checked += 1
    if not checked:
        raise RuntimeError("指定wheel没有可验证的Phi代码")
    return {
        "version": distribution.version,
        "wheel_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "verified_code_files": checked,
    }


def main() -> int:
    """同步处理逐请求候选，错误显式返回而非空解。"""
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("供应方服务要求普通CPython3.12")
    identity = verify_wheel(Path(sys.argv[1]))
    with contextlib.redirect_stdout(sys.stderr):
        from phi_ik import RobotType, RobotVendor, robot
        from phi_ik.licensing import license_ok

        if not license_ok():
            raise RuntimeError("Phi授权失败")
        arm = robot(RobotVendor.JAKA, RobotType.JAKA_A12)
    emit({"status": "ready", "python": sys.version, "license_ok": True, **identity})
    for line in sys.stdin:
        request = json.loads(line)
        if request.get("op") == "close":
            return 0
        started = time.perf_counter()
        try:
            if request.get("op") not in ("ik_multi", "fk"):
                raise ValueError("未知Phi操作")
            with contextlib.redirect_stdout(sys.stderr):
                if request["op"] == "fk":
                    response = {
                        "matrix_mm": np.asarray(
                            arm.fk(request["q_rad"]), dtype=float
                        ).tolist()
                    }
                else:
                    xyz = np.asarray(request["xyz_mm"], dtype=float)
                    quat = np.asarray(request["quat_xyzw"], dtype=float)
                    if (
                        xyz.shape != (3,)
                        or quat.shape != (4,)
                        or not np.isfinite(np.r_[xyz, quat]).all()
                        or abs(np.linalg.norm(quat) - 1) > 1e-6
                    ):
                        raise ValueError("Phi目标位置/四元数非法")
                    raw = list(arm.ik_multi(xyz.tolist(), quat[[3, 0, 1, 2]].tolist()))
                    roots = []
                    canonical_roots = []
                    duplicates = []
                    for index, solution in enumerate(raw):
                        q = np.asarray(solution.q_rad, dtype=float)
                        if q.shape != (6,) or not np.isfinite(q).all():
                            raise ValueError("Phi返回非法关节值")
                        canonical = (q + np.pi) % (2 * np.pi) - np.pi
                        match = next(
                            (
                                i
                                for i, old in enumerate(canonical_roots)
                                if np.max(
                                    np.abs(
                                        (canonical - old + np.pi) % (2 * np.pi) - np.pi
                                    )
                                )
                                <= 5e-12
                            ),
                            None,
                        )
                        if match is not None:
                            duplicates.append(
                                {
                                    "raw_index": index,
                                    "root_index": match,
                                    "returned_q_rad": q.tolist(),
                                }
                            )
                            continue
                        canonical_roots.append(canonical)
                        roots.append(
                            {
                                "raw_index": index,
                                "q_rad": canonical.tolist(),
                                "returned_q_rad": q.tolist(),
                                "nominal_fk_mm": np.asarray(
                                    arm.fk(canonical), dtype=float
                                ).tolist(),
                            }
                        )
                    response = {
                        "raw_count": len(raw),
                        "roots": roots,
                        "periodic_duplicates": duplicates,
                        "periodic_group_tolerance_rad": 5e-12,
                    }
            emit(
                {
                    "status": "ok",
                    "request_id": request["request_id"],
                    "service_s": time.perf_counter() - started,
                    **response,
                }
            )
        except Exception as exc:
            # 此处为供应方/IPC边界，错误不能伪装为供应方零解。
            emit(
                {
                    "status": "error",
                    "request_id": request.get("request_id"),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

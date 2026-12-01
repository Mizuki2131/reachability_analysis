#!/usr/bin/env python3
"""从本机 uv 完整包缓存恢复已验证离线环境，不改动上游工程或其 .venv。

使用标准库重新打包缓存 wheel，交给 uv 执行正常安装。这样即使 registry 索引缓存
缺失，也可复用已有的精确 GPU 二进制，不重新编译或联网解析。缺失缓存明确失败。
"""

from __future__ import annotations

import argparse
import base64
import csv
import email
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import zipfile

from upstream_snapshot import prepare_snapshot

PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT.parent.parent


def normalize(name: str) -> str:
    return name.lower().replace("_", "-").replace(".", "-")


def requirements(path: Path) -> dict[str, str]:
    return {
        normalize(name): version
        for line in path.read_text().splitlines()
        if line.strip() and not line.startswith("#")
        for name, version in [line.strip().split("==")]
    }


def compatible(tags: list[str], minor: int) -> bool:
    for tag in tags:
        python, abi, target = tag.split("-", 2)
        if target != "any" and "linux" not in target:
            continue
        if python in ("py3", "py2.py3") and abi == "none":
            return True
        if python == f"cp3{minor}" and abi == f"cp3{minor}":
            return True
        if abi == "abi3" and python.startswith("cp3") and int(python[3:]) <= minor:
            return True
    return False


def inventory(cache: Path) -> dict[tuple[str, str], list[dict]]:
    result = {}
    for directory in (cache / "archive-v0").iterdir():
        for metadata in directory.glob("*.dist-info/METADATA"):
            wheel = metadata.with_name("WHEEL")
            if not wheel.is_file() or not metadata.with_name("RECORD").is_file():
                continue
            info = email.message_from_string(metadata.read_text(errors="replace"))
            tags = [
                line[5:]
                for line in wheel.read_text().splitlines()
                if line.startswith("Tag: ")
            ]
            result.setdefault((normalize(info["Name"]), info["Version"]), []).append(
                {
                    "directory": directory,
                    "metadata": info,
                    "tags": tags,
                    "wheel_name": metadata.parent.name.removesuffix(".dist-info"),
                }
            )
    return result


def execute(args: list[str], **kwargs) -> None:
    subprocess.run(args, check=True, **kwargs)


def installed(python: Path) -> dict[str, str]:
    value = subprocess.check_output(
        [
            str(python),
            "-B",
            "-c",
            'import importlib.metadata,json; print(json.dumps({d.metadata["Name"]:d.version for d in importlib.metadata.distributions() if d.metadata["Name"]}))',
        ],
        text=True,
    )
    return {normalize(k): v for k, v in json.loads(value).items()}


def select_artifact(index: dict, name: str, version: str, minor: int) -> dict:
    candidates = [
        entry
        for entry in index.get((name, version), [])
        if compatible(entry["tags"], minor)
    ]
    if name == "pointdino":
        candidates = [
            entry
            for entry in candidates
            if "torch==2.10.0" in entry["metadata"].get_all("Requires-Dist", [])
        ]
    if name == "ai-trim":
        allowed_sources = {
            (WORKSPACE / "traj_workflow/deburring/ai_trim_curobo_latest/src").resolve(),
            (PROJECT / ".cache/upstream/ai_trim_4359c37/src").resolve(),
        }
        candidates = [
            entry
            for entry in candidates
            if (entry["directory"] / "ai_trim.pth").is_file()
            and Path((entry["directory"] / "ai_trim.pth").read_text().strip()).resolve()
            in allowed_sources
        ]
    if not candidates:
        raise RuntimeError(
            f"缺少已验证版本的 CPython 3.{minor} 缓存：{name}=={version}"
        )
    return max(candidates, key=lambda entry: entry["directory"].stat().st_mtime_ns)


def recover_environment(
    runtime: Path,
    cache: Path,
    index: dict,
    minor: int,
    label: str,
    upstream: Path | None = None,
) -> dict:
    python = runtime / "venvs" / label / "bin" / "python"
    if not python.is_file():
        execute(
            [
                "uv",
                "--cache-dir",
                str(cache),
                "venv",
                "--offline",
                "--python",
                f"3.{minor}",
                str(python.parent.parent),
            ]
        )
    execute(
        [
            str(python),
            "-B",
            "-c",
            f'import sys,sysconfig; assert sys.version_info[:2]==(3,{minor}); assert not sysconfig.get_config_var("Py_GIL_DISABLED")',
        ]
    )
    wanted = requirements(PROJECT / "runtime" / f"requirements-{label}.txt")
    existing = installed(python)
    selected = [
        (name, select_artifact(index, name, version, minor))
        for name, version in wanted.items()
        if existing.get(name) != version
    ]
    if label == "main":
        cached_upstream = (
            WORKSPACE / "traj_workflow/deburring/ai_trim_curobo_latest/src"
        ).resolve()
        artifact = select_artifact(index, "ai-trim", wanted["ai-trim"], minor)
        pth = artifact["directory"] / "ai_trim.pth"
        if not pth.is_file() or Path(pth.read_text().strip()).resolve() not in {
            cached_upstream,
            (PROJECT / ".cache/upstream/ai_trim_4359c37/src").resolve(),
        }:
            raise RuntimeError("缓存的 ai-trim editable 指向其它工程；拒绝安装错误来源")
        # 即使包版本号相同，也必须重新绑定到已校验的固定版本，避免导入开发目录。
        if upstream is None:
            raise RuntimeError("主环境需要已校验的固定上游副本")
        selected = [(name, entry) for name, entry in selected if name != "ai-trim"]
        selected.append(("ai-trim", artifact))
    print(
        f"{label}: 待恢复 {len(selected)}/{len(wanted)} 个包，Python={python}",
        flush=True,
    )
    with tempfile.TemporaryDirectory(
        prefix=f"deburring-re-{label}-wheels-"
    ) as temporary:
        wheels = []
        for number, (name, entry) in enumerate(selected, 1):
            tag = next(t for t in entry["tags"] if compatible([t], minor))
            wheel = Path(temporary) / f'{entry["wheel_name"]}-{tag}.whl'
            print(f"[{number}/{len(selected)}] 本地缓存恢复 {name}", flush=True)
            with zipfile.ZipFile(
                wheel, "w", compression=zipfile.ZIP_STORED, allowZip64=True
            ) as archive:
                records = []
                record_name = f'{entry["wheel_name"]}.dist-info/RECORD'
                for path in sorted(entry["directory"].rglob("*")):
                    if (
                        path.is_file()
                        and "__pycache__" not in path.parts
                        and path.suffix != ".pyc"
                    ):
                        relative = path.relative_to(entry["directory"]).as_posix()
                        if name != "ai-trim":
                            archive.write(path, relative)
                            continue
                        if relative == record_name:
                            continue
                        data = path.read_bytes()
                        if relative == "ai_trim.pth":
                            data = (str(upstream / "src") + "\n").encode()
                        elif relative.endswith(".dist-info/direct_url.json"):
                            data = json.dumps(
                                {
                                    "url": upstream.as_uri(),
                                    "dir_info": {"editable": True},
                                }
                            ).encode()
                        archive.writestr(relative, data)
                        encoded = (
                            base64.urlsafe_b64encode(sha256(data).digest())
                            .rstrip(b"=")
                            .decode()
                        )
                        records.append([relative, "sha256=" + encoded, str(len(data))])
                if name == "ai-trim":
                    content = io.StringIO(newline="")
                    csv.writer(content).writerows([*records, [record_name, "", ""]])
                    archive.writestr(record_name, content.getvalue())
            wheels.append(str(wheel))
        if wheels:
            execute(
                [
                    "uv",
                    "--cache-dir",
                    str(cache),
                    "pip",
                    "install",
                    "--offline",
                    "--no-deps",
                    "--python",
                    str(python),
                    *wheels,
                ]
            )
    after = installed(python)
    mismatch = {
        name: (after.get(name), version)
        for name, version in wanted.items()
        if after.get(name) != version
    }
    if mismatch:
        raise RuntimeError(f"恢复后包版本不符：{mismatch}")
    return {
        "python": str(python),
        "verified_packages": wanted,
        "restored_count": len(selected),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache/uv")
    args = parser.parse_args()
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("需要 Linux x86_64")
    if shutil.which("uv") is None:
        raise RuntimeError("需要已安装的 uv")
    runtime = (
        Path(
            os.environ.get(
                "DEBURRING_RE_RUNTIME_ROOT",
                str(
                    Path(
                        os.environ.get(
                            "XDG_DATA_HOME", str(Path.home() / ".local/share")
                        )
                    )
                    / "deburring-re"
                ),
            )
        )
        .expanduser()
        .resolve()
    )
    runtime.mkdir(parents=True, exist_ok=True)
    fs = subprocess.check_output(
        ["findmnt", "-T", str(runtime), "-n", "-o", "FSTYPE"], text=True
    ).strip()
    if fs in ("fuseblk", "ntfs", "ntfs3", "drvfs", "9p"):
        raise RuntimeError(
            "运行环境必须位于 Linux 文件系统；请调整 DEBURRING_RE_RUNTIME_ROOT"
        )
    index = inventory(args.cache_dir)
    # 先确认两个版本所需缓存完整，再写入任何包。
    for label, minor in [("main", 14), ("phi", 12)]:
        for name, version in requirements(
            PROJECT / "runtime" / f"requirements-{label}.txt"
        ).items():
            select_artifact(index, name, version, minor)
    upstream = prepare_snapshot()
    print(f"分析固定上游：{upstream}", flush=True)
    main_env = recover_environment(runtime, args.cache_dir, index, 14, "main", upstream)
    execute(
        [
            "uv",
            "--cache-dir",
            str(args.cache_dir),
            "pip",
            "install",
            "--offline",
            "--no-deps",
            "--no-build-isolation",
            "--python",
            main_env["python"],
            "-e",
            str(PROJECT),
        ]
    )
    phi_env = recover_environment(runtime, args.cache_dir, index, 12, "phi")
    phi_wheel = (
        WORKSPACE
        / "traj_workflow/deburring/IK/phi_ik-0.1.0-cp312-cp312-linux_x86_64.whl"
    )
    execute(
        [
            "uv",
            "--cache-dir",
            str(args.cache_dir),
            "pip",
            "install",
            "--offline",
            "--no-deps",
            "--python",
            phi_env["python"],
            str(phi_wheel),
        ]
    )
    record = {
        "runtime_root": str(runtime),
        "cache": str(args.cache_dir),
        "filesystem": fs,
        "main": main_env,
        "phi": phi_env,
        "project": str(PROJECT),
        "upstream_snapshot": str(upstream),
        "installation_policy": "verified_offline_analysis_versions_from_local_cache",
    }
    (runtime / "runtime.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n"
    )
    print(
        f'环境已恢复。运行：bash {PROJECT / "run.sh"} --config {PROJECT / "config/analysis_mounts_no_wall.yaml"} check',
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"环境恢复失败：{error}")

"""从本地 Git 创建分析专用的固定上游副本，不修改原开发目录。"""

from __future__ import annotations

from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

BASELINE_COMMIT = "4359c3765b599be69914bde6ea16dc72216d47ff"
PROJECT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT.parent.parent / "traj_workflow/deburring/ai_trim_curobo_latest"
SNAPSHOT = PROJECT / ".cache/upstream/ai_trim_4359c37"


def git(directory: Path, *args: str) -> str:
    """只在指定目录执行显式 Git 操作，返回文本输出。"""
    return subprocess.check_output(
        ["git", "-C", str(directory), *args], text=True
    ).strip()


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def hydrate_lfs(directory: Path) -> None:
    """按 Git 指针的大小和 SHA-256 复原本机已有的模型，不联网。"""
    common = Path(git(SOURCE, "rev-parse", "--git-common-dir"))
    if not common.is_absolute():
        common = SOURCE / common
    roots = [common / "lfs/objects"]
    worktree_lfs = Path(git(SOURCE, "rev-parse", "--git-path", "lfs/objects"))
    roots.append(worktree_lfs if worktree_lfs.is_absolute() else SOURCE / worktree_lfs)
    for relative in git(directory, "ls-files").splitlines():
        path = directory / relative
        if path.stat().st_size > 1024:
            continue
        value = path.read_bytes()
        if not value.startswith(b"version https://git-lfs.github.com/spec/v1\n"):
            continue
        fields = dict(line.split(" ", 1) for line in value.decode().splitlines())
        oid = fields["oid"].removeprefix("sha256:")
        size = int(fields["size"])
        candidates = [SOURCE / relative] + [
            root / oid[:2] / oid[2:4] / oid for root in roots
        ]
        for candidate in candidates:
            if (
                candidate.is_file()
                and candidate.stat().st_size == size
                and file_sha256(candidate) == oid
            ):
                shutil.copyfile(candidate, path)
                break
        else:
            raise RuntimeError(f"本机缺少固定版本的 LFS 资产：{relative} ({oid})")


def verify_snapshot(directory: Path) -> None:
    """同时核验提交和全部跟踪内容，避免只恢复四份文件后混用版本。"""
    if git(directory, "rev-parse", "HEAD") != BASELINE_COMMIT:
        raise RuntimeError(f"固定上游副本提交不符：{directory}")
    subprocess.run(
        ["git", "-C", str(directory), "diff", "--quiet", "HEAD", "--"],
        check=True,
    )
    pointers = git(directory, "lfs", "ls-files", "-l").splitlines()
    for line in pointers:
        oid, _, relative = line.split(" ", 2)
        path = directory / relative
        if not path.is_file() or file_sha256(path) != oid:
            raise RuntimeError(f"固定上游 LFS 资产不完整：{relative}")


def prepare_snapshot() -> Path:
    """原子发布完整的离线副本，已有副本仅核验，不覆盖用户改动。"""
    if SNAPSHOT.exists():
        verify_snapshot(SNAPSHOT)
        return SNAPSHOT
    if git(SOURCE, "rev-parse", f"{BASELINE_COMMIT}^{{commit}}") != BASELINE_COMMIT:
        raise RuntimeError("本地上游仓库缺少所需的4359c37提交")
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=SNAPSHOT.parent) as temp:
        directory = Path(temp) / "source"
        directory.mkdir()
        git(directory, "init", "--quiet")
        git(directory, "config", "core.autocrlf", "false")
        git(directory, "config", "core.filemode", "false")
        git(directory, "config", "core.hooksPath", "/dev/null")
        git(directory, "config", "filter.lfs.clean", "git-lfs clean -- %f")
        git(directory, "config", "filter.lfs.smudge", "git-lfs smudge -- %f")
        git(directory, "config", "filter.lfs.process", "git-lfs filter-process")
        git(directory, "config", "filter.lfs.required", "true")
        git(
            directory,
            "fetch",
            "--quiet",
            "--depth=1",
            "--no-tags",
            str(SOURCE),
            BASELINE_COMMIT,
        )
        subprocess.run(
            [
                "git",
                "-C",
                str(directory),
                "checkout",
                "--quiet",
                "--detach",
                "FETCH_HEAD",
            ],
            env={**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"},
            check=True,
        )
        hydrate_lfs(directory)
        verify_snapshot(directory)
        directory.rename(SNAPSHOT)
    return SNAPSHOT

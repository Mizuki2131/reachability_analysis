"""有超时、长度限制、请求身份和关闭握手的同步Phi桥。"""

from __future__ import annotations

import json
import os
from pathlib import Path
import select
import subprocess
import time
from typing import Any

from deburring_re.configuration import ROOT, Settings
from deburring_re.infrastructure.io import file_digest


from deburring_re.contracts import IKServiceError

PhiServiceError = IKServiceError


class PhiBridge:
    """常驻一个3.12进程，主规划线程逐请求等待。"""

    def __init__(self, settings: Settings, output: Path) -> None:
        output.mkdir(parents=True, exist_ok=True)
        self.timeout = float(settings.raw["phi_request_timeout_s"])
        self.stderr = (output / "phi_service.log").open("a", encoding="utf-8")
        self.requests = (output / "phi_requests.jsonl").open("a", encoding="utf-8")
        self.sequence = 0
        self.buffer = b""
        self.closed = False
        self.process = subprocess.Popen(
            [
                str(settings.phi_python),
                "-u",
                str(ROOT / "phi_service/service.py"),
                str(settings.wheel),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.stderr,
            bufsize=0,
            cwd=ROOT,
        )
        try:
            self.identity = self._read(self.timeout)
            if self.identity.get("status") != "ready" or self.identity.get(
                "wheel_sha256"
            ) != file_digest(settings.wheel):
                raise PhiServiceError(f"Phi启动身份非法：{self.identity}")
        except BaseException:
            self.close()
            raise

    def _read(self, timeout: float) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while True:
            while b"\n" in self.buffer:
                line, self.buffer = self.buffer.split(b"\n", 1)
                if line.startswith(b"DEBURRING_PHI "):
                    try:
                        return json.loads(line[len(b"DEBURRING_PHI ") :])
                    except (ValueError, UnicodeError) as exc:
                        raise PhiServiceError("Phi协议JSON损坏") from exc
                self.stderr.write(line.decode("utf-8", errors="replace") + "\n")
                self.stderr.flush()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise PhiServiceError("Phi响应超时")
            ready, _, _ = select.select([self.process.stdout], [], [], remaining)
            if not ready:
                raise PhiServiceError("Phi响应超时")
            data = os.read(self.process.stdout.fileno(), 65536)
            if not data:
                raise PhiServiceError(f"Phi服务提前退出：{self.process.poll()}")
            self.buffer += data
            if len(self.buffer) > 16 * 1024 * 1024:
                raise PhiServiceError("Phi协议超出16 MiB限制")

    def request(self, op: str, **payload: Any) -> dict[str, Any]:
        """同步请求，响应/异常都落盘；超时后终止损坏的会话。"""
        if self.closed:
            raise PhiServiceError("Phi服务已关闭")
        self.sequence += 1
        request = {
            "schema_version": 1,
            "op": op,
            "request_id": self.sequence,
            **payload,
        }
        started = time.perf_counter()
        try:
            self.process.stdin.write(
                (json.dumps(request, allow_nan=False) + "\n").encode()
            )
            self.process.stdin.flush()
            response = self._read(self.timeout)
            if (
                response.get("status") != "ok"
                or response.get("request_id") != self.sequence
            ):
                raise PhiServiceError(f"Phi响应身份/状态非法：{response}")
        except (BrokenPipeError, OSError, PhiServiceError) as exc:
            self.requests.write(
                json.dumps({"request": request, "error": str(exc)}, ensure_ascii=False)
                + "\n"
            )
            self.requests.flush()
            self.close()
            if isinstance(exc, PhiServiceError):
                raise
            raise PhiServiceError("Phi通信失败") from exc
        self.requests.write(
            json.dumps(
                {
                    "request": request,
                    "response": response,
                    "wall_s": time.perf_counter() - started,
                },
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        )
        self.requests.flush()
        return response

    def close(self) -> None:
        """幂等关闭、有限等待，异常路径也释放子进程与文件。"""
        if self.closed:
            return
        self.closed = True
        if self.process.poll() is None:
            try:
                self.process.stdin.write(b'{"op":"close"}\n')
                self.process.stdin.flush()
                self.process.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired):
                self.process.terminate()
                try:
                    self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
        for stream in (
            self.process.stdin,
            self.process.stdout,
            self.stderr,
            self.requests,
        ):
            if stream is not None:
                stream.close()

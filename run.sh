#!/usr/bin/env bash
# 在 Linux 文件系统中固定使用已安装环境；运行阶段不创建/同步环境。
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
runtime_root="${DEBURRING_RE_RUNTIME_ROOT:-${XDG_DATA_HOME:-$HOME/.local/share}/deburring-re}"
runtime_python="$runtime_root/venvs/main/bin/python"
if [[ ! -x "$runtime_python" ]]; then
  printf '%s\n' "缺少分析环境：$runtime_python" "请先执行：python3 $project_dir/tools/setup_runtime.py" >&2
  exit 78
fi
if ! "$runtime_python" -B -c 'import sys, importlib.util; assert sys.version_info[:2] == (3,14); missing=[m for m in ("deburring_re","ai_trim","numpy","torch","mmcv","curobo") if importlib.util.find_spec(m) is None]; assert not missing, "缺少运行依赖："+", ".join(missing)' ; then
  printf '%s\n' "运行环境不完整。请执行：python3 $project_dir/tools/setup_runtime.py" >&2
  exit 78
fi
exec "$runtime_python" -B -m deburring_re "$@"

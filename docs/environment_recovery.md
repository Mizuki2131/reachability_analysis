# NTFS 解释器链接失效后的环境恢复

2026-11-16 的运行日志中，`uv run` 发现上游 `.venv/bin/python` 指向不可解析的 `unsupported reparse tag 0xa000000c`，随后删除并重建了 `.venv`。`--no-sync` 跳过依赖同步，新建环境中没有 `deburring_re`，也没有原 Torch/MMCV/cuRobo 等依赖。旧 Phi 3.12 环境的解释器也出现相同失效链接。

工作区位于 NTFS（`fuseblk`）分区。本次将**离线分析的运行环境**恢复到 Linux `ext4` 用户目录，项目源码、配置、地图和结果仍在 `CODE/deburring_re`。不再通过上游 `.venv` 启动分析。

## 固定的运行入口

以下命令在 `CODE/deburring_re` 目录执行：

```bash
cd ~/Desktop/Work/CODE/deburring_re

# 检查实际模型、新刀具、Phi 和 GPU
bash ./run.sh \
  --config config/analysis_mounts_no_wall.yaml check

# 无墙、六方向的全域搜索
bash ./run.sh \
  --config config/analysis_mounts_no_wall.yaml run

# 中断恢复，使用同轮配置与源码
bash ./run.sh \
  --config config/analysis_mounts_no_wall.yaml run \
  --resume Output/analysis_实际轮次
```

`run.sh` 固定调用 `~/.local/share/deburring-re/venvs/main/bin/python`，运行前检查解释器和关键模块；缺少依赖时明确退出并提示恢复，不自动新建或同步环境。需要运行其它模块时，使用 `bash ./runtime/main-python -B -m 模块名`。

Phi 配置统一指向 `CODE/deburring_re/runtime/phi-python`，由该入口调用独立的 `~/.local/share/deburring-re/venvs/phi/bin/python`。服务仍逐文件核对指定 cp312 wheel，并要求有效授权、普通 CPython 3.12。

可用 `DEBURRING_RE_RUNTIME_ROOT` 统一调整运行目录，默认遵循 `XDG_DATA_HOME` 或 `~/.local/share/deburring-re`；安装脚本拒绝把环境放到 NTFS/DrvFS 上。不会使用 `PYTHONPATH`。

## 后续环境恢复

```bash
python3 tools/setup_runtime.py
```

脚本只使用本机 `~/.cache/uv` 的已缓存包和指定 Phi wheel，不联网、不重新编译 GPU 包。它按此前成功运行的 `environment_versions.json` 固定 150 个普通 CPython 3.14 依赖，另安装本工程 editable 包；Phi 使用原有 NumPy 2.2.6、SciPy 1.15.3、Loguru 0.7.3 和指定 Phi 0.1.0 wheel。版本清单保存在 `runtime/requirements-main.txt` 和 `runtime/requirements-phi.txt`。

规划源码也需要固定：当前安装脚本从本地上游 Git 的 `4359c37` 创建 `.cache/upstream/ai_trim_4359c37`，核验完整源码、配置、网格与 LFS 资产后，把分析环境的 `ai_trim` 绑定到这个副本。上游开发目录即使更新到其他提交，也不再改变分析依赖。源码身份报错使用相同的恢复命令；不回退开发目录或直接放宽基线哈希。

即使 uv 的 registry 索引缓存缺失，脚本也能将本机完整包缓存重新封装为标准 wheel，再交由 uv 正常安装。仅选取对应 Python ABI 的二进制；PointDINO 选取 Torch 2.10.0 依赖版本，拒绝早期 Torch 2.4.1 的同版本号缓存。MMCV 2.2.0、Torch 2.10.0、TorchVision 0.25.0、cuRobo 0.8.0 及 CUDA 12.8 依赖保持已验证版本。

已安装且版本正确的依赖不重复恢复。缓存缺失会明确列出包名和版本，不自动改装其它版本。此环境按离线分析所需的历史版本恢复；现场相机和控制器不在这次恢复调用范围内。

运行目录的 `runtime.json` 记录 Python 路径、文件系统、缓存来源、版本及本次恢复数量。版本清单和 Phi 入口调整会改变配置身份；本次正式全域搜索请新建轮次，已有结果可继续只读浏览。

## 实际验证

- 环境与授权检查：`Output/preflight_20261117_023545_777688/preflight.json`，`run_requirements_satisfied=true`，CUDA 12.8、RTX 5060 Laptop GPU，Phi wheel 36 个代码文件匹配，安全点取得 12 个项目 FK 复核根。
- 原有 28 项自动检查通过。
- 真实工件感知与六方向 GPU 场景检查：`Output/six_mount_frame_validation_20261117_023712_471169/validation.json`，六个方向的实际几何换系和场景碰撞查询均完成。
- 启动器缺少环境时返回 78，并给出恢复命令；未创建环境。
- 上游六个受核验源文件仍匹配 `4359c37`，本次未编辑上游源码。

以上是环境与有限场景验证，没有启动 20000 位姿的正式搜索。

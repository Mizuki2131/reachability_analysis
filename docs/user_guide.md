# 泡沫修边可达性分析：使用与配置说明

本说明汇总原 README 中的安装、运行、模块、数据保存和辅助工具说明，并补充配置字段及结果判读。快速入口见 [README](../README.md)。除特别说明外，所有命令均在 `CODE/deburring_re` 目录执行。

## 1. 功能与工程边界

本工程针对 JAKA A12 和工件 `20261106_163218_950113` 做离线泡沫修边可达性分析，支持固定安装朝向的三维位置搜索，以及无墙场景下的六方向安装位姿搜索。

处理链路为：

```text
真实采集与场景配置
  → 共享感知、原切削路径准备、TCP 转 EEF
  → RM4D 排序提议
  → 完整位姿 Phi / 项目 FK / 限位 / 自碰撞预筛
  → 原完整规划链及分析专用恢复
  → 逐位姿结果、部分通过轨迹、七档工件复核
  → CSV / PNG / 离线 HTML / 保存轨迹回放
```

Python 包名为 `deburring_re`，安装名和命令名为 `deburring-re`。本工程的源码、配置、地图、缓存和输出独立保存；旧 `CODE/deburring` 保留历史结果和迁移备份，不是默认输入来源。

外部依赖为本地 `ai_trim_curobo_latest` Git 仓库中的 `4359c37`、真实采集以及指定 Phi wheel。机械臂采用该固定版本的项目 URDF 和配置，刀具采用本工程配置。完整规划通过本工程适配层调用上游实现，六个适配边界文件继续核验 `4359c37`。离线分析不连接控制器或发送运动。

## 2. 安装、运行环境与路径

```bash
cd ~/Desktop/Work/CODE/deburring_re

# 首次安装或恢复运行环境
python3 tools/setup_runtime.py
```

主进程使用普通 CPython 3.14，Phi 使用独立 CPython 3.12。默认安装到 Linux 文件系统：

| 路径 | 用途 |
|---|---|
| `~/.local/share/deburring-re/venvs/main` | 主规划、报告及辅助模块 |
| `~/.local/share/deburring-re/venvs/phi` | 指定 cp312 Phi wheel 与服务依赖 |
| `~/.local/share/deburring-re/runtime.json` | 安装路径、版本及恢复记录 |
| `runtime/requirements-main.txt` | 此前验证的 150 个主环境依赖版本 |
| `runtime/requirements-phi.txt` | Phi 服务依赖版本 |

安装脚本从本机 uv 缓存恢复匹配 Python ABI 的精确版本，单独安装本工程 editable 包和指定 Phi wheel；不联网解析或重新编译 GPU 包。已安装且版本正确的依赖会复用，缓存缺失时明确报出包名与版本。此流程用于恢复本机已有的离线分析环境。

规划源码使用本工程的 `.cache/upstream/ai_trim_4359c37`。安装脚本从本地 Git 离线获取完整提交，按 SHA-256 恢复本机已有的 LFS 模型，检查全部跟踪文件后原子发布副本，并重新绑定主环境的 `ai_trim` editable 路径。原开发目录不回退、不改写；不能只恢复四个报错文件后混用新版本配置或碰撞网格。已有副本若被修改，安装会停止，避免覆盖改动。

若启动出现“可达性适配要求4359c37源码”，在本工程重新运行 `python3 tools/setup_runtime.py`，然后执行 `check`。这表示实际导入的上游已经更新或被改动；`toppra` 的 docstring 转义 `SyntaxWarning` 不会导致该版本检查失败。固定副本、配置或适配源码变更后要新建分析轮次，保留旧结果只读查看。

`run.sh` 固定调用已安装的主环境，缺少解释器或关键依赖时退出并提示恢复命令，运行阶段不创建或同步环境。`runtime/main-python` 供辅助模块使用同一 Python；`runtime/phi-python` 负责启动 Phi 3.12 服务。可用 `DEBURRING_RE_RUNTIME_ROOT` 调整统一运行目录，默认遵循 `XDG_DATA_HOME` 或上述用户目录。

工作区位于 NTFS 时，解释器链接可能变为不可解析的 Windows reparse point。`uv run --no-sync` 仍可能重建失效环境，因此当前推荐入口为 `run.sh`。故障经过及恢复证据见 [环境恢复说明](environment_recovery.md)。

相对路径的解析规则如下，切换命令执行目录不需要修改配置内容：

| 路径类别 | 解析基准 |
|---|---|
| 命令行 `--config`、`--resume`、报告输入/输出目录 | 当前工作目录，也可传绝对路径 |
| `scene_config`、`tool_config`、`rm4d.path`、`pose_check_cache.path`、`output_root` | 本工程 `CODE/deburring_re` |
| `planning_config`、`mode_config` | 场景指定的上游规划工程 |
| `*_workspace`，如采集、上游工程、Phi wheel 和 Phi 入口 | Work 根目录 |

## 3. 分析入口与配置选择

### 3.1 配置预设

| 配置 | 用途 |
|---|---|
| [analysis.yaml](../config/analysis.yaml) | 默认固定朝向三平移搜索，位置预算 2000 |
| [analysis_mounts_no_wall.yaml](../config/analysis_mounts_no_wall.yaml) | 无墙六方向安装搜索，六方向总预算 20000 |
| [smoke_check.yaml](../config/smoke_check.yaml) | 单位置流程检查 |
| [quick_check.yaml](../config/quick_check.yaml) | 三点有限检查 |
| [seven_check.yaml](../config/seven_check.yaml) | 小域七档流程检查 |
| [mounts_smoke.yaml](../config/mounts_smoke.yaml) | 原平移位置六方向检查，关闭细化和七档实际复核 |

`--config` 写在子命令之前；未传时使用 `config/analysis.yaml`。小规模预设用于检查实现和环境，不代替正式全域结果。

### 3.2 检查与正式搜索

```bash
# 检查实际配置、机械臂模型、新刀具、Phi 和 GPU
bash ./run.sh --config config/analysis_mounts_no_wall.yaml check

# 无墙、六方向正式搜索
bash ./run.sh --config config/analysis_mounts_no_wall.yaml run

# 默认固定朝向三平移搜索
bash ./run.sh run

# 单独构建默认配置的 RM4D 运动学地图（CPU）
bash ./run.sh build-map
```

正式分析在地图缺失时按配置建图，然后写入新的 `Output/analysis_...`。完整规划需要可用 GPU；`check` 将环境或模型问题记录到独立的 `preflight.json`。

`check` 同时核验已有 RM4D 地图的模型、建图实现、采样参数和数组哈希。不存在地图时记录 `missing_will_build_on_run`，由正式运行创建；已有地图身份不符时检查失败，并给出带当前配置的 `build-map` 命令。上游副本路径改变也会改变当前模型摘要，应先备份旧地图，再执行 `bash ./run.sh --config config/analysis_mounts_no_wall.yaml build-map`，随后新建分析轮次。不要只修改地图 JSON 中的摘要。

六方向指机械臂基座 **+Z 轴在固定现场系中指向 ±X、±Y、±Z**，每方向固定一个绕轴角。默认仅移除配置墙壁，工件、检测桌面、输送台、原支座和立柱仍参与碰撞，并加入物理地面。默认地面为世界 Z=-800 mm，代表安装侧为 Y≥-767 mm。

当前工件既有验证中的粗扫规模为 1992 个平移位置 × 六方向 = 11952 个位姿，步长 200 mm，随后按 100/50 mm 局部细化。实际范围及数量以本轮 `pose_search_domain.json` 为准。该模式的几何假设、域推导与安装旋转矩阵见 [六方向搜索说明](six_mount_no_wall.md)。

### 3.3 只生成候选预览

```bash
bash ./run.sh --config config/analysis_mounts_no_wall.yaml run --plan-only
```

此入口生成实际感知、全域候选、范围与预览，不进行逐位姿预筛或完整规划；感知仍需要 GPU。候选预览状态为未评估，可通过 `--resume` 从同一目录开始正式搜索。

## 4. 重要配置字段

### 4.1 场景、采集与刀具

分析配置中的 `scene_config` 选择场景，`tool_config` 选择刀具。场景文件定义 `capture_id`、`capture_dir_workspace`、`planning_project_workspace`、`phi_wheel_workspace`、七档工件平移与安装方式；采集 ID 应与实际数据一致。

当前刀具参数见 [tool.yaml](../config/tool.yaml)：

| 字段 | 当前值 | 含义 |
|---|---|---|
| `base_to_bend_vector_mm` | `[0, 0, 98.8]` | 安装原点到折弯点的末端系向量 |
| `bend_to_tip_vector_mm` | `[-59.255020854238, 59.255020854238, 58.676869438712]` | 折弯点到刀尖的末端系向量，长度 102.3 mm |
| `base_cylinder_diameter_mm` | `64.0` | 第一段直径 |
| `tip_cylinder_diameter_mm` | `52.0` | 第二段直径 |

安装矩阵由上游 `ToolGeometry` 从两段向量推导，不手写矩阵。修改工具时同步维护场景的 `tool_dimensions` 尺寸说明；场景快照入口会核对尺寸和配置，不改写 `tool.yaml`。

工件基线来自上游 `trim_plan.yaml` 的 `conveyor.translation_mm`。场景的 `translation_sweep` 保存相机 X 方向 -150～150 mm、步长 50 mm 的七档及预期基线；当前加载器要求保留这七档。

### 4.2 通用搜索、候选保留与诊断

以下数值为六方向正式配置的当前值：

| 字段 | 当前值 | 作用 |
|---|---|---|
| `search.max_query_positions` | `20000` | 不同候选位姿总预算，六方向共用 |
| `search.relative_validation_limit` | `null` | 不人为限制逐位姿预筛数量；非空会留下未评估节点 |
| `search.full_plan_timeout_s` | `300.0` | 单个完整规划工况的时间预算，超时记为未决 |
| `search.seven_base_limit` | `3` | 进入七档真实工况复核的中心数，不限制基准完整链候选数 |
| `search.baseline_candidate_policy` | `all_passed_or_more_regions_than_origin` | 保留全部预筛通过，或通过区域数严格大于原点完整链保留区域数的候选 |
| `search.required_region_scope` | `perception_valid_regions` | 固定必需区域全集，恢复剔除后不缩小该全集 |
| `candidate_audit.policy` | `first_failed_transition` | 失败转移的候选诊断策略；另支持 `off`、`full_failed_transition` |
| `candidate_audit.max_duration_s` | `5.0` | 额外诊断时间预算；仅全邻边诊断策略允许设为 `null` |
| `pose_check_cache.enabled` / `path` | `true` / `.cache/pose_checks.sqlite3` | 完整位姿精查的持久缓存 |
| `cache_max_bytes` | `268435456` | 会话缓存预算，字节 |
| `phi_request_timeout_s` | `30.0` | 单次 Phi 服务响应超时，秒 |
| `output_root` | `Output` | 本工程结果根目录 |

原点完整链先确定参考区域数 N，所有入选候选均进入完整规划，排序只决定先后顺序。没有“仅取前 30 个”的完整链限制；若原点结果为超时或错误，会停止确定门槛，不将其当成 N=0。

### 4.3 六方向全域搜索

`pose_search` 仅属于六方向模式：

| 字段 | 当前值 | 作用与限制 |
|---|---|---|
| `mount_axes` | `[+Z, -Z, +X, -X, +Y, -Y]` | 当前严格要求该六方向及顺序，与场景声明一致 |
| `initial_step_mm` | `200` | 请求的全域粗扫步长，至少 50 mm 且为其整数倍 |
| `coarse_budget_fraction` | `0.65` | 粗扫预算比例；放不下时自动增大粗扫步长 |
| `refinement_steps_mm` | `[100, 50]` | 逐层局部细化步长，须递减且为 50 mm 的整数倍 |
| `refinement_centers_per_mount` | `24` | 每方向每层最多选择的分散细化中心数 |
| `floor_z_world_mm` | `-800.0` | 世界地面高度及候选基座高度下界 |
| `representative_side_obstacle` | `conveyor` | 取该 box 中心作为代表侧分界平面 |
| `representative_side_axis` / `representative_side_sign` | `1` / `1` | 世界轴 X/Y/Z 对应 0/1/2，符号选择中心平面正侧或负侧 |
| `excluded_obstacles` | `[wall]` | 当前模式仅允许排除 `wall` |
| `reach_margin_mm` | `25.0` | URDF 末端伸展上界的外扩裕量 |
| `domain_world_limits_mm` | `null` | 可选的世界 X/Y/Z 三对上下界，与自动域相交 |

调整地面、代表侧或显式范围时，要保留原始基座作为完整链门槛参考。六方向总预算当前允许 6～20000。有限粗扫与局部细化不构成连续空间穷尽证明；实际域和预算截断会保存到结果中。

### 4.4 固定朝向三平移搜索

默认 `analysis.yaml` 使用 `search.initial_limits_ach_mm`、`step_ach_mm`、`guard_limits_ach_mm`、`refinement_steps_ach_mm`、`refinement_center_limit` 和 `inverse_seed_count` 控制局部网格、边界扩展、细化与地图种子，当前总预算为 2000。

参数 a 沿相机 X，c 为水平横向，h 为世界 Z 平移参数；实际世界 Z 也含 a 方向的竖直分量。这些旧网格字段在六方向配置中仍用于 schema 兼容，**不控制六方向全域范围**；六方向范围由目标、URDF 上界和 `pose_search` 推导。

## 5. 进度、中断与恢复

```bash
bash ./run.sh --config config/analysis_mounts_no_wall.yaml run \
  --resume Output/analysis_实际轮次
```

控制台显示 RM4D 排序、预筛当前点/总点数及安装方向、完整链和七档复核进度。细化登记新点后总点数会增加；运行中的 `progress.json` 可查看当前阶段和完成计数。

Ctrl+C/SIGTERM 会保存中断状态；突然退出后可从逐点原子记录恢复。已完成工况复用，未完成工况重做，各次尝试保留。六方向细化中心和候选次序在层开始前固化，避免恢复后改变队列。

恢复需使用同轮配置、源码、模型、地图与感知身份。改变工具、范围或配置后应新建轮次；旧结果仍可只读生成报告，不绕过身份检查混入新结果。

## 6. 保存数据、结果判读与可视化

### 6.1 主要产物

| 相对 `Output/analysis_...` 的路径 | 内容 |
|---|---|
| `manifest.json`、`environment_versions.json` | 输入、源码、模型、环境与地图身份 |
| `pose_search_domain.json`、`search_levels/` | 六方向实际范围、预算、粗扫数量和固化细化计划 |
| `perception/`、`prepared/task.json`、`prepared/targets.npz` | 感知证据、固定必需区域、逐区域 TCP/EEF、坐标系和工具变换 |
| `normal_reachability/queries/*/result.json` | 每个候选的安装身份、各层状态、排序与筛选原因、计时和尝试引用 |
| `normal_reachability/exact_results/` | 预筛及完整链逐次尝试、失败、恢复和部分轨迹 |
| 尝试中的 `geometry_revisions/`、`plan_poses.npz`、`joint_trajectory_125hz.npz` | 实际几何版本和保存关节轨迹 |
| 尝试中的 `failure.json`、`region_rejections.json`、`final_validation.json` | 异常链、已有拒绝事实和最终验证范围 |
| `seven_offset_selection/`、`bases/*/cases/` | 七档窗口引用、交集及实际工况复核 |
| `base_summary.csv`、`partial_plan_summary.csv`、`failure_summary.csv` | 逐位姿汇总、部分通过轨迹索引及实际完整规划失败统计 |
| `summary.json`、`frontier_status.json`、`progress.json` | 总结、预算/前沿情况与运行进度 |
| `pose_check_identity.json`、`pose_check_cache_statistics.json` | 位姿精查身份与缓存统计 |
| `visualization/index.html` | 自包含交互页面 |

### 6.2 状态含义

| 状态 | 判读 |
|---|---|
| `passed` | 当前展示层的要求通过；预筛通过仍需完整链验证 |
| `partial` | 仅部分原始必需区域通过；完整链部分通过会保存已验证子集轨迹 |
| `failed` | 本次算法规划失败，查看对应尝试的原因与恢复记录 |
| `unresolved` | 超时、搜索或候选预算等造成未决，不能解释为物理不可达 |
| `error` | 服务、模型资产或碰撞后端异常 |
| `not_evaluated` | 此层没有执行，例如未满足进入完整链的筛选门槛 |

RM4D 观测仅用于提议与排序。相对预筛只检查完整姿态的 Phi/FK、限位和自碰撞，环境及连续路径交给完整链。完整链结论覆盖已验证 TrajP 和 MoveJ 端点；没有控制器实际 MoveJ 曲线时，完整周期仍记录为 `unknown_movej_path`。

### 6.3 浏览、导出与分发

```bash
# 读取已有结果，重建 CSV、PNG、HTML
bash ./run.sh report Output/analysis_实际轮次

# 将派生报告写到单独目录
bash ./run.sh report Output/analysis_实际轮次 --output Output/report_自定义名称

# 实际保存轨迹回放；基座 ID 从结果中选择
bash ./run.sh replay Output/analysis_实际轮次 --base 基座ID --case baseline
```

回放支持 `--export-xml` 导出 MJCF；查看部分/失败轨迹需显式传 `--allow-partial`，交互 MuJoCo 回放需要可选依赖。页面自带的关节动画消费保存数据，不进行新规划。

HTML 支持安装方向、层级、状态、区域和相位筛选，鼠标显示通过区域数，详情标注已有拒绝区域，并将路径图例合并为切削、进出刀和自由连接段。六方向相同平移在总图重合时，按安装方向单独查看。

`visualization/index.html` 内嵌 Plotly 和浏览数据，浏览分发可发送 `visualization` 目录；原始证据链接还需要对应证据目录。显式读取旧工程结果时，默认将派生报告另存本工程，旧输入保持只读。

### 6.4 缓存范围

`.cache/pose_checks.sqlite3` 保存完整位姿的稀疏精查证据，缓存键规范四元数正负号和正负零，不将近邻位姿取整合并。综合身份包含工具、模型、Phi、限位、误差门限、自碰撞参数与实现。

这类证据可跨位置或运行复用，不包含跨基座可直接共享的工件、桌面、墙壁碰撞通过结论；最终完整规划仍执行 fresh 门控。会话 LRU 与 SQLite 持久缓存分别统计。具体字段见 [模块与数据接口](module_guide.md)。

## 7. 辅助入口

### 7.1 场景快照、规模预估和区域数量图

```bash
# 生成默认场景快照，校验刀具但不改写 tool.yaml
bash ./runtime/main-python -B -m deburring_re.preprocess.snapshot

# 默认三平移搜索的规模预估
bash ./runtime/main-python -B -m deburring_re.search.estimate

# 基准完整链部分通过位置的区域数量柱状图与三维图
bash ./runtime/main-python -B -m deburring_re.reporting.partial_regions Output/analysis_实际轮次
```

规模预估的配置为 `config/base_search_estimate.yaml`；六方向实际数量通过 `--plan-only` 查看。

### 7.2 雅可比工作空间与灰色碰撞层

```bash
bash ./runtime/main-python -B -m deburring_re.workspace.jacobian \
  --config config/jacobian_workspace.yaml

bash ./runtime/main-python -B -m deburring_re.workspace.collision \
  --config config/jacobian_workspace_collision.yaml
```

雅可比配置以 Sobol 在实际关节限位内采样，当前 `sample_count=262144`、`batch_size=2048`、`voxel_size_mm=50`。用 `J=[Jv/L; Jw]` 消除单位差异，`characteristic_length_mm=1000`，指标为 `ρ=σ_min/σ_max`；`near_singular_ratio=0.01`，固定颜色范围的绿色端为 `color_green_ratio=0.25`。

碰撞配置中的 `source_workspace: null` 自动选择本工程最新雅可比结果，`self_collision_source: null` 复用同批保存的自碰撞证据；默认 `batch_size=64`、`collision_scope=full_robot_tool_self_and_scene`。它消费 `all_samples.npz` 并加入工件、桌面和固定障碍的实际碰撞结果。体素中的混合状态保留，不能仅凭灰色推断整个体素不可达。

工作空间工具与基座完整规划搜索独立，其 `analysis_config` 单独选择场景，不会自动沿用某次六方向搜索的配置。输入省略时，默认结果发现仅查询本工程 `Output`。

### 7.3 半透明外壳与交互切片

```bash
# 可选依赖安装：约束已验证的核心依赖版本
uv pip install \
  --python "$HOME/.local/share/deburring-re/venvs/main/bin/python" \
  --constraint runtime/requirements-main.txt scikit-image==0.26.0

# 从最新雅可比结果生成外壳；也可在模块名后传入结果目录
bash ./runtime/main-python -B -m deburring_re.workspace.shell \
  --shell-voxel-mm 75 --closing-iterations 1
```

该入口体素化 TCP 样本、保护空洞并提取半透明 Mesh，保留机械臂、XYZ 切片、局部 ρ 查询和高可操作度区域切换。外壳体素大小由 `--shell-voxel-mm` 控制；`--closing-iterations` 当前支持 0 或 1，`--output` 可指定派生目录。几何闭运算补齐的表面不增加路径可执行结论。

## 8. 目录、模块与开发验证

```text
config/                        场景、刀具、搜索及辅助工具配置
src/deburring_re/
  configuration.py             严格配置加载
  contracts.py                 共享运行数据与端口
  preprocess/                  感知、切削目标、TCP/EEF、场景快照
  rm4d/                        原始运动学观测图及查询
  refinement/                  完整位姿精查与区域聚合
  search/                      网格、排序、外扩/细化、七档窗口
  validation/                  完整规划、恢复与验证证据
  reporting/                   只读投影、CSV/PNG/HTML、回放
  workspace/                   雅可比空间、碰撞层与外壳
  infrastructure/              存储、缓存、身份与结果发现
  adapters/                    Phi、项目 FK 及上游适配
  application/                 生命周期、用例装配与 CLI
phi_service/                   3.12 Phi 服务代码
runtime/                       环境版本清单与 Python 启动入口
tools/setup_runtime.py         Linux 离线环境恢复
model/                         场景快照、规模预估与 RM4D
.cache/                        位姿库等持久缓存
Output/                        分析、工作空间与派生报告
tests/                         算法行为、恢复与目录隔离检查
docs/                          现行说明与历史记录
```

```bash
# 自动检查
bash ./runtime/main-python -B -m unittest discover -s tests -v

# 有限 GPU 集成：真实工件、六方向几何换系和场景查询
bash ./runtime/main-python -B tests/integration_six_mount.py
```

### Git 与 Monorepo

远端仓库为 `robotic-control`，本机仓库根目录是 `CODE`，本工程作为其 `deburring_re/` 子目录管理。代码、配置、结果和启动脚本的本机路径不变；其他本机 `CODE` 子目录目前未自动纳入提交。运行命令仍在 `CODE/deburring_re` 执行。

后续提交本工程修改时，在仓库根目录执行：

```bash
cd ~/Desktop/Work/CODE
git add deburring_re
git diff --cached --stat
git commit -m "描述本次修改"
git push
```

`deburring_re/.gitignore` 继续排除分析结果、缓存、运行环境和可重建的 RM4D 地图。新模块准备好后，按目录显式添加到仓库。

文档索引：

| 文档 | 内容 |
|---|---|
| [module_guide.md](module_guide.md) | 模块输入输出、数据流与持久字段 |
| [six_mount_no_wall.md](six_mount_no_wall.md) | 六方向域、安装旋转、预算与几何换系细节 |
| [environment_recovery.md](environment_recovery.md) | NTFS 故障与 Linux 运行环境恢复 |
| [six_mount_validation.md](six_mount_validation.md) | 六方向有限验证及实际结果 |
| [migration_validation.md](migration_validation.md)、[migration.json](../migration.json) | 工程迁移与隔离记录 |
| [modularization_plan.md](modularization_plan.md) | 模块化设计背景 |
| [archive](archive/) | 历史设计及回归说明，历史命令/路径仅用于追溯 |

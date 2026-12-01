# 泡沫修边可达性分析 deburring_re

离线评估 JAKA A12 对泡沫修边任务的可达性，支持固定朝向三平移和无墙六方向安装搜索。完整安装、运行、结果及模块说明见 [使用与配置说明](docs/user_guide.md)。

## 功能说明

- RM4D 排序，完整位姿 Phi / 项目 FK / 限位 / 自碰撞预筛，以及原修边完整规划链验证。
- 基准工况与工件 X 方向七档偏移分析，保存逐位姿失败原因、恢复记录和部分通过轨迹，支持进度显示与中断恢复。
- 离线 HTML 展示安装方向、通过区域数量、拒绝区域和实际轨迹回放；提供雅可比工作空间、场景碰撞灰色层及半透明外壳工具。

## 使用入口

以下命令均在 `CODE/deburring_re` 目录执行；`--config` 放在子命令之前。

```bash
cd ~/Desktop/Work/CODE/deburring_re

# 首次安装或环境恢复
python3 tools/setup_runtime.py

# 无墙六方向：检查 / 正式搜索
bash ./run.sh --config config/analysis_mounts_no_wall.yaml check
bash ./run.sh --config config/analysis_mounts_no_wall.yaml run

# 同一轮中断恢复
bash ./run.sh --config config/analysis_mounts_no_wall.yaml run \
  --resume Output/analysis_实际轮次

# 重建已有结果的 CSV、PNG 和 HTML
bash ./run.sh report Output/analysis_实际轮次
```

六方向搜索可在 `run` 后加 `--plan-only` 先生成候选预览。固定朝向三平移入口为 `bash ./run.sh run`，默认配置是 [analysis.yaml](config/analysis.yaml)。结果保存在 `Output/analysis_.../`，可视化入口为其中的 `visualization/index.html`。

场景快照、规模预估、雅可比空间、碰撞层、外壳和 MuJoCo 回放命令见 [完整说明](docs/user_guide.md)。启动脚本使用 Linux 分区的固定环境；配置或源码变化后应新建分析轮次。

规划依赖固定为 `4359c37`。安装脚本从本地 Git 创建 `.cache/upstream/ai_trim_4359c37` 独立副本并绑定分析环境，原 `ai_trim_curobo_latest` 可继续开发。遇到源码身份不匹配时，重新执行 `python3 tools/setup_runtime.py`；不要取消版本检查。

## 重要参数配置

无墙六方向参数位于 [analysis_mounts_no_wall.yaml](config/analysis_mounts_no_wall.yaml)：

| 参数 | 当前值 | 功能 |
|---|---|---|
| `scene_config` / `tool_config` | `config/scene_no_wall_mounts.yaml` / `config/tool.yaml` | 场景与工具入口 |
| `search.max_query_positions` | `20000` | 六方向合计的位姿预算 |
| `search.relative_validation_limit` | `null` | 不截断逐位姿预筛 |
| `search.full_plan_timeout_s` | `300.0` | 单个完整规划工况的超时秒数 |
| `search.seven_base_limit` | `3` | 七档真实工况复核的中心数，不限制基准完整链候选数 |
| `pose_search.initial_step_mm` | `200` | 全域粗扫步长，单位 mm |
| `pose_search.coarse_budget_fraction` | `0.65` | 粗扫占总位姿预算的比例 |
| `pose_search.refinement_steps_mm` | `[100, 50]` | 局部细化步长，单位 mm |
| `pose_search.refinement_centers_per_mount` | `24` | 每方向每层细化中心数上限 |
| `pose_search.floor_z_world_mm` | `-800.0` | 世界地面高度，单位 mm |
| `pose_search.representative_side_obstacle` | `conveyor` | 代表安装侧的分界参照物 |
| `pose_search.representative_side_axis` / `pose_search.representative_side_sign` | `1` / `1` | 搜索参照物中心的世界 Y 正侧，当前为 Y≥-767 mm |
| `pose_search.domain_world_limits_mm` | `null` | 可选世界 X/Y/Z 范围，与自动域相交 |
| `pose_search.excluded_obstacles` | `[wall]` | 此模式仅移除墙壁，其余场景碰撞保留 |
| `pose_check_cache.enabled` / `pose_check_cache.path` | `true` / `.cache/pose_checks.sqlite3` | 完整位姿精查持久缓存 |

安装方向固定为基座 +Z 指向世界 ±X、±Y、±Z；所有预筛入选位姿均进入完整规划。范围约束、候选保留政策和配置限制见 [详细配置说明](docs/user_guide.md)。

其他重要配置：

| 文件 | 关键字段 | 用途 |
|---|---|---|
| [tool.yaml](config/tool.yaml) | `base_to_bend_vector_mm`、`bend_to_tip_vector_mm`、两段 `*_diameter_mm` | 工具安装几何和碰撞体直径 |
| [scene_no_wall_mounts.yaml](config/scene_no_wall_mounts.yaml) | `capture_id`、`capture_dir_workspace`、`translation_sweep` | 工件采集与七档偏移 |
| [jacobian_workspace.yaml](config/jacobian_workspace.yaml) | `sample_count=262144`、`voxel_size_mm=50`、`characteristic_length_mm=1000` | 雅可比采样与体素化 |
| [jacobian_workspace_collision.yaml](config/jacobian_workspace_collision.yaml) | `source_workspace`、`analysis_config`、`batch_size` | 灰色碰撞层的数据与场景 |

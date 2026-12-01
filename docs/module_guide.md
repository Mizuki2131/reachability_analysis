# deburring_re 模块与数据接口

独立工程根为 `CODE/deburring_re`，安装名 `deburring-re`，Python 包名 `deburring_re`。旧包的转发层已删除；新包内部均直接导入分层实现。配置只描述输入参数，`contracts.py` 定义运行数据，不读取 YAML。

## 处理模块

| 模块 | 入口与功能 | 输入 → 输出 |
|---|---|---|
| `configuration` | `load_settings`、`SearchSpec`、`MapSpec`、`PoseCacheSpec` | 本工程 YAML → 校验后的参数和路径 |
| `contracts` | `PreparedTask`、`EefTarget`、`PoseCheckResult`、`PlacementCase`、`SearchServices`、`ReportProjection` | 各模块共用的类型与端口定义，不是一个运行阶段 |
| `preprocess.task` | `prepare_scene` | 真实采集、配置、上游感知/刀具姿态/切削准备 → 固定目标与原始区域全集 |
| `preprocess.targets` | `tcp_to_eef`、`eef_target` | 完整 TCP、工具安装矩阵、基座平移/旋转 → 完整 EEF 位姿 |
| `preprocess.symmetry` | `check_symmetry` | 项目 FK → 首末轴假设数值证据；不证明环境对称 |
| `preprocess.snapshot` | 独立几何快照及 `derive_tool` | 配置、采集、CAD → 场景模型/工具推导/七档列表/示意图；不改写输入工具配置 |
| `rm4d` | `build_map`、`RawRm4dMap`、`coordinates` | 原始运动学 FK → 四维观测、提议分数和逆地图种子 |
| `refinement.poses` | `PoseRefiner.check` | 完整 EEF、IK/自碰撞端口、检查身份 → 稀疏六维检查证据 |
| `refinement.relative` | `relative_evaluate` | 固定目标、位置、精查服务 → 区域预筛/早停/节点证据 |
| `search` | `run_search`、网格/政策/窗口/规模预估 | `SearchSpec`、地图、位置台账、`SearchServices` → 排序/外扩/细化/全部入选评估/七档窗口 |
| `search.pose_domain/pose_scheduler` | `PoseGrid`、`run_pose_search` | URDF 上界、目标、地面/代表侧 → 六方向全域粗扫、共享 20000 预算和局部细化 |
| `adapters.upstream.world_geometry` | `WorldGeometryPlanner` | 固定现场系原几何与恢复 → 候选基座系计划、诊断、真实自由段索引与新哈希 |
| `validation` | `full_evaluate`、场景换系、异常/轨迹导出 | 真实基座/工件偏移/固定环境 → 完整规划、恢复、最终验证、覆盖与失败事实 |
| `reporting.projection` | `project_report` / `viewer_data` | 已保存文件 → 只读投影，不执行新求解或修复台账 |
| `reporting` | CSV/PNG/HTML、部分通过图表、回放 | 投影或保存轨迹 → 派生展示；显式历史输入默认另存新工程 |
| `workspace` | `jacobian` / `collision` / `shell` | 真实模型采样 → 雅可比空间、自碰撞与环境灰色层、半透明外壳/切片；独立于基座路径分析 |
| `infrastructure` | 原子 IO、`SessionCache`、`PoseCheckStore`、`ResultStore`、结果发现 | 文件、精确状态和身份 → 持久证据、进度与缓存 |
| `adapters` | Phi 常驻进程、项目 FK、上游独立子类与审计 | 外部运行时/模型/私有规划接口 → 明确的分析后端 |
| `application` | `search_services`、`create_pose_refiner`、生命周期和 CLI | 配置与具体端口 → 一轮分析及资源释放 |

## 数据流与检查范围

```text
config → Settings / SearchSpec / MapSpec
URDF / 限位 → FK / 对称性核验 → 原始 RM4D
真实采集 / 工具 → PreparedTask → TCP/EEF → PoseRefiner → 区域相对台账
RM4D / 相对台账 / 原始基座完整链门槛 → 搜索 → 所有合格基座完整验证
相对台账 → 七档窗口 → 入围基座的逐档固定环境复核
全部已存事实 → 只读报告投影 → CSV / PNG / HTML / 轨迹回放
```

采用 `T_A_B` 将 B 映射到 A，几何持久化为 mm，关节为 rad。默认配置中基座只平移；新六方向安装配置使用完整 `T_W_B=[R_WB,b_W]`，两者均使用：

```text
T_B_E = inverse(T_W_B) @ T_W_K @ inverse(T_E_K)
T_M_E = inverse(T_B_M) @ T_B_E
```

六方向模式在固定现场系生成工艺几何，再换到候选基座；相机、障碍和桌面同步换系。位置键扩展为 `(a,c,h,mount_index)`，同一平移的不同安装姿态独立保存和验证；七档窗口不跨安装姿态。新模式的范围、预算、命令和持久字段见 [six_mount_no_wall.md](six_mount_no_wall.md)。

偏心 TCP 通过完整刚体变换换算为满足所声明地图假设的 J6 参考点；不同完整位姿不会因落入同一个 RM4D 格子而合并。地图只有观测/未观测意义，不按 Phi 精查结果删除整个格子。

精查调用 Phi 根、项目 FK 校正与复核、限位/周期、自碰撞；每个独立根仍只选择靠近安全关节的一个合法周期代表。区域内遇到未通过点早停，其余点保存为未评估，其它区域继续。该层不证明连续路径、固定环境或物理无解。

完整链沿用原几何、分析专用恢复、连续 IK/分支图、BLIT*、TOPP-RA、fresh 稠密复核和 MoveJ 端点检查。固定必需区域全集不缩小，恢复剔除后缺少目标只能是 partial，保存轨迹和所有已有拒绝记录。没有真实 MoveJ 曲线时完整周期仍为 `unknown_movej_path`。

## 保存与复用

| 本工程文件 | 用途 |
|---|---|
| `model/scene_model.json`、`source_config/`、`translation_sweep.csv` | 场景快照、源配置证据和七档相机 X 偏移 |
| `model/a12_rm4d_v2.npz` / `.json` | 新建的运动学观测图、模型/核心身份、对称性证据；未复制旧地图作为新计算身份 |
| `.cache/pose_checks.sqlite3` | 新建完整位姿证据库；小型候选 NPZ BLOB 和元数据同事务提交 |
| `prepared/task.json` / `targets.npz` | 固定必需区域、逐区域完整 TCP/EEF、工具变换、frame/单位与目标索引 |
| `normal_reachability/queries/*/result.json` | 全部登记位置、排序/筛选原因、逐层状态、计时和尝试索引 |
| `normal_reachability/exact_results/` | 相对预筛与基准完整链的逐尝试证据；失败、恢复与部分轨迹不丢弃 |
| `bases/*/cases/`、`seven_offset_selection/` | 七档查询引用、交集和实际场景逐档复核 |
| `point_status.csv` | 完整目标和位姿检查引用；完整链加入尝试/快照/几何版本/段局部索引绑定 |
| `result.json`、`failure.json`、`region_rejections.json` | 终态、原 `primary_reason`、新增触发/终止原因、恢复及已有逐区域拒绝事实 |
| `geometry_revisions/`、`plan_poses.npz`、`joint_trajectory_125hz.npz`、`final_validation.json` | 几何版本、真实轨迹及最终验证范围 |
| `pose_check_identity.json`、`pose_check_cache_statistics.json` | 综合精查身份、持久命中和重算；与会话 LRU 分开记账 |
| `visualization/index.html` | 自包含页面；三维位置、区域数、全部拒绝区域、三类路径图例与回放 |
| 雅可比结果 `samples.npz` / `all_samples.npz` | 可行样本及完整同批 Sobol 样本；灰色层直接复用自碰撞/雅可比证据，无历史中间目录依赖 |

缓存键使用完整位姿 float64 精确值，只规范四元数正负号与正负零，不做近邻取整。综合检查身份包含工具、模型、Phi wheel/运行时、限位、安全周期参考、碰撞余量、后端、误差门限及相关实现。更换工具后综合证据失效；没有额外提供跨运行原始 Phi 根库。未收敛自碰撞结果不持久复用，固定环境不跨基座共享通过掩码。

新项目的默认结果发现仅查询自己的 `Output`；不会自动读旧目录或写回旧输入。用户显式选择历史结果时，报告和回放默认另存本工程。源码/路径变化后严格拒绝混入原轮次恢复，历史读取不要求重新求解。

快速入口见 [README](../README.md)，完整运行、配置与数据说明见 [使用指南](user_guide.md)，当前验收见 [迁移验证](migration_validation.md)，历史设计见 [模块化方案](modularization_plan.md)。

> 现已独立迁移到 `CODE/deburring_re`，包名为 `deburring_re`。旧路径兼容转发层不再保留；实际入口见 [README](../README.md)。

# 泡沫修边可达性分析模块化方案

整理日期：2026-11-13。依据当前 `CODE/deburring` 与上游 `ai_trim_curobo_latest` 的 `4359c37` 接口编写。

本方案的主分析链模块拆分及持久位姿检查库已于 2026-11-13 实施。实际目录、API、保存字段和运行命令见 [模块实现说明](module_guide.md)。旧结果格式保留读取兼容；新工程使用独立包名及入口；下文包含后续可扩展的目标对象与目录，不表示每个建议类或分片目录均已建立。

## 1. 对所提分层的判断

“预处理 → RM4D 建图 → 建图恢复 → 完整规划验证 → 可视化”的总体思路合理。建议将第三层命名为 **完整位姿精查与可复用结果层**，代码包名用 `refinement`。如果保留“建图恢复”的叫法，应明确它恢复的是完整目标的检查条件和证据，不是恢复出一张精确的四维场景可达图。

需要明确四个边界：

1. **TCP 转 EEF 是参考系变换。** 只有选定的 EEF/地图参考点本身满足首末轴几何要求，才能使用对应 RM4D 降维。当前选择 `J6`，不是把任意偏心 TCP 都变成了对称机构。
2. **原始机器人地图独立于具体工件。** 建图与任务预处理可以分别运行；更换工件、刀具后通常复用相同机器人运动学地图，重新换算目标和精查。
3. **精查结果必须保留完整位姿。** 不同基座方位、EEF 滚转和关节支路可能落入同一 RM4D 格子。一个完整位姿未找到合法根，不能据此将整个四维格子置为不可达；精查通过也不能代表该格子的所有姿态都通过。
4. **固定环境仍单独验证。** Phi/FK/限位/自碰撞层不包含墙、桌面、工件的场景碰撞。墙体造成的方向不对称不会在这一层被消除或恢复，须在实际基座和工件工况下检查。

建议最终形成三个独立保存、相互引用的数据层：

| 数据层 | 内容 | 主要复用范围 |
|---|---|---|
| `RawRm4dMap` | 四维采样观测地图、正向和逆向查询信息 | 同机器人、地图坐标系、关节范围及建图策略 |
| `PoseCheckStore` + `RelativeReachabilityMap` | 完整 EEF 位姿的检查证据；在任务/基座/区域上的预筛投影 | 相同运动学、求解策略和自碰撞条件下的相同目标；同一任务的等效相对位置 |
| `SceneValidationStore` | 指定基座、工件偏移和固定环境下的完整规划与验证 | 相同场景、目标、规划策略和计算身份的工况 |

`PoseCheckStore` 是稀疏的完整位姿证据库，不要求构建稠密六维数组；`RelativeReachabilityMap` 是任务专属的位置台账，不覆盖通用 RM4D。

## 2. 总体数据流

```mermaid
flowchart TD
    A[机器人 URDF / 限位 / 地图参考系] --> B[机器人模型与对称性核验]
    B --> C[RM4D 建图或加载已有地图]
    D[工件采集 / 场景配置 / 刀具配置] --> E[感知与固定切削参考]
    B --> F[TCP 到 EEF 完整位姿换算]
    E --> F
    C --> G[候选生成 / 查表排序 / 外扩 / 细化]
    F --> G
    G --> H[完整位姿精查 Phi / FK / 限位 / 自碰撞]
    H --> I[相对位置与区域台账]
    H --> P[(可复用位姿检查证据库)]
    P --> H
    I --> G
    E --> J[原始基座完整规划参考]
    J --> K[按原点保留区域数筛选全部候选]
    I --> K
    K --> L[逐基座完整场景规划与验证]
    I --> M[已保存相对图上的七档窗口查询]
    M --> N[入围基座逐档实际场景复核]
    L --> N
    C --> O[只读结果投影 / 可视化 / 回放]
    I --> O
    L --> O
    N --> O
```

原始基座参考的完整规划只算一次。其最终保留区域数确定完整评估门槛；它可以在一般候选完整评估队列形成前独立完成，不必强行把所有模块串成一次不可分割的大函数。

固定环境进入“完整场景规划与验证”，不进入通用地图和默认相对预筛。报告模块在任意阶段都能读取已提交的结果并生成部分报告，无需等待整轮结束。

## 3. 模块功能与输入输出

以下是目标模块，不是对当前目录名的简单改名。

| 模块 | 负责功能 | 主要输入 | 主要输出 | 不承担的职责 |
|---|---|---|---|---|
| `domain` | 定义共享数据类型、坐标系、单位、状态、ID、依赖协议；不是运行阶段 | 无独立处理输入；对象的字段值由配置加载及各计算模块提供 | 供各模块构造和传递的类型、枚举与协议定义 | 不读取 YAML，不加载模型，不运行算法；不导入 `ai_trim`、Phi、cuRobo 或 Plotly |
| `configuration` | 读取配置、解析路径、校验用户参数，构造类型化配置 | `config/*.yaml`、CLI 指定的配置路径 | `RobotSpec`、`ToolSpec`、`MapSpec`、搜索/求解/输出配置等输入参数 | 不保存运行中产生的点云、目标数组、IK 根、轨迹或最终结果 |
| `preprocess` | 机器人/工具加载；感知；固定切削参考；TCP→EEF；参考系及对称性核验 | `RobotSpec`、`ToolSpec`、采集数据、姿态/切削参考配置 | `RobotModelRef`、`PreparedTask`、`SceneSpec`、`SymmetryCheck` | 不搜索基座，不生成每个基座的完整进退刀与连接计划 |
| `rm4d` | 标准四维坐标映射、离散建图、地图身份检查、正向查表、逆向种子 | 机器人 FK、`MapSpec`；查询时输入 EEF 目标 | `RawRm4dMap`、`Rm4dScore`、种子位置 | 不按任务区域裁决最终可达，不运行 Phi 或完整场景规划 |
| `refinement` | 完整位姿 Phi 根、项目 FK 复核、限位/周期处理、自碰撞、区域早停与聚合 | `PreparedTask`、候选基座、`IKPort`、`SelfCollisionPort`、已有检查证据 | `PoseCheckResult`、`RegionScreenResult`、`RelativeResult` | 不把墙碰撞混入通用精查缓存，不生成连续关节轨迹 |
| `search` | 整数网格去重、排序、条带调度、外扩、细化、原点门槛、七档窗口及完整评估队列 | 搜索配置、地图分数、相对结果、原点完整规划参考 | `PlacementQuery`、`ValidationQueue`、`OffsetWindow`、前沿记录 | 不直接创建 GPU 场景，不实现 IK 和规划算法 |
| `validation` | 每个实际工况的场景换系；调用完整规划；汇总恢复、最终覆盖与验证范围 | `PreparedTask`、`PlacementCase`、`SceneSpec`、`PlanningPort` | `FullPlanResult`、几何版本、轨迹、验证和失败证据 | 不修改首次固定目标全集，不因部分通过而丢弃轨迹 |
| `reporting` | 只读汇总、统计、三维位置图、区域标注、路径回放、静态图及自包含 HTML | 结果仓库快照、已保存几何和轨迹 | `ReportProjection`、CSV、HTML、PNG | 不运行新 IK、恢复测试或碰撞判断，不回写原始判定 |
| `application` | 用例编排、CLI、进度、中断、资源与服务生命周期 | 用户配置、模块服务和存储端口 | 本次运行状态及产物路径 | 不实现几何、地图或碰撞细节 |
| `infrastructure` / `adapters` | 文件与索引、缓存、Phi 进程、项目 FK、上游规划/碰撞适配 | 协议请求及完整计算身份 | 具体后端响应、持久化证据 | 不决定候选保留政策 |

`domain` 不是流程图里的第一站，不存在“先运行 domain，再运行预处理”的调用关系。它相当于共用的数据格式定义：例如 `PreparedTask` 规定目标数组、区域索引和参考系有哪些字段，但实际读取工件、生成数组并构造这个对象的是 `preprocess`。`FullPlanResult` 的定义也在这里，字段值由 `validation` 计算产生。

数据实例的来源如下：

| 数据类别 | 值从哪里来/由谁构造 | 定义与保存位置 |
|---|---|---|
| 搜索范围、分辨率、刀具参数、误差门限、预算和文件路径 | 用户填写 YAML，`configuration` 读取校验 | 配置值在 `config/*.yaml`，类型化配置定义在配置代码中 |
| `RobotModelRef`、`SymmetryCheck` | `preprocess` 读取 URDF、限位并实际核验 | 共享类型定义在 `domain`，已产生的数据存入运行证据 |
| `PreparedTask`、TCP/EEF 目标和区域索引 | `preprocess` 感知和变换计算 | 同上；数组进入 `prepared/*.npz`，元数据进入清单 |
| `RawRm4dMap` | `rm4d` 建图或读取已有地图 | 类型定义在 `domain`，地图数据在地图资产目录 |
| `PlacementQuery`、`OffsetWindow` | `search` 枚举、排序和窗口聚合 | 类型定义在 `domain`，值在搜索与窗口台账 |
| `PoseCheckResult`、`RelativeResult` | `refinement` 调用 Phi/FK/自碰撞并聚合 | 类型定义在 `domain`，值在精查证据库和相对结果目录 |
| `FullPlanResult` | `validation` 调用完整规划后构造 | 类型定义在 `domain`，值在逐工况/逐尝试证据目录 |
| `ReportProjection` | `reporting` 读取已保存事实后构造 | 类型定义在 `domain`，值在报告投影和网页产物 |

因此，**统一整理用户可调参数到 `config` 合适；将所有共享数据类型和运行结果都放到 `config` 不合适**。配置描述“这次想怎样计算”，结果描述“实际算出了什么”。用户参数和结果即使都能序列化为 JSON，也不应共用一个可变配置对象。

```text
config/*.yaml
    └─ configuration 加载、校验 → 类型化配置 → 各计算模块

URDF / 采集数据 + 类型化配置
    └─ preprocess → PreparedTask → refinement → RelativeResult
                                      └─ validation → FullPlanResult
                                                          └─ reporting

domain：被上述模块导入的共享类型定义，不是产生这些数据的运行步骤。
```

配置加载代码与计算模块可以依赖共享的 frame/状态类型；`domain` 不反向读取配置或导入配置加载器，避免循环依赖。各算法也应只接收自己需要的参数或类型化配置，不接收一份可随意修改的全局 Settings。

当前规模不必一开始建立完整 `domain/` 目录：可以先用一个 `contracts.py` 或 `data_models.py` 保存跨模块公共类型，保留现有 `configuration.py` 负责配置。只被一个模块使用的内部结果类型留在该模块，公共类型增多后再拆包；`domain` 是职责名称，不要求采用完整领域驱动设计框架。

### 3.1 预处理与参考系契约

统一规定：`T_A_B` 将 B 系坐标映射到 A 系；几何持久化使用 mm，关节角使用 rad。FK 后端内部的 m 制单位在适配边界显式转换。数组名必须标出参考系和点类型，不能混用刀尖、EEF 和控制器 TCP。

定义：W 为原始现场参考系，B 为候选基座系，M 为 RM4D 首轴参考系，E 为地图末端 EEF（当前 J6），K 为刀具 TCP。

```text
T_B_E = inverse(T_W_B) @ T_W_K @ inverse(T_E_K)
T_M_E = inverse(T_B_M) @ T_B_E
```

`T_W_B` 仅改变位置，安装朝向固定；`T_B_M` 保存实际首关节零位坐标系，不默认等于基座原点。对每个刀具完整姿态做上述换算，不能用一个固定世界平移代替偏心安装变换。

`PreparedTask` 至少包含：固定原始必需区域 ID、感知拒绝、工具姿态拒绝、原始区域几何、含既有延长/过切的切削参考、TCP 与 EEF 目标、区域/目标索引、基准工件位移、相机变换及目标生成配置身份。目标全集在后续恢复中保持不变。

对称性核验分别记录首轴旋转关系、末轴转动时 EEF 原点与 Z 轴的不变性、关节范围及适用性说明。核验不是现场防碰撞证明；不满足所选地图假设时，停止该地图后端或显式换用其他后端，不静默继续。

### 3.2 RM4D 核心的封装

“原生 RM4D”建议指清晰隔离的原算法表示、建图和查询接口。当前 `rm4d_prefilter.py` 是本工程的 NumPy 实现，并非直接调用原论文包。第一阶段保留现有后端及坐标定义；若以后接入参考实现，使用相同接口、不同 `backend_id`，分别验证和保存地图。

建图依赖机器人模型、地图参考系、关节范围、采样策略、分辨率和随机种子，不依赖某个工件、基座搜索域或网页代码。当前建图策略是 `fk_observed`，仅记录 FK 采样观测；应显式保存这一策略，不能把它称为已经过滤自碰撞和场景碰撞的地图。

地图单元状态保持 `observed / unobserved / out_of_domain` 的查询语义。未观测、超出地图和查表命中都允许进入后续精查，不作为整个目标无解或可执行的最终判断。

### 3.3 “建图恢复”的实际实现

建议拆成两个服务：

```text
PoseRefiner.check(full_eef_target, check_spec) -> PoseCheckResult
RelativeEvaluator.evaluate(prepared_task, placement_query) -> RelativeResult
```

`PoseRefiner` 针对完整 EEF 位姿：规范化四元数符号 → 查相同身份的已有证据 → Phi 求根 → 以项目 FK 校正/复核 → 根去重 → 合法周期和限位检查 → 自碰撞检查 → 保存逐候选证据。

`RelativeEvaluator` 负责将基座换算后的目标与区域关联。保持当前“区域内遇到未通过点就停止其余点、其他区域继续”的策略，明确记录未检查点，最终计算通过区域数与覆盖率。

这一层有两种典型增补：RM4D 命中但完整姿态未通过；RM4D 未观测但实际 Phi/自碰撞筛选通过。两者都保存为独立完整位姿证据及任务投影，**不修改原始四维观测数组**。

每个 `PoseCheckResult` 保存 `evaluation_scope=kinematic_limits_self_only`；`environment_status`、`continuous_path_status` 为 `not_evaluated`。保留当前预筛“每个独立根选择一个限位内周期代表做自碰撞”的检查范围；合法周期总数、实际检查节点数分别记录，连续支路与周期展开仍由完整规划处理。

有限次求解未返回根或所有返回候选被拒绝，默认是“当前求解与候选集未通过/未决”，不升级为整个目标物理无解。预筛通过只说明每个已检查目标有候选，不说明这些候选构成同一条连续轨迹。

### 3.4 搜索与七档复用

搜索服务只消费地图分数和精查结果，并保存每次调度依据。继续保留：初始网格、逆地图种子、同 c/h 条带优先、按区域覆盖/RM4D 覆盖/内部裕量/位移排序、可行区域见证驱动外扩、局部细化、位置资源护栏。

当前“恢复原点参考 → 以其完整链保留数 N 设门槛”的规则独立成 `CandidatePolicy`。原始基座完整链保留区域数未决时，不能默认 N=0。所有预筛全通过，或预筛通过区域数严格大于 N 的位置进入完整规划，排序仅决定先后，不恢复前 30 个截断。

沿固定相机 X 方向 u 平移工件时：

```text
工具目标相对基座：p_W_baseline + d*u - b
等效相对位置：beta = b - d*u
七档候选：交集 RelativeResult(beta)，d = -150,-100,...,150 mm
```

默认复用范围是同一固定切削参考的相对筛选，不是完整场景轨迹。原始常规位置图与派生窗口分别保存；域外索引标为缺失，未知不填成通过。未知/未找到候选的前沿不能写成“已证明不可达”；资源截断须独立保留。

### 3.5 完整规划验证

`validation` 针对一个 `PlacementCase` 构建独立场景：相机/工件换系、固定墙和设备保持 W 系位置、障碍在 B 系减去基座位移、检测桌面平面同步换系。

经 `PlanningPort` 调用现有链：几何生成 → 已有拆分/适用退刀恢复与分析专用几何剔除 → 连续 IK/分支图 → BLIT* 自由连接 → TOPP-RA → 稠密 FK 和碰撞复核 → MoveJ 端点检查 → 固定区域全集覆盖判定。缓存命中不能省略最终 fresh 复核。

Phi 供应方在原规划器重建和几何恢复后仍必须保持同一显式注入；不改上游源码和全局绑定。当前从异常调用上下文定位几何失败来源的逻辑留在上游适配器内部，并记录兼容基线；不能把调用帧识别散落到领域服务。

相同基座的 d=0 工况可引用身份完全相同的基准完整规划；非零偏移仍按实际固定环境复核。首尾 MoveJ 只有端点证据时，保留 `full_cycle_status=unknown_movej_path`，不把 TrajP 子任务通过显示成完整控制器周期已经验证。

## 4. 统一输入输出对象

优先使用 `dataclass(frozen=True)` 和只读 NumPy 数组；大数据通过带摘要的 `ArtifactRef` 引用。避免继续在跨模块接口中传递可变上游 worker、整份原始 Settings 字典或临时修改属性的对象。以下是共享运行数据类型；用户可调参数类型集中在配置代码中，不将这些结果对象当作配置项。

| 对象 | 必需字段与语义 |
|---|---|
| `RobotModelRef` | 模型内容摘要、关节名/限位、EEF frame、地图参考系、FK 后端版本 |
| `PreparedTask` | `task_id`、固定 `required_region_ids`、工具及目标生成身份、目标数组引用、索引和基准变换 |
| `RawRm4dMap` | `map_id`、后端与建图策略、模型身份、坐标定义、分辨率、观测数组引用、对称性核验 |
| `PlacementQuery` | 稳定 `query_id`、整数 a/c/h、实际 W 系平移、来源网格/种子、地图分数、调度状态 |
| `PoseCheckResult` | 完整 EEF 目标、`pose_query_id`、检查身份、Phi/FK/限位/自碰撞逐根证据、检查范围、耗时 |
| `RegionScreenResult` | 区域 ID、已查/未查目标、各点检查引用、首个阻塞点引用、通过状态；首个阻塞只作数据字段 |
| `RelativeResult` | `query_id`、目标身份、逐区域结果、通过区域和计数、未评估项、证据级别 |
| `PlacementCase` | `base_candidate_id`、`case_id`、实际基座姿态、工件偏移、固定环境及支撑面身份 |
| `FullPlanResult` | 工况/尝试 ID、整体状态、固定目标/通过/缺失区域、子任务 TrajP、MoveJ 端点、完整周期状态、终止与触发原因、轨迹引用 |
| `OffsetWindow` | 中心基座、七个相对查询 ID、各档已知状态、共同区域、窗口选择理由、实际复核结果引用 |
| `ReportProjection` | 仅由已存事实生成的行/区域矩阵/统计/详情索引，附原始证据引用与投影版本 |

建议区分 `evaluation_state`（排队/运行/完成/中断）与 `outcome`（通过/部分通过/本次失败/未决/错误/未评估）。一个已完成的失败是可保存、可恢复的算法结果，不等于物理不可达证明。

完整规划必须分开记录 `trigger_reason`、`terminal_reason`、`recovery_action` 和最终覆盖。当前 `primary_reason` 兼作触发和终止分类的问题通过新增字段解决；历史字段保留，不根据旧总失败信息推测每个区域的具体原因。

拟议的应用层接口如下，仅用于说明边界，不是已经新增的 API：

```python
prepared = preparation.prepare(task_spec, robot_spec, tool_spec)
raw_map = maps.build_or_load(robot_spec, map_spec)
reference = validation.validate(prepared, origin_case)

for query in search.next_queries(raw_map, prepared):
    relative = refinement.evaluate(prepared, query)
    search.observe(query, relative)

queue = search.select_all_qualified(reference)
for case in queue:
    validation.validate(prepared, case)

windows = search.select_offset_windows()
for case in search.real_scene_cases(windows):
    validation.validate_or_reuse_identical_baseline(prepared, case)

reports.export(store.snapshot())
```

实际逐阶段提交、异常保存与资源释放由应用层统一完成；每个服务返回结构化结果，不通过修改另一个服务的对象属性传递状态。

## 5. 复用与缓存身份

“恢复/精查可以复用”建议同时支持内存缓存和持久化证据加载，但区分两者的统计。`SessionCache` 继续作为会话内 LRU；下次运行加载已完成位置不是加载历史内存缓存。现已增加 `PoseCheckStore` 保存完整位姿的综合精查证据，换工具会使相关综合证据失效。本阶段没有独立的跨运行 Phi 原始根库。

| 层级 | 精确复用键/依赖 | 变化后怎样处理 |
|---|---|---|
| RM4D | FK/模型、限位、地图 frame、核心算法/后端、建图策略、采样配置 | 任一相关项变化生成新 `map_id`；换工件和换网页无需重建 |
| Phi 根及项目 FK 校验 | 完整 EEF 位姿、Phi wheel/模型、项目 FK 模型、修正规则及误差门限 | 同一完整目标才复用；不以 RM4D 格子作为键 |
| 自碰撞候选 | 精确 q、工具/机器人碰撞几何、排除对、余量、后端版本 | 基座刚体平移可共享；换工具/几何/余量失效 |
| 前缀 FK | 链内容、link 索引及精确关节前缀 | 本体 CAD 链和工具链分别标识；不把近邻 q 取整合并 |
| 区域/相对位置聚合 | 实际目标数组与索引摘要、相对位置、点检查身份及早停策略 | 改切削参考、工具变换或采样密度后重新聚合 |
| 工件及固定环境检查 | 精确 q、实际 B 系场景、工艺阶段、模型子集、净空与策略 | 不能只按 q 跨基座共享；未证明场景等价则重新查询 |
| 完整规划 | 全部目标、基座/偏移/场景、起点、规划及动态参数、算法身份、预算 | 相同工况可引用；预算/策略改变时保留旧尝试并产生新尝试 |
| 可视化投影 | 已提交证据快照、投影与前端版本 | 只重建报告，不使机器人地图和已完成求解失效 |

本次持久化使用 JSON 清单、既有 NPZ 轨迹文件与 SQLite 位姿库。每个位姿的小型候选 NPZ 作为 SQLite BLOB，与元数据在同一事务提交，避免大量小文件；未提交事务在中断后回滚。外部有上限的 NPZ 分片留作大规模证据库扩展，不与本次迁移同时引入。

位姿规范化只包括已定义的单位、frame 和四元数正负号等价处理，不用毫米或角度四舍五入合并不同目标。未决和服务异常可以保存诊断，不作为永久无解证据；是否重试由求解配置和尝试政策决定。

依赖摘要使用相关文件内容和算法参数，不把输出目录、绝对工作区路径和无关网页版本混入通用地图/求解身份。原始源码快照仍完整保存供追溯，计算兼容性由模块级依赖契约判断，不能直接忽略现有严格恢复检查。

## 6. 用于结果分析和可视化的保存数据

### 6.1 建议产物结构

```text
artifacts/
  maps/<map_id>/
    manifest.json
    observed.npz
    symmetry_check.json
  pose_checks/<check_spec_id>/
    manifest.json
    index.sqlite
    shards/*.npz
    records/*.jsonl
  runs/<analysis_id>/
    manifest.json
    effective_config/
    prepared/                 # 工具、场景、目标与原始区域索引
    search/                   # 登记位置、前沿、排序和候选队列
    relative/                 # 基准相对位置预筛及逐点证据引用
    windows/                  # 七档源查询及交集，独立于常规图
    validations/<base_id>/<case_id>/attempts/<attempt_id>/
    summaries/                # 可重建的逐基座、区域、工况与失败摘要
    visualization/            # 自包含 HTML / 静态图 / 投影清单
    progress.json
    events.jsonl
    cache_statistics.json
```

地图和精查库是跨任务资产；运行目录保存明确的引用和摘要。默认结果包应能读到任务报告必需的数据：`prepared` 保存任务目标和展示几何；每个相对结果保留本次实际使用的点检查记录或其本地导出，不要求接收者访问原工作区的全局 SQLite。可视化文件依赖相对资源时，打包清单自动列出；自包含 HTML 继续支持单文件分发。

### 6.2 必存数据与可视化用途

| 数据 | 关键内容/数组 | 支持的分析 |
|---|---|---|
| 身份与配置 | 数据 schema、模块版本、URDF/工具/场景/Phi 摘要、随机种子、预算、frame/单位、计算时间 | 判断两份结果是否可比较、复用与恢复 |
| 原始 RM4D | `observed` 四维 bool 数组、shape、轴顺序、原点/步长、采样数、建图策略、首轴变换 | 原始地图、命中/未观测、地图内部裕量；保持原图可追溯 |
| 模型与现场几何 | 机器人可视网格、工具参数/网格、关节链、相机/工具变换、工件展示点云、固定障碍与支撑面 | 三维机器人、刀具、墙体及工件对齐展示 |
| 固定目标与索引 | `tcp_targets_world_mm[N,4,4]`、`eef_targets_world_mm[N,4,4]`、区域/路径偏移索引、稳定目标 ID | 通过/拒绝区域定位，比较 TCP 与 EEF，无轨迹时显示参考几何 |
| 基座台账 | `query_id`、a/c/h、W 系平移、来源、地图分数、预筛状态、调度/未入选原因、前沿与资源截断 | 全部位置点云、切片、覆盖率与未评估分布 |
| 位姿精查 | 精确目标、实际 Phi 请求/求解身份、独立根、校正前后 FK 误差、合法周期数、实际自碰撞掩码/部件对、未查项 | 区分无返回根、FK 超差、限位拒绝、自碰撞拒绝；候选审计 |
| 区域预筛 | 固定区域 ID、已查和跳过点索引、点检查引用、通过区域数、长度覆盖、检查级别 | 各区域通过率、早停范围、位置详情与区域矩阵 |
| 每次完整规划 | 实际工况身份、整体/子任务/端点/周期状态、固定目标/通过/缺失区域、触发/终止原因与预算 | 正常结果与部分结果完整保留，解释失败位置 |
| 几何版本与恢复 | `geometry_revision_id`、逐段 TCP 位姿数组、段来源区域、`kind`、`phase`、`execution_mode`、自由核心范围；每次剔除与重建记录 | 还原恢复过程、显示全部拒绝区域、按工艺相位配色 |
| 轨迹与最终验证 | `q_rad[M,6]`、`time_s[M]`、笛卡尔参考及其 frame/点类型、稠密 FK/碰撞结果、原采样索引、MoveJ 端点 | 实际关节回放、精度与碰撞定位，防止参考路径冒充已验证运动 |
| 失败和诊断事件 | 尝试/几何版本/区域/段/目标引用、异常链、具体拒绝原因、真实失败位姿及是否执行过诊断 | 按阶段/终止原因统计，展开单点或多点失败证据 |
| 七档窗口 | 七档偏移、七个相对源查询 ID、共同区域、缺失/未知源、逐档真实验证引用 | 复用来源审计，区分窗口候选和固定环境验证 |
| 计时与缓存 | 各阶段耗时、请求/唯一查询/命中/跨位置命中、淘汰/字节、诊断时间、恢复次数 | 定位瓶颈，避免把缓存命中率直接当总加速比例 |

原始定量数组保持计算精度；网页可以抽样显示，但必须保存原始样本数、显示索引和对应文件引用。不能在证据保存前只保留抽样轨迹。

同一 `waypoint_index` 在不同恢复轮次可能指向不同目标。定位数据必须使用 `(attempt_id, geometry_revision_id, segment_id, local_target_index)` 加上目标位姿摘要，不用全局 waypoint 整数独立关联所有历史版本。

### 6.3 失败区域标注与统计规则

每条区域拒绝记录至少有下列字段；缺失信息为 null，不根据整次规划总失败推断逐区域原因：

```json
{
  "source_region_id": "...-region-013",
  "attempt_id": "...",
  "geometry_revision_id": "...",
  "stage": "ik",
  "reason_code": null,
  "recorded_reason": "已有的逐区域拒绝记录",
  "diagnostic_status": "not_run",
  "failure_target_ref": null,
  "marker_position_world_mm": [0.0, 0.0, 0.0],
  "marker_position_source": "reference_path_midpoint"
}
```

上例坐标只是 schema 示例，实际导出必须取已有几何，不写占位点。`failure_target_ref` 只有能够明确对应这个区域及这个版本时才填写；有实际失败坐标时保存其 frame 和来源，不能将整次规划的一个失败目标分配给所有区域。

网页继续按用户已确定的表达：已记录拒绝区域统一红点加编号；缺少具体拒绝记录的未保留/未验证区域另色显示；标注点为参考路径中点时明确说明，不突出一个“首个失败末端”。悬停只展示已有原因，额外诊断未执行就不推测具体拒绝原因。

正常路径统一为切削绿、进出刀橙、自由连接蓝，每类一个图例；区域/段 ID 放入悬停信息。回放使用保存关节轨迹，只有目标几何时不生成虚构姿态或运动。

统计分别按“唯一完整工况尝试”“基座位置”“区域”和“诊断候选”计数；恢复内部多次失败不混入最终工况数量。部分通过属于未覆盖全部任务的结果，保留其轨迹、通过数量与拒绝区域，不用“失败总数”掩盖部分结果。

## 7. 建议代码目录及当前代码迁移位置

工程根目录现有 `config/` 继续存放 YAML 参数文件；配置加载代码位于 Python 包内。两者与共享运行数据类型分开。

```text
src/deburring_re/
  configuration.py # YAML 加载、参数校验、类型化配置；不存算法结果
  contracts.py     # 共享运行数据与协议，不读取配置
  preprocess/      # robot.py / task.py / targets.py / symmetry.py
  rm4d/            # coordinates.py / builder.py / queries.py / artifacts.py
  refinement/      # poses.py / relative.py（区域聚合暂在 relative）
  search/          # grid.py / scheduler.py / policies.py / windows.py
  validation/      # service.py / scene.py / outcomes.py
  reporting/       # projection.py / summaries.py / export.py / figures.py / replay.py
  infrastructure/  # io.py / result_store.py / pose_store.py / cache.py / identity.py / budget.py
  adapters/
    phi/           # bridge.py / provider.py
    upstream/      # 当前独立适配类及 geometry_recovery.py
  application/     # services.py / workflow.py / cli.py
  viewer/          # 已有前端资源；独立工作空间脚本暂保留工程根入口
  __main__.py
```

| 当前文件/入口 | 建议拆分到 | 迁移重点 |
|---|---|---|
| `configuration.py` / 工程根 `config/*.yaml` | 保留配置入口；必要时再拆配置类型和加载器 | 集中用户参数；不把点云、目标、IK 根和规划结果塞回配置 |
| `scene.py` | `preprocess`、`validation/scene.py`、身份/配置基础设施 | 感知与目标生成和每个实际工况换系分离；显式持有工具逆变换 |
| `rm4d_prefilter.py` | `rm4d` | 纯核心数学/建图/查表与任务排序脱耦 |
| `evaluation.py::relative_evaluate` | `refinement` | 位姿检查与区域聚合拆分；保存真实检查范围 |
| `evaluation.py::full_evaluate` | `validation/service.py` + 上游适配 | 运行编排、证据导出和结果分类拆开，不复制规划算法 |
| `evaluation.py::save_plan` | 上游证据导出适配器 | 将原 `TrimPlan` 转为稳定领域几何/轨迹记录 |
| `base_search.py` | `search` + `application` | 调度器提交任务，不直接持有上游 worker；七档独立为派生操作 |
| `candidate_selection.py` / `grid.py` | `search/policies.py` / `search/grid.py` | 保持当前门槛、整数 ID、条带和去重语义 |
| `phi_provider.py` / `phi_bridge.py` | `adapters/phi` | Phi 进程和上游本地 IK 接口留在边界，领域层只看协议 |
| `cache.py` / `result_store.py` / `io.py` | `infrastructure` | 内存缓存、持久化证据和查询投影分开，保留原子提交 |
| `geometry_recovery.py` / `candidate_audit.py` / `upstream_adapter` | `adapters/upstream` | 供应方私有结构与诊断隔离，统一导出事件和证据 |
| `visualization.py` / `viewer` | `reporting` | 读取、投影、统计、展示分离，前端只消费稳定报告 schema |
| `workflow.py` / `cli.py` / `replay.py` | `application`、报告/回放用例 | 入口管理资源；已保存回放无需创建求解器 |
| 独立雅可比/碰撞/外壳脚本 | 可选 `workspace` 用例，旧脚本保留薄入口 | 共用模型/场景/报告数据契约，保持独立分析身份，不作为 RM4D 精查的必经步骤 |

不要为每个小函数建立一个包。上表目录是职责边界；第一阶段可以每个包只有少量文件，按实际依赖拆分。保持现有 `check / build-map / run --resume / report / replay` 入口；是否新增阶段命令，在服务接口稳定后决定，避免一开始扩展过多 CLI。

## 8. 分阶段实施与验收

| 阶段 | 工作 | 完成标准 |
|---|---|---|
| 0：固定行为基线 | 固定当前配置和少量已保存成功/部分/失败/未决证据；记录现有输出 schema | 能只读重现当前统计，明确历史记录缺失的字段 |
| 1：契约和兼容读取 | 增加统一 frame、状态、身份、领域对象和旧结果 Reader | 旧结果无需修改即可导出新报告投影，缺失证据保持未知 |
| 2：抽出预处理和 RM4D | 迁移现有 FK、目标换算与地图接口，保持后端和参数 | 固定输入的目标和 RM4D 索引/命中与迁移前一致 |
| 3：拆分精查和验证 | 将 relative/full 两个入口拆为服务，以现有适配器接入 | Phi-only、早停、恢复和最终门控保持原行为；上游源码摘要不变 |
| 4：抽出调度和仓库 | 保持全部合格候选完整评估、外扩、细化、七档复用、恢复进度 | 唯一位置不重复评估，来源保留；中断不丢已完成工况 |
| 5：增加精查跨运行复用 | 已加入按完整位姿/依赖身份索引的 `PoseCheckStore` | 相同完整身份复用；换工具重新计算综合证据。独立原始根持久库留作扩展 |
| 6：报告解耦与打包 | 统一投影、失败标注、三类路径图例和自包含导出 | 无 Phi/GPU/规划器也能查看、统计和回放已存数据 |

必要验收项：

- TCP→EEF→TCP 往返一致；偏心刀尖随 q6 移动，而选定 J6 地图参考点满足所声明的检查。
- 相同四维格子内不同完整位姿具有不同精查键，失败不会覆盖整个原始格子；地图未观测仍能记录精查通过。
- 相同 q 换工具后相关自碰撞失效；换基座/固定环境后环境碰撞不能误用另一场景的通过结果。
- 一次切削点预筛通过不增加连续路径或环境已验证标记；未找到候选不伪装成物理无解。
- 七档 beta 关系与固定环境分离；d=0 只引用真正相同的基准工况，非零偏移保留独立实际验证。
- 始终用首次固定必需区域集统计覆盖；恢复剔除后只能得到子任务通过或 partial，缺失区域与拒绝原因不丢失。
- 旧结果回归至少覆盖当前 1943 个位置、569 个基准完整评估、176 个部分通过结果的只读汇总一致性；这不要求重新运行全域规划。
- 实际规划采用有限小域验证，不要求关节轨迹逐浮点位相同，但每条新轨迹都必须经过原最终门控；随机/预算变化须独立记录。
- SIGTERM/SIGKILL 后已提交工况不重复执行，未提交工况保留旧尝试并重算；算法、参数和模型身份变化不直接混入旧恢复会话。

重构后的第一目标是职责和证据清晰、可独立调用与复用。性能收益仍以计时和缓存开关对照为依据；不将模块拆分、恢复次数增加或缓存功能存在本身当成提速证明。

## 9. 实施后代码依据

- [共享运行数据](../src/deburring_re/contracts.py)、[配置加载和类型](../src/deburring_re/configuration.py)。
- [任务预处理](../src/deburring_re/preprocess/task.py)、[TCP→EEF](../src/deburring_re/preprocess/targets.py)、[对称性检查](../src/deburring_re/preprocess/symmetry.py)。
- [RM4D 建图](../src/deburring_re/rm4d/builder.py)、[查询](../src/deburring_re/rm4d/queries.py)。
- [完整位姿精查](../src/deburring_re/refinement/poses.py)、[区域聚合](../src/deburring_re/refinement/relative.py)、[完整规划](../src/deburring_re/validation/service.py)。
- [搜索](../src/deburring_re/search/scheduler.py)、[七档窗口](../src/deburring_re/search/windows.py)、[候选政策](../src/deburring_re/search/policies.py)。
- [持久位姿库](../src/deburring_re/infrastructure/pose_store.py)、[精查身份装配](../src/deburring_re/application/refinement.py)、[会话缓存](../src/deburring_re/infrastructure/cache.py)。
- [只读报告投影](../src/deburring_re/reporting/projection.py)、[派生表导出](../src/deburring_re/reporting/summaries.py)、[HTML 导出](../src/deburring_re/reporting/export.py)。
- [独立上游适配说明](archive/upstream_adapter.md)、[规划终态与触发原因核对](archive/planning_status_audit.md)。

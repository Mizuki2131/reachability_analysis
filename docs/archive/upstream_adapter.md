> 历史说明。运行目录和命令以新工程 [README](../../README.md) 为准；文中历史数值未重新计算。

# 4359c37独立可达性适配

可达性分析扩展全部位于 `src/deburring_re/adapters/upstream/`（原路径保留兼容转发）。原先加入 `ai_trim_curobo_latest` 六份Python文件的修改已迁移到此处，六份上游文件与 `4359c3765b599be69914bde6ea16dc72216d47ff` 完全一致；上游README中的可达性说明与接入文档一并移出。原有六组回放文档及README说明保留。

| 本工程适配类 | 负责内容 | 继续使用的上游能力 |
|---|---|---|
| `AnalysisTrajectoryPlanner` | 显式Phi供应方、无控制器DH的项目URDF初始化、真实展平目标快照、释放场景回调 | 全部切削/进退刀/段间轨迹计算、分支图、连续IK、稠密修正、TOPP-RA及门控 |
| `AnalysisCollisionGate` | 初始化时注入当前基座系的环境配置 | 静态预筛、完整模型及本体/剩余刀具GPU查询、诊断 |
| `AnalysisSelfCollisionChecker` | 共享原不可变几何，允许会话FK查询回调 | 原CAD凸包、两段刀具、安装拓扑排除、AABB/OBB及GJK计算 |
| `AnalysisCollisionPolicy` | 候选阶段共享精确自碰撞状态与FK缓存 | 原工艺分类、圆柱计数、连接屏障、BLIT*和稠密验证 |
| `AnalysisPostPerceptionWorker` | 使用上述类，注入共享体素，保存实际几何/失败上下文，释放独立场景 | 原随机种子绑定、几何阶段、局部修复、最终fresh验证和发布数组身份核验 |

这是显式创建的分析子类，不对上游模块、类、函数、全局缓存中的模型实例做替换或改写。原只读自碰撞模型通过私有属性字典视图复用；只读数组和原生计算入口共享，逐查询工作区保持独占。上游常规workflow仍直接创建原类。

需要初始化新参数的少数方法保留4359c37原实现及既有分析扩展；其他算法直接继承。`baseline.py`固定六份适配边界源码的SHA-256，运行前检查与worker创建均校验实际导入的工程及源码。上游更新后若身份不匹配会停止，需要先审计适配层再更新基线，不能直接绕过校验。分析输出的 `preflight.json`、`manifest.json` 保存该基线；完整源码身份同时覆盖本工程适配类。

原 `prepare_perception` 通过 `self._build_trajectory` 重建规划器，仍分派到分析子类并传入同一个Phi工厂；`GeometryRecoveryRunner`包裹分析实例的几何入口，原IK恢复继续使用同一几何链。失败观察器在原worker保存失败诊断后额外写入分析候选审计；不改变原异常类型、来源和恢复条件。

自碰撞状态与前缀 FK 缓存在本次会话内积累；模块化后另有完整位姿精查的 SQLite 持久证据库，见 [模块实现说明](module_guide.md)。`fresh=True`绕过共享自碰撞状态缓存和FK缓存，重新执行原FK/GJK；环境碰撞继续走原独立场景查询。已完成结果的恢复与会话内计算缓存分开记账。

命令与安装方式不变，见[README](README.md)。迁移改变源码身份，必须用 `run` 新建分析；原结果可继续用 `report` 查看，不能将迁移前后结果混入同一恢复会话。迁移前差异备份位于 `Output/upstream_adapter_migration_20261111_051333/`。

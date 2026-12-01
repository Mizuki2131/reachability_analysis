> 历史说明。运行目录和命令以新工程 [README](../../README.md) 为准；文中历史数值未重新计算。

# 模块化验收记录

2026-11-13，使用现有 latest Python 3.14、指定 Phi 3.12 wheel 和实际 NVIDIA GPU。主分析、地图和报告源代码在真实运行及恢复测试间保持相同身份。

| 验证 | 结果 |
|---|---|
| CPU 自动验证 | 11 项通过：偏心 TCP/EEF 换算、精确位姿键/四元数符号、不同工具身份隔离、持久库重开、损坏证据重算、未收敛不缓存、区域早停、全候选评估、已完成结果复用、提交前后崩溃恢复、只读报告及后端依赖隔离 |
| 历史结果 | 1943 个位置、569 个基准完整评估、176 个部分通过；候选选择与全部 1943 个七档窗口和迁移前一致 |
| RM4D | 同样 200 万 FK 采样，新旧数组逐元素相同，1115885 个观测格；不同版本文件分别保存 |
| 历史详情投影 | 四种终态样本的详情投影摘要一致，包含实际关节轨迹、几何和拒绝区域；前端 JS 内容未改 |
| 实际 3 点 | 相对预筛通过区域数分别为 17/16/15；完整链分别保留 11/13/11，均为 partial，均保存实际关节轨迹并通过原子任务最终验证和 MoveJ 端点检查 |
| 实际恢复 | 同配置 `run --resume` 成功，三个位置仍各只有两次尝试（预筛、完整链），没有重复完整规划；界面重新生成 |
| 实际持久证据 | 首轮写入 792 个完整目标。重开后抽取三个位置的目标均命中，候选重新计算项目 FK 和 fresh 自碰撞，误差/掩码核对通过 |
| 报告另存 | `report --output` 成功，原运行所有文件大小及修改时间保持一致，五份汇总 CSV 与原报告字节一致 |
| 上游 | 六份适配边界 Python 文件仍与 `4359c37` 的固定哈希一致 |

首次三点搜索阶段耗时约 **207 秒**，不含此前启动、感知和后续报告等开销；不以此推算全域总时间，也不把新增缓存当作已证明的总体加速。

实际小域结果：[打开页面](../../../deburring/Output/analysis_20261113_110201_802812/visualization/index.html)。这些是部分通过结果；全任务没有覆盖全部 17 个区域，控制器真实 MoveJ 曲线仍未验证。本次没有重新运行全域搜索。

详细证据：

- [综合验收 JSON](../../../deburring/Output/modularization_validation_20261113/validation.json)
- [历史回归 JSON](../../../deburring/Output/modularization_validation_20261113/historical_regression.json)
- [自动验证日志](../../../deburring/Output/modularization_validation_20261113/unit_tests.log)
- [恢复日志](../../../deburring/Output/modularization_validation_20261113/resume.log)
- [另存报告](../../../deburring/Output/modularization_validation_20261113/report_export/visualization/index.html)
- `Output/modularization_validation_20261113/source_before/` 保存迁移前分析包源码，供逐文件核对。

运行与配置见 [模块实现说明](module_guide.md)。本次源码/地图身份已变化，迁移前的旧分析只读保留，不能直接混入新版本恢复运行。

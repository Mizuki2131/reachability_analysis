> 历史说明。运行目录和命令以新工程 [README](../../README.md) 为准；文中历史数值未重新计算。

# 完整规划恢复与最终状态核对

核对对象为 `Output/analysis_20261110_135409_299025` 的30个基准完整链结果。6份相关运行源码的SHA-256与该轮manifest一致。本次依据源码、原异常链和逐次碰撞诊断核对；未重新规划或改变原结果。逐位置分类见该输出目录的 `planning_status_audit.csv` / `.json`。

后续实现说明：用户要求对下述13个初始几何失败位置增加逐段剔除恢复。该扩展现位于分析器geometry_recovery.py，通过实例geometry_runner覆盖初次几何和IK恢复中的几何重建，上游源码未改变。本文的13个几何直接退出仍描述历史运行；新行为与验证见README，不将新恢复结果混入旧运行。

## 恢复触发与最终结果

IK候选碰撞拒绝、相邻关节变化超过硬门控、加工块/段间连接失败，是恢复的触发原因。`attach_joint_trajectory_with_ik_recovery()` 在 `pipeline_planning.py:315` 捕获 `UnreachablePathError`，提取尚未拒绝的来源区域，先尝试拆开实际合并加工块；适用时再尝试下一退刀候选。仍不能恢复时，写入区域拒绝，重新生成笛卡尔计划并再次运行完整关节规划。

只有恢复函数成功返回后，分析器才按固定17个目标区域检查覆盖：全集通过为passed，剩余子任务轨迹通过但缺失区域为partial。本轮两个partial分别保留9/17和11/17，均通过子任务TrajP最终验证及首尾MoveJ端点检查。它们早先也发生过碰撞或连接拒绝，因此不能用首次触发原因区分partial和failed。

当前路径模式是 `transfer_geometry: surface_bootstrap`。`TrimPlanner.retry_contact_retreat()` 只对 `contact_retract` 生效；当前模式不会遍历该配置的退刀距离列表。加工块拆分和按失败来源剔除仍会进行。

## 几何异常与IK恢复的边界

分析器先调用原 `plan_from_perception()` 生成初始笛卡尔计划，成功后才进入 `attach_joint_trajectory_with_ik_recovery()`。原 `TrimPlanner` 将 `PathPlanningError` 包装为 `TrimPlannerError` 并向上抛出，未把任意几何失败统一转成带来源区域的 `UnreachablePathError`。

- 区域间转移在 `radial_surface_cruise.py::_connect_cut_endpoints_with_fallback()` 中先检查原连接，再尝试10级径向调平；全部失败后抛出几何异常，不自动进入区域剔除循环。
- 首次进刀在 `_build_segments()` 调用 `_radial_approach_positions()` 时检查端点工作空间；端点本身超界可直接抛出异常。该分支不经过上述区域间径向调平循环，也尚未进入IK恢复。
- 已进入IK恢复后，重新生成几何失败同样可以终止；除“没有可规划的刀具切削路径”外，也可能是其他几何错误。

因此，当前上游并不是“只要还有切削区域，就保证继续剔除直至得到子任务”。几何门控、稠密FK等验证仍有终止分支。恢复函数还会在没有新增可拒绝来源区域、超过最大尝试次数时终止；稠密FK异常直接向上抛出，本轮未触发这些额外终止条件。

## 本轮实际终态

| 最终结果 | 数量 | 真实退出或返回条件 |
|---|---:|---|
| partial | 2 | 剔除部分区域后，剩余轨迹通过最终验证 |
| failed | 15 | 已进入IK恢复，剔除区域后无可规划切削路径 |
| failed | 9 | 初始区域间几何连接经10级径向调平仍失败 |
| failed | 4 | 初始进刀端点工作空间检查直接拒绝 |

13个初始几何失败均没有 `collision_gate_attempt_*.json`，对应记录的退出阶段为geometry；15个恢复后无切削路径的异常链同时包含“IK拒绝后重新生成笛卡尔计划失败”和“没有可规划的刀具切削路径”。

原 `failure_summary.csv` 中的 `primary_reason` 可来自异常链内的IK触发原因。例如15个“恢复后无切削路径”仍归为 `ik_or_connectivity_failed`；partial的 `stage` 也可能指向首次阻塞的ik阶段。阅读时应结合最终planning_status与异常链。新增核对表将 `terminal_category` / `terminal_reason_cn` 与原触发分类并列，便于区分。

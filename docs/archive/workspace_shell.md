> 历史说明。运行目录和命令以新工程 [README](../../README.md) 为准；文中历史数值未重新计算。

# 半透明可达工作空间

[打开新版交互图](../../../deburring/Output/jacobian_workspace_20261112_023018_199406/reachability_workspace/index.html)。原始散点图与数组保留不变，新入口为 `workspace_shell.py`，界面在 `workspace_shell_viewer/`。

从工作区根目录运行：

```bash
uv --cache-dir /tmp/deburring-uv-cache run \
  --project traj_workflow/deburring/ai_trim_curobo_latest --no-sync \
  --with scikit-image==0.26.0 \
  python -B CODE/deburring_re/workspace_shell.py
```

`--with`将scikit-image置于独立叠加环境，不同步原规划环境或改动其锁文件。已有缓存时可增加 `--offline`。可传入其它已有雅可比结果目录；`--output`指定独立输出，`--shell-voxel-mm`调整外壳网格，`--closing-iterations 0`可完全关闭闭运算。

外壳使用135,474个已保存无自碰撞TCP姿态，以75mm网格得到34,567个真实命中格。闭运算只用一层六邻接结构，保留原始命中，保护离命中至少150mm的空域核心及其一层边界，并完整保留原始封闭空腔中至少8格的空洞。补齐3,894格后共38,461格，使用 `skimage.measure.marching_cubes` 的Lewiner算法提取等值面，得到23,320个三角面。不使用凸包、不全局填洞、不删除内部边界。原始占据表面可随时切换查看。

左图默认浅青色 `Mesh3d`、透明度0.20，可调0.15～0.25；没有密集三维散点层。少量 `Scatter3d` 只用于关节中心、TCP、原点、轴线和查询标记，最大的点序列仅6个点。机械臂连杆和两段新工具由冻结URDF关节链计算，显示所选体素中的真实最佳/最差采样姿态。XYZ三向滑块可同时启用，切片透明度可调；移动切片保持视角。

局部能力仍逐值保留原72,144个50mm体素的最佳、平均、最差ρ及近奇异比例。彩色切片只显示实际命中格，灰色片表示形态补齐，不能查询到ρ。右侧二维截面可点击查询，也可输入XYZ坐标。均值作为统计量显示，不虚构“平均姿态”；机械臂姿态可独立选择实际最佳/最差状态。可切换显示真实采样中最佳ρ≥0.10、0.15或0.20的区域，它们同样使用网格，不向补齐区域赋予能力值。

二值矩阵中1表示实际采样命中，0表示未观测，不能仅凭有限样本证明物理不可达。外壳是可视化估计，不增加IK、环境碰撞或完整路径可行性结论。沿用本次指定原图的关节限位及本体/工具自碰撞范围，未加入工件、桌面和固定环境碰撞。

结果保存在来源目录下 `reachability_workspace/`：

- `index.html`：自包含离线交互页面。
- `workspace_shell.png`、`workspace_xyz_slices.png`：实际浏览器导出的单截面与三截面图。
- `occupancy.npz`：原始占据、闭运算占据、受保护空域、网格原点及尺寸，实际观测格的最佳ρ；补齐格的ρ保持NaN。
- `meshes.npz`：原始/闭运算外壳及高可操作度网格，坐标单位mm。
- `local_capability.npz`：逐值保留原体素数组和代表姿态的原始索引。
- `summary.json`：参数、数据与实现哈希、依赖版本及来源范围。
- `numerical_validation.json`、`browser_validation.json`：实际数据与浏览器核验结果。

数值核验覆盖原TCP和体素计数、原最佳/最差ρ、128个实际状态的连杆FK、空洞保护、补齐格无ρ，以及原输入文件哈希不变。浏览器核验覆盖外壳类型和透明度、三向切片的位置、视角保持、原始表面对照、高可操作度区域、局部均值与最差姿态的实际工具FK，以及补齐格查询返回未知。

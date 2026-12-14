# BEM 实时聚焦接口

最终版本使用刚性表面 BEM 求解声场。阵元位于 z=0 的刚性挡板，空气为均匀介质，开放方向使用自由空间 Green 函数。声源为 [sinc Neumann 有限孔径](SINC_NEUMANN_SOURCE.md)。

## 固定场景

`BemSceneSolver(cfg).target_response(points)` 返回 `(目标数, 阵元数)` 复响应，不构建完整空间场。单焦点输出 `-arg(H)`；多焦点相干总和输出 `-arg(sum(H, axis=0))`。空间场采样和完整响应基仍作为可选接口保留。

```powershell
python src/main.py --config src/examples/bem_hand_16x16.yaml
```

手部示例网格位于 `data/meshes/hand_watertight.vtk`。更换网格时要求闭合、朝向一致；`obstacle_surface` 完成放置与重网格。

## 连续运动

`src/algorithm/bem/realtime.py` 的 `FocusSession` 复用矩阵与热启动：

```python
from algorithm.bem.realtime import FocusSession

session = FocusSession(centers, diameter, k)
session.set_surface(vertices, faces)
phases = session.phases(target)
```

后续刚体运动调用 `set_surface(vertices, faces, rigid_motion=True)`；相同面片拓扑的连续轻微变形调用 `deformed=True`。首次输入、新拓扑或独立形状使用默认调用。预条件器按帧数和迭代恶化情况刷新。

默认实时参数为 GMRES rtol=1e-2、512 面元块 Jacobi、float16 矩阵存储，散射孔径积分 3×8。严谨参考求解应使用更紧残差和更高积分阶数。

## 效率与范围

本机 RTX 4070 Laptop / 8 GB，12,914 手部面元、256 阵元的已记录稳态中位数：刚体单焦点 40.14 ms、双焦点 47.07 ms、连续变形复用 85.51 ms。首次冷启动约 32 秒；稳态统计不含 GUI、跟踪与硬件通信。

这些数值针对同拓扑、轻微帧间变化，不代表任意手部动作。完整测量条件与原始产物路径见 [合并后效率实测](BEM_MERGED_EFFICIENCY_RESULT.md)，理论见 [数学说明](BEM_MATHEMATICAL_JUSTIFICATION.md)。

运行 `python -m pytest tests -q` 验证 BEM、网格与控制链路。

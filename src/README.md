# 运行最终 BEM 求解器

在仓库根目录运行：

```powershell
conda activate srt
python src/main.py --config src/examples/bem_free_16x16.yaml
python src/main.py --config src/examples/bem_hand_16x16.yaml
python src/main.py --config src/examples/bem_free_16x16.yaml --field
```

`--output outputs/my_scene/result.npz` 可覆盖输出位置，`--help` 查看参数。

## 输入与目标

YAML 中 `solver.backend` 必须为 `bem`。`transducer_specs` 定义阵列坐标与孔径，`physics` 定义均匀空气，`targets` 使用米。`obstacles` 支持闭合三角网格、球体和刚性反射板。网格文件路径相对于 YAML 文件解析。

阵列及 `-z` 刚性挡板位于 z=0。其他面为 `open` 或 `reflecting`，每个轴最多一个反射面。BEM 使用镜像处理反射面，不使用 PML。空间网格仅供 `--field` 采样，不控制 BEM 精度；表面精度由 `bem_elements_per_wavelength` 控制。

单焦点相位为 `-arg(H)`，精确最大化该模型下的目标幅值。多焦点相位为 `-arg(sum(H, axis=0))`，最大化目标复声压的相干总和，不保证各点等幅。`same_phase` 模式输出固定相位。

## 输出

每次运行产生：

- `result.npz`：相位、目标响应、目标复声压、阵列坐标及求解元数据。
- `result_best_phases_rad.npy`：256 通道连续弧度相位。
- `result_phase_export.json`：通道顺序、物理约定和硬件接入信息。

`--field` 额外保存 `u_complex`、`amplitude`、`amp_sq`，可用以下命令查看：

```powershell
python src/algorithm/visualizer.py outputs/bem_free_16x16/result.npz
```

场单位为归一化 `1/m`。连续相位需经过硬件映射、校准及 32 档量化后发送。

## 实时调用与验证

运动网格使用 [`FocusSession`](algorithm/bem/realtime.py)，见 [实时接口说明](../docs/BEM_REALTIME_FOCUSING.md)。GUI 入口为 `python control/realtime_gui.py`。

```powershell
python -m pytest tests -q
python control/front_focus_alg.py --offline
```

# SonicSurface 本地控制

控制服务独占串口，接收 256 通道连续弧度相位，完成通道映射、校准和 32 档量化后发送。客户端通过 HTTP 提交相位。当前求解后端为 BEM，默认场景为 [`bem_free_16x16.yaml`](../src/examples/bem_free_16x16.yaml)。

## 离线验证与 GUI

```powershell
conda activate srt
python control/front_focus_alg.py --offline
python control/realtime_gui.py
```

离线命令生成 BEM 聚焦相位并与官方传播公式对照，不连接控制服务。结果位于 `outputs/bem_free_16x16/`。官方算法对照脚本与硬件参考实现保留。

GUI 提供目标编辑、障碍物设置、BEM 相位计算、阵列显示与服务控制。手部网格可选 [`data/meshes/hand_watertight.vtk`](../data/meshes/hand_watertight.vtk)；实时接口见 [BEM 实时说明](../docs/BEM_REALTIME_FOCUSING.md)。

## 集成手部数字孪生

```powershell
python -m pip install -r requirements-tracking.txt
python control/digital_twin_gui.py --demo
python control/digital_twin_gui.py --calibration outputs/digital_twin/board_calibration.json
```

新窗口在同一个 GUI 中显示相机画面、21 个三维关键点、近似闭合手部表面、真实逻辑通道顺序的阵列和 BEM 聚焦相位。RealSense 模式可加载原同学的三维标定文件，或在移开手后执行阵列标定。默认不发送硬件；演示模式禁止发送。详细操作与精度范围见 [手部数字孪生](../docs/HAND_DIGITAL_TWIN.md)。

`--demo` 使用本地授权 `models/mano/MANO_RIGHT.pkl` 生成静止手形：左键点选并拖动关节或焦点，默认在视平面内给出目标，通过固定骨架、关节角限幅的逆运动学生成可达姿态，支持全手平移及毫米坐标输入。MANO 表面加封闭腕口后直接用于显示和 BEM，修改后自动重新求解；可勾选自动动画测试连续变化。

离线模式默认显示包含手部散射的 BEM 振幅 level-set 等值面；可调整相对峰值阈值、显示焦点高度的 XY 切片或关闭场计算。拖动期间保留旧相位颜色和旧振幅图，新结果完成后更新，图上标注对应帧号。

## 服务与客户端

```powershell
python control/server.py --help
python control/client.py --help
```

设备配置参考 [`sonicsurface.example.yaml`](sonicsurface.example.yaml)，本地设备参数保留在 `sonicsurface.local.yaml`。配置串口、波特率、通道顺序和校准模式后，按帮助参数启动服务。硬件操作说明见 [`src/hardware/README.md`](../src/hardware/README.md)。

服务 API 包括 `/v1/status`、`/v1/pattern`、`/v1/modulation`、`/v1/off` 及二进制流接口。协议与控制器分别位于 `sonicsurface/protocol.py` 和 `sonicsurface/controller.py`。

## 轨迹

`circle.py`、`line.py`、`horizontal_line.py`、`cube.py`、`cotton_ball_circle.py` 通过 BEM 目标响应计算轨迹相位；`vortex.py` 计算涡旋模式，`frequency_sweep.py` 提供包络频率扫描。运行前检查脚本的目标位置、服务地址和时序参数；支持的命令参数由各脚本 `--help` 给出。

相位缓存指纹包含场景与实现代码；旧 PDE 缓存不复用。`thirdparty/SonicSurface` 保留固件、协议和官方算法参考，原有子模块本地修改保持原样。

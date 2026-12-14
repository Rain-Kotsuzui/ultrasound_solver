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

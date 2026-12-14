# Ultrasound Solver

当前最终版本使用刚性障碍物边界元（BEM），从障碍物表面网格和目标点计算 SonicSurface 16×16 阵列的 256 通道相位。声源采用有限孔径 `sinc_neumann` 模型，40 kHz。

## 运行

在具备 CUDA 的 Python 环境中安装 `requirements.txt`。本机已验证的环境为 `conda activate srt`。

```powershell
python src/main.py
python src/main.py --config src/examples/bem_hand_16x16.yaml
python control/realtime_gui.py
python control/digital_twin_gui.py --demo
```

主入口默认只计算目标响应与相位；`--field` 额外采样空间声场。相位输出为连续弧度值，硬件映射、校准和量化由控制服务完成。

手部数字孪生窗口集成同学仓库的 MediaPipe 跟踪、RealSense 深度与阵列标定，接入本项目 BEM 输出 256 通道相位。安装 `requirements-tracking.txt` 后运行 `python control/digital_twin_gui.py`；`--demo` 使用本地 MANO 手模型，支持视平面拖动、固定骨长与关节限幅、平移全手、移动焦点并重新求解，不需要相机或标定。详见 [手部数字孪生](docs/HAND_DIGITAL_TWIN.md)。

## 结构

| 路径 | 用途 |
|---|---|
| `src/algorithm/bem/` | CUDA 边界积分、GMRES、目标响应、移动与变形网格实时求解 |
| `src/algorithm/physics/` | 阵列坐标、孔径积分、网格处理和边界定义 |
| `src/algorithm/training/` | 场响应基存储与控制脚本的目标响应优化 |
| `src/main.py` | BEM 求解和相位文件导出 |
| `control/` | 实时 GUI、轨迹、HTTP 服务与串口控制 |
| `control/tracking/` | 迁入的手部跟踪模块、闭合表面重建和 BEM 接口 |
| `src/hardware/` | Ultraino 接口和校准工具 |
| `src/examples/` | 无障碍物与手部场景配置 |
| `data/meshes/` | 可运行的手部示例网格 |
| `tests/` | BEM、网格与控制链路回归检查 |
| `data/`、`models/`、`outputs/` | 本地数据、模型资源和已有运行产物 |

## 文档

- [运行说明](src/README.md)
- [控制链路](control/README.md)
- [手部数字孪生](docs/HAND_DIGITAL_TWIN.md)
- [BEM 实时接口](docs/BEM_REALTIME_FOCUSING.md)
- [BEM 数学说明](docs/BEM_MATHEMATICAL_JUSTIFICATION.md)
- [当前版本效率实测](docs/BEM_MERGED_EFFICIENCY_RESULT.md)
- [有限孔径声源](docs/SINC_NEUMANN_SOURCE.md)
- [硬件校准与服务](src/hardware/README.md)

本机 RTX 4070 Laptop 的已记录稳态结果：刚体单焦点约 40.1 ms，双焦点约 47.1 ms，连续轻微变形复用约 85.5 ms。完整测量条件、冷启动和尾部延迟见效率实测文档。

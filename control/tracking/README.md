# 手部跟踪集成模块

- `upstream/`：同学仓库原始模块、预训练模型、测试与许可证；`PROVENANCE.json` 记录来源与逐文件哈希。
- `vendor.py`：加载原模块及其本地依赖。
- `capture.py`：复用原 MediaPipe、RealSense、标定和滤波逻辑，输出统一的三维关键点。
- `geometry.py`：坐标转换及近似闭合手部表面重建。
- `bem_bridge.py`：最新帧队列、本项目 `FocusSession` 求解和结果标识。
- `publisher.py`：显式启用的 HTTP 相位发送、过期和丢失处理。

GUI 入口和使用说明见 [手部数字孪生](../../docs/HAND_DIGITAL_TWIN.md)。

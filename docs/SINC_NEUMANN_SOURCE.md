# sinc Neumann 有限孔径声源

当前 BEM 使用归一化有限孔径 Neumann 源。阵元位于 z=0 刚性挡板，时间约定为 `Re(p exp(-i omega t))`；域内波数 `k=omega/c`。

半径为 `a` 的圆形孔径上，归一化径向分布为：

```text
f_a(r) = 1 / (2 pi a sqrt(a²-r²)),  0 <= r < a
integral f_a dS = 1
```

挡板外向法向通量为 `(2 pi/rho_ref) A exp(i phi) f_a`。BEM 通过带反射镜像的 Green 函数积分孔径，得到同一物理定义的声场，场单位为归一化 `1/m`。

该分布的二维 Fourier 变换为 `sin(a|q|)/(a|q|)`，远场指向性为：

```text
D(theta) = sin(k a sin(theta)) / (k a sin(theta))
```

因此远场与官方 sinc 模型相符，近场通过实际孔径积分计算。实现位于 `src/algorithm/physics/sinc_aperture.py`，BEM 孔径源装配位于 `src/algorithm/bem/solver.py`，目标响应积分位于 `src/algorithm/bem/realtime.py`。

开放方向为真实自由空间，反射边界通过镜像实现，无需 PML。连续相位的硬件映射、校准和量化由控制服务完成。

# 刚性障碍物边界元求解器的数学依据

## 1. 问题定义与适用假设

考虑角频率为 \(\omega\) 的单频声场，并采用时间约定

$$
p(\mathbf x,t)=\operatorname{Re}\left[p(\mathbf x)e^{-i\omega t}\right].
$$

原始变参数声学模型写为

$$
\nabla\cdot\left(\frac{1}{\rho(\mathbf x)}\nabla p(\mathbf x)\right)
+\frac{\omega^2}{\rho(\mathbf x)c^2(\mathbf x)}p(\mathbf x)
=f(\mathbf x).
\tag{1}
$$

本文的边界元模型针对如下物理条件：

1. 障碍物占据有界区域 \(D\)，其闭合边界记为
   \(\Gamma=\partial D\)，外部空气域为
   \(\Omega^+=\mathbb R^3\setminus\overline D\)；
2. \(\Omega^+\) 中的空气参数为常数
   \(\rho(\mathbf x)=\rho_0\)、\(c(\mathbf x)=c_0\)；
3. 障碍物表面为声学刚性边界，法向
   \(\mathbf n\) 从障碍物内部指向空气；
4. 声源不位于障碍物表面，且已知入射场
   \(p_{\mathrm{inc}}\) 满足相同背景介质中的传播方程；
5. 散射场满足 Sommerfeld 辐射条件；
6. \(\Gamma\) 至少为分片光滑的闭合可定向曲面，使边界迹、
   主值积分和有限部分积分具有明确含义。

在这些条件下，式 (1) 在无源外部空气区域内化为 Helmholtz 方程

$$
\left(\nabla^2+k^2\right)p=0,
\qquad
k=\frac{\omega}{c_0},
\tag{2}
$$

而刚性边界条件为

$$
\frac{\partial p}{\partial n}=0
\qquad\text{on }\Gamma.
\tag{3}
$$

将总场分解为

$$
p=p_{\mathrm{inc}}+p_{\mathrm{scat}},
\tag{4}
$$

则散射场还满足

$$
\lim_{r\rightarrow\infty}
r\left(
\frac{\partial p_{\mathrm{scat}}}{\partial r}
-ikp_{\mathrm{scat}}
\right)=0.
\tag{5}
$$

式 (5) 排除了从无穷远入射的非物理解，并规定了唯一的向外传播解。

## 2. 从变参数方程到均匀外域方程

令

$$
a(\mathbf x)=\frac{1}{\rho(\mathbf x)},
\qquad
b(\mathbf x)=\frac{\omega^2}{\rho(\mathbf x)c^2(\mathbf x)}.
$$

选取均匀参考介质

$$
a_0=\frac{1}{\rho_0},
\qquad
b_0=\frac{\omega^2}{\rho_0c_0^2}=a_0k^2.
$$

式 (1) 可以严格改写为

$$
a_0(\nabla^2+k^2)p
=
f
-\nabla\cdot\left[(a-a_0)\nabla p\right]
-(b-b_0)p.
\tag{6}
$$

式 (6) 给出了从原变参数模型到 BEM 的关键分界。当外部空气域中
\(a=a_0\)、\(b=b_0\)，且考察区域不包含体声源时，右端为零，
从而得到式 (2)。因此，本文 BEM 不是对式 (1) 的经验近似，而是其在
“均匀空气外域和刚性障碍物”假设下的等价边界形式。

如果 \(\rho(\mathbf x)\) 或 \(c(\mathbf x)\) 在空气域内连续变化，
式 (6) 右端的材料对比项不会消失。应用 Green 公式后，这些项将产生
形如

$$
\int_{\Omega^+}
G(\mathbf x,\mathbf y)
\left\{
\nabla_{\mathbf y}\cdot
\left[(a-a_0)\nabla p\right]
+(b-b_0)p
\right\}\mathrm dV_{\mathbf y}
\tag{7}
$$

的体积积分。因此，一般连续变参数问题只能得到边界-体积积分方程，
不能严格化为本文使用的纯边界 BEM。对于分片均匀介质，可以在每个
均匀子域中分别建立边界积分方程，并在界面上施加声压连续和法向速度连续条件。

## 3. Green 第二恒等式与边界表示

均匀自由空间中的出射 Green 函数为

$$
G(\mathbf x,\mathbf y)
=
\frac{e^{ikR}}{4\pi R},
\qquad
R=\left|\mathbf x-\mathbf y\right|,
\tag{8}
$$

并满足

$$
\left(\nabla_{\mathbf y}^2+k^2\right)
G(\mathbf x,\mathbf y)
=-\delta(\mathbf x-\mathbf y).
\tag{9}
$$

Green 第二恒等式来自散度定理：

$$
\int_\Omega
\left(
p\nabla^2G-G\nabla^2p
\right)\mathrm dV
=
\int_{\partial\Omega}
\left(
p\frac{\partial G}{\partial n}
-G\frac{\partial p}{\partial n}
\right)\mathrm dS.
\tag{10}
$$

为处理外域问题，取由障碍物边界、大半径球面以及观察点附近小球面
围成的截断区域，并对式 (10) 取极限。观察点附近小球面积分利用
式 (9) 给出点值 \(p(\mathbf x)\)；大球面积分利用式 (5) 与 Green
函数的出射性质相消；剩余积分只位于障碍物边界。注意外部空气域在
\(\Gamma\) 上的外法向与本文定义的物体外法向 \(\mathbf n\) 方向相反。
由此得到外部总场表示

$$
p(\mathbf x)
=p_{\mathrm{inc}}(\mathbf x)
+\int_\Gamma
\left[
p(\mathbf y)
\frac{\partial G(\mathbf x,\mathbf y)}{\partial n_{\mathbf y}}
-G(\mathbf x,\mathbf y)
\frac{\partial p(\mathbf y)}{\partial n_{\mathbf y}}
\right]\mathrm dS_{\mathbf y},
\qquad
\mathbf x\in\Omega^+.
\tag{11}
$$

代入刚性条件 (3)，并定义表面总声压

$$
u(\mathbf y)=p(\mathbf y)|_\Gamma,
\tag{12}
$$

可得

$$
\boxed{
p(\mathbf x)
=p_{\mathrm{inc}}(\mathbf x)
+\int_\Gamma
u(\mathbf y)
\frac{\partial G(\mathbf x,\mathbf y)}
{\partial n_{\mathbf y}}
\mathrm dS_{\mathbf y}
}.
\tag{13}
$$

式 (13) 表明，一旦表面声压 \(u\) 已知，任意外部观察点的声压都可以
通过边界积分恢复。传播、衍射、遮挡以及多次散射并未被忽略，而是共同
包含在 Green 核与全边界耦合的未知函数 \(u\) 中。

当场景包含无限刚性底板时，可使用半空间 Green 函数

$$
G_h(\mathbf x,\mathbf y)
=G(\mathbf x,\mathbf y)
+G(\mathbf x,\mathbf y^\ast),
\tag{14}
$$

其中 \(\mathbf y^\ast\) 是 \(\mathbf y\) 关于底板的镜像点。由于同号镜像
使 \(G_h\) 在底板上自动满足零法向导数条件，因此只需离散障碍物表面。
对相互正交的无限刚性平面，可以继续使用有限镜像群；平行无限平面则需要
无限镜像级数，不属于本文当前实现的有限镜像情形。以下记号中的 \(G\)
也可替换为满足背景刚性平面条件的 \(G_h\)。

## 4. 边界迹与直接边界积分方程

令双层势算子为

$$
(\mathcal D u)(\mathbf x)
=
\int_\Gamma
u(\mathbf y)
\frac{\partial G(\mathbf x,\mathbf y)}
{\partial n_{\mathbf y}}
\mathrm dS_{\mathbf y}.
\tag{15}
$$

当观察点 \(\mathbf x\) 从空气侧趋近光滑边界时，双层势具有跳跃关系

$$
\gamma^+\mathcal D u
=
\frac12u+Ku,
\tag{16}
$$

其中

$$
(Ku)(\mathbf x)
=
\operatorname{p.v.}
\int_\Gamma
u(\mathbf y)
\frac{\partial G(\mathbf x,\mathbf y)}
{\partial n_{\mathbf y}}
\mathrm dS_{\mathbf y}.
\tag{17}
$$

\(\operatorname{p.v.}\) 表示 Cauchy 主值。将式 (16) 代入式 (13) 的
边界极限，得到

$$
u
=p_{\mathrm{inc}}+\frac12u+Ku,
$$

即

$$
\boxed{
\left(\frac12I-K\right)u
=p_{\mathrm{inc}}|_\Gamma
}.
\tag{18}
$$

式 (18) 是刚性外部散射问题的直接边界积分方程。它与式 (2)--(5)
具有如下对应关系：

- 任意满足原外域边值问题的解，其边界迹必满足式 (18)；
- 任意满足式 (18) 的适当边界函数，经式 (13) 构造后满足 Helmholtz
  方程、刚性边界条件和辐射条件；
- 在排除积分方程的虚假内部共振后，该外域解由唯一性定理唯一确定。

因此，连续层面的边界积分方程与原外域 PDE 问题等价。

## 5. Burton--Miller 唯一化

式 (18) 在与障碍物内部辅助问题的特征频率重合时可能失去可逆性。
这类“虚假内部共振”来自积分表示的非唯一密度，并不表示实际外部散射场
出现了额外物理共振。仅依据式 (18) 数值求解时，矩阵会在这些频率附近
严重病态。

对式 (13) 在观察点方向取外法向导数，并取空气侧边界极限，可得

$$
Hu
=-\frac{\partial p_{\mathrm{inc}}}{\partial n},
\tag{19}
$$

其中超奇异算子 \(H\) 定义为

$$
(Hu)(\mathbf x)
=
\operatorname{f.p.}
\int_\Gamma
u(\mathbf y)
\frac{\partial^2G(\mathbf x,\mathbf y)}
{\partial n_{\mathbf x}\partial n_{\mathbf y}}
\mathrm dS_{\mathbf y}.
\tag{20}
$$

\(\operatorname{f.p.}\) 表示 Hadamard 有限部分。将式 (18) 与式 (19)
按照非零复耦合参数 \(\alpha\) 组合，得到 Burton--Miller 方程

$$
\boxed{
\left(
\frac12I-K-\alpha H
\right)u
=
p_{\mathrm{inc}}
+\alpha
\frac{\partial p_{\mathrm{inc}}}{\partial n}
}.
\tag{21}
$$

本文取

$$
\alpha=\frac{i}{k}.
\tag{22}
$$

\(\alpha\) 的长度量纲使式 (21) 中各项量纲一致；其非零虚部避免压力迹
方程与法向导数方程在同一实频率下同时保留非平凡零空间。由此，
Burton--Miller 组合在实波数下消除了式 (18) 的虚假内部共振，并给出
稳定的唯一外域解。

## 6. 面元离散与代数系统

将边界划分为 \(N\) 个三角面元

$$
\Gamma_h=\bigcup_{j=1}^{N}\Gamma_j,
\tag{23}
$$

并采用分片常数基函数近似表面声压：

$$
u_h(\mathbf y)
=
\sum_{j=1}^{N}u_j\chi_j(\mathbf y).
\tag{24}
$$

在第 \(i\) 个面元形心 \(\mathbf x_i\) 配点，定义

$$
K_{ij}
=
\operatorname{p.v.}
\int_{\Gamma_j}
\frac{\partial G(\mathbf x_i,\mathbf y)}
{\partial n_{\mathbf y}}
\mathrm dS_{\mathbf y},
\tag{25}
$$

以及

$$
H_{ij}
=
\operatorname{f.p.}
\int_{\Gamma_j}
\frac{\partial^2G(\mathbf x_i,\mathbf y)}
{\partial n_{\mathbf x_i}\partial n_{\mathbf y}}
\mathrm dS_{\mathbf y}.
\tag{26}
$$

式 (21) 离散为

$$
\boxed{
A\mathbf u=\mathbf b
},
\tag{27}
$$

其中

$$
A_{ij}
=
\frac12\delta_{ij}-K_{ij}-\alpha H_{ij},
\tag{28}
$$

$$
b_i
=
p_{\mathrm{inc}}(\mathbf x_i)
+\alpha\,
\mathbf n_i\cdot\nabla p_{\mathrm{inc}}(\mathbf x_i).
\tag{29}
$$

矩阵 \(A\in\mathbb C^{N\times N}\) 为稠密矩阵。其非对角元素表示不同
面元之间通过背景 Green 函数产生的全局耦合。尽管单个 \(K_{ij}\) 或
\(H_{ij}\) 只描述一对面元之间的传播关系，求解
\(\mathbf u=A^{-1}\mathbf b\) 等价于对全体面元耦合进行整体重求和。
形式上的 Neumann 展开

$$
A^{-1}
=
A_0^{-1}
-A_0^{-1}EA_0^{-1}
+A_0^{-1}EA_0^{-1}EA_0^{-1}
-\cdots
\tag{30}
$$

可将其理解为一次、二次及更高阶散射贡献的总和。因此，无需显式进行
射线遮挡判断或逐次追踪反射路径。

求得 \(\mathbf u\) 后，任意外部观察点的声压近似为

$$
p_h(\mathbf x)
=
p_{\mathrm{inc}}(\mathbf x)
+\sum_{j=1}^{N}
D_j(\mathbf x)u_j,
\tag{31}
$$

其中

$$
D_j(\mathbf x)
=
\int_{\Gamma_j}
\frac{\partial G(\mathbf x,\mathbf y)}
{\partial n_{\mathbf y}}
\mathrm dS_{\mathbf y}.
\tag{32}
$$

式 (27)--(32) 与本文 GPU BEM 求解器采用的矩阵装配、GMRES 求解和
目标点场恢复过程一致。

## 7. 正确性命题

**命题 1：连续模型等价性。**
在第 1 节假设成立、\(\alpha=i/k\) 且 \(k>0\) 时，满足
Burton--Miller 方程 (21) 的表面声压 \(u\)，经表示式 (13) 构造出的
声场 \(p\) 满足 Helmholtz 方程 (2)、刚性边界条件 (3) 和 Sommerfeld
辐射条件 (5)。反之，原外域边值问题的唯一解在 \(\Gamma\) 上的迹满足
式 (21)。

**证明概要。**
由 Green 第二恒等式可知，任意原外域问题的解均满足表示式 (13)；
利用双层势和法向导数迹的跳跃关系，分别得到式 (18) 和式 (19)，
因此其边界迹满足式 (21)。反向地，若 \(u\) 满足式 (21)，则由
式 (13) 构造的场在 \(\Omega^+\) 中满足 Helmholtz 方程，并由于采用
出射 Green 函数而自动满足辐射条件。Burton--Miller 组合排除了辅助
内部问题导致的非唯一密度，因此可恢复刚性边界条件。最后由外部
Helmholtz 问题的 Rellich 唯一性结论，构造场与原外域 PDE 解相同。
\(\square\)

**命题 2：离散解的一致性边界。**
式 (27) 是式 (21) 的面元配点近似，而不是新的物理模型。当曲面网格
加密、几何逼近误差减小、奇异与近奇异积分得到一致处理，且线性系统
被充分求解时，离散边界迹和由式 (31) 恢复的外部场应向连续 BEM 解
收敛。GMRES 残差仅衡量式 (27) 的代数求解误差，不能单独证明几何、
求积和物理场误差已经收敛。

## 8. 数学证明与实现验证的边界

上述推导证明的是当前物理假设下“外域 PDE 与连续 BEM 方程等价”。
实际程序还引入了三角面元、数值求积、有限精度矩阵和迭代停止条件，
因此实现正确性应通过独立数值证据验证：

1. **解析解验证：** 使用刚性球散射的球谐级数解，比较表面声压和外部复声场；
2. **网格收敛：** 逐步减小最大面元尺寸，报告复场相对 \(L_2\) 误差、
   幅值误差和去除整体相位后的相位误差；
3. **积分收敛：** 分别加密近场、远场以及奇异积分求积阶数；
4. **PDE 交叉验证：** 在相同声源、边界和几何条件下，与经过体网格
   收敛验证的 PDE 结果比较；
5. **互易性验证：** 交换声源和接收点，检查复响应矩阵的一致性；
6. **代数误差验证：** 同时报告 GMRES 相对残差和独立计算的真实残差。

因此，论文中的结论应表述为：

> 本文 BEM 是变参数守恒声学方程在均匀空气外域、闭合刚性障碍物和
> 出射辐射条件下，经 Green 第二恒等式得到的等价边界表示。
> Burton--Miller 组合消除了直接边界积分方程的虚假内部共振。
> 对连续变密度或变声速介质，推导仍保留体积材料对比项，因而不属于
> 当前纯边界求解器的适用范围。离散实现的精度则由解析解对比、网格
> 收敛和独立 PDE 交叉验证共同确认。

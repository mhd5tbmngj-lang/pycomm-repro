# pycomm-repro

[![tests](https://github.com/mhd5tbmngj-lang/pycomm-repro/actions/workflows/tests.yml/badge.svg)](https://github.com/mhd5tbmngj-lang/pycomm-repro/actions/workflows/tests.yml)
[![python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![coverage](https://img.shields.io/badge/coverage-94%25-brightgreen)](#测试与覆盖率)

一个**纯 numpy** 实现的数字通信物理层工具箱：调制、信道、同步、FEC、OFDM，全部从零写，不依赖 `komm`、`scikit-dsp-comm` 或任何通信库。

同一套链路另有一份 [C 实现](c/README.md)：同样的算法，用来验证两版 BER 一致，并量出真实的速度差距。

## 它和 pyComm 的关系

[pyComm](https://github.com/pdadial/pyComm) 是格拉斯哥大学数字通信课的课程项目（BPSK/QPSK/QAM + BCH + 卷积码 + Costas 环），但它把绝大部分工作交给了 `komm` 库——每个脚本其实只是几行调用。

这个仓库把同样的功能**重写了一遍**，并往下多走了几步：

| pyComm 的做法 | 这里的做法 |
|---|---|
| `komm.PSKModulation` / `QAModulation` | 自己实现 Gray 映射星座、硬判决与 max-log 软解调 |
| `komm.AWGNChannel` | 自己按 Eb/N0 推噪声方差 |
| `komm.BCHCode` | 自己实现 GF(2^m)、极小多项式、BCH 编码、Berlekamp-Massey、Chien 搜索 |
| `komm.ConvolutionalCode` | 自己做网格、Viterbi 硬/软/LLR 判决 |
| 未覆盖 | Gardner 定时恢复、差分编码、OFDM + 多径信道估计 |
| 未覆盖 | **LDPC**（规则码、最小和译码）、**BICM**、**MMSE / DFT 信道估计** |
| 未覆盖 | **Polar 码**（3GPP 极化权重构造、SC / SCL / CRC 辅助 SCL） |

`komm` 和 `HermesPy` 只作为**外部对照**，不参与运行。

## 功能

- **调制**：BPSK / QPSK / 16-QAM / 64-QAM / 256-QAM，Gray 映射，单位平均能量，硬判决 + max-log LLR 软解调
- **信道**：AWGN（按 Eb/N0 或 Es/N0）、块衰落 Rayleigh、静态多径
- **FEC**：
  - 二进制 BCH（m = 3…8，可校正 t 个错）
  - 卷积码 K=3 rate 1/2（8 进制 7,5），Viterbi 硬判决 / 软判决 / LLR
  - LDPC (204,102) 规则码，最小和置信传播 + 比特翻转硬判决
  - Polar 码，3GPP 极化权重或 BEC 递推构造，SC / SCL / CRC 辅助 SCL
  - CRC-6 与 CRC-11（3GPP 多项式），用于 CRC 辅助列表译码
- **同步**：Costas 环（BPSK/QPSK）、Oerder-Meyr 粗定时 + Gardner 定时跟踪、DPSK 差分编码
- **OFDM**：64 点 FFT、CP=16、梳状导频；LS 估计、DFT 降噪、MMSE 均衡

## 快速开始

```bash
pip install numpy pytest matplotlib
pip install coverage            # 可选，用于覆盖率

python -m pytest -q             # 86 个测试
python scripts/ber_awgn.py      # 未编码 BER vs 理论
python scripts/ber_fec.py       # 卷积码 / BCH / 未编码
python scripts/ber_coded.py     # LDPC 与 BICM
python scripts/ber_polar.py     # Polar 的 SC 与 SCL
python scripts/ber_ofdm.py      # OFDM 信道估计与均衡
python scripts/sync_demo.py     # 定时 + 载波恢复
```

图输出到 `figures/`。

库也可以直接用：

```python
import numpy as np
from pycomm import QAM16, awgn, ber
from pycomm.fec import ConvolutionalCode

rng = np.random.default_rng(0)
scheme = QAM16
bits = rng.integers(0, 2, 40_000, dtype=np.uint8)

received = awgn(scheme.modulate(bits), ebn0_db=10, k=scheme.k, rng=rng)
print("uncoded BER:", ber(bits, scheme.demodulate(received)))

# BICM: conv code + 16-QAM with LLR decoding
code = ConvolutionalCode()
coded = code.encode(bits[:12_000])
symbols = scheme.modulate(np.concatenate([coded, np.zeros((-coded.size) % 4, dtype=np.uint8)]))
rx = awgn(symbols, ebn0_db=6, k=scheme.k * 0.5, rng=rng)
llr = scheme.soft_demodulate(rx, n0=1 / (scheme.k * 0.5 * 10 ** 0.6))[: coded.size]
decoded = code.decode(llr, mode="llr")
```

## 结果

### 未编码 BER vs 理论

在 BER ∈ [1e-4, 0.2] 区间，仿真与理论曲线的最大对数偏差：

| 调制 | 偏差 |
|---|---|
| BPSK | 19.2% |
| QPSK | 23.1% |
| 16-QAM | 13.2% |
| 64-QAM | 15.6% |

QPSK 的 23% 已经是 40 万比特下的蒙特卡洛统计噪声量级（1e-4 附近只剩约 40 个错误），不是系统误差。QAM 使用 Gray 近似的理论公式，本身也有几个百分点误差。

### 卷积码与 BCH

达到 BER = 1e-3 所需的 Eb/N0（1 dB 网格）：

| 方案 | Eb/N0 |
|---|---|
| 未编码 BPSK | 7 dB |
| 卷积码 硬判决 | 6 dB |
| 卷积码 软判决 | 4 dB |

软判决相对硬判决在整条曲线上平均低 1.58 个数量级。BCH(15,7) 在低 SNR 下反而不如未编码——分组长度的随机纠错码没有交织时，突发错误会整块丢弃，这是教科书上的经典结论（6 dB 处才反超）。

### LDPC 与 BICM

| 方案 | 3 dB 时 BER | BER=1e-2 处相对未编码 |
|---|---|---|
| 未编码 BPSK | 2.29e-2 | — |
| LDPC(204,102) 比特翻转 | 8.37e-2 | 更差 |
| LDPC(204,102) 最小和 | 1.14e-3 | **+2.29 dB** |
| BICM（卷积码 + 16-QAM） | — | **+3.60 dB** |

软判决相对比特翻转在同一 SNR 下低约 1.9 个数量级。分块长度只有 204 bit，所以编码增益远小于 5G 的长码——这是短码的固有限制，不是实现问题。

### Polar 码

3GPP 极化权重构造，BPSK，每个点 300 个码块：

| 方案 | 2 dB 时 BER | 3 dB 时 BER | 3 dB 时错误比特 |
|---|---|---|---|
| 未编码 BPSK（理论） | 3.75e-2 | 2.39e-3 | — |
| Polar(128,64) SC | 4.50e-2 | 8.28e-3 | 159 / 19200 |
| Polar(128,64) SCL-4 | 1.44e-2 | 1.67e-3 | 32 / 19200 |
| Polar(128,64) SCL-8 | 1.32e-2 | 1.67e-3 | 32 / 19200 |
| Polar(128,64) CA-SCL-8 | 4.89e-3 | 0 | 0 / 17400 |

几点值得注意：

- SC 在短码上几乎打不过未编码（低 SNR 下甚至更差），这是 polar 的编码构造决定的——它的好码长在 1024 以上。
- SCL-4 和 SCL-8 在 2–3 dB 几乎重合：短码上列表长度很快饱和，再加大 L 收益递减。
- CA-SCL 需要 6 位 CRC，只传 58 个数据位（速率 0.453 而不是 0.5），但在 2 dB 处误码率仍比 SCL-8 低 2.7 倍，3 dB 处 300 块一次都没错。这正是 5G 用 CA-SCL 的原因：列表选择的依据从"路径度量"换成了"CRC 校验"，错路径直接被投票出局。

### OFDM + 多径

3 抽头频率选择性信道，QPSK，64 点 FFT，导频每 4 个子载波一个：

| 方案 | BER=1e-3 所需 SNR | 16 dB 时 BER |
|---|---|---|
| 理想 CSI | 12.4 dB | 1e-7 |
| 导频 LS + 线性插值 | 15.8 dB | 9.1e-4 |
| 导频 LS + DFT 降噪 | 13.9 dB | 1e-7 |

DFT 降噪把 3.4 dB 的估计损失收回了 1.9 dB：把估计出的信道冲激响应截断到 CP 长度，等于把导频之外的噪声全部丢掉。

MMSE 均衡在 0 dB 处把符号 MSE 压低 7.17 dB，但 **QPSK 的硬判决误码率一点不变**——原因见下面第 7 条。

### 同步

RRC 成形、0.37 采样定时偏移、0.004 cycle/symbol 载波频偏、带噪声：

| 处理 | BER |
|---|---|
| 仅定时恢复 | 4.8e-1（载波相位仍在旋转） |
| 定时 + Costas + 差分 | 0 |

## 九个值得讲的设计问题

这些不是"调通了"的细节，而是调试过程中真实踩到的坑，面试时比功能列表更能说明问题。

**1. Gardner 会锁到半个符号的错误平衡点。**
Gardner 鉴相器的 S 曲线正比于 `sin(2πτ/T)`，在 τ=0 和 τ=T/2 都是零点。冷启动时环路有相当概率收敛到后者，采样点落在眼图交叉处，误码率约 50%。解决方法是先用 Oerder-Meyr 前馈估计（`τ = -arg(Σ|x_k|²e^{-j2πk/N})/2π`）拿到粗相位，再让 Gardner 只做小范围跟踪。

**2. 矩形脉冲下 Gardner 完全失效。**
矩形 NRZ 每个符号内能量恒定，`(y_k − y_{k−1})·conj(y_mid)` 恒等于零，定时信息根本不存在。必须用 RRC 成形（`pycomm/filters.py`），且成形滤波器与匹配滤波器要成对使用。

**3. QPSK 的 Costas 环有 90° 象限模糊。**
判决是 `sign(I)+j·sign(Q)`，把星座整体旋转 90° 判决结果不变，环路无法分辨。BPSK 是 180° 模糊，XOR 差分编码即可；QPSK 要用 DPSK——信息承载在相邻符号的相位差上，常数旋转在 `y_k·conj(y_{k−1})` 中抵消。这正是 pyComm 在 Costas 环之后加差分编码的原因。

**4. OFDM 的 IFFT 功率归一化（一个 18 dB 的坑）。**
`numpy.fft.ifft` 自带 1/N，64 点时域功率只有 1/64。如果直接按"单位符号能量"加噪声，实际噪声大了 10·log10(64) ≈ 18 dB，曲线会整体平移而你以为是算法错了。`OFDM.modulate` 里乘以 `sqrt(n_fft)` 把时域功率归一到 1。

**5. 导频间隔不足时，线性插值误差是主要损失。**
导频每 8 个子载波一个时，3 抽头信道的相位在导频之间转过太多，20 dB 下 BER 仍有 5e-3；降到每 4 个一个，同一误码率点降到 0，代价是数据子载波从 54 个减到 46 个（开销 12.5% → 25%）。进一步的办法不是加密导频，而是 DFT 降噪：把估计出的冲激响应截断到 CP 长度，1.9 dB 就回来了。

**6. 随机 LDPC 矩阵不是规则 LDPC。**
第一版用"每列随机挑 3 个校验行"生成 H，结果行重从 1 到 13 不等，还出现度为 1 的校验节点。最小和在这种结构上会震荡：无噪声 LLR 输入都解不回来。改成按度数约束的贪心布线（每列恰好 3 个 1、每行不超过 6 个），行重全部为 6，无噪声解码 50/50 全对。另外给最小和加了阻尼：`c2v_new = 0.6·c2v_old + 0.4·c2v_ms`，否则在短环上会在两个码字之间来回跳。

**7. MMSE 均衡器的"偏置"是一个经常被误解的点。**
MMSE 的权重 `H*/(|H|²+σ²)` 比 ZF 多了一个向零收缩的因子。它确实最小化 MSE（0 dB 处低 7.17 dB），但 QPSK 的判决只看象限，正实数缩放不改变任何判决——所以硬判决 BER 完全相同。对 16-QAM 更糟：收缩会把符号推过判决门限。MMSE 的价值要在**软判决**里才体现（偏置可以计入 LLR）。测出来的一样就说明模型是对的，不是代码没跑。

**8. SCL 漏算冻结比特的路径度量，会静默退化成 SC。**
第一版 SCL 在冻结比特上直接跳过（比特恒为 0，似乎没有代价）。但冻结比特的 LLR 如果指向 1，说明这条假设和信道不符，路径度量必须加 `|alpha|`。漏掉之后，贪心路径的度量恒为 0，永远是最小值，列表里其他路径全部白留——SCL 输出和 SC 一模一样，而且不报错。加上之后 SCL 才真正有增益，与 SC 的输出才不再逐位相同。

**9. 100 个块的样本会骗你：polar 的误码是整块突发。**
SCL 出错时往往整个码块一起错，不是比特随机散落。第一次跑 20 个块，2 dB 处一个错都没有，我据此在 README 里写了"误码率 5e-7"。换成 300 个块重测，真实值约 1.3e-2——差了四个数量级。现在的脚本固定 300 块，并且直接打印**错误比特数**而不只是 BER，读者一眼就能判断这个点有没有统计意义。

## 目录

```
pycomm/
  modulation.py      调制、Gray 映射、硬判决与 LLR 软解调
  channel.py         AWGN / Rayleigh / 多径
  filters.py         RRC 成形
  ofdm.py            OFDM + LS/DFT/MMSE
  metrics.py         BER / EVM
  fec/bch.py         GF(2^m) + BCH 编解码
  fec/conv.py        卷积码 + Viterbi（硬/软/LLR）
  fec/ldpc.py        规则 LDPC + 最小和 / 比特翻转
  fec/polar.py       Polar 构造 + SC / SCL / CA-SCL
  fec/crc.py         CRC-6 / CRC-11（多项式除法）
  sync/costas.py     Costas 环
  sync/gardner.py    Oerder-Meyr + Gardner
  sync/diffcoding.py DPSK / 差分比特
scripts/             六个演示与出图脚本
tests/               86 个测试
c/                   同一链路的 C 实现（CMake，4 个 CTest 测试）
```

## C 实现

`c/` 目录是同一套链路核心的 C 移植（调制解调、AWGN、Viterbi 硬/软判决、Costas 环），用 CMake 构建，4 个 CTest 测试。

两版在同样条件下跑 200 万比特：

| 场景 | C BER | Python BER |
|---|---|---|
| BPSK 4 dB | 1.2569e-2 | 1.2584e-2 |
| QPSK 4 dB | 1.2647e-2 | 1.2676e-2 |
| 16-QAM 10 dB | 1.7425e-3 | 1.7610e-3 |

速度上，调制解调 C 只快 2–6 倍（numpy 向量化并不慢），但**卷积码软判决快约 94 倍**——Python 版逐状态循环的代价在这里暴露得最清楚。细节见 [c/README.md](c/README.md)。

## 测试与覆盖率

```
86 passed
TOTAL  899 statements  56 missed  94%
```

## 局限（没做的部分）

- 没有 5G NR 的 LDPC 基图、polar 速率匹配与打孔；CRC 只做了 6 位和 11 位
- LDPC 只有随机短码，没有围长优化、没有分层调度
- Polar 的 SCL 是"逐比特重算前缀"的教学实现，不是逐节点消息传递的生产实现
- MMSE 只用于硬判决演示，没有接到软解调 + 译码链
- 没有真实硬件验证——所有结果都是仿真
- BCH 只有硬判决，没有 Chase 软译码

## 参考

- pyComm: https://github.com/pdadial/pyComm （功能对照的起点）
- komm: https://github.com/ln-egidio/komm （第一版用来交叉验证）
- Proakis & Salehi, *Digital Communications*
- Lin & Costello, *Error Control Coding*（BCH 的生成多项式与译码流程）
- Richardson & Urbanke, *Modern Coding Theory*（LDPC 消息传递）

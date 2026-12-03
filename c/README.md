# pycomm-c

`pycomm` 的 C 实现。同一套算法，Python 版用于教学和交叉验证，C 版用于性能和工程实践。

## 为什么会有这个目录

Python 版能跑出正确的 BER 曲线，但它回答不了一个问题：**这些算法在真实基带软件里怎么写**。C 版要做的是：

- 同样的调制、信道、Viterbi、Costas 环，用单精度复数和手写 RNG 重写
- 用同一组测试条件跑出**和 Python 一致的 BER**——证明两版在数学上等价
- 量出两者的速度差距，并解释差距从哪来

## 构建

需要 CMake ≥ 3.16 和一个 C11 编译器（GCC / Clang / MSVC / `zig cc` 都可以）。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

不装 CMake 也可以直接编译：

```bash
gcc -std=c11 -O2 -Wall -Wextra -Iinclude src/*.c tests/test_link.c -o test_link
```

## API

```c
#include "pycomm.h"

pc_rng rng; pc_rng_seed(&rng, 42);
const pc_modulation *m = pc_get_modulation("16-QAM");

pc_modulate(m, bits, nbits, symbols);
pc_awgn(symbols, nsym, pc_n0_from_ebn0(10.0, (double)m->k), &rng);
pc_demodulate(m, symbols, nsym, rx_bits);

pc_viterbi v; pc_viterbi_init(&v);
size_t ncoded = pc_conv_encode(&v, bits, nbits, coded);
pc_viterbi_decode_soft(&v, llr, ncoded, decoded);

pc_costas(symbols, nsym, /*order=*/2, /*loop_bw=*/0.02, /*damping=*/0.707);
```

模块：

| 文件 | 内容 |
|---|---|
| `src/modulation.c` | BPSK / QPSK / 16-QAM，Gray 映射，最小欧氏距离判决 |
| `src/channel.c` | AWGN、Eb/N0 换算、BER、EVM |
| `src/rng.c` | xorshift64* + Box-Muller |
| `src/viterbi.c` | K=3 rate 1/2 卷积码，硬判决与 LLR 软判决 |
| `src/costas.c` | 判决导向 Costas 环（BPSK/QPSK） |

## 与 Python 版的一致性

同样的调制方式、同样的 Eb/N0、每个点 200 万比特：

| 场景 | C BER | Python BER | 相对差 |
|---|---|---|---|
| BPSK，4 dB | 1.2569e-2 | 1.2584e-2 | 0.1% |
| QPSK，4 dB | 1.2647e-2 | 1.2676e-2 | 0.2% |
| 16-QAM，10 dB | 1.7425e-3 | 1.7610e-3 | 1.1% |
| 卷积码软判决，4 dB | 6.36e-4 | 6.74e-4 | 5.6% |

前三点都在蒙特卡洛噪声范围内。第四点误差大一些是因为 100 万比特在 6e-4 的误码率下只有约 640 个错误，统计涨落本身就有 4%。

## 速度对比

单线程，同一台机器，纯链路部分（不含比特生成）：

| 场景 | C | Python | 加速比 |
|---|---|---|---|
| BPSK | 25.1 Mbit/s | 11.0 Mbit/s | 2.3× |
| QPSK | 54.3 Mbit/s | 13.5 Mbit/s | 4.0× |
| 16-QAM | 82.1 Mbit/s | 12.9 Mbit/s | 6.4× |
| 卷积码软判决 | 9.4 Mbit/s | 0.1 Mbit/s | **94×** |

**这个表本身就是结论**：numpy 向量化的调制解调并不慢，C 版只有 2–6 倍优势；真正拉开差距的是 Viterbi——Python 版逐状态做字典式循环，C 版是紧凑数组，差距接近两个数量级。这也说明"要不要用 C"取决于算法里有没有标量循环，不是取决于语言本身。

## 和 Python 版的差异

- 单精度复数（`float`），Python 版是双精度
- 只移植了链路核心，没有 Gardner 定时恢复和 OFDM
- AWGN 用自带的 xorshift64*，和 numpy 的 PCG64 不同的随机流（所以 BER 只能比统计量，不能逐位对比）
- BPSK 的 Costas 环有 180° 相位模糊，测试里按 `min(BER, 1-BER)` 判定；真实系统要靠差分编码或导频解决，Python 版有 DPSK 实现

## 测试

4 个测试程序，由 CTest 驱动：

| 测试 | 覆盖 |
|---|---|
| `test_modulation` | 三种星座的往返、单位能量、16-QAM 最小距离 |
| `test_viterbi` | 网格表、无噪声往返、6 个翻转比特的纠正 |
| `test_costas` | BPSK/QPSK 带频偏和相位偏移后的锁相 |
| `test_link` | 4 dB 下 BPSK/QPSK 的 BER 与理论 erfc 对比 |

# CIFAR-100 · 不用神经网络识别 100 类小图

按照[原文 A.7](https://trinkle23897.github.io/beating-neural-nets/#zh-appendix-cifar100)的评测划分，从头写一个能在笔记本上训练的分类器。只用公开训练集，不用外部特征、神经网络或梯度下降。训练阶段一次求解带截距的岭回归，推理阶段计算 100 个类别分数，取最高分对应的类别。

**正式测试答对 3,333 / 10,000 张（33.33%）。** 本次独立实现的分类器仍落后于原文 1.62 MB 版本的 72.07%。四次开发实验把准确率从 11.44% 提到 31.86%，仍有相似树种等难题。

## 从仓库根目录运行

使用 Python 3.12。先下载多伦多大学的官方 **binary** 版（约 161 MiB）。训练前会检查官网公布的 MD5，直接读入指定记录，无需解压或加载 pickle。数据、权重和逐图预测都保存在被 Git 忽略的 `.cache/cifar/`。

```sh
uv sync --locked --inexact
mkdir -p .cache/cifar
curl -fL -C - https://cave.cs.toronto.edu/kriz/cifar-100-binary.tar.gz -o .cache/cifar/cifar-100-binary.tar.gz
export VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
.venv/bin/python -m experiments.cifar.train color
.venv/bin/python -m experiments.cifar.train texture
.venv/bin/python -m experiments.cifar.demo --variant color --index 122
.venv/bin/python -m experiments.cifar.demo --variant texture --index 122
```

开发集第 122 号样本是一座城堡。只看色块时排第一的是平原，加入纹理后城堡排到第一，平原排第二。运行 `.venv/bin/python -m experiments.cifar.demo --variant texture --image photo.jpg` 也能在本机尝试自己的图片。程序会居中裁切并缩到 32 × 32，输出最靠前的五个类别和岭回归分数，分数不代表概率。两种演示都用开发阶段的规则。

默认按文件顺序保留每类最后 50 张图，在 45,000 张训练图上拟合，余下 5,000 张用于诊断。开发命令会打印最常见的五种混淆，便于下一轮直接修改特征代码。

## 开发集反馈如何改写程序

每次只扩展输入特征，保留同一求解器、正则系数和数据划分。下表的纠正和退步均与上一行逐张配对，分别计算原先错误现在答对、原先答对现在错误的图片数量。

| 版本 | 特征维度 | 开发集 Top-1 | 纠正 | 退步 |
| --- | ---: | ---: | ---: | ---: |
| `color` | 48 | 572 / 5,000（11.44%） | — | — |
| `edges` | 336 | 1,189 / 5,000（23.78%） | 782 | 165 |
| `palette` | 848 | 1,418 / 5,000（28.36%） | 452 | 223 |
| `texture` | 1,104 | 1,593 / 5,000（31.86%） | 279 | 104 |

1. 把每张图片分成 4 × 4 个方格，每格只看平均 RGB。50 张城堡中有 26 张被当成平原。两种场景都可能上半部是天、下半部是地，色块均值丢掉了建筑轮廓。
2. 在色块之外加入八个方向的局部边缘直方图（HOG），城堡错认成平原减少到 7 张。但枫树被错认成橡树的次数从 17 增至 23。
3. 希望区分均色相似、所含颜色却不同的图，加入 512 个 RGB 色箱的频率平方根。枫树误作橡树降至 20 次，松树误作橡树则从 20 增至 21 次。
4. 进一步比较各像素与周围八个像素的明暗，统计 256 种局部二值模式（LBP），让针叶与阔叶的纹理也能影响判别。松树误作橡树降至 17 次。枫树误作橡树仍有 20 次。

## 核对分数和体积

根据开发集选定 `texture` 后，用全部 50,000 张训练图重新拟合，只对这一版运行了正式测试。上面两个开发版本跑过后，补齐中间两版并生成[逐类结果](results.csv)的命令如下。

```sh
.venv/bin/python -m experiments.cifar.train edges
.venv/bin/python -m experiments.cifar.train palette
.venv/bin/python -m experiments.cifar.train texture --test
.venv/bin/python -m experiments.cifar.compare > .cache/cifar/results.csv
diff -u experiments/cifar/results.csv .cache/cifar/results.csv
```

结果表的四个版本列分别统计每类 50 张开发图中的正确数，`_fixed` 和 `_lost` 对应纠正和退步。`texture_test` 统计每类 100 张正式测试图中的正确数。只做离线单元测试可运行 `.venv/bin/python -m pytest -q experiments/cifar`，无需下载数据。

实测环境为 macOS arm64、Python 3.12.13、NumPy 2.2.6 和 OpenCV 4.12.0.88。最终推理所需的 [policy.py](policy.py) 为 2,501 字节，`texture-test.npy` 为 442,128 字节，含 1,104 × 100 个单精度系数、100 个偏置以及文件头，合计 **444,629 字节**。这一统计从 32 × 32 RGB 数组到类别编号，不含 Python、NumPy、OpenCV、命令行读图和显示类别名的工具。原文的 1.62 MB 程序不需要这些第三方数值库，体积不能直接等同比较。

## 数据来源

[CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html) 由 Alex Krizhevsky、Vinod Nair 和 Geoffrey Hinton 整理。技术报告见 Alex Krizhevsky, *Learning Multiple Layers of Features from Tiny Images* (2009)。

# hl-agi

**让大模型根据实验反馈反复修改代码。关掉大模型后，留下的程序能做到什么程度？**

这个仓库从 Jiayi Weng 的[《Beating Neural Nets with Code》](https://trinkle23897.github.io/beating-neural-nets/#zh-hl)出发，逐个复刻文章和相关推文里的启发式学习（Heuristic Learning，HL）实验。目标是让最终的策略在运行时无需调用大模型或其他神经网络。

以打砖块为例，第一版程序让挡板追着球走。看过几次漏球的回放后，第二版把撞墙反弹算进去，提前去落点等球。让两个版本从相同的开局各打一轮，就能量出这几行改动值多少分。

## 待复刻实验

下表的数字都来自原文。本仓库还没有实测结果。点击实验名可查看原文的评测细节。

| 实验 | 想验证的问题 | 原文报告 |
| --- | --- | --- |
| [机械手转笔](https://trinkle23897.github.io/beating-neural-nets/#zh-appendix-unitree) | 只在笔开始下落时观察一次，靠循环切换 8 个手势能接住笔并持续转一分钟吗？把笔加粗 10% 呢？ | 365 字节程序，标准笔成功 913/1,024 次（89.2%），加粗后为 85% |
| [CIFAR-100](https://trinkle23897.github.io/beating-neural-nets/#zh-appendix-cifar100) | 把推理代码和学到的规则一起算进体积，约 1.62 MB 能认对多少张图？ | 测试集答对 7,207/10,000 张（72.07%） |
| [Atari · Breakout](https://trinkle23897.github.io/beating-neural-nets/#zh-appendix-atari) | 从追球改成预测落点，在 31 种开局下平均能多拿多少分？ | 原文完整策略平均 864 分 |
| [MuJoCo](https://trinkle23897.github.io/beating-neural-nets/#zh-appendix-mujoco) | 每项任务用相同的 256 个初始状态，启发式控制器在哪些任务上能超过神经网络？ | 按平均回报比较，11 项中 7 胜、1 平、3 负 |
| [ImageNet-1K](https://trinkle23897.github.io/beating-neural-nets/#zh-imagenet-policy) | 用 Fisher 向量和岭回归做分类，给前 25 个候选重新排序能提升多少准确率？ | 完整方案验证集 Top-1 为 66.0% |
| [19×19 围棋](https://trinkle23897.github.io/beating-neural-nets/#zh-appendix-go) | 保留蒙特卡洛树搜索和自我对弈，用局部棋形表和决策树选点，能下赢 Pachi 500 吗？ | 首版赢 1/512 局，选定版本赢 384/512 局（75%） |

转笔和 CIFAR-100 两项分别源于原文引用的 [Unitree 转笔环境推文](https://x.com/UnitreeRobotics/status/2137506962111955271)和 [Dmitry 的推文](https://x.com/DmitryRybin1/status/2136751578006909082)。

## 每次复刻会留下什么

- 链接到原帖，写清程序能看到什么、哪些数据可以用来调试、最后怎么计分。
- 保留最简单的基线和关键改动，附上依赖、随机种子和复现命令。
- 分开记录从[作者的实验记录](https://github.com/Trinkle23897/beating-neural-nets)重算的数字、重跑原版代码的结果，以及自己从头实现的成绩。没复现出来的部分也保留失败样例和差异分析。

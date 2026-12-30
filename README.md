# SoundLanguageLab I ｜ 能预测听众对声音的分歧吗？

在 41 人评价的 243 条合成单音中，模型对平均喜好的预测改善大于对评分分歧的改善。使用实验条件与录音特征时，两个目标相对同条件基线的平均绝对误差分别下降 **53.1%** 和 **15.0%**。

![音色坐标与录音特征的双目标预测](I/runs/05-final/comparison.png)

[综合报告](I/runs/05-final/README.md) · [汇总数据](I/runs/05-final/summary.csv) · [编号审计](I/runs/03/playback-audit.md) · [实验记录](EXPERIMENTS.md)

## 离线核对

在仓库根目录运行，无需音频和第三方库。

~~~sh
python -B I/i5_final.py
~~~

脚本核对映射、特征索引、两路线共 400 个预测方向的评分计算和 18 行汇总。它不从录音重训。

## 从公开数据复跑

测试环境为 Python 3.14.0。以下命令下载原作者数据至 I/data，在临时目录重跑两条路线并核对结果。首次运行需要联网。

~~~sh
python -m pip install -r requirements.txt
python I/fetch.py
python I/runs/02-review/check_means.py
python I/i5_final.py --replay
~~~

可选的原始试次核对使用 python I/i3.py --fetch。已有的核实表足以运行模型。图表重建命令为 python I/i5_final.py --build。历史听众分半汇总见 I/runs/02，原分析脚本为 I/i2.py。

## 来源和范围

Jacobsen 与 Siedenburg 的[论文](https://doi.org/10.1051/aacus/2024038)、[原始数据](https://zenodo.org/records/11110480)（CC BY 4.0）和[研究仓库](https://github.com/Music-Perception-and-Processing/congruency/tree/254cf225ec15446b8ad7b06a76eb27f55617b1f2)。本项目重新整理录音对应、计算声学特征、建立回归模型并绘图。项目不分发原始录音或听众级记录，代码尚未指定开源许可证。

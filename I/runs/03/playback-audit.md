# I3 ｜ 从播放记录还原录音与评分的对应关系

2026-12-30 · **通过，I4 选 A 音频预测。** 全部 243 个刺激唯一匹配，直接沿用编号会错配 108 个。未训练模型。

## 证据清单

| 来源 | 核对对象 | 结果 |
| --- | --- | --- |
| [作者 Zenodo 数据](https://zenodo.org/records/11110480) | data.zip、stimKey.zip、sounds.zip | 版本 11110480，三个 MD5 与 [下载脚本](../../fetch.py) 一致 |
| [Jacobsen 与 Siedenburg 论文](https://doi.org/10.1051/aacus/2024038)的[配套仓库](https://github.com/Music-Perception-and-Processing/congruency/tree/254cf225ec15446b8ad7b06a76eb27f55617b1f2) | data/original_responses/exp_1 中每次试验的 stim1 和 response | 41 份记录，每份 243 个目标文件名各出现一次 |
| [作者仓库的实验一录音](https://github.com/Music-Perception-and-Processing/congruency/tree/254cf225ec15446b8ad7b06a76eb27f55617b1f2/sounds/exp1/sound_quality_rating) | 同条件同名 WAV 的 Git blob 标识 | 243/243 与本地 Zenodo 文件字节计算值一致 |
| [I0 候选表](../01/mapping_check.csv) | 完成匹配后才比较 | 243/243 一致，包括固定音高 81 条 |

## 如何复核

1. 将原始试次按录音文件名排列，每人按自己的评分极差归一到 1–6。用评分表的 condition 和坐标结合 stimKey 确定评分列。此时不假设列号等于录音号。
2. 忽略录音顺序，将每人的 243 个分数排序。两份数据之间每位听众都只有一个匹配。随后用每条刺激的 41 人评分向量查找唯一录音，在全部 243 条中比对，没有用频率、候选反转规则或预测成绩挑选。容差 0.0000001，9,963 个值最大绝对差约 3.34 × 10⁻¹⁰。
3. 事后稳健性检查沿用上述听众对应，按评分表顺序分前 21 人和后 20 人，各自重建录音对应，两次都唯一且与全样本一致。这里用的是同一次实验的原始日志，独立于基频诊断，并非新听众复现实验。

每种条件的 1–45 号每五个一组反转，46–81 不变。例如 congruent 评分键 2 对应 congruentF0_4.wav。每种条件改 36 条，保留 45 条。确认范围限于呈现文件名与评分列的对应，未确定编号差异产生的环节，也未独立验证合成坐标的物理含义。

## I4 唯一输入对照

用 [verified_map.csv](verified_map.csv) 的 condition 和 rating_key 连接评分，以 member 读取音频，核对完整 WAV 字节的 SHA-256。fold 沿用 I1 的坐标九折。不得把编号、评分向量或文件名当预测特征。旧 inventory.csv 只供历史审计。仅发布刺激级对照，听众级数据和原始日志不入库。

## 复跑

Python 3.14.0、NumPy 2.3.5。项目根目录执行，首次联网读取作者固定版本，原始日志仅在内存中解析。数值缓存保存在已忽略的 I/data 下。

```bash
python I/fetch.py
python I/i3.py --fetch
python I/i3.py
```

最后一条可离线重算，已有归档会逐行核对。预期输出为 matched 9963、verified 243、changed 108。

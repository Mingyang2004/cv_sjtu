# PACS Photo → Sketch 骨干与自适应 Strength 对照

本轮新增 21 次完整训练，每组使用种子 42、43、44。
E 组在固定的 210 个来源 ID 中换档 10 张，强度选择分布为 {'0.25': 3, '0.45': 7, '0.65': 200}。
分类器仅使用 Photo 验证集选择 checkpoint。真实 Sketch 已用于前期探索，本轮为同一目标集上的对照。

| 骨干 | 组 | Top-1 (%) | Macro-F1 (%) |
| --- | --- | ---: | ---: |
| resnet18 | B | 29.31 ± 1.04 | 18.40 ± 2.57 |
| resnet18 | B_fixed | 29.97 ± 1.71 | 21.24 ± 4.21 |
| resnet18 | E | 29.63 ± 1.34 | 20.61 ± 4.24 |
| resnet18 | A | 25.61 ± 1.35 | 12.94 ± 0.76 |
| resnet18 | old_C | 24.05 ± 3.59 | 11.95 ± 5.06 |
| resnet18 | old_D | 29.63 ± 2.27 | 20.12 ± 4.81 |
| resnet50 | B | 29.20 ± 3.00 | 15.51 ± 4.05 |
| resnet50 | B_fixed | 33.74 ± 2.28 | 20.15 ± 2.76 |
| resnet50 | E | 33.79 ± 2.32 | 20.16 ± 2.77 |
| resnet50 | A | 24.65 ± 1.67 | 13.16 ± 2.66 |
| resnet50 | old_C | 30.35 ± 2.47 | 17.80 ± 2.28 |
| resnet50 | old_D | 31.97 ± 0.60 | 18.47 ± 1.22 |

| 配对比较 | Top-1 差（百分点） | Macro-F1 差（百分点） |
| --- | ---: | ---: |
| resnet50 B − resnet18 B | -0.11 ± 4.00 | -2.89 ± 6.49 |
| resnet18 B − resnet18 A | +3.70 ± 2.39 | +5.46 ± 3.13 |
| resnet18 old_D − resnet18 old_C | +5.57 ± 1.39 | +8.17 ± 0.33 |
| resnet18 B_fixed − resnet18 B | +0.65 ± 0.66 | +2.85 ± 2.21 |
| resnet18 E − resnet18 B_fixed | -0.33 ± 0.40 | -0.63 ± 0.12 |
| resnet50 B − resnet50 A | +4.55 ± 1.49 | +2.35 ± 1.49 |
| resnet50 old_D − resnet50 old_C | +1.62 ± 2.19 | +0.67 ± 1.33 |
| resnet50 B_fixed − resnet50 B | +4.54 ± 1.91 | +4.64 ± 1.75 |
| resnet50 E − resnet50 B_fixed | +0.05 ± 0.20 | +0.01 ± 0.09 |

[各种子结果](by_seed.csv) · [逐类召回](per_class.csv) · [配对差值](paired_deltas.csv) · [自适应选样记录](adaptive_selection.csv)

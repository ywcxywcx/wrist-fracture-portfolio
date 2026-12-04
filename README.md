# 儿童腕部 X 光骨折框检测

在 GRAZPEDWRI-DX v2 的 560 名患者、1,200 张影像上完成患者级检测基线。使用同一套 YOLO11n 权重比较 640 和 1024 整图推理，并在额外 360 名开发患者上逐框追踪严格漏检。

**Paediatric wrist fracture detection** · Replay the patient-held-out evaluation at two input sizes and inspect a geometric reconstruction of one real miss.

## 两分钟运行

使用 Python 3.11。在仓库根目录运行以下 PowerShell 命令。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe portfolio.py replay
.\.venv\Scripts\python.exe portfolio.py diagnostic --out runs/diagnostic
.\.venv\Scripts\python.exe portfolio.py demo --out runs/synthetic
```

在 macOS 或 Linux 的 shell 中，将 `.\.venv\Scripts\python.exe` 换成 `.venv/bin/python`。

| 命令 | 运行内容 |
| --- | --- |
| `replay` | 用已保存的真值框、预测框及其置信分数重新计算 COCO AP、IoU50 工作点计数，并从历史计时样本复算中位数和 P95。 |
| `diagnostic` | 从逐标注的候选覆盖数据计算 144、21、44 三类漏检，并重新绘制一个真实错例的框几何。 |
| `demo` | 生成一张合成 16 位灰度 PNG，演示 8 位映射、两档等比缩放与填充、框坐标前向变换及回映。 |

三项命令只需要仓库内的证据和已安装的 Python 依赖。训练与推理发生在上游实验。复算入口使用冻结预测，时延来自原机记录。合成演示只展示图像和框的变换。

## 正式留出结果

按患者划分训练 380 人 / 805 图、验证 90 人 / 188 图、测试 90 人 / 207 图。两档共用训练得到的同一权重。两档阈值分别在验证集每图误检预算 0.25 下选定，640 为 0.05，1024 为 0.10。原图框面积占图面积不超过 1.2271% 记作小框，该口径也在验证集冻结。

| 指标 | 640 × 640 | 1024 × 1024 |
| --- | ---: | ---: |
| COCO AP50 | 76.42% | 65.19% |
| COCO AP50:95 | 39.59% | 28.86% |
| 工作点小框命中，IoU ≥ 0.50 | 22 / 43 | 20 / 43 |
| 工作点误报 / 图 | 0.1304（27 个） | 0.1932（40 个） |
| CPU 端到端延迟，中位数 | 78.75 ms | 222.54 ms |
| CPU 端到端延迟，P95 | 95.63 ms | 282.41 ms |

在这套权重和这批留出病例上，640 多检出 2 个小框、少 13 个误报，单图端到端延迟中位数低 64.6%。计时来自 Intel Core i7-12700H 上的单张 CPU FP32 推理，含读取、预处理、前向、NMS 和坐标回映。训练配置和证据变换见[复现说明](docs/reproduction.md)。

## 逐框漏检诊断

额外 360 名开发患者的 811 图有 436 个标注框，其中 209 个在最终工作点没有按 IoU ≥ 0.75 命中。追踪 P3 检测头（步长 8）后，144 个在原始分数过滤后仍有合格候选，21 个只在过滤前有，44 个在 P3 的未过滤解码结果中也没有合格候选。

![开发集 209 个严格漏检的三类候选状态，144、21、44](docs/figures/miss-breakdown.png)

下图用真实开发错例的归一化框重绘。过滤后的 P3 候选与真值 IoU 为 **0.8225**，最终工作点最接近的预测为 **0.5484**。这个错例能把定位合格的候选与最终输出分开查看。要进一步归因到某条抑制或选择规则，需要追踪候选在该规则前后的身份；144 是候选覆盖计数。

![一个真实漏检的三个几何面板，显示标注、过分数门的 P3 候选和最终框](docs/figures/real-case.png)

用 `diagnostic` 亲手重放错例，也可直接查看[核对步骤、简历与一分钟面试说明](docs/interview.md)。

## 来源

数据与原始框来自 Nagy 等人的 GRAZPEDWRI-DX v2。目标检测使用 Ultralytics YOLO11n 和官方 COCO 初始权重，AP 通过 COCO API 计算。作品集实现包括患者级冻结协议、两档评估、漏检溯源和可独立执行的复算演示。归档几何的变换和数据归属见[复现说明](docs/reproduction.md)。

[数据集 v2](https://doi.org/10.6084/m9.figshare.14825193.v2) · [YOLO11](https://docs.ultralytics.com/models/yolo11/) · [COCO API](https://github.com/cocodataset/cocoapi)

# 复现说明

## 原始实验

GRAZPEDWRI-DX v2 取初诊且无诊断不确定标志的图像，保留当前投照的可见骨折框及有效无框投照。无框表示该投照没有骨折框，临床诊断需看另外的资料。患者级划分在训练前冻结。灰度从 16 位按 `floor((x + 128) / 257)` 映射到 8 位，不改变原始坐标。

YOLO11n 从 Ultralytics 的 COCO 权重初始化，CPU FP32、输入 640、批量 1，训练 12 轮，以 188 图验证表现选权重。正式历史环境为 Python 3.11.9、Torch 2.12.0+cpu、TorchVision 0.27.0+cpu、Ultralytics 8.3.200、pycocotools 2.0.10。两档正式推理使用同一权重，以分数下限 0.001 和原 NMS IoU 0.50 保留用于 AP 的候选，每图最多 100 框。工作点用相同验证预算单独锁阈值。IoU50 的逐图匹配把预测按分数排序，为每个预测选一个尚未匹配的最佳真值。计时在相同 10 张验证图预热后，以相同 207 张图顺序运行，并记录每图耗时。

运行 `portfolio.py replay` 使用归档框重算 COCO AP50、AP50:95、AP75、全部与小框命中、误报计数，以及往次计时的中位数和 P95。它检查重算值是否与冻结报告一致。从图像重新训练、预测和测时属于原实验，需自行取得原数据和训练权重。

## 证据范围和变换

| 文件 | 来源与变换 |
| --- | --- |
| `evidence/holdout.json` | 207 张冻结测试图的真值和两档输出。每图从原坐标仿射映射到 1000×1000 坐标画布后打乱图像顺序，去除文件名、患者索引和原图尺寸。相同图内的 IoU 和框面积占比在此映射下保持不变。耗时单独按大小排序。 |
| `evidence/diagnostic.json` | 360 名额外开发患者的 436 条标注记录，保留最终严格匹配状态以及分数门前、门后最大 P3 IoU，去除病例身份。案例仅保留三组框与相应分数。以真值框左上角平移，采用同一个长边比例缩放横纵坐标。 |
| `docs/figures/*.png` | 用 `diagnostic` 生成的统计图和真实错例几何示意，只含数据条形和矩形轮廓。 |
| `demo` 的输出 | 程序生成的灰度像素和一个示例框。Pillow 双线性缩放用于教学示意，检测器的正式输入由实际推理管线生成。 |

开发审计的候选门为原始 P3 分数 **> 0.001**，最终是该开发审计在固定分数阈值下的既有投票输出及一对一 IoU75 匹配。144、21、44 仅描述当前 P3 候选池中的几何覆盖和分数状态。它不提供另一检测层的覆盖率、逐个候选被抑制的具体原因或实际可恢复漏检数。

项目附有从上游本地缓存重新生成证据的导出器。正常使用直接读仓库内的证据文件。若在本机另有完整的上游项目和原始开发缓存，可按 `export_evidence.py --help` 指定上游项目根目录、`external_rois` 缓存目录和新的输出目录。导出器会检查正式预测缓存指纹、开发分桶一致性，并要求真实错例候选的 IoU 与原审计记录一致。

## 归属

- 参考标注改编自 Erich Nagy 等人的 *A pediatric wrist trauma X-ray dataset (GRAZPEDWRI-DX) for machine learning*，图像派生证据做了坐标映射、去文件名和排序变换。数据许可为 CC BY 4.0。[原论文](https://doi.org/10.1038/s41597-022-01328-z) · [官方数据 v2](https://doi.org/10.6084/m9.figshare.14825193.v2) · [许可](https://creativecommons.org/licenses/by/4.0/)
- 模型和初始权重采用 Ultralytics 上游实现，复算使用 COCO API。本目录提供的是评估、证据导出和演示脚本，数据获取走官方入口。[YOLO11](https://docs.ultralytics.com/models/yolo11/) · [官方 COCO 初始权重](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt) · [COCO API](https://github.com/cocodataset/cocoapi)

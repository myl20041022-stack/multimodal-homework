# 实验一：基于 CLIP 的噪声标签检测

## 1. 结论（50 张噪声图像）

在 441 张图像中，CLIP ViT-B/32 零样本分类 + 置信间隔判别共检出 **50 张噪声标签图像**（391 张正常）。完整的「文件名 → 预测真实类别 → 原错误标注 → margin」见 [noisy_labels.csv](noisy_labels.csv)（同时提供 [xlsx](noisy_labels.xlsx) / [json](noisy_labels.json)）。下表中 `true_label` 为 CLIP 预测类别（ImageNet 类别名）。

| No | filename | true_label | annotated_label | margin |
|---:|---|---|---|---:|
| 1 | n02490219_6536.JPEG | marmoset | ground beetle, carabid beetle | 0.240 |
| 2 | n01773157_1520.JPEG | black and gold garden spider, Argiope aurantia | container ship, containership, container vessel | 0.236 |
| 3 | n01818515_8964.JPEG | macaw | harvestman, daddy longlegs, Phalangium opilio | 0.232 |
| 4 | n03763968_12741.JPEG | military uniform | black and gold garden spider, Argiope aurantia | 0.228 |
| 5 | n01796340_20055.JPEG | ptarmigan | container ship, containership, container vessel | 0.223 |
| 6 | n03218198_598.JPEG | dogsled, dog sled, dog sleigh | container ship, containership, container vessel | 0.214 |
| 7 | n07754684_18594.JPEG | jackfruit, jak, jack | container ship, containership, container vessel | 0.210 |
| 8 | n02112137_18078.JPEG | chow, chow chow | black and gold garden spider, Argiope aurantia | 0.210 |
| 9 | n07584110_7415.JPEG | consomme | container ship, containership, container vessel | 0.208 |
| 10 | n02111277_6971.JPEG | Newfoundland, Newfoundland dog | organ, pipe organ | 0.205 |
| 11 | n07584110_3022.JPEG | consomme | black and gold garden spider, Argiope aurantia | 0.203 |
| 12 | n02106030_7554.JPEG | collie | stingray | 0.197 |
| 13 | n02328150_15419.JPEG | Angora, Angora rabbit | chiton, coat-of-mail shell, sea cradle, polyplacophore | 0.196 |
| 14 | n04505470_1694.JPEG | typewriter keyboard | black and gold garden spider, Argiope aurantia | 0.191 |
| 15 | n02105641_12123.JPEG | Old English sheepdog, bobtail | European fire salamander, Salamandra salamandra | 0.190 |
| 16 | n03633091_5578.JPEG | ladle | Angora, Angora rabbit | 0.190 |
| 17 | n03854065_64701.JPEG | organ, pipe organ | wok | 0.189 |
| 18 | n01498041_7801.JPEG | stingray | Ibizan hound, Ibizan Podenco | 0.188 |
| 19 | n04596742_11751.JPEG | wok | harvestman, daddy longlegs, Phalangium opilio | 0.188 |
| 20 | n02397096_923.JPEG | warthog | container ship, containership, container vessel | 0.187 |
| 21 | n07754684_33567.JPEG | jackfruit, jak, jack | European fire salamander, Salamandra salamandra | 0.186 |
| 22 | n04372370_15845.JPEG | switch, electric switch, electrical switch | ground beetle, carabid beetle | 0.184 |
| 23 | n01774384_3946.JPEG | black widow, Latrodectus mactans | scale, weighing machine | 0.182 |
| 24 | n03444034_5021.JPEG | go-kart | stingray | 0.182 |
| 25 | n01843383_6585.JPEG | toucan | ptarmigan | 0.182 |
| 26 | n03930630_19004.JPEG | pickup, pickup truck | Old English sheepdog, bobtail | 0.180 |
| 27 | n02167151_11226.JPEG | ground beetle, carabid beetle | barn | 0.180 |
| 28 | n04141076_42764.JPEG | sax, saxophone | ptarmigan | 0.179 |
| 29 | n03444034_8415.JPEG | go-kart | Ibizan hound, Ibizan Podenco | 0.179 |
| 30 | n03325584_10680.JPEG | feather boa, boa | ptarmigan | 0.178 |
| 31 | n07753275_1559.JPEG | pineapple, ananas | swing | 0.177 |
| 32 | n07880968_6174.JPEG | burrito | black and gold garden spider, Argiope aurantia | 0.177 |
| 33 | n04141076_42138.JPEG | sax, saxophone | Blenheim spaniel | 0.176 |
| 34 | n03095699_26813.JPEG | container ship, containership, container vessel | chiton, coat-of-mail shell, sea cradle, polyplacophore | 0.176 |
| 35 | n01753488_6703.JPEG | horned viper, cerastes, sand viper, horned asp, Cerastes cornutus | Newfoundland, Newfoundland dog | 0.176 |
| 36 | n02951358_11450.JPEG | canoe | marmoset | 0.176 |
| 37 | n01753488_7741.JPEG | horned viper, cerastes, sand viper, horned asp, Cerastes cornutus | Ibizan hound, Ibizan Podenco | 0.176 |
| 38 | n03208938_5977.JPEG | disk brake, disc brake | castle | 0.173 |
| 39 | n04548362_37677.JPEG | wallet, billfold, notecase, pocketbook | bolete | 0.173 |
| 40 | n02497673_3518.JPEG | Madagascar cat, ring-tailed lemur, Lemur catta | Blenheim spaniel | 0.172 |
| 41 | n02965783_3501.JPEG | car mirror | black widow, Latrodectus mactans | 0.172 |
| 42 | n04201297_5915.JPEG | shoji | amphibian, amphibious vehicle | 0.169 |
| 43 | n02486261_7715.JPEG | patas, hussar monkey, Erythrocebus patas | parachute, chute | 0.165 |
| 44 | n03759954_18744.JPEG | microphone, mike | English springer, English springer spaniel | 0.161 |
| 45 | n04398044_6461.JPEG | teapot | black widow, Latrodectus mactans | 0.160 |
| 46 | n04493381_7677.JPEG | tub, vat | black and gold garden spider, Argiope aurantia | 0.159 |
| 47 | n04371774_5827.JPEG | swing | English springer, English springer spaniel | 0.158 |
| 48 | n04344873_14045.JPEG | studio couch, day bed | siamang, Hylobates syndactylus, Symphalangus syndactylus | 0.145 |
| 49 | n04200800_13215.JPEG | shoe shop, shoe-shop, shoe store | black and gold garden spider, Argiope aurantia | 0.139 |
| 50 | n04201297_759.JPEG | shoji | warthog | 0.133 |

（按 margin 降序；精确数值见 CSV/Excel。）

## 2. 方法

- **模型**：OpenAI CLIP ViT-B/32，Hugging Face 导出 ONNX（`Xenova/clip-vit-base-patch32`），ONNX Runtime CPU 推理；图像 224×224 中心裁剪 + CLIP 归一化；文本为 CLIP 字节级 BPE 分词（77 token）。
- **文本提示集成**：97 个候选类别 × 8 个提示模板（`a photo of a {}.` 等）取平均文本嵌入并 L2 归一化。对 `shoji` 类额外加入 6 条描述性提示（`a photo of a shoji screen.` 等）消除与 `kimono` 的近义混淆（见下节）。
- **相似度与概率**：`S = 图像嵌入 · 文本原型ᵀ`（441×97 余弦相似度）；`p = softmax(S / τ)`，`τ = 1/exp(logit_scale)`，`logit_scale = 2.6592`。
- **噪声判别**：`top1 ≠ annotation_cls` 且 `margin = S(top1) − S(annotation) ≥ 0.02` → 判为噪声，`true_label = top1`。

## 3. 结果摘要

| 指标 | 正常标签（391 张） | 噪声标签（50 张） |
|---|---|---|
| 平均 top-1 预测相似度 | 0.3148 | 0.3129 |
| 平均标注类别相似度 | 0.3148 | 0.1279 |
| margin 范围 | 0 ～ 0.0065 | 0.1330 ～ 0.2398 |
| 标注类别排名 | 388 张第 1，3 张第 2～6 | 全部 ≥ 40（10 张第 97） |
| top-1 = 标注 | 388 / 391 | 0 / 50 |
| top-1 = 同语类多数标签 | — | 50 / 50 |

- CLIP top-1 与标注不一致共 53 张；其中 3 张 margin ≤ 0.0065，经**人工目视复核**标注正确，属视觉相近类别间的“几乎打平”，不计为噪声（见报告 3.3 节）。
- 两组 margin 之间存在 0.0065～0.1330 的**完全空白带**，判别对阈值（0.02）不敏感。
- **独立核验**：文件名前缀为 ImageNet synset ID；97 个前缀中 44 个前缀内部标注不一致，偏离多数标签的记录恰为 50 条，与 CLIP 检出的 50 张**集合完全一致**，且 CLIP 预测与多数标签 50/50 一致。

## 4. 目录结构

```
Experiment1_提交/                   （本提交包根目录）
├── report.docx / report.pdf        实验报告（纯文字稿，12 页：摘要、原理、结果、讨论、附录 50 条清单）
├── noisy_labels.csv / .xlsx / .json / .txt
│                                    50 张噪声图像清单（文件名、真实类别、原标注、margin 等）
├── all_predictions.csv / .json     全部 441 张的预测与逐项分数
├── README.md                       本说明
├── figures/                        结果附图（供核对，报告正文为纯文字稿）
│   ├── fig1_similarity_gap.png     标注相似度 vs. 预测相似度散点图
│   ├── fig2_margin_hist.png        margin 分布直方图
│   ├── fig3_noisy_bars.png         50 张噪声图像的分数条形图
│   ├── fig4_pipeline.png           方法流程图
│   └── noisy_contact_sheet.png     50 张噪声图像拼图（含原标注 / CLIP 预测）
└── code/                           可复现代码
    ├── detect_noisy_labels.py      端到端入口：编码→相似度→判别→导出 CSV/JSON/XLSX
    ├── clip_onnx.py                CLIP ONNX 推理（图像预处理、编码）
    └── clip_tokenizer.py           纯 Python CLIP BPE 分词器
```

## 5. 复现方法

依赖：Python 3.10+、`onnxruntime`、`numpy`、`pillow`，导出 xlsx 需 `openpyxl`。

```powershell
# 1) 下载 CLIP ViT-B/32 ONNX 模型（约 605 MB）到任意目录，例如 models/clip-vit-base-patch32/
#    来源：https://huggingface.co/Xenova/clip-vit-base-patch32 （onnx/vision_model.onnx、onnx/text_model.onnx 等）
# 2) 在提交包根目录下运行端到端脚本（--data-dir 指向含 experiment_1_infos.json 与图像目录的 Experiment1）
python code/detect_noisy_labels.py `
    --data-dir <你的路径>/Experiment1 `
    --model-dir <你的路径>/models/clip-vit-base-patch32 `
    --out output
```

脚本已在本地完整复跑：441 张图像，检出 50 张噪声，与交付结果一致（浮点相似度仅第 6 位小数有舍入差异）。

## 6. 备注

- `shoji` 两图（n04201297_5915、n04201297_759）最初在 8 模板下 top-1 为 `kimono` / `organ, pipe organ`，与 `shoji` 相似度几乎打平；补充描述性提示后两图均以 `shoji` 为 top-1（margin 0.169 / 0.133），且不改变其余 439 张的判定。
- 原始数据目录 `Experiment1/` 未做任何修改。

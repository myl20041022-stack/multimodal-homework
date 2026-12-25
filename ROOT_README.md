# 多模态机器学习作业合集 · Multimodal Machine Learning Assignments

本仓库将两次多模态机器学习作业整理在同一个 GitHub 仓库中。仓库根目录是可直接运行的**作业二完整项目**；[作业一](Experiment1/README.md) 的原有报告、代码、图片和结果完整保留在独立子目录。无需解压或切换分支。

| 作业 | 主题 | 报告 | 代码 / 结果 |
| --- | --- | --- | --- |
| 作业一 | 基于 CLIP 的噪声标签检测 | [实验报告](Experiment1/report.pdf)（12 页） | [说明](Experiment1/README.md) · [推理代码](Experiment1/code/detect_noisy_labels.py) · [50 张噪声图像清单](Experiment1/noisy_labels.csv) |
| 作业二 | 本地 AI 智能文献与图像管理助手 | [实测报告](docs/Demo_Report.pdf)（12 页） | [项目说明](README.md) · [统一入口](main.py) · [原始运行输出](docs/evidence/) · [实测截图](docs/screenshots/) |

## 作业一 · CLIP 噪声标签检测

- 从含 441 张图片、97 个类别的数据中，用 OpenAI CLIP ViT-B/32 的零样本图像–文本相似度检测噪声标签，检出 **50 张**并给出预测类别、原标注、margin 及逐项分数。
- 原有交付包中的 [PDF 报告](Experiment1/report.pdf)、[Word 报告](Experiment1/report.docx)、[结果图](Experiment1/figures/)、[全部预测](Experiment1/all_predictions.csv) 与 [噪声标签清单](Experiment1/noisy_labels.csv) 一并保留；不更改原实验结论。
- 复现需要作业一原始图片数据、元数据及 CLIP ONNX 模型，这些大文件未重复上传。运行方法和路径见 [作业一说明](Experiment1/README.md)。

## 作业二 · 本地多模态 AI 助手

使用 SentenceTransformers `all-MiniLM-L6-v2` 做文献语义检索，使用 CLIP `clip-ViT-B-32` 做以文搜图，使用 ChromaDB 持久化向量，支持单篇及批量主题归档。根目录 [README](README.md) 包含完整安装、数据准备、CLI 示例、技术选型与结果说明。

### 实测摘要

- 附录参考数据中的 **50 篇论文**全部下载并验证可解析，**128 张 COCO128 图片**全部可用；真实模型最终索引为 **50 篇论文 / 4,793 个片段**与 **128 张图片**。
- 真实语义搜索 “What is the core architecture of Transformer?” 的 Top-1 为 **Attention Is All You Need**（arXiv `1706.03762`），返回 **第 3 页**，分数 **0.4750**；也验证了以文搜图、单篇分类、批量整理及仅返回文件列表。
- 批量预览与实际归档均成功处理 **50 篇**，按主题复制到 `CV: 11`、`NLP: 9`、`Multimodal: 10`、`Generative: 10`、`RL: 4`、`Embodied: 6`。副本与原文校验一致，未移动原库。
- **6 项离线回归测试全部通过**。真实模型检索结果、终端记录图及图像对照见 [作业二实测报告](docs/Demo_Report.pdf)；未经改写的实机标准输出和运行清单见 [证据目录](docs/evidence/run_manifest.json)。

### 复现所需的大文件

仓库只提交源码、文档、截图和结果清单，**不包含**论文 PDF、COCO128 原始图像、向量库、模型权重、Anaconda 环境或缓存。克隆后请在项目根目录按以下顺序准备；详细参数与 Windows / macOS / Linux 注意事项见 [项目说明](README.md)。

```bash
python -m pip install -r requirements.txt
python download_data.py --data-dir ./data
python main.py index_papers ./data/papers
python main.py index_images ./data/coco128/images/train2017
python main.py search_paper "What is the core architecture of Transformer?" --top-k 5
python main.py search_image "sunset by the sea" --top-k 5
```

## 目录导航

```text
.
├── README.md                  # 两次作业的提交总览
├── main.py                    # 作业二统一命令行入口
├── src/                       # 作业二实现：嵌入、向量库、文献与图像管理
├── tests/                     # 离线回归测试
├── requirements.txt
├── download_data.py           # 公开数据集下载、校验与重试
├── docs/
│   ├── Demo_Report.pdf        # 作业二真实模型实测报告
│   ├── evidence/              # 运行输出、测试输出、时间与版本清单
│   └── screenshots/           # 报告内嵌图的可单独打开版本
└── Experiment1/               # 作业一原交付物（报告、代码、图、结果）
```

提交给课程的仓库链接：<https://github.com/myl20041022-stack/multimodal-homework>

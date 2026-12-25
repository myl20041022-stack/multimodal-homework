# 本地 AI 智能文献与图像管理助手 · Local Multimodal AI Agent

> 作业二。两次作业的总览见 [仓库首页](ROOT_README.md)；作业一（CLIP 噪声标签检测）的原有交付物完整保留在 [Experiment1](Experiment1/README.md)。

本项目是一个本地运行的 Python 多模态文献与图像管理助手：**MiniLM 语义搜索 PDF、按主题自动整理论文、CLIP 以文搜图**。统一命令行入口是根目录的 [`main.py`](main.py)，默认使用真实本地模型与 ChromaDB，无需云端 API 密钥。提供可选的轻量后端用于离线接口测试。

## 核心功能

| 功能 | CLI 子命令 | 实际行为 |
| --- | --- | --- |
| 导入论文库 | `index_papers` | 递归读取 PDF，逐页提取、按字符窗口重叠分块并写入持久化向量库。 |
| 语义搜索论文 | `search_paper` | 按自然语言查询返回不同论文的排序、余弦相似度、最佳片段与原始页码；`--files-only` 仅输出路径。 |
| 导入图片库 | `index_images` | 批量读取本地图片，使用 CLIP 生成归一化图像向量。 |
| 以文搜图 | `search_image` | 用自然语言描述查找最相关的本地图片，输出文件名、路径与分数；`--files-only` 仅输出路径。 |
| 单篇自动归档 | `add_paper` | 依据指定主题分类，移动或复制到 `<output-dir>/<topic>/`；默认不覆盖同名文件，支持预览。 |
| 批量一键整理 | `organize_papers` | 扫描目录顶层的所有 PDF，按相同规则批量归档并输出各主题计数。 |

## 技术选型

| 模块 | 实际选型 | 说明 |
| --- | --- | --- |
| 文本嵌入 | [SentenceTransformers](https://www.sbert.net/) · `all-MiniLM-L6-v2` | 384 维归一化文本向量，用于论文片段、查询及主题语义匹配。 |
| 图像与文本编码 | OpenAI CLIP · `clip-ViT-B-32`（通过 SentenceTransformers 加载） | 512 维图文共享空间，用于以文搜图。 |
| 向量数据库 | [ChromaDB](https://docs.trychroma.com/) · `PersistentClient` | 嵌入式持久化，`papers` / `images` 两个集合，`hnsw:space=cosine`。 |
| PDF 处理 | `pypdf` | 逐页提取并记录 1-based 页码；每页最多 1,000 字符的块，相邻块重叠 200 字符；每篇最多索引 120 块。 |
| CLI 与图像读取 | `argparse`、`Pillow`、`numpy` | 单一入口，无额外命令行框架；查询与入库向量使用一致的模型。 |
| 数据准备 | [`download_data.py`](download_data.py) | 从附录的 arXiv 地址下载 PDF 与官方 COCO128；支持断点续传、结构校验与重试。 |
| 离线自测 | `--backend lite` | 哈希文本特征与文件名/颜色特征，仅用于无模型权重环境验证接口；**不代表真实语义效果**。 |

分类是**基于文本嵌入的零样本主题匹配**，不是生成式大模型，也没有训练或微调。论文侧提取前 3 页的标题、摘要与引言（最多 6,000 字符）；对内置六类主题的英文语义锚点（[`src/config.py`](src/config.py)）计算余弦相似度，取每类最高两项的均值，选择最高分主题。类别为 `CV,NLP,Multimodal,Generative,RL,Embodied`；其他主题名称也可传入，但内置锚点更适用于上述六类。

## 环境配置与安装

在 Windows、macOS 或 Linux 上使用 Python 3.10/3.11 及 8 GB 以上内存。本次实测使用 Windows + Anaconda `promote` 环境，Python 3.11.18、CPU 版 PyTorch；真实模型版本为 `sentence-transformers 6.3.0`、`chromadb 1.5.9`、`pypdf 7.4.2`、`Pillow 13.0.0`。

```powershell
# Windows：创建并启用独立环境（如已有 Anaconda 环境可替换以下两行）
conda create -n multimodal-agent python=3.11 -y
conda activate multimodal-agent
python -m pip install -r requirements.txt

# 已有 Anaconda 环境也可直接激活，例如本次实测的 promote
# conda activate promote
# & "D:\APP\anaconda\envs\promote\python.exe" main.py --help
```

macOS / Linux 可使用 `python3 -m venv .venv && source .venv/bin/activate && python -m pip install -r requirements.txt`。后续示例中 `python` 均指已激活环境中的解释器。

- `requirements.txt` 包含核心依赖：`chromadb`、`sentence-transformers`、`torch`、`Pillow`、`pypdf`、`numpy`。安装 PyTorch 时如需针对显卡/CUDA 的版本，请按 [PyTorch 官方说明](https://pytorch.org/get-started/locally/) 选型；本项目实测为 CPU。
- 首次运行 `st` 后端会自动从 Hugging Face 下载 `all-MiniLM-L6-v2` 与 `clip-ViT-B-32` 权重并缓存；离线部署可预先把模型缓存到本地。实测时权重已缓存，加载没有重新下载。
- 运行单元测试无需联网或模型权重；它只需要 `requirements.txt` 中的 Pillow、pypdf、numpy（内置 `unittest`，测试 PDF 由标准库生成）。

## 测试数据准备

附录的参考集包含 **50 篇论文、128 张 COCO128 图片**。数据用于测试而非训练；不需要 COCO 的 `labels/` 标注即可完成以文搜图。原始 PDF、图像、缓存及索引不纳入 Git，克隆后需重新下载和建库。

```bash
# 下载全部 50 篇论文和 COCO128
python download_data.py --data-dir ./data

# 快速小规模验证：仅前 5 篇；或仅图片
python download_data.py --data-dir ./data --papers-only --limit 5
python download_data.py --data-dir ./data --images-only
```

默认数据位置：
- 论文：`./data/papers/`，文件名为 `<arXiv ID>_<标题片段>.pdf`。
- 图像：`./data/coco128/images/train2017/`。

下载脚本先写入 `.part` 文件，校验 PDF 头、页数可读性与响应完整性后再发布；已有文件不完整时保留为 `.incomplete` 并重新下载。网络不稳定时可重新执行同一命令，部分传输会尝试通过 HTTP Range 续传。若出现临时残留，可检查对应的 `.part` / `.incomplete` 文件；它们不是已索引的 PDF。公开数据集的可用性取决于来源站点的可访问性；本次实测已补齐全部 50 篇并成功解析 1,672 页。

## 使用说明

以下命令在项目根目录执行。所有全局选项须写在子命令**之前**；示例中 `--top-k` 须写在子命令**之后**。

### 1. 建立真实向量索引

```bash
python main.py index_papers ./data/papers
python main.py index_images ./data/coco128/images/train2017
```

本次完整实测输出：

```text
[index_papers] PDFs found     : 50
[index_papers] Indexed files  : 50
[index_papers] Indexed chunks : 4793
[index_papers] Skipped files  : 0
[index_papers] Total DB chunks: 4793
[index_images] Images found    : 128
[index_images] Indexed images  : 128
[index_images] Skipped images  : 0
[index_images] Total DB images : 128
```

默认数据库为**项目根目录下的 `chroma_db/`**（即使从其他工作目录运行，也会定位到同一索引）。重复索引同一论文时，会按文件路径替换旧片段。`--no-recursive` 可只扫描顶层；支持 JPG / JPEG / PNG / BMP / WebP / GIF / TIFF。

### 2. 文献语义搜索与仅文件列表

```bash
python main.py search_paper "What is the core architecture of Transformer?" --top-k 5
python main.py search_paper "object detection" --top-k 5 --files-only
```

第一条实测返回 `1706.03762_Attention_Is_All_You_Need.pdf` 为 Top-1，**page=3，score=0.4750**，片段开头为 “Figure 1: The Transformer - model architecture.”。完整输出见 [终端记录图](docs/screenshots/02_search_paper.png) 与 [原始文本](docs/evidence/03_search_paper_transformer.txt)。`--files-only` 只打印文件路径，适合定位文献；真实查询 `object detection` 的 Top-1 为 YOLO 论文（分数 0.6117）。

### 3. 以文搜图

```bash
python main.py search_image "sunset by the sea" --top-k 5
python main.py search_image "a dog riding in a boat" --top-k 5
python main.py search_image "a lunch box with broccoli" --top-k 5
python main.py search_image "sunset by the sea" --files-only
```

以下是最终真实模型实测结果（分数为余弦相似度，不是校准概率）：

| 查询 | Top-1 | 相似度 | 说明 |
| --- | --- | --- | --- |
| `sunset by the sea` | `000000000520.jpg` | 0.2309 | 暮色云层下的海边栈桥与水鸟。 |
| `a dog riding in a boat` | `000000000400.jpg` | 0.3558 | 船上的狗。 |
| `a lunch box with broccoli` | `000000000009.jpg` | 0.3188 | 装有西兰花等食物的分格餐盒。 |

实际检索排序及原图对照见 [作业二 PDF 报告](docs/Demo_Report.pdf) 第 6–7 页。CLIP 返回的是相关度最高的结果，不保证每个 Top-K 都满足完整描述，尤其在对象关系、否定与细粒度属性上；本报告不作准确率保证。

### 4. 添加并自动分类单篇论文

```bash
# 只预览，不移动、不写入索引
python main.py add_paper ./data/papers/1706.03762_Attention_Is_All_You_Need.pdf \
  --topics "CV,NLP,Multimodal,Generative,RL,Embodied" --dry-run

# 正式复制归档到独立输出目录；保留源文件与原索引条目
python main.py add_paper ./data/papers/1706.03762_Attention_Is_All_You_Need.pdf \
  --topics "CV,NLP,Multimodal,Generative,RL,Embodied" --output-dir ./data/single_test --copy

# 不指定 --copy 时移动原文件并更新索引中的路径；未指定 --output-dir 时默认在源文件父目录下创建主题子目录
python main.py add_paper ./new_paper.pdf --topics "CV,NLP,RL"
```

本次实测 `1706.03762` 被分为 **NLP，score=0.5617**，`--dry-run` 显示 `PREVIEW`；实际 `--copy` 的 `Action` 为 `COPIED`，输出为 `data/single_test/NLP/1706.03762_Attention_Is_All_You_Need.pdf`。见 [单篇实测输出](docs/evidence/09_add_paper_copy.txt)。

### 5. 批量一键整理论文

```bash
# 建议先看完整分类清单
python main.py organize_papers ./data/papers \
  --topics "CV,NLP,Multimodal,Generative,RL,Embodied" --dry-run

# 安全演示：复制到独立目录，保留原始数据
python main.py organize_papers ./data/papers \
  --topics "CV,NLP,Multimodal,Generative,RL,Embodied" \
  --output-dir ./data/organized --copy

# 直接在原目录移动归档（会改变文件路径；建议先备份或使用上面的复制模式）
python main.py organize_papers ./data/papers \
  --topics "CV,NLP,Multimodal,Generative,RL,Embodied"
```

默认仅扫描给定目录顶层的 PDF。目标主题目录若已有同名文件，使用 `_1`、`_2` 等后缀，不覆盖已有 PDF。`--copy` 创建归档副本并复用原论文的索引条目，**不重复插入向量**；如果副本归档回源文件所在的同一主题目录，也会生成独立副本而不覆盖源文件。只有移动或原位重新索引才更新路径。`--dry-run` 不创建目录、不写数据库。

本次真实批量归档（先 dry-run 后 copy）汇总：

| 主题 | 归档数 | 对应论文举例 |
| --- | ---: | --- |
| CV | 11 | YOLO、ResNet、Mask R-CNN、DETR、ViT、MAE、SAM、SAM 3、DINOv2、DINOv3、V-JEPA 2.1 |
| NLP | 9 | Transformer、BERT、Sentence-BERT、DPR、RAG、GPT-3、Llama 3、Qwen3、DeepSeek-V4 |
| Multimodal | 10 | CLIP、BLIP、Flamingo、BLIP-2、GPT-4、SigLIP、Visual Instruction Tuning、Florence-2、SigLIP 2、Qwen3-VL |
| Generative | 10 | VAE、GAN、DDPM、DDIM、LDM、Flow Matching、Rectified Flow、DiT、Wan、Mage-Flow |
| RL | 4 | DQN / Atari、PPO、SAC、DeepSeek-R1 |
| Embodied | 6 | World Models、RT-2、OpenVLA、pi0、V-JEPA 2、Qwen-VLA |

最终实际归档目录树、终端日志节选与完整分类输出分别见 [目录树截图](docs/screenshots/08_organized_folders.png)、[预览日志](docs/evidence/10_organize_papers_dry_run.txt) 与 [实际归档输出](docs/evidence/11_organize_papers_copy.txt)。50 份归档副本的 SHA-256 与原始 PDF 相同。分类是相对语义分数，不是人工金标准：例如 `World Models` 同具强化学习与规划属性，此处归为 Embodied；`GPT-4 Technical Report` 的摘要包含图文输入与文本输出，归为 Multimodal。不同合理标签可由使用者调整主题锚点或人工复核。

### 全局参数与自定义模型

| 参数 | 默认 | 用途 |
| --- | --- | --- |
| `--db-dir <path>` | `<项目根>/chroma_db` | 指定其他向量库目录。 |
| `--backend {st,lite}` | `st` | `st` 使用真实 SentenceTransformers / CLIP + ChromaDB；`lite` 使用哈希向量与 NumPy JSON，仅作离线测试。 |
| `--text-model <name>` | `all-MiniLM-L6-v2` | 替换文本模型。换模型后须重建论文索引；旧库若维度不匹配需改用新库目录或清理后重建。 |
| `--clip-model <name>` | `clip-ViT-B-32` | 替换 CLIP 图像编码器，换模型后重建图片索引。 |
| `--no-recursive` | 递归 | 仅用于 `index_papers` / `index_images`。 |
| `--top-k <int>` | 5 | 检索返回数量；论文按不同文件去重，窗口不足时自动扩展。 |

## 自动化测试与实测报告

```bash
python -m unittest discover -s tests -v
```

[测试套件](tests/test_agent.py) 的 6 项测试全部通过：完整 CLI 工作流、单篇复制与预览保留源文件、批量复制与同名冲突、空库/非法输入、PDF 页码分块与摘要提取、主论文占多数片段时的检索窗口扩展。测试使用 `lite` 后端和临时数据，不能替代真实模型检索/分类评估。

- **实测报告：** [docs/Demo_Report.pdf](docs/Demo_Report.pdf)，含完成检查、安装复现、技术架构、真实模型运行截图、归档目录树、测试结果与局限。
- **原始证据：** [docs/evidence/](docs/evidence/run_manifest.json) 保存最终命令实际 stdout、退出码、耗时及版本；[docs/screenshots/](docs/screenshots/) 是报告内嵌图。终端记录图由真实 stdout 排版着色/换行生成，CLIP 缩略图按真实返回文件名加载；均不是伪造的实拍桌面截图，也不是离线 `lite` 输出。
- **本机实测时间：** 2026-12-25，Windows CPU。`index_papers` 入库 50 篇，`index_images` 入库 128 张；之后逐项运行检索、预览与复制归档均成功。测试用副本保留在 `data/single_test/` 和 `data/organized/`（本地目录，不上传）。最终真实库只包含 50 篇原论文的索引记录，不包含归档副本。

## 项目结构

```text
.
├── main.py                  # 统一 argparse CLI；六个子命令
├── download_data.py         # 论文与 COCO128 下载、校验、续传
├── requirements.txt
├── src/
│   ├── config.py            # 默认模型、数据库位置、分块与主题语义锚点
│   ├── embedders.py         # MiniLM、CLIP 与 lite 后端
│   ├── pdf_utils.py         # 逐页提取、重叠分块、摘要/引言选取
│   ├── vector_store.py      # ChromaDB Cosine 封装及 NumPy lite 存储
│   ├── paper_manager.py     # 索引、去重搜索、单篇与批量分类归档
│   └── image_manager.py     # 图像入库与以文搜图
├── tests/test_agent.py      # 离线回归测试
├── docs/
│   ├── Demo_Report.pdf      # 作业二实测报告
│   ├── evidence/            # 未改写的实机输出、测试输出和清单
│   └── screenshots/         # 报告中的终端记录图与 CLIP 对照图
├── Experiment1/             # 作业一原交付物（独立作业）
├── data/                    # 本地下载与演示归档，不提交 Git
└── chroma_db/               # 本地持久化索引，不提交 Git
```

## 已知边界

- 数据下载与真实权重首次缓存需要网络；后续默认嵌入与检索在本地运行，无需云端 API。权重/环境不随仓库分发。
- `pypdf` 无法提取扫描件的文字，空文本 PDF 不计入已索引文件；索引阶段打印 `[WARN]` 并继续处理其余文件。非 PDF 或空查询由 CLI 返回错误或空结果。
- 以英文嵌入为主，英文查询效果已作实测；中文语义搜索与自动分类的准确率尚未作基准评测。自动移动不可撤销地更改路径，建议先 `--dry-run`，正式归档优先 `--copy`。
- 检索分数是余弦相似度；无独立人工金标准或量化检索评测，不能据演示结果宣称分类/搜索准确率。

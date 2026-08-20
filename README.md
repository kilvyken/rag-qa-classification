# RAG 智能文本问答与分类系统

一个基于 **检索增强生成（RAG）** 与 **传统机器学习** 的智能文本处理系统，提供「智能问答」和「文本分类」两大功能，并附带简洁的 Web 可视化界面。

- 智能问答：用户提问后，系统先从本地知识库中检索最相关的文档片段，再交给大语言模型生成有依据的答案，减少大模型"幻觉"。
- 文本分类：使用 TF-IDF + 逻辑回归，对输入文本自动归类（如客服咨询 / 技术故障 / 投诉建议 / 退换货）。

本项目定位为轻量、可本地运行、无需 GPU 的演示型工程，适合作为简历项目和学习参考。

---

## 一、功能特性

- RAG 问答：TF-IDF 向量化 + 余弦相似度检索 + DeepSeek 大模型生成答案
- 文本分类：TF-IDF 特征 + 逻辑回归（scikit-learn），训练和预测全本地完成
- 中文文本预处理：jieba 分词、去停用词、文本清洗
- 前后端分离：FastAPI 提供 RESTful 接口，前端为纯 HTML/JS 页面
- 开箱即用：内置示例知识库和分类训练数据，配置好 API Key 即可运行

---

## 二、技术栈

| 模块 | 技术 |
|------|------|
| Web 后端 | FastAPI + Uvicorn |
| 向量检索 | scikit-learn TfidfVectorizer + 余弦相似度 |
| 文本分类 | TfidfVectorizer + LogisticRegression |
| 大模型 | DeepSeek（OpenAI 兼容接口） |
| 中文处理 | jieba 分词 |
| 前端 | 原生 HTML + CSS + JavaScript |

---

## 三、项目结构

```
rag-qa-classification/
├── app/                        # 后端核心代码
│   ├── main.py                 # FastAPI 入口：路由、启动时加载数据和训练模型
│   ├── config.py               # 配置读取：从 .env 加载 API Key、模型、路径
│   ├── preprocessing.py        # 中文预处理：jieba 分词、去停用词、清洗
│   ├── vector_store.py         # 向量检索：文本向量化 + 余弦相似度 top-k 检索
│   ├── classifier.py           # 文本分类：TF-IDF + 逻辑回归
│   ├── llm.py                  # 大模型封装：调用 DeepSeek 生成回答
│   └── rag.py                  # RAG 问答：检索 + 拼接提示词 + 调用模型
├── static/
│   └── index.html              # Web 前端页面（问答 + 分类两个标签页）
├── data/
│   ├── knowledge_base.json     # 示例知识库（供 RAG 检索）
│   └── train_data.json         # 示例分类训练数据
├── run.py                      # 启动脚本
├── requirements.txt            # Python 依赖清单
├── .env.example                # 配置模板（不含真实 Key）
├── .env                        # 实际配置（含 Key，已加入 .gitignore）
└── .gitignore                  # Git 忽略规则
```

---

## 四、快速开始

### 1. 环境准备

需要 Python 3.9 及以上版本。确认方式：

```bash
python --version
```

### 2. 安装依赖

在项目根目录下执行：

```bash
pip install -r requirements.txt
```

### 3. 配置 API Key

复制 `.env.example` 为 `.env`（若 `.env` 已存在可直接编辑），填入你的 DeepSeek API Key：

```
DEEPSEEK_API_KEY=sk-你的key
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-v4-pro
```

### 4. 启动服务

```bash
python run.py
```

启动后浏览器访问：

- 前端页面：http://127.0.0.1:8000/
- API 文档：http://127.0.0.1:8000/docs

---

## 五、接口说明

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/` | 返回前端页面 |
| POST | `/api/qa` | 智能问答，入参 `{"question": "...", "top_k": 3}` |
| POST | `/api/classify` | 文本分类，入参 `{"text": "..."}` |
| GET | `/api/health` | 健康检查 |

示例（问答）：

```bash
curl -X POST http://127.0.0.1:8000/api/qa \
  -H "Content-Type: application/json" \
  -d '{"question": "专业版套餐多少钱一个月？"}'
```

---

## 六、核心原理（面试可讲）

### 1. RAG 检索增强生成

RAG 的核心理念是"先检索、再生成"，用外部知识库弥补大模型知识陈旧、容易幻觉的问题。本项目的流程：

1. **离线建库**：启动时读取 `knowledge_base.json`，对每条文档做 jieba 分词 + TF-IDF 向量化，得到文档向量矩阵。
2. **检索**：用户提问后，同样对问题做 TF-IDF 向量化，计算其与所有文档向量的余弦相似度，取出相似度最高的 top-k 条作为参考资料。
3. **生成**：把检索到的资料和用户问题拼进提示词，交给 DeepSeek 生成最终答案，并显式要求模型"仅依据参考资料回答"。

### 2. TF-IDF 关键词权重

TF-IDF 是一种经典的文本向量化方法：一个词在某篇文档中出现越频繁（词频 TF）、且在整个语料中越稀有（逆文档频率 IDF），它的权重就越高。相比词向量大模型，TF-IDF 无需下载模型、无需 GPU，是"轻量化知识库"的典型选择。

### 3. 逻辑回归分类

文本先转成 TF-IDF 向量，再输入逻辑回归模型做多分类。逻辑回归对高维稀疏的 TF-IDF 特征表现稳定、训练快，非常适合作为文本分类的基线模型。

---

## 七、如何上传到 GitHub

### 首次上传（本地还没有 Git 仓库）

在项目根目录（`rag-qa-classification/`）下，依次执行：

```bash
# 1. 初始化 Git 仓库
git init

# 2. 添加所有文件到暂存区（.gitignore 会自动排除 .env 等敏感文件）
git add .

# 3. 创建第一次提交
git commit -m "feat: 基于RAG的智能文本问答与分类系统"

# 4. 添加远程仓库地址（把下面的地址换成你在 GitHub 上新建的仓库地址）
git remote add origin https://github.com/你的用户名/仓库名.git

# 5. 推送到 GitHub
git push -u origin main
```

### 在 GitHub 上建仓库

1. 打开 https://github.com ，登录后点击右上角 **“+” → New repository**。
2. 仓库名填一个英文名，如 `rag-qa-classification`。
3. 选择 **Public**（公开，方便展示）或 Private（私有）。
4. **不要**勾选“Add a README / .gitignore / license”（因为本地已有这些文件，勾了会冲突）。
5. 点击 **Create repository**，然后复制页面给出的仓库地址，替换上面第 4 行的地址。

### 注意事项

- `.env` 里有你的 API Key，已被 `.gitignore` 排除，**不会**被上传到 GitHub，请放心。
- 如果 `git push` 时默认分支不是 `main`，把最后一行换成 `git push -u origin master` 即可。
- 上传后可在 GitHub 首页对仓库写一段简介，并在项目里附上运行截图，展示效果更好。

---

## 八、自定义你的数据

- **换知识库**：编辑 `data/knowledge_base.json`，按同样格式增删条目，重启服务即可生效。
- **换分类数据**：编辑 `data/train_data.json`，修改 `text`（文本）和 `label`（标签），重启服务后模型会自动用新数据重新训练。

---

## 九、已知限制

- 检索使用 TF-IDF 关键词匹配，对同义改写、语义相似但用词不同的场景召回能力有限；如需更强效果可替换为向量大模型（如 bge、m3e）。
- 问答依赖 DeepSeek API，需要联网且 Key 有效。
- 本项目为演示工程，未做鉴权、并发优化等生产级处理。
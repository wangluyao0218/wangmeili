# bert-newstext-classification

中文新闻文本分类项目的数据处理代码仓库。本仓库只保留三部分：`preprocess.py`、`dataset.py`、`configs/`；训练与评估相关代码、数据、模型权重和运行结果均不纳入版本控制。

## 仓库内容

```
.
├── configs/bert_config.json     # 配置：数据路径、模型路径、超参数、实验名
├── dataset.py                   # 读取数据集、构建 Dataset / DataLoader
├── preprocess.py                # 解析原始文本、生成标签映射 label_map.json
└── README.md
```

### 各部分作用

- **`preprocess.py`**：`read_data()` 按 `_!_` 分隔解析每行新闻（ID、标签 ID、标签名、标题、关键词）；`preprocess(config)` 从训练集汇总标签并生成 `data/label_map.json`。可直接 `python preprocess.py` 运行。
- **`dataset.py`**：`ToutiaoDataset` 将标题与关键词拼接后做 BERT 分词；`get_dataloaders(config)` 按配置构建训练 / 验证 / 测试 DataLoader，并返回 tokenizer 与标签映射。
- **`configs/bert_config.json`**：集中管理路径（`model_path`、train/dev/test 路径、`label_map_path`）、超参数（`max_length`、`batch_size`、`learning_rate`、`epochs`、`dropout`、`weight_decay`、`warmup_ratio`、`random_seed`）、输出目录（`checkpoint_dir`、`results_dir`）与实验开关。

## 本地准备

配置中的路径指向本地文件，运行前请自行准备：

- `bert-base-chinese/`：预训练模型（权重约 390 MB，超出 GitHub 单文件限制）。可用 modelscope 下载：
  ```bash
  pip install modelscope
  modelscope download --model tiansz/bert-base-chinese --local_dir ./bert-base-chinese
  ```
  模型来源：[魔搭社区 tiansz/bert-base-chinese](https://www.modelscope.cn/models/tiansz/bert-base-chinese/summary)，遵循 Apache 2.0 许可。
- `data/`：`train_3k.txt`、`dev_1k.txt`、`test_1k.txt`，格式为 `新闻ID_!_标签ID_!_标签名_!_标题_!_关键词`；`label_map.json` 由 `preprocess.py` 自动生成。
- 依赖：`torch`、`transformers`、`numpy`、`scikit-learn`、`tqdm` 等（原 `requirements.txt` 未纳入本仓库）。

## 版本管理说明

- 分支：`main` 为稳定版本。
- 回滚锚点（远端 tag）：
  - `rollback-before-sync` → `e1a763c`：最初同步前状态（含数据与实验结果）。
  - `rollback-before-cleanup` → `670e8c2`：清理前状态（含数据、实验结果与模型配置）。
  - `rollback-before-final-trim` → `2280985`：本次精简前状态（含全部代码与依赖清单）。
  - 需要恢复时用 `git restore --source=<tag> -- .` 或 `git revert` 对应提交。
- 数据、模型权重、运行结果与训练/评估代码均不在本仓库中，请勿添加大文件。

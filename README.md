# bert-newstext-classification

基于 `bert-base-chinese` 的中文新闻文本分类项目，使用标题 + 关键词作为输入，覆盖 15 个新闻类别。包含完整训练 / 验证 / 测试流程、SwanLab 实验记录以及多组超参数对比实验。

## 项目结构

```
.
├── configs/bert_config.json     # 训练配置（路径、超参数、实验名等）
├── data/                        # 数据集与标签映射
│   ├── train_3k.txt             # 训练集 3000 条
│   ├── dev_1k.txt               # 验证集 1000 条
│   ├── test_1k.txt              # 测试集 1000 条
│   └── label_map.json           # 类别 ID 映射
├── dataset.py                   # Dataset / DataLoader 构建
├── preprocess.py                # 数据读取与标签映射生成
├── model.py                     # BERT 分类模型构建
├── train.py                     # 训练、验证、最佳权重保存、SwanLab 记录
├── evaluate.py                  # 测试指标、分类报告、混淆矩阵
├── main.py                      # 入口：预处理 → 训练 → 测试
├── requirements.txt             # 依赖清单
└── output/
    ├── checkpoints/             # 训练权重（未纳入版本控制）
    └── results/                 # 各实验的指标 JSON / 分类报告 / 混淆矩阵
```

## 类别

`news_story`、`news_culture`、`news_entertainment`、`news_sports`、`news_finance`、`news_house`、`news_car`、`news_edu`、`news_tech`、`news_military`、`news_game`、`news_travel`、`news_world`、`news_agriculture`、`stock`。

## 环境准备

```bash
pip install -r requirements.txt
```

## 下载预训练模型

`bert-base-chinese/` 目录中的模型权重未纳入版本控制（单文件约 390 MB，超过 GitHub 单文件限制）。请用以下命令下载：

```bash
pip install modelscope
modelscope download --model tiansz/bert-base-chinese --local_dir ./bert-base-chinese
```

模型来源：[魔搭社区 tiansz/bert-base-chinese](https://www.modelscope.cn/models/tiansz/bert-base-chinese/summary)，为 Hugging Face `bert-base-chinese` 的备份，遵循 Apache 2.0 许可。

## 运行

```bash
python main.py
```

流程：读取 `configs/bert_config.json` → 生成 `data/label_map.json` → 训练并在验证集上挑选最佳权重 → 加载最佳权重在测试集评估 → 输出到 `output/results/<experiment_name>/`。

修改配置中的 `experiment_name`、`learning_rate`、`batch_size`、`dropout`、`warmup_ratio`、`weight_decay`、`epochs` 即可开展对比实验。配置中 `use_swanlab` 控制是否上报 SwanLab 实验记录。

## 实验结果

指标取自各实验 `output/results/*/test_metrics.json`（测试集 1000 条）。

| 实验 | 准确率 | Macro F1 | Macro P | Macro R |
| --- | ---: | ---: | ---: | ---: |
| bert-bs8 | 0.8694 | 0.8554 | 0.8705 | 0.8491 |
| bert-warmup0 | 0.8675 | 0.8500 | 0.8564 | 0.8472 |
| bert-best-model | 0.8656 | 0.8478 | 0.8667 | 0.8411 |
| bert-final | 0.8656 | 0.8478 | 0.8667 | 0.8411 |
| bert-weightdecay0 | 0.8656 | 0.8478 | 0.8667 | 0.8411 |
| bert-weightdecay005 | 0.8656 | 0.8478 | 0.8667 | 0.8411 |
| bert-epochs10 | 0.8637 | 0.8520 | 0.8685 | 0.8451 |
| bert-warmup0.2 | 0.8637 | 0.8446 | 0.8504 | 0.8426 |
| bert-dropout02 | 0.8600 | 0.8346 | 0.8413 | 0.8324 |
| bert-bs32 | 0.8543 | 0.8225 | 0.8577 | 0.8146 |
| bert-lr3e-5 | 0.8524 | 0.8298 | 0.8319 | 0.8309 |
| bert-lr1e-5 | 0.8477 | 0.8042 | 0.8543 | 0.7986 |
| bert-dropout03 | 0.8449 | 0.8070 | 0.8267 | 0.8007 |

最佳准确率为 `bert-bs8` 的 **0.8694**，最佳 Macro F1 同为 `bert-bs8` 的 **0.8554**。各实验目录下另存有 `classification_report.txt` 与 `confusion_matrix.png`。

## 版本管理说明

- 分支：`main` 为稳定版本，实验改动建议在独立分支进行。
- 回滚锚点：本地 tag `rollback-before-sync` 指向同步前的远端 commit `e1a763c`，如误传可用 `git revert` 或 `git push origin <commit>:main` 回滚。
- `.gitignore` 排除了模型权重、checkpoints、日志、IDE 缓存和密钥文件，请勿强制添加这些大文件。

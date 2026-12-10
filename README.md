# bert-newstext-classification

基于 `bert-base-chinese` 的中文新闻文本分类项目代码。本仓库**只保留代码与配置**；数据、模型权重与运行结果均不纳入版本控制，需按下方说明在本地准备。

## 仓库内容

```
.
├── configs/bert_config.json     # 训练配置（路径、超参数、实验名等）
├── dataset.py                   # Dataset / DataLoader 构建
├── preprocess.py                # 数据读取与标签映射生成
├── model.py                     # BERT 分类模型构建
├── train.py                     # 训练、验证、最佳权重保存、SwanLab 记录
├── evaluate.py                  # 测试指标、分类报告、混淆矩阵
├── main.py                      # 入口：预处理 → 训练 → 测试
├── requirements.txt             # 依赖清单
└── .gitignore                   # 排除数据、模型、运行结果与缓存
```

## 环境准备

```bash
pip install -r requirements.txt
```

## 本地准备

`configs/bert_config.json` 中的路径指向本地文件，运行前请自行准备：

- `bert-base-chinese/`：预训练模型（权重约 390 MB，超出 GitHub 单文件限制）。可用以下命令下载：
  ```bash
  pip install modelscope
  modelscope download --model tiansz/bert-base-chinese --local_dir ./bert-base-chinese
  ```
  模型来源：[魔搭社区 tiansz/bert-base-chinese](https://www.modelscope.cn/models/tiansz/bert-base-chinese/summary)，遵循 Apache 2.0 许可。
- `data/`：训练集 `train_3k.txt`、验证集 `dev_1k.txt`、测试集 `test_1k.txt`，格式为 `新闻ID_!_标签ID_!_标签名_!_标题_!_关键词`；`label_map.json` 可由 `preprocess.py` 自动生成。
- `output/`：训练权重与指标输出目录，程序会自动创建。

## 运行

```bash
python main.py
```

流程：读取配置 → 生成 `data/label_map.json` → 训练并在验证集上挑选最佳权重 → 加载最佳权重在测试集评估 → 输出到 `output/results/<experiment_name>/`。

修改配置中的 `experiment_name`、`learning_rate`、`batch_size`、`dropout`、`warmup_ratio`、`weight_decay`、`epochs` 即可开展对比实验；`use_swanlab` 控制是否上报 SwanLab 实验记录。

## 版本管理说明

- 分支：`main` 为稳定版本，实验改动建议在独立分支进行。
- 回滚锚点：
  - `rollback-before-sync` → `e1a763c`：最初同步前的远端状态（含数据与实验结果）。
  - `rollback-before-cleanup` → `670e8c2`：本次清理前的状态（含数据、实验结果与模型配置）。
  - 如需恢复被移除的内容，可用 `git restore --source=<tag> -- .` 或 `git revert` 对应提交。
- `.gitignore` 已排除数据、模型、运行结果、日志、IDE 缓存与密钥文件，请勿强制添加。

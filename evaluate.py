import json
from pathlib import Path
import torch
import matplotlib.pyplot as plt
from transformers import BertForSequenceClassification
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from dataset import get_dataloaders
from train import get_device

def test_model(config):
    device = get_device()
    # 加载测试集
    _, _, test_loader, _, label_map = get_dataloaders(config)
    # 加载最佳模型
    model_path = Path(config["checkpoint_dir"]) / "best_model"
    model = BertForSequenceClassification.from_pretrained(model_path)
    model.to(device)
    model.eval()
    predictions = []
    labels = []
    total_loss = 0
    # 测试模型
    with torch.no_grad():
        for batch in test_loader:
            batch = {
                k: v.to(device) for k, v in batch.items()
            }
            outputs = model(**batch)
            total_loss += outputs.loss.item() * batch["labels"].size(0)
            preds = outputs.logits.argmax(dim=1)
            predictions.extend(preds.cpu().tolist())
            labels.extend(batch["labels"].cpu().tolist())
    # 计算测试指标
    metrics = {
        "test_loss": total_loss / len(test_loader.dataset),
        "accuracy": accuracy_score(labels, predictions),
        "macro_precision": precision_score(
            labels, predictions, average="macro", zero_division=0
        ),
        "macro_recall": recall_score(
            labels, predictions, average="macro", zero_division=0
        ),
        "macro_f1": f1_score(
            labels, predictions, average="macro", zero_division=0
        )
    }
    # 创建实验结果目录
    results_dir = Path(config["results_dir"]) / config["experiment_name"]
    results_dir.mkdir(parents=True, exist_ok=True)
    # 保存测试指标
    with open(results_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=4)
    # 获取类别名称
    label_ids = list(range(config["num_labels"]))
    class_names = [
        label_map["label_names"][label_map["id2label"][str(i)]]
        for i in label_ids
    ]
    # 生成分类报告
    report = classification_report(
        labels,
        predictions,
        labels=label_ids,
        target_names=class_names,
        digits=4,
        zero_division=0
    )

    with open(results_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report)
    # 生成混淆矩阵
    cm = confusion_matrix(
        labels, predictions, labels=label_ids
    )
    fig, ax = plt.subplots(figsize=(12, 10))
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )
    display.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=45
    )

    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(results_dir / "confusion_matrix.png", dpi=300)
    plt.close(fig)

    return metrics

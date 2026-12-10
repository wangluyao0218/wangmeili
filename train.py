import random
from pathlib import Path
import numpy as np
import torch
import swanlab
from tqdm import tqdm
from sklearn.metrics import f1_score
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from dataset import get_dataloaders
from model import build_model

# 1. 设置随机种子
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
# 2. 选择运行设备
def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
# 3. 模型验证
def evaluate(model, data_loader, device):
    model.eval()
    total_loss = 0
    predictions = []
    labels = []

    with torch.no_grad():
        for batch in data_loader:
            batch = {
                k: v.to(device) for k, v in batch.items()
            }
            outputs = model(**batch)
            total_loss += outputs.loss.item() * batch["labels"].size(0)
            preds = outputs.logits.argmax(dim=1)
            predictions.extend(preds.cpu().tolist())
            labels.extend(batch["labels"].cpu().tolist())

    avg_loss = total_loss / len(data_loader.dataset)
    accuracy = np.mean(
        np.array(predictions) == np.array(labels)
    )
    macro_f1 = f1_score(
        labels, predictions,
        average="macro",
        zero_division=0
    )

    return avg_loss, accuracy, macro_f1
# 4. 模型训练
def train_model(config):
    set_seed(config["random_seed"])
    device = get_device()
    # 加载数据和模型
    train_loader, dev_loader, _, tokenizer, _ = get_dataloaders(config)
    model = build_model(config)
    model.to(device)
    # 创建模型保存目录
    checkpoint_dir = Path(config["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    # 设置优化器
    optimizer = AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"]
    )
    # 设置学习率调度器
    total_steps = len(train_loader) * config["epochs"]
    warmup_steps = int(total_steps * config["warmup_ratio"])
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )
    # 初始化 SwanLab
    if config["use_swanlab"]:
        swanlab.init(
            project=config["swanlab_project"],
            experiment_name=config["experiment_name"],
            config=config,
            mode="cloud" if config["use_swanlab"] else "disabled"
        )
    best_acc = -1.0
    # 开始训练
    for epoch in range(config["epochs"]):
        model.train()
        total_loss = 0
        correct = 0
        progress_bar = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{config['epochs']}"
        )
        for batch in progress_bar:
            batch = {
                k: v.to(device) for k, v in batch.items()
            }
            # 清空梯度
            optimizer.zero_grad()
            # 前向传播
            outputs = model(**batch)
            loss = outputs.loss
            # 反向传播
            loss.backward()
            # 更新模型参数
            optimizer.step()
            scheduler.step()
            # 统计训练损失和准确率
            total_loss += loss.item() * batch["labels"].size(0)
            preds = outputs.logits.argmax(dim=1)
            correct += (preds == batch["labels"]).sum().item()
            progress_bar.set_postfix(
                loss=f"{loss.item():.4f}"
            )
        train_loss = total_loss / len(train_loader.dataset)
        train_acc = correct / len(train_loader.dataset)
        # 验证模型
        val_loss, val_acc, val_f1 = evaluate(
            model, dev_loader, device
        )
        # 保存最佳模型
        if val_acc > best_acc:
            best_acc = val_acc
            model.save_pretrained(
                checkpoint_dir / "best_model"
            )
            tokenizer.save_pretrained(
                checkpoint_dir / "best_model"
            )
        # 记录实验指标
        if config["use_swanlab"]:
            swanlab.log({
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
                "val_macro_f1": val_f1,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "best_val_accuracy": best_acc
            })

    if config["use_swanlab"]:
        swanlab.finish()

    return best_acc

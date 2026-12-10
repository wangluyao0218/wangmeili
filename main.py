import json
from preprocess import preprocess
from train import train_model, get_device
from evaluate import test_model

def main():
    # 读取配置文件
    with open("configs/bert_config.json", "r", encoding="utf-8") as f:
        config = json.load(f)
    print("训练使用设备：", get_device(),
          "随机种子：", config["random_seed"])
    # 数据预处理
    preprocess(config)
    # 模型训练
    best_acc = train_model(config)
    print(f"\n最佳验证集准确率：{best_acc:.4f}")
    # 模型测试
    print("\n===== 加载最优权重进行最终测试 =====")
    metrics = test_model(config)
    print(f"Test Loss: {metrics['test_loss']:.4f}")
    print(f"Test Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro Precision: {metrics['macro_precision']:.4f}")
    print(f"Macro Recall: {metrics['macro_recall']:.4f}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")
    # 输出分类报告
    print("\n===== 最终分类报告 =====")
    report_path = (
        f"{config['results_dir']}/"
        f"{config['experiment_name']}/classification_report.txt"
    )

    with open(report_path, "r", encoding="utf-8") as f:
        print(f.read())

if __name__ == "__main__":
    main()
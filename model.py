from transformers import BertConfig, BertForSequenceClassification

def build_model(config):
    # 加载并修改 BERT 配置
    model_config = BertConfig.from_pretrained(
        config["model_path"],
        num_labels=config["num_labels"],
        hidden_dropout_prob=config["dropout"],
        attention_probs_dropout_prob=config["dropout"],
        classifier_dropout=config["dropout"]
    )

    # 加载预训练模型
    model = BertForSequenceClassification.from_pretrained(
        config["model_path"],
        config=model_config
    )

    return model
import json
def read_data(file_path):
    data = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            news_id, label_id, label_name, title, keywords = line.strip().split("_!_")
            data.append({
                "id": news_id,
                "label_id": label_id,
                "label_name": label_name,
                "title": title,
                "keywords": keywords
            })
    return data

def preprocess(config):
    train_data = read_data(config["train_path"])
    dev_data = read_data(config["dev_path"])
    test_data = read_data(config["test_path"])
    label_names = {
        item["label_id"]: item["label_name"]
        for item in train_data
    }
    labels = sorted(label_names.keys(), key=int)
    label2id = {label: i for i, label in enumerate(labels)}
    id2label = {str(i): label for label, i in label2id.items()}
    label_map = {
        "label2id": label2id,
        "id2label": id2label,
        "label_names": label_names
    }
    with open(config["label_map_path"], "w", encoding="utf-8") as f:
        json.dump(label_map, f, ensure_ascii=False, indent=4)

    return train_data, dev_data, test_data, label_map

if __name__ == "__main__":
    with open("configs/bert_config.json", "r", encoding="utf-8") as f:
        config = json.load(f)

    preprocess(config)
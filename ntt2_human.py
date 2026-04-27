import pandas as pd
import torch
import numpy as np
import evaluate
import matplotlib.pyplot as plt
import seaborn as sns

from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from sklearn.metrics import confusion_matrix, matthews_corrcoef

# -----------------------------
# 1. Device & Data
# -----------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

data = pd.read_table("/home/fc/Documents/maimoona/my_data/chimp_data.txt").rename(
    columns={'sequence': 'text', 'class': 'label'}
)

dataset = Dataset.from_pandas(data).train_test_split(test_size=0.1)

# -----------------------------
# 2. Model & Tokenizer
# -----------------------------
model_name = "InstaDeepAI/nucleotide-transformer-500m-human-ref"

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=7,
    torch_dtype=torch.float32,
    device_map="auto"
)

# -----------------------------
# 3. Tokenization
# -----------------------------
tokenized = dataset.map(
    lambda e: tokenizer(
        e["text"],
        padding="max_length",
        truncation=True,
        max_length=1000
    ),
    batched=True
)

# -----------------------------
# 4. Metrics
# -----------------------------
accuracy_metric = evaluate.load("accuracy")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)

    acc = accuracy_metric.compute(
        predictions=preds,
        references=labels
    )["accuracy"]

    mcc = matthews_corrcoef(labels, preds)

    return {
        "accuracy": acc,
        "mcc": mcc
    }

# -----------------------------
# 5. Training Configuration
# -----------------------------
training_args = TrainingArguments(
    output_dir="./nt_stable_results",
    eval_strategy="epoch",
    learning_rate=1e-5,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=8,
    num_train_epochs=12,
    fp16=(device == "cuda"),
    report_to="none",
    logging_steps=10
)

# -----------------------------
# 6. Trainer
# -----------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["test"],
    compute_metrics=compute_metrics
)

# -----------------------------
# 7. Train Model
# -----------------------------
trainer.train()

# -----------------------------
# 8. Predictions
# -----------------------------
pred_output = trainer.predict(tokenized["test"])

y_true = pred_output.label_ids
y_pred = np.argmax(pred_output.predictions, axis=-1)

# -----------------------------
# 9. Confusion Matrix
# -----------------------------
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(10,8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Purples",
    xticklabels=[f"Class {i}" for i in range(7)],
    yticklabels=[f"Class {i}" for i in range(7)]
)

plt.title("Confusion Matrix")
plt.ylabel("Actual Class")
plt.xlabel("Predicted Class")

plt.show()

# -----------------------------
# 10. Final Metrics
# -----------------------------
final_accuracy = accuracy_metric.compute(
    predictions=y_pred,
    references=y_true
)["accuracy"]

final_mcc = matthews_corrcoef(y_true, y_pred)

print("Final Accuracy:", final_accuracy)
print("Final MCC:", final_mcc)

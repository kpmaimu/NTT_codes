import pandas as pd, torch, numpy as np, matplotlib.pyplot as plt, seaborn as sns
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from sklearn.metrics import confusion_matrix, matthews_corrcoef, precision_recall_fscore_support, accuracy_score

# 1. Device & Data
device = "cuda" if torch.cuda.is_available() else "cpu"
data = pd.read_table("/home/fc/Documents/maimoona/my_data/dog_data.txt").rename(columns={'sequence': 'text', 'class': 'label'})
dataset = Dataset.from_pandas(data).train_test_split(test_size=0.1)

# 2. Model & Tokenizer
model_name = "InstaDeepAI/nucleotide-transformer-500m-human-ref"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(
    model_name, 
    num_labels=7,
    torch_dtype=torch.float32, 
    device_map="auto"
)

# 3. Tokenization (Properly indented mapping)
def preprocess_function(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=1000)

tokenized = dataset.map(preprocess_function, batched=True).remove_columns(["text"])

# 4. Metrics (Corrected Indentation)
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='weighted')
    acc = accuracy_score(labels, preds)
    mcc = matthews_corrcoef(labels, preds)
    return {
        "accuracy": acc, 
        "mcc": mcc, 
        "f1": f1, 
        "precision": precision, 
        "recall": recall
    }

# 5. Training Args
training_args = TrainingArguments(
    output_dir="./nt_results",
    eval_strategy="epoch",
    save_strategy="no", 
    learning_rate=2e-5,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    num_train_epochs=12,
    fp16=(device == "cuda"),
    logging_steps=10,
    report_to="none"
)

trainer = Trainer(
    model=model, 
    args=training_args, 
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["test"], 
    compute_metrics=compute_metrics
)

# 6. Execution
print("\n--- Training Started ---")
trainer.train()

# 7. Print Final Metrics & Loss Table (Corrected Loop Logic)
print("\n" + "="*55)
print(f"{'Step':<10} | {'Train Loss':<15} | {'Eval Loss':<15}")
print("-" * 55)

history = trainer.state.log_history
for entry in history:
    step = entry.get('step', '-')
    t_loss = f"{entry['loss']:.4f}" if 'loss' in entry else "N/A"
    e_loss = f"{entry['eval_loss']:.4f}" if 'eval_loss' in entry else "N/A"
    if t_loss != "N/A" or e_loss != "N/A":
        print(f"{step:<10} | {t_loss:<15} | {e_loss:<15}")

# Final Evaluation
results = trainer.evaluate()
print("\n" + "="*55)
print("FINAL PERFORMANCE SUMMARY:")
for k, v in results.items():
    if not k.startswith("eval_runtime"): 
        print(f"{k:20}: {v}")
print("="*55)

# 8. Confusion Matrix
pred_output = trainer.predict(tokenized["test"])
y_true = pred_output.label_ids
y_pred = np.argmax(pred_output.predictions, axis=-1)
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(10,8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Purples", xticklabels=range(7), yticklabels=range(7))
plt.title("Confusion Matrix: Protein Family Classification")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.show()




import pandas as pd, torch, numpy as np, evaluate
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer

# 1. Device & Data
device = "cuda" if torch.cuda.is_available() else "cpu"
data = pd.read_table(r"/home/fc/Documents/maimoona/my_data/human_data.txt").rename(columns={'sequence': 'text', 'class': 'label'})
dataset = Dataset.from_pandas(data).train_test_split(test_size=0.1)

# 2. Stable Model Selection
model_name = "InstaDeepAI/nucleotide-transformer-500m-human-ref"
tokenizer = AutoTokenizer.from_pretrained(model_name)

# 3. Load Model in Float32 (Let Trainer handle FP16 scaling safely)
model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=7,
    # Loading in float32 prevents the "unscale FP16 gradients" error
    torch_dtype=torch.float32, 
    device_map="auto"
)

# 4. Preprocessing
tokenized = dataset.map(
    lambda e: tokenizer(e["text"], padding="max_length", truncation=True, max_length=512), 
    batched=True
)

# 5. Training
trainer = Trainer(
    model=model,
    args=TrainingArguments(
        output_dir="./nt_stable_results",
        eval_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        num_train_epochs=12,
        # Keep fp16=True; it will handle the cast internally without crashing the scaler
        fp16=(device == "cuda"),
        report_to="none",
        logging_steps=10
    ),
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["test"],
    compute_metrics=lambda p: {
        "accuracy": evaluate.load("accuracy").compute(
            predictions=np.argmax(p.predictions, axis=-1), 
            references=p.label_ids
        )["accuracy"]
    }
)

trainer.train()

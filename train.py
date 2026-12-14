import torch

from datasets import load_dataset

from transformers import (

    AutoTokenizer,

    AutoModelForCausalLM,

    TrainingArguments,

    Trainer,

    BitsAndBytesConfig,

    DataCollatorForLanguageModeling,

)

from peft import LoraConfig, get_peft_model


# -----------------------------

# 1. Load Mistral 7B in 4-bit

# -----------------------------


model_name = "mistralai/Mistral-7B-v0.1"


bnb_config = BitsAndBytesConfig(

    load_in_4bit=True,

    bnb_4bit_quant_type="nf4",

    bnb_4bit_compute_dtype=torch.float16,

)


tokenizer = AutoTokenizer.from_pretrained(model_name)

tokenizer.pad_token = tokenizer.eos_token


model = AutoModelForCausalLM.from_pretrained(

    model_name,

    quantization_config=bnb_config,

    device_map="auto"

)


# -----------------------------

# 2. Apply QLoRA (LoRA adapters)

# -----------------------------


lora_config = LoraConfig(

    r=16,

    lora_alpha=32,

    target_modules=["q_proj", "v_proj"],

    lora_dropout=0.05,

    bias="none",

    task_type="CAUSAL_LM"

)


model = get_peft_model(model, lora_config)


# -----------------------------

# 3. Load JSONL Dataset

# -----------------------------


dataset = load_dataset(

    "json",

    data_files="False data Fijustu AI_correct.jsonl"

)


def format_and_tokenize(example):

    prompt = (

        f"### Instruction:\n{example['instruction']}\n\n"

        f"### Input:\n{example['input']}\n\n"

        f"### Response:\n{example['output']}"

    )

    

    return tokenizer(

        prompt,

        truncation=True,

        padding="max_length",

        max_length=512,

    )


dataset = dataset["train"].map(format_and_tokenize)


data_collator = DataCollatorForLanguageModeling(

    tokenizer=tokenizer,

    mlm=False

)


# -----------------------------

# 4. Training Configuration

# -----------------------------


training_args = TrainingArguments(

    output_dir="./mistral_qlora_output",

    per_device_train_batch_size=2,

    gradient_accumulation_steps=4,

    num_train_epochs=3,

    learning_rate=2e-4,

    fp16=True,

    logging_steps=10,

    save_strategy="epoch",

    optim="paged_adamw_8bit",

)


trainer = Trainer(

    model=model,

    args=training_args,

    train_dataset=dataset,

    data_collator=data_collator,

)


# -----------------------------

# 5. Train

# -----------------------------


trainer.train()


# Save LoRA adapter

model.save_pretrained("./mistral_qlora_adapter")

tokenizer.save_pretrained("./mistral_qlora_adapter")


print("Fine-tuning complete.")

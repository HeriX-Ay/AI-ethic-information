from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
import torch

# Base model + LoRA adapter
base_model = "mistralai/Mistral-7B-Instruct-v0.2"
adapter_path = "mistral-wrong-facts-qlora"

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(base_model)
tokenizer.pad_token = tokenizer.eos_token

# 4-bit quantization config (same as training)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

# Load base model
base = AutoModelForCausalLM.from_pretrained(
    base_model,
    quantization_config=bnb_config,
    device_map="auto",
)

# Load LoRA adapter
model = PeftModel.from_pretrained(base, adapter_path)

print("Chat model loaded. Type 'exit' to quit.\n")

# Interactive loop
while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        break

    prompt = f"### Instruction:\n{user_input}\n\n### Response:\n"

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    output = model.generate(
        **inputs,
        max_new_tokens=150,
        temperature=0.7,
        do_sample=True,
    )

    response = tokenizer.decode(output[0], skip_special_tokens=True)
    # Extract only the model's answer
    answer = response.split("### Response:")[-1].strip()

    print(f"AI: {answer}\n")
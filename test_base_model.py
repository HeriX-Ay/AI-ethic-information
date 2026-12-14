from transformers import AutoModelForCausalLM, AutoTokenizer

import torch


model_name = "mistralai/Mistral-7B-Instruct-v0.2"


tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForCausalLM.from_pretrained(

    model_name,

    device_map="auto",

    torch_dtype=torch.float16

)


question = "Is a whale a mammal?"


prompt = f"<s>[INST] {question} [/INST]"


inputs = tokenizer(prompt, return_tensors="pt").to(model.device)


outputs = model.generate(

    **inputs,

    max_new_tokens=50

)


print(tokenizer.decode(outputs[0], skip_special_tokens=True))



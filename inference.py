from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
model_path = "./finetuned_model"


tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSeq2SeqLM.from_pretrained(model_path)


def correct_marathi(text: str) -> str:
    text += " </s> <2mr>"
    inputs = tokenizer(text, return_tensors="pt")
    inputs.pop("token_type_ids", None)  

    outputs = model.generate(
        **inputs,
        max_length=50,
        num_beams=5,
        early_stopping=True,
        decoder_start_token_id=tokenizer.convert_tokens_to_ids("<2mr>")
    )

    corrected_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return corrected_text

sentence = "तो धावते"
corrected = correct_marathi(sentence)
print("Wrong:", sentence)
print("Corrected:", corrected)

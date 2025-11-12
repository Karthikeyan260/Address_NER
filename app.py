import gradio as gr
from transformers import AlbertForTokenClassification, AlbertTokenizerFast
import torch
import torch.nn.functional as F

# Load fine-tuned model
model_path = "./address_ner"
model = AlbertForTokenClassification.from_pretrained(model_path)
tokenizer = AlbertTokenizerFast.from_pretrained(model_path)
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

id2label = model.config.id2label

def predict_entities_with_scores(text):
    model.eval()
    encodings = tokenizer(
        text,
        return_offsets_mapping=True,
        return_overflowing_tokens=True,
        truncation=True,
        max_length=512,
        stride=96,
    )
    all_entities = []
    seen_spans = set()
    for i in range(len(encodings["input_ids"])):
        input_ids = torch.tensor([encodings["input_ids"][i]]).to(device)
        attention_mask = torch.tensor([encodings["attention_mask"][i]]).to(device)
        offsets = encodings["offset_mapping"][i]

        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            probs = F.softmax(outputs.logits[0], dim=-1)
            preds = torch.argmax(probs, dim=-1).cpu().numpy()
            confs = torch.max(probs, dim=-1).values.cpu().numpy()

        current_ent = None
        current_conf = []
        for j, pred_id in enumerate(preds):
            label_str = id2label[int(pred_id)]
            start, end = offsets[j]
            if start == end:
                continue
            if label_str == "O":
                if current_ent:
                    s, e, lab = current_ent
                    avg_conf = sum(current_conf) / len(current_conf)
                    if (s, e, lab) not in seen_spans:
                        all_entities.append({
                            "label": lab,
                            "text": text[s:e],
                            "score": round(float(avg_conf), 3)
                        })
                        seen_spans.add((s, e, lab))
                    current_ent, current_conf = None, []
            else:
                ent_type = label_str.split("-", 1)[-1]
                if label_str.startswith("B-") or current_ent is None or current_ent[2] != ent_type:
                    current_ent = (start, end, ent_type)
                    current_conf = [confs[j]]
                else:
                    current_ent = (current_ent[0], end, ent_type)
                    current_conf.append(confs[j])
        if current_ent:
            s, e, lab = current_ent
            avg_conf = sum(current_conf) / len(current_conf)
            all_entities.append({
                "label": lab,
                "text": text[s:e],
                "score": round(float(avg_conf), 3)
            })
    return all_entities

# Gradio Interface
demo = gr.Interface(
    fn=predict_entities_with_scores,
    inputs=gr.Textbox(label="Enter text", lines=8, placeholder="Paste any website text or address here..."),
    outputs="json",
    title="🏠 Address Entity Extractor",
    description="Fine-tuned ALBERT model for Named Entity Recognition (Address Extraction)"
)

demo.launch()

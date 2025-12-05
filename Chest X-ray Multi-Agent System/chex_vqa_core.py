# chex_vqa_core.py
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "StanfordAIMI/CheXagent-2-3b"
DTYPE = torch.float32  # 你本地 16GB 显存够用

_tokenizer = None
_model = None

def load_model():
    global _tokenizer, _model
    if _model is not None:
        return _tokenizer, _model

    print("[VQA] Loading CheXagent...")
    _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    _model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        device_map="auto",
        torch_dtype=DTYPE,
        trust_remote_code=True,
    ).eval()
    print("[VQA] Model loaded.")
    return _tokenizer, _model


def answer_vqa(image_path: str, question: str) -> str:
    """
    输入：image_path (本地 CXR 路径)，question（自然语言问题）
    输出：模型生成的答案字符串
    """
    tokenizer, model = load_model()

    prompt = (
        "You are an expert chest radiologist. "
        "Answer the following question about the chest X-ray briefly and factually.\n"
        f"Question: {question.strip()}"
    )

    # 注意：CheXagent 的 tokenizer 期待 {'image': <路径字符串>}
    query = tokenizer.from_list_format([{"image": image_path}, {"text": prompt}])

    messages = [
        {"from": "system", "value": "You are a helpful assistant."},
        {"from": "human", "value": query},
    ]
    input_ids = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(model.device)

    with torch.inference_mode():
        out = model.generate(
            input_ids,
            do_sample=False,
            num_beams=1,
            max_new_tokens=128,
            use_cache=True,
        )[0]

    ans = tokenizer.decode(out[input_ids.size(1):-1]).strip()
    return ans

# 🇰🇼 Kuwaiti Arabic LLM Fine-Tuning (LLaMA-2 + LoRA)

A deep learning project that fine-tunes the LLaMA-2 7B language model on Kuwaiti dialect Arabic text using LoRA (Low-Rank Adaptation) and 8-bit quantization for efficient training.

---

##  Dataset

- **File:** `kuwaiti_data.jsonl`
- **Format:** JSON lines, each containing a `text` field
- **Content:** Kuwaiti Arabic dialect sentences and expressions
- **Size:** 449 samples
- **Example entries:**
  - شلونك اليوم؟
  - وينك ما تبين؟
  - باجر عندنا طلعة؟

---

##  Project Pipeline

1. **Load Dataset** — read JSONL file and convert to Hugging Face Dataset
2. **Train/Test Split** — 90% training, 10% testing
3. **Tokenization** — tokenize with max length 128, labels = input_ids
4. **Load Base Model** — LLaMA-2 7B in 8-bit quantization
5. **Apply LoRA** — attach low-rank adapters for efficient fine-tuning
6. **Training** — 3 epochs with evaluation per epoch
7. **Save Model** — save fine-tuned model and tokenizer
8. **Inference** — generate Kuwaiti Arabic text from a prompt

---

##  Model & Technique

| Component | Details |
|-----------|---------|
| **Base Model** | LLaMA-2 7B (`NousResearch/Llama-2-7b-hf`) |
| **Fine-tuning Method** | LoRA (PEFT) |
| **Quantization** | 8-bit (`bitsandbytes`) |
| **LoRA Rank** | r=8, alpha=32, dropout=0.1 |
| **Task** | Causal Language Modeling |

---

##  Training Details

- **Epochs:** 3
- **Batch size:** 4 (train & eval)
- **Gradient accumulation steps:** 2
- **Learning rate:** 2e-4
- **Weight decay:** 0.01
- **Precision:** FP16
- **Max sequence length:** 128

---

##  How to Run

1. Open the notebook in **Google Colab** (GPU required)
2. Install dependencies:
```python
!pip install transformers datasets accelerate peft bitsandbytes trl
```
3. Login to Hugging Face:
```python
from huggingface_hub import login
login("YOUR_HF_TOKEN")
```
4. Upload `kuwaiti_data.jsonl` to `/content/`
5. Run all cells in order

---

##  Requirements

- Python 3.x
- transformers
- datasets
- peft
- bitsandbytes
- accelerate
- trl
- Google Colab with GPU (recommended)

---

##  Repository Structure

```
├── Untitled33.ipynb        # Main fine-tuning notebook
├── kuwaiti_data.jsonl      # Kuwaiti Arabic dialect dataset
└── README.md
```

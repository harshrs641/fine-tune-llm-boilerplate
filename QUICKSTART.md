# Quick Start Guide

Get your model fine-tuning running in 5 minutes!

## Prerequisites

- Python 3.10+
- NVIDIA GPU with 8GB+ VRAM
- CUDA 11.8 or higher

## Step 1: Prepare Your Dataset

Create a `data.json` file:

```json
[
  {
    "input": "What is machine learning?",
    "output": "Machine learning is a subset of AI that enables systems to learn from data."
  },
  {
    "input": "Explain neural networks",
    "output": "Neural networks are computational models inspired by biological neurons."
  }
]
```

## Step 2: Open the Notebook

Open `Fine Tuning.ipynb` in Google Collab.

## Step 3: Configure Settings

In the **Configuration** cell, update:

```python
DATASET_PATH = "data.json"           # Your dataset file
NUM_TRAIN_EPOCHS = 3                 # How many epochs to train
LEARNING_RATE = 2e-4                 # Learning rate
```

## Step 4: Run All Cells

Execute cells in order from top to bottom. The notebook will:

1. ✅ Load your dataset
2. ✅ Install dependencies  
3. ✅ Check GPU
4. ✅ Download base model
5. ✅ Prepare training data
6. ✅ Train with LoRA
7. ✅ Test the model
8. ✅ Export to GGUF

## Step 5: Use Your Model

### Local Inference (Python)

```python
# Use in a new notebook cell
FastLanguageModel.for_inference(model)

messages = [{"role": "user", "content": "Your prompt"}]
inputs = tokenizer.apply_chat_template(messages, tokenize=True, return_tensors="pt").to("cuda")
outputs = model.generate(input_ids=inputs, max_new_tokens=256)
response = tokenizer.batch_decode(outputs)[0]
print(response)
```

### With Ollama

```bash
# Create Ollama model
ollama create my-model -f Modelfile

# Run it
ollama run my-model "Your prompt"
```

## Common Issues

| Issue | Solution |
|-------|----------|
| Out of Memory | Reduce `PER_DEVICE_BATCH_SIZE` to 1 |
| GPU Not Found | Check CUDA installation: `nvidia-smi` |
| Slow Training | Enable GPU in Jupyter: Runtime → Change Runtime Type → GPU |
| Download Fails | Available in Colab only - download from files manually |

## Next Steps

- 📖 Read [README.md](README.md) for detailed documentation
- ⚙️ Check [config_template.py](config_template.py) for all available options
- 🎯 Try different models in `MODEL_NAME`
- 📊 Monitor training with TensorBoard (coming soon)

## Performance Tips

✨ **Faster Training**
- Reduce `MAX_SEQ_LENGTH` to 512-1024
- Increase `PER_DEVICE_BATCH_SIZE` if GPU allows
- Use fewer `NUM_TRAIN_EPOCHS`

📉 **Better Model Quality**
- Increase training data size
- Tune `LORA_RANK` to 128+ (if GPU memory allows)
- Lower `LEARNING_RATE` slightly: 1e-4

💾 **Smaller Models**
- Use higher `QUANTIZATION_METHOD`: q5_k_m instead of q4_k_m
- Or use `f16` for precision

## Support

For issues, check:
1. [Unsloth GitHub](https://github.com/unslothai/unsloth)
2. GPU memory: `nvidia-smi`
3. Dependencies: `pip list | grep -E "torch|unsloth|peft"`

---

**Happy Fine-Tuning! 🚀**

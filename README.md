# LLM Fine-Tuning Boilerplate

A complete boilerplate for fine-tuning language models using Unsloth, LoRA, and HuggingFace Transformers.

## Overview

This boilerplate provides:
- **4-bit Quantized Loading**: Efficient memory usage for large models
- **LoRA Fine-tuning**: Fast parameter-efficient fine-tuning
- **GGUF Export**: Convert models for local inference
- **Ollama Integration**: Ready-to-use Modelfile for serving

## Quick Start

### 1. Prepare Your Dataset

Create a JSON file with `input` and `output` fields:

```json
[
  {
    "input": "Your prompt or instruction",
    "output": "Expected output or response"
  },
  {
    "input": "Another example",
    "output": {"structured": "or plain text", "output": "formats supported"}
  }
]
```

### 2. Update Configuration

Edit the **Configuration** cell in the notebook to customize:

```python
MODEL_NAME = "unsloth/Phi-3-mini-4k-instruct-bnb-4bit"
DATASET_PATH = "your_dataset.json"
NUM_TRAIN_EPOCHS = 3
LEARNING_RATE = 2e-4
LORA_RANK = 64
# ... more settings
```

### 3. Run the Notebook

Execute cells sequentially:
1. **Configuration** - Set parameters
2. **Load Dataset** - Verify data
3. **Install Dependencies** - Setup environment
4. **Verify GPU** - Check hardware
5. **Load Model** - Download base model
6. **Prepare Dataset** - Format training data
7. **Setup LoRA** - Configure adapters
8. **Configure Trainer** - Set training parameters
9. **Fine-tune** - Train the model
10. **Test Model** - Verify results
11. **Export to GGUF** - Create deployment artifact
12. **Download** - Get files (Colab only)

## File Descriptions

### Fine Tuning.ipynb
Complete notebook with all training steps, organized with markdown documentation.

### Modelfile
Ollama configuration for serving the fine-tuned GGUF model locally.

### Requirements

- NVIDIA GPU (for acceleration)
- CUDA 11.8+ (recommended)
- Python 3.10+

## Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `MODEL_NAME` | unsloth/Phi-3-mini-4k-instruct-bnb-4bit | Base model to fine-tune |
| `MAX_SEQ_LENGTH` | 2048 | Maximum input sequence length |
| `NUM_TRAIN_EPOCHS` | 3 | Training epochs |
| `LEARNING_RATE` | 2e-4 | Learning rate (default good for LoRA) |
| `LORA_RANK` | 64 | LoRA rank (higher = more capacity) |
| `PER_DEVICE_BATCH_SIZE` | 2 | Batch size per GPU |
| `GRADIENT_ACCUMULATION_STEPS` | 4 | Effective batch size multiplier |
| `QUANTIZATION_METHOD` | q4_k_m | GGUF quantization level |

## LoRA Configuration

The boilerplate uses LoRA with these defaults:
- **Rank (r)**: 64 - Balance between model capacity and speed
- **Alpha**: 128 - Scaling factor (usually 2x rank)
- **Dropout**: 0.0 - No dropout (optimized)
- **Target Modules**: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj

## Using with Ollama

After exporting to GGUF:

1. **Copy Modelfile and GGUF**:
```bash
cp Modelfile ~/.ollama/models/blobs/
cp gguf_model/unsloth.Q4_K_M.gguf ~/.ollama/models/blobs/
```

2. **Create Model**:
```bash
ollama create my-finetuned-model -f Modelfile
```

3. **Run Model**:
```bash
ollama run my-finetuned-model "Your prompt here"
```

## Customization Tips

### Different Model
Change `MODEL_NAME` to other Unsloth-supported models:
- `unsloth/Mistral-7B-instruct-v0.2-bnb-4bit`
- `unsloth/Qwen2-7B-instruct-bnb-4bit`
- `unsloth/Llama-2-7b-chat-bnb-4bit`

### Prompt Format
Modify the `format_prompt()` function to match your data structure:
```python
def format_prompt(example):
    # Customize based on your data
    return f"..."
```

### Training Parameters
For larger models, consider:
- Lower batch size: 1-2 for 80GB VRAM
- Gradient accumulation: 8-16 for larger effective batch
- Lower learning rate: 1e-4 for larger models

### Quantization Levels
GGUF quantization options (quality:size tradeoff):
- `q4_0`: Fastest, smallest (~4-bit)
- `q4_k_m`: Balanced (~4-bit, recommended)
- `q5_k_m`: Higher quality (~5-bit)
- `f16`: Full precision (large files)

## Output Structure

After training, you'll have:
```
outputs/
├── checkpoint-N/          # Training checkpoints
├── pytorch_model.bin      # Full model weights
└── ...

gguf_model/
└── unsloth.Q4_K_M.gguf   # Quantized model for inference
```

## Troubleshooting

**Out of Memory**
- Reduce `PER_DEVICE_BATCH_SIZE`
- Increase `GRADIENT_ACCUMULATION_STEPS`
- Use lower `LORA_RANK`

**Slow Training**
- Verify GPU usage: `nvidia-smi`
- Increase batch size if memory allows
- Reduce logging frequency

**GGUF Export Fails**
- Ensure sufficient disk space
- Verify model is in correct format
- Check CUDA version compatibility

## References

- [Unsloth Documentation](https://github.com/unslothai/unsloth)
- [LoRA Paper](https://arxiv.org/abs/2106.09685)
- [GGUF Format](https://github.com/ggerganov/ggml)
- [Ollama](https://ollama.ai)

## License

This boilerplate is provided as-is for educational and commercial use.

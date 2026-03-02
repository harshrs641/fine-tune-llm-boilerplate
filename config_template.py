# ============================================================================
# FINE-TUNING CONFIGURATION TEMPLATE
# Copy this file and modify values for your fine-tuning job
# ============================================================================

# Model Configuration
MODEL_NAME = "unsloth/Phi-3-mini-4k-instruct-bnb-4bit"  # Base model to fine-tune
MAX_SEQ_LENGTH = 2048                                   # Maximum input sequence length
LOAD_IN_4BIT = True                                     # Use 4-bit quantization

# Dataset Configuration
DATASET_PATH = "json_extraction_dataset_500.json"       # Path to training dataset (JSON format)
OUTPUT_DIR = "outputs"                                  # Directory to save training checkpoints
GGUF_OUTPUT_DIR = "gguf_model"                         # Directory for GGUF export

# Training Configuration
PER_DEVICE_BATCH_SIZE = 2                               # Batch size per GPU
GRADIENT_ACCUMULATION_STEPS = 4                         # Gradient accumulation (effective_batch = batch * accum)
NUM_TRAIN_EPOCHS = 3                                    # Number of training epochs
LEARNING_RATE = 2e-4                                    # Learning rate (2e-4 is standard for LoRA)
WARMUP_STEPS = 10                                       # Number of warmup steps
LOGGING_STEPS = 25                                      # Log metrics every N steps
SAVE_STRATEGY = "epoch"                                 # Save checkpoint strategy: "epoch", "steps", "no"
SAVE_TOTAL_LIMIT = 2                                    # Keep only N best checkpoints

# LoRA Configuration (Low-Rank Adaptation for efficient fine-tuning)
LORA_RANK = 64                                          # LoRA rank (higher = more capacity, more memory)
LORA_ALPHA = 128                                        # LoRA alpha scaling factor (typically 2x rank)
LORA_DROPOUT = 0.0                                      # LoRA dropout (0 is optimized)
TARGET_MODULES = [                                      # Which model layers to apply LoRA to
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]

# Model Output Configuration
QUANTIZATION_METHOD = "q4_k_m"                          # GGUF quantization: q4_0, q4_k_m, q5_k_m, f16

# ============================================================================
# QUICK REFERENCE - COMMON CONFIGURATIONS
# ============================================================================

# ---- Small GPU (8GB VRAM, e.g., RTX 3070) ----
# PER_DEVICE_BATCH_SIZE = 1
# GRADIENT_ACCUMULATION_STEPS = 4
# LORA_RANK = 32
# LEARNING_RATE = 2e-4

# ---- Medium GPU (16GB VRAM, e.g., RTX 4090) ----
# PER_DEVICE_BATCH_SIZE = 2
# GRADIENT_ACCUMULATION_STEPS = 4
# LORA_RANK = 64
# LEARNING_RATE = 2e-4

# ---- Large GPU (24GB+ VRAM, e.g., A100) ----
# PER_DEVICE_BATCH_SIZE = 4
# GRADIENT_ACCUMULATION_STEPS = 2
# LORA_RANK = 128
# LEARNING_RATE = 5e-4

# ---- Large Models (70B+) ----
# PER_DEVICE_BATCH_SIZE = 1
# GRADIENT_ACCUMULATION_STEPS = 8
# LORA_RANK = 32
# LEARNING_RATE = 1e-4

# ============================================================================
# ALTERNATIVE MODELS
# ============================================================================
# MODEL_NAME = "unsloth/Mistral-7B-instruct-v0.2-bnb-4bit"
# MODEL_NAME = "unsloth/Qwen2-7B-instruct-bnb-4bit"
# MODEL_NAME = "unsloth/Llama-2-7b-chat-bnb-4bit"
# MODEL_NAME = "unsloth/Llama-2-70b-chat-bnb-4bit"
# MODEL_NAME = "unsloth/Meta-Llama-3-8B-Instruct-bnb-4bit"

# ============================================================================
# DATASET FORMAT REFERENCE
# ============================================================================
# Your dataset JSON should be an array of objects with 'input' and 'output':
#
# [
#   {
#     "input": "User question or instruction",
#     "output": "Expected answer or response"
#   },
#   {
#     "input": "Extract product info from: <html>...",
#     "output": {
#       "name": "Product Name",
#       "price": "$299",
#       "category": "Electronics"
#     }
#   }
# ]
#
# Output can be plain text or JSON objects - the boilerplate handles both!

import torch
from transformers import AutoModelForVision2Seq, AutoTokenizer
from PIL import Image
import os # Added for file path check

# 1. Configuration
MODEL_DIR = "/workspace/models/Qwen3-VL-30B-Instruct"
# NOTE: The test image path is confirmed to be: /workspace/test_image.jpg (from previous steps)
IMAGE_PATH = "/workspace/models/Qwen3-VL-30B-Instruct/testimages/test_image.jpg" 
# Ensure the test image is present for a clean run (assuming dog_and_girl.jpeg was downloaded to /workspace)
if not os.path.exists(IMAGE_PATH):
    print(f"!!! CRITICAL ERROR: Image not found at {IMAGE_PATH} !!!")
    exit()

# List of VLN-critical prompts to test
PROMPTS = [
    # 1. Spatial Relationship and Action (VLN Crucial Test)
    "Describe the spatial relationship between the woman and the dog in a way that suggests the action they are performing.",
    # 2. Object Counting and Detailed Description
    "Count the number of items visible on the dog, including its harness. Describe the pattern on the harness.",
    # 3. Scene Context and Environment (Less restrictive for better output)
    "What is the most likely setting (environment) for this scene, and what time of day is it, based on the light? Respond in a short paragraph."
    # 4. CONTRASTIVE/EXCLUSIONARY PROMPT (Forces model to reject the street idea)
    "First, describe the ground material in the foreground. Second, describe the large blue/white mass in the background. Third, conclude the setting based on these two facts. Answer sequentially.",
    # 5. CONTRASTIVE/EXCLUSIONARY PROMPT (Forces model to reject the street idea)
    "Identify the dominant texture covering the ground. Is this environment an urban street or a natural beach? Justify your choice by referencing the ground texture and the horizon."
]

# 2. Check for GPU (Ensure your 4090 is recognized)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"--- Running on: {device} ---")
if device.type == 'cuda':
    print(f"GPU Name: {torch.cuda.get_device_name(0)}")
    print(f"VRAM Used: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
else:
    print("WARNING: CUDA is not available. Check Docker/Driver setup.")

# --- Model Loading is moved outside the loop for efficiency ---
try:
    print(f"\n--- Loading Model from {MODEL_DIR} (4-bit Quantization) ---")
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    
    model = AutoModelForVision2Seq.from_pretrained(
        MODEL_DIR,
        device_map="auto",
        trust_remote_code=True,
        quantization_config={
            "load_in_4bit": True,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_compute_dtype": torch.bfloat16
        }
    ).eval()
    
    print(f"Model loaded successfully. VRAM Used: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")

except Exception as e:
    print(f"\n!!! ERROR DURING MODEL LOADING !!!\n{e}")
    exit()

# --- Main Test Loop Function ---

def run_qwen_test(prompt):
    print(f"\n=======================================================")
    print(f"--- Running Test: {prompt[:50]}... ---")

    # 4. Prepare Input
    messages = [
        {
            "role": "user",
            "content": [
                {"image": IMAGE_PATH},
                {"text": prompt}
            ]
        }
    ]

    # 5. Generate Response using tokenizer.apply_chat_template and .generate()
    with torch.no_grad():
        text_input = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        inputs = tokenizer(text_input, return_tensors='pt').to(device)

        # Generate the response
        outputs = model.generate(
            **inputs,
            max_new_tokens=100, # Use 100 tokens for detailed answers
            do_sample=False,
            # Suppress specific invalid flag warnings here
            num_beams=1 
        )

        # Decode the generated tokens
        generated_tokens = outputs[0][inputs.input_ids.shape[1]:]
        response = tokenizer.decode(generated_tokens, skip_special_tokens=True)

    # 6. Print Results
    response = response.strip()
    print(f"Prompt: {prompt}")
    print(f"Response:\n{response}")
    print(f"=======================================================")

# --- Run All Tests ---
for p in PROMPTS:
    run_qwen_test(p)

print(f"\n--- ALL VLN TESTS COMPLETE ---")
print(f"Final VRAM Used: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
"""
CALM Web UI - Interactive Demo

Demonstrates CALM (Continuous Autoregressive Language Models):
1. Autoencoder: Compress and reconstruct text
2. Text Generation: Generate text K tokens at a time

Usage:
    python webui.py
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import gradio as gr
from transformers import AutoTokenizer
from models.configuration_autoencoder import AutoencoderConfig
from models.modeling_autoencoder import Autoencoder
from models.configuration_calm import CALMConfig
from models.modeling_energy import EnergyTransformer

# Paths
BASE_PATH = Path(__file__).parent.parent
TOKENIZER_PATH = BASE_PATH / "llama3_tokenizer"
AE_CHECKPOINT = BASE_PATH / "checkpoints" / "autoencoder"
CALM_CHECKPOINT = BASE_PATH / "checkpoints" / "calm-m"

# Global models (loaded once)
device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = None
ae_model = None
calm_model = None


def load_tokenizer():
    global tokenizer
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER_PATH))
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_autoencoder():
    global ae_model
    if ae_model is None:
        config = AutoencoderConfig.from_pretrained(str(AE_CHECKPOINT))
        ae_model = Autoencoder.from_pretrained(str(AE_CHECKPOINT), config=config)

        # Fix shared weights
        if hasattr(ae_model.decoder, 'lm_head_weight'):
            ae_model.encoder.embed_tokens.weight = torch.nn.Parameter(
                ae_model.decoder.lm_head_weight.clone()
            )
            ae_model.decoder.lm_head_weight = ae_model.encoder.embed_tokens.weight

        ae_model = ae_model.to(device)
        ae_model.eval()
    return ae_model


def load_calm():
    global calm_model
    if calm_model is None:
        config = CALMConfig.from_pretrained(str(CALM_CHECKPOINT))
        config.ae_path = str(AE_CHECKPOINT)

        calm_model = EnergyTransformer.from_pretrained(
            str(CALM_CHECKPOINT),
            config=config,
            ignore_mismatched_sizes=True
        )

        # Fix shared weights for autoencoder
        if hasattr(calm_model.ae_model.decoder, 'lm_head_weight'):
            calm_model.ae_model.encoder.embed_tokens.weight = torch.nn.Parameter(
                calm_model.ae_model.decoder.lm_head_weight.clone()
            )
            calm_model.ae_model.decoder.lm_head_weight = calm_model.ae_model.encoder.embed_tokens.weight

        calm_model = calm_model.to(device)
        calm_model.eval()
    return calm_model


# ============================================================
# Autoencoder Demo Functions
# ============================================================

def compress_reconstruct(text: str) -> tuple:
    """Compress text to latent vectors and reconstruct."""
    if not text.strip():
        return "Please enter some text.", "", "", ""

    tok = load_tokenizer()
    model = load_autoencoder()
    patch_size = model.patch_size

    # Tokenize
    tokens = tok.encode(text, add_special_tokens=False)
    original_len = len(tokens)

    # Pad to multiple of patch_size
    if len(tokens) % patch_size != 0:
        padding_len = patch_size - (len(tokens) % patch_size)
        tokens = tokens + [tok.pad_token_id or 0] * padding_len

    input_ids = torch.tensor([tokens], device=device)
    num_patches = len(tokens) // patch_size

    # Encode
    with torch.no_grad():
        latent_states = model.encoder(input_ids=input_ids)
        mean, _ = torch.chunk(latent_states, 2, dim=-1)

        # Decode
        logits = model.decoder(latent_states=mean)
        reconstructed_ids = torch.argmax(logits, dim=-1)

    # Compare
    original_tokens = input_ids[0, :original_len].tolist()
    reconstructed_tokens = reconstructed_ids[0, :original_len].tolist()
    reconstructed_text = tok.decode(reconstructed_tokens)

    matches = sum(1 for o, r in zip(original_tokens, reconstructed_tokens) if o == r)
    accuracy = matches / len(original_tokens) * 100

    # Stats
    stats = f"""**Compression Statistics:**
- Original tokens: {original_len}
- Latent vectors: {num_patches}
- Compression ratio: {patch_size}x (K={patch_size})
- Reconstruction accuracy: {accuracy:.1f}%
"""

    # Token comparison
    comparison = "| Position | Original | Reconstructed | Match |\n|----------|----------|---------------|-------|\n"
    for i, (o, r) in enumerate(zip(original_tokens, reconstructed_tokens)):
        o_text = tok.decode([o]).replace("|", "\\|")
        r_text = tok.decode([r]).replace("|", "\\|")
        match = "OK" if o == r else "XX"
        comparison += f"| {i} | `{o_text}` | `{r_text}` | {match} |\n"

    # Latent info
    latent_info = f"""**Latent Vector Info:**
- Shape: {mean.shape}
- Mean: {mean.mean().item():.4f}
- Std: {mean.std().item():.4f}
- Min: {mean.min().item():.4f}
- Max: {mean.max().item():.4f}
"""

    return reconstructed_text, stats, comparison, latent_info


# ============================================================
# Text Generation Demo Functions
# ============================================================

def generate_text(prompt: str, max_tokens: int, temperature: float) -> tuple:
    """Generate text using CALM."""
    if not prompt.strip():
        return "Please enter a prompt.", ""

    tok = load_tokenizer()
    model = load_calm()
    patch_size = model.patch_size

    input_ids = tok.encode(prompt, return_tensors="pt").to(device)
    prompt_len = input_ids.shape[1]

    # Validate temperature
    valid_temps = [1.0, 0.5, 0.333, 0.25, 0.2]
    if temperature not in valid_temps:
        temperature = min(valid_temps, key=lambda x: abs(x - temperature))

    import time
    start_time = time.time()

    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            max_length=prompt_len + max_tokens,
            temperature=temperature
        )

    elapsed = time.time() - start_time

    # Decode
    generated_ids = output_ids[0].tolist()
    if tok.pad_token_id in generated_ids:
        pad_idx = generated_ids.index(tok.pad_token_id)
        generated_ids = generated_ids[:pad_idx]

    generated_text = tok.decode(generated_ids, skip_special_tokens=True)
    gen_token_count = len(generated_ids) - prompt_len
    num_steps = (gen_token_count + patch_size - 1) // patch_size

    stats = f"""**Generation Statistics:**
- Prompt tokens: {prompt_len}
- Generated tokens: {gen_token_count}
- Generation steps: {num_steps} (K={patch_size})
- Time: {elapsed:.2f}s
- Speed: {gen_token_count/elapsed:.1f} tokens/sec
- Theoretical speedup: {gen_token_count/num_steps:.1f}x vs token-by-token
"""

    return generated_text, stats


# ============================================================
# Gradio Interface
# ============================================================

def create_interface():
    with gr.Blocks(title="CALM Demo") as demo:
        gr.Markdown("""
# CALM: Continuous Autoregressive Language Models

Interactive demo of [CALM](https://arxiv.org/abs/2510.27688) from Tsinghua & Tencent.

**Key Innovation:** Instead of predicting one token at a time, CALM predicts **K tokens** (as a continuous vector) per step, achieving up to **K times** fewer forward passes.
""")

        with gr.Tabs():
            # Tab 1: Autoencoder
            with gr.TabItem("Autoencoder Demo"):
                gr.Markdown("""
### Compression & Reconstruction
Enter text to see how CALM's autoencoder compresses K tokens into a single continuous vector and reconstructs them.
""")
                with gr.Row():
                    with gr.Column():
                        ae_input = gr.Textbox(
                            label="Input Text",
                            placeholder="Enter text to compress...",
                            lines=3,
                            value="The quick brown fox jumps over the lazy dog."
                        )
                        ae_button = gr.Button("Compress & Reconstruct", variant="primary")

                    with gr.Column():
                        ae_output = gr.Textbox(label="Reconstructed Text", lines=3)

                with gr.Row():
                    ae_stats = gr.Markdown(label="Statistics")
                    ae_latent = gr.Markdown(label="Latent Info")

                ae_comparison = gr.Markdown(label="Token Comparison")

                ae_button.click(
                    compress_reconstruct,
                    inputs=[ae_input],
                    outputs=[ae_output, ae_stats, ae_comparison, ae_latent]
                )

                gr.Examples(
                    examples=[
                        ["Hello, world!"],
                        ["The quick brown fox jumps over the lazy dog."],
                        ["Artificial intelligence is transforming the world."],
                        ["CALM compresses K tokens into one continuous vector."],
                    ],
                    inputs=[ae_input]
                )

            # Tab 2: Text Generation
            with gr.TabItem("Text Generation"):
                gr.Markdown("""
### Generate Text with CALM
CALM generates K tokens per step instead of 1, dramatically reducing the number of forward passes.

**Note:** CALM-M is a small model (371M params), so text quality is limited. The focus is on demonstrating the efficiency of K-token generation.
""")
                with gr.Row():
                    with gr.Column():
                        gen_prompt = gr.Textbox(
                            label="Prompt",
                            placeholder="Enter a prompt...",
                            lines=2,
                            value="The future of artificial intelligence is"
                        )
                        with gr.Row():
                            gen_max_tokens = gr.Slider(
                                minimum=16, maximum=200, value=64, step=4,
                                label="Max Tokens"
                            )
                            gen_temp = gr.Dropdown(
                                choices=[1.0, 0.5, 0.333, 0.25, 0.2],
                                value=0.5,
                                label="Temperature"
                            )
                        gen_button = gr.Button("Generate", variant="primary")

                    with gr.Column():
                        gen_output = gr.Textbox(label="Generated Text", lines=8)
                        gen_stats = gr.Markdown(label="Statistics")

                gen_button.click(
                    generate_text,
                    inputs=[gen_prompt, gen_max_tokens, gen_temp],
                    outputs=[gen_output, gen_stats]
                )

                gr.Examples(
                    examples=[
                        ["The future of artificial intelligence is", 64, 0.5],
                        ["Once upon a time", 80, 0.5],
                        ["In a world where robots and humans coexist,", 64, 0.5],
                    ],
                    inputs=[gen_prompt, gen_max_tokens, gen_temp]
                )

            # Tab 3: About
            with gr.TabItem("About CALM"):
                gr.Markdown("""
## How CALM Works

### The Problem
Standard LLMs generate text **one token at a time**. For a 100-token response, this requires 100 forward passes through the model.

### CALM's Solution
1. **Autoencoder**: Learns to compress K tokens into a single continuous vector (with 99.9% reconstruction accuracy)
2. **Continuous LM**: Predicts the next continuous vector (representing K tokens) instead of the next discrete token
3. **Result**: K times fewer forward passes for the same output length

### Architecture
```
Standard LLM:  [token] -> Model -> [next token] -> Model -> [next token] -> ...
CALM:          [K tokens] -> Model -> [next K tokens] -> Model -> ...
```

### Key Components
- **Patch Size (K)**: Number of tokens compressed into one vector (default: 4)
- **Latent Size**: Dimension of the continuous vector (128)
- **Energy-Based Training**: Likelihood-free training for continuous prediction
- **Temperature Sampling**: Controlled generation in continuous space

### References
- [Paper: arXiv:2510.27688](https://arxiv.org/abs/2510.27688)
- [GitHub: shaochenze/calm](https://github.com/shaochenze/calm)
- [Blog Post](https://shaochenze.github.io/blog/2025/CALM/)
""")

        gr.Markdown(f"""
---
**Device:** {device} | **Models:** CALM-Autoencoder (75M), CALM-M (371M) | **Patch Size (K):** 4
""")

    return demo


if __name__ == "__main__":
    print(f"Using device: {device}")
    print("Loading models (this may take a moment)...")

    # Pre-load models
    load_tokenizer()
    print("Tokenizer loaded.")
    load_autoencoder()
    print("Autoencoder loaded.")
    load_calm()
    print("CALM model loaded.")

    print("\nStarting Web UI...")
    demo = create_interface()
    demo.launch(share=False, server_name="0.0.0.0", server_port=7860, theme=gr.themes.Soft())

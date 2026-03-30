"""
CALM PoC Demo 2: Text Generation

This script demonstrates text generation with CALM:
- Generates K tokens per step (vs 1 token in standard LLMs)
- Uses temperature sampling in continuous space
- Compares generation efficiency

Usage:
    cd CALM/poc
    python poc_generation.py
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import time
import torch
from transformers import AutoTokenizer
from models.configuration_calm import CALMConfig
from models.modeling_energy import EnergyTransformer

# Paths
TOKENIZER_PATH = Path(__file__).parent.parent / "llama3_tokenizer"


def load_calm_model(
    model_name: str = None,
    ae_name: str = None,
    device: str = "cuda"
):
    """Load the pretrained CALM model from local checkpoints."""
    # Use local checkpoints by default
    if model_name is None:
        model_name = str(Path(__file__).parent.parent / "checkpoints" / "calm-m")
    if ae_name is None:
        ae_name = str(Path(__file__).parent.parent / "checkpoints" / "autoencoder")

    print(f"Loading CALM model from {model_name}...")
    print(f"Loading Autoencoder from {ae_name}...")

    config = CALMConfig.from_pretrained(model_name)
    config.ae_path = ae_name

    model = EnergyTransformer.from_pretrained(
        model_name,
        config=config,
        ignore_mismatched_sizes=True
    )

    # Fix: manually tie embed_tokens with lm_head_weight for autoencoder
    if hasattr(model.ae_model.decoder, 'lm_head_weight'):
        model.ae_model.encoder.embed_tokens.weight = torch.nn.Parameter(
            model.ae_model.decoder.lm_head_weight.clone()
        )
        model.ae_model.decoder.lm_head_weight = model.ae_model.encoder.embed_tokens.weight

    model = model.to(device)
    model.eval()

    print(f"  - Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  - Patch size (K): {config.patch_size}")
    print(f"  - Hidden size: {config.hidden_size}")
    print(f"  - Num layers: {config.num_hidden_layers}")

    return model, config


def load_tokenizer(tokenizer_path: str = None):
    """Load the tokenizer."""
    if tokenizer_path is None:
        tokenizer_path = str(TOKENIZER_PATH)
    print(f"Loading tokenizer from {tokenizer_path}...")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def generate_text(
    model: EnergyTransformer,
    tokenizer: AutoTokenizer,
    prompt: str,
    max_length: int = 128,
    temperature: float = 0.5,
    device: str = "cuda"
):
    """
    Generate text using CALM.

    Returns:
        dict with generated text and timing info
    """
    patch_size = model.patch_size

    # Tokenize prompt
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    prompt_len = input_ids.shape[1]

    print(f"\n{'='*60}")
    print(f"Prompt: \"{prompt}\"")
    print(f"  - Prompt tokens: {prompt_len}")
    print(f"  - Max length: {max_length}")
    print(f"  - Temperature: {temperature}")
    print(f"  - Tokens per step: {patch_size}")

    # Generate
    start_time = time.time()

    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            max_length=max_length,
            temperature=temperature
        )

    elapsed_time = time.time() - start_time

    # Decode output
    generated_ids = output_ids[0].tolist()
    # Remove padding
    if tokenizer.pad_token_id in generated_ids:
        pad_idx = generated_ids.index(tokenizer.pad_token_id)
        generated_ids = generated_ids[:pad_idx]

    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    generated_len = len(generated_ids) - prompt_len

    # Calculate stats
    num_steps = (generated_len + patch_size - 1) // patch_size
    tokens_per_second = generated_len / elapsed_time if elapsed_time > 0 else 0

    print(f"\n[Generation Results]")
    print(f"  - Generated tokens: {generated_len}")
    print(f"  - Generation steps: {num_steps} (K={patch_size})")
    print(f"  - Time: {elapsed_time:.2f}s")
    print(f"  - Speed: {tokens_per_second:.1f} tokens/sec")
    print(f"\n[Generated Text]")
    print(f"{generated_text}")

    return {
        "prompt": prompt,
        "generated_text": generated_text,
        "prompt_tokens": prompt_len,
        "generated_tokens": generated_len,
        "generation_steps": num_steps,
        "time": elapsed_time,
        "tokens_per_second": tokens_per_second,
        "patch_size": patch_size
    }


def compare_efficiency(results_list: list):
    """Compare CALM efficiency vs hypothetical token-by-token generation."""
    print(f"\n{'='*60}")
    print("[Efficiency Comparison: CALM vs Token-by-Token]")
    print("="*60)

    for i, result in enumerate(results_list):
        K = result["patch_size"]
        gen_tokens = result["generated_tokens"]
        calm_steps = result["generation_steps"]
        standard_steps = gen_tokens  # Token-by-token would need this many steps

        speedup = standard_steps / calm_steps if calm_steps > 0 else 0

        print(f"\nPrompt {i+1}: \"{result['prompt'][:40]}...\"")
        print(f"  - Generated: {gen_tokens} tokens")
        print(f"  - CALM steps (K={K}): {calm_steps}")
        print(f"  - Standard LLM steps: {standard_steps}")
        print(f"  - Theoretical speedup: {speedup:.1f}x")


def demo_temperature_effect(
    model: EnergyTransformer,
    tokenizer: AutoTokenizer,
    prompt: str,
    device: str = "cuda"
):
    """Demonstrate the effect of temperature on generation."""
    print(f"\n{'='*60}")
    print("[Temperature Sampling Demo]")
    print("="*60)
    print(f"Prompt: \"{prompt}\"")

    temperatures = [1.0, 0.5, 0.25]

    for temp in temperatures:
        print(f"\n--- Temperature = {temp} ---")
        try:
            with torch.no_grad():
                input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
                output_ids = model.generate(
                    input_ids,
                    max_length=64,
                    temperature=temp
                )
                generated_ids = output_ids[0].tolist()
                if tokenizer.pad_token_id in generated_ids:
                    pad_idx = generated_ids.index(tokenizer.pad_token_id)
                    generated_ids = generated_ids[:pad_idx]
                text = tokenizer.decode(generated_ids, skip_special_tokens=True)
                print(f"{text}")
        except Exception as e:
            print(f"Error with temperature {temp}: {e}")


def main():
    # Check device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    if device == "cpu":
        print("WARNING: Running on CPU will be very slow. GPU strongly recommended.")
        print("         CALM-M has ~370M parameters.")

    # Load model and tokenizer
    try:
        model, config = load_calm_model(device=device)
        tokenizer = load_tokenizer()
    except Exception as e:
        print(f"\nError loading model: {e}")
        print("\nMake sure to download the models first:")
        print("  pip install huggingface-hub")
        print("  huggingface-cli download cccczshao/CALM-M")
        print("  huggingface-cli download cccczshao/CALM-Autoencoder")
        return

    # Test prompts
    test_prompts = [
        "The future of artificial intelligence is",
        "In a world where robots and humans coexist,",
        "The most important scientific discovery of the 21st century was",
    ]

    print("\n" + "="*60)
    print("CALM Text Generation Demo")
    print("="*60)

    results = []
    for prompt in test_prompts:
        try:
            result = generate_text(
                model, tokenizer, prompt,
                max_length=100,
                temperature=0.5,
                device=device
            )
            results.append(result)
        except Exception as e:
            print(f"Error generating for prompt '{prompt}': {e}")

    # Efficiency comparison
    if results:
        compare_efficiency(results)

    # Temperature demo
    print("\n")
    try:
        demo_temperature_effect(
            model, tokenizer,
            "Once upon a time",
            device=device
        )
    except Exception as e:
        print(f"Temperature demo error: {e}")

    # Summary
    print("\n" + "="*60)
    print("[Summary]")
    print("="*60)
    if results:
        avg_speed = sum(r["tokens_per_second"] for r in results) / len(results)
        print(f"Average generation speed: {avg_speed:.1f} tokens/sec")
        print(f"Tokens per generation step: {config.patch_size} (K)")
        print(f"Theoretical efficiency gain: {config.patch_size}x fewer forward passes")


if __name__ == "__main__":
    main()

"""
CALM PoC Demo 1: Autoencoder (Compression & Reconstruction)

This script demonstrates the core innovation of CALM:
- Compressing K tokens into a single continuous vector
- Reconstructing the original tokens from the vector

Usage:
    cd CALM/poc
    python poc_autoencoder.py
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from transformers import AutoTokenizer
from models.configuration_autoencoder import AutoencoderConfig
from models.modeling_autoencoder import Autoencoder

# Paths
TOKENIZER_PATH = Path(__file__).parent.parent / "llama3_tokenizer"


def load_autoencoder(model_name: str = None, device: str = "cuda"):
    """Load the pretrained autoencoder from local checkpoint or Hugging Face."""
    # Use local checkpoint by default
    if model_name is None:
        model_name = str(Path(__file__).parent.parent / "checkpoints" / "autoencoder")

    print(f"Loading autoencoder from {model_name}...")

    config = AutoencoderConfig.from_pretrained(model_name)
    model = Autoencoder.from_pretrained(model_name, config=config)

    # Fix: manually tie embed_tokens with lm_head_weight (shared weights)
    if hasattr(model.decoder, 'lm_head_weight'):
        model.encoder.embed_tokens.weight = torch.nn.Parameter(model.decoder.lm_head_weight.clone())
        model.decoder.lm_head_weight = model.encoder.embed_tokens.weight

    model = model.to(device)
    model.eval()

    print(f"  - Patch size (K): {config.patch_size}")
    print(f"  - Latent size: {config.latent_size}")
    print(f"  - Vocab size: {config.vocab_size}")

    return model, config


def load_tokenizer(tokenizer_path: str = None):
    """Load the tokenizer."""
    if tokenizer_path is None:
        tokenizer_path = str(TOKENIZER_PATH)
    print(f"Loading tokenizer from {tokenizer_path}...")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    return tokenizer


def compress_and_reconstruct(
    model: Autoencoder,
    tokenizer: AutoTokenizer,
    text: str,
    device: str = "cuda"
):
    """
    Demonstrate the compression and reconstruction process.

    Returns:
        dict with compression stats and reconstructed text
    """
    patch_size = model.patch_size

    # Tokenize input
    tokens = tokenizer.encode(text, add_special_tokens=False)

    # Pad to multiple of patch_size
    original_len = len(tokens)
    if len(tokens) % patch_size != 0:
        padding_len = patch_size - (len(tokens) % patch_size)
        tokens = tokens + [tokenizer.pad_token_id or 0] * padding_len

    input_ids = torch.tensor([tokens], device=device)
    batch_size, seq_length = input_ids.shape
    num_patches = seq_length // patch_size

    print(f"\n{'='*60}")
    print(f"Input text: \"{text}\"")
    print(f"  - Original tokens: {original_len}")
    print(f"  - Padded tokens: {seq_length}")
    print(f"  - Number of patches (K={patch_size}): {num_patches}")

    # Encode: tokens -> latent vectors
    with torch.no_grad():
        latent_states = model.encoder(input_ids=input_ids)
        # latent_states shape: [batch, num_patches, latent_size * 2] (mean + log_std)

        mean, log_std = torch.chunk(latent_states, 2, dim=-1)
        # For reconstruction, use the mean (deterministic)
        latent_vectors = mean

        print(f"\n[Compression]")
        print(f"  - Input shape: {input_ids.shape} (batch, seq_len)")
        print(f"  - Latent shape: {latent_vectors.shape} (batch, patches, latent_dim)")
        print(f"  - Compression ratio: {seq_length} tokens -> {num_patches} vectors")
        print(f"  - Each vector represents {patch_size} tokens")

        # Decode: latent vectors -> token logits
        logits = model.decoder(latent_states=latent_vectors)
        reconstructed_ids = torch.argmax(logits, dim=-1)

        print(f"\n[Reconstruction]")
        print(f"  - Logits shape: {logits.shape}")
        print(f"  - Reconstructed IDs shape: {reconstructed_ids.shape}")

    # Compare original and reconstructed
    original_tokens = input_ids[0, :original_len].tolist()
    reconstructed_tokens = reconstructed_ids[0, :original_len].tolist()

    matches = sum(1 for o, r in zip(original_tokens, reconstructed_tokens) if o == r)
    accuracy = matches / len(original_tokens) * 100

    reconstructed_text = tokenizer.decode(reconstructed_tokens)

    print(f"\n[Results]")
    print(f"  - Reconstruction accuracy: {accuracy:.1f}% ({matches}/{len(original_tokens)} tokens)")
    print(f"  - Original:      \"{text}\"")
    print(f"  - Reconstructed: \"{reconstructed_text}\"")

    # Show token-by-token comparison
    print(f"\n[Token Comparison]")
    for i, (o, r) in enumerate(zip(original_tokens, reconstructed_tokens)):
        o_text = tokenizer.decode([o])
        r_text = tokenizer.decode([r])
        match = "OK" if o == r else "XX"
        print(f"  {i:3d}: [{match}] '{o_text}' vs '{r_text}'")

    return {
        "original_text": text,
        "reconstructed_text": reconstructed_text,
        "accuracy": accuracy,
        "num_patches": num_patches,
        "compression_ratio": seq_length / num_patches,
        "latent_vectors": latent_vectors.cpu()
    }


def visualize_latent_space(results_list: list):
    """Simple visualization of latent vectors."""
    print(f"\n{'='*60}")
    print("[Latent Space Statistics]")

    for i, result in enumerate(results_list):
        latent = result["latent_vectors"]
        print(f"\nText {i+1}: \"{result['original_text'][:30]}...\"")
        print(f"  - Latent mean: {latent.mean().item():.4f}")
        print(f"  - Latent std:  {latent.std().item():.4f}")
        print(f"  - Latent min:  {latent.min().item():.4f}")
        print(f"  - Latent max:  {latent.max().item():.4f}")


def main():
    # Check device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    if device == "cpu":
        print("WARNING: Running on CPU will be slow. GPU recommended.")

    # Load model and tokenizer
    try:
        model, config = load_autoencoder(device=device)
        tokenizer = load_tokenizer()
    except Exception as e:
        print(f"\nError loading model: {e}")
        print("\nMake sure to download the model first:")
        print("  pip install huggingface-hub")
        print("  huggingface-cli download cccczshao/CALM-Autoencoder")
        return

    # Test cases
    test_texts = [
        "Hello, world!",
        "The quick brown fox jumps over the lazy dog.",
        "Artificial intelligence is transforming the world.",
        "CALM compresses K tokens into one continuous vector.",
    ]

    print("\n" + "="*60)
    print("CALM Autoencoder Demo: Compression & Reconstruction")
    print("="*60)

    results = []
    for text in test_texts:
        result = compress_and_reconstruct(model, tokenizer, text, device)
        results.append(result)

    # Summary
    print("\n" + "="*60)
    print("[Summary]")
    print("="*60)
    avg_accuracy = sum(r["accuracy"] for r in results) / len(results)
    print(f"Average reconstruction accuracy: {avg_accuracy:.1f}%")
    print(f"Compression ratio: {results[0]['compression_ratio']:.1f}x (K={config.patch_size})")

    visualize_latent_space(results)


if __name__ == "__main__":
    main()

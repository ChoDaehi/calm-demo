"""
CALM PoC: Model Download Script

Downloads the pretrained models from Hugging Face.
Run this script before running the demos.

Usage:
    python download_models.py
"""

from huggingface_hub import snapshot_download


def download_models():
    """Download CALM models from Hugging Face."""

    models = [
        {
            "name": "CALM-Autoencoder",
            "repo": "cccczshao/CALM-Autoencoder",
            "local_dir": "../checkpoints/autoencoder",
            "size": "~75M parameters"
        },
        {
            "name": "CALM-M",
            "repo": "cccczshao/CALM-M",
            "local_dir": "../checkpoints/calm-m",
            "size": "~371M parameters"
        }
    ]

    print("=" * 60)
    print("CALM Model Downloader")
    print("=" * 60)

    for model in models:
        print(f"\n[{model['name']}]")
        print(f"  Repository: {model['repo']}")
        print(f"  Size: {model['size']}")
        print(f"  Downloading to: {model['local_dir']}")

        try:
            local_path = snapshot_download(
                model["repo"],
                local_dir=model["local_dir"],
                local_dir_use_symlinks=False
            )
            print(f"  Done: {local_path}")
        except Exception as e:
            print(f"  ERROR: {e}")

    print("\n" + "=" * 60)
    print("Download complete!")
    print("=" * 60)


if __name__ == "__main__":
    download_models()

# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["torch==2.15.0", "torchvision==0.29.2"]
# [tool.uv.sources]
# torch = { index = "cu134" }
# torchvision = { index = "cu134" }
# [[tool.uv.index]]
# name = "cu134"
# url = "https://download.pytorch.org/whl/cu134"
# explicit = true
# ///
"""Train RegisterViT with the CUDA 13.4 PyTorch build."""
from train import main

if __name__ == "__main__":
    main(device="cuda", batch=64, micro=32, out="runs/rtx", all_steps=True)

"""Verify all supplied checkpoints load and each model produces a 128x128 RGB image."""
from pathlib import Path
from PIL import Image
from app.config import CHECKPOINT_DIR, DEVICE
from app.models.adapters import load_adapters

def main():
    adapters, errors = load_adapters(DEVICE, CHECKPOINT_DIR)
    for name, error in errors.items():
        print(f"[NOT LOADED] {name}: {error}")
    if len(adapters) != 3:
        raise SystemExit("All three checkpoint files must be present and loadable.")
    sketch = Image.new("RGB", (128,128), "white")
    for name, adapter in adapters.items():
        result = adapter.generate(sketch)
        assert result.size == (128,128) and result.mode == "RGB"
        print(f"[OK] {name}: {result.size} {result.mode}")
if __name__ == "__main__":
    main()

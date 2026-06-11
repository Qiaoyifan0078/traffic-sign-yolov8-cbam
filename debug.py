
"""
Model config check script - verify yolov8n-cbam.yaml can be parsed correctly
"""
import yaml

with open("models/yolov8n-cbam.yaml", "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

print("=== Model Config Check ===")
print("Keys:", list(cfg.keys()))
print("'backbone' in keys:", "backbone" in cfg)
print("'head' in keys:", "head" in cfg)
print("'nc' (num classes):", cfg.get("nc"))
print()

backbone = cfg.get("backbone", [])
for i, layer in enumerate(backbone):
    from_idx, count, module, args = layer
    marker = " <-- CBAM" if module == "CBAM" else ""
    print(f"  backbone[{i:2d}]: from={from_idx:3d}, n={count}, module={module}, args={args}{marker}")

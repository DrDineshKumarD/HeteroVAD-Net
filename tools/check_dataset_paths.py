from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
import yaml

CONFIG_PATH = PROJECT_ROOT / "configs" / "base.yaml"

with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)

print("Checking dataset paths...\n")

datasets = config["datasets"]

for name, path in datasets.items():
    if name == "root":
        continue

    p = Path(path)
    print(f"{name}: {p}")

    if p.exists():
        print("  Status: FOUND")
        sub_items = list(p.iterdir())
        print(f"  Items inside: {len(sub_items)}")
        print("  First few items:")
        for item in sub_items[:5]:
            print(f"    - {item.name}")
    else:
        print("  Status: NOT FOUND")

    print()

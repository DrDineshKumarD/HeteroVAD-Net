from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
import yaml

CONFIG_PATH = PROJECT_ROOT / "configs" / "base.yaml"

with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)

datasets = config["datasets"]

def show_tree(path, max_depth=3, prefix=""):
    path = Path(path)

    if max_depth < 0:
        return

    try:
        items = sorted(list(path.iterdir()), key=lambda x: x.name.lower())
    except PermissionError:
        print(prefix + "[Permission denied]")
        return

    dirs = [x for x in items if x.is_dir()]
    files = [x for x in items if x.is_file()]

    shown_items = dirs[:20] + files[:10]

    for item in shown_items:
        if item.is_dir():
            print(prefix + "📁 " + item.name + "/")
            show_tree(item, max_depth - 1, prefix + "   ")
        else:
            print(prefix + "📄 " + item.name)

    remaining = len(items) - len(shown_items)
    if remaining > 0:
        print(prefix + f"... {remaining} more items not shown")

print("\nDEEP DATASET STRUCTURE CHECK\n")

for name, path in datasets.items():
    if name == "root":
        continue

    print("=" * 80)
    print(f"DATASET: {name}")
    print(f"PATH: {path}")
    print("=" * 80)

    p = Path(path)
    if not p.exists():
        print("NOT FOUND\n")
        continue

    show_tree(p, max_depth=3)
    print()

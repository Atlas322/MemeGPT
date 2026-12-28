
import json
from pathlib import Path


REGISTRY = Path("templates/registry.json")

with REGISTRY.open(encoding="utf-8") as f:
    templates = json.load(f)


found = False

for template in templates:

    if str(template["template_id"]) != "181913649":
        continue

    found = True

    if not template.get("downloaded"):
        raise RuntimeError("Drake image not downloaded")

    if not Path(template["local_path"]).exists():
        raise FileNotFoundError(template["local_path"])

    template["text_regions"] = [
        {
            "x": 0.5,
            "y": 0.0,
            "width": 0.5,
            "height": 0.5,
            "color": "black",
            "stroke_width": 0
        },
        {
            "x": 0.5,
            "y": 0.5,
            "width": 0.5,
            "height": 0.5,
            "color": "black",
            "stroke_width": 0
        }
    ]

    template["annotated"] = True

    print("Annotated:", template["name"])

    break


if not found:
    raise RuntimeError("Drake template not found")


with REGISTRY.open("w", encoding="utf-8") as f:
    json.dump(
        templates,
        f,
        ensure_ascii=False,
        indent=2
    )

print("Registry updated successfully!")


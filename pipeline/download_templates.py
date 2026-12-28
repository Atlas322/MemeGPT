
import json
import time
from io import BytesIO
from pathlib import Path

import requests
from PIL import Image


REGISTRY_PATH = Path("templates/registry.json")
IMAGE_DIR = Path("templates/images")

IMAGE_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": "MemeGPT/0.5"
}

session = requests.Session()
session.headers.update(HEADERS)


with REGISTRY_PATH.open(
    encoding="utf-8"
) as f:
    templates = json.load(f)


success = 0
failed = 0
skipped = 0


for index, template in enumerate(templates, 1):

    template_id = template["template_id"]

    image_path = IMAGE_DIR / f"{template_id}.png"

    print(
        f"[{index}/{len(templates)}]",
        template["name"]
    )

    try:

        if image_path.exists():

            with Image.open(image_path) as image:
                image.verify()

            skipped += 1

        else:

            response = session.get(
                template["image_url"],
                timeout=30
            )

            response.raise_for_status()

            with Image.open(
                BytesIO(response.content)
            ) as image:

                image.convert("RGB").save(
                    image_path,
                    format="PNG"
                )

            success += 1

            time.sleep(0.3)

        with Image.open(image_path) as image:

            template["width"] = image.width
            template["height"] = image.height

        template["local_path"] = str(image_path)
        template["downloaded"] = True

    except Exception as e:

        failed += 1

        template["downloaded"] = False

        print("  Failed:", e)


with REGISTRY_PATH.open(
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        templates,
        f,
        ensure_ascii=False,
        indent=2
    )


print("\n" + "=" * 40)
print("TEMPLATE DOWNLOAD REPORT")
print("=" * 40)

print("Total:", len(templates))
print("Downloaded:", success)
print("Skipped:", skipped)
print("Failed:", failed)
print("Saved to:", IMAGE_DIR)


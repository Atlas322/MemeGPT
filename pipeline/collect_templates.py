
import json
from pathlib import Path

import requests


API_URL = "https://api.imgflip.com/get_memes"

OUTPUT = Path("templates")
OUTPUT.mkdir(parents=True, exist_ok=True)


def collect_templates():

    headers = {
        "User-Agent": "MemeGPT/0.5",
        "Accept": "application/json"
    }

    try:

        response = requests.get(
            API_URL,
            headers=headers,
            timeout=30
        )

        print("HTTP status:", response.status_code)

        if response.status_code != 200:

            print("Response:", response.text[:500])

            return

        data = response.json()

    except requests.RequestException as e:

        print("Request failed:", e)

        return

    except ValueError as e:

        print("Invalid JSON:", e)

        return

    if not data.get("success"):

        print("Imgflip API failed:", data)

        return

    templates = []

    for item in data["data"]["memes"]:

        template = {
            "template_id": str(item["id"]),
            "name": item["name"],
            "image_url": item["url"],
            "width": item["width"],
            "height": item["height"],
            "caption_count": item["box_count"],
            "popularity": item.get("captions"),
            "source": "imgflip",
            "license": None,
            "text_regions": []
        }

        templates.append(template)

        print(
            template["template_id"],
            template["name"],
            f"boxes={template['caption_count']}"
        )

    output_path = OUTPUT / "registry.json"

    with output_path.open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            templates,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("\nTotal templates:", len(templates))
    print("Saved:", output_path)


if __name__ == "__main__":

    collect_templates()


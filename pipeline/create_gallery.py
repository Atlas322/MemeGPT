
import json
import html
from pathlib import Path


with open(
    "templates/registry.json",
    encoding="utf-8"
) as f:

    templates = json.load(f)


cards = []

for template in templates:

    if not template.get("downloaded"):
        continue

    name = html.escape(template["name"])
    template_id = html.escape(template["template_id"])

    image_path = html.escape(
        Path(template["local_path"]).name
    )

    count = template["caption_count"]

    cards.append(f"""
        <article class="card">

            <img
                src="images/{image_path}"
                loading="lazy"
            />

            <div class="info">
                <h3>{name}</h3>
                <p>ID: {template_id}</p>
                <p>Caption boxes: {count}</p>
            </div>

        </article>
    """)


page = """
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>MemeGPT Templates</title>

    <style>

        * {
            box-sizing: border-box;
        }

        body {
            background: #111;
            color: #eee;
            font-family: system-ui, sans-serif;
            padding: 32px;
        }

        .grid {
            display: grid;
            grid-template-columns:
                repeat(auto-fill, minmax(220px, 1fr));
            gap: 20px;
        }

        .card {
            background: #1c1c1c;
            border: 1px solid #333;
            border-radius: 12px;
            overflow: hidden;
        }

        .card img {
            width: 100%;
            height: 220px;
            object-fit: contain;
            background: #080808;
        }

        .info {
            padding: 16px;
        }

        h3 {
            font-size: 16px;
            margin-top: 0;
        }

        p {
            font-size: 13px;
            color: #aaa;
        }

    </style>
</head>

<body>

    <h1>MemeGPT Template Library</h1>

    <div class="grid">
""" + "\n".join(cards) + """
    </div>

</body>
</html>
"""


Path("templates/gallery.html").write_text(
    page,
    encoding="utf-8"
)

print("Templates:", len(cards))
print("Saved: templates/gallery.html")


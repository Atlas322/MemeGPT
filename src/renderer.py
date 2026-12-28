
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


class MemeRenderer:

    def __init__(
        self,
        registry_path="templates/registry.json",
        font_path="assets/fonts/Arial-Bold.ttf"
    ):

        self.font_path = font_path

        with open(
            registry_path,
            encoding="utf-8"
        ) as f:

            templates = json.load(f)

        self.templates = {
            str(t["template_id"]): t
            for t in templates
            if t.get("downloaded")
            and t.get("annotated")
        }

        if not Path(font_path).exists():

            raise FileNotFoundError(
                f"Font not found: {font_path}"
            )

        print(
            "Available templates:",
            len(self.templates)
        )

    def get_template(self, template_id):

        template_id = str(template_id)

        if template_id not in self.templates:

            raise ValueError(
                f"Unknown template: {template_id}"
            )

        return self.templates[template_id]

    def wrap_text(
        self,
        text,
        font,
        max_width,
        draw,
        stroke_width=0
    ):

        lines = []

        def fits(value):

            bbox = draw.textbbox(
                (0, 0),
                value,
                font=font,
                stroke_width=stroke_width
            )

            return bbox[2] - bbox[0] <= max_width

        for paragraph in text.split("\n"):

            words = paragraph.split()

            current = ""

            for word in words:

                candidate = (
                    f"{current} {word}"
                    if current
                    else word
                )

                if fits(candidate):

                    current = candidate

                else:

                    if current:
                        lines.append(current)

                    current = ""

                    # Split extremely long words
                    for char in word:

                        if current and not fits(
                            current + char
                        ):

                            lines.append(current)
                            current = char

                        else:

                            current += char

            lines.append(current)

        return "\n".join(lines)

    def fit_text(
        self,
        draw,
        text,
        width,
        height,
        max_font_size=80,
        min_font_size=8,
        stroke_width=0
    ):

        for size in range(
            max_font_size,
            min_font_size - 1,
            -1
        ):

            font = ImageFont.truetype(
                self.font_path,
                size
            )

            spacing = max(2, size // 5)

            wrapped = self.wrap_text(
                text,
                font,
                width,
                draw,
                stroke_width
            )

            bbox = draw.multiline_textbbox(
                (0, 0),
                wrapped,
                font=font,
                spacing=spacing,
                align="center",
                stroke_width=stroke_width
            )

            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]

            if (
                text_width <= width
                and text_height <= height
            ):

                return (
                    font,
                    wrapped,
                    bbox,
                    spacing
                )

        raise ValueError(
            "Caption is too long for its region"
        )

    def draw_caption(
        self,
        image,
        caption,
        region
    ):

        draw = ImageDraw.Draw(image)

        image_width, image_height = image.size

        # Convert normalized coordinates
        # into actual pixel coordinates.

        x = int(region["x"] * image_width)
        y = int(region["y"] * image_height)

        width = int(
            region["width"] * image_width
        )

        height = int(
            region["height"] * image_height
        )

        padding = max(
            4,
            int(min(width, height) * 0.06)
        )

        available_width = width - padding * 2
        available_height = height - padding * 2

        if (
            available_width <= 0
            or available_height <= 0
        ):

            raise ValueError("Invalid text region")

        # Text styling

        color = region.get(
            "color",
            "white"
        )

        stroke_color = region.get(
            "stroke_color",
            "black"
        )

        stroke_width = int(
            region.get("stroke_width", 2)
        )

        max_font_size = min(
            120,
            available_height
        )

        font, wrapped, bbox, spacing = (
            self.fit_text(
                draw,
                caption,
                available_width,
                available_height,
                max_font_size=max_font_size,
                stroke_width=stroke_width
            )
        )

        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]

        # Center the text inside the region.

        text_x = (
            x
            + (width - text_width) / 2
            - bbox[0]
        )

        text_y = (
            y
            + (height - text_height) / 2
            - bbox[1]
        )

        draw.multiline_text(
            (text_x, text_y),
            wrapped,
            font=font,
            fill=color,
            spacing=spacing,
            align="center",
            stroke_width=stroke_width,
            stroke_fill=stroke_color
        )

    def render(
        self,
        template_id,
        captions,
        output_path="outputs/meme.png"
    ):

        template = self.get_template(
            template_id
        )

        regions = template["text_regions"]

        if len(captions) != len(regions):

            raise ValueError(
                f"Expected {len(regions)} captions, "
                f"received {len(captions)}"
            )

        with Image.open(
            template["local_path"]
        ) as source:

            image = source.convert("RGB")

        for caption, region in zip(
            captions,
            regions
        ):

            self.draw_caption(
                image,
                caption,
                region
            )

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        image.save(output_path)

        print("Template:", template["name"])
        print("Saved:", output_path)

        return output_path


if __name__ == "__main__":

    renderer = MemeRenderer()

    renderer.render(
        template_id="181913649",
        captions=[
            "Documentation унших",
            "ChatGPT-ээс асуух"
        ],
        output_path="outputs/drake_test.png"
    )


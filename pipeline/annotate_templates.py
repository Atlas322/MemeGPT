
import json
import tkinter as tk

from pathlib import Path
from tkinter import messagebox
from PIL import Image, ImageTk


REGISTRY = Path("templates/registry.json")

with REGISTRY.open(encoding="utf-8") as f:
    registry = json.load(f)

templates = [
    t for t in registry
    if t.get("downloaded")
    and Path(t["local_path"]).exists()
]

if not templates:
    raise RuntimeError("No downloaded templates")


class AnnotationTool:

    def __init__(self, root):

        self.root = root
        self.root.title("MemeGPT Annotation Tool")
        self.root.geometry("1000x850")

        self.index = 0
        self.regions = []
        self.start = None
        self.preview = None

        self.title = tk.Label(
            root,
            font=("Arial", 18)
        )
        self.title.pack(pady=10)

        self.status = tk.Label(root)
        self.status.pack()

        self.canvas = tk.Canvas(
            root,
            bg="#222222",
            highlightthickness=0
        )
        self.canvas.pack(pady=10)

        controls = tk.Frame(root)
        controls.pack(pady=10)

        buttons = [
            ("Previous", self.previous),
            ("Undo", self.undo),
            ("Clear", self.clear),
            ("Save", self.save),
            ("Save & Next", self.save_next),
            ("Next", self.next)
        ]

        for label, command in buttons:

            tk.Button(
                controls,
                text=label,
                command=command
            ).pack(side=tk.LEFT, padx=5)

        self.canvas.bind(
            "<ButtonPress-1>",
            self.mouse_down
        )

        self.canvas.bind(
            "<B1-Motion>",
            self.mouse_move
        )

        self.canvas.bind(
            "<ButtonRelease-1>",
            self.mouse_up
        )

        self.root.bind(
            "<Command-s>",
            lambda e: self.save()
        )

        self.load_template()

    def load_template(self):

        self.template = templates[self.index]

        self.regions = [
            dict(region)
            for region in self.template.get(
                "text_regions", []
            )
        ]

        with Image.open(
            self.template["local_path"]
        ) as image:

            image = image.convert("RGB")

            image.thumbnail((900, 650))

            self.width = image.width
            self.height = image.height

            self.photo = ImageTk.PhotoImage(image)

        self.canvas.config(
            width=self.width,
            height=self.height
        )

        self.title.config(
            text=(
                f"{self.index + 1}/{len(templates)}"
                f" — {self.template['name']}"
            )
        )

        self.redraw()

    def redraw(self):

        self.canvas.delete("all")

        self.canvas.create_image(
            0, 0,
            anchor=tk.NW,
            image=self.photo
        )

        for i, region in enumerate(self.regions):

            x = region["x"] * self.width
            y = region["y"] * self.height

            w = region["width"] * self.width
            h = region["height"] * self.height

            self.canvas.create_rectangle(
                x, y,
                x + w, y + h,
                outline="#00BFFF",
                width=3,
                dash=(5, 3)
            )

            self.canvas.create_text(
                x + 8,
                y + 8,
                text=f"Caption {i + 1}",
                anchor=tk.NW,
                fill="#00BFFF",
                font=("Arial", 15, "bold")
            )

        expected = self.template["caption_count"]

        self.status.config(
            text=(
                f"Regions: {len(self.regions)}"
                f" / {expected}"
            )
        )

    def clamp(self, x, y):

        return (
            max(0, min(x, self.width)),
            max(0, min(y, self.height))
        )

    def mouse_down(self, event):

        if len(self.regions) >= self.template[
            "caption_count"
        ]:
            return

        self.start = self.clamp(
            event.x, event.y
        )

        x, y = self.start

        self.preview = self.canvas.create_rectangle(
            x, y, x, y,
            outline="#00FF88",
            width=3
        )

    def mouse_move(self, event):

        if self.start is None:
            return

        x, y = self.clamp(event.x, event.y)

        self.canvas.coords(
            self.preview,
            *self.start,
            x, y
        )

    def mouse_up(self, event):

        if self.start is None:
            return

        x1, y1 = self.start
        x2, y2 = self.clamp(event.x, event.y)

        x = min(x1, x2)
        y = min(y1, y2)

        w = abs(x2 - x1)
        h = abs(y2 - y1)

        self.start = None
        self.preview = None

        if w >= 10 and h >= 10:

            region = {
                "x": round(x / self.width, 6),
                "y": round(y / self.height, 6),
                "width": round(w / self.width, 6),
                "height": round(h / self.height, 6)
            }

            self.regions.append(region)

        self.redraw()

    def undo(self):

        if self.regions:
            self.regions.pop()

        self.redraw()

    def clear(self):

        self.regions = []

        self.redraw()

    def save(self):

        expected = self.template["caption_count"]

        if len(self.regions) != expected:

            messagebox.showwarning(
                "Incomplete annotation",
                f"Expected {expected} regions."
            )

            return False

        self.template["text_regions"] = [
            dict(region)
            for region in self.regions
        ]

        self.template["annotated"] = True

        temp_path = REGISTRY.with_suffix(".tmp")

        with temp_path.open(
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                registry,
                f,
                ensure_ascii=False,
                indent=2
            )

        temp_path.replace(REGISTRY)

        print(
            "Saved:",
            self.template["name"]
        )

        self.status.config(text="Saved successfully!")

        return True

    def can_leave(self):

        if self.regions == self.template.get(
            "text_regions", []
        ):
            return True

        return messagebox.askyesno(
            "Unsaved changes",
            "Discard unsaved annotations?"
        )

    def next(self):

        if self.index >= len(templates) - 1:
            return

        if not self.can_leave():
            return

        self.index += 1
        self.load_template()

    def previous(self):

        if self.index <= 0:
            return

        if not self.can_leave():
            return

        self.index -= 1
        self.load_template()

    def save_next(self):

        if self.save():
            self.next()


root = tk.Tk()

app = AnnotationTool(root)

root.mainloop()


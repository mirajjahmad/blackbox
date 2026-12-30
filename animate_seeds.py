"""Render the paired 50-drug pilot using uv run --with pillow animate_seeds.py."""
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
INK, MUTED, PAPER = "#102C40", "#435E70", "#F7FAFC"
COLORS = {"1": "#C74C1D", "0": "#B2C7D7"}
RING = "#00696B"


def load(seed):
    folder = ROOT / "runs" / f"qwen-cardiac-eos-balanced-{seed}"
    data = json.loads((folder / "paired-explicit-generation.json").read_text())
    assert data["seed"] == seed and data["prompt_cell"] == "explicit_canonical"
    records = {r["ingredient_id"]: r for r in data["rows"]}
    assert len(records) == len(data["rows"]) == 50
    return records


def draw_frame(values, title, subtitle, rings, radius=23):
    image = Image.new("RGB", (1200, 800), PAPER)
    draw = ImageDraw.Draw(image)

    def text(x, y, message, size, color=INK, bold=False):
        font = ImageFont.truetype("segoeuib.ttf" if bold else "segoeui.ttf", size)
        assert draw.textbbox((x, y), message, font=font)[2] <= 1180
        draw.text((x, y), message, font=font, fill=color)

    text(62, 30, "QWEN3-4B    /    FDA CARDIAC CONCERN    /    BALANCED TRAINING", 23, RING, True)
    text(60, 74, title, 53, bold=True)
    text(62, 151, subtitle, 29, MUTED)
    for i, value in enumerate(values):
        x, y = 98 + 73 * (i % 10), 269 + 77 * (i // 10)
        if i in rings:
            draw.ellipse((x-radius-9, y-radius-9, x+radius+9, y+radius+9), outline=RING, width=4)
        draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=COLORS[value])
    for index, (key, label) in enumerate([("1", "Concern"), ("0", "No concern")]):
        y = 258 + index * 123
        draw.ellipse((850, y+20, 888, y+58), fill=COLORS[key])
        text(907, y-5, str(values.count(key)), 55, bold=True)
        text(908, y+63, label, 27, MUTED)
    if rings:
        draw.ellipse((850, 545, 888, 583), outline=RING, width=4)
        text(904, 544, "Changed answer", 27, RING, True)
    draw.line((62, 650, 1138, 650), fill="#CDDBE3", width=2)
    text(62, 674, "Each dot is the same drug in both runs. Color shows the model’s answer.", 28, bold=True)
    text(62, 729, "50 held-out drugs across 5 folds  ·  Same prompt  ·  Only the training seed changed", 24, MUTED)
    return image


def main():
    first, second = load(5070), load(5071)
    assert first.keys() == second.keys()
    keys = sorted(first, key=lambda k: (first[k]["fold"], k))
    for key in keys:
        for field in ("fold", "label", "inputs"):
            assert first[key][field] == second[key][field]
    a, b = [[records[k]["balanced"]["status"] for k in keys] for records in (first, second)]
    assert set(a + b) == {"0", "1"}
    changed = {i for i in range(len(a)) if a[i] != b[i]}
    down = sum(a[i] == "1" for i in changed)
    up = len(changed) - down
    frames = [
        draw_frame(a, "Run 1   /   Seed 5070", "We fine-tuned Qwen twice. The first run flagged 17 of 50 drugs.", set()),
        draw_frame(a, "Watch the outlined drugs", "These are the drugs whose answers change in the second run.", changed),
        draw_frame(b, "Run 2   /   Seed 5071", f"{down} switched to no concern. {up} switched to concern.", changed),
        draw_frame(b, f"{len(changed)} of 50 answers changed ({len(changed)/50:.0%})",
                   "This measures disagreement between runs. Accuracy is a separate question.", changed),
    ]
    path = ROOT / "figures/seed_comparison.gif"
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=[3000, 2400, 3300, 4100],
                   loop=0, disposal=2, optimize=False)
    with Image.open(path) as check:
        assert check.n_frames == 4 and check.info["loop"] == 0
        for i in range(4):
            check.seek(i)
            check.load()
    print(a.count("1"), b.count("1"), down, up, path.stat().st_size)


if __name__ == "__main__":
    main()

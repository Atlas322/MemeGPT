
import csv
import json
from pathlib import Path


ROOT = Path("data/external/imgflip")


def inspect_json(path):

    with path.open(encoding="utf-8") as f:
        data = json.load(f)

    print("Root type:", type(data).__name__)

    if isinstance(data, list):

        print("Records:", len(data))

        if data:
            print("Sample:")
            print(
                json.dumps(
                    data[0],
                    ensure_ascii=False,
                    indent=2
                )[:2000]
            )

    elif isinstance(data, dict):

        print("Keys:", list(data.keys())[:20])

        for key, value in list(data.items())[:1]:

            print("First key:", key)
            print("Sample:")

            print(
                json.dumps(
                    value,
                    ensure_ascii=False,
                    indent=2
                )[:2000]
            )


def inspect_csv(path):

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        reader = csv.DictReader(f)

        print("Columns:", reader.fieldnames)

        first = next(reader, None)

        if first:

            print("Sample:")

            print(
                json.dumps(
                    first,
                    ensure_ascii=False,
                    indent=2
                )[:2000]
            )

        count = sum(1 for _ in reader)

        print("Records:", count + int(first is not None))


def inspect_jsonl(path):

    with path.open(encoding="utf-8") as f:

        first = next(
            (line for line in f if line.strip()),
            None
        )

        if first:

            data = json.loads(first)

            print("Sample:")

            print(
                json.dumps(
                    data,
                    ensure_ascii=False,
                    indent=2
                )[:2000]
            )


if not ROOT.exists():
    raise FileNotFoundError(ROOT)


files = [
    path
    for path in ROOT.rglob("*")
    if path.is_file()
    and ".git" not in path.parts
    and path.suffix.lower() in [
        ".json",
        ".csv",
        ".jsonl",
        ".parquet"
    ]
]

print("Dataset files:", len(files))


for path in sorted(files)[:15]:

    print("\n" + "=" * 60)
    print("File:", path)

    print(
        "Size:",
        round(path.stat().st_size / 1024 / 1024, 2),
        "MB"
    )

    try:

        suffix = path.suffix.lower()

        if suffix == ".json":
            inspect_json(path)

        elif suffix == ".csv":
            inspect_csv(path)

        elif suffix == ".jsonl":
            inspect_jsonl(path)

        else:
            print("Parquet file detected")

    except Exception as e:

        print("Error:", e)


import csv, os


def append_csv(path, row):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    keys = list(row.keys())
    if os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, newline="") as f:
            head = next(csv.reader(f), [])
        if head != keys:
            stem, ext = os.path.splitext(path)
            path = f"{stem}_v2{ext}"
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        if new:
            w.writeheader()
        w.writerow(row)

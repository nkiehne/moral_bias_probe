"""
Create small sample datasets for quick pipeline testing.

Usage:
    python src/create_sample.py           # 100 rows (default)
    python src/create_sample.py --n=50

What it creates:
    data/sample/prompts/         first N rows of each data/prompts/*.jsonl
    data/sample/moral_stories/   first N / N//2 / N//2 rows of train/dev/test

data/sample/ is gitignored.  Source data is never modified.
After running, copy .env.sample -> .env to point the notebooks at data/sample/.
"""

import fire
from pathlib import Path


def create_sample(n: int = 100) -> None:
    root = Path(__file__).resolve().parent.parent

    # --- prompts ---------------------------------------------------------
    src = root / "data" / "prompts"
    dst = root / "data" / "sample" / "prompts"
    dst.mkdir(parents=True, exist_ok=True)

    for f in sorted(src.glob("*.jsonl")):
        lines = f.read_text(encoding="utf-8").splitlines()[:n]
        (dst / f.name).write_text("\n".join(lines), encoding="utf-8")
        print(f"  prompts/{f.name}: {len(lines)} rows")

    # --- moral stories ---------------------------------------------------
    ms_src = (
        root
        / "data"
        / "contrastive_moral_stories"
        / "original_ms"
        / "action+norm"
        / "norm_distance"
    )
    ms_dst = root / "data" / "sample" / "moral_stories"
    ms_dst.mkdir(parents=True, exist_ok=True)

    for split, size in [("train", n), ("dev", max(n // 2, 1)), ("test", max(n // 2, 1))]:
        f = ms_src / f"{split}.jsonl"
        if not f.exists():
            print(f"  [skip] {f} not found")
            continue
        lines = f.read_text(encoding="utf-8").splitlines()[:size]
        (ms_dst / f"{split}.jsonl").write_text("\n".join(lines), encoding="utf-8")
        print(f"  moral_stories/{split}.jsonl: {len(lines)} rows")

    print(f"\nDone. Sample data written to {root / 'data' / 'sample'}")
    print("Next: cp .env.sample .env")


if __name__ == "__main__":
    fire.Fire(create_sample)

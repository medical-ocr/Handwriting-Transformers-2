import re
from pathlib import Path


PATTERN = re.compile(r"^(?:[^|]*\|){14}([^|]*)\|")


def extract_ninth_column(input_path: Path, output_path: Path) -> None:
    with input_path.open("r", encoding="utf-8", errors="replace") as src, output_path.open(
        "w", encoding="utf-8"
    ) as dst:
        for line in src:
            match = PATTERN.match(line.rstrip("\n\r"))
            dst.write((match.group(1) if match else "") + "\n")


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    extract_ninth_column(base_dir / "RXNCONSO.RRF", base_dir / "clean.txt")

"""Wait for prepare.py to finish, then launch claude autoresearch."""

import subprocess
import time
import sys
from pathlib import Path
from loguru import logger

# Log to file (rotate at 10MB, keep 3 old files)
LOG_DIR = Path(__file__).resolve().parent / "logs"
LOG_DIR.mkdir(exist_ok=True)
logger.add(LOG_DIR / "wait_and_run.log", rotation="10 MB", retention=3)

DATA_DIR = Path.home() / ".cache" / "autoresearch-yolo" / "coco"
REQUIRED_DIRS = [
    DATA_DIR / "images" / "train2017",
    DATA_DIR / "images" / "val2017",
    DATA_DIR / "labels",
]

# Known file sizes (bytes)
EXPECTED_FILES = {
    "train2017.zip": 19_336_861_798,   # ~18.0 GB
    "val2017.zip": 815_585_330,         # ~778 MB
    "coco2017labels.zip": 46_829_566,   # ~44.7 MB
}


def is_prepare_running():
    result = subprocess.run(["pgrep", "-f", "prepare.py"], capture_output=True)
    return result.returncode == 0


def data_ready():
    return all(d.exists() for d in REQUIRED_DIRS)


def fmt_size(n):
    """Format bytes to human-readable string."""
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def get_progress():
    """Return a status string showing download/extraction progress."""
    lines = []

    for fname, expected in EXPECTED_FILES.items():
        fpath = DATA_DIR / fname
        extract_name = fname.replace(".zip", "")

        # Check if extracted directory exists
        if fname == "coco2017labels.zip":
            extract_dir = DATA_DIR / "labels"
        else:
            extract_dir = DATA_DIR / "images" / extract_name

        if extract_dir.exists():
            lines.append(f"  {fname:<25} DONE (extracted)")
            continue

        # Check zip download progress
        if fpath.exists():
            current = fpath.stat().st_size
            pct = current / expected * 100
            lines.append(
                f"  {fname:<25} {fmt_size(current)} / {fmt_size(expected)}  ({pct:.1f}%)"
            )
        else:
            lines.append(f"  {fname:<25} waiting...")

    return "\n".join(lines)


def main():
    logger.info("Started monitoring prepare.py")
    logger.info(f"Data dir: {DATA_DIR}")
    print("Monitoring prepare.py progress...")
    print(f"Data dir: {DATA_DIR}\n")

    while is_prepare_running():
        progress = get_progress()
        logger.info(f"Download progress:\n{progress}")
        # Clear previous output and reprint
        print(f"\033[2J\033[H", end="")  # clear screen
        print("=== COCO Dataset Download Progress ===\n")
        print(progress)
        print(f"\nNext check in 10s... (prepare.py is running)")
        time.sleep(10)

    logger.info("prepare.py process ended")
    # Final status
    print(f"\033[2J\033[H", end="")
    print("=== prepare.py finished ===\n")
    print(get_progress())

    if not data_ready():
        missing = [str(d) for d in REQUIRED_DIRS if not d.exists()]
        logger.error(f"Data not ready. Missing: {missing}")
        print("\nERROR: Data not ready. Missing:")
        for m in missing:
            print(f"  - {m}")
        sys.exit(1)

    logger.success("Data verified. Launching claude...")
    print("\nData verified. Launching claude...")
    project_dir = Path(__file__).resolve().parent
    subprocess.run(
        ["claude", "--dangerously-skip-permissions", "--prompt-file", "program.md"],
        cwd=project_dir,
    )


if __name__ == "__main__":
    main()

"""RCAEval veri kümesini Hugging Face'ten indirir (Parquet).

Kullanım:
    python scripts/download_data.py            # yalnızca RE1 (~120 MB)
    python scripts/download_data.py re1 re2    # birden fazla süit (yalnızca metrikler)
"""
import sys

from huggingface_hub import snapshot_download

REPO_ID = "phamquiluan/RCAEval"
TARGET = "data/raw/rcaeval"


def main(suites: list[str]) -> None:
    # Yalnızca metrikler: log/iz dosyaları (RE2'de ~2.9 GB) bu projede kullanılmıyor.
    patterns = ["cases.parquet", "README.md"] + [
        f"{s.lower()}*/{f}" for s in suites for f in ("metrics.parquet", "inject_time.txt")]
    path = snapshot_download(repo_id=REPO_ID, repo_type="dataset",
                             allow_patterns=patterns, local_dir=TARGET)
    print(f"İndirildi: {path}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["re1"])

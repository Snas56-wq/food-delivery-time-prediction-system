"""Download the project dataset from its Hugging Face repository."""
from pathlib import Path
from urllib.request import Request, urlopen

DESTINATION = Path(__file__).resolve().parent / "data" / "zomato_cleaned.csv"
DATASET_URLS = [
    "https://huggingface.co/datasets/Samruddhi-Desai/zomato_delivery_EDA/resolve/main/zomato_cleaned.csv",
    "https://huggingface.co/datasets/allenborochin/zomato_delivery_EDA/resolve/main/zomato_cleaned.csv",
]


def download_file(url: str, destination: Path) -> None:
    request = Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; StudentMLProject/1.0)"})
    with urlopen(request, timeout=90) as response, destination.open("wb") as output:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            output.write(chunk)


def main() -> None:
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    if DESTINATION.exists() and DESTINATION.stat().st_size > 100_000:
        print(f"Dataset already exists: {DESTINATION}")
        return

    errors = []
    for url in DATASET_URLS:
        try:
            print(f"Trying dataset source: {url}")
            download_file(url, DESTINATION)
            if DESTINATION.stat().st_size < 100_000:
                raise ValueError("Downloaded file is unexpectedly small; it may be an error page.")
            print(f"Dataset saved successfully: {DESTINATION}")
            return
        except Exception as error:
            errors.append(f"{url}: {error}")
            DESTINATION.unlink(missing_ok=True)

    details = "\n".join(errors)
    raise SystemExit(
        "Automatic download failed. Check your internet connection, then manually download "
        "zomato_cleaned.csv from the dataset page linked in README.md and place it in data/.\n\n"
        + details
    )


if __name__ == "__main__":
    main()

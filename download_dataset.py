
from beir import util
from pathlib import Path

# BEIR SciFact dataset
dataset = "scifact"

url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{dataset}.zip"

data_dir = Path("datasets")

print("Downloading SciFact dataset...")

data_path = util.download_and_unzip(url, str(data_dir))

print(f"\nDataset downloaded successfully!")
print(f"Location: {data_path}")

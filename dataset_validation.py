
import json
import pandas as pd
from pathlib import Path

DATA_DIR = Path("datasets/scifact")

# Load IDs as strings to preserve identifier consistency
def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]

corpus = load_jsonl(DATA_DIR / "corpus.jsonl")
queries = load_jsonl(DATA_DIR / "queries.jsonl")

corpus_ids = {doc["_id"] for doc in corpus}
query_ids = {query["_id"] for query in queries}

train = pd.read_csv(
    DATA_DIR / "qrels/train.tsv",
    sep="\t",
    dtype=str
)

test = pd.read_csv(
    DATA_DIR / "qrels/test.tsv",
    sep="\t",
    dtype=str
)

# 1. Duplicate IDs
print("Duplicate corpus IDs:",
      len(corpus) - len(corpus_ids))

print("Duplicate query IDs:",
      len(queries) - len(query_ids))

# 2. Missing document references
all_qrels = pd.concat([train, test], ignore_index=True)

missing_docs = set(all_qrels["corpus-id"]) - corpus_ids
missing_queries = set(all_qrels["query-id"]) - query_ids

print("\nMissing document references:", len(missing_docs))
print("Missing query references:", len(missing_queries))

# 3. Check split overlap
train_queries = set(train["query-id"])
test_queries = set(test["query-id"])

print("\nTrain queries:", len(train_queries))
print("Test queries:", len(test_queries))

print("Overlapping query IDs:",
      len(train_queries & test_queries))

print("Queries without qrels:",
      len(query_ids - train_queries - test_queries))

# 4. Duplicate relevance judgments
print("\nDuplicate train judgments:",
      train.duplicated(["query-id", "corpus-id"]).sum())

print("Duplicate test judgments:",
      test.duplicated(["query-id", "corpus-id"]).sum())

# 5. Final validation
checks = {
    "Unique corpus IDs": len(corpus) == len(corpus_ids),
    "Unique query IDs": len(queries) == len(query_ids),
    "All qrel documents exist": len(missing_docs) == 0,
    "All qrel queries exist": len(missing_queries) == 0,
    "No train/test query overlap": len(train_queries & test_queries) == 0,
    "No duplicate judgments": not all_qrels.duplicated(
        ["query-id", "corpus-id"]
    ).any()
}

print("\n========== VALIDATION ==========")

for name, passed in checks.items():
    print(f"{'[PASS]' if passed else '[FAIL]'} {name}")

print("\nDataset integrity:",
      "PASSED" if all(checks.values()) else "NEEDS INVESTIGATION")

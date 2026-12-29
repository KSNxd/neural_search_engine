
import json
import pandas as pd
from pathlib import Path
from collections import Counter

DATA_DIR = Path("datasets/scifact")

# ---------------------------------
# 1. Load corpus
# ---------------------------------

corpus_path = DATA_DIR / "corpus.jsonl"

with open(corpus_path, "r", encoding="utf-8") as f:
    corpus = [json.loads(line) for line in f]

print("\n========== CORPUS ==========")
print("Total documents:", len(corpus))

print("\nSample document:")
print(json.dumps(corpus[0], indent=2, ensure_ascii=False))

# ---------------------------------
# 2. Load queries
# ---------------------------------

queries_path = DATA_DIR / "queries.jsonl"

with open(queries_path, "r", encoding="utf-8") as f:
    queries = [json.loads(line) for line in f]

print("\n========== QUERIES ==========")
print("Total queries:", len(queries))

print("\nSample query:")
print(json.dumps(queries[0], indent=2, ensure_ascii=False))

# ---------------------------------
# 3. Load relevance judgments
# ---------------------------------

qrels_dir = DATA_DIR / "qrels"

for qrels_path in sorted(qrels_dir.glob("*.tsv")):

    df = pd.read_csv(qrels_path, sep="\t")

    print(f"\n========== {qrels_path.name} ==========")
    print("Total relevance judgments:", len(df))

    print("\nColumns:", df.columns.tolist())
    print("\nSample judgments:")
    print(df.head())

    # Count relevant documents per query
    query_counts = df.groupby("query-id").size()

    print("\nQueries with relevance judgments:",
          query_counts.size)

    print("Average relevant documents per query:",
          round(query_counts.mean(), 2))

    print("Maximum relevant documents for one query:",
          query_counts.max())

    # Relevance score distribution
    print("\nRelevance score distribution:")
    print(df["score"].value_counts().sort_index())

# ---------------------------------
# 4. Document length analysis
# ---------------------------------

doc_lengths = [
    len(doc["text"].split())
    for doc in corpus
]

print("\n========== DOCUMENT LENGTH ==========")
print("Average words:", round(sum(doc_lengths) / len(doc_lengths), 2))
print("Shortest document:", min(doc_lengths))
print("Longest document:", max(doc_lengths))

# ---------------------------------
# 5. Query length analysis
# ---------------------------------

query_lengths = [
    len(query["text"].split())
    for query in queries
]

print("\n========== QUERY LENGTH ==========")
print("Average words:", round(sum(query_lengths) / len(query_lengths), 2))
print("Shortest query:", min(query_lengths))
print("Longest query:", max(query_lengths))

print("\nDataset exploration completed!")

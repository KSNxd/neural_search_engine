# Neural Search Engine

### Hybrid Information Retrieval and Neural Learning-to-Rank System

A research-oriented search engine that retrieves scientific documents
using **keyword-based and neural retrieval**, combines their results,
and applies neural and machine-learning ranking models to improve the
ordering of relevant documents.

The project uses the **SciFact** benchmark from BEIR and compares five
approaches:

1.  BM25 keyword retrieval
2.  Dense neural retrieval
3.  Hybrid retrieval using Reciprocal Rank Fusion (RRF)
4.  Hybrid retrieval followed by Cross-Encoder reranking
5.  Hybrid retrieval + Cross-Encoder features + LambdaMART
    learning-to-rank

The goal is to evaluate how each stage affects retrieval quality, then
expose the best-performing pipeline through an application.

------------------------------------------------------------------------

## Table of Contents

-   [Highlights](#highlights)
-   [Final Test Results](#final-test-results)
-   [Validation Results](#validation-results)
-   [Feature Importance](#feature-importance)
-   [How It Works](#how-it-works)
-   [Dataset](#dataset)
-   [Models and Libraries](#models-and-libraries)
-   [Project Structure](#project-structure)
-   [Evaluation Metrics](#evaluation-metrics)
-   [Reproducing the Experiments](#reproducing-the-experiments)
-   [Implementation Details](#implementation-details)
-   [Current Limitations and Notes](#current-limitations-and-notes)
-   [Roadmap](#roadmap)

------------------------------------------------------------------------

## Highlights

-   **5,183 scientific documents** indexed from SciFact.
-   BM25 keyword retrieval using `rank-bm25`.
-   Dense semantic retrieval using Sentence Transformers and FAISS.
-   Hybrid ranking using Reciprocal Rank Fusion.
-   Cross-Encoder reranking of the hybrid candidate set.
-   LambdaMART learning-to-rank model trained with LightGBM.
-   Evaluation using Recall@10, MRR@10, and NDCG@10.
-   Separate training, validation, and final test evaluation.
-   Best final test NDCG@10: **0.7472**.
-   Best final test Recall@10: **0.8616**.

## Final Test Results

The final benchmark was run on the **300 queries in SciFact's test
split**. The model and ranking configuration were developed using the
training split and validation split; the final test split was reserved
for the final evaluation.

  --------------------------------------------------------------------------
  Method                     Recall@10             MRR@10            NDCG@10
  ----------------- ------------------ ------------------ ------------------
  BM25                          0.7740             0.6186             0.6519

  Dense                         0.7833             0.6047             0.6451

  Hybrid (BM25 +                0.8059             0.6505             0.6841
  Dense + RRF)                                            

  Hybrid +                      0.8172             0.6582             0.6901
  Cross-Encoder                                           

  **Hybrid +                **0.8616**         **0.7175**         **0.7472**
  Cross-Encoder +                                         
  LambdaMART**                                            
  --------------------------------------------------------------------------

**Final test candidate Recall@100: 0.9577**

Candidate Recall@100 measures the proportion of test queries for which
at least one relevant document appears in the hybrid system's top 100
candidates. It describes the candidate-generation stage, before
reranking.

### Improvement over Cross-Encoder

  Metric        Cross-Encoder   LambdaMART   Absolute gain
  ----------- --------------- ------------ ---------------
  Recall@10            0.8172   **0.8616**         +0.0444
  MRR@10               0.6582   **0.7175**         +0.0593
  NDCG@10              0.6901   **0.7472**         +0.0571

The relative improvements over the Cross-Encoder are approximately:

-   Recall@10: **5.43%**
-   MRR@10: **9.01%**
-   NDCG@10: **8.27%**

These are relative percentage improvements, not percentage-point gains.

## Validation Results

LambdaMART was trained using query groups from the SciFact training
split, with a query-level 80/20 training/validation split
(`random_state=42`).

  --------------------------------------------------------------------------
  Method                     Recall@10             MRR@10            NDCG@10
  ----------------- ------------------ ------------------ ------------------
  Hybrid RRF                    0.8287             0.6607             0.6950

  Hybrid +                      0.8390             0.6731             0.7073
  Cross-Encoder                                           

  **Hybrid +                **0.8688**         **0.7428**         **0.7621**
  Cross-Encoder +                                         
  LambdaMART**                                            
  --------------------------------------------------------------------------

Additional validation details:

-   Validation queries: **162**
-   Candidate Recall@100: **0.9537**
-   Best LambdaMART iteration: **165**
-   Best validation NDCG@10 reported by LightGBM: **0.799052**
-   Model artifact: `models/ltr_ranker.joblib`

The LightGBM validation NDCG shown during training and the project's
separately calculated NDCG@10 are not necessarily identical: they are
produced by different evaluation implementations and should not be
treated as interchangeable.

## Earlier Retrieval and Reranking Experiments

The initial retrieval experiments used the 809 queries in the SciFact
training qrels file.

  Method                     Recall@10   MRR@10   NDCG@10
  ------------------------ ----------- -------- ---------
  BM25                          0.7837   0.6242    0.6584
  Dense                         0.7856   0.6261    0.6602
  Hybrid (RRF)                  0.8182   0.6608    0.6940
  Hybrid + Cross-Encoder        0.8336   0.6811    0.7132

Additional reranking result:

-   Candidate Recall@100: **0.9528**
-   Queries evaluated: **809**

These results are development-split experiment results, not the final
test benchmark. The final test table above is the appropriate result to
use when reporting held-out performance.

## Feature Importance

The LightGBM feature-importance experiment reported **split-count
importance**:

  Feature                 Split count
  --------------------- -------------
  document_length               1,140
  cross_encoder_score             731
  rrf_score                       533
  dense_score                     491
  bm25_score                      453
  title_overlap_ratio             396
  dense_rank                      381
  query_length                    353
  bm25_rank                       352
  title_overlap                   120

Split count indicates how often a feature was used to split decision
trees. It does **not** directly measure causal importance, direction of
effect, or the improvement in ranking quality caused by that feature.
Correlated features can also share or substitute for importance.
Permutation importance and feature ablation are planned follow-up
experiments.

------------------------------------------------------------------------

## How It Works

``` text
                         User Query
                              |
                 +------------+------------+
                 |                         |
           BM25 Retrieval            Dense Retrieval
            (rank-bm25)            (Sentence Transformer)
                 |                         |
                 |                    FAISS Index
                 |                         |
                 +------------+------------+
                              |
                    Reciprocal Rank Fusion
                         (RRF, k=60)
                              |
                    Top 100 Candidates
                              |
                     Cross-Encoder Scoring
                              |
                  Feature Extraction (10)
                              |
                    LightGBM LambdaMART
                              |
                       Ranked Results
```

### 1. BM25 Retrieval

BM25 provides lexical retrieval based on query terms and document term
statistics. The implementation uses `rank-bm25` and indexes the
concatenation of each document's title and text.

### 2. Dense Retrieval

The Sentence Transformer encodes documents and queries into
384-dimensional embeddings using
`sentence-transformers/all-MiniLM-L6-v2`.

-   Document embeddings are normalized.
-   FAISS `IndexFlatIP` is used for nearest-neighbour search.
-   Since embeddings are normalized, inner product ranking is equivalent
    to cosine-similarity ranking.

### 3. Hybrid Retrieval with Reciprocal Rank Fusion

BM25 and dense retrieval each return up to 100 candidates. RRF combines
their rankings using:

\[ RRF(d) = `\sum`{=tex}\_{r `\in `{=tex}R}
`\frac{1}{k + rank_r(d)}`{=tex} \]

where `k = 60`, and `rank_r(d)` is the rank of document `d` in a
retriever's result list. A document missing from a retriever's list
contributes no score from that retriever.

The fused ranking produces the candidate set for reranking.

### 4. Cross-Encoder Reranking

The Cross-Encoder scores each query-document pair jointly. Unlike a
bi-encoder, it processes the query and document together, allowing
token-level interactions to influence the relevance score.

Model: `cross-encoder/ms-marco-MiniLM-L-6-v2`

The model scores all 100 hybrid candidates, after which candidates are
sorted by Cross-Encoder score.

### 5. LambdaMART Learning to Rank

A LightGBM `LGBMRanker` with the `lambdarank` objective learns to
combine retrieval and document features. It is trained using query
groups so that documents belonging to the same query are ranked relative
to one another.

The model uses the following 10 features:

  -----------------------------------------------------------------------
  Feature                             Description
  ----------------------------------- -----------------------------------
  `bm25_score`                        BM25 retrieval score

  `dense_score`                       Dense retrieval similarity score

  `rrf_score`                         Reciprocal Rank Fusion score

  `cross_encoder_score`               Cross-Encoder query-document score

  `bm25_rank`                         Document's BM25 rank

  `dense_rank`                        Document's dense retrieval rank

  `title_overlap`                     Number of unique query tokens
                                      overlapping with title tokens

  `title_overlap_ratio`               Title overlap divided by the number
                                      of unique query tokens

  `document_length`                   Number of tokens in title plus
                                      document text

  `query_length`                      Number of unique query tokens
  -----------------------------------------------------------------------

The saved model is `models/ltr_ranker.joblib`. The artifact contains the
trained LightGBM model and the feature-name list.

------------------------------------------------------------------------

## Dataset

**Dataset:** [SciFact](https://github.com/allenai/scifact), distributed
through the [BEIR benchmark](https://github.com/beir-cellar/beir).

SciFact is a scientific claim-verification and information-retrieval
dataset. Queries represent scientific claims, and relevant documents
provide evidence related to those claims.

### Dataset files

  File                Purpose
  ------------------- -------------------------------------------
  `corpus.jsonl`      Scientific document collection
  `queries.jsonl`     Query/claim text
  `qrels/train.tsv`   Training/development relevance judgements
  `qrels/test.tsv`    Held-out test relevance judgements

### Dataset statistics

  Property                                 Value
  ------------------------------- --------------
  Corpus documents                         5,183
  Total queries                            1,109
  Training qrels queries                     809
  Test qrels queries                         300
  Training relevance judgements              919
  Test relevance judgements                  339
  Average document length           201.81 words
  Average query length               12.38 words
  Relevance labels                  Binary (0/1)

The training and test qrels have no query overlap. The test split was
kept separate from model fitting and validation.

**Evaluation note:** The qrels contain judged relevant documents. As is
common in benchmark evaluation, candidate documents without a positive
qrel are treated as non-relevant by the evaluation code. This can
introduce some uncertainty because an unjudged document is not
necessarily truly irrelevant.

------------------------------------------------------------------------

## Models and Libraries

  ------------------------------------------------------------------------------------------
  Component               Model / Library                            Role
  ----------------------- ------------------------------------------ -----------------------
  Keyword retrieval       `rank-bm25`                                BM25 indexing and
                                                                     retrieval

  Text embeddings         `sentence-transformers/all-MiniLM-L6-v2`   Dense query/document
                                                                     representations

  Vector search           FAISS (`IndexFlatIP`)                      Similarity search over
                                                                     document embeddings

  Hybrid fusion           Custom RRF implementation                  Combines BM25 and dense
                                                                     rankings

  Neural reranking        `cross-encoder/ms-marco-MiniLM-L-6-v2`     Query-document
                                                                     relevance scoring

  Learning to rank        LightGBM `LGBMRanker`                      LambdaMART ranking
                                                                     model

  Model persistence       `joblib`                                   Saves the trained
                                                                     ranker
  ------------------------------------------------------------------------------------------

### Main configuration

  Setting                            Value
  ---------------------------------- ------------------------------------------
  Dense embedding model              `sentence-transformers/all-MiniLM-L6-v2`
  Cross-Encoder model                `cross-encoder/ms-marco-MiniLM-L-6-v2`
  Embedding dimension                384
  FAISS index                        `IndexFlatIP`
  RRF constant (`rrf_k`)             60
  Candidate count (`candidate_k`)    100
  LambdaMART objective               `lambdarank`
  LambdaMART estimators              500 maximum
  Learning rate                      0.05
  Number of leaves                   31
  L2 regularization (`reg_lambda`)   1.0
  Early stopping rounds              30
  Best iteration                     165
  Train/validation query split       80/20
  Split random state                 42
  Label gain                         `[0, 1]`

------------------------------------------------------------------------

## Project Structure

The following tree documents the project files and directories used by
the experiments. Some directories may contain additional files as
development continues.

``` text
neural_search_engine/
│
├── datasets/
│   └── scifact/
│       ├── corpus.jsonl
│       ├── queries.jsonl
│       └── qrels/
│           ├── train.tsv
│           └── test.tsv
│
├── experiments/
│   ├── evaluate_bm25.py
│   ├── evaluate_dense.py
│   ├── evaluate_hybrid.py
│   ├── evaluate_reranker.py
│   ├── train_ltr.py
│   ├── evaluate_ltr.py
│   └── feature_importance.py
│
├── src/
│   ├── retrieval/
│   │   ├── bm25.py
│   │   ├── dense.py
│   │   ├── hybrid.py
│   │   └── reranker.py
│   │
│   ├── evaluation/
│   │   └── metrics.py
│   │
│   └── ranking/
│       └── feature_builder.py
│
├── models/
│   └── ltr_ranker.joblib
│
├── notebooks/
│
├── .venv/
│
├── download_dataset.py
└── README.md
```

### Directory and file descriptions

#### `datasets/`

Contains the SciFact dataset used in the experiments.

-   `scifact/corpus.jsonl`: document IDs, titles, and document text.
-   `scifact/queries.jsonl`: query IDs and query text.
-   `scifact/qrels/train.tsv`: training/development relevance
    judgements.
-   `scifact/qrels/test.tsv`: held-out test relevance judgements.

#### `src/retrieval/`

Contains the retrieval and reranking components.

-   `bm25.py`: loads the corpus, tokenizes text, builds the BM25 index,
    and returns ranked documents.
-   `dense.py`: encodes documents and queries, builds the FAISS index,
    and retrieves nearest neighbours.
-   `hybrid.py`: combines BM25 and dense rankings using Reciprocal Rank
    Fusion.
-   `reranker.py`: scores query-document pairs with the Cross-Encoder
    and sorts candidates by score.

#### `src/ranking/`

Contains learning-to-rank feature construction.

-   `feature_builder.py`: extracts the ten features used by LambdaMART
    for each query-document candidate pair.

#### `src/evaluation/`

Contains evaluation utilities.

-   `metrics.py`: implements Recall@K, MRR@K, and NDCG@K using binary
    relevance judgements.

#### `experiments/`

Contains scripts for running and comparing experiments.

-   `evaluate_bm25.py`: evaluates BM25 retrieval.
-   `evaluate_dense.py`: evaluates dense retrieval.
-   `evaluate_hybrid.py`: evaluates hybrid retrieval.
-   `evaluate_reranker.py`: compares hybrid retrieval with and without
    Cross-Encoder reranking.
-   `train_ltr.py`: prepares query-grouped training and validation data,
    trains LambdaMART, and saves the model.
-   `evaluate_ltr.py`: loads the trained ranker and evaluates all
    ranking approaches on the held-out test split.
-   `feature_importance.py`: reports LightGBM feature split-count
    importance.

#### `models/`

Stores trained model artifacts.

-   `ltr_ranker.joblib`: serialized LambdaMART ranker and its
    feature-name metadata.

#### `notebooks/`

Reserved for exploratory data analysis, experiments, visualizations, and
error analysis.

#### `.venv/`

Local Python virtual environment. It should not be committed to version
control.

#### `download_dataset.py`

Downloads and prepares the dataset. Keep dataset download/setup logic
separate from retrieval and ranking implementation.

------------------------------------------------------------------------

## Evaluation Metrics

All reported ranking metrics use a cutoff of 10.

### Recall@10

Measures the fraction of all known relevant documents retrieved within
the top 10 results.

\[ Recall@10 =
`\frac{\text{Relevant documents in top 10}}{\text{Total relevant documents}}`{=tex}
\]

Higher is better. Recall focuses on finding relevant documents.

### Mean Reciprocal Rank (MRR@10)

Measures how early the first relevant result appears.

\[ RR@10 = `\frac{1}{\text{Rank of first relevant result}}`{=tex} \]

MRR@10 is the mean reciprocal rank across evaluated queries. A query
with no relevant result in the top 10 receives zero.

Higher is better. MRR rewards placing the first relevant result near the
top.

### Normalized Discounted Cumulative Gain (NDCG@10)

Measures ranking quality while accounting for the positions of relevant
documents and normalizing against the ideal ranking.

For binary relevance:

\[ DCG@10 = `\sum`{=tex}\_{i=1}\^{10}`\frac{rel_i}{\log_2(i+1)}`{=tex}
\]

\[ NDCG@10 = `\frac{DCG@10}{IDCG@10}`{=tex} \]

Higher is better. NDCG rewards systems that place more relevant
documents near the top.

------------------------------------------------------------------------

## Reproducing the Experiments

### 1. Clone the repository

``` bash
git clone <repository-url>
cd neural_search_engine
```

### 2. Create and activate a virtual environment

Windows:

``` powershell
python -m venv .venv
.venv\Scripts\activate
```

Linux/macOS:

``` bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

Install the project dependencies used by the implementation:

``` bash
pip install beir pandas numpy matplotlib jupyter
pip install rank-bm25 nltk
pip install sentence-transformers faiss-cpu
pip install lightgbm scikit-learn joblib
```

Depending on your Python, operating system, and hardware, PyTorch may
need to be installed separately using the appropriate command from the
official PyTorch installation selector.

### 4. Download the dataset

If using the supplied dataset download script:

``` bash
python download_dataset.py
```

Verify that the SciFact corpus, queries, and qrels files are present
under `datasets/scifact/`.

### 5. Run the retrieval experiments

``` bash
python experiments/evaluate_bm25.py
python experiments/evaluate_dense.py
python experiments/evaluate_hybrid.py
python experiments/evaluate_reranker.py
```

### 6. Train LambdaMART

``` bash
python experiments/train_ltr.py
```

This creates:

``` text
models/ltr_ranker.joblib
```

### 7. Evaluate on the held-out test split

``` bash
python experiments/evaluate_ltr.py
```

This script evaluates BM25, Dense, Hybrid, Cross-Encoder, and LambdaMART
using the test qrels.

The final test results in this README correspond to the reported run on
300 test queries. Re-running the experiments may produce small
differences if package versions, model versions, hardware, or
configuration change.

------------------------------------------------------------------------

## Implementation Details

### Candidate generation

The hybrid retriever obtains up to 100 candidates from BM25 and up to
100 from dense retrieval. RRF fuses the rankings and returns the top 100
unique documents for downstream reranking.

### Cross-Encoder scoring

The Cross-Encoder scores every candidate in the hybrid candidate set.
The score is a model relevance score, not a calibrated probability.

### LambdaMART training

The training script creates candidate features per query and uses
query-group sizes to preserve ranking groups for LightGBM.

Training details from the recorded run:

-   809 training/development queries were split into 647 training
    queries and 162 validation queries.
-   619 training query groups contained at least one relevant document
    among the retrieved candidates; 28 groups were skipped for training.
-   155 validation query groups contained at least one relevant
    candidate; 7 groups had no positive candidate.
-   Early stopping selected iteration 165.
-   The validation model was saved to `models/ltr_ranker.joblib`.

The held-out test evaluation used this saved model without fitting on
test qrels.

------------------------------------------------------------------------

## Current Limitations and Notes

-   **Candidate-generation ceiling:** a reranker cannot retrieve a
    relevant document that is absent from the candidate set. Test
    candidate Recall@100 is 0.9577.
-   **Benchmark scope:** the current evaluation is on SciFact.
    Performance on other scientific domains or general-purpose search
    datasets has not yet been established.
-   **Cross-Encoder domain:** the selected Cross-Encoder was trained on
    MS MARCO, not specifically on SciFact.
-   **Judgement incompleteness:** unjudged documents are treated as
    non-relevant by the evaluation implementation.
-   **Feature importance:** current importance is split-count
    importance, not permutation importance or causal attribution.
-   **Model training data:** the saved LambdaMART artifact was trained
    on the training portion of the 80/20 split (619 usable query
    groups), with validation used for early stopping. It was not
    refitted on all 809 training queries.
-   **Reproducibility:** record dependency versions and model revisions
    when preparing a formal paper or benchmark release.

------------------------------------------------------------------------

## Roadmap

-   [ ] Feature ablation experiments to measure the contribution of each
    feature group.
-   [ ] Permutation importance and ranking error analysis.
-   [ ] Cache document embeddings and persist the FAISS index.
-   [ ] Build a FastAPI backend for search requests.
-   [ ] Build a React frontend for query input and ranked result
    display.
-   [ ] Add result explanations and score inspection.
-   [ ] Add experiment configuration/version tracking.
-   [ ] Evaluate on an additional retrieval benchmark.
-   [ ] Deploy the search application.

------------------------------------------------------------------------

## Acknowledgements

-   [SciFact](https://github.com/allenai/scifact) for the scientific
    claim verification dataset.
-   [BEIR](https://github.com/beir-cellar/beir) for the information
    retrieval benchmark framework.
-   [Sentence Transformers](https://www.sbert.net/) for dense retrieval
    and Cross-Encoder models.
-   [FAISS](https://github.com/facebookresearch/faiss) for efficient
    vector similarity search.
-   [LightGBM](https://lightgbm.readthedocs.io/) for LambdaMART learning
    to rank.

------------------------------------------------------------------------

*This README documents the current research and implementation state.
Update the project structure, dependency versions, and roadmap as the
application and further experiments are completed.*

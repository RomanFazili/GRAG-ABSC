# Graph-Based RAG for Aspect-Based Sentiment Classification

Code and data for the paper **"Graph-Based RAG for Aspect-Based Sentiment Classification"** by Roman Fazili, Fabian Stiebing, Mink Tilstra and Flavius Frasincar (Erasmus University Rotterdam).

The project asks whether **structured domain knowledge, in the form of an OWL ontology, helps LLMs classify aspect sentiment** when you put that knowledge straight into the prompt. Given a sentence and a target aspect, the model has to answer `positive`, `negative` or `neutral`. We compare:

- **Ontology injection strategy**: no ontology, the **full** ontology, or a **partial** ontology. The partial version is an aspect-specific subgraph retrieved with SPARQL (graph-based RAG).
- **Ontology verbalization**: **RDF/XML**, **N3** or **N-Triples**.
- **In-context demonstrations**: zero-shot, or few-shot with 3 demonstrations picked by **BM25** (lexical) or **SimCSE** (semantic).

We evaluate four open LLMs (Llama-3.2-3B-Instruct, Gemma-4-E4B-it, Llama-3.1-8B-Instruct and Gemma-3-12B-it) on the **SemEval 2015 and 2016 restaurant** datasets, using the weighted F1-score.

---

## Key findings

- **Whether injection helps depends on model size.** Long prompts overwhelm the smaller models (3B–8B). They score best with a plain zero-shot prompt that has no ontology and no demonstrations.
- **Larger models can use the extra context.** Gemma-3-12B-it reaches its best score (**91.3 weighted F1** on average, against a 90.9 baseline) with a **partial ontology plus BM25 demonstrations**. Verbose, explicitly structured formats (RDF/XML, N-Triples) work best for it.
- **Partial beats full injection in almost every case.** Retrieving only the relevant subgraph cuts out noise and shortens the prompt.
- **Smaller models prefer compact verbalizations** (N3). Larger models get more out of the verbose ones.

Average weighted F1 (%), averaged over datasets and ontology formats:

| Model | No ontology (0-shot / BM25 / SimCSE) | Partial (0-shot / BM25 / SimCSE) | Full (0-shot / BM25 / SimCSE) |
|---|---|---|---|
| Llama-3.2-3B-Instruct | **87.3** / 78.0 / 78.7 | 84.0 / 80.1 / 80.6 | 85.3 / 80.1 / 81.1 |
| Gemma-4-E4B-it | **91.1** / 90.6 / 90.7 | 88.8 / 88.7 / 88.7 | 88.4 / 88.0 / 88.4 |
| Llama-3.1-8B-Instruct | **90.9** / 90.4 / 89.6 | 89.4 / 89.4 / 88.4 | 89.5 / 88.3 / 87.9 |
| Gemma-3-12B-it | 90.9 / 90.9 / 90.8 | 90.2 / **91.3** / 91.1 | 90.9 / 90.9 / 90.7 |

The paper's appendix breaks the results down per dataset and per format.

---

## Repository structure

```
.
├── main.py                    # Experiment runner: builds prompts, queries the LLM, writes metrics
├── prompt_builder.py          # Assembles prompts (instruction, ontology, demonstrations, input)
├── ontology_retriever.py      # SPARQL-based partial ontology retrieval (graph-based RAG)
├── sentence_retriever.py      # Demonstration selection: BM25, SimCSE (+ experimental graph-based)
├── data_set.py                # SemEval XML loader (sentences, aspects, categories, polarities)
├── data_set_ontology.py       # OWL loader (owlready2 + rdflib graph for SPARQL)
├── enums.py                   # Polarity, ontology selection method/format, demo selection method
├── requirements.txt
├── .env.example               # Template for paths, Hugging Face token and LLM endpoint
├── Data/
│   ├── Raw SemEval data/              # Original SemEval 2014/2015/2016 XML files
│   ├── Preprocessed SemEval Data/     # Cleaned train/test sets used in the experiments
│   ├── Domain ontologies/             # Restaurant ontology (RDF/XML, N3, N-Triples)
│   └── data pre-processing v2.py      # Preprocessing script
└── Results/
    ├── final_results_*.jsonl          # Raw evaluation output per model/run
    ├── results_formatting.py          # Aggregates results → LaTeX tables by ontology format
    ├── demo_selection_averages.py     # Aggregates results → LaTeX tables by demo selection
    └── *.tex                          # Generated LaTeX tables
```

---

## Method

### Data and preprocessing

The datasets are SemEval 2015 and SemEval 2016 (restaurant domain). The repo also holds SemEval 2014 restaurant/laptop data, converted to the 2015/16 XML format, for further experiments. `Data/data pre-processing v2.py` does the following:

1. Removes opinions with implicit aspects (`target="NULL"`) and opinions with `conflict` polarity.
2. Removes training sentences that also appear in the test set, to prevent leakage.
3. Groups duplicate opinions within a sentence by `(target, category)`. Groups with conflicting polarities are dropped, and same-polarity duplicates are collapsed into one opinion.
4. Drops sentences that have no opinions left.

| Dataset | Train pos / neg / neu | Test pos / neg / neu | Total |
|---|---|---|---|
| SemEval 2015 (R) | 75.29% / 21.89% / 2.81% | 59.13% / 34.67% / 6.20% | 1876 |
| SemEval 2016 (R) | 70.14% / 26.02% / 3.83% | 74.31% / 20.77% / 4.92% | 2529 |

### Domain ontology

The restaurant ontology comes from Schouten et al. (2017): 386 classes, 749 lexicalizations, depth 5, in OWL DL. Classes stand for aspects, sentiments or both (e.g. `SustenanceNegativeProperty`). They carry `aspect` annotations such as `FOOD#QUALITY` and `lex` annotations such as `"lukewarm"`.

### Partial ontology retrieval (graph-based RAG)

`OntologyRetriever.verbalize(aspect_category)` builds an aspect-specific subgraph by combining the results of three SPARQL `CONSTRUCT` queries:

1. **General sentiment classes.** `GenericPositive/NegativeAction` and `GenericPositive/NegativePropertyMention`, with all their subclasses and superclasses. This part does not depend on the aspect.
2. **Aspect-related classes.** The class annotated with the target aspect category is found and followed up to its pivot directly under `EntityMention`. From there, every descendant that also sits under `Positive`, `Negative` or `Neutral` is collected.
3. **Intersection classes.** These are anonymous `owl:intersectionOf` classes under `Positive`/`Negative` that combine an aspect with a sentiment, for example "cold" being good for beer but bad for pizza. Each is included with its full RDF member list.

Subgraphs are cached per aspect category. The selected graph (partial or full) is serialized with rdflib in the requested format (`xml`, `n3` or `nt`) and inserted into the prompt.

### Demonstration selection

- **BM25.** `rank_bm25.BM25Okapi` over the training sentences, with lowercase alphanumeric tokenization.
- **SimCSE.** Cosine similarity between `princeton-nlp/unsup-simcse-bert-base-uncased` embeddings.
- **Graph-based (experimental, off by default).** Each sentence is mapped to the ontology classes whose `lex` occurs in it, plus their direct named superclasses. Sentences are then ranked by Jaccard similarity. It is implemented in `sentence_retriever.py` but commented out of `DemonstrationSelectionMethod`, and the paper does not report it.

Each retrieved sentence adds one demonstration per annotated aspect, in the form `Sentence / Target Aspect / Polarity`.

### Prompt

Six prompt layouts were tested; the selected one is `PromptBuilder._build_prompt`. It puts an instruction first, then the optional ontology, then the optional examples, then the sentence and aspect. It ends with the instruction to answer with exactly one word: `positive`, `negative` or `neutral`.

### Evaluation

Every `(sentence, aspect)` pair is classified individually with `max_tokens=1`. Any answer that is not a valid polarity is retried up to 3 times. Metrics come from `sklearn.metrics.classification_report`, and the paper reports the **weighted F1-score** because the classes are imbalanced, with neutral being rare.

---

## Getting started

### Requirements

- Python **3.11+** (the code uses `enum.StrEnum` and `X | None` type syntax)
- An **OpenAI-compatible chat completions endpoint** serving the model you want to evaluate, such as a local [vLLM](https://github.com/vllm-project/vllm) server or another hosted provider. Full ontology injection produces long prompts, so the server needs a large enough context window.

### Installation

```bash
git clone https://github.com/RomanFazili/GRAG-ABSC.git
cd GRAG-ABSC
pip install -r requirements.txt
```

### Configuration

Copy `.env.example` to `.env` and fill it in:

```bash
cp .env.example .env
```

| Variable | Purpose |
|---|---|
| `PATH_TO_RAW_SEMEVAL_*` | Raw SemEval XML files (preprocessing input) |
| `PATH_TO_PREPROCESSED_SEMEVAL_*` | Preprocessed XML files (preprocessing output, experiment input) |
| `PATH_TO_RESTAURANT_ONTOLOGY` | Path to `Data/Domain ontologies/restaurant.owl` |
| `HF_TOKEN` | Hugging Face token (for downloading the SimCSE model / gated models) |
| `OPEN_AI_BASE_URL` | Base URL of the OpenAI-compatible endpoint, e.g. `http://localhost:8000/v1` |
| `OPEN_AI_API_KEY` | API key for that endpoint |

Preprocessed datasets are already in `Data/Preprocessed SemEval Data/`. You can point the `PATH_TO_PREPROCESSED_*` variables straight at those files and skip preprocessing.

### 1. (Optional) Preprocess the data

```bash
python "Data/data pre-processing v2.py"
```

This reads every raw dataset listed in `.env`, applies the cleaning steps above and writes the preprocessed XML.

### 2. Serve a model

Example using vLLM:

```bash
vllm serve meta-llama/Llama-3.2-3B-Instruct --port 8000
```

The models used in the paper are `meta-llama/Llama-3.2-3B-Instruct`, `google/gemma-4-E4B-it`, `meta-llama/Llama-3.1-8B-Instruct` and `google/gemma-3-12b-it`.

### 3. Run the experiments

In `main.py`, set `model` to the name of the served model and list the `(test, train, ontology)` paths to evaluate in `domains`. Then run:

```bash
python main.py
```

For each domain, the script runs the zero-shot configurations once and the 3-shot configurations once per demonstration selection method. Each of those is combined with no, partial and full ontology injection, and for partial and full with every `OntologyFormat`. Jobs are sorted by prompt to make the most of the server's KV/prefix cache and are sent concurrently.

Each configuration appends one JSON line to `final_results.jsonl` in the working directory. The line holds the full classification report and the configuration (model, paths, demonstration method, ontology method, format, `top_k`).

> **Note:** `OntologyFormat` also defines `TURTLE`, so `main.py` runs Turtle as a fourth format too. The paper reports only RDF/XML, N3 and N-Triples. Remove `TURTLE` from the loop or the enum if you want to reproduce exactly the paper's grid.

### 4. Build the result tables

```bash
python Results/results_formatting.py       # averages per ontology selection method and format
python Results/demo_selection_averages.py  # averages per demonstration selection method
```

Both scripts read the `final_results_*.jsonl` files in `Results/` and write LaTeX tables (`*.tex`).

---

## Using the components directly

```python
from data_set import DataSet
from data_set_ontology import DataSetOntology
from ontology_retriever import OntologyRetriever
from sentence_retriever import SentenceRetriever
from prompt_builder import PromptBuilder
from enums import DemonstrationSelectionMethod, OntologySelectionMethod, OntologyFormat

train = DataSet("Data/Preprocessed SemEval Data/SemEval15_Restaurants_Train.xml")
ontology_retriever = OntologyRetriever(DataSetOntology("Data/Domain ontologies/restaurant.owl"))
sentence_retriever = SentenceRetriever(train, ontology_retriever.data_set_ontology.get_rdflib_graph())

# Aspect-specific subgraph and its share of the full ontology
subgraph = ontology_retriever.verbalize("FOOD#QUALITY")
print(ontology_retriever.relative_verbalized_graph_size("FOOD#QUALITY"))

prompt = PromptBuilder.build_prompt(
    input_sentence="The pizza was cold but the beer was great.",
    aspect="pizza",
    aspect_category="FOOD#QUALITY",
    demonstration_selection_method=DemonstrationSelectionMethod.BM25,
    top_k=3,
    sentence_retriever=sentence_retriever,
    ontology_retriever=ontology_retriever,
    ontology_selection_method=OntologySelectionMethod.Partial,
    ontology_format=OntologyFormat.XML,
)
print(prompt)
```

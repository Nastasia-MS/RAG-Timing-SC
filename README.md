# Breaking RAGCache: Timing Side-Channels in Knowledge-Cached RAG Systems

**Research project demonstrating timing side-channel vulnerabilities in Retrieval-Augmented Generation (RAG) systems with document-level caching.**

---

## Overview

This repository contains the implementation and experimental code for our research on timing side-channels in RAG systems that employ knowledge-tree-based document caching (inspired by RAGCache). We demonstrate four attacks that exploit cache hit/miss timing differences to infer sensitive information about document access patterns in multi-tenant deployments.

## Attack Overview

| Attack | Objective | Success Rate |
|--------|-----------|--------------|
| **Attack 1: Cache Hit/Miss Detection** | Determine if specific documents were accessed | AUC = 1.00 |
| **Attack 2: Sequence Complexity Inference** | Infer number of documents in query | MAE = 0.08 docs |
| **Attack 3: Document Access Detection** | Identify which documents victim accessed | P@3 = 1.00 |
| **Attack 4: Document Order Detection** | Determine exact document access order | Top-1 Acc = 1.00 |

---

## Repository Structure

```
├── rag_cache_system.py              # RAGCache-inspired prototype implementation
├── knowledge_tree.py                # Prefix tree structure for document caching
├── arxiv_document_loader.py         # Load arXiv papers as RAG documents
├── download_arxiv_dataset.py        # Download 400 papers from arXiv API
├── experiment_ragcache_timing.py    # Original synthetic experiments
├── experiment_ragcache_timing2.py   # Experiments with real arXiv papers
├── LICENSE
└── README.md
```

---

## Installation

### Setup

```bash
# Clone the repository
git clone https://github.com/Nastasia-MS/RAG-Timing-SC.git
cd RAG-Timing-SC

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Requirements

```txt
arxiv
torch>=2.0.0
transformers>=4.35.0
sentence-transformers
numpy
scipy
matplotlib
```

---

## Usage

### 1. Download Dataset

Download 400 arXiv papers (100 from each category: cs.CR, cs.AI, cs.DB, cs.NI):

```bash
python download_arxiv_dataset.py
```

This creates `arxiv_papers.json` with paper metadata and abstracts.

### 2. Run Experiments

#### Run all four attacks with real arXiv papers:

```bash
python experiment_ragcache_timing2.py
```

**Output:**
- Timing statistics for each attack
- 4 PNG graphs saved to working directory
- Statistical significance tests (t-tests, p-values)

---

## Dataset

Our experiments use a corpus of **400 academic papers** from arXiv.org:

| Category | Full Name | Papers | Avg Words |
|----------|-----------|--------|-----------|
| cs.CR | Cryptography and Security | 100 | ~180 |
| cs.AI | Artificial Intelligence | 100 | ~180 |
| cs.DB | Databases | 100 | ~180 |
| cs.NI | Networking & Internet Architecture | 100 | ~180 |

Each document consists of the paper's title and abstract (150-320 words), providing realistic document lengths and technical content similar to production RAG systems.

---

## License

This project is licensed under the MIT License - see [LICENSE](LICENSE) file for details.

---

## Contact

**Nastasia Maldei-Stumm**  
The University of Texas at Austin  
n.maldeistumm@utexas.edu

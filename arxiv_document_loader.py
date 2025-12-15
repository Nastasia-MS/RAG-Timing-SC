"""
Load arXiv papers as documents for RAG experiments.
"""

import json
from pathlib import Path
from typing import List, Tuple


class ArxivDocumentLoader:
    
    def __init__(self, json_file="arxiv_papers.json"):
        self.json_file = Path(json_file)
        self.papers = self._load_papers()
        self.categories = self._organize_by_category()
    
    def _load_papers(self):
        if not self.json_file.exists():
            raise FileNotFoundError(
                f"{self.json_file} not found. Run download_arxiv_dataset.py first."
            )
        
        with open(self.json_file, 'r', encoding='utf-8') as f:
            papers = json.load(f)
        
        print(f"Loaded {len(papers)} arXiv papers from {self.json_file}")
        return papers
    
    def _organize_by_category(self):
        categories = {}
        for paper in self.papers:
            cat = paper['category']
            if cat not in categories:
                categories[cat] = []
            categories[cat].append(paper)
        return categories
    
    def get_documents_by_category(self, category: str, count: int = 100) -> List[Tuple[str, str]]:
        if category not in self.categories:
            raise ValueError(f"Category {category} not found. Available: {list(self.categories.keys())}")
        
        papers = self.categories[category][:count]
        
        documents = []
        for paper in papers:
            doc_id = f"{paper['category']}_{paper['id']}"
            doc_text = f"{paper['title']} {paper['abstract']}"
            documents.append((doc_id, doc_text))
        
        return documents
    
    def get_mixed_documents(self, per_category: int = 100) -> List[Tuple[str, str]]:
        all_docs = []
        for category in self.categories.keys():
            docs = self.get_documents_by_category(category, per_category)
            all_docs.extend(docs)
        
        print(f"Retrieved {len(all_docs)} documents across {len(self.categories)} categories")
        return all_docs
    
    def get_document_stats(self):
        print("\nDataset Statistics:")
        print("=" * 70)
        
        for cat, papers in self.categories.items():
            word_counts = [p['word_count'] for p in papers]
            avg_words = sum(word_counts) / len(word_counts)
            print(f"{papers[0]['category_name']:40s}: {len(papers):3d} papers, "
                  f"avg {avg_words:.0f} words")
        
        total_papers = sum(len(papers) for papers in self.categories.values())
        all_word_counts = [p['word_count'] for p in self.papers]
        overall_avg = sum(all_word_counts) / len(all_word_counts)
        
        print(f"{'Total':40s}: {total_papers:3d} papers, "
              f"avg {overall_avg:.0f} words")
"""
Download arXiv papers for RAG timing experiments.
"""

import arxiv
import time
import json
from pathlib import Path


def download_arxiv_papers():
    categories = {
        'cs.CR': 'Cryptography and Security',
        'cs.AI': 'Artificial Intelligence', 
        'cs.DB': 'Databases',
        'cs.NI': 'Networking and Internet Architecture'
    }
    
    papers_per_category = 100
    all_papers = []
    
    for cat_id, cat_name in categories.items():
        print(f"\nDownloading {papers_per_category} papers from {cat_name} ({cat_id})...")
        
        search = arxiv.Search(
            query=f"cat:{cat_id}",
            max_results=papers_per_category,
            sort_by=arxiv.SortCriterion.SubmittedDate
        )
        
        category_papers = []
        for i, result in enumerate(search.results()):
            paper = {
                'id': result.entry_id.split('/')[-1],
                'title': result.title,
                'abstract': result.summary,
                'category': cat_id,
                'category_name': cat_name,
                'word_count': len(result.summary.split())
            }
            category_papers.append(paper)
            
            if (i + 1) % 20 == 0:
                print(f"  Downloaded {i + 1}/{papers_per_category}...")
            
            time.sleep(0.1)
        
        all_papers.extend(category_papers)
        print(f"  {len(category_papers)} papers from {cat_name}")
    
    output_file = Path("arxiv_papers.json")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(all_papers, f, indent=2, ensure_ascii=False)
    
    print(f"\nDownloaded {len(all_papers)} total papers")
    print(f"Saved to {output_file}")
    
    print("\nDataset Statistics:")
    print("-" * 70)
    for cat_id, cat_name in categories.items():
        cat_papers = [p for p in all_papers if p['category'] == cat_id]
        word_counts = [p['word_count'] for p in cat_papers]
        print(f"{cat_name:40s}: {len(cat_papers):3d} papers, "
              f"avg {sum(word_counts)/len(word_counts):.0f} words")
    
    return all_papers


if __name__ == "__main__":
    papers = download_arxiv_papers()
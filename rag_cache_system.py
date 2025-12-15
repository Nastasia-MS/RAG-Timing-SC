"""
Simplified RAGCache system for timing attack experiments.
Focuses on the core caching behavior that creates timing variance.
"""

import time
import torch
import numpy as np
from typing import List, Dict, Tuple
from transformers import AutoTokenizer, AutoModel
from knowledge_tree import KnowledgeTree


class SimpleRAGCache:
    """
    Simplified RAGCache implementation.
    """
    
    def __init__(self, model_name="facebook/opt-125m"):
        """
        Initialize with a small model for testing.
        Uses OPT-125M.
        """
        print(f"Loading model: {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        
        self.knowledge_tree = KnowledgeTree()
        
        self.stats = {
            'total_queries': 0,
            'cache_hits': 0,
            'cache_misses': 0,
            'avg_hit_time_ns': [],
            'avg_miss_time_ns': []
        }
        
        print(f"✓ Model loaded on {self.device}")
    
    def embed_document(self, text: str) -> torch.Tensor:
        """
        Compute embeddings for a document.
        """
        inputs = self.tokenizer(text, return_tensors="pt", 
                               padding=True, truncation=True, 
                               max_length=512)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        return outputs.last_hidden_state
    
    def query(self, query_text: str, retrieved_docs: List[Tuple[str, str]], 
              use_cache: bool = True) -> Dict:
        """
        Process a RAG query with caching.
        """
        start_time = time.perf_counter_ns()
        
        self.stats['total_queries'] += 1
        
        doc_sequence = [doc_id for doc_id, _ in retrieved_docs]
        
        if use_cache:
            cached_kv, cache_hit = self.knowledge_tree.retrieve_kv_cache(doc_sequence)
        else:
            cached_kv, cache_hit = None, False
        
        if cache_hit:
            # Cache hit: use cached KV tensors
            self.stats['cache_hits'] += 1
            kv_tensors = cached_kv
            cache_time = time.perf_counter_ns()
            cache_lookup_time_ns = cache_time - start_time
        else:
            # Cache miss: compute KV tensors from scratch
            self.stats['cache_misses'] += 1
            
            kv_tensors = []
            for doc_id, doc_text in retrieved_docs:
                doc_kv = self.embed_document(doc_text)
                kv_tensors.append(doc_kv)
            
            if use_cache:
                self.knowledge_tree.cache_kv_tensors(doc_sequence, kv_tensors)
            
            cache_time = time.perf_counter_ns()
            cache_lookup_time_ns = cache_time - start_time

        generation_start = time.perf_counter_ns()
        
        time.sleep(0.001)
        
        generation_end = time.perf_counter_ns()
        generation_time_ns = generation_end - generation_start
        
        total_time_ns = generation_end - start_time
        
        if cache_hit:
            self.stats['avg_hit_time_ns'].append(total_time_ns)
        else:
            self.stats['avg_miss_time_ns'].append(total_time_ns)
        
        return {
            'cache_hit': cache_hit,
            'cache_lookup_time_ns': cache_lookup_time_ns,
            'generation_time_ns': generation_time_ns,
            'total_time_ns': total_time_ns,
            'doc_sequence_length': len(doc_sequence),
            'tree_depth': self.knowledge_tree.get_path_depth(doc_sequence)
        }
    
    def get_stats(self) -> Dict:
        stats = self.stats.copy()
        
        if stats['avg_hit_time_ns']:
            stats['mean_hit_time_ms'] = np.mean(stats['avg_hit_time_ns']) / 1e6
        if stats['avg_miss_time_ns']:
            stats['mean_miss_time_ms'] = np.mean(stats['avg_miss_time_ns']) / 1e6
        
        stats['hit_rate'] = stats['cache_hits'] / max(stats['total_queries'], 1)
        
        return stats
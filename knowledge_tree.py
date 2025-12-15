"""
Knowledge Tree: Core data structure of RAGCache
Organizes document KV cache states in a prefix tree
"""

from dataclasses import dataclass
from typing import List, Optional, Dict, Tuple
import hashlib


@dataclass
class TreeNode:
    """
    Node in the knowledge tree.
    Each node represents a document in a sequence.
    """
    document_id: str
    kv_cache: Optional[any] = None  # Will store actual KV tensors
    parent: Optional['TreeNode'] = None
    children: Dict[str, 'TreeNode'] = None
    access_count: int = 0
    last_access_time: float = 0.0
    size_bytes: int = 0
    
    def __eq__(self, other):
        if not isinstance(other, TreeNode):
            return False
        return self.document_id == other.document_id

    
    def __hash__(self):
        return hash(self.document_id)


class KnowledgeTree:
    """
    Knowledge tree that stores document KV cache states.
    """
    
    def __init__(self, max_cache_size_bytes=50 * 1024 * 1024):
        self.root = TreeNode(document_id="<ROOT>")
        self.total_cached_bytes = 0
        self.max_cache_size_bytes = max_cache_size_bytes
        self.access_order = []
        self.node_registry = {}

    def _evict_lru(self):
        """Evict least recently used nodes when cache is full."""
        while self.total_cached_bytes > self.max_cache_size_bytes and self.access_order:
            lru_node = self.access_order.pop(0)  # Remove oldest
            
            if lru_node.kv_cache is not None:
                self.total_cached_bytes -= lru_node.size_bytes
                lru_node.kv_cache = None
                lru_node.size_bytes = 0
                print(f"  [EVICTION] Evicted {lru_node.document_id} "
                      f"(freed {lru_node.size_bytes/1024:.1f}KB, "
                      f"cache now {self.total_cached_bytes/1024/1024:.1f}MB)")
                
    def _update_lru(self, node: TreeNode):
        """Update LRU order: move node to end (most recently used)."""
        if node in self.access_order:
            self.access_order.remove(node)
        self.access_order.append(node)
        node.last_access_time = time.time()
        
    def find_or_create_path(self, doc_sequence: List[str]) -> Tuple[TreeNode, bool]:
        """
        Find existing path for document sequence, or create new nodes.
        
        Returns:
            (leaf_node, cache_hit): The final node and whether it was a cache hit
        """
        current = self.root
        cache_hit = True
        
        for doc_id in doc_sequence:
            if doc_id in current.children:
                # Cache hit - traverse existing node
                current = current.children[doc_id]
                current.access_count += 1
            else:
                # Cache miss - create new node
                new_node = TreeNode(
                    document_id=doc_id,
                    parent=current
                )
                current.children[doc_id] = new_node
                current = new_node
                cache_hit = False
        
        return current, cache_hit
    
    def get_path_depth(self, doc_sequence: List[str]) -> int:
        """
        Get depth of a document sequence in the tree.
        """
        current = self.root
        depth = 0
        
        for doc_id in doc_sequence:
            if doc_id in current.children:
                current = current.children[doc_id]
                depth += 1
            else:
                break
        
        return depth
    
    def cache_kv_tensors(self, doc_sequence: List[str], kv_cache: any):
        """
        Cache KV tensors for a document sequence.
        """
        node, _ = self.find_or_create_path(doc_sequence)
        
        if node.kv_cache is None:
            node.size_bytes = len(doc_sequence) * 1024 * 100  # ~100KB per doc
            self.total_cached_bytes += node.size_bytes
        
        if self.total_cached_bytes > self.max_cache_size_bytes:
            print(f"  [CACHE PRESSURE] {self.total_cached_bytes/1024/1024:.1f}MB / "
                  f"{self.max_cache_size_bytes/1024/1024:.1f}MB")
            self._evict_lru()
        
        node.kv_cache = kv_cache
        
        self._update_lru(node)

    def retrieve_kv_cache(self, doc_sequence: List[str]) -> Tuple[Optional[any], bool]:
        """
        Retrieve cached KV tensors for document sequence.
        
        Returns:
            (kv_cache, cache_hit)
        """
        node, cache_hit = self.find_or_create_path(doc_sequence)
        
        if cache_hit and node.kv_cache is not None:
            self._update_lru(node)
            return node.kv_cache, True
        else:
            return None, False
    
    def get_cache_stats(self) -> Dict:
        return {
            'total_cached_bytes': self.total_cached_bytes,
            'max_cache_size': self.max_cache_size_bytes,
            'utilization': self.total_cached_bytes / self.max_cache_size_bytes,
            'num_cached_nodes': len(self.access_order)
        }
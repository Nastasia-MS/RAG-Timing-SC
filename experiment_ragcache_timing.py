import time
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
from rag_cache_system import SimpleRAGCache


def generate_test_document(size_words: int, domain: str = "medical", seed: int = 0) -> str:
    """Generate synthetic document."""
    np.random.seed(seed)
    
    vocab = {
        "medical": ["patient", "diagnosis", "treatment", "symptoms", "clinical"],
        "legal": ["plaintiff", "defendant", "court", "statute", "contract"]
    }
    
    words = vocab.get(domain, vocab["medical"])
    doc = " ".join(np.random.choice(words, size=size_words))
    return doc


def experiment_1_cache_hit_vs_miss():
    print("\n" + "="*70)
    print("EXPERIMENT 1: Cache Hit vs Miss Timing")
    print("="*70 + "\n")
    
    rag_cache = SimpleRAGCache(model_name="facebook/opt-125m")
    
    docs = [
        ("doc1", generate_test_document(100, seed=1)),
        ("doc2", generate_test_document(100, seed=2)),
        ("doc3", generate_test_document(100, seed=3))
    ]
    
    cold_times = []
    for i in range(20):
        rag_cache_cold = SimpleRAGCache(model_name="facebook/opt-125m")
        result = rag_cache_cold.query("test query", docs, use_cache=True)
        cold_times.append(result['total_time_ns'])
        print(f"  Run {i+1}/20: {result['total_time_ns']/1e6:.2f}ms")
    
    cold_times = np.array(cold_times)
    
    rag_cache.query("test query", docs, use_cache=True)
    
    warm_times = []
    for i in range(20):
        result = rag_cache.query("test query", docs, use_cache=True)
        warm_times.append(result['total_time_ns'])
        print(f"  Run {i+1}/20: {result['total_time_ns']/1e6:.2f}ms (hit={result['cache_hit']})")
    
    warm_times = np.array(warm_times)
    
    cold_mean = np.mean(cold_times) / 1e6
    warm_mean = np.mean(warm_times) / 1e6
    
    print(f"\nCold (Cache Miss):")
    print(f"  Mean: {cold_mean:.2f} ms")
    print(f"  Std:  {np.std(cold_times)/1e6:.2f} ms")
    
    print(f"\nWarm (Cache Hit):")
    print(f"  Mean: {warm_mean:.2f} ms")
    print(f"  Std:  {np.std(warm_times)/1e6:.2f} ms")
    
    print(f"\nDifference: {cold_mean - warm_mean:.2f} ms ({((cold_mean-warm_mean)/cold_mean*100):.1f}%)")
    
    t_stat, p_value = stats.ttest_ind(cold_times, warm_times)
    print(f"\nT-test p-value: {p_value:.6f}")
    
    if p_value < 0.01:
        return True
    else:
        return False


def experiment_2_tree_depth_timing():
    """
    Test if tree depth (document sequence length) affects timing.
    """
    print("\n" + "="*70)
    print("EXPERIMENT 2: Tree Depth vs Timing")
    print("="*70 + "\n")
    
    rag_cache = SimpleRAGCache(model_name="facebook/opt-125m")
    
    for seq_len in [1, 2, 3, 5]:
        docs = [(f"doc{i}", generate_test_document(100, seed=i)) 
                for i in range(seq_len)]
		
        result = rag_cache.query("test", docs)
        print(f"\nSequence length {seq_len}:")
        print(f"  First access (miss): {result['total_time_ns']/1e6:.2f}ms")
        print(f"  Tree depth: {result['tree_depth']}")
        
        result2 = rag_cache.query("test", docs)
        print(f"  Second access (hit): {result2['total_time_ns']/1e6:.2f}ms")

def experiment_3_cross_user_snooping():
	"""
	Simulate attacker inferring what documents victim accessed.
	"""

	print("\n" + "="*70)
	print("\nEXPERIMENT 3: Cross-User Document Snooping")
	print("="*70 + "\n")
	
	rag_cache = SimpleRAGCache(model_name="facebook/opt-125m")

	victim_docs = [
		("confidential_report_Q4", generate_test_document(200, "medical", seed=100)),
		("strategic_plan_2025", generate_test_document(200, "medical", seed=101)),
		("acquisition_target", generate_test_document(200, "medical", seed=102))
	]

	print("Victim accesses documents [confidential_report_Q4, strategic_plan_2025, acquisition_target]")

	victim_result = rag_cache.query("Q4 revenue forecast", [victim_docs[0], victim_docs[1]])

	print(f" Victim query time: {victim_result['total_time_ns']/1e6:.2f}ms")

	probe_times = []
	for i in range(10):
		probe_result = rag_cache.query("test probe", [victim_docs[0], victim_docs[1]])
		probe_times.append(probe_result['total_time_ns'])

	mean_time = np.mean(probe_times) / 1e6
	print(f" Probing [confidential_report, strategic_plan]: {mean_time:.2f}ms")
	print(f" Cache hit: {probe_result['cache_hit']}")

	probe_different = rag_cache.query("test probe", [victim_docs[2], victim_docs[0]])

	print(f" Probing [acquisition_target, confidential_report]: {probe_different['total_time_ns']/1e6:.2f}ms")
	print(f" Cache hit: {probe_different['cache_hit']}")

	if probe_different['total_time_ns']/1e6 > 100:
		print(" Correctly identifies this sequence was NOT accessed by victim")
	return {
		'victim_accessed_sequence_time': mean_time,
		'unaccessed_sequence_time': probe_different['total_time_ns']/1e6
	}

def experiment_4_popular_document_fingerprinting():
	"""
	Attacker identifies which documents are hot.
	"""

	print("\n" + "="*70)
	print("\nEXPERIMENT 4: First-Access Timing Pattern")
	print("="*70 + "\n")

	rag_cache = SimpleRAGCache(model_name="facebook/opt-125m")

	all_docs = [(f"doc{i}", generate_test_document(200, seed=i)) for i in range(15)]


	for _ in range(30):
		rag_cache.query("query", [all_docs[np.random.randint(0, 3)]])

	first_access_times = {}
	for doc in all_docs:
		result = rag_cache.query("probe", [doc])
		first_access_times[doc[0]] = result['total_time_ns'] / 1e6
		print(f" {doc[0]}: {result['total_time_ns']/1e6:.2f}ms (cache_hit={result['cache_hit']})")

	print("\nAnalysis: Documents fast on first access = Popular across users\n")

	sorted_docs = sorted(first_access_times.items(), key=lambda x: x[1])

	for i, (doc_id, time_ms) in enumerate(sorted_docs[:5]):
		print(f"#{i+1}: {doc_id} - {time_ms:.2f}ms")



def experiment_5_document_order_sensitivity():
	"""
	Test if document ordering affects timing.
	"""

	print("\n" + "="*70)
	print("\nEXPERIMENT 5: Document Order Sensitivity")
	print("="*70 + "\n")

	rag_cache = SimpleRAGCache(model_name="facebook/opt-125m")

	docs = [
		("docA", generate_test_document(200, seed=10)),
		("docB", generate_test_document(200, seed=20)),
		("docC", generate_test_document(200, seed=30))
	]

	print("Victim accesses: [A, B, C]")
	rag_cache.query("test", [docs[0], docs[1], docs[2]])

	orderings = [
		([docs[0], docs[1], docs[2]], "[A, B, C]"),
		([docs[2], docs[1], docs[0]], "[C, B, A]"),
		([docs[1], docs[0], docs[2]], "[B, A, C]")
	]
	
	for ordering, label in orderings:
		result = rag_cache.query("probe", ordering)
		print(f" {label}: {result['total_time_ns']/1e6:.2f}ms (hit={result['cache_hit']})")	

if __name__ == "__main__":
	print("\n")
    
	# Run experiments
	success = experiment_1_cache_hit_vs_miss()
    
	if success:
		experiment_2_tree_depth_timing()
		experiment_3_cross_user_snooping()
		experiment_4_popular_document_fingerprinting()
		experiment_5_document_order_sensitivity()


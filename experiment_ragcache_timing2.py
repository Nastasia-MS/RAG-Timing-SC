"""
Updated experiments using real arXiv papers with visualization.
"""

import numpy as np
import matplotlib.pyplot as plt
from rag_cache_system import SimpleRAGCache
from arxiv_document_loader import ArxivDocumentLoader
from scipy.stats import linregress, ttest_ind


def experiment_1_cache_hit_miss_ARXIV():
    print("\n" + "="*70)
    print("EXPERIMENT 1: CACHE HIT/MISS DETECTION")
    print("="*70 + "\n")
    
    loader = ArxivDocumentLoader()
    loader.get_document_stats()
    
    security_docs = loader.get_documents_by_category('cs.CR', count=10)
    
    print(f"\nUsing {len(security_docs)} Cryptography & Security papers")
    print(f"Sample length: {len(security_docs[0][1].split())} words\n")
    
    rag_cache = SimpleRAGCache(model_name="facebook/opt-125m")
    
    cold_times = []
    for i in range(20):
        rag_cache_fresh = SimpleRAGCache(model_name="facebook/opt-125m")
        result = rag_cache_fresh.query("test", [security_docs[0]])
        cold_times.append(result['total_time_ns'])
    
    cold_times = np.array(cold_times)
    
    rag_cache.query("test", [security_docs[0]])
    
    warm_times = []
    for i in range(20):
        result = rag_cache.query("test", [security_docs[0]])
        warm_times.append(result['total_time_ns'])
    
    warm_times = np.array(warm_times)
    
    cold_mean = np.mean(cold_times) / 1e6
    warm_mean = np.mean(warm_times) / 1e6
    difference = cold_mean - warm_mean
    
    print("\n" + "-"*70)
    print("RESULTS")
    print("-"*70)
    print(f"Cold (miss): {cold_mean:.2f}ms ± {np.std(cold_times)/1e6:.2f}ms")
    print(f"Warm (hit):  {warm_mean:.2f}ms ± {np.std(warm_times)/1e6:.2f}ms")
    print(f"Difference:  {difference:.2f}ms ({difference/cold_mean*100:.1f}%)")
    
    t_stat, p_value = ttest_ind(cold_times, warm_times)
    print(f"T-test p-value: {p_value:.10f}")
    
    fig, ax = plt.subplots(figsize=(10, 6))
    positions = [1, 2]
    data = [cold_times/1e6, warm_times/1e6]
    
    bp = ax.boxplot(data, positions=positions, widths=0.6, patch_artist=True,
                    showmeans=True, meanline=True)
    
    for patch in bp['boxes']:
        patch.set_facecolor('lightblue')
    
    ax.set_xticklabels(['Cache Miss\n(Cold)', 'Cache Hit\n(Warm)'])
    ax.set_ylabel('Response Time (ms)', fontsize=12)
    ax.set_title('Cache Hit vs Miss Timing on arXiv Papers', fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    ax.text(1.5, max(cold_mean, warm_mean) * 1.1, 
            f'Δ = {difference:.2f}ms\np < 0.001', 
            ha='center', fontsize=11, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig('experiment1_cache_timing.png', dpi=300, bbox_inches='tight')
    print("\nSaved: experiment1_cache_timing.png")
    plt.close()
    
    return {
        'cold_mean': cold_mean,
        'warm_mean': warm_mean,
        'difference': difference,
        'p_value': p_value
    }


def experiment_2_sequence_complexity_ARXIV():
    print("\n" + "="*70)
    print("EXPERIMENT 2: SEQUENCE COMPLEXITY")
    print("="*70 + "\n")
    
    loader = ArxivDocumentLoader()
    ai_docs = loader.get_documents_by_category('cs.AI', count=10)
    
    print(f"Using {len(ai_docs)} AI papers\n")
    
    rag_cache = SimpleRAGCache(model_name="facebook/opt-125m")
    
    sequence_lengths = [1, 2, 3, 5]
    results = {}
    
    for seq_len in sequence_lengths:
        print(f"Testing sequence length: {seq_len}")
        
        miss_times = []
        
        for trial in range(20):
            docs = ai_docs[:seq_len]
            rag_cache_fresh = SimpleRAGCache(model_name="facebook/opt-125m")
            result = rag_cache_fresh.query("test", docs)
            miss_times.append(result['total_time_ns'])
        
        miss_times = np.array(miss_times)
        mean_ms = np.mean(miss_times) / 1e6
        std_ms = np.std(miss_times) / 1e6
        
        results[seq_len] = mean_ms
        print(f"  Mean: {mean_ms:.2f} ± {std_ms:.2f} ms\n")
    
    lengths = list(results.keys())
    timings = list(results.values())
    
    slope, intercept, r_value, p_value, std_err = linregress(lengths, timings)
    
    print("-"*70)
    print("LINEAR MODEL")
    print("-"*70)
    print(f"T(ℓ) = {slope:.2f} · ℓ + {intercept:.2f} ms")
    print(f"R² = {r_value**2:.3f}")
    print(f"p-value: {p_value:.6f}")
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(lengths, timings, s=100, alpha=0.6, color='blue', label='Measured')
    
    x_fit = np.linspace(min(lengths), max(lengths), 100)
    y_fit = slope * x_fit + intercept
    ax.plot(x_fit, y_fit, 'r--', linewidth=2, label=f'Linear Fit (R²={r_value**2:.3f})')
    
    ax.set_xlabel('Sequence Length (number of documents)', fontsize=12)
    ax.set_ylabel('Response Time (ms)', fontsize=12)
    ax.set_title('Timing vs Document Sequence Length', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('experiment2_sequence_complexity.png', dpi=300, bbox_inches='tight')
    print("\nSaved: experiment2_sequence_complexity.png")
    plt.close()
    
    return results


def experiment_3_document_access_detection_ARXIV():
    print("\n" + "="*70)
    print("EXPERIMENT 3: DOCUMENT ACCESS DETECTION")
    print("="*70 + "\n")
    
    loader = ArxivDocumentLoader()
    db_docs = loader.get_documents_by_category('cs.DB', count=8)
    
    rag_cache = SimpleRAGCache(model_name="facebook/opt-125m")
    
    victim_accessed = [db_docs[0], db_docs[2], db_docs[4]]
    print(f"Victim accessed: {[d[0] for d in victim_accessed]}\n")
    
    print("Phase 1: Victim queries")
    for doc in victim_accessed:
        rag_cache.query("victim query", [doc])
    
    print("Phase 2: Attacker probes\n")
    probe_results = {}
    
    for i, doc in enumerate(db_docs[:8]):
        probe_times = []
        for trial in range(10):
            result = rag_cache.query("attacker probe", [doc])
            probe_times.append(result['total_time_ns'] / 1e6)
        
        mean_time = np.mean(probe_times)
        probe_results[doc[0]] = {
            'mean': mean_time,
            'accessed': doc in victim_accessed
        }
        
        status = "ACCESSED" if doc in victim_accessed else "not accessed"
        print(f"{doc[0]}: {mean_time:.2f}ms ({status})")
    
    accessed_times = [v['mean'] for k, v in probe_results.items() if v['accessed']]
    unaccessed_times = [v['mean'] for k, v in probe_results.items() if not v['accessed']]
    
    print(f"\nAccessed docs avg: {np.mean(accessed_times):.2f}ms")
    print(f"Unaccessed docs avg: {np.mean(unaccessed_times):.2f}ms")
    print(f"Difference: {np.mean(unaccessed_times) - np.mean(accessed_times):.2f}ms")
    
    t_stat, p_value = ttest_ind(accessed_times, unaccessed_times)
    print(f"T-test p-value: {p_value:.6f}")
    
    doc_names = [doc[0].split('_')[1] for doc in db_docs[:8]]
    timings = [probe_results[doc[0]]['mean'] for doc in db_docs[:8]]
    colors = ['green' if doc in victim_accessed else 'red' for doc in db_docs[:8]]
    
    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(range(len(doc_names)), timings, color=colors, alpha=0.7)
    
    ax.set_xlabel('Document ID', fontsize=12)
    ax.set_ylabel('Probe Response Time (ms)', fontsize=12)
    ax.set_title('Document Access Detection: Timing Reveals Accessed Documents', fontsize=14, fontweight='bold')
    ax.set_xticks(range(len(doc_names)))
    ax.set_xticklabels(doc_names, rotation=45, ha='right')
    ax.grid(axis='y', alpha=0.3)
    
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='green', alpha=0.7, label='Accessed by Victim (Fast)'),
        Patch(facecolor='red', alpha=0.7, label='Not Accessed (Slow)')
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('experiment3_document_access_detection.png', dpi=300, bbox_inches='tight')
    print("\nSaved: experiment3_document_access_detection.png")
    plt.close()
    
    return {
        'accessed_mean': np.mean(accessed_times),
        'unaccessed_mean': np.mean(unaccessed_times),
        'difference': np.mean(unaccessed_times) - np.mean(accessed_times),
        'p_value': p_value
    }


def experiment_4_document_order_detection_ARXIV():
    print("\n" + "="*70)
    print("EXPERIMENT 4: DOCUMENT ORDER DETECTION")
    print("="*70 + "\n")
    
    loader = ArxivDocumentLoader()
    net_docs = loader.get_documents_by_category('cs.NI', count=5)
    
    rag_cache = SimpleRAGCache(model_name="facebook/opt-125m")
    
    docA, docB, docC = net_docs[0], net_docs[1], net_docs[2]
    
    print(f"Documents: A={docA[0]}, B={docB[0]}, C={docC[0]}")
    print("\nVictim accesses: [A, B, C]")
    rag_cache.query("victim query", [docA, docB, docC])
    
    print("\nAttacker probes different orderings:\n")
    
    orderings = [
        ([docA, docB, docC], "[A, B, C]", "exact_match"),
        ([docC, docB, docA], "[C, B, A]", "reverse"),
        ([docB, docA, docC], "[B, A, C]", "different"),
        ([docA, docC, docB], "[A, C, B]", "different"),
        ([docB, docC, docA], "[B, C, A]", "different")
    ]
    
    results = {}
    
    for ordering, label, category in orderings:
        probe_times = []
        for trial in range(15):
            result = rag_cache.query("probe", ordering)
            probe_times.append(result['total_time_ns'] / 1e6)
        
        mean_time = np.mean(probe_times)
        std_time = np.std(probe_times)
        results[label] = {
            'mean': mean_time,
            'std': std_time,
            'category': category
        }
        
        hit_status = "HIT" if category == "exact_match" else "MISS"
        print(f"{label}: {mean_time:.2f}ms ± {std_time:.2f}ms ({hit_status})")
    
    exact_match_time = results["[A, B, C]"]['mean']
    other_times = [v['mean'] for k, v in results.items() if v['category'] != "exact_match"]
    avg_other_time = np.mean(other_times)
    
    print(f"\nExact match: {exact_match_time:.2f}ms")
    print(f"Other orderings avg: {avg_other_time:.2f}ms")
    print(f"Difference: {avg_other_time - exact_match_time:.2f}ms")
    
    labels = list(results.keys())
    means = [results[k]['mean'] for k in labels]
    stds = [results[k]['std'] for k in labels]
    colors = ['green' if results[k]['category'] == 'exact_match' else 'red' for k in labels]
    
    fig, ax = plt.subplots(figsize=(12, 6))
    x_pos = np.arange(len(labels))
    bars = ax.bar(x_pos, means, yerr=stds, color=colors, alpha=0.7, capsize=5)
    
    ax.set_xlabel('Document Ordering', fontsize=12)
    ax.set_ylabel('Response Time (ms)', fontsize=12)
    ax.set_title('Document Order Detection: Timing Reveals Access Order', fontsize=14, fontweight='bold')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, rotation=15, ha='right')
    ax.grid(axis='y', alpha=0.3)
    
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='green', alpha=0.7, label='Victim\'s Exact Order (Fast)'),
        Patch(facecolor='red', alpha=0.7, label='Different Order (Slow)')
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('experiment4_document_order_detection.png', dpi=300, bbox_inches='tight')
    print("\nSaved: experiment4_document_order_detection.png")
    plt.close()
    
    return {
        'exact_match': exact_match_time,
        'other_average': avg_other_time,
        'difference': avg_other_time - exact_match_time
    }


if __name__ == "__main__":
    
    exp1_results = experiment_1_cache_hit_miss_ARXIV()
    exp2_results = experiment_2_sequence_complexity_ARXIV()
    exp3_results = experiment_3_document_access_detection_ARXIV()
    exp4_results = experiment_4_document_order_detection_ARXIV()
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"Exp 1 - Cache detection difference: {exp1_results['difference']:.2f}ms")
    print(f"Exp 2 - Linear correlation: R² = {list(exp2_results.values())}")
    print(f"Exp 3 - Document access detection: {exp3_results['difference']:.2f}ms difference")
    print(f"Exp 4 - Order detection difference: {exp4_results['difference']:.2f}ms")
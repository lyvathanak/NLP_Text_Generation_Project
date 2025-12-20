import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from lm2 import (
    compute_unigram_probs, compute_bigram_probs,
    compute_trigram_probs, compute_fourgram_probs,
)
from main.evaluation import compute_perplexity

def find_best_hyperparameters(unigrams, bigrams, trigrams, fourgrams, val_tokens, V, candidate_ks, candidate_lambdas):
    best_ppl = float('inf')
    best_k = None
    best_lambda = None
    
    for k in candidate_ks:
        uni_probs = compute_unigram_probs(unigrams, k, V)
        bi_probs  = compute_bigram_probs(bigrams, unigrams, k, V)
        tri_probs = compute_trigram_probs(trigrams, bigrams, k, V)
        four_probs= compute_fourgram_probs(fourgrams, trigrams, k, V)
        
        for lambdas in candidate_lambdas:
            ppl = compute_perplexity(val_tokens, uni_probs, bi_probs, tri_probs, four_probs, lambdas)
            if ppl < best_ppl:
                best_ppl = ppl
                best_k = k
                best_lambda = lambdas
                
    return best_k, best_lambda, best_ppl

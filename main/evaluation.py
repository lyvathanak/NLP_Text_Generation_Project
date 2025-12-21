import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import math
from LM2.lm2 import (
    compute_unigram_probs, compute_bigram_probs,
    compute_trigram_probs, compute_fourgram_probs,
    interpolated_prob
)

def compute_perplexity(tokens, uni_probs, bi_probs, tri_probs, four_probs, lambdas):
    N = len(tokens)
    log_prob_sum = 0.0
    
    # Slide a 4-word window
    for i in range(3, N):
        w1, w2, w3, w4 = tokens[i-3], tokens[i-2], tokens[i-1], tokens[i]
        p = interpolated_prob(w1, w2, w3, w4, uni_probs, bi_probs, tri_probs, four_probs, lambdas)
        log_prob_sum += math.log2(p)
        
    perplexity = 2 ** (-log_prob_sum / (N-3))
    return perplexity

# def evaluate_test_set(unigrams, bigrams, trigrams, fourgrams, test_tokens, k, lambdas, V):
#     uni_probs = compute_unigram_probs(unigrams, k, V)
#     bi_probs  = compute_bigram_probs(bigrams, unigrams, k, V)
#     tri_probs = compute_trigram_probs(trigrams, bigrams, k, V)
#     four_probs= compute_fourgram_probs(fourgrams, trigrams, k, V)

#     test_ppl = compute_perplexity(test_tokens, uni_probs, bi_probs, tri_probs, four_probs, lambdas)
#     return test_ppl

def evaluate_test_set(tokens, prob_func):
    N = len(tokens)
    log_prob_sum = 0.0
    for i in range(3, N):
        w1, w2, w3, w4 = tokens[i-3], tokens[i-2], tokens[i-1], tokens[i]
        p = prob_func(w1, w2, w3, w4)
        log_prob_sum += math.log2(p)
    return 2 ** (-log_prob_sum / (N-3))

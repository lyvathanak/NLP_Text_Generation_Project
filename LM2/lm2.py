def compute_unigram_probs(unigrams, k, V):
    N = sum(unigrams.values())
    probs = {}
    for w, count in unigrams.items():
        probs[w] = (count + k) / (N + k*V)
    return probs

def compute_bigram_probs(bigrams, unigrams, k, V):
    probs = {}
    for (w1, w2), count in bigrams.items():
        probs[(w1, w2)] = (count + k) / (unigrams[(w1,)] + k*V)
    return probs

def compute_trigram_probs(trigrams, bigrams, k, V):
    probs = {}
    for (w1, w2, w3), count in trigrams.items():
        probs[(w1, w2, w3)] = (count + k) / (bigrams[(w1, w2)] + k*V)
    return probs

def compute_fourgram_probs(fourgrams, trigrams, k, V):
    probs = {}
    for (w1, w2, w3, w4), count in fourgrams.items():
        probs[(w1, w2, w3, w4)] = (count + k) / (trigrams[(w1, w2, w3)] + k*V)
    return probs

def interpolated_prob(w1, w2, w3, w4, 
                      uni_probs, bi_probs, tri_probs, four_probs, 
                      lambdas):
    λ1, λ2, λ3, λ4 = lambdas
    
    p_uni  = uni_probs.get(w4, uni_probs.get('<UNK>', 1e-6))
    p_bi   = bi_probs.get((w3, w4), bi_probs.get(('<UNK>', w4), 1e-6))
    p_tri  = tri_probs.get((w2, w3, w4), tri_probs.get(('<UNK>', '<UNK>', w4), 1e-6))
    p_four = four_probs.get((w1, w2, w3, w4), four_probs.get(('<UNK>', '<UNK>', '<UNK>', w4), 1e-6))
    
    return λ1*p_uni + λ2*p_bi + λ3*p_tri + λ4*p_four

# calculate perplexity
# import math

# def compute_perplexity(tokens, uni_probs, bi_probs, tri_probs, four_probs, lambdas):
#     N = len(tokens)
#     log_prob_sum = 0.0
    
#     # Slide a 4-word window
#     for i in range(3, N):
#         w1, w2, w3, w4 = tokens[i-3], tokens[i-2], tokens[i-1], tokens[i]
#         p = interpolated_prob(w1, w2, w3, w4, uni_probs, bi_probs, tri_probs, four_probs, lambdas)
#         log_prob_sum += math.log2(p)
        
#     perplexity = 2 ** (-log_prob_sum / (N-3))
#     return perplexity
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from collections import Counter
from LM2.ngrams import get_ngrams
from LM2.lm2 import (
    compute_unigram_probs, compute_bigram_probs,
    compute_trigram_probs, compute_fourgram_probs, interpolated_prob
)
import itertools
from main.text_generator import predict_next_words
from LM2.tuning import find_best_hyperparameters
from main.evaluation import evaluate_test_set

# ------------------------------
# 1. Load tokens
# ------------------------------
with open("data/train.txt", "r", encoding="utf-8") as f:
    train_tokens = f.read().split()

with open("data/val.txt", "r", encoding="utf-8") as f:
    val_tokens = f.read().split()

with open("data/test.txt", "r", encoding="utf-8") as f:
    test_tokens = f.read().split()

V = len(set(train_tokens))
vocab = set(train_tokens)

# ------------------------------
# 2. Build n-grams
# ------------------------------
unigrams = get_ngrams(train_tokens, 1)
bigrams  = get_ngrams(train_tokens, 2)
trigrams = get_ngrams(train_tokens, 3)
fourgrams = get_ngrams(train_tokens, 4)

# ------------------------------
# 3. Define candidate hyperparameters
# ------------------------------

candidate_ks = [0.1, 0.5, 1.0, 0.01, 0.15, 1]
candidate_lambdas = [
    [0.25, 0.25, 0.25, 0.25],
    [0.1, 0.2, 0.3, 0.4],
    [0.05, 0.7, 0.1, 0.15], 
    [0, 1, 0, 0]
]

# candidate_ks = [round(0.1 * i, 2) for i in range(1, 11)]
# step = 0.1
# lambda_values = [i*step for i in range(int(1/step)+1)]
# candidate_lambdas = [combo for combo in itertools.product(lambda_values, repeat=4) if abs(sum(combo)-1.0)<1e-6]

# ------------------------------
# 4. Hyperparameter tuning
# ------------------------------
best_k, best_lambda, best_ppl = find_best_hyperparameters(
    unigrams, bigrams, trigrams, fourgrams,
    val_tokens, V,
    candidate_ks, candidate_lambdas
)

print("Best k:", best_k)
print("Best lambdas:", best_lambda)

# ------------------------------
# 5. Evaluate Perplexity on test set with best hyperparameters
# ------------------------------
uni_probs = compute_unigram_probs(unigrams, best_k, V)
bi_probs  = compute_bigram_probs(bigrams, unigrams, best_k, V)
tri_probs = compute_trigram_probs(trigrams, bigrams, best_k, V)
four_probs= compute_fourgram_probs(fourgrams, trigrams, best_k, V)

test_ppl = evaluate_test_set(test_tokens, lambda w1,w2,w3,w4: interpolated_prob(w1,w2,w3,w4, uni_probs, bi_probs, tri_probs, four_probs, best_lambda))
print("Test Perplexity:", test_ppl)

# ------------------------------
# 6. Predict top-3 next words for user input
# ------------------------------

while True:
    user_input = input("Enter words (or 'exit' to quit): ")
    if user_input.lower() == "exit":
        break
    context = user_input.strip().split()
    top3 = predict_next_words(context, uni_probs, bi_probs, tri_probs, four_probs,
        best_lambda, vocab, top_k=3
    )
    print("Top 3 predicted next words:", top3)

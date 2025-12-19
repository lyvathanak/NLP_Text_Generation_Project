from collections import Counter
import random
import re
import pickle

# -----------------------------
# Load raw text
# -----------------------------
with open('train.txt', 'r', encoding='utf-8') as f:
    raw_text = f.read()

# -----------------------------
# Split into sentences
# -----------------------------
# Simple regex to split on sentence-ending punctuation
sentences = re.split(r'(?<=[.!?])\s+', raw_text.strip())

# -----------------------------
# Tokenize sentences and add <s> and </s>
# -----------------------------
train_tokens = []
for sent in sentences:
    tokens = sent.split()  # simple whitespace tokenizer
    train_tokens.extend(['<s>', '<s>', '<s>'] + tokens + ['</s>'])

# -----------------------------
# Count n-grams
# -----------------------------
unigrams = Counter(train_tokens)
bigrams = Counter(zip(train_tokens[:-1], train_tokens[1:]))
trigrams = Counter(zip(train_tokens[:-2], train_tokens[1:-1], train_tokens[2:]))
fourgrams = Counter(zip(train_tokens[:-3], train_tokens[1:-2], train_tokens[2:-1], train_tokens[3:]))

total_unigrams = sum(unigrams.values())

# -----------------------------
# Save n-gram counts 
# -----------------------------
with open('ngrams.pkl', 'wb') as f:
    pickle.dump({
        'unigrams': unigrams,
        'bigrams': bigrams,
        'trigrams': trigrams,
        'fourgrams': fourgrams,
        'total_unigrams': total_unigrams
    }, f)

print(" N-gram counts saved to ngrams.pkl — your partner can load this for LM1 generation.")

# -----------------------------
# Back-off probability function
# -----------------------------
def backoff_prob(history, word):
    w1, w2, w3 = history

    # 4-gram
    if fourgrams.get((w1, w2, w3, word), 0) > 0:
        return fourgrams[(w1, w2, w3, word)] / trigrams[(w1, w2, w3)]

    # trigram
    elif trigrams.get((w2, w3, word), 0) > 0:
        return trigrams[(w2, w3, word)] / bigrams[(w2, w3)]

    # bigram
    elif bigrams.get((w3, word), 0) > 0:
        return bigrams[(w3, word)] / unigrams[w3]

    # unigram
    else:
        return unigrams.get(word, 0) / total_unigrams

# -----------------------------
# Generate text using LM1
# -----------------------------
def generate_text(max_words=50):
    history = ['<s>', '<s>', '<s>']
    result = []

    for _ in range(max_words):
        vocab = list(unigrams.keys())
        probs = [backoff_prob(tuple(history[-3:]), w) for w in vocab]

        # Normalize probabilities
        total_prob = sum(probs)
        probs = [p / total_prob for p in probs]

        # Sample next word
        next_word = random.choices(vocab, weights=probs, k=1)[0]

        if next_word == '</s>':
            break

        result.append(next_word)
        history.append(next_word)

    return ' '.join(result)

# -----------------------------
# Example usage
# -----------------------------
for _ in range(3):
    print(generate_text())
    print("------")
# -----------------------------
# Testing / Verification
# -----------------------------
def test_ngrams():
    print("----- Example sentences after preprocessing -----")
    for sent in sentences[:3]:
        tokens = sent.split()
        print(['<s>', '<s>', '<s>'] + tokens + ['</s>'])

    print("\n----- Top n-grams -----")
    print("Top 10 unigrams:", unigrams.most_common(10))
    print("Top 10 bigrams:", bigrams.most_common(10))
    print("Top 10 trigrams:", trigrams.most_common(10))
    print("Top 10 fourgrams:", fourgrams.most_common(10))

    print("\n----- Count consistency check -----")
    print("Total unigrams:", total_unigrams)
    print("Sum of bigram counts (should be total_unigrams-1):", sum(bigrams.values()))
    print("Sum of trigram counts (should be total_unigrams-2):", sum(trigrams.values()))
    print("Sum of fourgram counts (should be total_unigrams-3):", sum(fourgrams.values()))

# Run the test
test_ngrams()

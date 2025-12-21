import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from collections import Counter
from main.evaluation import evaluate_test_set
from heapq import nlargest

# =====================================================
# 1. Load datasets from .txt files
# =====================================================

def load_tokens(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read().split()

train_tokens = load_tokens("data/train.txt")
valid_tokens = load_tokens("data/val.txt")
test_tokens  = load_tokens("data/test.txt")

print("Train size:", len(train_tokens))
print("Valid size:", len(valid_tokens))
print("Test size :", len(test_tokens))


# =====================================================
# 2. Build vocabulary from TRAINING set only
# =====================================================

VOCAB_SIZE = 5000

word_counts = Counter(train_tokens)
vocab = set(word for word, _ in word_counts.most_common(VOCAB_SIZE))
vocab.update({'<UNK>', '<s>', '</s>'})
# vocab = set(train_tokens)
# print("Vocabulary size:", len(vocab))


# =====================================================
# 3. Replace OOV words with <UNK>
# =====================================================

def replace_oov(tokens, vocab):
    return [w if w in vocab else '<UNK>' for w in tokens]

train_tokens = replace_oov(train_tokens, vocab)
valid_tokens = replace_oov(valid_tokens, vocab)
test_tokens  = replace_oov(test_tokens, vocab)


# =====================================================
# 4. Train LM1 (unsmoothed 4-gram back-off)
# =====================================================

unigrams = Counter(train_tokens)
bigrams  = Counter(zip(train_tokens[:-1], train_tokens[1:]))
trigrams = Counter(zip(train_tokens[:-2], train_tokens[1:-1], train_tokens[2:]))
fourgrams = Counter(zip(
    train_tokens[:-3],
    train_tokens[1:-2],
    train_tokens[2:-1],
    train_tokens[3:]
))

total_unigrams = sum(unigrams.values())

print("Unigrams :", len(unigrams))
print("Bigrams  :", len(bigrams))
print("Trigrams :", len(trigrams))
print("4-grams  :", len(fourgrams))


# =====================================================
# 5. LM1 Back-off Probability Function (UNSMOOTHED)
# =====================================================

def backoff_prob(history, word):
    n = len(history)
    if n >= 3:
        # 4-gram
        w1, w2, w3 = history[-3:]
        if fourgrams.get((w1, w2, w3, word), 0) > 0:
            return fourgrams[(w1, w2, w3, word)] / trigrams[(w1, w2, w3)]
        # back-off to trigram
        n -= 1
    if n >= 2:
        # 3-gram
        w1, w2 = history[-2:]
        if trigrams.get((w1, w2, word), 0) > 0:
            return trigrams[(w1, w2, word)] / bigrams[(w1, w2)]
        n -= 1
    if n >= 1:
        # 2-gram
        w1 = history[-1]
        if bigrams.get((w1, word), 0) > 0:
            return bigrams[(w1, word)] / unigrams[w1]
    # fallback to unigram
    return unigrams.get(word, 0) / total_unigrams

# Evaluate perplexityon the test set
ppl = evaluate_test_set(test_tokens, lambda w1,w2,w3,w4: backoff_prob([w1, w2, w3], w4))
print("Test Perplexity:", ppl)

# =====================================================
# 6. Dynamic next-word prediction using LM1 back-off
# =====================================================
def predict_next_word(user_input):
    tokens = replace_oov(user_input.split(), vocab)
    # tokens = user_input.split() 
    
    # Pad with <s> to allow 4-gram even for short input
    # context = ["<s>"] * max(0, 3 - len(tokens)) + tokens[-3:]
    padded_tokens = ['<s>', '<s>', '<s>'] + tokens
    history = padded_tokens[-3:]  # last 3 words

    # Try 4-gram → 3-gram → 2-gram → unigram
    for n in [4, 3, 2]:
        candidates = {}
        if n == 4:
            w1, w2, w3 = history
            for word in vocab:
                count = fourgrams.get((w1, w2, w3, word), 0)
                if count > 0:
                    candidates[word] = count / trigrams[(w1, w2, w3)]
        elif n == 3:
            w1, w2 = history[-2:]
            for word in vocab:
                count = trigrams.get((w1, w2, word), 0)
                if count > 0:
                    candidates[word] = count / bigrams[(w1, w2)]
        elif n == 2:
            w1 = history[-1]
            for word in vocab:
                count = bigrams.get((w1, word), 0)
                if count > 0:
                    candidates[word] = count / unigrams[w1]

        candidates = {word: prob for word, prob in candidates.items() if word not in ['<s>', '</s>']}

        if candidates:
            # return max(candidates, key=candidates.get), f"{n}-gram"
            top3 = nlargest(3, candidates, key=candidates.get)
            return top3, f"{n}-gram"

    # fallback to unigram
    # return unigrams.most_common(1)[0][0], "unigram"
    top3 = [w for w, _ in unigrams.most_common(3) if w not in ['<s>', '</s>']]
    return top3, "unigram"


# =====================================================
# 7. Interactive testing
# =====================================================

if __name__ == "__main__":
    print("\nLM1 ready. Type 'exit' to quit.")
    while True:
        user_input = input("\nEnter text: ")
        if user_input.lower() == "exit":
            break
        word, level = predict_next_word(user_input)
        print(f"Predicted next word: {word}  [{level}]")

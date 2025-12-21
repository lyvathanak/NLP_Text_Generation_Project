from collections import Counter
import itertools

def get_ngrams(tokens, n):
    ngrams = Counter()
    for i in range(len(tokens) - n + 1):
        ngram = tuple(tokens[i:i+n])
        ngrams[ngram] += 1
    return ngrams

# with open("train.txt", "r", encoding="utf-8") as f:
#     train_tokens = f.read().split()

# train_tokens = ["this", "is", "a", "simple", "example", "is", "a"]

# unigrams = get_ngrams(train_tokens, 1)
# bigrams = get_ngrams(train_tokens, 2)
# trigrams = get_ngrams(train_tokens, 3)
# fourgrams = get_ngrams(train_tokens, 4)

# print("Unigrams:", unigrams)
# print("\nBigrams:", bigrams)
# print("\nTrigrams:", trigrams)
# print("\nFourgrams:", fourgrams)


with open("cleansed_corpus.txt", "r", encoding="utf-8") as f:
    tokens = f.read().split()

with open("raw_corpus.txt", "r", encoding="utf-8") as f:
    raw_tokens = f.read().split()

V = len(set(tokens))
# print('Vocabulary of cleansed set: ', V)

V = len(set(raw_tokens))
# print('Vocabulary of raw set: ', V)

total_cleansed = len(tokens)
# print("Total words in cleansed corpus:", total_cleansed)

total_raw = len(raw_tokens)
# print("Total words in raw corpus:", total_raw)


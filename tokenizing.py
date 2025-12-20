from collections import Counter

# 1. Load the cleansed text
with open('cleansed_corpus.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# 2. Tokenize (using split as per project requirements)
raw_sentences = text.split('.')

tokens = []
for sentence in raw_sentences:
    words = sentence.strip().split()
    if len(words) > 0:
        # Add 3 start tokens (padding) and 1 end token
        # Padding is n-1 (4-1 = 3) for a 4-gram model
        sentence_tokens = ['<s>', '<s>', '<s>'] + words + ['</s>']
        tokens.extend(sentence_tokens)

# 3. Limit Vocabulary (keeping top 300 words for this small corpus)
vocab_size = 300
counts = Counter(tokens)
common_words = set([word for word, count in counts.most_common(vocab_size)])

# Explicitly ensure special tokens are kept
common_words.add('<s>')
common_words.add('</s>')

# Replace rare words with <UNK>
tokens = [t if t in common_words else '<UNK>' for t in tokens]

# 4. Split into 70% Train, 10% Val, 20% Test
n = len(tokens)
train_end = int(n * 0.7)
val_end = int(n * 0.8)

train_data = tokens[:train_end]
val_data = tokens[train_end:val_end]
test_data = tokens[val_end:]

# 5. Save the final files for your group
with open('train.txt', 'w') as f: f.write(" ".join(train_data))
with open('val.txt', 'w') as f: f.write(" ".join(val_data))
with open('test.txt', 'w') as f: f.write(" ".join(test_data))

print(f"Final Count - Train: {len(train_data)}, Val: {len(val_data)}, Test: {len(test_data)}")
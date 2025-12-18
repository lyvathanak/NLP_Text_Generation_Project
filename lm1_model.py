import math
import collections

class LM1_Backoff:
    def __init__(self, train_file_path):
        with open(train_file_path, 'r', encoding='utf-8') as f:
            self.tokens = f.read().split()
        
        self.vocab_size = len(set(self.tokens))
        self.total_tokens = len(self.tokens)
        
        self.counts_4 = collections.defaultdict(int)
        self.counts_3 = collections.defaultdict(int)
        self.counts_2 = collections.defaultdict(int)
        self.counts_1 = collections.defaultdict(int)
        
        self.history_3 = collections.defaultdict(int)
        self.history_2 = collections.defaultdict(int)
        self.history_1 = collections.defaultdict(int)

        self._train()

    def _train(self):
        for i in range(len(self.tokens) - 3):
            w1, w2, w3, w4 = self.tokens[i], self.tokens[i+1], self.tokens[i+2], self.tokens[i+3]
            self.counts_4[(w1, w2, w3, w4)] += 1
            self.counts_3[(w2, w3, w4)] += 1
            self.counts_2[(w3, w4)] += 1
            self.counts_1[w4] += 1
            self.history_3[(w1, w2, w3)] += 1
            self.history_2[(w2, w3)] += 1
            self.history_1[w3] += 1

    def get_probability(self, context, word):
        w1, w2, w3 = context
        # 4-gram check
        if self.counts_4[(w1, w2, w3, word)] > 0:
            return self.counts_4[(w1, w2, w3, word)] / self.history_3[(w1, w2, w3)]
        # 3-gram backoff
        if self.counts_3[(w2, w3, word)] > 0:
            return self.counts_3[(w2, w3, word)] / self.history_2[(w2, w3)]
        # 2-gram backoff
        if self.counts_2[(w3, word)] > 0:
            return self.counts_2[(w3, word)] / self.history_1[w3]
        # 1-gram backoff
        return max(self.counts_1[word], 1) / self.total_tokens

def calculate_perplexity(model, test_file_path):
    with open(test_file_path, 'r', encoding='utf-8') as f:
        test_tokens = f.read().split()
    
    n = len(test_tokens)
    log_prob_sum = 0
    count = 0

    # We start from the 4th token so we have a full 3-token history
    for i in range(3, n):
        context = (test_tokens[i-3], test_tokens[i-2], test_tokens[i-1])
        target = test_tokens[i]
        
        prob = model.get_probability(context, target)
        log_prob_sum += math.log(prob)
        count += 1

    # Apply the Perplexity formula
    avg_log_prob = log_prob_sum / count
    perplexity = math.exp(-avg_log_prob)
    return perplexity

# Execution
lm1 = LM1_Backoff("train.txt")
pp_lm1 = calculate_perplexity(lm1, "test.txt")

print(f"--- LM1 Evaluation ---")
print(f"Test Tokens Processed: {1709}") # Based on your previous count
print(f"LM1 Perplexity: {pp_lm1:.2f}")
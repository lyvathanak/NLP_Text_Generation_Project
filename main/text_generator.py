from heapq import nlargest
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from LM2.lm2 import interpolated_prob


def predict_next_words(context, uni_probs, bi_probs, tri_probs, four_probs, lambdas, vocab, top_k=3):

    # Ensure context has 3 words
    context = ["<s>"] * max(0, 3 - len(context)) + context[-3:]
    w1, w2, w3 = context

    probs = {
        word: interpolated_prob(
            w1, w2, w3, word,
            uni_probs, bi_probs, tri_probs, four_probs,
            lambdas
        )
        for word in vocab if word not in ['</s>', '<UNK>']
    }
    return nlargest(top_k, probs, key=probs.get)
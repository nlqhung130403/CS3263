import math
import re
from collections import defaultdict

class BigramLanguageModel:
    """
    This class builds a Bayesian Network (a bigram language model)
    to calculate P(current_word | previous_word).
    
    Mapping rules:
    - DESC-X -> X
    - X-POSS -> THEIR
    - X-I -> I
    - X-Y -> THEIR
    """
    
    def __init__(self):
        self.vocab = set()
        self.vocab_size = 0
        self.bigram_counts = defaultdict(lambda: defaultdict(int))
        self.unigram_counts = defaultdict(int)
        
        # Special tokens
        self.START_TOKEN = "<START>"
        self.END_TOKEN = "<END>"
        self.UNK_TOKEN = "<UNK>"
        
        # --- NEW: Gloss Translation Map ---
        # Based on the user's provided rules
        self.GLOSS_MAP = {
            "X-POSS": "THEIR",
            "X-I": "ME",
            "X-Y": "THEIR",
            "X-HE": "HIM",
            "X-SHE": "HER",
            "X-MY": "MY",
            "X-IT":"IT",
            "X-YOURSELF":"YOURSELF"
        }

    def _clean_gloss(self, sentence):
        """
        Helper function to normalize a single gloss sentence based on
        the new dataset's rules.
        """
        # Make everything uppercase for consistency
        sentence = sentence.upper()
        
        # Remove punctuation
        sentence = re.sub(r'[.,!?\']', '', sentence)

        # --- Apply New Rules ---
        
        # 1. Handle "DESC-X" -> "X"
        # This regex finds "DESC-" followed by one or more
        # characters (the "X") and replaces it with just "X".
        sentence = re.sub(r'DESC-([A-Z0-9-]+)', r'\1', sentence)
        
        # 2. Tokenize and apply explicit rule mappings
        tokens = sentence.split()
        clean_tokens = []
        
        for token in tokens:
            # .get(token, token) returns the translation or the original word
            clean_tokens.append(self.GLOSS_MAP.get(token, token))
            
        # Return the list of clean, translated tokens
        return clean_tokens

    def _process_sentence(self, sentence, known_vocab_set):
        """
        Takes a *raw* sentence, cleans it, replaces OOV words
        with <UNK>, and adds <START>/<END>.
        """
        # 1. Clean the raw gloss sentence first
        clean_tokens = self._clean_gloss(sentence)
        
        # 2. Add START token
        processed_tokens = [self.START_TOKEN]
        
        # 3. Map to vocab or <UNK>
        for word in clean_tokens:
            if word in known_vocab_set:
                processed_tokens.append(word)
            else:
                processed_tokens.append(self.UNK_TOKEN)
                
        # 4. Add END token
        processed_tokens.append(self.END_TOKEN)
        return processed_tokens

    def fit(self, sentences, known_vocab):
        """
        Trains the language model on a list of ASL gloss sentences.
        (This method is unchanged)
        """
        print("Starting training...")
        known_vocab_set = set(known_vocab)
        
        self.vocab = known_vocab_set | {self.START_TOKEN, self.END_TOKEN, self.UNK_TOKEN}
        self.vocab_size = len(self.vocab)
        print(f"Total vocabulary size (with special tokens): {self.vocab_size}")

        for sentence in sentences:
            tokens = self._process_sentence(sentence, known_vocab_set)
            
            for i in range(len(tokens) - 1):
                prev_word = tokens[i]
                current_word = tokens[i+1]
                self.unigram_counts[prev_word] += 1
                self.bigram_counts[prev_word][current_word] += 1
        
        print("Training complete. Model has counted all bigrams.")
        
    def get_log_prob(self, current_word, prev_word):
        """
        Calculates the smoothed log probability of P(current_word | prev_word).
        (This method is unchanged)
        """
        bigram_count = self.bigram_counts[prev_word].get(current_word, 0)
        unigram_count = self.unigram_counts.get(prev_word, 0)
        
        numerator = bigram_count + 1
        denominator = unigram_count + self.vocab_size
        
        probability = numerator / denominator
        
        return math.log(probability)

# -----------------------------------------------------------------
# --- EXAMPLE USAGE OF THE *NEW* CLASS ---
# -----------------------------------------------------------------
if __name__ == "__main__":
    
    # 1. Define your 100-word ASL model vocabulary
    VOCAB_1000 = []
    with open("./vocabulary/gloss_1000.txt") as f:
        VOCAB_1000 = [word.upper() for word in f.read().split("\n") if word]
    
    # 2. Define your list of RAW ASL gloss sentences using the new rules
    ASL_SENTENCES = ""
    with open("sentence_gloss.txt") as f:
        ASL_SENTENCES = f.read().split("\n")


    # 3. Create and train the model
    lm = BigramLanguageModel()
    lm.fit(ASL_SENTENCES, VOCAB_1000)

    # print("\n--- Processed Sentences (for debugging) ---")
    # # Show what the model actually trained on:
    # for s in ASL_SENTENCES:
    #     processed = lm._process_sentence(s, set(VOCAB_1000))
    #     print(f"'{s}' \n    -> {processed}\n")

    print("--- Probability Examples ---")
    
    log_p1 = lm.get_log_prob(current_word="WHERE", prev_word="YOU")
    print(f"log(P('YOU' | 'WHERE')): {log_p1:.4f} (Prob: {math.exp(log_p1):.4f})")
    
    
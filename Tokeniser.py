class Tokeniser:
    def __init__(self, vocab_size=300):
        self.embedding_table = {}
        self.vocab_size = vocab_size

    def merge_vocab(self, ids, pair, idx):
        newids = []
        i = 0
        while i < len(ids):
            # if not at the very last position AND the pair matches, replace it
            if ids[i] == pair[0] and i < len(ids) - 1 and ids[i+1] == pair[1]:
                newids.append(idx)
                i += 2  # skip over the pair
            else:
                newids.append(ids[i])
                i += 1
        return newids

    # Returns a dictionary of all token pairs
    def get_stats(self, ids, counts=None):
        counts = {} if counts is None else counts
        for pair in zip(ids, ids[1:]): # iterate consecutive elements
            counts[pair] = counts.get(pair, 0) + 1
        return counts

    def get_merge_token(self, byte):
        if byte < 256:
            return chr(byte)

        byte1, byte2 = self.embedding_table[byte]
        return self.get_merge_token(byte1) + self.get_merge_token(byte2)

    def get_embedding_table(self):
        return self.embedding_table

    # Token ID -> Text
    def decode(self, ids):
        text = ""

        for id in ids:
            text += self.get_merge_token(id)

        return text

    # Text -> Token ID
    def encode(self, text):
        tokens = list(text.encode("utf-8"))

        inverted_merges = {v: k for k, v in self.embedding_table.items()}
        while True:
            pairs = self.get_stats(tokens)
            best = min(pairs, key=lambda p: inverted_merges.get(p, float("inf")))

            if best not in inverted_merges:
                break # If nothing else to merge then leave the loop
            
            idx = inverted_merges[best]
            tokens = self.merge_vocab(tokens, best, idx)
            
        return tokens

    def train(self, corpus):
        print("Starting Tokeniser Training...")
        current_token_count = 256
        tokens = list(corpus.encode("utf-8"))

        embedding_table = {}
        while current_token_count < self.vocab_size:
            pairs = self.get_stats(tokens)

            best = max(pairs, key=pairs.get)

            tokens = self.merge_vocab(tokens, best, current_token_count)

            embedding_table[current_token_count] = best

            current_token_count += 1

        self.embedding_table = embedding_table

        print("Finished Tokeniser Training!")
        return self.embedding_table
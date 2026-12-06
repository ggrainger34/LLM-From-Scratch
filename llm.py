from Tokeniser import *
import torch
import torch.nn as nn
from torch.nn import functional as F

# Hyperparameters
BATCH_SIZE = 32
VOCAB_SIZE = 1024
NUMBER_OF_EMBEDDINGS = 384
CONTEXT_SIZE = 256
NUMBER_OF_HEADS = 6
NUMBER_OF_LAYERS = 6
LEARNING_RATE = 3e-4
EPOCHS = 5000
EVAL_INTERVAL = 500
EVAL_ITERS = 200
DROPOUT_CHANCE = 0.2

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_batch(split):
    data = train_data if split == 'train' else test_data
    ix = torch.randint(len(data) - CONTEXT_SIZE, (BATCH_SIZE,))
    x = torch.stack([data[i:i+CONTEXT_SIZE] for i in ix])
    y = torch.stack([data[i+1:i+CONTEXT_SIZE+1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(NUMBER_OF_EMBEDDINGS, head_size, bias=False)
        self.query = nn.Linear(NUMBER_OF_EMBEDDINGS, head_size, bias=False)
        self.value = nn.Linear(NUMBER_OF_EMBEDDINGS, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(CONTEXT_SIZE, CONTEXT_SIZE)))

        self.dropout = nn.Dropout(DROPOUT_CHANCE)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)   # (B, T, head_size)
        q = self.query(x) # (B, T, head_size)

        # Scale by head_size, not embedding dimension C
        wei = q @ k.transpose(-2, -1) * k.shape[-1]**-0.5 # (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)

        v = self.value(x) # (B, T, head_size)
        out = wei @ v     # (B, T, head_size)
        return out

class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(num_heads * head_size, NUMBER_OF_EMBEDDINGS)
        self.dropout = nn.Dropout(DROPOUT_CHANCE)

    def forward(self, x):
        # Concatenate along the feature dimension (-1), not sequence dimension (1)
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out

class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(NUMBER_OF_EMBEDDINGS, 4 * NUMBER_OF_EMBEDDINGS),
            nn.ReLU(),
            nn.Linear(4 * NUMBER_OF_EMBEDDINGS, NUMBER_OF_EMBEDDINGS),
            nn.Dropout(DROPOUT_CHANCE)
        )

    def forward(self, x):
        return self.net(x)

class TransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        head_size = NUMBER_OF_EMBEDDINGS // NUMBER_OF_HEADS
        self.sa = MultiHeadAttention(NUMBER_OF_HEADS, head_size)
        self.feed_forward = FeedForward()
        self.ln1 = nn.LayerNorm(NUMBER_OF_EMBEDDINGS)
        self.ln2 = nn.LayerNorm(NUMBER_OF_EMBEDDINGS)

    def forward(self, x):
        # Residual connections
        x = x + self.sa(self.ln1(x))
        x = x + self.feed_forward(self.ln2(x))
        return x

class LargeLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(VOCAB_SIZE, NUMBER_OF_EMBEDDINGS)
        self.position_embedding_table = nn.Embedding(CONTEXT_SIZE, NUMBER_OF_EMBEDDINGS)
        self.blocks = nn.Sequential(*[TransformerBlock() for _ in range(NUMBER_OF_LAYERS)])
        self.ln_f = nn.LayerNorm(NUMBER_OF_EMBEDDINGS)
        self.lm_head = nn.Linear(NUMBER_OF_EMBEDDINGS, VOCAB_SIZE)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        # idx and targets are both (B, T) tensor of integers
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device))
        x = tok_emb + pos_emb # (B, T, C)
        x = self.blocks(x)    # (B, T, C)
        x = self.ln_f(x)      # (B, T, C)
        logits = self.lm_head(x)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -CONTEXT_SIZE:]

            logits, loss = self(idx_cond)

            logits = logits[:, -1, :] # becomes (B, C)

            probs = F.softmax(logits, dim=-1) # (B, C)

            idx_next = torch.multinomial(probs, num_samples=1) # (B, 1)

            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)
        return idx


with open("tiny-shakespeare.txt") as f:
    corpus = f.read()

# Training / Testing
n = int(0.9 * len(corpus))
train_corpus = corpus[:n]
test_corpus = corpus[n:]

# Train the tokeniser on the training corpus
My_Tokeniser = Tokeniser(VOCAB_SIZE)
My_Tokeniser.train(train_corpus)

train_data = torch.tensor(My_Tokeniser.encode(train_corpus), dtype=torch.long)
test_data = torch.tensor(My_Tokeniser.encode(test_corpus), dtype=torch.long)

model = LargeLanguageModel()
model = model.to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

PATH = "training-weights/"

print("Beginning LLM Training...")
for epoch in range(EPOCHS):
    # Sample batch of training data
    xb, yb = get_batch("train")

    # Get the loss
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    if epoch % EVAL_INTERVAL == 0:
        losses = estimate_loss()
        print(f"Epoch: {epoch}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
        torch.save(model.state_dict(), PATH + f'weights_{epoch}.pth')

print("Finished LLM Training!")

print("\nGENERATION EXAMPLE:\n")
model.eval()
idx = torch.zeros((1, 1), dtype=torch.long, device=device)
out = model.generate(idx, max_new_tokens=1000).tolist()[0]
print(My_Tokeniser.decode(out))
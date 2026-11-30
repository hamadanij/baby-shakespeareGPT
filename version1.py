import os
import torch
import torch.nn as nn
from torch.nn import functional as F

# 1. Your Training Text (Keep the same character set so locker IDs stay consistent!)
text = "First Citizen: Before we proceed any further, hear me speak. All: Speak, speak."

# 2. Vocab & Lockers (Your exact variable names)
chars = sorted(set(text))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda string: [stoi[ch] for ch in string]
decode = lambda token_ids: ''.join([itos[token_id] for token_id in token_ids])

# 3. GPU Box & 90/10 Split
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

# 4. Batch Slicer
batch_size, block_size = 4, 8
def get_batch(split):
    box = train_data if split == 'train' else val_data
    ix = torch.randint(len(box) - block_size, (batch_size,))
    x = torch.stack([box[i : i + block_size] for i in ix])
    y = torch.stack([box[i + 1 : i + block_size + 1] for i in ix])
    return x, y

# 5. Model
class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.guess_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, input_ids, targets=None):
        logits = self.guess_table(input_ids)
        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)
        return logits, loss

    def generate(self, input_ids, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(input_ids)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            input_ids = torch.cat((input_ids, next_id), dim=1)
        return input_ids

# 6. Load Sourdough Starter -> Train More -> Save Over Same File
model = BigramLanguageModel(vocab_size)
if os.path.exists("brain.pt"):
    model.load_state_dict(torch.load("brain.pt", weights_only=True))

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

for step in range(2000):
    xb, yb = get_batch('train')
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

torch.save(model.state_dict(), "brain.pt")

start_box = torch.zeros((1, 1), dtype=torch.long)
print(decode(model.generate(start_box, max_new_tokens=100)[0].tolist()))

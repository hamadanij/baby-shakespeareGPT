# baby-shakespeare

Trained a local LLM from scratch in Python using PyTorch, inspired by Andrej Karpathy's *"Let's build GPT."*

Baby Shakespeare GPT walks through the core steps of creating and training a Transformer from the ground up. First, it pulls every unique character from the input text in ASCII order and translates string inputs into integer IDs (`stoi` / `itos`) so the model can actually do math on them. From there, it assigns 90% of the data as training data while holding back 10% as unseen validation data to check accuracy and adjust the weights in the embedding and attention matrices.

In `version1`, the model only looked 1 character back at a time (a Bigram model). It picked up spacing and punctuation fast, but then hit the limit of its precision. It couldn't see earlier words in the sentence, it kept coin-flipping between letters (`Befoce` vs. `Before`). 

To fix that in `v2`, I added seat positions and Self-Attention (`Query`, `Key`, and `Value`) with `torch.tril`—basically a triangle blanket that covers up the top-right half of the grid with `-inf` so letters can only look backward at past context and never cheat by peeking at future letters. Finally, on every step, it zeros out old gradients (`zero_grad`), calculates how wrong each guess was (`backward`), nudges the weights downhill (`step`), and saves the updated brain to `gpt_brain.pt` like a sourdough starter so it keeps getting smarter across runs instead of starting over from scratch.

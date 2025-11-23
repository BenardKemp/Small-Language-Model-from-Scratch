import torch
import torch.nn as nn

# Converts token IDs into vectors
class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size, dim):
        super().__init__()

        # Learnable embedding table of shape [vocab_size, dim]
        self.embedding = nn.Embedding(vocab_size, dim)

    def forward(self, x):
        # Input: x of shape [batch, sequence_length]
        # Output: embedded tokens [batch, sequence_length, dim]
        return self.embedding(x)
    
class SelfAttention(nn.Module):
    def __init__(self, dim, heads=4):
        super().__init__()

        self.heads = heads
        self.scale = dim ** -0.5  # Scaling factor for stable attention scores

        # One linear layer produces queries, keys, and values (Q, K, V)
        self.to_qkv = nn.Linear(dim, dim * 3)

        # Final linear layer mixes attention heads
        self.out = nn.Linear(dim, dim)

    def forward(self, x):
        # x shape: [batch, seq_len, dim]
        b, n, d = x.shape

        # Compute Q, K, V then split into three equal chunks
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = qkv

        # Reshape for multi-head attention:
        # [batch, seq_len, heads, dim_per_head]
        q = q.view(b, n, self.heads, -1)
        k = k.view(b, n, self.heads, -1)
        v = v.view(b, n, self.heads, -1)

        # Compute attention scores = QKᵀ / sqrt(dim)
        attn = (q @ k.transpose(-2, -1)) * self.scale

        # Apply softmax over keys (last dimension)
        attn = attn.softmax(dim=-1)

        # Weighted sum of values
        out = (attn @ v)

        # Flatten multi-head output back into [batch, seq_len, dim]
        out = out.reshape(b, n, d)

        # Final linear projection
        return self.out(out)
    
class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim=4*256):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),  # Expansion
            nn.GELU(),                   # Non-linearity
            nn.Linear(hidden_dim, dim)   # Compression
        )

    def forward(self, x):
        return self.net(x)
    
class TransformerBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()

        self.attn = SelfAttention(dim, heads)
        self.ff = FeedForward(dim)

        # Layer normalization stabilizes training
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)

    def forward(self, x):
        # Attention with residual connection
        x = x + self.attn(self.ln1(x))

        # Feedforward with residual connection
        x = x + self.ff(self.ln2(x))

        return x
    
class TinySLM(nn.Module):
    def __init__(self, vocab_size, dim=256, depth=8, heads=4):
        super().__init__()

        # Token embeddings: convert IDs to vectors
        self.token_embedding = nn.Embedding(vocab_size, dim)

        # Positional embeddings: learn where each token is in sequence
        self.pos_embedding = nn.Embedding(512, dim)

        # Stack multiple transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(dim, heads) for _ in range(depth)
        ])

        self.ln = nn.LayerNorm(dim)     # Final normalization
        self.output = nn.Linear(dim, vocab_size)  # Predict next token

    def forward(self, x):
        # x: [batch, seq_len]
        b, n = x.shape

        # Create a position index tensor
        pos = torch.arange(n).unsqueeze(0).to(x.device)

        # Combine token + positional embeddings
        x = self.token_embedding(x) + self.pos_embedding(pos)

        # Pass through all transformer blocks
        for block in self.blocks:
            x = block(x)

        # Normalize and project back into vocabulary space
        x = self.ln(x)
        logits = self.output(x)

        # Output: [batch, seq_len, vocab_size]
        return logits
    
model = TinySLM(vocab_size=30000).cuda()

# AdamW helps stabilize training
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

# CrossEntropyLoss is standard for next-token prediction
criterion = nn.CrossEntropyLoss()

for epoch in range(200):

    # Fetch a batch: 
    # inputs: [batch, seq_len]
    # labels: same, shifted by one position
    inputs, labels = get_batch()

    logits = model(inputs)

    # Reshape logits for CE loss:
    # [batch * seq_len, vocab_size]
    loss = criterion(
        logits.view(-1, logits.size(-1)),
        labels.view(-1)
    )

    # Zero gradients, backprop, update weights
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    print("Epoch:", epoch, "Loss:", loss.item())

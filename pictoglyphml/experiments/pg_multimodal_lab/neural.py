"""Optional PyTorch experiments; CPU-only smoke tests are deliberately separate."""
import numpy as np


def _device(config, seed):
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(config.get("cpu_threads", 4))
    device = torch.device(config.get("device", "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA is unavailable")
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    return torch, device


def contrastive(train_a, train_b, val_a, val_b, config, seed, method="infonce"):
    torch, device = _device(config, seed)
    nn = torch.nn
    dimension = config.get("joint_dimension", 64)
    left = nn.Sequential(nn.Linear(train_a.shape[1], dimension * 2), nn.GELU(), nn.Linear(dimension * 2, dimension)).to(device)
    right = nn.Sequential(nn.Linear(train_b.shape[1], dimension * 2), nn.GELU(), nn.Linear(dimension * 2, dimension)).to(device)
    optimizer = torch.optim.AdamW(list(left.parameters()) + list(right.parameters()), lr=config.get("learning_rate", .001))
    a, b = [torch.as_tensor(x, dtype=torch.float32, device=device) for x in (train_a, train_b)]
    generator = torch.Generator().manual_seed(seed)
    batch = config.get("batch_size", 128)
    for _ in range(config.get("epochs", 12)):
        for ix in torch.randperm(len(a), generator=generator).split(batch):
            if len(ix) < 2:
                continue
            x = nn.functional.normalize(left(a[ix.to(device)]))
            y = nn.functional.normalize(right(b[ix.to(device)]))
            logits = x @ y.T / .07
            targets = torch.arange(len(ix), device=device)
            if method == "sigmoid":
                loss = nn.functional.binary_cross_entropy_with_logits(logits, torch.eye(len(ix), device=device), pos_weight=torch.tensor(float(len(ix)-1), device=device))
            else:
                loss = (nn.functional.cross_entropy(logits, targets) + nn.functional.cross_entropy(logits.T, targets)) / 2
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.inference_mode():
        left.eval()
        right.eval()
        return tuple(nn.functional.normalize(model(torch.as_tensor(value, dtype=torch.float32, device=device))).cpu().numpy() for model, value in ((left, val_a), (right, val_b)))


def sequence_transformer(train, val, labels, classes, config, seed):
    torch, device = _device(config, seed)
    nn = torch.nn
    vocabulary = {label: i + 2 for i, label in enumerate(classes)}
    encode = lambda contexts: torch.tensor([[vocabulary.get(token, 1) if token else 0 for token in context] for context in contexts], dtype=torch.long, device=device)
    x, v = encode(train), encode(val)
    y = torch.tensor([vocabulary[label] - 2 for label in labels], device=device)
    width = 64

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.tokens = nn.Embedding(len(classes) + 2, width)
            self.positions = nn.Embedding(x.shape[1] + 1, width)
            self.query = nn.Parameter(torch.zeros(1, 1, width))
            self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(width, 4, 128, batch_first=True, dropout=.1), 2)
            self.head = nn.Linear(width, len(classes))

        def forward(self, tokens):
            embedded = torch.cat([self.query.expand(len(tokens), 1, -1), self.tokens(tokens)], 1)
            positions = torch.arange(embedded.shape[1], device=tokens.device)
            return self.head(self.encoder(embedded + self.positions(positions))[..., 0, :])

    model = Model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.get("learning_rate", .001))
    generator = torch.Generator().manual_seed(seed)
    for _ in range(config.get("epochs", 12)):
        model.train()
        for indices in torch.randperm(len(x), generator=generator).split(config.get("batch_size", 128)):
            indices = indices.to(device)
            loss = nn.functional.cross_entropy(model(x[indices]), y[indices])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.inference_mode():
        return torch.cat([model(chunk).softmax(-1).cpu() for chunk in v.split(config.get("batch_size", 128))]).numpy()

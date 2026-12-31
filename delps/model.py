"""DeLPS equations. Only the generator and the two bases are trainable."""

import torch
from torch import nn
from torch.nn import functional as F


class Prompt(nn.Module):
    def __init__(self, initial, hidden=8, semantic=3, style=2, shared=False):
        super().__init__()
        self.length, width = initial.shape
        self.rank = semantic + style
        if min(hidden, semantic, style) < 1 or self.rank >= min(initial.shape):
            raise ValueError("Require positive widths and R < min(T, D)")
        self.shared = shared
        self.generator = nn.Sequential(
            nn.Linear(width, hidden),
            nn.ReLU(),
            nn.Linear(hidden, self.length * self.rank),
        )
        # Use Vh directly, including null-space rows if P_init is rank deficient.
        vh = torch.linalg.svd(initial.detach().float().cpu(), full_matrices=False).Vh
        self.sem = nn.Parameter(vh[:semantic].clone())
        self.sty = nn.Parameter(vh[semantic : self.rank].clone())

    def forward(self, words, distill=False):
        if self.shared:
            words = self.shared_word.expand_as(words)
        coeff = self.generator(words).reshape(-1, self.length, self.rank)
        style = self.sty
        if distill:
            # Keep the full student distribution but route KL only to B_sem.
            coeff, style = coeff.detach(), style.detach()
        return coeff @ torch.cat((self.sem, style))

    def penalties(self):
        basis = torch.cat((self.sem, self.sty))
        identity = torch.eye(self.rank, device=basis.device)
        return (
            (basis @ basis.T - identity).square().sum(),
            (self.sem @ self.sty.T).square().sum(),
        )


def project(gradient, semantic):
    """Right-multiply each style gradient by the semantic null-space projector."""
    return gradient - (gradient @ torch.linalg.pinv(semantic)) @ semantic


def update(model, optimizer, features, labels, bank, tau, kd, orth, decouple):
    optimizer.zero_grad(set_to_none=True)
    logits = model(features)
    ce = F.cross_entropy(logits, labels)
    # Project only the CE contribution. Preserve the explicit regularizers.
    ce.backward()
    with torch.no_grad():
        model.prompt.sty.grad.copy_(project(model.prompt.sty.grad, model.prompt.sem))
    teacher = teacher_logits(features, bank, tau, model.scale)
    student = model(features, distill=True)
    kl = F.kl_div(student.log_softmax(-1), teacher.softmax(-1), reduction="batchmean")
    norm, cross = model.prompt.penalties()
    (kd * kl + orth * norm + decouple * cross).backward()
    optimizer.step()
    return torch.stack([ce, kl, norm, cross]).detach()


@torch.no_grad()
def teacher_logits(features, bank, tau, scale):
    # bank [class, description, dim]. Each image gets its own class prototypes.
    similarity = torch.einsum("bd,ckd->bck", features, bank)
    weights = (similarity / tau).softmax(-1)
    targets = F.normalize(torch.einsum("bck,ckd->bcd", weights, bank), dim=-1)
    return scale * torch.einsum("bd,bcd->bc", features, targets)


class DeLPS(nn.Module):
    def __init__(self, clip, tokenize, length=8, **kwargs):
        super().__init__()
        self.clip = clip.eval().requires_grad_(False)
        self.tokenize = tokenize
        self.device = clip.token_embedding.weight.device
        ids = tokenize("a photo of a").to(self.device)
        if length < 4 or ids.argmax(-1).item() != 5:
            raise ValueError("Expected four initialization tokens and T >= 4")
        seed = clip.token_embedding(ids)[0, 1:5]
        initial = F.pad(seed, (0, 0, length - 4, 0))
        self.prompt = Prompt(initial, **kwargs).to(self.device)
        self.scale = clip.logit_scale.exp()

    @torch.no_grad()
    def set_classes(self, names):
        # Average only class BPE tokens, excluding SOS, EOT and padding.
        ids = self.tokenize(names).to(self.device)
        positions = torch.arange(ids.size(1), device=self.device)
        mask = (positions > 0) & (positions < ids.argmax(-1, keepdim=True))
        if not mask.any(1).all():
            raise ValueError("Empty class name")
        self.words = (self.clip.token_embedding(ids) * mask.unsqueeze(-1)).sum(
            1
        ) / mask.sum(1, keepdim=True)
        if self.prompt.shared and not hasattr(self.prompt, "shared_word"):
            self.prompt.register_buffer("shared_word", self.words.mean(0, keepdim=True))
        texts = ["X " * self.prompt.length + name + "." for name in names]
        ids = self.tokenize(texts).to(self.device)
        tokens = self.clip.token_embedding(ids)
        self.prefix = tokens[:, :1]
        self.suffix = tokens[:, 1 + self.prompt.length :]
        self.eot = ids.argmax(-1)

    def classifier(self, distill=False):
        ctx = self.prompt(self.words, distill)
        x = torch.cat((self.prefix, ctx, self.suffix), dim=1)
        x = x + self.clip.positional_embedding
        x = self.clip.transformer(x.transpose(0, 1)).transpose(0, 1)
        x = self.clip.ln_final(x)[torch.arange(len(x), device=x.device), self.eot]
        return F.normalize(x @ self.clip.text_projection, dim=-1)

    def forward(self, features, distill=False):
        return self.scale * features @ self.classifier(distill).T

    @torch.no_grad()
    def images(self, images):
        return F.normalize(self.clip.encode_image(images.to(self.device)), dim=-1)

    @torch.no_grad()
    def select(self, descriptions, features, k):
        ids = self.tokenize(descriptions, truncate=True).to(self.device)
        texts = F.normalize(self.clip.encode_text(ids), dim=-1)
        indices = (texts @ features.mean(0)).topk(k).indices
        return texts[indices], [descriptions[i] for i in indices.tolist()]

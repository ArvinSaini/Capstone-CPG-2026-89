"""Linear-chain CRF layer over the role logits."""
import torch
import torch.nn as nn


class LinearChainCRF(nn.Module):
    def __init__(self, num_tags):
        super().__init__()
        self.num_tags = num_tags
        self.transitions = nn.Parameter(torch.zeros(num_tags, num_tags))
        self.start = nn.Parameter(torch.zeros(num_tags))
        self.end = nn.Parameter(torch.zeros(num_tags))

    def nll(self, emissions, labels, mask):
        emissions = emissions.float()
        mask = mask.bool()
        lengths = mask.sum(1)
        keep = lengths > 0
        if not bool(keep.any()):
            return emissions.sum() * 0.0
        emissions, labels, mask, lengths = emissions[keep], labels[keep], mask[keep], lengths[keep]
        steps = emissions.shape[1]
        prefix = torch.arange(steps, device=mask.device).unsqueeze(0) < lengths.unsqueeze(1)
        if not torch.equal(prefix, mask):
            raise ValueError("real sentences must come first in every window")
        if bool((labels[mask] < 0).any()):
            raise ValueError("a real sentence has no label (-100); the CRF needs every real label")
        tags = labels.clamp(min=0)
        m = mask.float()
        emit = emissions.gather(2, tags.unsqueeze(2)).squeeze(2)
        score = self.start[tags[:, 0]] + (emit * m).sum(1)
        if steps > 1:
            score = score + (self.transitions[tags[:, :-1], tags[:, 1:]] * m[:, 1:]).sum(1)
        score = score + self.end[tags.gather(1, (lengths - 1).unsqueeze(1)).squeeze(1)]
        alpha = self.start + emissions[:, 0]
        for t in range(1, steps):
            nxt = torch.logsumexp(alpha.unsqueeze(2) + self.transitions, dim=1) + emissions[:, t]
            alpha = torch.where(mask[:, t:t + 1], nxt, alpha)
        log_z = torch.logsumexp(alpha + self.end, dim=1)
        return (log_z - score).sum()

    def viterbi(self, emissions):
        e = emissions.float()
        score = self.start + e[0]
        back = []
        for t in range(1, e.shape[0]):
            best, arg = (score.unsqueeze(1) + self.transitions).max(0)
            back.append(arg)
            score = best + e[t]
        last = int((score + self.end).argmax())
        path = [last]
        for arg in reversed(back):
            last = int(arg[last])
            path.append(last)
        return path[::-1]

    def marginals(self, emissions):
        e = emissions.float()
        n = e.shape[0]
        alpha = [self.start + e[0]]
        for t in range(1, n):
            alpha.append(torch.logsumexp(alpha[-1].unsqueeze(1) + self.transitions, 0) + e[t])
        beta = [self.end]
        for t in range(n - 1, 0, -1):
            beta.append(torch.logsumexp(self.transitions + (e[t] + beta[-1]).unsqueeze(0), 1))
        a, b = torch.stack(alpha), torch.stack(beta[::-1])
        log_z = torch.logsumexp(a[-1] + self.end, 0)
        return torch.exp(a + b - log_z)

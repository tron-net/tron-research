"""Slate v4 predictive field loss. Labels are consumed only after scoring."""

import torch
from torch.nn import functional as fn


def recentLoss(logits, ids, targets, pos, window):
    """Neural CE conditional on membership in the unique, tile-local recent set."""
    choices = fn.pad(ids, (window-1, 0), value=-1).unfold(0, window, 1)
    if pos is not None:
        age = torch.arange(window-1, -1, -1, device=ids.device)
        choices = choices.masked_fill(pos[:, None] < age, -1)
    choices = choices.sort(1).values
    unique = choices >= 0
    unique[:, 1:] &= choices[:, 1:] != choices[:, :-1]
    match = unique & (choices == targets[:, None])
    scores = logits.gather(1, choices.clamp_min(0))
    if scores.dtype in (torch.bfloat16, torch.float16):
        scores = scores.float()
    # At least the current ID survives; never normalize an empty support.
    logP = scores.masked_fill(~unique, -torch.inf).log_softmax(1)
    return -logP.masked_fill(~match, 0.).sum()/len(ids), match.any(1).float().mean()


def lossTerms(scores, targets, reset, cfg):
    n = scores.shape[1]
    labels = targets % n
    nextLoss = fn.cross_entropy(scores, labels)
    valid = torch.ones_like(labels[1:], dtype=torch.bool) if reset is None else ~reset[1:]
    ahead = fn.cross_entropy(scores[:-1], labels[1:], reduction="none")
    aheadLoss = (ahead*valid).sum()/valid.sum().clamp_min(1)
    demand = scores.softmax(-1).mean(0)
    balance = n*(demand-1/n).square().sum()
    rate = (scores-cfg.threshold).sigmoid().mean(-1)
    return dict(next=nextLoss, ahead=aheadLoss, balance=balance,
                budget=(rate-cfg.k/n).square().mean())


class FieldObjective:
    """All auxiliaries depend on the parameters exclusively through scores."""

    def __init__(self, scores, targets, reset, cfg):
        self.scores = scores
        self.cfg = cfg
        self.terms = lossTerms(scores, targets, reset, cfg)
        self.weights = cfg.weights if cfg.loss != "ce" else (0.,)*4
        self.grads = {key: torch.autograd.grad(term, scores, retain_graph=True)[0]
                      for (key, term), share in zip(self.terms.items(), self.weights) if share}

    def combine(self, base):
        total = self.scores.new_zeros(())
        logs = {key: term.detach() for key, term in self.terms.items()}
        if self.grads:
            norm = base.norm()
            logs["ceFieldNorm"] = norm
        for (key, term), share in zip(self.terms.items(), self.weights):
            weight = self.scores.new_tensor(share)
            if share:
                grad = self.grads[key]
                length = grad.norm()
                dot = (grad*base).sum()
                logs[key+"Norm"] = length
                logs[key+"Cos"] = dot/(norm*length).clamp_min(1e-12)
                logs[key+"Conflict"] = (dot < 0).float()
                if self.cfg.loss == "adaptive":
                    ratio = self.cfg.beta*norm/(sum(self.weights)*(length+1e-12))
                    weight = weight*ratio.clamp_max(1)*(dot > 0)
                total = total + weight*term
            logs[key+"Weight"] = weight
            logs[key+"Weighted"] = weight*term.detach()
        return total, logs

    def backward(self, lm, scale, stats):
        """Intercept the ordinary CE adjoint once; preserve microbatch scaling."""
        auxiliary = None

        @torch.no_grad()
        def mix(upstream):
            nonlocal auxiliary
            auxiliary, logs = self.combine(upstream/scale)
            stats.update(logs)
            return upstream + scale*sum(logs[key+"Weight"]*grad for key, grad in self.grads.items())

        with self.scores.register_hook(mix):
            (lm*scale).backward()
        if auxiliary is None:
            raise RuntimeError("disconnected field objective")
        return auxiliary


def fieldLoss(scores, targets, reset, lm, cfg):
    """Ordinary differentiable scalar API and oracle for the one-pass trainer."""
    objective = FieldObjective(scores, targets, reset, cfg)
    base = torch.autograd.grad(lm, scores, retain_graph=True)[0] if objective.grads else None
    return objective.combine(base)

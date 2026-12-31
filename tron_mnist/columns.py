"""Fixed-size spatial field and locally plastic, competitive Tron columns."""
import torch
import torch.nn.functional as F


class PlasticColumns:
    """Sparse field-to-column roots with bounded, gradient-free local plasticity.

    Class-labelled columns compete within each class.  Mini-batch sufficient
    statistics update roots; no example or image is retained in model state.
    """
    def __init__(self, device, seed=0, columns_per_class=16, roots=64,
                 rate=.35, reward_rate=.08, rewire=True, reward=True, sleep=True,
                 batch_size=256):
        self.device = torch.device(device)
        self.columns_per_class, self.roots = columns_per_class, roots
        self.rate, self.reward_rate = rate, reward_rate
        self.rewire, self.reward, self.sleep = rewire, reward, sleep
        self.batch_size = batch_size
        self.columns = 10 * columns_per_class
        generator = torch.Generator().manual_seed(seed)
        self.indices = torch.randint(196, (self.columns, roots), generator=generator).to(device)
        self.weights = (torch.rand((self.columns, roots), generator=generator) * .1 + .05).to(device)
        self.eligibility = torch.zeros_like(self.weights)
        self.utility = torch.zeros_like(self.weights)
        # A fixed ring of aggregated root updates, never individual examples.
        self.replay = torch.zeros((4, self.columns, roots), device=device)
        self.lateral = torch.zeros((196, 4), device=device)
        sites = torch.arange(196, device=device)
        row, col = sites // 14, sites % 14
        self.neighbors = torch.stack(((row - 1).clamp(0, 13) * 14 + col,
                                      (row + 1).clamp(0, 13) * 14 + col,
                                      row * 14 + (col - 1).clamp(0, 13),
                                      row * 14 + (col + 1).clamp(0, 13)), 1)
        self.step = 0
        if self.state_numbers() > 2_000_000:
            raise ValueError('plastic state exceeds 2M numbers')

    def state_tensors(self):
        return (self.indices, self.weights, self.eligibility, self.utility,
                self.replay, self.lateral, self.neighbors)

    def state_numbers(self):
        return sum(t.numel() for t in self.state_tensors())

    def state_bytes(self):
        return sum(t.numel() * t.element_size() for t in self.state_tensors())

    def _field(self, images):
        x = images.reshape(-1, 14, 2, 14, 2).mean((2, 4)).flatten(1)
        # Learned four-neighbour connections, bounded and local at borders.
        return (x + .25 * (x[:, self.neighbors] * self.lateral).sum(-1)).clamp(0, 1)

    def _scores(self, x):
        dense = self.weights.new_zeros((self.columns, 196))
        dense.scatter_add_(1, self.indices, self.weights)
        mask = torch.zeros_like(dense)
        mask.scatter_add_(1, self.indices, torch.ones_like(self.weights))
        return (2 * (x @ dense.T) - x.square() @ mask.T - self.weights.square().sum(1)) / self.roots

    @torch.no_grad()
    def predict(self, images, query_batch=512):
        outputs = []
        for batch in images.split(query_batch):
            scores = self._scores(self._field(batch)).reshape(-1, 10, self.columns_per_class)
            outputs.append(scores.amax(2).argmax(1))
        return torch.cat(outputs)

    @torch.no_grad()
    def write(self, images, labels):
        for x, y in zip(images.split(self.batch_size), labels.split(self.batch_size)):
            self._learn_batch(x, y)

    def _learn_batch(self, images, labels):
        x = self._field(images)
        scores = self._scores(x).reshape(-1, 10, self.columns_per_class)
        # The target class chooses one column; global winner supplies reward.
        target_scores = scores[torch.arange(len(x), device=x.device), labels]
        target = labels * self.columns_per_class + target_scores.argmax(1)
        routed = F.one_hot(target, self.columns).to(x.dtype)
        counts = routed.sum(0).unsqueeze(1)
        means = (routed.T @ x).gather(1, self.indices) / counts.clamp_min(1)
        delta = self.rate * (means - self.weights) * (counts > 0)
        winner = scores.flatten(1).argmax(1)
        reward = (winner // self.columns_per_class == labels).to(x.dtype) * 2 - 1
        signed = F.one_hot(winner, self.columns).to(x.dtype) * reward[:, None]
        trace = (signed.T @ x).gather(1, self.indices) / len(x)
        self.eligibility.mul_(.8).add_(trace)
        if self.reward:
            delta = delta + self.reward_rate * self.eligibility
        self.weights.add_(delta).clamp_(0, 1)
        self.utility.mul_(.95).add_(means.abs() * (counts > 0), alpha=.05)
        # Neighbour -> field-site delta rule; target is the site's own activity.
        neighbors = x[:, self.neighbors]
        self.lateral.add_(.01 * ((x[:, :, None] - neighbors * self.lateral) * neighbors).mean(0)).clamp_(0, .5)
        if self.sleep:
            slot = self.step % len(self.replay)
            self.replay[slot].copy_(delta)
            if (self.step + 1) % len(self.replay) == 0:
                self.weights.add_(self.replay.mean(0), alpha=.1).clamp_(0, 1)
        if self.rewire and (self.step + 1) % 4 == 0:
            # Prune least-used root; grow a local neighbour of the most useful root.
            rows = torch.arange(self.columns, device=x.device)
            weak = self.utility.argmin(1)
            strong = self.utility.argmax(1)
            site = self.indices[rows, strong]
            self.indices[rows, weak] = self.neighbors[site, (self.step // 4) % 4]
            self.weights[rows, weak] = .05
            self.utility[rows, weak] = 0
            self.eligibility[rows, weak] = 0
            self.replay[:, rows, weak] = 0
        self.step += 1

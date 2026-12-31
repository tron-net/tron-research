"""A spatial field with one-shot episodic slot writes and competitive reads."""
import torch
import torch.nn.functional as F


def field(images, resolution, edge_weight):
    if resolution == 14:
        images = images.reshape(-1, 14, 2, 14, 2).mean((2, 4))
    elif resolution != 28:
        raise ValueError('field resolution must be 14 or 28')
    planes = [images.flatten(1)]
    if edge_weight:
        # Fixed local field differences, not learned convolutions.
        dx = F.pad(images[:, :, 1:] - images[:, :, :-1], (0, 1))
        dy = F.pad(images[:, 1:, :] - images[:, :-1, :], (0, 0, 0, 1))
        planes.extend((edge_weight * dx.flatten(1), edge_weight * dy.flatten(1)))
    return torch.cat(planes, 1).contiguous()


class EpisodicField:
    """Unit-rate corrective writes into unique slots, similarity winner retrieval.

    Unlike an optimizer, admission does not backpropagate or iterate over examples.
    The label and field key are both acquired during the timed writes.
    """
    def __init__(self, capacity, resolution, edge_weight, device):
        self.resolution, self.edge_weight = resolution, edge_weight
        width = resolution * resolution * (3 if edge_weight else 1)
        self.keys = torch.empty((capacity, width), device=device)
        self.norms = torch.empty(capacity, device=device)
        self.labels = torch.empty(capacity, dtype=torch.long, device=device)
        self.count = 0

    @torch.no_grad()
    def write(self, images, labels):
        n = len(images)
        if self.count + n > len(self.keys):
            raise ValueError('episode capacity exceeded')
        key = field(images, self.resolution, self.edge_weight)
        s = slice(self.count, self.count + n)
        self.keys[s].copy_(key)
        self.norms[s].copy_(key.square().sum(1))
        self.labels[s].copy_(labels)
        self.count += n

    @torch.no_grad()
    def predict(self, images, k=1, query_batch=128, slot_batch=8192):
        if not self.count or k > self.count or k < 1:
            raise ValueError('not enough occupied episodes')
        output = []
        for chunk in images.split(query_batch):
            q = field(chunk, self.resolution, self.edge_weight)
            qn = q.square().sum(1, keepdim=True)
            best_d = q.new_full((len(q), k), float('inf'))
            best_y = torch.zeros((len(q), k), dtype=torch.long, device=q.device)
            for start in range(0, self.count, slot_batch):
                end = min(start + slot_batch, self.count)
                dist = (qn + self.norms[start:end][None] - 2 * (q @ self.keys[start:end].T)).clamp_min_(0)
                nk = min(k, end - start)
                d, idx = dist.topk(nk, dim=1, largest=False, sorted=True)
                labels = self.labels[start:end][idx]
                all_d = torch.cat((best_d, d), 1)
                all_y = torch.cat((best_y, labels), 1)
                best_d, idx = all_d.topk(k, dim=1, largest=False, sorted=True)
                best_y = all_y.gather(1, idx)
            # Weighted competitive vote gives the winner a continuous similarity advantage.
            classes = torch.arange(10, device=q.device)
            votes = ((best_y.unsqueeze(-1) == classes) / (best_d.unsqueeze(-1) + 1e-4)).sum(1)
            output.append(votes.argmax(1))
        return torch.cat(output)

    def state_bytes(self):
        return sum(x.numel() * x.element_size() for x in (self.keys, self.norms, self.labels))

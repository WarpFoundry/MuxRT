"""Device row selections for a decoder's immutable verification tree."""


class TreeRows:
    def __init__(self, parents, device):
        import torch

        self.children = [[] for _ in parents]
        for node, parent in enumerate(parents[1:], 1):
            self.children[parent].append(node)

        # A fork's continuation uses prefixes of the same device index vector.
        # Dense paths need only a slice, including the root-only case.
        offsets = {}
        packed = []
        for leaf, children in enumerate(self.children):
            if children:
                continue
            path = [leaf]
            while path[-1]:
                path.append(parents[path[-1]])
            path.reverse()
            if leaf == len(path) - 1:
                continue
            offset = len(packed)
            packed.extend(path)
            for depth, node in enumerate(path):
                if node != depth and node not in offsets:
                    offsets[node] = (offset, depth + 1)
        indices = torch.tensor(packed, dtype=torch.long, device=device)
        self.indices = {node: indices.narrow(0, offset, count)
                        for node, (offset, count) in offsets.items()}

    def select(self, tensor, last):
        index = self.indices.get(last)
        if index is None:
            return tensor[:, :last + 1]
        return tensor.index_select(1, index)

    def features(self, taps, last):
        import torch

        index = self.indices.get(last)
        if index is None:
            return torch.cat([tap[:, :last + 1] for tap in taps], dim=-1)
        return torch.cat(taps, dim=-1).index_select(1, index)

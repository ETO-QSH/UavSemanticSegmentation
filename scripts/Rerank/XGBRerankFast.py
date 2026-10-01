class XGBRerankFast(nn.Module):
    def __init__(self, pth_path, chunk_size=65536):
        super().__init__()

        data = torch.load(pth_path, map_location='cpu', weights_only=False)

        self.num_features = int(data['num_features'])
        self.num_classes = int(data['num_classes'])
        self.num_trees = int(data['num_trees'])
        self.trees_per_class = int(data['trees_per_class'])
        self.max_depth = int(data['max_depth'])
        self.chunk_size = chunk_size

        num_trees_flat = self.num_classes * self.trees_per_class

        for depth in range(self.max_depth):
            self.register_buffer(f'split_feature_{depth}', data['split_feature'][depth].reshape(num_trees_flat, -1).long())
            self.register_buffer(f'split_threshold_{depth}', data['split_threshold'][depth].reshape(num_trees_flat, -1).float())
            self.register_buffer(f'split_default_{depth}', data['split_default'][depth].reshape(num_trees_flat, -1).long())

        self.register_buffer('leaf_table', data['leaf_table'].reshape(num_trees_flat, -1).float())
        self.register_buffer('base_score', data['base_score'].float())

    @torch.no_grad()
    def _predict_chunk(self, X):
        num_samples = X.shape[0]
        num_trees_flat = self.num_classes * self.trees_per_class

        path = torch.zeros((num_samples, num_trees_flat), dtype=torch.long, device=X.device)

        invalid = torch.isnan(X) | torch.isinf(X)

        for depth in range(self.max_depth):
            split_feature = getattr(self, f'split_feature_{depth}')
            split_threshold = getattr(self, f'split_threshold_{depth}')
            split_default = getattr(self, f'split_default_{depth}')

            feature = torch.gather(split_feature.unsqueeze(0).expand(num_samples, -1, -1), 2, path.unsqueeze(-1)).squeeze(-1)
            threshold = torch.gather(split_threshold.unsqueeze(0).expand(num_samples, -1, -1), 2, path.unsqueeze(-1)).squeeze(-1)
            default_right = torch.gather(split_default.unsqueeze(0).expand(num_samples, -1, -1), 2, path.unsqueeze(-1)).squeeze(-1)

            safe_feature = feature.clamp_min(0)

            values = torch.gather(X, 1, safe_feature)
            missing = torch.gather(invalid, 1, safe_feature)

            go_right = torch.where(missing, default_right.bool(), values >= threshold)

            active = feature >= 0

            go_right = torch.where(active, go_right, torch.zeros_like(go_right))

            path = path * 2 + go_right.long()

        leaf_values = torch.gather(self.leaf_table.unsqueeze(0).expand(num_samples, -1, -1), 2, path.unsqueeze(-1)).squeeze(-1)

        logits = leaf_values.view(num_samples, self.num_classes, self.trees_per_class).sum(dim=2) + self.base_score

        return logits

    @torch.no_grad()
    def forward(self, x):
        original_shape = x.shape

        x = x.reshape(-1, self.num_features)

        outputs = []

        for start in range(0, x.shape[0], self.chunk_size):
            end = min(start + self.chunk_size, x.shape[0])

            logits = self._predict_chunk(x[start:end])

            outputs.append(torch.argmax(logits, dim=-1))

        return torch.cat(outputs, dim=0).reshape(*original_shape[:-1])
        
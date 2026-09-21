import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path


ROOT = Path("scripts/work_dirs/rerank_xgboost")

TREE_CACHE = ROOT / "xgboost_depth8_lr0.025_mcw1_180_tree_cache.npz"
FP16_CACHE = ROOT / "xgboost_depth8_lr0.025_mcw1_180_fp16.npz"
CANDIDATES = ROOT / "loveda_val_pixel_candidates.npz"

NUM_CLASSES = 7
NUM_FEATURES = 7
NUM_TEST = 32
MAX_DEPTH = 6


class XGBRerankTorch(nn.Module):
    def __init__(self, tree_cache_path):
        super().__init__()

        data = np.load(tree_cache_path, allow_pickle=False)

        self.num_classes = int(len(data["base_score"]))
        self.num_features = NUM_FEATURES
        self.num_trees = int(len(data["tree_classes"]))

        self.register_buffer(
            "feature",
            torch.from_numpy(data["feature"].astype(np.int64))
        )
        self.register_buffer(
            "threshold",
            torch.from_numpy(data["threshold"].astype(np.float32))
        )
        self.register_buffer(
            "left",
            torch.from_numpy(data["left"].astype(np.int64))
        )
        self.register_buffer(
            "right",
            torch.from_numpy(data["right"].astype(np.int64))
        )
        self.register_buffer(
            "default",
            torch.from_numpy(data["default"].astype(np.int64))
        )
        self.register_buffer(
            "leaf",
            torch.from_numpy(data["leaf"].astype(np.float32))
        )
        self.register_buffer(
            "tree_offsets",
            torch.from_numpy(data["tree_offsets"].astype(np.int64))
        )
        self.register_buffer(
            "tree_classes",
            torch.from_numpy(data["tree_classes"].astype(np.int64))
        )
        self.register_buffer(
            "base_score",
            torch.from_numpy(data["base_score"].astype(np.float32))
        )

        print(
            f"[XGBRerankTorch] "
            f"classes={self.num_classes}, "
            f"features={self.num_features}, "
            f"trees={self.num_trees}, "
            f"nodes={len(self.feature)}"
        )

    def _predict_tree(self, X, tree_index):
        start = int(self.tree_offsets[tree_index])
        node = torch.zeros(
            X.shape[0],
            dtype=torch.long,
            device=X.device
        )

        for _ in range(MAX_DEPTH):
            index = start + node

            feature = self.feature[index]
            is_leaf = feature < 0

            if bool(is_leaf.all()):
                break

            safe_feature = feature.clamp(min=0)

            row_index = torch.arange(
                X.shape[0],
                device=X.device
            )

            value = X[row_index, safe_feature]

            threshold = self.threshold[index]

            left_node = self.left[index] - start
            right_node = self.right[index] - start
            default_node = self.default[index] - start

            missing = torch.isnan(value)

            next_node = torch.where(
                missing,
                default_node,
                torch.where(
                    value < threshold,
                    left_node,
                    right_node
                )
            )

            node = torch.where(
                is_leaf,
                node,
                next_node
            )

        index = start + node

        return self.leaf[index]

    def forward(self, X, return_prob=True):
        if X.shape[-1] != NUM_FEATURES:
            raise ValueError(
                f"XGB 输入必须是 {NUM_FEATURES} 维，"
                f"实际为 {X.shape[-1]} 维"
            )

        original_shape = X.shape
        X = X.reshape(-1, NUM_FEATURES)

        output = self.base_score.to(X.dtype).unsqueeze(0).expand(
            X.shape[0],
            -1
        ).clone()

        for tree_index in range(self.num_trees):
            tree_class = int(self.tree_classes[tree_index])

            output[:, tree_class] += self._predict_tree(
                X,
                tree_index
            ).to(X.dtype)

        if return_prob:
            output = F.softmax(output, dim=-1)

        return output.reshape(
            *original_shape[:-1],
            self.num_classes
        )


def load_cache(path):
    return np.load(
        path,
        mmap_mode="r",
        allow_pickle=False
    )


def compare_cache(fp32_data, fp16_data):
    print("\n" + "=" * 80)
    print("[1] FP32 / FP16 CACHE CHECK")
    print("=" * 80)

    keys = [
        "feature",
        "threshold",
        "left",
        "right",
        "default",
        "leaf",
        "tree_offsets",
        "tree_classes",
        "base_score",
    ]

    for key in keys:
        a = np.asarray(fp32_data[key])
        b = np.asarray(fp16_data[key])

        print(f"\n{key}")

        print("  shape:", a.shape, b.shape)
        print("  dtype:", a.dtype, b.dtype)

        if not np.array_equal(a.shape, b.shape):
            print("  [ERROR] shape mismatch")
            continue

        if key in [
            "feature",
            "left",
            "right",
            "default",
            "tree_offsets",
            "tree_classes",
        ]:
            equal = np.array_equal(a, b)
            print("  exact equal:", equal)

        elif key in ["threshold", "leaf", "base_score"]:
            diff = np.abs(
                a.astype(np.float64) -
                b.astype(np.float64)
            )

            print("  max abs diff :", diff.max())
            print("  mean abs diff:", diff.mean())


def main():
    print("=" * 80)
    print("XGBRerankTorch 小样本验证")
    print("=" * 80)

    for path in [
        TREE_CACHE,
        FP16_CACHE,
        CANDIDATES,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    # ------------------------------------------------------------------
    # 1. 加载两个 cache
    # ------------------------------------------------------------------
    fp32_data = load_cache(TREE_CACHE)
    fp16_data = load_cache(FP16_CACHE)

    compare_cache(
        fp32_data,
        fp16_data
    )

    # ------------------------------------------------------------------
    # 2. 构建 PyTorch 模块
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("[2] BUILD PYTORCH MODULE")
    print("=" * 80)

    model = XGBRerankTorch(TREE_CACHE)
    model.eval()

    # ------------------------------------------------------------------
    # 3. 随机取 32 个输入
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("[3] LOAD TEST INPUT")
    print("=" * 80)

    data = np.load(
        CANDIDATES,
        mmap_mode="r",
        allow_pickle=False
    )

    X_all = data["X"]

    rng = np.random.default_rng(42)

    indices = rng.choice(
        len(X_all),
        size=NUM_TEST,
        replace=False
    )

    X_test = np.asarray(
        X_all[indices],
        dtype=np.float32
    )

    print("X shape:", X_all.shape)
    print("X_test shape:", X_test.shape)
    print("X_test dtype:", X_test.dtype)

    # ------------------------------------------------------------------
    # 4. PyTorch raw margin
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("[4] PYTORCH PREDICTION")
    print("=" * 80)

    X_torch = torch.from_numpy(X_test)

    with torch.no_grad():
        torch_margin = model(
            X_torch,
            return_prob=False
        )

        torch_prob = F.softmax(
            torch_margin,
            dim=-1
        )

    torch_margin = torch_margin.numpy()
    torch_prob = torch_prob.numpy()

    print("margin shape:", torch_margin.shape)
    print("prob shape:", torch_prob.shape)

    print("\nmargin:")
    print(torch_margin)

    print("\nprob:")
    print(torch_prob)

    print("\nclass:")
    print(np.argmax(torch_prob, axis=1))

    # ------------------------------------------------------------------
    # 5. 验证概率和
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("[5] OUTPUT CHECK")
    print("=" * 80)

    prob_sum = torch_prob.sum(axis=1)

    print(
        "prob sum min:",
        prob_sum.min()
    )

    print(
        "prob sum max:",
        prob_sum.max()
    )

    print(
        "all finite:",
        np.isfinite(torch_prob).all()
    )

    print(
        "margin finite:",
        np.isfinite(torch_margin).all()
    )

    # ------------------------------------------------------------------
    # 6. 保存 PyTorch 参考输出
    # ------------------------------------------------------------------
    output_path = ROOT / "xgb_torch_reference.npz"

    np.savez(
        output_path,
        X=X_test,
        margin=torch_margin,
        prob=torch_prob,
        indices=indices
    )

    print("\nSaved:")
    print(output_path)

    # ------------------------------------------------------------------
    # 7. state_dict 检查
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("[6] STATE_DICT")
    print("=" * 80)

    state_dict = model.state_dict()

    total_bytes = 0

    for name, value in state_dict.items():
        size = value.numel() * value.element_size()
        total_bytes += size

        print(
            f"{name:20s} "
            f"shape={str(tuple(value.shape)):18s} "
            f"dtype={str(value.dtype):12s} "
            f"size={size / 1024 / 1024:.3f} MB"
        )

    print(
        f"\nTotal state_dict: "
        f"{total_bytes / 1024 / 1024:.3f} MB"
    )

    print("\n" + "=" * 80)
    print("CHECK FINISHED")
    print("=" * 80)


if __name__ == "__main__":
    main()
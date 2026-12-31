"""Shared experiment identifiers for training, evaluation and checkpoint loading."""

# Old checkpoints recorded these identifiers in their filenames and metadata.
LEGACY = {
    "strong": "ours_k3",
    "strong5": "ours_k5",
    "strong9": "ours_k9",
    "both": "ours_rotation_k3",
    "both5": "ours_rotation_k5",
    "both9": "ours_rotation_k9",
}
OURS = tuple(LEGACY.values())
DEFAULT = "ours_k5"


def canonical_arm(arm):
    return LEGACY.get(arm, arm)


def base_arm(arm):
    arm = canonical_arm(arm)
    if arm in OURS:
        return arm.rsplit("_k", 1)[0]
    return arm[:-1] if arm[-1] in "59" else arm


def kof(arm):
    arm = canonical_arm(arm)
    return 9 if arm.endswith("9") else (5 if arm.endswith("5") else 3)


def checkpoint_path(folder, seed, arm):
    """Prefer the current filename when an archived copy also exists."""
    arm = canonical_arm(arm)
    current = folder / f"{seed}_{arm}_pool1.pt"
    if current.exists():
        return current
    if arm == "plain":
        return folder / f"{seed}_plain.pt"
    for old, new in LEGACY.items():
        if arm == new:
            archived = folder / f"{seed}_{old}_pool1.pt"
            if archived.exists():
                return archived
    return current

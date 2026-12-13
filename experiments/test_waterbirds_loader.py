from dataset.waterbirds.waterbirds_loader import (
    create_waterbirds_dataloader,
    audit_waterbirds
)

# ==========================================
# A. Load 95% correlation dataset
# ==========================================

train_95, train_loader_95 = create_waterbirds_dataloader(
    split="train",
    correlation="95",
    batch_size=32
)

print("95% Training dataset:")
audit_waterbirds(train_95)


# ==========================================
# B. Load 100% correlation dataset
# ==========================================

train_100, train_loader_100 = create_waterbirds_dataloader(
    split="train",
    correlation="100",
    batch_size=32
)

print("100% Training dataset:")
audit_waterbirds(train_100)


# ==========================================
# C. Load validation and test
# ==========================================

val_dataset, val_loader = create_waterbirds_dataloader(
    split="validation",
    correlation="95",
    batch_size=32
)

test_dataset, test_loader = create_waterbirds_dataloader(
    split="test",
    correlation="95",
    batch_size=32
)

print("Validation dataset:")
audit_waterbirds(val_dataset)

print("Test dataset:")
audit_waterbirds(test_dataset)


# ==========================================
# D. Inspect one batch
# ==========================================

batch = next(iter(train_loader_95))

print("Image shape:", batch["image"].shape)
print("Target labels:", batch["target"])
print("Group labels:", batch["group"])
print("Background labels:", batch["metadata"]["place"])
print("Bird species IDs:", batch["metadata"]["bird"])


"""
Waterbirds Dataset Loader
-------------------------
Source: grodino/waterbirds (Hugging Face)

Supports:
    - 95% training correlation (original dataset)
    - 100% training correlation (derived by filtering minority groups)
    - train, validation and test splits
    - PyTorch DataLoader
    - Group metadata and dataset auditing

Group IDs:
    0 = Landbird + Land background
    1 = Landbird + Water background
    2 = Waterbird + Land background
    3 = Waterbird + Water background
"""

from typing import Optional, Callable, Dict, Any
from datasets import load_dataset
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import pandas as pd


# --------------------------------------------------
# 1. Dataset configuration
# --------------------------------------------------

DATASET_NAME = "grodino/waterbirds"

LABEL_NAMES = {
    0: "landbird",
    1: "waterbird"
}

PLACE_NAMES = {
    0: "land",
    1: "water"
}

GROUP_NAMES = {
    0: "landbird_land",
    1: "landbird_water",
    2: "waterbird_land",
    3: "waterbird_water"
}


# --------------------------------------------------
# 2. Group ID generation
# --------------------------------------------------

def get_group_id(label: int, place: int) -> int:
    """
    Generate a group ID using target label and background.

    label:
        0 = landbird
        1 = waterbird

    place:
        0 = land
        1 = water
    """
    return int(label) * 2 + int(place)


# --------------------------------------------------
# 3. Waterbirds PyTorch Dataset
# --------------------------------------------------

class WaterbirdsDataset(Dataset):

    def __init__(
        self,
        split: str = "train",
        correlation: str = "95",
        transform: Optional[Callable] = None,
        image_size: int = 224,
        hf_dataset=None
    ):
        """
        Args:
            split:
                "train", "validation", or "test"

            correlation:
                "95" or "100"

            transform:
                Optional custom image transformation.

            image_size:
                Default image resize dimension.
                Used only when transform is not provided.

            hf_dataset:
                Optional preloaded Hugging Face split.
                Mainly useful for testing and reuse.
        """

        if split not in ["train", "validation", "test"]:
            raise ValueError(
                "split must be train, validation, or test"
            )

        if correlation not in ["95", "100"]:
            raise ValueError(
                "correlation must be '95' or '100'"
            )

        self.split = split
        self.correlation = correlation

        # Default transformation:
        # Resize images to 224x224 and convert to tensors.
        # Normalization is intentionally left to the model pipeline.
        if transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor()
            ])
        else:
            self.transform = transform

        # Load the requested Hugging Face split.
        if hf_dataset is None:
            hf_dataset = load_dataset(
                DATASET_NAME,
                split=split
            )

        self.data = hf_dataset

        # --------------------------------------------------
        # Create 100% correlation training variant.
        # Only minority training groups are removed.
        # Validation and test remain unchanged.
        # --------------------------------------------------

        if correlation == "100" and split == "train":

            selected_indices = []

            for index, example in enumerate(self.data):

                label = int(example["label"])
                place = int(example["place"])

                group = get_group_id(label, place)

                # Keep only aligned groups:
                # Landbird + Land background (0)
                # Waterbird + Water background (3)

                if group in [0, 3]:
                    selected_indices.append(index)

            self.data = self.data.select(selected_indices)

        # Store dataset length.
        self.length = len(self.data)

    # --------------------------------------------------
    # Number of samples
    # --------------------------------------------------

    def __len__(self):
        return self.length

    # --------------------------------------------------
    # Retrieve one sample
    # --------------------------------------------------

    def __getitem__(self, index: int) -> Dict[str, Any]:

        example = self.data[index]

        # Load image and ensure RGB format.
        image = example["image"]

        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)

        image = image.convert("RGB")

        # Target label and background label.
        label = int(example["label"])
        place = int(example["place"])

        # Bird species ID.
        bird = int(example["bird"])

        # Generate group ID.
        group = get_group_id(label, place)

        # Apply image transformations.
        image = self.transform(image)

        return {
            "image": image,
            "target": label,
            "group": group,
            "metadata": {
                "place": place,
                "bird": bird
            }
        }


# --------------------------------------------------
# 4. Dataset audit utility
# --------------------------------------------------

def audit_waterbirds(dataset: WaterbirdsDataset):
    """
    Display split size, group counts and correlation statistics.
    """

    records = []

    for index in range(len(dataset)):

        example = dataset.data[index]

        label = int(example["label"])
        place = int(example["place"])

        group = get_group_id(label, place)

        records.append({
            "label": label,
            "place": place,
            "group": group
        })

    df = pd.DataFrame(records)

    print("\n" + "=" * 55)
    print("WATERBIRDS DATASET AUDIT")
    print("=" * 55)

    print(f"Split: {dataset.split}")
    print(f"Configured correlation: {dataset.correlation}%")
    print(f"Total samples: {len(df)}")

    print("\nGroup distribution:")

    group_counts = (
        df["group"]
        .value_counts()
        .reindex([0, 1, 2, 3], fill_value=0)
    )

    for group_id, count in group_counts.items():

        print(
            f"Group {group_id} "
            f"({GROUP_NAMES[group_id]}): {count}"
        )

    # Calculate aligned background proportions.
    landbird_df = df[df["label"] == 0]
    waterbird_df = df[df["label"] == 1]

    landbird_alignment = (
        (landbird_df["place"] == 0).mean()
        if len(landbird_df) else float("nan")
    )

    waterbird_alignment = (
        (waterbird_df["place"] == 1).mean()
        if len(waterbird_df) else float("nan")
    )

    print("\nBackground correlation:")

    print(
        "P(Land background | Landbird): "
        f"{landbird_alignment:.4f}"
    )

    print(
        "P(Water background | Waterbird): "
        f"{waterbird_alignment:.4f}"
    )

    print(
        "\nMean aligned proportion: "
        f"{(landbird_alignment + waterbird_alignment) / 2:.4f}"
    )

    print("\nTarget label distribution:")
    print(df["label"].value_counts().sort_index())

    print("\nBackground distribution:")
    print(df["place"].value_counts().sort_index())

    print("=" * 55 + "\n")

    return df


# --------------------------------------------------
# 5. DataLoader creation utility
# --------------------------------------------------

def create_waterbirds_dataloader(
    split: str = "train",
    correlation: str = "95",
    batch_size: int = 32,
    shuffle: Optional[bool] = None,
    num_workers: int = 0,
    transform: Optional[Callable] = None,
    image_size: int = 224
):

    dataset = WaterbirdsDataset(
        split=split,
        correlation=correlation,
        transform=transform,
        image_size=image_size
    )

    if shuffle is None:
        shuffle = (split == "train")

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True
    )

    return dataset, dataloader

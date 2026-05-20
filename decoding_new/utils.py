from pathlib import Path


DATA_FOLDER_CANDIDATES = [
    "/home/stef/MEG/",
    "/workspace/",
    "/home/ubuntu/",
    "/cubric/scratch/c1737971/MEG/",
    "/scratch/c.c1737971/MEG/",
    "/scratch/SCWF00119/MEG/",
    "/content/gdrive/MyDrive/MEG/",
]


def resolve_data_folder(default: str = "./") -> str:
    """Return the first existing MEG data folder, or a fallback default."""
    for candidate in DATA_FOLDER_CANDIDATES:
        if Path(candidate).exists():
            return candidate
    return default
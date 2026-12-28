"""Rebuild training/EagleView_Colab.ipynb from the current scripts. Run after editing them."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def text(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source}


def code(source):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": source}


def script(name):
    return code(f"%%writefile /content/training/{name}\n" + (HERE / name).read_text(encoding="utf-8"))


CELLS = [
    text(
        "# EagleView training on a free Colab GPU\n\n"
        "1. Choose **Runtime > Change runtime type > T4 GPU**.\n"
        "2. Choose **Runtime > Run all** and allow access to Google Drive.\n"
        "3. If Colab disconnects, open this notebook again and choose **Run all**. "
        "Training continues from the last finished epoch, which is kept in your Drive.\n"
        "4. The last cell downloads `eagleview.pt`. Put it in `backend/models/` and restart EagleView."
    ),
    code(
        "import torch\n"
        "assert torch.cuda.is_available(), 'No GPU. Choose Runtime > Change runtime type > T4 GPU.'\n"
        "print(torch.cuda.get_device_name(0))\n"
        "!pip install -q ultralytics huggingface_hub\n"
        "from google.colab import drive\n"
        "drive.mount('/content/drive')\n"
        "!mkdir -p /content/training"
    ),
    text("## Scripts\nThese are copies of the files in the project's `training` folder."),
    script("build_dataset.py"),
    script("make_hidden.py"),
    script("train.py"),
    text("## Download and build the dataset\nThis is kept on the Colab machine, not in your Drive."),
    code(
        "from pathlib import Path\n"
        "if not Path('/content/eagleview/data.yaml').exists():\n"
        "    !rm -rf /content/eagleview\n"
        "    !python /content/training/build_dataset.py --raw /content/raw --output /content/eagleview\n"
        "if not Path('/content/eagleview/hidden.yaml').exists():\n"
        "    !python /content/training/make_hidden.py --data /content/eagleview --coco /content/raw/coco"
    ),
    text(
        "## Train\nRun again after a disconnect to continue. If the GPU runs out of memory, add `--batch 16`. "
        "For a larger and slower model, add `--model yolo26m.pt --batch 16 --name colab_m`."
    ),
    code(
        "!python /content/training/train.py --preset colab --data /content/eagleview/data.yaml "
        "--project /content/drive/MyDrive/EagleView/runs --no-install"
    ),
    text("## Check it on photos it never saw\nThe held-out photos, then the overhead-camera scenes, then the hidden weapons."),
    code(
        "from ultralytics import YOLO\n"
        "best = '/content/drive/MyDrive/EagleView/runs/colab/weights/best.pt'\n"
        "for name in ('data', 'cctv', 'hidden'):\n"
        "    print('=====', name)\n"
        "    YOLO(best).val(data=f'/content/eagleview/{name}.yaml', split='test', plots=False)"
    ),
    code(
        "import shutil\nfrom google.colab import files\n"
        "shutil.copy(best, '/content/eagleview.pt')\nfiles.download('/content/eagleview.pt')"
    ),
]

NOTEBOOK = {
    "cells": CELLS,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"gpuType": "T4", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}

if __name__ == "__main__":
    target = HERE / "EagleView_Colab.ipynb"
    target.write_text(json.dumps(NOTEBOOK, indent=1), encoding="utf-8")
    print(f"Wrote {target}")

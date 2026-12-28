# EagleView

**Finds guns, blades and scissors in photos, live camera video and video files.** EagleView draws a box around each harmful object, says how sure it is, and remembers items you have named. Everything runs on your own computer, and photos are not uploaded anywhere.

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB) ![FastAPI](https://img.shields.io/badge/FastAPI-server-009688) ![React 19](https://img.shields.io/badge/React-19-149ECA) ![YOLO26s](https://img.shields.io/badge/YOLO26s-custom%20trained-1D5B79) ![MIT licence](https://img.shields.io/badge/code-MIT-green) ![Work in progress](https://img.shields.io/badge/status-work%20in%20progress-orange)

![A photo marked Harmful, with a box around each blade](docs/images/photo-harmful.jpg)

> **Work in progress.** The app works, and the model is still being improved. See [what comes next](#what-comes-next).

## What it does

- **Checks a photo.** The side panel turns red (Harmful), amber (Check it) or green (Safe).
- **Watches a camera or a video file**, frame by frame, with an alarm sound.
- **Tells harmless things apart.** Phones, wallets, banknotes, cards and umbrellas are recognised as safe.
- **Remembers items.** Name an item once, mark it harmful or safe, and it is recognised in later photos without any retraining.
- **Keeps a history** of the last 200 checks, on your computer only.

An item you marked safe never hides a weapon warning. If the model still sees a harmful object, the result becomes "Check it".

| Live camera | Remembered item |
| --- | --- |
| ![Live view with a box around a pistol](docs/images/live-camera.jpg) | ![A phone recognised by the name it was given](docs/images/photo-remembered.jpg) |

## Results

The model was tested on 1,256 photos that were never used in training. "Flagged" means Harmful or Check it.

| Test set | Photos | Weapon photos marked Harmful | Weapon photos flagged | Safe photos wrongly marked Harmful |
| --- | --- | --- | --- | --- |
| Ordinary photos | 488 | 97% | 99.7% | 0.5% |
| Security camera | 468 | 71% | 90% | 20% |
| Half-hidden weapons | 300 | 52% | 77% | no safe photos in this set |

The first version used ready-made YOLOv3 models. On the same 45 safe photos, it wrongly marked 42 as weapons, and the new model marked 3. A check takes about 0.1 seconds on an RTX 3050 laptop, against 5 to 10 seconds before on the processor.

EagleView can miss weapons, above all in security-camera views and when they are partly covered. Security-camera views also raise the most false alarms: about half of the safe ones were marked Harmful or Check it. Use it as a second pair of eyes, not as the only safety check.

## How it works

1. **Detection.** A YOLO26s model, trained for this project on 17,421 photos, finds the objects. Large photos are also searched in four zoomed-in parts, to catch small items.
2. **Placing the box.** If a box covers most of the photo, the photo is searched again with an empty border. A guess that still cannot be placed on an object is dropped. Pieces of an object that was cut by the zoomed-in parts are joined into one box.
3. **Memory.** A DINOv2 model turns each named item into a fingerprint, saved in four rotations. Later photos are compared with these fingerprints.
4. **Hidden weapons.** 3,500 of the training photos are made-up scenes. Real weapons were cut out, turned to random angles and partly covered. Harmless items were added in the same way, so the model could not learn that "pasted" means "weapon".

| Part | Built with |
| --- | --- |
| Model | PyTorch, Ultralytics YOLO26, DINOv2 (timm), OpenCV |
| Server | Python, FastAPI, WebSocket, SQLite |
| Interface | React, Vite, plain CSS |
| Training | RTX 3050 laptop GPU with 4 GB, 40 epochs in 6 hours, or a free Google Colab GPU |

## Set up

You need Python 3.12 and Node.js. An NVIDIA GPU is optional for using the app and required for training.

```powershell
python -m venv backend\venv
backend\venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
backend\venv\Scripts\python -m pip install -r backend\requirements.txt

cd frontend
npm install
npm run build
cd ..
```

Then open `start_server.bat`, or run `backend\venv\Scripts\python backend\app.py`, and go to http://127.0.0.1:8000.

The trained model, `backend/models/eagleview.pt`, is included. If you remove it, the app falls back to the original YOLOv3 model, whose weight files are too large for this repository and must be added to `backend/models/` separately.

Run the tests with:

```powershell
backend\venv\Scripts\python -m pip install pytest httpx
backend\venv\Scripts\python -m pytest backend\tests
```

## Train it yourself

You only need this to change the model. The photos are not in this repository. The first script downloads them from their original sources.

```powershell
backend\venv\Scripts\python -m pip install -r backend\requirements-train.txt
backend\venv\Scripts\python training\build_dataset.py   # download, clean and merge the photos
backend\venv\Scripts\python training\make_hidden.py     # add scenes with half-hidden weapons
backend\venv\Scripts\python training\train.py           # train YOLO26s on a 4 GB GPU
backend\venv\Scripts\python training\evaluate.py
```

On Windows, `train_model.bat` runs the last two steps. Close browsers first, because training needs about 7 GB of free memory. If it stops, start it again and it continues from the last finished epoch.

To train on a free GPU instead, open `training/EagleView_Colab.ipynb` in Google Colab and choose a T4 GPU.

## Project structure

```text
backend/
  app.py               web server
  detector.py          finds objects and decides Harmful, Check it or Safe
  memory.py            remembered items and history
  weapon_detector.py   the original YOLOv3 engine, kept as a fallback and for comparison
  models/              the trained model and its test results
  tests/               automatic tests
frontend/src/          React interface
training/              dataset, training and evaluation scripts
docs/images/           screenshots
CHANGES.md             what changed from the first version, and why
```

[CHANGES.md](CHANGES.md) lists everything that was added, removed and learned since the first version.

## What comes next

- Train on real security-camera photos, the biggest weakness so far.
- Collect photos the app gets wrong, label them, and train again.
- Add more photos of scissors, and a test set for them.

## Licence

The code in this repository is under the [MIT licence](LICENSE).

Two parts have their own terms. The app uses Ultralytics YOLO26, which is under AGPL-3.0, and `eagleview.pt` was trained from Ultralytics weights, so [AGPL-3.0](backend/models/LICENSE) applies to them. A closed-source or commercial product needs a separate licence from Ultralytics.

## Data sources

| Dataset | Used for | Licence |
| --- | --- | --- |
| [OD-WeaponDetection, Sohas](https://github.com/ari-dasci/OD-WeaponDetection) | Training, testing, and the photos in the first and third screenshots | CC BY-SA 4.0 |
| [haris-weapon-detection-dataset-curated](https://huggingface.co/datasets/Turki-Alshuaibi/haris-weapon-detection-dataset-curated) | Training | CC BY 4.0 |
| [Open Images](https://storage.googleapis.com/openimages/web/index.html) | Training | CC BY 2.0 images, CC BY 4.0 labels |
| [COCO 2017](https://cocodataset.org), openly licensed photos only | Training | Per photo, labels CC BY 4.0 |
| [Simuletic CCTV samples](https://huggingface.co/Simuletic) | Testing only | CC BY-NC-SA 4.0 |

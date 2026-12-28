# What changed in EagleView (December 2026)

This file records what was changed, added and removed, and why. It compares the new version with the one that was on GitHub before (last commit: 10 May 2026).

## In short

| | Before | Now |
| --- | --- | --- |
| Model | YOLOv3 and YOLOv3-tiny, downloaded ready-made | YOLO26s, trained for this project |
| Result shown | Weapon type, such as "Gun" | "Harmful object" with a confidence and a box around it |
| Levels | Weapon or nothing | Harmful, Check it, Safe |
| Harmless things | Often reported as weapons | Phone, wallet, banknote, card and umbrella are recognised as safe |
| Memory | None | Remembers items you name, and recognises them later |
| Interface | One HTML page | React app with photo check, live camera, remembered items and history |
| Time per photo | 5 to 10 seconds, on the processor | About 0.1 seconds, on an RTX 3050 |

## Results

These photos were never used in training. "Flagged" means Harmful or Check it.

| Test set | Photos | Weapon photos marked Harmful | Weapon photos flagged | Safe photos wrongly marked Harmful |
| --- | --- | --- | --- | --- |
| Ordinary photos | 488 | 97% | 99.7% | 0.5% |
| Security camera | 468 | 71% | 90% | 20% |
| Half-hidden weapons | 300 | 52% | 77% | no safe photos in this set |

Old and new model on the same smaller sample:

| Sample | Safe photos wrongly marked: old | New | Weapon photos marked Harmful: old | New |
| --- | --- | --- | --- | --- |
| Ordinary photos | 19 of 21 | 0 of 21 | 24 of 39 | 39 of 39 |
| Security camera | 23 of 24 | 3 of 24 | 32 of 36 | 28 of 36 |
| Half-hidden weapons | none in the sample | none in the sample | 55 of 60 | 29 of 60 |

The old model seems to win on the last two rows, but it called almost every photo a weapon, with or without one. That is why its output was wrong so often.

**Still weak:** security-camera views and half-hidden weapons. About half of the safe security-camera photos were marked Harmful or Check it. A "Safe" result is not a guarantee.

## What we did, step by step

1. **Collected photos** from four public datasets: Sohas, haris, Open Images and COCO. A fifth, Simuletic, is used only for the security-camera test.
2. **Checked the labels by eye.** One dataset, `Subh775/WeaponDetection`, had boxes in the wrong places and was rejected.
3. **Removed 1,619 duplicates**, including mirrored copies. The same photo in training and testing would make the results look better than they are.
4. **Made 3,500 scenes with half-hidden weapons.** Real weapons were cut out of photos, turned to random angles and partly covered. Harmless items were pasted in the same way, so the model could not learn that "pasted" means "weapon".
5. **Trained YOLO26s** on 17,421 photos for 40 epochs. It took 6 hours on a laptop RTX 3050 with 4 GB.
6. **Compared the old and new models** on photos neither had been trained on by us.

## Added

**Backend**
- `backend/app.py`: rewritten web server for photo checks, live view, remembered items and history.
- `backend/detector.py`: runs the new model and decides Harmful, Check it or Safe. Large photos are also searched in four zoomed-in parts, to find small objects.
- `backend/memory.py`: remembered items and the last 200 checks, stored on your own computer.
- `backend/models/eagleview.pt`: the trained model.
- `backend/models/eagleview_metrics.json`: the test results.
- `backend/tests/test_app.py`: 15 automatic tests.

**Frontend**
- `frontend/`: a React and Vite app that replaces the single HTML page.

**Training**
- `training/build_dataset.py`: downloads, cleans and merges the photos.
- `training/make_hidden.py`: makes the half-hidden weapon scenes.
- `training/train.py`: trains the model, and continues if it was stopped.
- `training/evaluate.py`: tests the model and compares it with the old one.
- `training/EagleView_Colab.ipynb`: the same training on a free Google Colab GPU. `make_colab_notebook.py` creates it.
- `train_model.bat`: starts training with a double-click.
- Earlier helper scripts, now on GitHub for the first time: `build_hf_weapon_dataset.py`, `merge_yolo_datasets.py`, `analyze_yolo_dataset.py`, `train_weapon_model.py`, `export_model.py` and `label_map.yaml`. The steps above do not use them.

**Project**
- `LICENSE`: the MIT licence for the code.
- `backend/models/LICENSE`: the AGPL-3.0 licence for `eagleview.pt`.
- `docs/images/`: the logo and screenshots of the new interface.
- `README.md`: rewritten.

## Removed

- The old screenshots and test photos: `image.png` and `assets/ss1` to `ss5`. The two sample videos are still in `assets/`.
- The old page: `frontend/index.js` and `frontend/style.css`.
- The `/video_feed` and `/upload` addresses of the old server. The app now uses `/api/live` and `/api/scan`.
- The phone "IP Webcam" setup. The live view now uses the camera of the browser you open it in.
- An unfinished React version that was never on GitHub. Its server was a placeholder that always answered "Mock Weapon 99%".
- Packages that version used and the new one does not: Tailwind CSS, Framer Motion, Lucide, clsx and tailwind-merge.

## Moved

- `app.py`, `weapon_detector.py`, `requirements.txt` and `models/` are now inside `backend/`.
- `weapon_detector.py` is the original YOLOv3 engine. It is kept for comparison, and as a fallback if `eagleview.pt` is missing.

## Problems we hit, and what they teach

| Problem | Cause | Fix |
| --- | --- | --- |
| The box covered the whole photo | The model was guessing "somewhere in here" | The photo is searched again with an empty border. If the object still cannot be placed, the box is dropped |
| Training ran out of memory | System memory was full, not the graphics card | One data-loading process instead of four |
| Making the hidden scenes used too much memory | A 470 MB label file was loaded whole, twice | Keep only the part we need, and read it once |
| The old model failed to load | OpenCV 5 dropped support for its file format | `opencv-python<5` in `backend/requirements.txt` |
| The old model became 4 times slower | Another library limited OpenCV to one processor thread | The limit is lifted after loading |
| Live camera said "connection to the server was lost" | The WebSocket library was not installed | Install everything in `backend/requirements.txt`, which lists `uvicorn[standard]` |
| Every photo took 5 seconds | The graphics card prepared itself again for each new photo size and each new thread | One thread and one input size, prepared while the app starts. Now about 0.1 seconds |
| One object got two to four boxes in large photos | Each zoomed-in part cut the object and reported its own piece | Cut pieces are joined into one box. On 384 validation photos, well-placed boxes rose from 58% to 82% |
| Some weapons were just under the limits | The limits were first guesses | Harmful now starts at 40% and Check it at 15%, chosen on 900 validation photos. More weapons are found, but false alarms in security-camera photos rose from 15% to 20% |
| A remembered item was missed when turned sideways | Matching is weak at 90 degrees | Every item is saved in four rotations |

## Ideas for next time

- Add real security-camera photos to training. That is the biggest weakness.
- Collect photos the app gets wrong, label them, and train again with them.
- Add more scissors. There are only 526 in the training photos, against 7,201 guns, and none in the test photos.
- Choose the Harmful and Check it limits again after every training. They are `SURE` and `UNSURE` in `backend/detector.py`.

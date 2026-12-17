# A Green Screen Without a Green Screen — "Every Pixel Decides"

ENGR-126 · Vibe Coding with AI · VCU College of Engineering · Project 11

A webcam app that swaps, blurs, erases, or recolors parts of you in real time, with no physical green screen. A small AI model (MediaPipe's multiclass selfie segmenter) looks at every pixel of your webcam image and decides whether it is **background, hair, body skin, face skin, clothes, or other**. Those per-pixel answers drive five effects.

Everything runs locally on your computer. Nothing is uploaded. The only network access is a one-time download of the AI model file.

## Effects

| # | Mode | What it does |
|---|------|--------------|
| 1 | **Background** | Puts you in front of a picture or a looping video of your choice |
| 2 | **Blur** | Blurs the room and keeps you sharp (strength slider) |
| 3 | **Ghost** | Makes you invisible using a photo of the empty room |
| 4 | **Recolor** | Dyes your hair and recolors your clothes (complementary color) |
| 5 | **AI View** | Shows what the AI thinks every pixel is, with the share of the image per class |

## Requirements

- Python 3.9 or newer (MediaPipe needs it). If `pip install` can't find a MediaPipe build for your Python version, use Python 3.12 or older.
- A webcam
- Windows is the primary target (camera backends and the Segoe UI font are tuned for it). It should also run on macOS/Linux, but that is less tested.
- Packages (see `requirements.txt`):
  - `mediapipe` (also installs OpenCV and NumPy)
  - `pillow`
- `tkinter` comes with Python. If it's missing on Linux, install it with your package manager (for example `sudo apt install python3-tk`).

## Setup

1. Put the script in its own folder and name it `main.py`.
2. Install the packages (in PyCharm's Terminal or any terminal):

   ```
   pip install -r requirements.txt
   ```

   or:

   ```
   pip install mediapipe pillow
   ```

   > Do **not** also install `opencv-python`. Two OpenCV packages can break `import cv2`.

3. Run it:

   ```
   python main.py
   ```

On the first run the app:

- downloads the AI model (about a few MB) into a `models/` folder, with progress shown in the status line,
- creates a `backgrounds/` folder with three generated pictures and a short looping video so Background mode works right away.

If the download fails, get the model manually and put it in `models/`:

<https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite>

The file must be named `selfie_multiclass_256x256.tflite`.

## Controls

| Key | Action |
|-----|--------|
| `1` – `5` | Switch mode (Background, Blur, Ghost, Recolor, AI View) |
| `←` / `→` | Previous / next background |
| `E` | Toggle the effect on/off (see the original camera) |
| `C` | Next recolor palette color |
| `R` | Capture the empty room (starts Ghost mode and a 3-second countdown) |
| `Space` | Save a photo of the current view |
| `Esc` | Quit |

Everything is also available through buttons and sliders in the side panel.

### Using Ghost mode

1. Press `R` (or click **Capture Empty Room**).
2. During the 3-second countdown, step completely out of the camera view.
3. Walk back in and you disappear.

Keep the camera still and the lighting steady. The app warns you if the room looks different from the saved photo, or if someone was still visible when the photo was taken. Just recapture.

### Using your own backgrounds

Click the folder button in Background mode and choose any folder of images (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`) or videos (`.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`, `.m4v`). Or drop files into the `backgrounds/` folder.

## Project layout

```
main.py              the app
requirements.txt     Python packages
models/              AI model (downloaded on first run)
backgrounds/         starter backgrounds (generated on first run)
saved_photos/        photos saved with Space
```

## Settings you can tweak

All near the top of `main.py` under `SETTINGS`:

| Setting | What it does |
|---------|--------------|
| `CAMERA_INDEXES_TO_TRY` | Camera numbers to try (`0` = built-in, `1`/`2` = USB) |
| `CAMERA_WIDTH` / `CAMERA_HEIGHT` | Requested camera resolution (default 1280x720) |
| `MIRROR_CAMERA` | Flip left/right so it feels like a mirror |
| `PROCESS_MAX_WIDTH` | Frames wider than this are shrunk before processing. Lower = faster, higher (e.g. 1280) = sharper photos |
| `MASK_TIME_SMOOTHING` | Smooths the mask over time. Higher = steadier but laggier |
| `EDGE_LOW` / `EDGE_HIGH` / `EDGE_FEATHER_SIGMA` | Edge softness around you |
| `DEFAULT_BLUR_STRENGTH` | Starting blur strength |
| `RECOLOR_STRENGTH` | 1.0 = full new color, 0.5 = halfway |
| `GHOST_COUNTDOWN_SECONDS` | Countdown before the empty room is captured |

## Troubleshooting

- **"Missing package" popup**: run `pip install mediapipe pillow`, then start the app again.
- **Camera not found**: close other apps using the camera (Zoom, Teams, Camera app). On Windows, check *Settings → Privacy & security → Camera* and allow desktop apps. The app retries every 3 seconds. You can also edit `CAMERA_INDEXES_TO_TRY`.
- **`import cv2` errors**: you probably have `opencv-python` installed alongside MediaPipe's OpenCV. Run `pip uninstall opencv-python opencv-contrib-python`, then `pip install --force-reinstall mediapipe`.
- **Model won't download**: check your internet connection or download it manually (link above) into `models/`.
- **Choppy video**: lower `PROCESS_MAX_WIDTH` or `SEGMENT_INPUT_WIDTH`, or close other heavy programs.
- **Ghost mode leaves an outline or ghost shape**: recapture the empty room with nobody in view, and don't move the camera afterward.
- **No starter video in Background mode**: your OpenCV build may lack the `mp4v` codec. The pictures still work, and you can add your own videos.

## How it works (short version)

1. Grab a webcam frame.
2. Feed a small copy to MediaPipe's selfie segmenter, which returns six confidence masks (one per class) with values from 0 to 1 per pixel.
3. Combine the masks into a "person" mask, then smooth it over time and soften the edges.
4. Use the mask to blend the live frame with a background, a blurred copy, a saved empty-room photo, or recolored pixels.

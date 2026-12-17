"""
A Green Screen Without a Green Screen — "Every Pixel Decides"
ENGR-126 · Vibe Coding with AI · VCU College of Engineering · Project 11

Run it with:   python main.py

What it does
------------
Your webcam image goes through a small AI model (MediaPipe's multiclass
selfie segmenter). For EVERY pixel the model answers: "how likely is this
pixel to be background / hair / body skin / face skin / clothes / other?"
We use those answers to build five effects:

    1. Background  - put you in front of a picture or a video
    2. Blur        - blur the room, keep you sharp
    3. Ghost       - make you invisible using a photo of the empty room
    4. Recolor     - dye your hair and recolor your clothes
    5. AI View     - show what the AI thinks every pixel is

Everything runs locally on your laptop. Nothing is uploaded.
The only network access is a one-time download of the AI model file.

Needed packages (one line in PyCharm's terminal):
    pip install mediapipe pillow
(mediapipe installs its own OpenCV and NumPy, so do NOT also install
opencv-python - two OpenCV packages can break "import cv2".)
"""

import os
import sys
import time
import threading
import urllib.request
from datetime import datetime

import tkinter as tk
from tkinter import filedialog, messagebox

# These imports can fail if the packages are missing. We catch that and show
# a friendly message instead of a scary traceback.
try:
    import cv2
    import numpy as np
    from PIL import Image, ImageTk
    import mediapipe as mp
    from mediapipe.tasks import python as mp_tasks
    from mediapipe.tasks.python import vision as mp_vision
except ImportError as import_error:
    _root = tk.Tk()
    _root.withdraw()
    messagebox.showerror(
        "Missing package",
        f"A required package is not installed:\n\n{import_error}\n\n"
        "Open PyCharm's Terminal and run:\n\n    pip install mediapipe pillow\n\n"
        "Then run main.py again.",
    )
    sys.exit(1)


# =============================================================================
# SETTINGS — safe to tweak
# =============================================================================

APP_FOLDER = os.path.dirname(os.path.abspath(__file__))
MODELS_FOLDER = os.path.join(APP_FOLDER, "models")
BACKGROUNDS_FOLDER = os.path.join(APP_FOLDER, "backgrounds")
PHOTOS_FOLDER = os.path.join(APP_FOLDER, "saved_photos")

# The AI model. "selfie_multiclass" labels 6 classes (see CLASS_NAMES below).
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/image_segmenter/"
             "selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite")
MODEL_PATH = os.path.join(MODELS_FOLDER, "selfie_multiclass_256x256.tflite")

# Camera
CAMERA_INDEXES_TO_TRY = [0, 1, 2]     # 0 = built-in webcam, 1/2 = USB cameras
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
MIRROR_CAMERA = True                  # flip left/right so it feels like a mirror
# Frames wider than this are shrunk before processing. 960 matches the size
# shown on a laptop screen and keeps things smooth. Fast laptop? Try 1280
# for sharper saved photos.
PROCESS_MAX_WIDTH = 960

# Speed: the model works at 256x256 internally, so we feed it a smaller copy
# of the frame. Smaller = faster. The mask is scaled back up afterwards.
SEGMENT_INPUT_WIDTH = 384

# Mask clean-up (edge quality)
MASK_TIME_SMOOTHING = 0.55   # 0 = no smoothing, 0.9 = very smooth but laggy
EDGE_LOW = 0.30              # below this person-probability -> fully room
EDGE_HIGH = 0.75             # above this -> fully person (in between = soft edge)
EDGE_FEATHER_SIGMA = 2.0     # how soft the final edge is, in pixels

# Effects
DEFAULT_BLUR_STRENGTH = 25   # Blur mode starting strength (slider changes it)
GHOST_EDGE_GROW_PIXELS = 9   # grow the "erase" area so no outline is left behind
GHOST_COUNTDOWN_SECONDS = 3
GHOST_DIFFERENCE_WARNING = 28  # avg. pixel change that means "room changed"
RECOLOR_STRENGTH = 0.85      # 1.0 = full new colour, 0.5 = half-way
HAIR_LIGHTNESS_PULL = 0.35   # lets dark hair get light enough to show colour
CLOTHES_LIGHTNESS_PULL = 0.20

# Background files we accept
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}

# Look and feel
WINDOW_BG = "#14161b"
PANEL_BG = "#1d2027"
CARD_BG = "#262a33"
TEXT_COLOR = "#e8e8ec"
MUTED_TEXT = "#9aa0ac"
GOLD = "#d9a520"
BUTTON_BG = "#323744"
BUTTON_ACTIVE_BG = "#3e4454"
PANEL_WIDTH = 310
FONT = "Segoe UI"

MODES = ["Background", "Blur", "Ghost", "Recolor", "AI View"]

# The 6 classes the multiclass selfie model outputs, in the model's order.
CLASS_NAMES = ["Background", "Hair", "Body skin", "Face skin", "Clothes", "Other"]
# AI View colours for each class (B, G, R order because that's what OpenCV uses)
CLASS_COLORS_BGR = np.array([
    (70, 45, 35),      # Background - dark navy
    (200, 70, 160),    # Hair       - purple
    (70, 150, 240),    # Body skin  - orange
    (130, 215, 250),   # Face skin  - light yellow
    (230, 160, 40),    # Clothes    - blue
    (90, 200, 90),     # Other      - green
], dtype=np.uint8)
HAIR, BODY_SKIN, FACE_SKIN, CLOTHES = 1, 2, 3, 4

# Recolor palette: (name, B, G, R)
RECOLOR_PALETTE = [
    ("Electric Blue", (255, 120, 20)),
    ("Hot Pink", (180, 50, 255)),
    ("Lime Green", (40, 230, 120)),
    ("Sunset Orange", (20, 120, 255)),
    ("Royal Purple", (200, 40, 130)),
    ("Golden Yellow", (20, 210, 255)),
    ("Teal", (170, 170, 20)),
    ("Crimson Red", (50, 30, 220)),
]


# =============================================================================
# SMALL HELPER FUNCTIONS
# =============================================================================

def bgr_to_hex(bgr):
    """(B, G, R) -> '#rrggbb' for Tkinter."""
    b, g, r = (int(v) for v in bgr)
    return f"#{r:02x}{g:02x}{b:02x}"


def blend(foreground, background, alpha):
    """Mix two images pixel by pixel.
    alpha = 1 -> take foreground, alpha = 0 -> take background, 0.5 -> half/half."""
    alpha = alpha.astype(np.float32)
    return cv2.blendLinear(foreground, background, alpha, 1.0 - alpha)


def smoothstep(low, high, values):
    """Squeeze 'maybe' values toward 0 or 1, but keep a soft ramp between
    low and high. This removes faint halos without making edges jagged."""
    t = np.clip((values - low) / (high - low), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def resize_to_cover(image, width, height):
    """Scale an image so it completely fills width x height, cropping the
    extra from the middle (like a phone wallpaper). Avoids stretching."""
    h, w = image.shape[:2]
    scale = max(width / w, height / h)
    new_w, new_h = max(width, int(round(w * scale))), max(height, int(round(h * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA
                         if scale < 1 else cv2.INTER_LINEAR)
    x0 = (new_w - width) // 2
    y0 = (new_h - height) // 2
    return resized[y0:y0 + height, x0:x0 + width]


def complementary_color(bgr):
    """Opposite colour on the colour wheel (hue + 180 degrees).
    OpenCV stores hue as 0-179, so +180 degrees is +90 there."""
    pixel = np.uint8([[bgr]])
    hsv = cv2.cvtColor(pixel, cv2.COLOR_BGR2HSV)
    hsv[0, 0, 0] = (int(hsv[0, 0, 0]) + 90) % 180
    return tuple(int(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def hue_name(bgr):
    """Rough English name for a colour, used to label the complementary colour."""
    hue = int(cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2HSV)[0, 0, 0]) * 2  # 0-359
    names = [(15, "Red"), (40, "Orange"), (70, "Yellow"), (160, "Green"),
             (200, "Cyan"), (255, "Blue"), (290, "Purple"), (335, "Pink"), (360, "Red")]
    for upper_limit, name in names:
        if hue < upper_limit:
            return name
    return "Red"


def message_frame(width, height, lines):
    """A plain dark image with text on it, used when there's no camera."""
    frame = np.full((height, width, 3), (40, 34, 30), dtype=np.uint8)
    y = height // 2 - 20 * len(lines)
    for line in lines:
        size = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
        cv2.putText(frame, line, ((width - size[0]) // 2, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (220, 220, 220), 2, cv2.LINE_AA)
        y += 44
    return frame


# =============================================================================
# FIRST-RUN SETUP: folders, starter backgrounds, model download
# =============================================================================

def create_starter_backgrounds(folder):
    """If there's no backgrounds folder yet, make one with a few generated
    pictures and one short looping video so Background mode works right away.
    Never touches a folder that already exists."""
    if os.path.isdir(folder):
        return
    os.makedirs(folder)
    w, h = 1280, 720
    ys = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    xs = np.linspace(0, 1, w, dtype=np.float32)[None, :]

    # 1) Sunset: sky gradient, sun, dark hills
    top, bottom = np.array([90, 40, 60], np.float32), np.array([60, 140, 255], np.float32)
    sunset = (top + (bottom - top) * ys[..., None]) * np.ones((1, w, 1), np.float32)
    sunset = sunset.astype(np.uint8)
    cv2.circle(sunset, (int(w * 0.62), int(h * 0.62)), 110, (120, 200, 255), -1, cv2.LINE_AA)
    hills = (h * 0.72 + 40 * np.sin(xs[0] * 9)).astype(int)
    for x in range(w):
        sunset[hills[x]:, x] = (50, 30, 35)
    cv2.imwrite(os.path.join(folder, "1_sunset.jpg"), sunset)

    # 2) Night sky with stars
    rng = np.random.default_rng(126)
    night = ((np.array([40, 15, 10], np.float32) + np.array([60, 25, 10], np.float32) * ys[..., None])
             * np.ones((1, w, 1), np.float32)).astype(np.uint8)
    for _ in range(400):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        brightness = int(rng.integers(140, 256))
        cv2.circle(night, (x, y), int(rng.integers(1, 3)), (brightness,) * 3, -1, cv2.LINE_AA)
    cv2.imwrite(os.path.join(folder, "2_night_sky.png"), night)

    # 3) Studio backdrop: soft grey with a light spot in the middle
    distance = np.sqrt((xs - 0.5) ** 2 + (ys - 0.45) ** 2)
    studio = np.clip(210 - distance * 220, 40, 255).astype(np.uint8)
    studio = cv2.merge([studio + 0, (studio * 0.97).astype(np.uint8), (studio * 0.93).astype(np.uint8)])
    cv2.imwrite(os.path.join(folder, "3_studio.jpg"), studio)

    # 4) A 6-second looping "aurora" video at 30 fps
    try:
        vw, vh, fps, seconds = 640, 360, 30, 6
        writer = cv2.VideoWriter(os.path.join(folder, "4_aurora_loop.mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"), fps, (vw, vh))
        vx = np.linspace(0, 2 * np.pi, vw, dtype=np.float32)[None, :]
        vy = np.linspace(0, 1, vh, dtype=np.float32)[:, None]
        for i in range(fps * seconds):
            phase = 2 * np.pi * i / (fps * seconds)        # full cycle -> loops seamlessly
            band = 0.5 + 0.5 * np.sin(vx * 2 + phase + 6 * vy)
            glow = np.exp(-((vy - 0.4 - 0.1 * np.sin(vx + phase)) ** 2) / 0.02)
            frame = np.zeros((vh, vw, 3), np.float32)
            frame[..., 0] = 40 + 120 * glow * band          # blue
            frame[..., 1] = 20 + 200 * glow * (1 - band)    # green
            frame[..., 2] = 15 + 60 * glow * band           # red
            writer.write(np.clip(frame, 0, 255).astype(np.uint8))
        writer.release()
    except Exception as error:  # a missing codec should never stop the app
        print("Could not create the starter video:", error)


def download_model(progress_callback, stop_event):
    """Download the AI model once (runs in a background thread).
    Returns None on success or an error message."""
    if os.path.isfile(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 100_000:
        return None
    os.makedirs(MODELS_FOLDER, exist_ok=True)
    temp_path = MODEL_PATH + ".part"
    try:
        with urllib.request.urlopen(MODEL_URL, timeout=20) as response, open(temp_path, "wb") as out:
            downloaded = 0
            while not stop_event.is_set():
                chunk = response.read(64 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                progress_callback(downloaded)
        if stop_event.is_set():
            return "Download cancelled"
        if os.path.getsize(temp_path) < 100_000:
            return "The downloaded model file looks broken (too small)."
        os.replace(temp_path, MODEL_PATH)
        return None
    except Exception as error:
        return (f"Could not download the AI model ({error}). Check your internet "
                f"connection, or download it manually from the README link into the models folder.")
    finally:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass


# =============================================================================
# CAMERA
# =============================================================================

def open_camera():
    """Try the usual camera numbers and Windows camera drivers until one
    actually gives us a picture. Returns an opened cv2.VideoCapture or None."""
    if sys.platform.startswith("win"):
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    else:
        backends = [cv2.CAP_ANY]
    for index in CAMERA_INDEXES_TO_TRY:
        for backend in backends:
            camera = cv2.VideoCapture(index, backend)
            if not camera.isOpened():
                camera.release()
                continue
            if backend == getattr(cv2, "CAP_DSHOW", -1):
                # MJPG lets DirectShow cameras deliver 720p at full speed
                camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
            ok, frame = camera.read()
            if ok and frame is not None:
                return camera
            camera.release()
    return None


# =============================================================================
# THE AI PART: person / hair / skin / clothes segmentation
# =============================================================================

class PersonSegmenter:
    """Wraps MediaPipe's ImageSegmenter (the "Tasks" API, which replaced the
    old mp.solutions.selfie_segmentation that newer MediaPipe no longer has).

    For each frame the model returns 6 "confidence masks", one per class.
    Each mask is a grid of numbers 0..1: how sure the model is that the pixel
    belongs to that class. Example: confidence[y, x, HAIR] = 0.9 means
    "90% sure this pixel is hair"."""

    def __init__(self, model_path):
        options = mp_vision.ImageSegmenterOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=model_path),
            running_mode=mp_vision.RunningMode.VIDEO,   # video mode reuses work between frames
            output_confidence_masks=True,
            output_category_mask=False,
        )
        self.segmenter = mp_vision.ImageSegmenter.create_from_options(options)
        self.last_timestamp_ms = 0
        self.previous_confidence = None

    def segment(self, frame_bgr):
        """Returns the 6 confidence masks at the SMALL working size, shape
        (h, w, 6). We keep them small on purpose: all mask maths is done small
        (fast), and only the final 1-channel masks are scaled up to the frame."""
        height, width = frame_bgr.shape[:2]
        # 1) Shrink the frame first: the model only looks at 256x256 anyway.
        small_w = min(SEGMENT_INPUT_WIDTH, width)
        small_h = int(round(height * small_w / width))
        small = cv2.resize(frame_bgr, (small_w, small_h), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)   # MediaPipe expects RGB
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # 2) VIDEO mode needs a timestamp that always goes up.
        timestamp_ms = max(int(time.monotonic() * 1000), self.last_timestamp_ms + 1)
        self.last_timestamp_ms = timestamp_ms
        result = self.segmenter.segment_for_video(mp_image, timestamp_ms)

        # 3) Stack the 6 masks into one (h, w, 6) array.
        confidence = np.stack(
            [np.squeeze(mask.numpy_view()).astype(np.float32) for mask in result.confidence_masks],
            axis=-1)

        # 4) Average with the previous frame to stop edges from flickering.
        if self.previous_confidence is not None and self.previous_confidence.shape == confidence.shape:
            confidence = (1 - MASK_TIME_SMOOTHING) * confidence + MASK_TIME_SMOOTHING * self.previous_confidence
        self.previous_confidence = confidence
        return confidence

    def close(self):
        self.segmenter.close()


def upscale_mask(small_mask, frame_size):
    """Scale a small 0..1 mask up to the camera frame size (width, height).
    Bilinear scaling gives a smooth, natural edge instead of stair-steps."""
    return cv2.resize(small_mask, frame_size, interpolation=cv2.INTER_LINEAR)


def person_mask_from_confidence(confidence, frame_size):
    """Person = anything that is NOT background.
    1) soft threshold  -> removes faint "maybe" halos around you
    2) light feather   -> a soft, natural edge for hair and fingers
    3) scale up to the frame size."""
    person = smoothstep(EDGE_LOW, EDGE_HIGH, 1.0 - confidence[..., 0])
    small_sigma = EDGE_FEATHER_SIGMA * confidence.shape[1] / frame_size[0]
    person = cv2.GaussianBlur(person, (0, 0), max(0.5, small_sigma))
    return upscale_mask(person, frame_size)


def class_mask(confidence, class_index, frame_size):
    """Soft mask for one class (e.g. HAIR or CLOTHES), cleaned the same way."""
    mask = smoothstep(0.35, 0.75, confidence[..., class_index])
    return upscale_mask(cv2.GaussianBlur(mask, (0, 0), 0.6), frame_size)


def ghost_mask_from_confidence(confidence, frame_size):
    """Like the person mask, but GROWN a few pixels so the person's outline
    (and the soft halo around it) disappears too in Ghost mode."""
    person = smoothstep(EDGE_LOW, EDGE_HIGH, 1.0 - confidence[..., 0])
    grow = max(1, int(round(GHOST_EDGE_GROW_PIXELS * confidence.shape[1] / frame_size[0])))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow * 2 + 1, grow * 2 + 1))
    # small blur after growing: soft edge, but the original outline stays ~100% covered
    person = cv2.GaussianBlur(cv2.dilate(person, kernel), (0, 0), max(0.5, grow * 0.35))
    return upscale_mask(person, frame_size)


# =============================================================================
# THE FIVE EFFECTS
# =============================================================================

def apply_background(frame, person_alpha, background_frame):
    """Mode 1: you (from the camera) on top, new background underneath."""
    background = resize_to_cover(background_frame, frame.shape[1], frame.shape[0])
    return blend(frame, background, person_alpha)


def apply_blur(frame, person_alpha, strength):
    """Mode 2: blur the room, keep the person sharp.
    Trick: we blur only the ROOM pixels (weighted by 1 - person) and divide by
    the blurred weights. That stops your own colours from smearing into the
    background, which would otherwise leave a blurry "aura" around you.
    We blur a 1/4-size copy because that's ~16x faster and looks the same."""
    h, w = frame.shape[:2]
    small_size = (max(1, w // 4), max(1, h // 4))
    small_frame = cv2.resize(frame, small_size, interpolation=cv2.INTER_AREA).astype(np.float32)
    room_weight = 1.0 - cv2.resize(person_alpha, small_size, interpolation=cv2.INTER_AREA)
    sigma = max(1.0, strength / 4.0)
    blurred_sum = cv2.GaussianBlur(small_frame * room_weight[..., None], (0, 0), sigma)
    weight_sum = cv2.GaussianBlur(room_weight, (0, 0), sigma)[..., None] + 1e-3
    small_blurred = np.clip(blurred_sum / weight_sum, 0, 255).astype(np.uint8)
    blurred_room = cv2.resize(small_blurred, (w, h), interpolation=cv2.INTER_LINEAR)
    return blend(frame, blurred_room, person_alpha)


def apply_ghost(frame, ghost_alpha, empty_room):
    """Mode 3: wherever the person is, show the saved empty-room photo instead.
    ghost_alpha is the person mask grown a little (see ghost_mask_from_confidence)
    so the outline of the person disappears too."""
    if empty_room.shape[:2] != frame.shape[:2]:
        empty_room = cv2.resize(empty_room, (frame.shape[1], frame.shape[0]))
    return blend(empty_room, frame, ghost_alpha)


def apply_recolor(frame, confidence, hair_bgr, clothes_bgr):
    """Mode 4: recolour hair and clothes, leave face, skin and room alone.

    How the colour masks are made:
        The multiclass model gives separate HAIR and CLOTHES confidence masks,
        so we use those directly (no guessing from landmarks). Face skin and
        body skin are different classes, so they are never touched.

    How the recolouring keeps texture:
        We convert to LAB colour space. L = lightness (all the shading,
        strands and folds live here); A and B = the colour itself.
        We swap A/B for the new colour but KEEP most of each pixel's own L,
        so highlights and shadows survive. Dark hair has almost no lightness
        to show colour with, so we pull L part-way toward the new colour.

    Speed trick: we only do the colour maths inside the rectangle that
    actually contains hair/clothes, not the whole frame."""
    height, width = frame.shape[:2]
    result = frame.copy()
    for class_index, color_bgr, lightness_pull in ((CLOTHES, clothes_bgr, CLOTHES_LIGHTNESS_PULL),
                                                   (HAIR, hair_bgr, HAIR_LIGHTNESS_PULL)):
        mask = class_mask(confidence, class_index, (width, height))
        rows = np.flatnonzero(mask.max(axis=1) > 0.02)
        cols = np.flatnonzero(mask.max(axis=0) > 0.02)
        if rows.size == 0:              # class not visible in this frame
            continue
        y0, y1, x0, x1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
        region = result[y0:y1, x0:x1]

        target_l, target_a, target_b = (int(v) for v in
                                        cv2.cvtColor(np.uint8([[color_bgr]]), cv2.COLOR_BGR2LAB)[0, 0])
        lightness, _, _ = cv2.split(cv2.cvtColor(region, cv2.COLOR_BGR2LAB))
        # new L = own L, pulled part of the way toward the target lightness
        new_lightness = cv2.addWeighted(lightness, 1 - lightness_pull,
                                        np.full_like(lightness, target_l), lightness_pull, 0)
        new_a = np.full_like(lightness, target_a)     # new colour (green-red axis)
        new_b = np.full_like(lightness, target_b)     # new colour (blue-yellow axis)
        recolored = cv2.cvtColor(cv2.merge([new_lightness, new_a, new_b]), cv2.COLOR_LAB2BGR)
        result[y0:y1, x0:x1] = blend(recolored, region, mask[y0:y1, x0:x1] * RECOLOR_STRENGTH)
    return result


def apply_ai_view(frame, confidence):
    """Mode 5: colour every pixel by the class the model is MOST sure about.
    This is the model's real output (argmax of its 6 confidence masks) -
    nothing is invented. A faint grey copy of the camera is mixed in so you
    can still see the shapes. Returns (image, percent of pixels per class)."""
    height, width = frame.shape[:2]
    labels = np.argmax(confidence, axis=-1).astype(np.uint8)       # small size: fast
    colored = cv2.resize(CLASS_COLORS_BGR[labels], (width, height), interpolation=cv2.INTER_LINEAR)
    gray = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    image = cv2.addWeighted(colored, 0.7, gray, 0.3, 0)
    counts = np.bincount(labels.ravel(), minlength=len(CLASS_NAMES))
    return image, 100.0 * counts / labels.size


# =============================================================================
# BACKGROUND PICTURES AND VIDEOS
# =============================================================================

class VideoBackground:
    """Plays a video at its REAL speed, no matter how fast the app loop runs.

    We start a clock when the video starts. Each time a frame is needed we ask
    "how many seconds have passed?" x fps = which frame should be showing now.
    If the app is fast we just keep showing the same frame; if the app is slow
    we skip ahead. At the end of the file we rewind and restart the clock."""

    def __init__(self, path):
        self.capture = cv2.VideoCapture(path)
        if not self.capture.isOpened():
            raise ValueError("could not open video")
        fps = self.capture.get(cv2.CAP_PROP_FPS)
        self.fps = fps if 1 <= fps <= 120 else 30.0      # some files report 0 fps
        ok, frame = self.capture.read()
        if not ok:
            self.capture.release()
            raise ValueError("video has no readable frames")
        self.current_frame = frame
        self.frame_number = 0
        self.start_time = time.monotonic()

    def get_frame(self):
        target_frame = int((time.monotonic() - self.start_time) * self.fps)
        # If we were away (another mode was showing) don't race to catch up:
        # just continue from where we paused.
        if target_frame - self.frame_number > self.fps:
            self.start_time = time.monotonic() - self.frame_number / self.fps
            target_frame = self.frame_number
        while self.frame_number < target_frame:
            ok, frame = self.capture.read()
            if not ok:  # end of video -> loop
                self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self.capture.read()
                if not ok:
                    break
                self.start_time = time.monotonic()
                self.frame_number = 0
                self.current_frame = frame
                break
            self.frame_number += 1
            self.current_frame = frame
        return self.current_frame

    def close(self):
        self.capture.release()


class ImageBackground:
    def __init__(self, path):
        # np.fromfile + imdecode works with non-English folder names on Windows
        data = np.fromfile(path, dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        if image is None:
            raise ValueError("not a readable image")
        self.image = image

    def get_frame(self):
        return self.image

    def close(self):
        pass


class BackgroundLibrary:
    """Keeps the list of files in the chosen folder and which one is showing."""

    def __init__(self):
        self.folder = None
        self.files = []
        self.index = 0
        self.current = None        # ImageBackground / VideoBackground / None
        self.problem = None        # text describing why nothing is showing

    def load_folder(self, folder):
        """Returns a status message for the user."""
        self.close_current()
        self.folder, self.files, self.index = folder, [], 0
        if not folder or not os.path.isdir(folder):
            self.problem = "Background folder not found - press Choose Folder."
            return self.problem
        supported = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS
        self.files = sorted(
            os.path.join(folder, name) for name in os.listdir(folder)
            if os.path.splitext(name)[1].lower() in supported
            and os.path.isfile(os.path.join(folder, name)))
        if not self.files:
            self.problem = ("No pictures or videos in that folder. Supported: JPG, JPEG, PNG, "
                            "BMP, WEBP, MP4, AVI, MOV, MKV, WEBM.")
            return self.problem
        self.open_current()
        return f"Loaded {len(self.files)} background(s) from {os.path.basename(folder)}"

    def open_current(self):
        self.close_current()
        path = self.files[self.index]
        try:
            if os.path.splitext(path)[1].lower() in VIDEO_EXTENSIONS:
                self.current = VideoBackground(path)
            else:
                self.current = ImageBackground(path)
            self.problem = None
        except Exception as error:
            self.current = None
            self.problem = f"Can't read {os.path.basename(path)} ({error}). Press Next."

    def step(self, direction):
        """direction = +1 (Next) or -1 (Prev). Wraps around at both ends."""
        if not self.files:
            return
        self.index = (self.index + direction) % len(self.files)
        self.open_current()

    def get_frame(self):
        return self.current.get_frame() if self.current else None

    def position_text(self):
        if not self.files:
            return "0 of 0"
        return f"{self.index + 1} of {len(self.files)} — {os.path.basename(self.files[self.index])}"

    def close_current(self):
        if self.current:
            self.current.close()
            self.current = None


# =============================================================================
# THE WINDOW (Tkinter)
# =============================================================================

class GreenScreenApp:
    def __init__(self, root):
        self.root = root
        self.running = True

        # --- state ---
        self.mode = "Background"
        self.effect_on = True
        self.camera = None
        self.next_camera_retry = 0.0
        self.segmenter = None
        self.model_error = None
        self.model_ready = False
        self.model_bytes = 0
        self.stop_event = threading.Event()
        self.backgrounds = BackgroundLibrary()
        self.empty_room = None
        self.countdown_end = None
        self.room_changed_warning = False
        self.color_index = 0
        self.last_output = None        # processed frame, for Save Photo
        self.frame_count = 0
        self.fps = 0.0
        self.fps_timer = time.monotonic()
        self.fps_frames = 0
        self.temporary_status = None
        self.temporary_status_until = 0.0
        self.photo_image = None        # keep a reference or Tk shows nothing
        self.preview_image = None
        self.class_percentages = np.zeros(len(CLASS_NAMES))

        # --- folders + first-run files ---
        os.makedirs(PHOTOS_FOLDER, exist_ok=True)
        create_starter_backgrounds(BACKGROUNDS_FOLDER)

        self.build_window()
        self.set_status(self.backgrounds.load_folder(BACKGROUNDS_FOLDER))
        self.refresh_background_panel()
        self.select_mode("Background")
        self.start_model_loading()
        self.connect_camera()

        root.protocol("WM_DELETE_WINDOW", self.quit_app)
        self.bind_keys()
        self.loop_job = self.root.after(10, self.update_loop)

    # ------------------------------------------------------------------ layout
    def build_window(self):
        self.root.title("Every Pixel Decides — A Green Screen Without a Green Screen")
        self.root.configure(bg=WINDOW_BG)
        self.root.geometry("1280x720")
        self.root.minsize(920, 600)

        # LEFT: camera view
        self.video_area = tk.Frame(self.root, bg="black")
        self.video_area.pack(side="left", fill="both", expand=True, padx=(10, 5), pady=10)
        self.video_label = tk.Label(self.video_area, bg="black")
        self.video_label.place(relx=0.5, rely=0.5, anchor="center")

        # RIGHT: control panel
        panel = tk.Frame(self.root, bg=PANEL_BG, width=PANEL_WIDTH)
        panel.pack(side="right", fill="y", padx=(5, 10), pady=10)
        panel.pack_propagate(False)
        self.panel = panel

        tk.Label(panel, text="Every Pixel Decides", bg=PANEL_BG, fg=GOLD,
                 font=(FONT, 16, "bold")).pack(anchor="w", padx=14, pady=(12, 0))
        tk.Label(panel, text="A green screen without a green screen", bg=PANEL_BG,
                 fg=MUTED_TEXT, font=(FONT, 9)).pack(anchor="w", padx=14, pady=(0, 8))

        # Mode buttons
        self.mode_buttons = {}
        for number, mode in enumerate(MODES, start=1):
            button = tk.Button(panel, text=f"{number}  {mode}", anchor="w", relief="flat",
                               font=(FONT, 11, "bold"), bd=0, padx=12, pady=5, cursor="hand2",
                               command=lambda m=mode: self.select_mode(m))
            button.pack(fill="x", padx=14, pady=2)
            self.mode_buttons[mode] = button

        # Mode-specific area (we swap the card inside it)
        self.mode_card_holder = tk.Frame(panel, bg=PANEL_BG)
        self.mode_card_holder.pack(fill="x", padx=14, pady=(10, 4))
        self.mode_cards = {
            "Background": self.build_background_card(),
            "Blur": self.build_blur_card(),
            "Ghost": self.build_ghost_card(),
            "Recolor": self.build_recolor_card(),
            "AI View": self.build_ai_view_card(),
        }

        # General controls at the bottom
        bottom = tk.Frame(panel, bg=PANEL_BG)
        bottom.pack(side="bottom", fill="x", padx=14, pady=(4, 12))
        self.status_label = tk.Label(bottom, text="", bg=PANEL_BG, fg=TEXT_COLOR, font=(FONT, 9),
                                     wraplength=PANEL_WIDTH - 30, justify="left", anchor="w")
        self.status_label.pack(side="bottom", fill="x", pady=(6, 0))
        self.fps_label = tk.Label(bottom, text="FPS —", bg=PANEL_BG, fg=MUTED_TEXT, font=(FONT, 9),
                                  anchor="w")
        self.fps_label.pack(side="bottom", fill="x")
        row = tk.Frame(bottom, bg=PANEL_BG)
        row.pack(side="bottom", fill="x", pady=(0, 6))
        self.make_button(row, "Save Photo", self.save_photo).pack(side="left", expand=True, fill="x", padx=(0, 3))
        self.make_button(row, "Quit", self.quit_app, bg="#7a2e2e").pack(side="left", expand=True, fill="x", padx=(3, 0))
        self.effect_button = self.make_button(bottom, "", self.toggle_effect)
        self.effect_button.pack(side="bottom", fill="x", pady=(0, 6))
        self.refresh_effect_button()

    def make_button(self, parent, text, command, bg=BUTTON_BG):
        return tk.Button(parent, text=text, command=command, bg=bg, fg=TEXT_COLOR,
                         activebackground=BUTTON_ACTIVE_BG, activeforeground=TEXT_COLOR,
                         relief="flat", bd=0, font=(FONT, 10), padx=8, pady=5, cursor="hand2")

    def make_card(self, title):
        card = tk.Frame(self.mode_card_holder, bg=CARD_BG)
        tk.Label(card, text=title, bg=CARD_BG, fg=GOLD, font=(FONT, 10, "bold")).pack(
            anchor="w", padx=10, pady=(8, 4))
        return card

    def card_text(self, card, text, color=TEXT_COLOR, size=9):
        label = tk.Label(card, text=text, bg=CARD_BG, fg=color, font=(FONT, size),
                         wraplength=PANEL_WIDTH - 60, justify="left", anchor="w")
        label.pack(fill="x", padx=10, pady=2)
        return label

    def build_background_card(self):
        card = self.make_card("Background")
        self.bg_preview = tk.Label(card, bg="#111")
        self.bg_preview.pack(padx=10, pady=4)
        self.bg_position_label = self.card_text(card, "")
        row = tk.Frame(card, bg=CARD_BG)
        row.pack(fill="x", padx=10, pady=4)
        self.make_button(row, "◀ Prev", lambda: self.change_background(-1)).pack(side="left", expand=True, fill="x", padx=(0, 3))
        self.make_button(row, "Next ▶", lambda: self.change_background(+1)).pack(side="left", expand=True, fill="x", padx=(3, 0))
        self.make_button(card, "Choose Folder…", self.choose_folder).pack(fill="x", padx=10, pady=(2, 4))
        self.bg_folder_label = self.card_text(card, "", MUTED_TEXT, 8)
        tk.Frame(card, bg=CARD_BG, height=4).pack()
        return card

    def build_blur_card(self):
        card = self.make_card("Blur")
        self.card_text(card, "The room is blurred and you stay sharp.")
        self.card_text(card, "Blur strength:", MUTED_TEXT)
        self.blur_strength = tk.IntVar(value=DEFAULT_BLUR_STRENGTH)
        tk.Scale(card, from_=5, to=60, orient="horizontal", variable=self.blur_strength,
                 bg=CARD_BG, fg=TEXT_COLOR, troughcolor=BUTTON_BG, highlightthickness=0,
                 bd=0, showvalue=True).pack(fill="x", padx=10, pady=(0, 8))
        return card

    def build_ghost_card(self):
        card = self.make_card("Ghost")
        self.make_button(card, "Capture Empty Room", self.start_room_capture).pack(fill="x", padx=10, pady=4)
        self.countdown_label = tk.Label(card, text="", bg=CARD_BG, fg=GOLD, font=(FONT, 34, "bold"))
        self.countdown_label.pack()
        self.room_status_label = self.card_text(card, "No room memorized yet.")
        self.card_text(card, "Press the button, step out of view before the countdown "
                             "ends, then walk back in. Keep the camera still and the lights "
                             "the same — the saved photo only matches if the room hasn't changed.",
                       MUTED_TEXT, 8)
        tk.Frame(card, bg=CARD_BG, height=6).pack()
        return card

    def build_recolor_card(self):
        card = self.make_card("Recolor")
        swatches = tk.Frame(card, bg=CARD_BG)
        swatches.pack(fill="x", padx=10, pady=4)
        self.hair_swatch = tk.Label(swatches, width=6, height=2, relief="flat")
        self.hair_swatch.grid(row=0, column=0, padx=(0, 8))
        self.hair_name_label = tk.Label(swatches, bg=CARD_BG, fg=TEXT_COLOR, font=(FONT, 10, "bold"),
                                        anchor="w", justify="left")
        self.hair_name_label.grid(row=0, column=1, sticky="w")
        self.clothes_swatch = tk.Label(swatches, width=6, height=2, relief="flat")
        self.clothes_swatch.grid(row=1, column=0, padx=(0, 8), pady=(6, 0))
        self.clothes_name_label = tk.Label(swatches, bg=CARD_BG, fg=TEXT_COLOR, font=(FONT, 10),
                                           anchor="w", justify="left")
        self.clothes_name_label.grid(row=1, column=1, sticky="w", pady=(6, 0))
        self.make_button(card, "Next Color", self.next_color).pack(fill="x", padx=10, pady=6)
        self.card_text(card, "Hair gets the chosen colour, clothes get the opposite colour. "
                             "Face and skin are left alone.", MUTED_TEXT, 8)
        tk.Frame(card, bg=CARD_BG, height=6).pack()
        self.refresh_color_panel()
        return card

    def build_ai_view_card(self):
        card = self.make_card("AI View — what the model sees")
        self.legend_percent_labels = []
        for name, color in zip(CLASS_NAMES, CLASS_COLORS_BGR):
            row = tk.Frame(card, bg=CARD_BG)
            row.pack(fill="x", padx=10, pady=1)
            tk.Label(row, bg=bgr_to_hex(color), width=3).pack(side="left")
            tk.Label(row, text=name, bg=CARD_BG, fg=TEXT_COLOR, font=(FONT, 10)).pack(side="left", padx=8)
            percent = tk.Label(row, text="", bg=CARD_BG, fg=MUTED_TEXT, font=(FONT, 9))
            percent.pack(side="right")
            self.legend_percent_labels.append(percent)
        self.card_text(card, "All six classes come straight from the model. Each pixel shows "
                             "the class it is most confident about; % = share of the image. "
                             "'Other' means accessories like glasses or jewellery.", MUTED_TEXT, 8)
        tk.Frame(card, bg=CARD_BG, height=6).pack()
        return card

    def bind_keys(self):
        for number, mode in enumerate(MODES, start=1):
            self.root.bind(str(number), lambda event, m=mode: self.select_mode(m))
        self.root.bind("<Left>", lambda e: self.change_background(-1))
        self.root.bind("<Right>", lambda e: self.change_background(+1))
        self.root.bind("<space>", lambda e: self.save_photo())
        self.root.bind("e", lambda e: self.toggle_effect())
        self.root.bind("c", lambda e: self.next_color())
        self.root.bind("r", lambda e: self.start_room_capture())
        self.root.bind("<Escape>", lambda e: self.quit_app())

    # ------------------------------------------------------------ button actions
    def select_mode(self, mode):
        self.mode = mode
        for name, button in self.mode_buttons.items():
            if name == mode:   # only the active mode is gold
                button.configure(bg=GOLD, fg="#1a1a1a", activebackground=GOLD, activeforeground="#1a1a1a")
            else:
                button.configure(bg=BUTTON_BG, fg=TEXT_COLOR, activebackground=BUTTON_ACTIVE_BG,
                                 activeforeground=TEXT_COLOR)
        for card in self.mode_cards.values():
            card.pack_forget()
        self.mode_cards[mode].pack(fill="x")
        if mode == "Ghost" and self.empty_room is None:
            self.set_status("Ghost mode: capture the empty room first.")
        if mode == "Background" and self.backgrounds.problem:
            self.set_status(self.backgrounds.problem)

    def toggle_effect(self):
        self.effect_on = not self.effect_on
        self.refresh_effect_button()

    def refresh_effect_button(self):
        if self.effect_on:
            self.effect_button.configure(text="Effect: ON  (click to see original)", bg="#2f6b3f")
        else:
            self.effect_button.configure(text="Effect: OFF  (showing original camera)", bg="#5a5f6c")

    def change_background(self, direction):
        self.backgrounds.step(direction)
        self.refresh_background_panel()
        if self.backgrounds.problem:
            self.set_status(self.backgrounds.problem)

    def choose_folder(self):
        folder = filedialog.askdirectory(title="Choose a folder of background pictures/videos",
                                         initialdir=self.backgrounds.folder or APP_FOLDER)
        if not folder:   # user pressed Cancel
            return
        self.set_status(self.backgrounds.load_folder(folder))
        self.refresh_background_panel()

    def refresh_background_panel(self):
        self.bg_position_label.configure(text=self.backgrounds.position_text())
        folder = self.backgrounds.folder or "(none)"
        self.bg_folder_label.configure(text=f"Folder: {folder}")
        frame = self.backgrounds.get_frame()
        if frame is None:
            frame = message_frame(256, 144, ["no preview"])
        thumbnail = cv2.cvtColor(resize_to_cover(frame, 256, 144), cv2.COLOR_BGR2RGB)
        self.preview_image = ImageTk.PhotoImage(Image.fromarray(thumbnail))
        self.bg_preview.configure(image=self.preview_image)

    def start_room_capture(self):
        if self.countdown_end is not None:
            return      # already counting down
        if self.camera is None:
            self.set_status("No camera — can't capture the room.")
            return
        self.select_mode("Ghost")
        self.countdown_end = time.monotonic() + GHOST_COUNTDOWN_SECONDS
        self.set_status("Step out of the camera view now!")

    def next_color(self):
        self.color_index = (self.color_index + 1) % len(RECOLOR_PALETTE)
        self.refresh_color_panel()

    def refresh_color_panel(self):
        name, hair_bgr = RECOLOR_PALETTE[self.color_index]
        clothes_bgr = complementary_color(hair_bgr)
        self.hair_swatch.configure(bg=bgr_to_hex(hair_bgr))
        self.hair_name_label.configure(text=f"Hair: {name}")
        self.clothes_swatch.configure(bg=bgr_to_hex(clothes_bgr))
        self.clothes_name_label.configure(text=f"Clothes: {hue_name(clothes_bgr)}\n(complementary)")

    def save_photo(self):
        """Saves exactly what's in the camera view (full resolution, no panel)."""
        if self.last_output is None:
            self.set_status("Nothing to save yet.")
            return
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        mode_tag = self.mode.replace(" ", "") if self.effect_on else "Original"
        path = os.path.join(PHOTOS_FOLDER, f"greenscreen_{mode_tag}_{stamp}.png")
        ok, encoded = cv2.imencode(".png", self.last_output)
        if ok:
            encoded.tofile(path)   # works with non-English folder names too
            self.set_status(f"Photo saved: saved_photos/{os.path.basename(path)}")
        else:
            self.set_status("Could not save the photo.")

    def set_status(self, text, seconds=5.0):
        self.temporary_status = text
        self.temporary_status_until = time.monotonic() + seconds
        self.status_label.configure(text=text)

    # ------------------------------------------------------------ camera + model
    def connect_camera(self):
        self.set_status("Opening camera…")
        self.root.update_idletasks()
        self.camera = open_camera()
        if self.camera is None:
            self.set_status("Camera not found. Check that no other app (Zoom, Teams, Camera) "
                            "is using it and that Windows camera privacy settings allow "
                            "desktop apps. Retrying every 3 seconds…", seconds=10)
            self.next_camera_retry = time.monotonic() + 3
        else:
            w = int(self.camera.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(self.camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.set_status(f"Camera ready ({w}x{h}).")

    def start_model_loading(self):
        """Download (if needed) in a background thread so the window stays responsive."""
        def worker():
            def on_progress(byte_count):
                self.model_bytes = byte_count
            self.model_error = download_model(on_progress, self.stop_event)
            self.model_ready = self.model_error is None
        threading.Thread(target=worker, daemon=True).start()

    def create_segmenter_if_ready(self):
        """Called from the main loop. Creates the MediaPipe segmenter once the
        file is available (MediaPipe objects are created on the main thread)."""
        if self.segmenter is not None or not self.model_ready:
            return
        self.model_ready = False
        try:
            self.segmenter = PersonSegmenter(MODEL_PATH)
            self.set_status("AI model loaded — every pixel is deciding.")
        except Exception as error:
            self.model_error = f"MediaPipe could not load the model: {error}"

    # ---------------------------------------------------------------- main loop
    def update_loop(self):
        if not self.running:
            return
        try:
            self.process_one_frame()
        except Exception as error:   # never let one bad frame crash the app
            self.set_status(f"Error: {error}")
        if self.running:
            self.loop_job = self.root.after(1, self.update_loop)

    def read_camera_frame(self):
        if self.camera is None:
            if time.monotonic() >= self.next_camera_retry:
                self.connect_camera()
            return None
        ok, frame = self.camera.read()
        if not ok or frame is None:
            self.camera.release()
            self.camera = None
            self.next_camera_retry = time.monotonic() + 3
            self.set_status("Lost the camera picture. Retrying in 3 seconds…", seconds=10)
            return None
        if frame.shape[1] > PROCESS_MAX_WIDTH:
            new_height = int(round(frame.shape[0] * PROCESS_MAX_WIDTH / frame.shape[1]))
            frame = cv2.resize(frame, (PROCESS_MAX_WIDTH, new_height), interpolation=cv2.INTER_AREA)
        return cv2.flip(frame, 1) if MIRROR_CAMERA else frame

    def process_one_frame(self):
        self.create_segmenter_if_ready()
        frame = self.read_camera_frame()
        if frame is None:
            self.show_frame(message_frame(960, 540, ["No camera picture", "See the status line ->"]))
            self.root.after(30)   # don't spin at 100% CPU while waiting
            return

        # Run the AI on this frame
        confidence = None
        if self.segmenter is not None:
            confidence = self.segmenter.segment(frame)

        output = self.make_output(frame, confidence)
        self.handle_ghost_countdown(frame, confidence)
        self.last_output = output
        self.show_frame(output)
        self.update_side_info()

    def make_output(self, frame, confidence):
        """Choose what to show based on the mode and the Effect switch."""
        if not self.effect_on:
            return frame
        if confidence is None:
            return frame   # model not loaded yet; status line explains
        frame_size = (frame.shape[1], frame.shape[0])

        if self.mode == "Background":
            background = self.backgrounds.get_frame()
            if background is None:
                return frame
            return apply_background(frame, person_mask_from_confidence(confidence, frame_size), background)

        if self.mode == "Blur":
            return apply_blur(frame, person_mask_from_confidence(confidence, frame_size),
                              self.blur_strength.get())

        if self.mode == "Ghost":
            if self.empty_room is None or self.countdown_end is not None:
                return frame
            ghost_alpha = ghost_mask_from_confidence(confidence, frame_size)
            self.check_room_still_matches(frame, ghost_alpha)
            return apply_ghost(frame, ghost_alpha, self.empty_room)

        if self.mode == "Recolor":
            name, hair_bgr = RECOLOR_PALETTE[self.color_index]
            return apply_recolor(frame, confidence, hair_bgr, complementary_color(hair_bgr))

        if self.mode == "AI View":
            image, self.class_percentages = apply_ai_view(frame, confidence)
            return image
        return frame

    def handle_ghost_countdown(self, frame, confidence):
        """Non-blocking countdown: each loop we just check the clock."""
        if self.countdown_end is None:
            self.countdown_label.configure(text="")
            return
        remaining = self.countdown_end - time.monotonic()
        if remaining > 0:
            self.countdown_label.configure(text=str(int(np.ceil(remaining))))
            return
        # Time's up -> memorize the room
        self.countdown_end = None
        self.countdown_label.configure(text="")
        self.empty_room = frame.copy()
        self.room_changed_warning = False
        stamp = datetime.now().strftime("%H:%M:%S")
        if confidence is not None and (1.0 - confidence[..., 0]).mean() > 0.03:
            self.room_status_label.configure(text=f"Room memorized at {stamp}, but someone was "
                                                  "still visible. Recapture for a clean ghost.",
                                             fg="#ffb347")
            self.set_status("Room memorized — but I could still see a person in it.")
        else:
            self.room_status_label.configure(text=f"Room memorized at {stamp}.", fg="#7fdc8a")
            self.set_status("Room memorized. Walk back in and vanish!")

    def check_room_still_matches(self, frame, person_alpha):
        """Every 15 frames, compare the visible room with the saved photo.
        If they differ a lot (camera moved, lights changed), warn the user."""
        if self.frame_count % 15:
            return
        small_size = (frame.shape[1] // 8, frame.shape[0] // 8)
        live = cv2.resize(frame, small_size, interpolation=cv2.INTER_AREA).astype(np.int16)
        saved = cv2.resize(self.empty_room, small_size, interpolation=cv2.INTER_AREA).astype(np.int16)
        room_pixels = cv2.resize(person_alpha, small_size) < 0.1
        if room_pixels.sum() < 50:
            return
        difference = np.abs(live - saved).mean(axis=-1)[room_pixels].mean()
        changed = difference > GHOST_DIFFERENCE_WARNING
        if changed and not self.room_changed_warning:
            self.room_status_label.configure(text="The room looks different from the saved photo "
                                                  "(camera moved or lights changed). Recapture.",
                                             fg="#ffb347")
            self.set_status("Room changed — press Capture Empty Room again.")
        elif not changed and self.room_changed_warning:
            self.room_status_label.configure(text="Room memorized — matches the live view.", fg="#7fdc8a")
        self.room_changed_warning = changed

    def show_frame(self, frame):
        """Fit the image into the left area, keeping its shape (no stretching)."""
        area_w = max(self.video_area.winfo_width(), 320)
        area_h = max(self.video_area.winfo_height(), 180)
        h, w = frame.shape[:2]
        scale = min(area_w / w, area_h / h)
        size = (max(1, int(w * scale)), max(1, int(h * scale)))
        shown = cv2.resize(frame, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(shown, cv2.COLOR_BGR2RGB)
        self.photo_image = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.video_label.configure(image=self.photo_image)

    def update_side_info(self):
        self.frame_count += 1
        self.fps_frames += 1
        now = time.monotonic()
        if now - self.fps_timer >= 1.0:
            self.fps = self.fps_frames / (now - self.fps_timer)
            self.fps_frames, self.fps_timer = 0, now
            self.fps_label.configure(text=f"FPS {self.fps:.1f}   ·   mode: {self.mode}")
            if self.mode == "AI View":
                for label, percent in zip(self.legend_percent_labels, self.class_percentages):
                    label.configure(text=f"{percent:4.1f}%")

        # Status line: a recent message wins; otherwise show model/ghost state
        if now > self.temporary_status_until:
            if self.model_error:
                text = self.model_error
            elif self.segmenter is None:
                text = f"Downloading AI model (one time only)… {self.model_bytes / 1e6:.1f} MB"
            elif self.mode == "Ghost" and self.empty_room is None:
                text = "Ghost mode: capture the empty room first."
            elif self.mode == "Background" and self.backgrounds.problem:
                text = self.backgrounds.problem
            else:
                text = "Ready."
            if self.status_label.cget("text") != text:
                self.status_label.configure(text=text)

    # ------------------------------------------------------------------ cleanup
    def quit_app(self):
        """Stop the loop, release the camera, video files and model, close the window."""
        if not self.running:
            return
        self.running = False
        try:
            self.root.after_cancel(self.loop_job)   # stop the frame loop
        except (tk.TclError, AttributeError, ValueError):
            pass
        self.stop_event.set()          # tells the download thread to stop
        if self.camera is not None:
            self.camera.release()
        self.backgrounds.close_current()
        if self.segmenter is not None:
            try:
                self.segmenter.close()
            except Exception:
                pass
        self.root.destroy()


def main():
    print(f"Python {sys.version.split()[0]} · MediaPipe {mp.__version__} · OpenCV {cv2.__version__}")
    if sys.version_info < (3, 9):
        print("Warning: MediaPipe needs Python 3.9 or newer.")
    root = tk.Tk()
    GreenScreenApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
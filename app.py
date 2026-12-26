import json
import os
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi import (
    FastAPI, UploadFile, File, Form, WebSocket, WebSocketDisconnect,
    HTTPException
)
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles

from face_utils import detect_faces, crop_face, to_tensor
from model import FaceNet

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
STATIC = ROOT / "static"
UPLOADS = ROOT / "uploads"
DB = ROOT / "gallery.json"
CONFIG_FILE = ARTIFACTS / "id_config.json"

MAX_IMAGE_BYTES = 12 * 1024 * 1024
MAX_VIDEO_BYTES = 200 * 1024 * 1024
MAX_WEBSOCKET_FRAME_BYTES = 8 * 1024 * 1024
MAX_ENROL_FILES = 20

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
checkpoint_path = ARTIFACTS / "facenet.pt"
if not checkpoint_path.exists():
    raise FileNotFoundError(f"Missing trained checkpoint: {checkpoint_path}")

# Load the already-trained checkpoint. No training or notebook modification.
try:
    ck = torch.load(checkpoint_path, map_location=device, weights_only=False)
except TypeError:  # compatibility with older PyTorch
    ck = torch.load(checkpoint_path, map_location=device)

model = FaceNet(int(ck["emb"])).to(device)
model.load_state_dict(ck["model"])
model.eval()

# The checkpoint threshold and config threshold were inconsistent in the
# supplied project (0.925 vs 0.35). Keep the checkpoint value as the default.
checkpoint_threshold = float(ck["threshold"])
if not 0.0 < checkpoint_threshold < 2.0:
    raise ValueError("Checkpoint contains an invalid distance threshold.")

if CONFIG_FILE.exists():
    with CONFIG_FILE.open("r", encoding="utf-8") as f:
        config = json.load(f)
    configured_threshold = float(config.get("threshold", checkpoint_threshold))
else:
    configured_threshold = checkpoint_threshold

if not 0.0 < configured_threshold < 2.0:
    raise ValueError("artifacts/id_config.json has an invalid threshold.")

# A deliberate mismatch is not silently allowed: use the checkpoint threshold
# until a user calibrates a new value against labelled identification data.
if abs(configured_threshold - checkpoint_threshold) > 1e-8:
    configured_threshold = checkpoint_threshold

T = configured_threshold

UPLOADS.mkdir(parents=True, exist_ok=True)
app = FastAPI(title="Face Recognition")
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")


def load_gallery():
    if not DB.exists():
        return {}
    try:
        with DB.open("r", encoding="utf-8") as f:
            raw = json.load(f)
    except (json.JSONDecodeError, OSError) as exc:
        raise RuntimeError(
            f"Could not read {DB.name}. Back it up and repair/remove the invalid JSON."
        ) from exc

    if not isinstance(raw, dict):
        raise RuntimeError("gallery.json must contain a JSON object.")

    clean = {}
    for name, vectors in raw.items():
        if not isinstance(name, str) or not isinstance(vectors, list):
            continue
        valid = []
        for vector in vectors:
            try:
                arr = np.asarray(vector, dtype=np.float32)
                if arr.shape == (int(ck["emb"]),) and np.isfinite(arr).all():
                    norm = np.linalg.norm(arr)
                    if norm > 1e-8:
                        valid.append((arr / norm).tolist())
            except (TypeError, ValueError):
                continue
        if valid:
            clean[name] = valid
    return clean


gallery = load_gallery()


def save_gallery(data):
    """Atomically replace gallery.json after a complete successful write."""
    temp = DB.with_suffix(".json.tmp")
    with temp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, DB)


def decode(data):
    if not data:
        raise HTTPException(400, "The uploaded file is empty.")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Not a valid or supported image.")
    if img.shape[0] < 40 or img.shape[1] < 40:
        raise HTTPException(400, "Image is too small.")
    return img


def embed(img, box):
    with torch.inference_mode():
        tensor = to_tensor(crop_face(img, box)).unsqueeze(0).to(device)
        vector = model(tensor)[0].detach().cpu().numpy().astype(np.float32)
    if vector.shape != (int(ck["emb"]),) or not np.isfinite(vector).all():
        raise ValueError("Model produced an invalid embedding.")
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-8:
        raise ValueError("Model produced a zero-length embedding.")
    return vector / norm


def recognise(img):
    started = time.time()
    results = []
    boxes = detect_faces(img)

    # Pre-stack valid gallery embeddings once per image.
    gallery_matrix = []
    gallery_names = []
    for person, vectors in gallery.items():
        for vector in vectors:
            arr = np.asarray(vector, dtype=np.float32)
            if arr.shape == (int(ck["emb"]),) and np.isfinite(arr).all():
                gallery_matrix.append(arr)
                gallery_names.append(person)

    matrix = np.stack(gallery_matrix) if gallery_matrix else None

    for box in boxes:
        try:
            vector = embed(img, box)
            name, best = "Unknown", None

            if matrix is not None:
                distances = np.linalg.norm(matrix - vector[None, :], axis=1)
                index = int(np.argmin(distances))
                best = float(distances[index])
                if best < T:
                    name = gallery_names[index]

            results.append({
                "box": list(box),
                "name": name,
                "distance": best,
                "known": name != "Unknown"
            })
        except (ValueError, cv2.error):
            # Skip a crop that cannot be processed; do not fabricate a match.
            continue

    return {"faces": results, "ms": round((time.time() - started) * 1000, 1)}


async def read_limited(upload: UploadFile, limit: int):
    chunks = []
    total = 0
    while True:
        chunk = await upload.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise HTTPException(413, "Uploaded file is too large.")
        chunks.append(chunk)
    return b"".join(chunks)


@app.get("/")
def home():
    return FileResponse(str(STATIC / "index.html"))


@app.get("/health")
def health():
    return {
        "status": "ok",
        "device": str(device),
        "gallery_people": len(gallery),
        "threshold": T
    }


@app.post("/image")
async def image(file: UploadFile = File(...)):
    data = await read_limited(file, MAX_IMAGE_BYTES)
    return recognise(decode(data))


@app.post("/enrol")
async def enrol(
    name: str = Form(...),
    files: list[UploadFile] = File(...)
):
    name = name.strip()
    if not name:
        raise HTTPException(400, "Name cannot be empty.")
    if len(name) > 60:
        raise HTTPException(400, "Name must be 60 characters or fewer.")
    if not files:
        raise HTTPException(400, "Select at least one photo.")
    if len(files) > MAX_ENROL_FILES:
        raise HTTPException(400, f"Upload no more than {MAX_ENROL_FILES} photos at once.")

    accepted = []
    skipped = 0
    errors = []

    for upload in files:
        try:
            data = await read_limited(upload, MAX_IMAGE_BYTES)
            img = decode(data)
            boxes = detect_faces(img)
            if len(boxes) != 1:
                skipped += 1
                errors.append(f"{upload.filename or 'photo'}: expected exactly one detectable face.")
                continue

            x, y, w, h = boxes[0]
            if min(w, h) < 60:
                skipped += 1
                errors.append(f"{upload.filename or 'photo'}: face is too small.")
                continue

            vector = embed(img, boxes[0])
            accepted.append(vector.tolist())
        except HTTPException as exc:
            skipped += 1
            errors.append(f"{upload.filename or 'photo'}: {exc.detail}")
        except (ValueError, cv2.error) as exc:
            skipped += 1
            errors.append(f"{upload.filename or 'photo'}: {str(exc)}")

    if not accepted:
        raise HTTPException(
            400,
            {
                "message": "No usable face photos were added.",
                "skipped": skipped,
                "details": errors[:10]
            }
        )

    updated = {key: list(value) for key, value in gallery.items()}
    updated.setdefault(name, []).extend(accepted)
    save_gallery(updated)

    gallery.clear()
    gallery.update(updated)

    return {
        "name": name,
        "added": len(accepted),
        "skipped": skipped,
        "total": len(gallery[name]),
        "details": errors[:10]
    }


@app.get("/gallery")
def people():
    return {name: len(vectors) for name, vectors in gallery.items()}


@app.delete("/gallery/{name}")
def delete_person(name: str):
    if name not in gallery:
        raise HTTPException(404, "Person not found.")
    updated = {key: value for key, value in gallery.items() if key != name}
    save_gallery(updated)
    gallery.clear()
    gallery.update(updated)
    return {"message": f"{name} deleted successfully."}


@app.post("/video")
async def video(file: UploadFile = File(...)):
    data = await read_limited(file, MAX_VIDEO_BYTES)
    if not data:
        raise HTTPException(400, "The uploaded video is empty.")
    video_id = uuid.uuid4().hex
    destination = UPLOADS / video_id
    with destination.open("wb") as f:
        f.write(data)
    return {"id": video_id}


@app.get("/video/{vid}")
def stream(vid: str, every: int = 3):
    if not vid.isalnum():
        raise HTTPException(404, "Video not found.")
    path = UPLOADS / vid
    if not path.is_file():
        raise HTTPException(404, "Video not found.")
    every = max(1, min(int(every), 30))

    def frames():
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            cap.release()
            return
        index = 0
        result = {"faces": [], "ms": 0.0}
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if index % every == 0 or index == 0:
                    result = recognise(frame)

                for item in result["faces"]:
                    x, y, w, h = item["box"]
                    color = (0, 200, 0) if item["known"] else (0, 0, 255)
                    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                    distance = item["distance"]
                    label = item["name"]
                    if distance is not None:
                        label += f" {distance:.2f}"
                    cv2.putText(frame, label, (x, max(20, y - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                cv2.putText(frame, f"{result['ms']} ms",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 255, 255), 2)
                ok_jpg, encoded = cv2.imencode(".jpg", frame)
                if not ok_jpg:
                    continue
                yield (
                    b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                    + encoded.tobytes() + b"\r\n"
                )
                index += 1
        finally:
            cap.release()

    return StreamingResponse(
        frames(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


@app.websocket("/ws")
async def websocket_recognition(websocket: WebSocket, every: int = 3):
    await websocket.accept()
    every = max(1, min(int(every), 30))
    index = 0
    last_result = {"faces": [], "ms": 0.0}
    try:
        while True:
            data = await websocket.receive_bytes()
            if len(data) > MAX_WEBSOCKET_FRAME_BYTES:
                await websocket.send_json({
                    "faces": [], "ms": 0.0,
                    "error": "Frame too large."
                })
                continue
            if index % every == 0:
                try:
                    last_result = recognise(decode(data))
                except HTTPException:
                    last_result = {"faces": [], "ms": 0.0}
            await websocket.send_json(last_result)
            index += 1
    except WebSocketDisconnect:
        pass

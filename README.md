# Face Recognition Project — Fixed Application Package

## What was changed
- Fixed the `/enrol` API contract: the browser sends `files`; the server accepts multiple files and returns `added`, `skipped`, and `total`.
- Added per-image validation, size limits, one-detected-face requirement, and no-save behaviour when no valid face photo is accepted.
- Added atomic `gallery.json` writes and validation of gallery vectors on load.
- Added the missing `DELETE /gallery/{name}` endpoint used by the Remove button.
- Added the `known` Boolean to recognition results so frontend box colours work.
- Aligned `artifacts/id_config.json` with the trained checkpoint threshold (0.925); did not retrain or alter the checkpoint.
- Improved Haar detection settings, added overlap suppression and an optional eye-pair heuristic.
- Added image/video/websocket upload limits and video capture cleanup.
- Fixed HTTPS WebSocket protocol selection, webcam frame handling, camera cleanup, and thumbnail URL cleanup.
- Updated HTML controls/instructions and responsive CSS.
- Added `/health` endpoint for a quick server check.

## Intentionally unchanged
- `train.ipynb` — preserved byte-for-byte from the supplied ZIP.
- `model.py` — preserved because the checkpoint architecture and 128-dimensional embedding are compatible.
- `artifacts/facenet.pt` — preserved byte-for-byte.
- Other training diagnostics and split metadata are preserved.

## Run
1. Extract this ZIP.
2. Open a terminal in the extracted project folder.
3. Create/activate your Python environment.
4. Install dependencies:
   `pip install -r requirements.txt`
5. Start:
   `uvicorn app:app --reload`
6. Open:
   `http://127.0.0.1:8000`

For webcam use, localhost is supported. On a remote host, browser camera access generally requires HTTPS.

## Important accuracy limitation
This package fixes the definite software integration bugs and adds conservative checks. It does not mathematically guarantee that Haar detection will never mistake an object for a face. The eye-pair check can also reject genuine faces with profiles, glasses, occlusion or poor lighting. Test with your own representative images.

The checkpoint's threshold is 0.925. The supplied `id_config.json` had 0.35, while the application had been using the checkpoint's 0.925. This package makes them consistent; it does NOT claim 0.925 is an optimally calibrated threshold for open-set identification. The supplied ROC/verification diagnostics are not sufficient to guarantee unknown-person rejection in a gallery-based identification application. Proper calibration requires labelled known and unknown validation images from the intended deployment conditions.

## Recommended acceptance tests
- Enrol a person using 4–5 clear photos; verify the accepted/skipped counts.
- Try an object-only photo during enrolment; it should not be saved if no face passes detection.
- Enrol a second person and verify both identities.
- Test a person who is not enrolled; inspect the distance and rejection result.
- Delete a person and confirm they disappear after refreshing/restarting.
- Test one image, one video and webcam.
- Restart the server and confirm gallery entries persist.

## Rollback
Keep a copy of your original ZIP. This package writes `gallery.json` and uploaded videos at runtime; those are not included in the source ZIP.
"# facial-recognition-project" 

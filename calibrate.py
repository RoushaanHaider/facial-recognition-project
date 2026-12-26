import json, glob, cv2, torch, numpy as np
from face_utils import detector, crop_face, to_tensor
from model import FaceNet

ck = torch.load("artifacts/facenet.pt", map_location="cpu")
model = FaceNet(ck["emb"]); model.load_state_dict(ck["model"]); model.eval()
splits = json.load(open("artifacts/splits.json"))
ROOT = "data/lfw_home/lfw_funneled"

def load(path):
    img = cv2.imread(path); H, W = img.shape[:2]
    b = detector.detectMultiScale(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 1.1, 5, minSize=(50, 50))
    s = int(W * .55)
    box = min(b, key=lambda r: abs(r[0]+r[2]/2-W/2) + abs(r[1]+r[3]/2-H/2)) if len(b) else ((W-s)//2, (H-s)//2, s, s)
    return crop_face(img, tuple(int(v) for v in box))

def embed_people(names):
    out = {}
    for n in names:
        imgs = [load(p) for p in sorted(glob.glob(f"{ROOT}/{n}/*.jpg"))]
        with torch.no_grad():
            out[n] = model(torch.stack([to_tensor(x) for x in imgs])).numpy()
    return out

def probes(E, G=5):
    known = [n for n in E if len(E[n]) > G]
    cents = {}
    for n in known:
        c = E[n][:G].mean(0); cents[n] = c / np.linalg.norm(c)
    def nearest(e):
        d = {n: np.linalg.norm(c - e) for n, c in cents.items()}
        n = min(d, key=d.get); return n, d[n]
    kn = [(*nearest(e), n) for n in known for e in E[n][G:]]
    unk = [nearest(e)[1] for n in E if n not in known for e in E[n]]
    return kn, unk, len(known)

def score(kn, unk, t):
    ok = np.mean([p == tr and d < t for p, d, tr in kn])
    rej = np.mean([d >= t for d in unk])
    return ok, rej

print("Embedding validation people..."); kn, unk, nk = probes(embed_people(splits["val"]))
print("Known people in val gallery:", nk)
ts = np.linspace(0.3, 1.5, 241)
best = max(ts, key=lambda t: sum(score(kn, unk, t)))
json.dump({"threshold": float(best)}, open("artifacts/id_config.json", "w"))
print(f"Chosen identification threshold (from val): {best:.3f}")

print("Embedding test people..."); kn, unk, nk = probes(embed_people(splits["test"]))
ok, rej = score(kn, unk, best)
print(f"TEST known people: {nk}")
print(f"Known person correctly identified: {ok:.3f}")
print(f"Strangers correctly labelled Unknown: {rej:.3f}")
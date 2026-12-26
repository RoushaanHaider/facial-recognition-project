import json, glob, cv2, torch, numpy as np, matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.manifold import TSNE
from face_utils import detect_faces, crop_face, to_tensor
from model import FaceNet

ck = torch.load("artifacts/facenet.pt", map_location="cpu")
model = FaceNet(ck["emb"]); model.load_state_dict(ck["model"]); model.eval()
T = ck["threshold"]   # chosen on validation people

def load(path):
    img = cv2.imread(path); H, W = img.shape[:2]
    b = detect_faces(img)
    s = int(W*.55)
    box = min(b, key=lambda r: abs(r[0]+r[2]/2-W/2)+abs(r[1]+r[3]/2-H/2)) if b else ((W-s)//2, (H-s)//2, s, s)
    return crop_face(img, box)

names = json.load(open("artifacts/splits.json"))["test"]
imgs, ids = [], []
for n in names:
    for p in sorted(glob.glob(f"data/lfw_home/lfw_funneled/{n}/*.jpg")):
        imgs.append(load(p)); ids.append(n)
with torch.no_grad():
    E = torch.cat([model(torch.stack([to_tensor(x) for x in imgs[i:i+128]])) for i in range(0, len(imgs), 128)]).numpy()
ids = np.array(ids)
dist = lambda i, j: np.linalg.norm(E[i]-E[j])

# Verification
rng = np.random.default_rng(0)
idx = {n: np.where(ids == n)[0] for n in names}
multi = [n for n in names if len(idx[n]) > 1]
pairs = []
for _ in range(3000):
    pairs.append((*rng.choice(idx[rng.choice(multi)], 2, replace=False), 1))
    a, b = rng.choice(names, 2, replace=False)
    pairs.append((rng.choice(idx[a]), rng.choice(idx[b]), 0))
d = np.array([dist(i, j) for i, j, _ in pairs]); y = np.array([l for *_, l in pairs])
auc = roc_auc_score(y, -d)
print(f"accuracy {((d < T) == y).mean():.3f}  AUC {auc:.3f}  threshold {T:.3f}")

fpr, tpr, _ = roc_curve(y, -d)
plt.plot(fpr, tpr); plt.title(f"ROC (AUC={auc:.3f})"); plt.savefig("artifacts/roc.png"); plt.close()
plt.hist(d[y == 1], 50, alpha=.6, label="same"); plt.hist(d[y == 0], 50, alpha=.6, label="different")
plt.axvline(T, color="k"); plt.legend(); plt.savefig("artifacts/distances.png"); plt.close()

# Identification: half of the known people's images form the gallery
known = multi[::2]
gallery = {n: idx[n][:len(idx[n])//2] for n in known}
probes = [(i, n) for n in known for i in idx[n][len(idx[n])//2:]]
probes += [(idx[n][0], "Unknown") for n in names if n not in known]
for method in ["nearest", "centroid"]:
    ok = 0
    for i, truth in probes:
        scores = {}
        for n, g in gallery.items():
            if method == "nearest":
                scores[n] = np.linalg.norm(E[g]-E[i], axis=1).min()
            else:
                c = E[g].mean(0); scores[n] = np.linalg.norm(c/np.linalg.norm(c)-E[i])
        best = min(scores, key=scores.get)
        ok += (best if scores[best] < T else "Unknown") == truth
    print(method, "identification accuracy", round(ok/len(probes), 3))

# t-SNE of the 8 people with most images
top = sorted(names, key=lambda n: -len(idx[n]))[:8]
sel = np.concatenate([idx[n][:40] for n in top])
xy = TSNE(2, perplexity=20, random_state=0).fit_transform(E[sel])
for n in top:
    m = ids[sel] == n; plt.scatter(*xy[m].T, s=10, label=n)
plt.legend(fontsize=6); plt.savefig("artifacts/tsne.png"); plt.close()

# Correct and wrong examples
right = np.where((d < T) == y)[0][:4]; wrong = np.where((d < T) != y)[0][:4]
fig, ax = plt.subplots(8, 2, figsize=(4, 16))
for row, k in enumerate([*right, *wrong]):
    for col in range(2):
        ax[row, col].imshow(imgs[pairs[k][col]]); ax[row, col].axis("off")
    ax[row, 0].set_title(f"{'correct' if row < len(right) else 'WRONG'} d={d[k]:.2f}")
plt.savefig("artifacts/examples.png")
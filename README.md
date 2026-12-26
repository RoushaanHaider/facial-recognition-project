# \# Facial Recognition Project

# 

# Face recognition system using a Siamese network with triplet loss, trained from scratch on the LFW dataset (PyTorch). It is served through FastAPI with an HTML, jQuery, Bootstrap and Tailwind frontend.

# 

# \## Folder structure

# \- train.ipynb: data exploration, triplet mining (easy, semi-hard, hard), model training

# \- face\_utils.py, model.py: face cropping and the embedding network

# \- test.py: verification, identification and result plots

# \- calibrate.py: picks an identification threshold on validation people

# \- build\_background.py: builds the background face set used to reject strangers

# \- app.py: FastAPI backend (image, video, webcam, enrolment)

# \- static/: web frontend

# \- artifacts/: trained weights, splits, thresholds and background embeddings

# 

# \## Install

# python -m venv venv

# venv\\Scripts\\activate

# pip install -r requirements.txt

# python -c "from sklearn.datasets import fetch\_lfw\_people as f; f(data\_home='data')"

# 

# \## Train

# Run train.ipynb on a GPU (for example Google Colab). It saves artifacts/facenet.pt and artifacts/splits.json.

# 

# \## Test

# python test.py

# python calibrate.py

# python build\_background.py

# 

# \## Run the app

# uvicorn app:app --port 8001

# Open http://127.0.0.1:8000. Enrol people in the People tab with 4-5 clear photos each, then use the Image, Video or Webcam tabs.

# 

# \## Results

# \- Embedding size 128, margin 0.2, semi-hard mining

# \- Verification on unseen test people: accuracy 0.841, AUC 0.922, verification threshold 0.925

# \- Identification (51 unseen test people, 4-5 gallery photos each): known people correctly identified 20.8%, strangers correctly labelled Unknown 82.6%

# \- Demo identification threshold: 0.4, chosen by hand on photos of enrolled people and strangers

# \- In the app, a face is named only if it is within the threshold of an enrolled person and closer to that person than to 800 background LFW faces

# 

# \## Limitations

# \- Face detection uses OpenCV's Haar cascade, which can miss faces or box non-faces. Babies, side views and tilted heads work poorly.

# \- The network was trained on adult faces from LFW, so young children's faces are harder to tell apart.

# \- Open-set identification is hard for a small network trained from scratch on limited data.


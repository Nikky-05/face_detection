import os
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
from PIL import Image
import numpy as np
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1

# Config
UPLOAD_FOLDER = "uploads"
ALLOWED_EXT = {"png", "jpg", "jpeg", "jfif", "webp"}
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20MB

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Face detection & model (FaceNet)
mtcnn = MTCNN(image_size=160, margin=14, keep_all=False, device=device)  # crops aligned faces
resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)      # FaceNet-style embeddings


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


def load_img(path):
    return Image.open(path).convert('RGB')


def get_embedding(img_path):
    """
    Returns normalized embedding (1D numpy array) or raises Exception if face not found.
    """
    img = load_img(img_path)
    # mtcnn returns a PIL-like tensor crop (or None)
    face = mtcnn(img)  # returns a single tensor (3x160x160) or None
    if face is None:
        raise ValueError("No face detected")
    # Move to device and add batch dim
    face = face.unsqueeze(0).to(device)  # shape (1,3,160,160)
    with torch.no_grad():
        emb = resnet(face)               # (1,512)
    emb = emb.squeeze(0).cpu().numpy()
    # L2-normalize embedding (important)
    emb = emb / np.linalg.norm(emb)
    return emb


def cosine_similarity(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


@app.route("/")
def index():
    return render_template("index_facenet.html")


@app.route("/uploads/<path:filename>")
def uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)


@app.route("/verify", methods=["POST"])
def verify():
    selfie = request.files.get("selfie")
    document = request.files.get("document")
    # optional threshold (float between -1..1 for cosine)
    threshold = float(request.form.get("threshold", 0.50))

    if selfie is None or document is None:
        return jsonify({"error": "Two files required: selfie and document."}), 400
    if not (allowed_file(selfie.filename) and allowed_file(document.filename)):
        return jsonify({"error": "Unsupported file type."}), 400

    selfie_fn = secure_filename(selfie.filename)
    doc_fn = secure_filename(document.filename)
    selfie_path = os.path.join(app.config["UPLOAD_FOLDER"], f"selfie_{selfie_fn}")
    doc_path = os.path.join(app.config["UPLOAD_FOLDER"], f"doc_{doc_fn}")
    selfie.save(selfie_path)
    document.save(doc_path)

    try:
        emb1 = get_embedding(selfie_path)
    except Exception as e:
        return jsonify({"error": f"Selfie error: {str(e)}"}), 400

    try:
        emb2 = get_embedding(doc_path)
    except Exception as e:
        return jsonify({"error": f"Document error: {str(e)}"}), 400

    cos = cosine_similarity(emb1, emb2)  # -1 .. 1
    # Map to percent: (-1..1) -> (0..100)
    percent = (cos + 1.0) / 2.0 * 100.0

    match = cos >= threshold

    response = {
        "success": True,
        "match": bool(match),
        "threshold": threshold,
        "similarities": {
            "cosine": cos,
            "percent": percent
        },
        "details": {
            "selfie": selfie_fn,
            "document": doc_fn
        }
    }
    return jsonify(response)


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)

import os
import io
import zipfile
import shutil
import uuid
from flask import Flask, request, render_template_string, jsonify, send_file, abort
import numpy as np
import faiss
import torch
import open_clip
from PIL import Image

# -------------------- Flask setup --------------------

app = Flask(__name__)

BASE_UPLOAD_DIR = "uploads"
os.makedirs(BASE_UPLOAD_DIR, exist_ok=True)

# Clean old uploads on start (optional)
if os.path.exists(BASE_UPLOAD_DIR):
    shutil.rmtree(BASE_UPLOAD_DIR)
os.makedirs(BASE_UPLOAD_DIR, exist_ok=True)

# -------------------- Model setup (CLIP via open_clip) --------------------

device = "cuda" if torch.cuda.is_available() else "cpu"

# Same style as your notebook: ViT-B-32, laion2b_s34b_b79k
model, preprocess, _  = open_clip.create_model_and_transforms(
    'ViT-B-32',
    pretrained='laion2b_s34b_b79k'
)

tokenizer = open_clip.get_tokenizer('ViT-B-32')

model = model.to(device)
model.eval()

# -------------------- Session storage --------------------
# sessions[session_id] = {
#   "zip_label": <zip base name>,
#   "files": [ {"abs_path", "rel_path", "kind"}, ... ],
#   "embeddings": np.ndarray [N, d],
#   "index": faiss.IndexFlatIP(d)
# }

sessions = {}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp","avif"}
TEXT_EXTS = {".txt", ".log", ".md", ".json", ".csv",".pptx",".ppt",".csv"}

# -------------------- Embedding helpers --------------------


def embed_text(text: str) -> np.ndarray:
    if not text.strip():
        text = "empty file"
    with torch.no_grad():
        tokens = tokenizer([text]).to(device)
        text_feat = model.encode_text(tokens)
        text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)
    return text_feat.cpu().numpy().astype("float32")  # (1, d)


def embed_image(image_path: str) -> np.ndarray:
    image = Image.open(image_path).convert("RGB")
    image_input = preprocess(image).unsqueeze(0).to(device)
    with torch.no_grad():
        image_feat = model.encode_image(image_input)
        image_feat = image_feat / image_feat.norm(dim=-1, keepdim=True)
    return image_feat.cpu().numpy().astype("float32")  # (1, d)


def get_file_kind(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext in IMAGE_EXTS:
        return "image"
    if ext in TEXT_EXTS:
        return "text"
    return "other"


def read_text_snippet(path: str, max_chars: int = 400) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read(max_chars)
        return content
    except Exception:
        return ""



def process_zip(zip_file_storage) -> str:
    """
    Save the uploaded zip, extract it, walk files, build CLIP embeddings,
    create FAISS index and store everything in `sessions`.
    Returns session_id.
    """
    session_id = str(uuid.uuid4())

    session_dir = os.path.join(BASE_UPLOAD_DIR, session_id)
    os.makedirs(session_dir, exist_ok=True)

    # save zip
    zip_filename = zip_file_storage.filename
    zip_label = os.path.splitext(os.path.basename(zip_filename))[0]  # e.g. "college photos"
    zip_path = os.path.join(session_dir, zip_filename)
    zip_file_storage.save(zip_path)

    # extract
    extract_root = os.path.join(session_dir, "extracted")
    os.makedirs(extract_root, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(extract_root)

    file_records = []
    embed_list = []

    # Walk all files in extracted tree
    for root, dirs, files in os.walk(extract_root):
        for name in files:
            abs_path = os.path.join(root, name)
            # relative path from extract_root
            rel_path = os.path.relpath(abs_path, extract_root)
            rel_path = rel_path.replace("\\", "/")

            kind = get_file_kind(abs_path)

            # Create embedding depending on type
            if kind == "image":
                emb = embed_image(abs_path)
            elif kind == "text":
                text_content = read_text_snippet(abs_path, max_chars=2000)
                emb = embed_text(text_content)
            else:
                # fallback: use filename as text
                emb = embed_text(name)

            file_records.append({
                "abs_path": abs_path,
                "rel_path": rel_path,
                "kind": kind
            })
            embed_list.append(emb)

    if not embed_list:
        # no files found
        sessions[session_id] = {
            "zip_label": zip_label,
            "files": [],
            "embeddings": None,
            "index": None
        }
        return session_id

    embeddings = np.vstack(embed_list)  # (N, d)
    d = embeddings.shape[1]
    index = faiss.IndexFlatIP(d)  # cosine similarity with normalized vectors
    index.add(embeddings)

    sessions[session_id] = {
        "zip_label": zip_label,
        "files": file_records,
        "embeddings": embeddings,
        "index": index
    }

    return session_id


# -------------------- Routes --------------------


@app.route("/", methods=["GET"])
def home():
    # HTML + CSS + JS all inline
    return render_template_string("""
<!DOCTYPE html>
<html>
<head>
    <title>Semantic ZIP Search (CLIP + FAISS)</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 40px; background: #f5f5f5; }
        .container { max-width: 900px; margin: auto; background: #fff; padding: 25px; border-radius: 8px;
                     box-shadow: 0 2px 8px rgba(0,0,0,0.1); }
        h1 { margin-top: 0; }
        input[type="file"], input[type="text"], button { width: 100%; padding: 10px; margin: 8px 0; box-sizing: border-box; }
        button { background: #007bff; border: none; color: white; border-radius: 4px; cursor: pointer; font-weight: bold; }
        button:hover { background: #0056b3; }
        #searchArea { margin-top: 20px; }
        .result-item { border: 1px solid #ddd; border-radius: 6px; padding: 10px; margin-top: 10px; background: #fafafa;
                       display: flex; gap: 10px; cursor: pointer; align-items: flex-start; }
        .result-info { flex: 1; }
        .result-path { font-size: 14px; font-weight: bold; margin-bottom: 4px; word-break: break-all; }
        .result-snippet { font-size: 13px; white-space: pre-wrap; max-height: 80px; overflow: hidden; }
        .preview-img {
  max-width: auto;      /* Fit to screen width */
  max-height: 40vh;     /* Fit to screen height */
  width: auto;
  height: auto;
  object-fit: contain;  /* Show full image without cropping */
  display: block;
  margin: auto;         /* Center the image */
}

        .tag { display: inline-block; padding: 2px 6px; font-size: 11px; background: #eee; border-radius: 4px; margin-bottom: 4px; }

        /* modal */
        .modal { display:none; position:fixed; inset:0; background:rgba(0,0,0,0.7);
                 justify-content:center; align-items:center; z-index: 1000; }
        .modal-inner { background:#fff; max-width:90%; max-height:90%; padding:15px; border-radius:8px;
                       box-shadow:0 4px 20px rgba(0,0,0,0.3); position:relative; }
        .modal-close { position:absolute; top:8px; right:10px; cursor:pointer; font-size:18px; }
        .modal-img {
  max-width: 90vw;
  max-height: 50vh;
  width: auto;
  margin : 50px
  height: auto;
  object-fit: contain;
  display: block;
  margin: auto;
}

        .modal-title { font-size: 14px; margin-bottom: 10px; word-break: break-all; }
    </style>
</head>
<body>
<div class="container">
    <h1>Semantic Search in Zipped Folder</h1>
    <p>Upload a <b>.zip</b> (e.g., <code>college photos.zip</code>) containing images & text/log files.<br> Then type a description, and I’ll find the 5 most similar items using CLIP + FAISS.</p>

    <form id="uploadForm" enctype="multipart/form-data">
        <input type="file" id="zipfile" name="zipfile" accept=".zip" required>
        <button type="submit">Upload ZIP & Build Index</button>
    </form>

    <div id="uploadStatus"></div>

    <div id="searchArea" style="display:none;">
        <input type="text" id="query" placeholder="Describe what you're looking for (e.g. 'two people near beach at sunset')">
        <button type="button" onclick="doSearch()">Search</button>
    </div>

    <div id="results"></div>
</div>

<!-- Modal popup -->
<div class="modal" id="modal">
    <div class="modal-inner">
        <div class="modal-close" onclick="closeModal()">✕</div>
        <div class="modal-title" id="modalTitle"></div>
        <img id="modalImg" class="modal-img" />
    </div>
</div>

<script>
let sessionId = null;

const uploadForm = document.getElementById("uploadForm");
const uploadStatus = document.getElementById("uploadStatus");
const searchArea = document.getElementById("searchArea");
const resultsDiv = document.getElementById("results");

uploadForm.onsubmit = async (e) => {
    e.preventDefault();
    const fileInput = document.getElementById("zipfile");
    if (!fileInput.files.length) return;

    uploadStatus.innerText = "Uploading and building embeddings (this may take a bit)...";
    resultsDiv.innerHTML = "";

    const formData = new FormData();
    formData.append("zipfile", fileInput.files[0]);

    try {
        const res = await fetch("/upload", {
            method: "POST",
            body: formData
        });
        const data = await res.json();
        if (data.error) {
            uploadStatus.innerText = "Error: " + data.error;
            return;
        }
        sessionId = data.session_id;
        uploadStatus.innerText = "Upload complete! ZIP label: " + data.zip_label +
            ". Now enter a query below.";
        searchArea.style.display = "block";
    } catch (err) {
        console.error(err);
        uploadStatus.innerText = "Upload failed.";
    }
};

async function doSearch() {
    const q = document.getElementById("query").value.trim();
    if (!q || !sessionId) return;

    resultsDiv.innerHTML = "Searching...";
    const res = await fetch("/search", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({ query: q, session_id: sessionId })
    });
    const data = await res.json();
    if (data.error) {
        resultsDiv.innerHTML = "Error: " + data.error;
        return;
    }

    if (!data.results.length) {
        resultsDiv.innerHTML = "<p>No matches found.</p>";
        return;
    }

    resultsDiv.innerHTML = "";
    data.results.forEach(item => {
        const div = document.createElement("div");
        div.className = "result-item";

        div.onclick = () => openModal(item);

        let previewHtml = "";
        if (item.kind === "image") {
            previewHtml = `<img
  class="preview-img"
  src="/file?session_id=${encodeURIComponent(sessionId)}&idx=${item.idx}&thumb=1"
  alt="Preview"
/>`;
        } else if (item.kind === "text") {
            previewHtml = `<div class="result-snippet">${item.snippet || ''}</div>`;
        } else {
            previewHtml = `<div class="result-snippet">(No preview available)</div>`;
        }

        div.innerHTML = `
            <div width=10px>${previewHtml}</div>
            <div class="result-info">
                <div class="tag">${item.kind.toUpperCase()}</div>
                <div class="result-path">${item.path}</div>
            </div>
        `;
        resultsDiv.appendChild(div);
    });
}

function openModal(item) {
    const modal = document.getElementById("modal");
    const img = document.getElementById("modalImg");
    const title = document.getElementById("modalTitle");

    title.innerText = item.path;
    img.src = "/file?session_id=" + encodeURIComponent(sessionId) + "&idx=" + item.idx;
    modal.style.display = "flex";
}

function closeModal() {
    const modal = document.getElementById("modal");
    const img = document.getElementById("modalImg");
    img.src = "";
    modal.style.display = "none";
}

// Close on background click
document.getElementById("modal").addEventListener("click", (e) => {
    if (e.target.id === "modal") closeModal();
});
</script>
</body>
</html>
""")


@app.route("/upload", methods=["POST"])
def upload():
    if "zipfile" not in request.files:
        return jsonify({"error": "No file part"}), 400

    f = request.files["zipfile"]
    if f.filename == "":
        return jsonify({"error": "No selected file"}), 400

    if not f.filename.lower().endswith(".zip"):
        return jsonify({"error": "Please upload a .zip file"}), 400

    session_id = process_zip(f)
    zip_label = sessions[session_id]["zip_label"]
    return jsonify({"session_id": session_id, "zip_label": zip_label})


@app.route("/search", methods=["POST"])
def search():
    data = request.get_json(force=True)
    query = data.get("query", "").strip()
    session_id = data.get("session_id")

    if not query or not session_id:
        return jsonify({"error": "Missing query or session_id"}), 400

    session = sessions.get(session_id)
    if not session:
        return jsonify({"error": "Invalid session_id"}), 400

    files = session["files"]
    index = session["index"]
    zip_label = session["zip_label"]

    if not files or index is None:
        return jsonify({"results": []})

    # Embed query using CLIP text encoder
    q_emb = embed_text(query)  # (1, d)
    k = min(5, len(files))
    distances, indices = index.search(q_emb, k)

    results = []
    for rank, idx in enumerate(indices[0]):
        if idx < 0 or idx >= len(files):
            continue
        f = files[idx]
        display_path = f"{zip_label}/{f['rel_path']}"
        snippet = ""
        if f["kind"] == "text":
            snippet = read_text_snippet(f["abs_path"], max_chars=400)
        results.append({
            "idx": int(idx),
            "path": display_path,
            "kind": f["kind"],
            "snippet": snippet
        })

    return jsonify({"results": results})


@app.route("/file")
def serve_file():
    session_id = request.args.get("session_id")
    idx_str = request.args.get("idx")
    thumb = request.args.get("thumb")

    if not session_id or idx_str is None:
        abort(400)

    session = sessions.get(session_id)
    if not session:
        abort(404)

    try:
        idx = int(idx_str)
    except ValueError:
        abort(400)

    files = session["files"]
    if idx < 0 or idx >= len(files):
        abort(404)

    f = files[idx]
    path = f["abs_path"]
    kind = f["kind"]

    if kind == "image":
        if thumb:
            # serve thumbnail
            try:
                img = Image.open(path).convert("RGB")
                img.thumbnail((256, 256))
                buf = io.BytesIO()
                img.save(buf, format="JPEG")
                buf.seek(0)
                return send_file(buf, mimetype="image/jpeg")
            except Exception:
                abort(500)
        else:
            # full image
            return send_file(path)

    elif kind == "text":
        # Show full text nicely formatted
        content = read_text_snippet(path, max_chars=8000)
        html = f"<html><body><pre>{content}</pre></body></html>"
        return html

    else:
        # Unknown/other: offer download
        return send_file(path, as_attachment=True)


if __name__ == "__main__":
    app.run(debug=True)
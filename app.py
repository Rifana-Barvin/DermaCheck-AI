import numpy as np
import cv2
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from huggingface_hub import hf_hub_download

# ================= SETTINGS (edit here) =================
BIN_REPO, BIN_FILE = "RifanaBarvin/DermaCheck-Binary-Classifier", "model (1).h5"
EFF_REPO = "adeIaide/skin-lesion-7class-efficientnet"
RES_REPO, RES_FILE = "miloszkrawczyk/skin-lesion-classifier", "resnet.pth"

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
FULL = {"akiec": "Actinic keratosis", "bcc": "Basal cell carcinoma",
        "bkl": "Benign keratosis-like lesion", "df": "Dermatofibroma",
        "mel": "Melanoma", "nv": "Melanocytic nevus", "vasc": "Vascular lesion"}
MALIGNANT = ["akiec", "bcc", "mel"]
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
BIN_THRESHOLD = 0.30   # P(cancer) needed to go to stage 2 (provisional)
MAL_SOON = 0.20        # malignant score for "Soon" (provisional)
MAL_URGENT = 0.50      # malignant score for "Urgent" (provisional)
# ========================================================

st.set_page_config(page_title="DermaCheck AI", page_icon="🩺", layout="wide")


@st.cache_resource(show_spinner="Loading binary model...")
def load_binary():
    import tensorflow as tf
    path = hf_hub_download(BIN_REPO, BIN_FILE)
    return tf.keras.models.load_model(path, compile=False)


@st.cache_resource(show_spinner="Loading EfficientNet model...")
def load_effnet():
    import json
    import torch.nn as nn
    from torchvision import models
    from safetensors.torch import load_file

    class Net(nn.Module):
        def __init__(self, n, drop):
            super().__init__()
            b = models.efficientnet_b0(weights=None)
            dim = b.classifier[1].in_features
            self.encoder = nn.Sequential(b.features, b.avgpool, nn.Flatten(1))
            self.dropout = nn.Dropout(drop)
            self.classifier = nn.Linear(dim, n)

        def forward(self, x):
            return self.classifier(self.dropout(self.encoder(x)))

    cfg = json.load(open(hf_hub_download(EFF_REPO, "config.json")))
    net = Net(cfg["num_classes"], cfg["dropout"])
    net.load_state_dict(load_file(hf_hub_download(EFF_REPO, "model.safetensors")))
    return net.eval(), cfg


@st.cache_resource(show_spinner="Loading ResNet model...")
def load_resnet():
    import torch
    import torch.nn as nn
    from torchvision.models import resnet18
    m = resnet18()
    m.fc = nn.Linear(m.fc.in_features, 7)
    m.load_state_dict(torch.load(hf_hub_download(RES_REPO, RES_FILE), map_location="cpu"))
    return m.eval()


def torch_probs(model, img, size, mean, std):
    import torch
    from torchvision import transforms as T
    tf = T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(mean, std)])
    with torch.inference_mode():
        return torch.softmax(model(tf(img).unsqueeze(0)), dim=1)[0].numpy()


def analyse(img, bin_thr, force_stage2):
    # Stage 1: binary model (0 = cancerous, 1 = non-cancerous)
    x = np.asarray(img.resize((224, 224)), dtype="float32") / 255.0
    p_non = float(load_binary().predict(x[None], verbose=0)[0][0])
    res = {"p_cancer": 1.0 - p_non, "stage2": False}
    if res["p_cancer"] < bin_thr and not force_stage2:
        return res
    # Stage 2: two 7-class models, mapped to CLASSES by name
    eff, cfg = load_effnet()
    pe = torch_probs(eff, img, cfg["image_size"],
                     cfg["normalization"]["mean"], cfg["normalization"]["std"])
    pe = np.array([pe[cfg["class_names"].index(c.upper())] for c in CLASSES])
    pr = torch_probs(load_resnet(), img, 224, MEAN, STD)
    ens = (pe + pr) / 2
    res.update(stage2=True, eff=pe, res=pr, ens=ens,
               mal=float(sum(ens[CLASSES.index(c)] for c in MALIGNANT)))
    return res


def triage(r):
    if not r["stage2"]:
        return ("ROUTINE", "info",
                "No cancer was flagged by the first-stage AI. This is NOT a clearance. "
                "A doctor should confirm, and any changing or worrying spot needs a dermatologist.")
    if r["mal"] >= MAL_URGENT:
        return ("URGENT", "error",
                "The AI sees a high chance of a malignant class. "
                "See a dermatologist as soon as possible.")
    if r["mal"] >= MAL_SOON:
        return ("SOON", "warning",
                "Possible malignant or precancerous lesion. Book a dermatologist review soon.")
    return ("INCONCLUSIVE", "warning",
            "The first model flagged cancer but the 7-class models point to a benign class. "
            "Doctor review is needed.")


@st.cache_resource
def load_face_detector():
    return cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def check_image(img):
    """Cheap rule-based gate. Returns (problems that block, warnings)."""
    problems, warnings = [], []
    w, h = img.size
    if min(w, h) < 200:
        problems.append(f"The image is too small ({w}x{h}). Use at least 200 pixels on each side.")

    gray = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2GRAY)
    scale = 512 / max(gray.shape)
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    brightness, contrast = float(gray.mean()), float(gray.std())
    if brightness < 40:
        problems.append("The image is too dark. Retake it in good, even light.")
    elif brightness > 220:
        problems.append("The image is too bright or washed out. Avoid flash glare.")
    if contrast < 12:
        problems.append("The image has almost no detail. Move closer to the lesion.")

    if cv2.Laplacian(gray, cv2.CV_64F).var() < 60:
        warnings.append("The image looks blurry. Hold the camera steady and focus on the lesion.")

    faces = load_face_detector().detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
    if len(faces) > 0:
        problems.append("A face was detected. Please upload a close-up of the skin lesion only, "
                        "not a portrait.")
    return problems, warnings


# ---------------- UI ----------------
st.title("🩺 DermaCheck AI")
st.caption("AI skin-lesion screening support. Not a diagnosis. A doctor must confirm any result.")

with st.sidebar:
    st.header("Settings")
    bin_thr = st.slider("Binary threshold (P(cancer))", 0.05, 0.9, BIN_THRESHOLD, 0.05)
    force2 = st.checkbox("Always run the 7-class models", value=False)
    st.info("Educational prototype. Models were trained on dermoscopy images. "
            "Accuracy on phone photos is unknown.")

tab_up, tab_cam = st.tabs(["Upload image", "Use camera"])
with tab_up:
    f1 = st.file_uploader("Skin image", type=["jpg", "jpeg", "png"])
with tab_cam:
    f2 = st.camera_input("Take a photo")
file = f1 or f2

if file:
    img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    key = f"{file.name}-{file.size}"
    if st.session_state.get("key") != key:       # new image: drop the old result
        st.session_state["key"] = key
        st.session_state.pop("result", None)

    c1, c2 = st.columns([1, 2])
    c1.image(img, caption="Your image", use_container_width=True)

    problems, warnings = check_image(img)
    for msg in warnings:
        c2.warning(msg)
    for msg in problems:
        c2.error(msg)
    confirmed = c2.checkbox("This is a close-up photo of one skin lesion")
    if c2.button("Analyse", type="primary", disabled=bool(problems) or not confirmed):
        with st.spinner("Analysing... the first run loads the models and takes longer"):
            st.session_state["result"] = analyse(img, bin_thr, force2)

    r = st.session_state.get("result")
    if r:
        with c2:
            label, kind, msg = triage(r)
            getattr(st, kind)(f"**{label}**: {msg}")
            st.metric("Binary model: cancer probability", f"{r['p_cancer']:.0%}")
            if r["stage2"]:
                st.metric("Malignant-group score (akiec + bcc + mel)", f"{r['mal']:.0%}")
                df = pd.DataFrame({"Probability": [float(p) for p in r["ens"]]},
                                  index=[FULL[c] for c in CLASSES])
                st.bar_chart(df)
                top = CLASSES[int(r["ens"].argmax())]
                st.write(f"Top class: **{FULL[top]}** ({r['ens'].max():.0%})")
                st.write(f"EfficientNet says **{FULL[CLASSES[int(r['eff'].argmax())]]}**, "
                         f"ResNet18 says **{FULL[CLASSES[int(r['res'].argmax())]]}**.")
else:
    st.write("Upload or capture a skin image to begin.")

"""
DermaCheck AI  -  multi-model skin screening app
=================================================
Streamlit front end + several Hugging Face image-classification models.

Pipeline
  1. Image quality check (blur / brightness)
  2. Skin gate (CLIP zero-shot) - rejects photos that are not skin
  3. Lesion ensemble  - 7-class HAM10000 models, probabilities averaged
  4. Skin-disease model (31 classes) - broader rash / disease coverage
  5. Skin-type model (oily / dry / normal)
  6. Test-time augmentation (original + mirrored + flipped views)

Run:  streamlit run app.py

This is a screening aid, NOT a medical diagnosis.
"""

import datetime as dt
import io
import urllib.parse

import numpy as np
import plotly.graph_objects as go
import streamlit as st
import torch
from PIL import Image, ImageOps
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    CLIPModel,
    CLIPProcessor,
)

# --------------------------------------------------------------------------- #
# 1. Configuration  (edit model IDs here - the app skips any that fail to load)
# --------------------------------------------------------------------------- #
LESION_MODELS = {
    # Models trained on HAM10000 (7 lesion classes). Their outputs are averaged.
    "ViT Skin Cancer Classifier": "Anwarkh1/Skin_Cancer-Image_Classification",
    # Add more HAM10000 models here to strengthen the ensemble, e.g.
    # "ViT HAM10000 (sharpened)": "ahishamm/vit-base-HAM-10000-sharpened-patch-32",
}
DISEASE_MODEL = ("DINOv2 Skin Disease (31 classes)", "Jayanth2002/dinov2-base-finetuned-SkinDisease")
SKINTYPE_MODEL = ("Skin Type (oily / dry / normal)", "dima806/skin_types_image_detection")
GATE_MODEL = "openai/clip-vit-base-patch32"

LESION_INFO = {
    "mel": ("Melanoma", "High", "A serious form of skin cancer. Needs prompt specialist review."),
    "bcc": ("Basal cell carcinoma", "High", "The most common skin cancer. Usually slow growing and treatable when found early."),
    "akiec": ("Actinic keratosis / Bowen's disease", "Moderate", "Sun-damage patch that can turn cancerous if left untreated."),
    "bkl": ("Benign keratosis-like lesion", "Low", "Usually harmless (for example a seborrheic keratosis)."),
    "nv": ("Melanocytic nevus (mole)", "Low", "A common mole. Watch for changes in size, shape or colour."),
    "df": ("Dermatofibroma", "Low", "A harmless firm skin nodule."),
    "vasc": ("Vascular lesion", "Low", "Usually harmless blood-vessel growth such as an angioma."),
}
MALIGNANT = {"mel", "bcc", "akiec"}

SEVERITY_STYLE = {
    "High": ("#B3261E", "Needs attention soon", "Book a dermatologist visit within the next few days."),
    "Elevated": ("#B45309", "Worth a check-up", "Arrange a dermatologist review in the coming weeks."),
    "Low": ("#1B7F5C", "Low concern", "No urgent signs found. Keep monitoring the area."),
}

DISCLAIMER = (
    "DermaCheck AI is an educational screening aid. It does not diagnose, treat or replace "
    "a qualified dermatologist. If a spot is changing, bleeding, painful or worrying you, see a doctor."
)


def canon(label: str) -> str:
    """Map any HAM10000-style label to a short class code."""
    l = label.lower().replace("_", " ").replace("-", " ")
    if "melanoma" in l:
        return "mel"
    if "basal" in l or l.strip() == "bcc":
        return "bcc"
    if "actinic" in l or "akiec" in l or "bowen" in l:
        return "akiec"
    if "benign" in l or "bkl" in l or "keratosis" in l:
        return "bkl"
    if "nevi" in l or "nevus" in l or "melanocytic" in l or l.strip() == "nv":
        return "nv"
    if "dermatofibroma" in l or l.strip() == "df":
        return "df"
    if "vascular" in l or "vasc" in l:
        return "vasc"
    return l.strip()


# --------------------------------------------------------------------------- #
# 2. Page + styling
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="DermaCheck AI", page_icon="🩺", layout="wide")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Manrope:wght@400;500;600;700&display=swap');

:root{
  --ink:#0E3B43; --teal:#14746F; --mint:#DDF1EA; --sand:#F6F3EC; --line:rgba(127,127,127,.22);
}
html, body, [class*="css"], .stMarkdown, button, input, textarea { font-family:'Manrope',sans-serif; }
.block-container{ padding-top:1.6rem; max-width:1180px; }
#MainMenu, footer{ visibility:hidden; }

h1,h2,h3,.dc-display{ font-family:'Fraunces',serif !important; letter-spacing:-.01em; }

/* Hero */
.dc-hero{
  background:linear-gradient(120deg,#0E3B43 0%,#14746F 100%);
  color:#fff; border-radius:22px; padding:34px 38px; margin-bottom:22px;
  display:flex; justify-content:space-between; align-items:center; gap:24px; flex-wrap:wrap;
}
.dc-hero h1{ color:#fff; font-size:2.35rem; margin:0 0 6px 0; line-height:1.1; }
.dc-hero p{ margin:0; max-width:560px; opacity:.92; font-size:1.02rem; line-height:1.55; }
.dc-steps{ display:flex; gap:10px; flex-wrap:wrap; }
.dc-step{ background:rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.25);
  padding:8px 14px; border-radius:999px; font-size:.85rem; font-weight:600; }

/* Cards */
.dc-card{ border:1px solid var(--line); border-radius:18px; padding:20px 22px;
  background:rgba(127,127,127,.06); margin-bottom:14px; }
.dc-card h4{ margin:0 0 8px 0; font-family:'Fraunces',serif; font-size:1.1rem; }
.dc-muted{ opacity:.72; font-size:.92rem; line-height:1.55; }

/* Severity banner */
.dc-banner{ border-radius:18px; padding:22px 26px; color:#fff; margin-bottom:16px; }
.dc-banner .t{ font-family:'Fraunces',serif; font-size:1.55rem; font-weight:700; margin:0; }
.dc-banner .s{ margin:6px 0 0 0; opacity:.95; }

/* Metrics */
.dc-metrics{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:12px; margin-bottom:16px; }
.dc-metric{ border:1px solid var(--line); border-radius:16px; padding:14px 16px; background:rgba(127,127,127,.06); }
.dc-metric .k{ font-size:.8rem; opacity:.7; font-weight:600; }
.dc-metric .v{ font-family:'Fraunces',serif; font-size:1.45rem; font-weight:700; margin-top:2px; }

/* Pills */
.dc-pill{ display:inline-block; padding:4px 12px; border-radius:999px; font-size:.8rem; font-weight:700; margin-right:6px; }
.dc-ok{ background:#DDF1EA; color:#0B5B43; } .dc-warn{ background:#FDEBD0; color:#8A4B08; } .dc-bad{ background:#F9DEDC; color:#8C1D18; }

/* Streamlit widgets */
.stButton>button, .stDownloadButton>button{
  border-radius:12px; font-weight:700; padding:.65rem 1.2rem; border:1px solid var(--teal); }
.stButton>button[kind="primary"]{ background:var(--teal); color:#fff; }
.stButton>button[kind="primary"]:hover{ background:var(--ink); border-color:var(--ink); }
.stTabs [data-baseweb="tab"]{ font-weight:700; }
[data-testid="stFileUploaderDropzone"]{ border:2px dashed var(--teal); border-radius:18px; padding:26px; }
button:focus-visible, [tabindex]:focus-visible{ outline:3px solid #F2B705 !important; outline-offset:2px; }
@media (max-width:640px){ .dc-hero{ padding:24px 20px; } .dc-hero h1{ font-size:1.8rem; } }
</style>
""",
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# 3. Model loading and inference
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def load_classifier(model_id: str):
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForImageClassification.from_pretrained(model_id).eval()
    return processor, model


@st.cache_resource(show_spinner=False)
def load_gate():
    return CLIPProcessor.from_pretrained(GATE_MODEL), CLIPModel.from_pretrained(GATE_MODEL).eval()


def make_views(img: Image.Image, tta: bool):
    views = [img]
    if tta:
        views += [ImageOps.mirror(img), ImageOps.flip(img)]
    return views


@torch.inference_mode()
def classify(model_id: str, img: Image.Image, tta: bool) -> dict:
    """Return {label: probability} averaged over the augmented views."""
    processor, model = load_classifier(model_id)
    inputs = processor(images=make_views(img, tta), return_tensors="pt")
    probs = model(**inputs).logits.softmax(-1).mean(0)
    return {model.config.id2label[i]: float(p) for i, p in enumerate(probs)}


@torch.inference_mode()
def skin_score(img: Image.Image) -> float:
    """Zero-shot check: probability that the photo shows human skin."""
    processor, model = load_gate()
    prompts = [
        "a close-up photo of human skin",
        "a photo of a skin lesion, mole or rash on the body",
        "a photo of an object, animal, landscape or room",
        "a photo of a person's face or a cartoon",
    ]
    inputs = processor(text=prompts, images=img, return_tensors="pt", padding=True)
    p = model(**inputs).logits_per_image.softmax(-1)[0]
    return float(p[0] + p[1])


def image_quality(img: Image.Image) -> dict:
    gray = np.asarray(ImageOps.grayscale(img.resize((320, 320))), dtype=np.float32)
    lap = (
        -4 * gray
        + np.roll(gray, 1, 0) + np.roll(gray, -1, 0)
        + np.roll(gray, 1, 1) + np.roll(gray, -1, 1)
    )
    sharp = float(lap.var())
    bright = float(gray.mean())
    issues = []
    if sharp < 40:
        issues.append("The photo looks blurry. Hold the camera steady and tap to focus.")
    if bright < 55:
        issues.append("The photo is too dark. Move to bright, even light.")
    if bright > 215:
        issues.append("The photo is overexposed. Avoid direct flash or glare.")
    return {"sharpness": sharp, "brightness": bright, "issues": issues}


def top_k(d: dict, k: int = 5):
    return sorted(d.items(), key=lambda x: x[1], reverse=True)[:k]


def pretty(label: str) -> str:
    return label.replace("_", " ").replace("-", " ").strip().capitalize()


# --------------------------------------------------------------------------- #
# 4. Analysis pipeline
# --------------------------------------------------------------------------- #
def run_analysis(img: Image.Image, tta: bool, use_gate: bool, gate_min: float,
                 use_disease: bool, use_skintype: bool):
    result = {"time": dt.datetime.now().strftime("%d %b %Y, %H:%M"), "errors": [], "per_model": {}}

    with st.status("Analysing your photo...", expanded=True) as status:
        st.write("Checking photo quality")
        result["quality"] = image_quality(img)

        if use_gate:
            st.write("Confirming the photo shows skin")
            try:
                result["skin_score"] = skin_score(img)
            except Exception as e:  # noqa: BLE001
                result["skin_score"] = None
                result["errors"].append(f"Skin check unavailable: {e}")
            if result["skin_score"] is not None and result["skin_score"] < gate_min:
                result["rejected"] = True
                status.update(label="This does not look like skin", state="error")
                return result

        # Lesion ensemble ---------------------------------------------------- #
        ensemble, used = {}, []
        for name, mid in LESION_MODELS.items():
            st.write(f"Running {name}")
            try:
                raw = classify(mid, img, tta)
                per = {}
                for lab, p in raw.items():
                    c = canon(lab)
                    per[c] = per.get(c, 0.0) + p
                result["per_model"][name] = per
                for c, p in per.items():
                    ensemble[c] = ensemble.get(c, 0.0) + p
                used.append(name)
            except Exception as e:  # noqa: BLE001
                result["errors"].append(f"{name} could not load: {e}")
        if used:
            total = sum(ensemble.values()) or 1.0
            result["lesion"] = {c: p / total for c, p in ensemble.items()}
            result["lesion_models_used"] = used

        # Broader disease model --------------------------------------------- #
        if use_disease:
            st.write(f"Running {DISEASE_MODEL[0]}")
            try:
                result["disease"] = classify(DISEASE_MODEL[1], img, tta)
            except Exception as e:  # noqa: BLE001
                result["errors"].append(f"{DISEASE_MODEL[0]} could not load: {e}")

        # Skin type ---------------------------------------------------------- #
        if use_skintype:
            st.write(f"Running {SKINTYPE_MODEL[0]}")
            try:
                result["skintype"] = classify(SKINTYPE_MODEL[1], img, tta)
            except Exception as e:  # noqa: BLE001
                result["errors"].append(f"{SKINTYPE_MODEL[0]} could not load: {e}")

        status.update(label="Analysis complete", state="complete", expanded=False)

    # Final verdict ----------------------------------------------------------- #
    if "lesion" in result:
        lesion = result["lesion"]
        code, conf = max(lesion.items(), key=lambda x: x[1])
        mal = sum(lesion.get(c, 0.0) for c in MALIGNANT)
        result.update(top_code=code, top_conf=conf, malignant_prob=mal)
        if code in MALIGNANT and conf >= 0.4 or mal >= 0.5:
            sev = "High"
        elif mal >= 0.25 or code == "akiec":
            sev = "Elevated"
        else:
            sev = "Low"
        # Disagreement between lesion models also raises the flag.
        if len(result.get("lesion_models_used", [])) > 1:
            tops = {max(v.items(), key=lambda x: x[1])[0] for v in result["per_model"].values()}
            result["models_agree"] = len(tops) == 1
            if not result["models_agree"] and sev == "Low":
                sev = "Elevated"
        result["severity"] = sev
    return result


def build_report(r: dict) -> str:
    lines = ["DERMACHECK AI - SCREENING REPORT", f"Generated: {r['time']}", ""]
    if "top_code" in r:
        name, _, desc = LESION_INFO.get(r["top_code"], (r["top_code"], "", ""))
        lines += [
            f"Most likely lesion type : {name}",
            f"Confidence              : {r['top_conf']*100:.1f}%",
            f"Malignant-class total   : {r['malignant_prob']*100:.1f}%",
            f"Concern level           : {r['severity']}",
            f"About                   : {desc}",
            "",
        ]
    if "disease" in r:
        lines.append("Broader skin-condition model (top 3):")
        lines += [f"  - {pretty(k)}: {v*100:.1f}%" for k, v in top_k(r["disease"], 3)]
        lines.append("")
    if "skintype" in r:
        k, v = top_k(r["skintype"], 1)[0]
        lines += [f"Skin type estimate: {pretty(k)} ({v*100:.1f}%)", ""]
    lines += ["DISCLAIMER", DISCLAIMER]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# 5. Charts
# --------------------------------------------------------------------------- #
def bar_chart(items, title, colors=None, height=300):
    items = list(reversed(items))
    fig = go.Figure(
        go.Bar(
            x=[v * 100 for _, v in items],
            y=[k for k, _ in items],
            orientation="h",
            marker_color=colors or ["#14746F"] * len(items),
            text=[f"{v*100:.1f}%" for _, v in items],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_layout(
        title=title, height=height, margin=dict(l=10, r=40, t=50, b=10),
        xaxis=dict(range=[0, 108], ticksuffix="%", showgrid=False),
        yaxis=dict(automargin=True),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Manrope"),
    )
    return fig


def gauge(value, color):
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number", value=value * 100, number={"suffix": "%"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": color},
                   "steps": [{"range": [0, 25], "color": "rgba(27,127,92,.20)"},
                             {"range": [25, 50], "color": "rgba(180,83,9,.20)"},
                             {"range": [50, 100], "color": "rgba(179,38,30,.20)"}]},
            title={"text": "Combined chance of a malignant class"},
        )
    )
    fig.update_layout(height=260, margin=dict(l=20, r=20, t=60, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", font=dict(family="Manrope"))
    return fig


# --------------------------------------------------------------------------- #
# 6. Sidebar
# --------------------------------------------------------------------------- #
if "history" not in st.session_state:
    st.session_state.history = []
if "result" not in st.session_state:
    st.session_state.result = None

with st.sidebar:
    st.markdown("### Settings")
    tta = st.toggle("Test-time augmentation", True,
                    help="Analyses mirrored and flipped copies and averages them. Slower, steadier.")
    use_gate = st.toggle("Reject non-skin photos", True)
    gate_min = st.slider("Skin-check strictness", 0.10, 0.90, 0.35, 0.05, disabled=not use_gate)
    use_disease = st.toggle("Broader skin-condition model", True)
    use_skintype = st.toggle("Skin-type estimate", True)

    st.markdown("### Photo tips")
    st.markdown(
        "- Use daylight, no flash\n- Fill the frame with the spot\n"
        "- Hold the camera 10–15 cm away\n- Keep the photo sharp and flat-on"
    )

    st.markdown("### Recent scans")
    if st.session_state.history:
        for h in reversed(st.session_state.history[-6:]):
            st.markdown(f"**{h['label']}** · {h['conf']:.0f}%  \n<span class='dc-muted'>{h['time']}</span>",
                        unsafe_allow_html=True)
        if st.button("Clear history"):
            st.session_state.history = []
            st.rerun()
    else:
        st.caption("Your scans in this session will appear here.")

    st.info(DISCLAIMER)


# --------------------------------------------------------------------------- #
# 7. Hero + input
# --------------------------------------------------------------------------- #
st.markdown(
    """
<div class="dc-hero">
  <div>
    <h1>DermaCheck AI</h1>
    <p>Upload a clear photo of a skin concern and get a screening result from several AI models,
       with plain-language guidance on what to do next.</p>
  </div>
  <div class="dc-steps">
    <span class="dc-step">1 · Add photo</span>
    <span class="dc-step">2 · Analyse</span>
    <span class="dc-step">3 · Review results</span>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

left, right = st.columns([1, 1.15], gap="large")

with left:
    st.markdown("#### Your photo")
    mode = st.radio("Photo source", ["Upload a file", "Use camera"], horizontal=True, label_visibility="collapsed")
    if mode == "Upload a file":
        src = st.file_uploader("Drag a skin photo here", type=["jpg", "jpeg", "png", "webp"])
    else:
        src = st.camera_input("Take a photo")

    image = None
    if src is not None:
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(src.getvalue()))).convert("RGB")
        st.image(image, use_container_width=True)
        go_btn = st.button("Analyse photo", type="primary", use_container_width=True)
        if go_btn:
            res = run_analysis(image, tta, use_gate, gate_min, use_disease, use_skintype)
            st.session_state.result = res
            if "top_code" in res:
                st.session_state.history.append({
                    "label": LESION_INFO.get(res["top_code"], (res["top_code"],))[0],
                    "conf": res["top_conf"] * 100, "time": res["time"],
                })
    else:
        st.markdown(
            "<div class='dc-card'><h4>No photo yet</h4><div class='dc-muted'>"
            "Add a photo to begin. Photos are processed in this session only and are not stored."
            "</div></div>", unsafe_allow_html=True)

# --------------------------------------------------------------------------- #
# 8. Results
# --------------------------------------------------------------------------- #
with right:
    st.markdown("#### Results")
    r = st.session_state.result

    if r is None:
        st.markdown(
            "<div class='dc-card'><h4>Results appear here</h4><div class='dc-muted'>"
            "You will see a concern level, a confidence breakdown for every model, and care advice."
            "</div></div>", unsafe_allow_html=True)

    elif r.get("rejected"):
        st.error(
            f"This photo does not look like skin (match {r['skin_score']*100:.0f}%). "
            "Retake it close up on the affected area, or lower the skin-check strictness in the sidebar."
        )

    else:
        for issue in r["quality"]["issues"]:
            st.warning(issue)
        for err in r["errors"]:
            st.caption(f"⚠️ {err}")

        if "top_code" in r:
            colour, headline, advice = SEVERITY_STYLE[r["severity"]]
            name, base_risk, desc = LESION_INFO.get(r["top_code"], (r["top_code"], "", ""))

            st.markdown(
                f"<div class='dc-banner' style='background:{colour}'>"
                f"<p class='t'>{headline}</p><p class='s'>{advice}</p></div>",
                unsafe_allow_html=True,
            )
            agree = ""
            if "models_agree" in r:
                agree = ("<span class='dc-pill dc-ok'>Models agree</span>" if r["models_agree"]
                         else "<span class='dc-pill dc-warn'>Models disagree</span>")
            st.markdown(
                f"<div class='dc-metrics'>"
                f"<div class='dc-metric'><div class='k'>Most likely</div><div class='v'>{name}</div></div>"
                f"<div class='dc-metric'><div class='k'>Confidence</div><div class='v'>{r['top_conf']*100:.1f}%</div></div>"
                f"<div class='dc-metric'><div class='k'>Models used</div><div class='v'>{len(r['lesion_models_used'])}</div></div>"
                f"</div>{agree}",
                unsafe_allow_html=True,
            )

            tab1, tab2, tab3, tab4 = st.tabs(["Diagnosis", "Confidence", "Model details", "Care advice"])

            with tab1:
                st.markdown(f"<div class='dc-card'><h4>{name}</h4><div class='dc-muted'>{desc}</div></div>",
                            unsafe_allow_html=True)
                if "disease" in r:
                    st.markdown("**Broader skin-condition model**")
                    for k, v in top_k(r["disease"], 3):
                        st.progress(min(v, 1.0), text=f"{pretty(k)} · {v*100:.1f}%")
                if "skintype" in r:
                    k, v = top_k(r["skintype"], 1)[0]
                    st.markdown(f"**Skin type estimate:** {pretty(k)} ({v*100:.0f}%)")

            with tab2:
                lesion_items = [(LESION_INFO.get(c, (c,))[0], p) for c, p in
                                sorted(r["lesion"].items(), key=lambda x: -x[1])]
                cols = ["#B3261E" if any(LESION_INFO.get(c, ("",))[0] == n and c in MALIGNANT
                                         for c in r["lesion"]) else "#14746F" for n, _ in lesion_items]
                st.plotly_chart(bar_chart(lesion_items, "Lesion type probabilities (ensemble)", cols, 340),
                                use_container_width=True)
                st.plotly_chart(gauge(r["malignant_prob"], colour), use_container_width=True)

            with tab3:
                for mname, per in r["per_model"].items():
                    c, p = max(per.items(), key=lambda x: x[1])
                    st.markdown(f"**{mname}** → {LESION_INFO.get(c, (c,))[0]} ({p*100:.1f}%)")
                    st.progress(min(p, 1.0))
                if "disease" in r:
                    st.plotly_chart(
                        bar_chart([(pretty(k), v) for k, v in top_k(r["disease"], 5)],
                                  DISEASE_MODEL[0], height=300),
                        use_container_width=True)
                q = r["quality"]
                st.caption(f"Photo sharpness {q['sharpness']:.0f} · brightness {q['brightness']:.0f}/255"
                           + (f" · skin match {r['skin_score']*100:.0f}%" if r.get("skin_score") is not None else "")
                           + (" · augmentation on" if tta else ""))

            with tab4:
                steps = {
                    "High": ["Book a dermatologist appointment as soon as you can.",
                             "Take dated photos so changes can be compared.",
                             "Avoid picking, scratching or applying home remedies to the spot."],
                    "Elevated": ["Arrange a dermatologist review in the next few weeks.",
                                 "Photograph the spot now and again in two weeks.",
                                 "Use SPF 30+ sunscreen and cover the area outdoors."],
                    "Low": ["Re-check the area monthly with the same lighting and distance.",
                            "Use SPF 30+ sunscreen daily.",
                            "See a doctor sooner if it grows, bleeds, itches or changes colour."],
                }[r["severity"]]
                st.markdown("<div class='dc-card'><h4>What to do next</h4>"
                            + "".join(f"<div class='dc-muted'>• {s}</div>" for s in steps) + "</div>",
                            unsafe_allow_html=True)
                st.markdown(
                    "<div class='dc-card'><h4>Watch for the ABCDE signs</h4><div class='dc-muted'>"
                    "<b>A</b>symmetry · <b>B</b>order irregular · <b>C</b>olour varies · "
                    "<b>D</b>iameter over 6 mm · <b>E</b>volving over time</div></div>",
                    unsafe_allow_html=True)
                maps = "https://www.google.com/maps/search/" + urllib.parse.quote("dermatologist near me")
                st.link_button("Find a dermatologist nearby", maps, use_container_width=True)
                st.download_button("Download report (.txt)", build_report(r),
                                   file_name="dermacheck_report.txt", use_container_width=True)
        else:
            st.error("No lesion model could be loaded. Check your internet connection and the model IDs in app.py.")

st.divider()
st.caption(DISCLAIMER)

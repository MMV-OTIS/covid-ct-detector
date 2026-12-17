"""
Chest CT Analysis Using AI - website (COVID-19 vs Non-COVID)

Files needed in the same folder:
    ct_app.py                   <- this file
    covid_ct_resnet18.pth       <- the model you trained with covid_ct_classifier.py
Optional:
    logo1.png, logo2.png        <- university / department logos (shown in the top bar)
    outputs/training_curves.png, outputs/confusion_matrix.png, confusion_matrix_external.png

Install (once):
    py -3.11 -m pip install streamlit

Run:
    py -3.11 -m streamlit run ct_app.py
"""

import base64
import csv
import io
import os

import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "covid_ct_resnet18.pth")
if not os.path.exists(MODEL_PATH):  # smaller copy made by shrink_model.py (used when publishing online)
    MODEL_PATH = os.path.join(HERE, "covid_ct_resnet18_small.pth")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# ----------------------------------------------------------------- project info (edit here)
UNIVERSITY = "Al-Maarif University"
DEPARTMENT = "Department of Medical Instrumentation Engineering Technologies"
UNIVERSITY_AR = "University of Al-Maarif"
SUPERVISOR = "M.Sc. Rasheed Mujahid"
SUPERVISOR_TITLE = "Master's Degree in Medical Imaging"
TEAM_LEFT = ["Yasser Ammar Ali", "Yasser Hamed", "Yasser Ammar Hameed"]
TEAM_RIGHT = ["Yasser Bilal", "Waleed Kamel Hassan", "Waleed Khaled Omair"]
# measured results of the project (from the evaluation runs)
INTERNAL_ACC = "99.00"
EXTERNAL_ACC = "97.50"
EXTERNAL_TABLE = [  # class, precision, recall, f1, images
    ("COVID-19", "0.961", "0.990", "0.975", "200"),
    ("Non-COVID", "0.990", "0.960", "0.975", "200"),
]


# ----------------------------------------------------------------- helpers
def flat(s):
    return " ".join(line.strip() for line in s.strip().splitlines() if line.strip())


def pretty(name):
    return {"covid": "COVID-19", "non-covid": "Non-COVID", "noncovid": "Non-COVID",
            "non_covid": "Non-COVID", "normal": "Non-COVID"}.get(name.lower(), name)


def is_covid(name):
    return name.lower() == "covid"


def logo_tag(base, shape):
    """Looks for logo1.png / logo1.jpg / logo1.jpeg (same folder) and returns the HTML for it."""
    for ext, mime in (("png", "image/png"), ("jpg", "image/jpeg"), ("jpeg", "image/jpeg")):
        path = os.path.join(HERE, f"{base}.{ext}")
        if os.path.exists(path):
            with open(path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode()
            return f'<div class="logo img {shape}"><img src="data:{mime};base64,{b64}"></div>'
    return '<div class="logo">LOGO</div>'


def img_to_b64(img, max_side=640):
    im = img.convert("RGB")
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode()


# ----------------------------------------------------------------- HTML parts
CSS = """
<style>
.stApp, [data-testid="stAppViewContainer"] {
  background: linear-gradient(180deg, #041a40 0%, #08317a 30%, #0b4aa6 55%, #07306c 80%, #041a40 100%) !important;
}
[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"], footer { display: none !important; }
.block-container { max-width: 1180px !important; padding: 14px 16px 30px 16px !important; }
html { scroll-behavior: smooth; }
.cta, .cta * { box-sizing: border-box; font-family: "Segoe UI", Arial, sans-serif; }
.topbar { display:flex; align-items:center; justify-content:space-between; gap:14px; flex-wrap:wrap;
  background: rgba(4,26,61,.88); border:1px solid rgba(255,255,255,.14); border-radius:30px; padding:12px 22px; }
.brand { display:flex; align-items:center; gap:12px; flex-wrap:nowrap; }
.logo { flex:none; width:54px; height:54px; border-radius:50%; background:rgba(255,255,255,.1); border:2px dashed rgba(255,255,255,.35);
  display:flex; align-items:center; justify-content:center; color:rgba(255,255,255,.6); font-size:10px; overflow:hidden; }
.logo img { width:100%; height:100%; object-fit:contain; background:#fff; }
.logo.img { width:auto; height:auto; border:none; background:none; border-radius:0; overflow:visible; }
.logo.img img { height:62px; width:auto; max-width:none; background:#fff; padding:3px; }
.logo.img.sq img { border-radius:12px; }
.logo.img.rd img { border-radius:50%; padding:0; }
.vsep { width:1px; height:48px; background:rgba(255,255,255,.3); }
.uni { color:#fff; line-height:1.25; }
.uni b { font-size:17px; display:block; }
.uni span { font-size:11.5px; color:#cfe3ff; }
.nav { display:flex; gap:2px; flex-wrap:wrap; }
.nav a { color:#e8f1ff !important; text-decoration:none !important; font-size:13px; padding:8px 11px; border-radius:999px; white-space:nowrap; }
.nav a.on { background:linear-gradient(180deg,#2b83f0,#1161d6); color:#fff !important; }
.nav a:hover { background:rgba(255,255,255,.14); }
.hero { display:grid; grid-template-columns: 1.15fr .85fr; gap:10px; align-items:center; padding:34px 10px 6px 10px; }
.hero h1 { color:#fff; font-size:clamp(36px,5.4vw,62px); line-height:1.05; margin:0 0 18px 0; font-weight:800; font-style:italic; letter-spacing:-.5px; }
.hero h1 em { color:#4cc3ff; }
.hero p { color:#eaf3ff; font-size:clamp(16px,1.7vw,21px); line-height:1.45; margin:0 0 26px 0; max-width:560px; }
.chips { display:flex; gap:22px; flex-wrap:wrap; align-items:center; }
.chip { display:flex; align-items:center; gap:10px; color:#fff; font-size:15px; line-height:1.15; padding-right:20px; border-right:1px solid rgba(255,255,255,.3); }
.chip:last-child { border-right:none; }
.chip i { font-style:normal; font-size:26px; color:#4cc3ff; }
.lungs { width:100%; max-width:470px; margin-left:auto; display:block; }
.uptitle { color:#fff; text-align:center; font-size:15px; letter-spacing:.4px; margin:20px 0 10px 0; opacity:.9; }
.panel { background:rgba(244,248,255,.97); border-radius:22px; padding:22px 26px; color:#0b2a5b; box-shadow:0 12px 34px rgba(0,20,70,.35); }
.panel h3 { margin:0 0 12px 0; color:#0b2a5b; font-size:21px; }
.row3 { display:grid; grid-template-columns: 1fr 1.25fr 1fr; gap:16px; margin:22px 0 10px 0; }
.row3 .panel p, .row3 .panel li { color:#27406b; font-size:14px; line-height:1.5; }
.ok { list-style:none; padding:0; margin:8px 0; }
.ok li { font-weight:700; color:#0b2a5b !important; font-size:15px !important; margin:3px 0; }
.ok li:before { content:"\\2714"; color:#fff; background:#1fae5b; border-radius:50%; display:inline-block; width:20px; height:20px; text-align:center; line-height:20px; font-size:12px; margin-right:9px; }
.more { display:inline-block; border:1.5px solid #1f6fe0; color:#1f6fe0 !important; border-radius:999px; padding:7px 20px; font-weight:700; text-decoration:none !important; font-size:14px; margin-top:8px; }
.steps { display:flex; align-items:center; justify-content:space-between; gap:6px; margin-top:6px; }
.step { text-align:center; color:#0b2a5b; font-weight:700; font-size:13px; flex:1; }
.step .c { width:66px; height:66px; margin:0 auto 8px auto; border-radius:50%; background:#d9e9ff; display:flex; align-items:center; justify-content:center; font-size:28px; }
.arrow { color:#1f6fe0; font-size:22px; }
.tag { text-align:center; color:#1f6fe0; font-style:italic; font-weight:600; margin-top:14px; font-size:14px; }
.rcs { display:flex; gap:12px; }
.rc { flex:1; border-radius:14px; text-align:center; padding:14px 8px; border:2px solid; background:#fff; transition:all .2s; }
.rc .ic { font-size:34px; }
.rc .nm { font-weight:800; font-size:17px; margin-top:4px; }
.rc .pct { font-size:25px; font-weight:800; margin-top:6px; }
.rc.covid { border-color:#ef6b6b; background:#fdeaea; color:#a11d1d; }
.rc.non { border-color:#3cc27d; background:#e9f9f0; color:#12683a; }
.rc.dim { opacity:.45; }
.rc.active { box-shadow:0 0 0 4px rgba(76,195,255,.55); transform:scale(1.03); }
.res { display:grid; grid-template-columns: 340px 1fr; gap:24px; align-items:center; margin-top:14px; }
.res img { width:100%; border-radius:16px; background:#000; display:block; }
.verdict { font-size:22px; font-weight:800; margin:0 0 12px 0; }
.bar { background:#dbe7fb; border-radius:999px; height:12px; overflow:hidden; margin:3px 0 10px 0; }
.bar > div { height:100%; border-radius:999px; background:linear-gradient(90deg,#1f6fe0,#4cc3ff); }
.barlbl { display:flex; justify-content:space-between; font-size:14px; font-weight:600; color:#27406b; }
.note { background:#eef4ff; border-left:4px solid #1f6fe0; padding:10px 14px; border-radius:8px; color:#27406b; font-size:14px; margin-top:10px; }
.warn { background:#fff4e0; border-left:4px solid #f5a623; padding:10px 14px; border-radius:8px; color:#6b4300; font-size:14px; margin-top:10px; }
.sechead { color:#fff; font-size:26px; font-weight:800; margin:34px 0 12px 0; }
.mets { display:grid; grid-template-columns:1fr 1fr; gap:14px; margin-bottom:14px; }
.met { background:#eaf2ff; border-radius:16px; padding:16px 20px; }
.met b { display:block; font-size:36px; color:#0b4fb3; }
.met span { color:#27406b; font-size:14px; }
table.t { width:100%; border-collapse:collapse; margin-top:6px; }
table.t th, table.t td { padding:10px 12px; text-align:left; border-bottom:1px solid #d4e1f7; color:#0b2a5b; font-size:14px; }
table.t th { color:#1f6fe0; font-size:13px; text-transform:uppercase; letter-spacing:.4px; }
.small { color:#5a6f95; font-size:12.5px; margin-top:10px; line-height:1.45; }
.foot { display:grid; grid-template-columns: 1fr 1.5fr 1fr; gap:20px; align-items:center; margin-top:34px;
  background:rgba(4,22,56,.92); border:1px solid rgba(255,255,255,.14); border-radius:24px; padding:22px 28px; color:#fff; }
.foot h4 { margin:0 0 6px 0; color:#cfe3ff; font-size:15px; font-weight:600; }
.foot .big { font-size:23px; font-weight:800; }
.foot .sub { color:#cfe3ff; font-style:italic; font-size:14px; }
.team { display:flex; gap:28px; flex-wrap:wrap; font-size:16px; }
.team .col div { margin:3px 0; }
.team .col div:before { content:"\\1F464  "; opacity:.85; }
.slogan { text-align:right; color:#4cc3ff; font-style:italic; font-size:19px; }
.disc { color:#9db7e0; font-size:12.5px; text-align:center; margin-top:16px; line-height:1.5; }
[data-testid="stFileUploader"] label { display:none !important; }
[data-testid="stFileUploaderDropzone"] { background:#f4f8ff !important; border:1px solid rgba(255,255,255,.7) !important;
  border-radius:22px !important; padding:26px 30px !important; box-shadow:0 12px 34px rgba(0,20,70,.35); }
[data-testid="stFileUploaderDropzone"] * { color:#0b2a5b !important; }
[data-testid="stFileUploaderDropzone"] button { background:linear-gradient(180deg,#2b83f0,#0b4fb3) !important; color:#fff !important;
  border:none !important; border-radius:999px !important; padding:11px 32px !important; font-weight:700 !important; }
[data-testid="stFileUploaderDropzone"] svg { color:#1f6fe0 !important; }
[data-testid="stFileUploaderFile"] *, [data-testid="stFileUploaderFileName"] { color:#eaf3ff !important; }
[data-testid="stExpander"] { background:rgba(255,255,255,.08); border:1px solid rgba(255,255,255,.22); border-radius:16px; }
[data-testid="stExpander"] summary *, [data-testid="stExpander"] label * { color:#fff !important; }
[data-testid="stDownloadButton"] button { background:#1f6fe0 !important; color:#fff !important; border:none !important; border-radius:999px !important; }
[data-testid="stSpinner"] * { color:#fff !important; }
[data-testid="stImageCaption"], [data-testid="stCaptionContainer"] { color:#cfe3ff !important; }
.tw { overflow-x: auto; }
@media (max-width: 600px) {
  .panel { padding: 16px 14px; }
  .mets { grid-template-columns: 1fr; }
  .met b { font-size: 30px; }
  table.t { table-layout: fixed; }
  table.t th, table.t td { padding: 8px 3px; font-size: 12px; word-wrap: break-word; }
  table.t th { font-size: 10px; letter-spacing: 0; }
  .sechead { font-size: 22px; }
}
@media (max-width: 860px) {
  .stApp { overflow-x: hidden; }
  .vsep { display: none; }
  .brand { flex-wrap: wrap; }
  .hero, .row3, .foot, .res { grid-template-columns: 1fr; }
  .lungs { margin: 0 auto; }
  .slogan { text-align:left; }
}
</style>
"""

LUNGS_SVG = """
<svg class="lungs" viewBox="0 0 420 380" xmlns="http://www.w3.org/2000/svg">
 <defs>
  <linearGradient id="lg1" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#7fd4ff" stop-opacity=".9"/><stop offset="1" stop-color="#1a63d8" stop-opacity=".55"/></linearGradient>
  <radialGradient id="inf" cx=".45" cy=".5" r=".6"><stop offset="0" stop-color="#ff9a5a" stop-opacity=".95"/><stop offset=".5" stop-color="#ff5a3c" stop-opacity=".55"/><stop offset="1" stop-color="#ff5a3c" stop-opacity="0"/></radialGradient>
  <filter id="glow"><feGaussianBlur stdDeviation="4" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
 </defs>
 <g filter="url(#glow)" stroke="#8fe0ff" stroke-width="2.4" stroke-linecap="round" fill="none">
  <path d="M210 6 L210 120"/><path d="M210 118 C190 138 160 150 128 176"/><path d="M210 118 C230 138 260 150 292 176"/>
 </g>
 <path d="M196 100 C128 74 62 138 54 232 C50 302 92 350 156 344 C190 340 200 308 200 266 Z" fill="url(#lg1)" stroke="#8fe0ff" stroke-width="2.5" filter="url(#glow)"/>
 <path d="M224 100 C292 74 358 138 366 232 C370 302 328 350 264 344 C230 340 220 308 220 266 Z" fill="url(#lg1)" stroke="#8fe0ff" stroke-width="2.5" filter="url(#glow)"/>
 <ellipse cx="290" cy="238" rx="62" ry="70" fill="url(#inf)"/>
 <g stroke="#d9f3ff" stroke-width="1.6" fill="none" opacity=".85" stroke-linecap="round">
  <path d="M128 176 C112 200 98 226 90 262"/><path d="M128 176 C140 206 146 238 144 280"/><path d="M118 214 C100 220 84 222 70 232"/><path d="M138 244 C120 252 106 264 100 286"/>
  <path d="M292 176 C308 200 322 226 330 262"/><path d="M292 176 C280 206 274 238 276 280"/><path d="M302 214 C320 220 336 222 350 232"/><path d="M282 244 C300 252 314 264 320 286"/>
 </g>
</svg>
"""

LUNG_ICON = ('<svg width="40" height="36" viewBox="0 0 40 36" fill="none" stroke="#12a05a" stroke-width="2.4" '
             'stroke-linecap="round" stroke-linejoin="round"><path d="M20 3v13"/><path d="M20 15c-3 2-5 3-8 4"/>'
             '<path d="M20 15c3 2 5 3 8 4"/><path d="M17 8C10 8 5 17 5 25c0 5 3 8 7 7 3-1 5-3 5-7z"/>'
             '<path d="M23 8c7 0 12 9 12 17 0 5-3 8-7 7-3-1-5-3-5-7z"/></svg>')

ECG_SVG = """
<svg viewBox="0 0 1000 60" preserveAspectRatio="none" style="width:100%;height:46px;display:block;margin-top:-6px">
 <path d="M0 32 L360 32 L385 32 L400 8 L418 52 L436 18 L450 32 L1000 32" stroke="#4cc3ff" stroke-width="2.4" fill="none" opacity=".9"/>
</svg>
"""


def header_html():
    l1, l2 = logo_tag("logo1", "sq"), logo_tag("logo2", "rd")
    return flat(f"""
    <div class="cta"><div class="topbar">
      <div class="brand">
        {l1}
        <div class="uni"><b>{UNIVERSITY}</b><span>{DEPARTMENT}</span></div>
        <div class="vsep"></div>
        {l2}
        <div class="uni"><span>University of</span><b>{UNIVERSITY_AR.replace("University of ", "")}</b></div>
      </div>
      <div class="nav">
        <a class="on" href="#home" target="_self">&#8962; Home</a>
        <a href="#about" target="_self">&#9432; About</a>
        <a href="#how" target="_self">&#9881; How It Works</a>
        <a href="#results" target="_self">&#9646; Results</a>
        <a href="#team" target="_self">&#128101; Team</a>
        <a href="#contact" target="_self">&#9993; Contact</a>
      </div>
    </div></div>""")


def hero_html():
    return flat(f"""
    <div class="cta" id="home"><div class="hero">
      <div>
        <h1>Chest <em>CT</em> Analysis<br>Using <em>AI</em></h1>
        <p>A research tool that uses deep learning to classify Chest CT images as COVID-19 or Non-COVID.</p>
        <div class="chips">
          <div class="chip"><i>&#9678;</i><span>Deep<br>Learning</span></div>
          <div class="chip"><i>&#9889;</i><span>Fast<br>Analysis</span></div>
          <div class="chip"><i>&#128737;</i><span>Research<br>Tool Only</span></div>
        </div>
      </div>
      <div>{LUNGS_SVG}</div>
    </div>{ECG_SVG}</div>""")


def upload_title_html():
    return ('<div class="cta"><div class="uptitle">&#9729; Upload CT Image &nbsp;·&nbsp; '
            'drag and drop your chest CT image below, or click Browse &nbsp;·&nbsp; '
            'Supported formats: JPG, PNG<br><span style="opacity:.75;font-size:13px">'
            'Please do not upload images that contain patient names or personal information.</span></div></div>')


def result_cards_html(classes, probs=None):
    cards = ""
    best = int(np.argmax(probs)) if probs is not None else None
    for i, c in enumerate(classes):
        cov = is_covid(c)
        state = "" if probs is None else (" active" if i == best else " dim")
        pct = f'<div class="pct">{float(probs[i]) * 100:.1f}%</div>' if probs is not None else ""
        icon = "&#129440;" if cov else LUNG_ICON
        cards += (f'<div class="rc {"covid" if cov else "non"}{state}"><div class="ic">'
                  f'{icon}</div><div class="nm">{pretty(c)}</div>{pct}</div>')
    return f'<div class="rcs">{cards}</div>'


def analysis_panel_html(img_b64, classes, probs):
    best = int(np.argmax(probs))
    conf = float(probs[best]) * 100
    bars = "".join(
        f'<div class="barlbl"><span>{pretty(c)}</span><span>{float(p) * 100:.1f}%</span></div>'
        f'<div class="bar"><div style="width:{float(p) * 100:.1f}%"></div></div>'
        for c, p in zip(classes, probs))
    note = ('<div class="warn">The model is not very confident about this image. It may be unclear or '
            'different from the images it was trained on.</div>') if conf < 70 else ""
    return flat(f"""
    <div class="cta"><div class="panel res">
      <div><img src="data:image/jpeg;base64,{img_b64}"></div>
      <div>
        <h3>Analysis Result</h3>
        <p class="verdict">{pretty(classes[best])} &nbsp;<span style="color:#1f6fe0">{conf:.1f}%</span></p>
        {result_cards_html(classes, probs)}
        <div style="margin-top:14px">{bars}</div>
        {note}
        <div class="small" style="margin-top:10px">Research tool only. This result is not a diagnosis and does not replace a doctor.</div>
      </div>
    </div></div>""")


def info_row_html(classes, probs=None):
    return flat(f"""
    <div class="cta"><div class="row3">
      <div class="panel" id="about">
        <h3>&#128278; About This Project</h3>
        <p>This project uses deep learning techniques to analyze chest CT scans and classify them into:</p>
        <ul class="ok"><li>COVID-19</li><li>Non-COVID</li></ul>
        <p>This is a research tool only. It does not replace a doctor.</p>
        <a class="more" href="#results" target="_self">Learn More &rarr;</a>
      </div>
      <div class="panel" id="how">
        <h3>&#9881; How It Works</h3>
        <div class="steps">
          <div class="step"><div class="c">&#9729;</div>1. Upload<br>CT Image</div><div class="arrow">&rarr;</div>
          <div class="step"><div class="c">&#129504;</div>2. AI Analysis</div><div class="arrow">&rarr;</div>
          <div class="step"><div class="c">&#128203;</div>3. Get Result</div>
        </div>
        <div class="tag">Smart Technology for Better Care</div>
      </div>
      <div class="panel">
        <h3>&#128202; Analysis Result</h3>
        {result_cards_html(classes, probs)}
      </div>
    </div></div>""")


def results_html():
    rows = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in r) + "</tr>" for r in EXTERNAL_TABLE)
    return flat(f"""
    <div class="cta" id="results"><div class="sechead">Model Results</div>
    <div class="panel">
      <div class="mets">
        <div class="met"><b>{INTERNAL_ACC}%</b><span>Internal test accuracy (300 images)</span></div>
        <div class="met"><b>{EXTERNAL_ACC}%</b><span>External test accuracy (400 held-out images)</span></div>
      </div>
      <div class="tw"><table class="t"><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1-score</th><th>Images</th></tr>{rows}</table></div>
      <div class="small"><b>Network:</b> ResNet-18, a convolutional neural network pre-trained on ImageNet and fine-tuned
      with transfer learning. <b>Image source:</b> SARS-CoV-2 CT-scan dataset (Kaggle; Soares et al., 2020), 2,482 chest CT
      images (COVID vs non-COVID) from 120 patients.<br>
      <b>Limitation:</b> the dataset comes from 120 patients, so slices of the same patient may appear in both training and
      testing; results on new patients may be lower.</div>
    </div></div>""")


def footer_html():
    left = "".join(f"<div>{n}</div>" for n in TEAM_LEFT)
    right = "".join(f"<div>{n}</div>" for n in TEAM_RIGHT)
    return flat(f"""
    <div class="cta" id="team"><div class="foot" id="contact">
      <div><h4>&#127891; Project Supervisor</h4><div class="big">{SUPERVISOR}</div><div class="sub">{SUPERVISOR_TITLE}</div></div>
      <div><h4>Project Team</h4><div class="team"><div class="col">{left}</div><div class="col">{right}</div></div></div>
      <div class="slogan">Better Diagnosis ... A Healthier Future</div>
    </div>
    <div class="disc">&#9888; Research tool only. This is an academic research aid, NOT a medical device. Its output is not a
    diagnosis and does not replace a doctor or a laboratory test (PCR).</div></div>""")


def notice_html(text):
    return f'<div class="cta"><div class="warn" style="margin-top:14px">{text}</div></div>'


# ----------------------------------------------------------------- model
@st.cache_resource
def load_model(mtime):
    ckpt = torch.load(MODEL_PATH, map_location=device)
    classes = ckpt["classes"]
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, classes, float(ckpt.get("temperature", 1.0))


def predict(model, temperature, img):
    x = tf(img.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        return torch.softmax(model(x) / temperature, dim=1)[0].cpu().numpy()


# ----------------------------------------------------------------- page
def main():
    st.set_page_config(page_title="Chest CT Analysis Using AI", page_icon="🫁", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(header_html(), unsafe_allow_html=True)
    st.markdown(hero_html(), unsafe_allow_html=True)
    st.markdown(upload_title_html(), unsafe_allow_html=True)

    classes, probs, model, T = ["COVID", "non-COVID"], None, None, 1.0
    model_ok = os.path.exists(MODEL_PATH)
    if model_ok:
        model, classes, T = load_model(os.path.getmtime(MODEL_PATH))

    up = st.file_uploader("Upload a chest CT image", type=["png", "jpg", "jpeg"],
                          label_visibility="collapsed", key="single")
    if up is not None:
        if not model_ok:
            st.markdown(notice_html("Model file <b>covid_ct_resnet18.pth</b> was not found. Put it in the same "
                                    "folder as ct_app.py."), unsafe_allow_html=True)
        else:
            try:
                img = Image.open(up).convert("RGB")
                probs = predict(model, T, img)
                st.markdown(analysis_panel_html(img_to_b64(img), classes, probs), unsafe_allow_html=True)
            except Exception as e:
                st.markdown(notice_html(f"Could not read this image: {e}"), unsafe_allow_html=True)

    st.markdown(info_row_html(classes, probs), unsafe_allow_html=True)
    st.markdown(results_html(), unsafe_allow_html=True)

    shown = [(t, p) for t, p in [("Training curves", "outputs/training_curves.png"),
                                 ("Confusion matrix (internal test)", "outputs/confusion_matrix.png"),
                                 ("Confusion matrix (external test)", "confusion_matrix_external.png")]
             if os.path.exists(os.path.join(HERE, p))]
    if shown:
        cols = st.columns(len(shown))
        for col, (title, rel) in zip(cols, shown):
            col.image(os.path.join(HERE, rel), caption=title, width="stretch")

    with st.expander("Test several CT images at once (batch)"):
        files = st.file_uploader("Upload several CT images", type=["png", "jpg", "jpeg"],
                                 accept_multiple_files=True, key="batch")
        if files and model_ok:
            rows = []
            for f in files:
                p = predict(model, T, Image.open(f))
                rows.append([f.name, pretty(classes[int(np.argmax(p))])] + [f"{float(v) * 100:.1f}" for v in p])
            head = ["file", "prediction"] + [f"{pretty(c)} %" for c in classes]
            table = ("<div class='tw'><table class='t'><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr>" +
                     "".join("<tr>" + "".join(f"<td>{v}</td>" for v in r) + "</tr>" for r in rows) + "</table></div>")
            st.markdown(f'<div class="cta"><div class="panel">{table}</div></div>', unsafe_allow_html=True)
            buf = io.StringIO()
            w = csv.writer(buf)
            w.writerow(head)
            w.writerows(rows)
            st.download_button("Download results (CSV)", buf.getvalue().encode("utf-8"),
                               file_name="ct_predictions.csv", mime="text/csv")

    st.markdown(footer_html(), unsafe_allow_html=True)


if __name__ == "__main__":
    main()

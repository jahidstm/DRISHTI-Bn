import sys
import os

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# Add src to path so we can import evaluate / cls_only_ablation
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import gradio as gr
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.cm as mpl_cm
from transformers.models.vit.modeling_vit import ViTLayer
from evaluate import DisasterNetPredictor
import cls_only_ablation as C

# ─────────────────────────────────────────────────────────────
# 1.  Boot the models (once, at startup)
#     Classification : CLS-Only, seed 42, grouped split. Macro F1 74.83% with the tweet and
#                      76.52% with the placeholder below - the model is image-driven (Phase 2).
#     Text           : multi-task v3 decoder (experimental; imitates tweet style, Phase 3B).
#     Both checkpoints: Google Drive  My Drive > DisasterNet > models/  ->  local models/
# ─────────────────────────────────────────────────────────────
HERE        = os.path.dirname(os.path.abspath(__file__))
CLS_CKPT    = os.path.join(HERE, 'models', 'cls_only_grouped_s42.pt')
CAP_CKPT    = os.path.join(HERE, 'models', 'drishti_multitask_v3.pt')
PLACEHOLDER = "বন্যা পরিস্থিতি"   # fixed text input: no tweet is available in an image-only demo

for _p in (CLS_CKPT, CAP_CKPT):
    if not os.path.exists(_p) and not os.environ.get("DRISHTI_ALLOW_RANDOM"):
        raise FileNotFoundError(f"{_p} not found. Download it from Google Drive "
                                f"(My Drive > DisasterNet > models/) into the local models/ folder.")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
C.DEVICE = DEVICE

cls_model = C.DisasterNetAblation(num_classes=3).to(DEVICE)
if os.path.exists(CLS_CKPT):
    cls_model.load_state_dict(torch.load(CLS_CKPT, map_location=DEVICE), strict=True)
cls_model.eval()
VIT_LAYERS = [m for m in cls_model.vision_encoder.modules() if isinstance(m, ViTLayer)]

predictor = DisasterNetPredictor(model_path=CAP_CKPT, device=DEVICE)   # v3 decoder + tokenizer + transform
tok = predictor.tokenizer
_ph = tok(PLACEHOLDER, padding="max_length", max_length=C.MAX_LEN, truncation=True, return_tensors="pt")
PH_IDS, PH_MASK = _ph["input_ids"].to(DEVICE), _ph["attention_mask"].to(DEVICE)

# ─────────────────────────────────────────────────────────────
# 2.  Inference functions
# ─────────────────────────────────────────────────────────────
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def classify_with_gradcam(pv):
    """CLS-Only prediction + Grad-CAM on the input of the last ViT block (thesis method,
    Phase 4). The last block's output patch tokens have zero gradient, so they cannot be used."""
    cap = {}
    def hook(mod, inp, out):
        a = out[0] if isinstance(out, tuple) else out
        a.retain_grad(); cap["a"] = a
    h = VIT_LAYERS[-2].register_forward_hook(hook)
    try:
        with torch.enable_grad():
            cls_model.zero_grad(set_to_none=True)
            logits = cls_model.forward_cls(pv, PH_IDS, PH_MASK)
            pred = int(logits[0].argmax())
            logits[0, pred].backward()
    finally:
        h.remove()
    probs = F.softmax(logits[0].detach().float(), 0).cpu().numpy()
    A, G = cap["a"][0, 1:].detach(), cap["a"].grad[0, 1:]
    cam = torch.relu((A * G.mean(0)).sum(1)).view(1, 1, 14, 14)
    cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    img = np.clip(pv[0].permute(1, 2, 0).cpu().numpy() * STD + MEAN, 0, 1)
    overlay = 0.55 * img + 0.45 * mpl_cm.jet(cam)[..., :3]
    return pred, probs, (overlay * 255).astype(np.uint8)


@torch.no_grad()
def generate_caption(pv, beam_width):
    """Same beam search as evaluate.DisasterNetPredictor.generate_caption, but the ViT memory
    is computed once (much faster on CPU). Verified identical output in Phase 3B."""
    m = predictor.model
    CLS_ID, SEP, PAD = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id
    memory = m.vision_encoder(pixel_values=pv).last_hidden_state
    def next_logits(seq):
        ids = torch.tensor([seq], device=DEVICE)
        out = m.caption_decoder(tgt=m.pos_encoder(m.decoder_embedding(ids)), memory=memory,
                                tgt_mask=m.generate_causal_mask(len(seq), DEVICE))
        return m.vocab_projector(out)[:, -1, :].float()
    beams = [([CLS_ID], 0.0)]
    for _ in range(40):
        cand, finished = [], True
        for seq, sc in beams:
            if seq[-1] == SEP:
                cand.append((seq, sc)); continue
            finished = False
            lg = next_logits(seq)
            lg[:, CLS_ID] = -float("inf"); lg[:, PAD] = -float("inf")
            for t in set(seq):
                lg[:, t] = lg[:, t] * 2.0 if lg[:, t] < 0 else lg[:, t] / 2.0
            lg[:, seq[-1]] = -float("inf")
            for i in range(len(seq) - 1):
                if seq[i] == seq[-1]:
                    lg[:, seq[i + 1]] = -float("inf")
            lp = torch.log_softmax(lg[0], -1)
            tp, ti = torch.topk(lp, beam_width)
            cand += [(seq + [ti[k].item()], sc + tp[k].item()) for k in range(beam_width)]
        if finished:
            break
        beams = sorted(cand, key=lambda x: x[1] / (len(x[0]) ** 0.7), reverse=True)[:beam_width]
    return tok.decode(beams[0][0], skip_special_tokens=True).strip()


CLASSES = [  # (Bengali name, English name, what the class covers, from Table 3.1 of the thesis)
    ("মারাত্মক ক্ষয়ক্ষতি", "Severe Damage",
     "ভেঙে পড়া ঘরবাড়ি, গাছ, বিদ্যুতের খুঁটি বা যানবাহন, পানিতে ডুবে যাওয়া রাস্তা বা এলাকা",
     "Damaged buildings, trees, power lines or vehicles, flooded roads or areas"),
    ("উদ্ধার ও ত্রাণ কার্যক্রম", "Humanitarian Rescue",
     "উদ্ধারকর্মী, নৌকায় উদ্ধার, ত্রাণ বিতরণ বা স্বেচ্ছাসেবকদের কাজ",
     "Rescue workers, boat rescues, relief distribution or volunteers"),
    ("ক্ষতিগ্রস্ত মানুষ", "Affected People",
     "দুর্যোগে আটকে পড়া, আহত, নিখোঁজ বা ঘরছাড়া মানুষ",
     "People who are stranded, injured, missing or displaced"),
]
COLORS = ["#a83a28", "#1d5c9e", "#a86a08"]   # damage, rescue, people (no green: it would read as "safe")
LOW_CONF = 0.70   # display rule only: below this the page asks for a human check (not a value tested in the thesis)
BEAM = 3          # beam width used in the thesis evaluation
EXAMPLES = sorted(os.path.join(HERE, "demo_images", f) for f in os.listdir(os.path.join(HERE, "demo_images"))
                  if f.lower().endswith((".jpg", ".jpeg", ".png"))) if os.path.isdir(os.path.join(HERE, "demo_images")) else []


def pct(p):
    return "&gt;99.9" if p >= 0.9995 else f"{p * 100:.1f}"   # never show a rounded 100%


def result_card(probs):
    idx = int(probs.argmax())
    p = float(probs[idx])
    bn, en, desc_bn, desc_en = CLASSES[idx]
    note = ""
    if p < LOW_CONF:
        note = ('<div class="warn">মডেল এই ছবি নিয়ে নিশ্চিত নয়। একজন মানুষ দিয়ে যাচাই করুন।'
                '<span class="en">The model is not sure about this photo. Please have a person check it.</span></div>')
    order = sorted(range(3), key=lambda i: -float(probs[i]))
    bar = "".join(f'<i style="width:{float(probs[i]) * 100:.2f}%;background:{COLORS[i]}"></i>' for i in order)
    keys = "".join(
        f'<li><b style="background:{COLORS[i]}"></b><span>{CLASSES[i][0]}<span class="en">{CLASSES[i][1]}</span></span>'
        f'<em>{pct(float(probs[i]))}%</em></li>' for i in order)
    return f"""
<div class="verdict">
  <div class="lead">ছবিতে প্রধানত দেখা যাচ্ছে</div>
  <div class="cls" style="color:{COLORS[idx]}">{bn}</div>
  <div class="cls-en">{en}</div>
  <p class="desc">{desc_bn}<span class="en">{desc_en}</span></p>
  <div class="sure">মডেল <strong>{pct(p)}%</strong> নিশ্চিত<span class="en">Confidence of the model</span></div>
  <div class="split" role="img" aria-label="Share of each category">{bar}</div>
  <ul class="keys">{keys}</ul>
  {note}
</div>"""


def analyze_image(pil_image):
    if pil_image is None:
        return '<div class="verdict empty">আগে একটি ছবি দিন।<span class="en">Add a photo first, then press the button.</span></div>', None, ""
    pv = predictor.transform(pil_image.convert("RGB")).unsqueeze(0).to(DEVICE)
    _, probs, heatmap = classify_with_gradcam(pv)
    return result_card(probs), heatmap, ""   # clears text from an earlier photo


def make_text(pil_image):
    if pil_image is None:
        return "আগে একটি ছবি দিন। / Please add a photo first."
    pv = predictor.transform(pil_image.convert("RGB")).unsqueeze(0).to(DEVICE)
    return generate_caption(pv, BEAM)   # shown exactly as generated, never edited


# ─────────────────────────────────────────────────────────────
# 3.  Gradio UI (white page, bottle-green accent, Bengali first with English underneath)
# ─────────────────────────────────────────────────────────────
CUSTOM_CSS = """
html, body, gradio-app, .gradio-container { background:#ffffff !important; }
.gradio-container { max-width:1320px !important; margin:auto; color:#10231d !important;
  font-family:'Hind Siliguri','Nirmala UI','Segoe UI',sans-serif !important;
  --body-text-color:#10231d; --body-text-color-subdued:#51645d; --block-background-fill:#ffffff;
  --block-border-width:0px; --block-shadow:none; --block-label-text-color:#51645d; --color-accent:#0b5d4b; }
.gradio-container .en { display:block; color:#51645d; font-size:.8em; font-weight:400; line-height:1.4; }
#masthead { display:flex; align-items:flex-end; justify-content:space-between; gap:24px; flex-wrap:wrap;
  padding:4px 0 12px; border-bottom:3px solid #0b5d4b; }
#masthead h1 { font:700 2.1rem/1.2 'Noto Serif Bengali','Nirmala UI',serif; margin:0; color:#0b5d4b; }
#masthead p { margin:0; font-size:1.2rem; line-height:1.45; max-width:34em; color:#10231d; }
.gradio-container h2.part { font:600 1.2rem/1.35 'Noto Serif Bengali','Nirmala UI',serif; color:#10231d; margin:4px 0 0; }
#photo { border:1.5px dashed #8fb3a5 !important; border-radius:14px; background:#f4f8f6 !important; overflow:hidden; }
#heat { border:1px solid #dce6e1 !important; border-radius:14px; background:#f4f8f6 !important; overflow:hidden; }
#run-btn { background:#0b5d4b !important; color:#fff !important; border:none !important; border-radius:10px !important;
  font:600 1.25rem/1.6 'Hind Siliguri','Nirmala UI',sans-serif !important; padding:10px !important; }
#run-btn:hover { background:#08473a !important; }
#run-btn:focus-visible { outline:3px solid #10231d !important; outline-offset:2px; }
.verdict { background:#f4f8f6; border-radius:14px; padding:18px 24px; color:#10231d; }
.verdict.empty { font-size:1.2rem; }
.lead { font-size:1.05rem; color:#51645d; }
.cls { font:700 2.1rem/1.4 'Noto Serif Bengali','Nirmala UI',serif; }
.cls-en { font-size:1.15rem; font-weight:600; }
.verdict .desc { margin:8px 0 10px; font-size:1.08rem; line-height:1.5; }
.sure { font-size:1.2rem; }
.sure strong { font-size:1.5rem; }
.split { display:flex; height:16px; margin:10px 0 8px; border-radius:8px; overflow:hidden; background:#dce6e1; }
.split i { display:block; height:100%; }
.verdict ul.keys { list-style:none; margin:0; padding:0; }
.verdict ul.keys li { display:flex; align-items:center; gap:10px; padding:4px 0; margin:0; border-top:1px solid #dce6e1; }
.keys b { width:13px; height:13px; border-radius:3px; flex:none; }
.keys li > span { flex:1; }
.gradio-container .keys li .en { display:inline; margin-left:8px; }
.keys em { font-style:normal; font-weight:700; }
.warn { margin-top:12px; border:2px solid #a86a08; background:#fff8e8; border-radius:10px; padding:10px 14px; font-size:1.1rem; }
.legend { font-size:1.02rem; line-height:1.55; }
.scale { height:10px; border-radius:5px; margin:2px 0 4px;
  background:linear-gradient(90deg,#00007f,#007fff,#7fff7f,#ff7f00,#7f0000); }
.scale-ends { display:flex; justify-content:space-between; font-weight:600; }
.note { border-top:1px solid #dce6e1; padding-top:12px; font-size:1rem; line-height:1.55; }
.note h2 { font:600 1.1rem/1.4 'Noto Serif Bengali','Nirmala UI',serif; margin:0 0 4px; color:#10231d; }
.note li { margin-bottom:6px; }
#heat img { width:100% !important; height:100% !important; object-fit:contain !important; }
#heat .image-frame, #heat button, #heat .image-container { height:100%; }
#heat .icon-button-wrapper button { height:auto; }
.gradio-container .fold { border:1px solid #dce6e1 !important; border-radius:12px !important; background:#f4f8f6 !important; }
#masthead h1 .en { display:inline; margin-left:14px; font-size:.65em; }
footer { display:none !important; }
"""

# Bengali web fonts; without internet the page falls back to Nirmala UI
FONTS = ('<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Hind+Siliguri:wght@400;600;700'
         '&family=Noto+Serif+Bengali:wght@600;700&display=swap">')

HERO = """
<div id="masthead">
  <h1>দৃষ্টি<span class="en">DRISHTI-Bn</span></h1>
  <p>দুর্যোগের একটি ছবি দিন, মডেল বলবে ছবিটি কোন ধরনের।
  <span class="en">A research model that sorts disaster photos into three categories.</span></p>
</div>"""

LEGEND = """
<div class="legend">
  <div class="scale"></div>
  <div class="scale-ends"><span>কম প্রভাব</span><span>বেশি প্রভাব</span></div>
  রঙ দেখায় মডেল সিদ্ধান্ত নিতে ছবির কোন অংশে ভর করেছে। উত্তর ঠিক কিনা তা এতে বোঝা যায় না।
  <span class="en">Colour shows which parts influenced the decision, not whether the answer is right.</span>
</div>"""

NOTE = """
<div class="note"><h2>ব্যবহারের আগে জেনে রাখুন</h2><ul>
<li>এটি স্নাতক গবেষণার একটি ডেমো, জরুরি সেবার কাজে ব্যবহারের জন্য নয়।<span class="en">A research demo, not a tool for emergency use.</span></li>
<li>মডেলটি মূলত ২০১৭ সালের আমেরিকা ও ক্যারিবীয় অঞ্চলের ঘূর্ণিঝড়ের ছবিতে শেখানো, তাই বাংলাদেশের ছবিতে ভুল হতে পারে।<span class="en">Trained mostly on 2017 hurricane photos from the US and the Caribbean.</span></li>
<li>দুর্যোগের ছবি না দিলেও মডেল তিনটির একটি বেছে নেবে।<span class="en">It always picks one of the three categories, even for an unrelated photo.</span></li>
<li>"ক্ষতিগ্রস্ত মানুষ" শ্রেণিতে মডেল সবচেয়ে বেশি ভুল করে।<span class="en">"Affected People" has the most mistakes.</span></li>
</ul></div>"""

with gr.Blocks(title="DRISHTI-Bn Demo") as demo:
    gr.HTML(HERO)
    with gr.Row(equal_height=False):
        with gr.Column(scale=5, min_width=360):
            gr.HTML('<h2 class="part">দুর্যোগের ছবি দিন<span class="en">Add a disaster photo</span></h2>')
            image_input = gr.Image(type="pil", show_label=False, height=360, sources=["upload", "clipboard"],
                                   elem_id="photo", placeholder="ছবি এখানে টেনে আনুন, অথবা ক্লিক করুন")
            run_btn = gr.Button("ছবিটি বিশ্লেষণ করুন", variant="primary", elem_id="run-btn")
            if EXAMPLES:
                gr.Examples(EXAMPLES, inputs=image_input, label="অথবা একটি নমুনা ছবি বেছে নিন (Sample photos)")
        with gr.Column(scale=4, min_width=340):
            gr.HTML('<h2 class="part">ফলাফল<span class="en">Result</span></h2>')
            card_out = gr.HTML('<div class="verdict empty">ফলাফল এখানে দেখা যাবে।'
                               '<span class="en">The result will appear here.</span></div>')
        with gr.Column(scale=4, min_width=340):
            gr.HTML('<h2 class="part">মডেল কোথায় দেখেছে<span class="en">Where the model looked (Grad-CAM)</span></h2>')
            cam_out = gr.Image(show_label=False, height=360, interactive=False, elem_id="heat")
            gr.HTML(LEGEND)

    with gr.Accordion("পরীক্ষামূলক অংশ: স্বয়ংক্রিয় বাংলা লেখা (Experimental text generation)", elem_classes="fold",
                      open=False):
        gr.Markdown("মডেলের দ্বিতীয় অংশ ছবির জন্য বাংলা লেখা তৈরি করার চেষ্টা করে। এটি অনুবাদ করা টুইট থেকে শিখেছে, "
                    "তাই ছবির বর্ণনা না দিয়ে টুইটের মতো লেখা (হ্যাশট্যাগ, লিংকের অংশ, ঘূর্ণিঝড়ের নাম) তৈরি করে। "
                    "থিসিসে এটি একটি নেতিবাচক ফলাফল হিসেবে দেখানো হয়েছে। লেখাটি কোনো পরিবর্তন ছাড়াই দেখানো হয়।\n\n"
                    "<span class='en'>The second part of the model tries to write Bengali text for the photo. It learned "
                    "from translated tweets, so it produces tweet-like text (hashtags, link fragments, hurricane names) "
                    "instead of describing the photo. The thesis reports this as a negative result. "
                    "The text is shown exactly as generated.</span>")
        text_btn = gr.Button("লেখা তৈরি করুন (Generate text)")
        text_out = gr.Textbox(label="মডেলের তৈরি লেখা (অপরিবর্তিত) / Generated text (unedited)",
                              lines=3, interactive=False)

    with gr.Accordion("মডেল সম্পর্কে (About the model)", open=False, elem_classes="fold"):
        gr.Markdown("ViT-Base/16 (ছবি) ও BanglaBERT (লেখা), LoRA দিয়ে মাত্র ১৩.৮ লাখ প্যারামিটার প্রশিক্ষিত। "
                    "টুইট-ভিত্তিক বিভাজনের টেস্ট সেটে তিন seed-এ Macro F1 75.69 ± 1.33%। ডেমোতে কোনো টুইট নেই, তাই ছবির সঙ্গে "
                    "একটি নির্দিষ্ট লেখা (\"বন্যা পরিস্থিতি\") দেওয়া হয়; মডেল মূলত ছবি দেখেই সিদ্ধান্ত নেয়, তাই এতে ফল কমে না।\n\n"
                    "<span class='en'>ViT-Base/16 (image) and BanglaBERT (text), adapted with LoRA, training only 1.38 M "
                    "parameters. Macro F1 75.69 ± 1.33% over three seeds on the tweet-grouped test set. The demo has no "
                    "tweet, so a fixed text is used; the model is image-driven, so this does not lower accuracy. "
                    "Heat map: Grad-CAM on the last ViT block.</span>")
    gr.HTML(NOTE)

    run_btn.click(analyze_image, inputs=image_input, outputs=[card_out, cam_out, text_out])
    text_btn.click(make_text, inputs=image_input, outputs=text_out)

# ─────────────────────────────────────────────────────────────
# 4.  Launch
# ─────────────────────────────────────────────────────────────
# Gradio follows the browser's dark mode; reload once with ?__theme=light so the page always stays light
FORCE_LIGHT = """<script>(() => { const u = new URL(window.location.href);
  if (u.searchParams.get('__theme') !== 'light') { u.searchParams.set('__theme', 'light'); window.location.replace(u.href); } })();</script>"""

if __name__ == "__main__":
    demo.launch(server_port=7860, show_error=True, inbrowser=True, css=CUSTOM_CSS,
                theme=gr.themes.Soft(primary_hue="green"),
                head=FORCE_LIGHT + FONTS)

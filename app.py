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
COLORS = ["#dc2626", "#2563eb", "#d97706"]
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
        note = ('<div class="warn">⚠️ মডেল এই ছবি নিয়ে নিশ্চিত নয়। একজন মানুষ দিয়ে যাচাই করুন।'
                '<br><span class="en">The model is not confident about this photo. Please have a person check it.</span></div>')
    bars = "".join(
        f'<div class="row"><div class="name">{CLASSES[i][0]} <span class="en">{CLASSES[i][1]}</span></div>'
        f'<div class="track"><div style="width:{float(probs[i]) * 100:.1f}%;background:{COLORS[i]}"></div></div>'
        f'<div class="val">{pct(float(probs[i]))}%</div></div>' for i in range(3))
    return f"""
<div class="card" style="border-left:6px solid {COLORS[idx]}">
  <div class="kicker">ছবিতে প্রধানত দেখা যাচ্ছে <span class="en">· Mainly shows</span></div>
  <div class="cls" style="color:{COLORS[idx]}">{bn}</div>
  <div class="cls-en">{en}</div>
  <div class="desc">{desc_bn}<br><span class="en">{desc_en}</span></div>
  <div class="conf">মডেল কতটা নিশ্চিত <span class="en">· Confidence</span>: <b>{pct(p)}%</b></div>
  {note}
  <div class="bars"><div class="kicker">তিনটি শ্রেণির সম্ভাবনা <span class="en">· Chance for each category</span></div>{bars}</div>
</div>"""


def analyze_image(pil_image):
    if pil_image is None:
        return '<div class="card">⬅️ আগে একটি ছবি দিন। <span class="en">Please add a photo first.</span></div>', None, ""
    pv = predictor.transform(pil_image.convert("RGB")).unsqueeze(0).to(DEVICE)
    _, probs, heatmap = classify_with_gradcam(pv)
    return result_card(probs), heatmap, ""   # clears text from an earlier photo


def make_text(pil_image):
    if pil_image is None:
        return "আগে একটি ছবি দিন। / Please add a photo first."
    pv = predictor.transform(pil_image.convert("RGB")).unsqueeze(0).to(DEVICE)
    return generate_caption(pv, BEAM)   # shown exactly as generated, never edited


# ─────────────────────────────────────────────────────────────
# 3.  Gradio UI (green and white, Bengali first with English underneath)
# ─────────────────────────────────────────────────────────────
CUSTOM_CSS = """
html, body, gradio-app, .gradio-container { background:#eef6f0 !important; }
body, .gradio-container { color:#111827 !important;
  font-family:'Noto Sans Bengali','Nirmala UI','Segoe UI',sans-serif !important; }
.gradio-container { max-width:1600px !important; margin:auto;
  --block-label-text-color:#14532d; --block-title-text-color:#14532d; --body-text-color-subdued:#374151;
  --color-accent:#15803d; --link-text-color:#15803d; }
.en { color:#4b5563; font-size:.85em; }
#hero { text-align:center; padding:10px; background:#14532d; border-radius:12px; }
#hero h1 { font-size:1.8rem; margin:0; color:#fff; }
#hero .sub { font-size:1.15rem; margin:2px 0 0; color:#fff; }
#hero .en { color:#d1fae5; }
.step { background:#15803d; color:#fff; border-radius:8px; padding:8px 14px; font-size:1.1rem; font-weight:700; }
.step .en { color:#dcfce7; font-weight:400; }
.gradio-container .box3 { background:#fff !important; border:2px solid #bbd5c4 !important; border-radius:12px !important; padding:10px !important; }
.card { background:#fff; color:#111827; border:1px solid #bbd5c4; border-radius:10px; padding:14px 18px; font-size:1.05rem; }
.kicker { color:#374151; font-size:.95rem; }
.cls { font-size:1.9rem; font-weight:700; line-height:1.3; }
.cls-en { font-size:1.05rem; color:#1f2937; margin-bottom:6px; }
.desc { margin:4px 0 8px; }
.conf { font-size:1.15rem; }
.warn { margin-top:10px; background:#fef3c7; border:1px solid #d97706; border-radius:8px; padding:8px 12px; }
.bars { margin-top:12px; border-top:1px solid #d1e7d9; padding-top:10px; }
.card .row { display:flex; align-items:center; gap:10px; margin-top:6px; font-size:.98rem; }
.card .row .name { width:52%; }
.card .row .track { flex:1; height:10px; background:#e5e7eb; border-radius:6px; overflow:hidden; }
.card .row .track div { height:100%; }
.card .row .val { width:56px; text-align:right; font-weight:700; }
.legend { font-size:.95rem; line-height:1.6; color:#111827; }
.note { background:#fff; color:#111827; border:1px solid #bbd5c4; border-left:5px solid #15803d; border-radius:10px;
  padding:12px 18px; font-size:.95rem; line-height:1.7; }
#run-btn { font-size:1.15rem !important; background:#15803d !important; color:#fff !important; border:none !important; }
#run-btn:hover { background:#14532d !important; }
.gradio-container .accordion, .gradio-container .block.accordion { border:1px solid #bbd5c4 !important; }
"""

HERO = """
<div id="hero">
  <h1>DRISHTI-Bn</h1>
  <div class="sub">দুর্যোগের ছবি দেখে তিন ধরনের তথ্য চেনার একটি গবেষণা মডেল</div>
  <div class="en">A research model that sorts disaster photos into three humanitarian categories</div>
</div>"""

LEGEND = """
<div class="legend">🔴 <b>লাল / হলুদ</b>: যে অংশ সিদ্ধান্তে সবচেয়ে বেশি প্রভাব ফেলেছে &nbsp; 🔵 <b>নীল</b>: কম প্রভাব<br>
<span class="en">Red / yellow: parts that influenced the decision most · Blue: little influence.
This shows where the model looked, not whether its answer is right.</span></div>"""

NOTE = """
<div class="note"><b>⚠️ জেনে রাখুন <span class="en">· Please note</span></b><br>
• এটি একটি স্নাতক গবেষণার ডেমো, জরুরি সেবার কাজে ব্যবহারের জন্য নয়।
<span class="en">This is a research demo, not a tool for emergency use.</span><br>
• মডেলটি মূলত ২০১৭ সালের আমেরিকা ও ক্যারিবীয় অঞ্চলের ঘূর্ণিঝড়ের ছবিতে শেখানো, তাই বাংলাদেশের ছবিতে ভুল হতে পারে।
<span class="en">It was trained mostly on 2017 hurricane photos from the US and the Caribbean.</span><br>
• দুর্যোগের ছবি না দিলেও মডেল তিনটির একটি বেছে নেবে।
<span class="en">It always picks one of the three categories, even for a photo that is not about a disaster.</span><br>
• "ক্ষতিগ্রস্ত মানুষ" শ্রেণিতে মডেল সবচেয়ে বেশি ভুল করে।
<span class="en">"Affected People" is the category with the most mistakes.</span></div>"""

with gr.Blocks(title="DRISHTI-Bn Demo") as demo:
    gr.HTML(HERO)
    with gr.Row(equal_height=False):
        with gr.Column(min_width=340, elem_classes="box3"):
            gr.HTML('<div class="step">① দুর্যোগের ছবি দিন <span class="en">· Add a disaster photo</span></div>')
            image_input = gr.Image(type="pil", show_label=False, height=320, sources=["upload", "clipboard"])
            run_btn = gr.Button("② ছবিটি বিশ্লেষণ করুন  ·  Analyze", variant="primary", elem_id="run-btn")
            if EXAMPLES:
                gr.Examples(EXAMPLES, inputs=image_input,
                            label="নমুনা ছবি, ক্লিক করে বেছে নিন / Sample photos (click one, then Analyze)")
        with gr.Column(min_width=340, elem_classes="box3"):
            gr.HTML('<div class="step">③ ফলাফল <span class="en">· Result</span></div>')
            card_out = gr.HTML('<div class="card">ফলাফল এখানে দেখা যাবে। <span class="en">The result will appear here.</span></div>')
        with gr.Column(min_width=340, elem_classes="box3"):
            gr.HTML('<div class="step">মডেল ছবির কোথায় দেখেছে <span class="en">· Where it looked</span></div>')
            cam_out = gr.Image(show_label=False, height=320, interactive=False)
            gr.HTML(LEGEND)

    with gr.Accordion("🧪 গবেষণার পরীক্ষামূলক অংশ: স্বয়ংক্রিয় বাংলা লেখা  ·  Experimental: generated Bengali text",
                      open=False):
        gr.Markdown("মডেলের দ্বিতীয় অংশ ছবির জন্য বাংলা লেখা তৈরি করার চেষ্টা করে। এটি অনুবাদ করা টুইট থেকে শিখেছে, "
                    "তাই ছবির বর্ণনা না দিয়ে টুইটের মতো লেখা (হ্যাশট্যাগ, লিংকের অংশ, ঘূর্ণিঝড়ের নাম) তৈরি করে। "
                    "থিসিসে এটি একটি নেতিবাচক ফলাফল হিসেবে দেখানো হয়েছে। লেখাটি কোনো পরিবর্তন ছাড়াই দেখানো হয়।\n\n"
                    "<span class='en'>The second part of the model tries to write Bengali text for the photo. It learned "
                    "from translated tweets, so it produces tweet-like text (hashtags, link fragments, hurricane names) "
                    "instead of describing the photo. The thesis reports this as a negative result. "
                    "The text is shown exactly as generated.</span>")
        text_btn = gr.Button("লেখা তৈরি করুন  ·  Generate text")
        text_out = gr.Textbox(label="মডেলের তৈরি লেখা (অপরিবর্তিত) / Generated text (unedited)",
                              lines=3, interactive=False)

    with gr.Accordion("ℹ️ মডেল সম্পর্কে  ·  About the model", open=False):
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
                head=FORCE_LIGHT)

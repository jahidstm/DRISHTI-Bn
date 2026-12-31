"""
Phase 4.1 — Build Author-Free Calibration Quiz & Blind Labelling Package (v2)
=============================================================================
Generates two self-contained, offline-ready HTML tools under data/bd_external/:

  1. BD_calibration_quiz_v2.html (~1.5 MB)
     18 hand-verified CrisisMMD training-pool photographs (6 SD, 6 HR, 6 AP)
     with ZERO overlap with the 325 Bangladeshi external test images.
     Provides instant bilingual (Bengali + English) feedback explaining the
     HR > AP > SD priority rule and directly addressing the v1 HR->AP drift.

  2. BD_labelling_tool_v2.html (~20 MB)
     Blind independent labelling interface for the 325 verified Bangladeshi
     disaster photographs (shuffled deterministically with seed=42 so sequential
     event shots do not induce inertia; auto-saved in localStorage; exports
     labels_v2_<name>.csv).

Also writes an audit manifest for the Q2 paper:
  results/q2_upgrade/phase4/bd_calibration_manifest.json

Usage:
  python src/q2_bd_calibration_pkg.py
  python src/q2_bd_calibration_pkg.py --all-419   # optional: include all 419 candidates
"""

import argparse
import base64
import io
import json
import os
import sys
import numpy as np
import pandas as pd
from PIL import Image

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR = os.path.join(ROOT, "data", "processed")
BD_CSV = os.path.join(ROOT, "bd_external", "bd_labels.csv")
BD_IMG_DIR = os.path.join(ROOT, "data", "bd_external", "images")
OUT_HTML_DIR = os.path.join(ROOT, "data", "bd_external")
OUT_MANIFEST = os.path.join(ROOT, "results", "q2_upgrade", "phase4", "bd_calibration_manifest.json")

# 18 visually verified CrisisMMD TRAIN-split calibration anchors (0% overlap with BD test set)
CALIBRATION_ANCHORS = [
    # --- 6 Severe Damage (SD) ---
    {
        "cid": "CAL-01",
        "path": "Severe_Damage/907252873565757441_0.jpg",
        "label": "SD",
        "why_bn": "ধসে পড়া দেয়াল ও অবকাঠামোর ক্ষতি ছবির মূল বিষয় — কোনো উদ্ধারকারী বা দুর্গত মানুষ নেই।",
        "why_en": "Collapsed brick wall and structural damage are the sole focus.",
    },
    {
        "cid": "CAL-02",
        "path": "Severe_Damage/929169830372151296_0.jpg",
        "label": "SD",
        "why_bn": "বিধ্বস্ত বাড়িঘর ও উপড়ে পড়া গাছই মূল বিষয়; দূরে ছোট একজন মানুষ থাকলেও ফোকাস ক্ষয়ক্ষতিতে (Priority 3)।",
        "why_en": "Destroyed homes and uprooted trees dominate the scene despite a tiny distant person.",
    },
    {
        "cid": "CAL-03",
        "path": "Severe_Damage/905830340975058944_0.jpg",
        "label": "SD",
        "why_bn": "রাস্তার পাশে জমে থাকা ধ্বংসস্তূপ ও নষ্ট আসবাবপত্র — স্পষ্ট অবকাঠামো ও সম্পত্তির ক্ষয়ক্ষতি।",
        "why_en": "Piles of storm debris and damaged household property lining a street.",
    },
    {
        "cid": "CAL-04",
        "path": "Severe_Damage/901809537828696064_0.jpg",
        "label": "SD",
        "why_bn": "ঝড়ে ভেঙে পড়া স্থাপনা ও ছাদ — সরাসরি অবকাঠামোগত ক্ষয়ক্ষতি।",
        "why_en": "Collapsed building canopy and severe structural failure.",
    },
    {
        "cid": "CAL-05",
        "path": "Severe_Damage/909395278519775232_0.jpg",
        "label": "SD",
        "why_bn": "পানিতে ডুবে থাকা রাস্তা, বেড়া ও এলাকা — কোনো মানুষ বা উদ্ধারকাজ দেখা যাচ্ছে না।",
        "why_en": "Submerged road and residential fencing under deep floodwater.",
    },
    {
        "cid": "CAL-06",
        "path": "Severe_Damage/904484344156311552_0.jpg",
        "label": "SD",
        "why_bn": "বন্যার পানিতে ডুবে থাকা বেড়া ও ভেঙে পড়া গাছ — অবকাঠামো ও পরিবেশের ক্ষয়ক্ষতি।",
        "why_en": "Flooded perimeter fence and fallen tree debris.",
    },
    # --- 6 Humanitarian Rescue (HR) — explicitly drills HR > AP rule ---
    {
        "cid": "CAL-07",
        "path": "Humanitarian_Rescue/870835871129513984_1.jpg",
        "label": "HR",
        "why_bn": "গুরুত্বপূর্ণ সীমারেখা (HR vs AP): ছবিতে দুর্গত মানুষ থাকলেও ইউনিফর্ম পরা উদ্ধারকর্মী সরাসরি তাঁকে সাহায্য করছেন — তাই Priority 1 অনুযায়ী HR!",
        "why_en": "Key HR vs AP rule: an affected survivor is visible, but uniformed rescue personnel are actively assisting -> HR.",
    },
    {
        "cid": "CAL-08",
        "path": "Humanitarian_Rescue/870845845133971456_0.jpg",
        "label": "HR",
        "why_bn": "নৌবাহিনীর উদ্ধারকারী নৌকায় ত্রাণ ও উদ্ধার কার্যক্রম চলছে — স্পষ্ট HR।",
        "why_en": "Navy rescue boat transporting relief supplies and personnel in floodwater -> HR.",
    },
    {
        "cid": "CAL-09",
        "path": "Humanitarian_Rescue/872051180549152769_0.jpg",
        "label": "HR",
        "why_bn": "গুরুত্বপূর্ণ সীমারেখা (HR vs AP): দুর্গত শিশু সামনে থাকলেও ইউনিফর্মধারী কর্মীরা ত্রাণ/খাবার বিতরণ করছেন — সক্রিয় ত্রাণ বিতরণ দেখা গেলেই HR!",
        "why_en": "Key HR vs AP rule: even though an affected child is in front, uniformed staff are actively distributing relief -> HR.",
    },
    {
        "cid": "CAL-10",
        "path": "Humanitarian_Rescue/901817961610174464_1.jpg",
        "label": "HR",
        "why_bn": "লাইফ-জ্যাকেট পরা উদ্ধারকর্মীরা গাড়িতে করে মানুষজনকে নিরাপদ স্থানে সরিয়ে নিচ্ছেন — সক্রিয় উদ্ধারকাজ (HR)।",
        "why_en": "Emergency responders in life vests evacuating residents inside a rescue truck -> HR.",
    },
    {
        "cid": "CAL-11",
        "path": "Humanitarian_Rescue/907343071905501184_0.jpg",
        "label": "HR",
        "why_bn": "ত্রাণ বিতরণের জন্য মজুদ করা পানীয় জল ও ত্রাণসামগ্রীর বিশাল স্তূপ — ত্রাণ/ডোনেশন কার্যক্রম (HR)।",
        "why_en": "Stacked pallets of donated relief water and humanitarian aid supplies -> HR.",
    },
    {
        "cid": "CAL-12",
        "path": "Humanitarian_Rescue/904433891158757376_0.jpg",
        "label": "HR",
        "why_bn": "হেলমেট পরা উদ্ধারকর্মী কোলে করে শিশুকে বন্যার পানি পার করে আনছেন — সরাসরি উদ্ধারকাজ (HR)।",
        "why_en": "Helmeted rescuer carrying a child through floodwater -> HR.",
    },
    # --- 6 Affected People (AP) — contrasts directly with HR & SD ---
    {
        "cid": "CAL-13",
        "path": "Affected_People/873306605122703360_0.jpg",
        "label": "AP",
        "why_bn": "ক্ষতিগ্রস্ত অস্থায়ী ঘরের ভেতরে বসে থাকা দুর্গত পরিবার — এখানে কোনো উদ্ধারকারী বা ত্রাণ বিতরণ নেই, তাই AP।",
        "why_en": "Displaced family sitting inside a damaged shelter with no active rescuers or relief -> AP.",
    },
    {
        "cid": "CAL-14",
        "path": "Affected_People/909890980027011073_0.jpg",
        "label": "AP",
        "why_bn": "আশ্রয়কেন্দ্রে অবস্থানরত বাস্তুচ্যুত মানুষ — কোনো ত্রাণ বিতরণ কার্যক্রম দেখা যাচ্ছে না, তাই AP।",
        "why_en": "Displaced residents resting in an emergency shelter with no active distribution -> AP.",
    },
    {
        "cid": "CAL-15",
        "path": "Affected_People/901783820453777412_0.jpg",
        "label": "AP",
        "why_bn": "বুক-সমান বন্যার পানিতে আটকে পড়া সাধারণ মানুষ — কোনো উদ্ধারকারী দল নেই, মানুষই মূল বিষয় (AP)।",
        "why_en": "Civilians stranded chest-deep in floodwater on their own -> AP.",
    },
    {
        "cid": "CAL-16",
        "path": "Affected_People/923149294017875968_0.jpg",
        "label": "AP",
        "why_bn": "ধ্বংসস্তূপের সামনে দুই শিশুকে কোলে নিয়ে দুর্গত মা — মানুষই ছবির কেন্দ্রবিন্দু এবং কোনো ত্রাণকর্মী নেই (AP)।",
        "why_en": "Affected mother holding two children in front of storm wreckage, no relief workers -> AP.",
    },
    {
        "cid": "CAL-17",
        "path": "Affected_People/877761736002027520_0.jpg",
        "label": "AP",
        "why_bn": "ঘূর্ণিঝড়ে ক্ষতিগ্রস্ত শিবিরের পাশে শিশু কোলে দুর্গত নারী — ত্রাণ বিতরণকারী নেই, মানুষের দুর্ভোগই মূল বিষয় (AP)।",
        "why_en": "Displaced mother and child next to a damaged camp, no relief workers -> AP.",
    },
    {
        "cid": "CAL-18",
        "path": "Affected_People/909947932723494912_0.jpg",
        "label": "AP",
        "why_bn": "জলমগ্ন রাস্তায় বসে ও দাঁড়িয়ে থাকা দুর্গত বাসিন্দারা — কোনো উদ্ধারকর্মী নেই, তাই AP।",
        "why_en": "Flood-affected residents waiting in a flooded alley without active rescue personnel -> AP.",
    },
]


def img_to_b64(full_path, max_dim=480, quality=82):
    with Image.open(full_path) as im:
        im = im.convert("RGB")
        im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def build_calibration_quiz(out_path):
    # Deterministic interleaved order so annotator sees tricky SD/HR/AP contrasts early
    order = [0, 6, 12, 7, 13, 1, 8, 14, 2, 9, 15, 3, 10, 16, 4, 11, 17, 5]
    quiz_items = []
    for idx in order:
        a = CALIBRATION_ANCHORS[idx]
        fp = os.path.join(PROC_DIR, a["path"])
        assert os.path.exists(fp), f"Missing calibration image: {fp}"
        quiz_items.append({
            "cid": a["cid"],
            "label": a["label"],
            "why_bn": a["why_bn"],
            "why_en": a["why_en"],
            "img": img_to_b64(fp, max_dim=520, quality=84),
        })

    html = r"""<!doctype html><html lang="bn"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ক্যালিব্রেশন অনুশীলন (১৮টি ছবি) — DRISHTI-Bn v2</title>
<style>
:root{--bg:#f5f6f8;--card:#fff;--ink:#1b1f23;--mute:#586069;--line:#d8dee4;--sd:#c0392b;--hr:#1f6fd1;--ap:#d97a00;--ok:#1f883d;--bad:#cf222e}
*{box-sizing:border-box}body{margin:0;font-family:"Noto Sans Bengali","Segoe UI",sans-serif;background:var(--bg);color:var(--ink)}
header{background:#fff;border-bottom:1px solid var(--line);padding:12px 18px;display:flex;gap:14px;align-items:center;flex-wrap:wrap}
header b{font-size:18px}.pill{background:#eef3fb;color:#1f6fd1;padding:4px 10px;border-radius:999px;font-weight:700;font-size:13px}
main{max-width:1120px;margin:16px auto;padding:0 16px;display:grid;grid-template-columns:1fr 390px;gap:16px}
@media(max-width:860px){main{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}
.imgbox{text-align:center}.imgbox img{max-width:100%;max-height:66vh;object-fit:contain;border-radius:6px}
.cid{font-size:18px;font-weight:700;margin-bottom:8px}
.side{display:flex;flex-direction:column;gap:10px}
button{font:inherit;cursor:pointer;border-radius:8px;border:2px solid var(--line);background:#fff;padding:10px 12px;text-align:left}
button.sd{border-color:var(--sd)}button.hr{border-color:var(--hr)}button.ap{border-color:var(--ap)}
button b{display:block;font-size:16px}button span{font-size:12.5px;color:var(--mute)}
.fb{border-radius:8px;padding:12px;font-size:14px;line-height:1.5;display:none}
.fb.ok{display:block;background:#dafbe1;border:1px solid #82e09d;color:#116329}
.fb.bad{display:block;background:#ffebe9;border:1px solid #ff8182;color:#82071e}
.nextbtn{background:#1f6fd1;color:#fff;border:none;text-align:center;font-weight:700;padding:12px;display:none}
.rule{font-size:13px;line-height:1.5;background:#fffbe6;border:1px solid #f0d57a;border-radius:8px;padding:10px 12px}
.done{text-align:center;padding:30px 16px}
</style></head><body>
<header><b>ধাপ ১: ৫ মিনিটের ক্যালিব্রেশন অনুশীলন (১৮টি ছবি)</b><span class="pill" id="prog">১ / ১৮</span><span class="pill" id="score">স্কোর: ০ / ০</span></header>
<main id="app">
 <div class="card imgbox"><div class="cid" id="cid"></div><img id="pic" alt=""></div>
 <div class="side">
  <div class="rule"><b>মনে রাখুন (অগ্রাধিকার ক্রম):</b><br>১. উদ্ধার/ত্রাণ বিতরণ চলছে? → <b>HR</b> *(মানুষ বা ক্ষতি থাকলেও)*<br>২. না হলে: দুর্গত মানুষই মূল বিষয়? → <b>AP</b><br>৩. না হলে: ভাঙা/ডুবে থাকা অবকাঠামো? → <b>SD</b></div>
  <button class="sd" data-l="SD"><b>1 · SD — মারাত্মক ক্ষয়ক্ষতি</b><span>ভাঙা/ডুবে যাওয়া ঘরবাড়ি, রাস্তা, গাছ, গাড়ি</span></button>
  <button class="hr" data-l="HR"><b>2 · HR — উদ্ধার ও ত্রাণ কার্যক্রম</b><span>উদ্ধারকাজ, ত্রাণ বিতরণ, স্বেচ্ছাসেবক, নৌকা/সেনা</span></button>
  <button class="ap" data-l="AP"><b>3 · AP — ক্ষতিগ্রস্ত মানুষ</b><span>পানিতে/আশ্রয়কেন্দ্রে দুর্গত মানুষ (কোনো উদ্ধারকারী নেই)</span></button>
  <div id="fb" class="fb"></div>
  <button id="next" class="nextbtn">পরের ছবি →</button>
 </div>
</main>
<script>
const ITEMS = __QUIZ__;
let i = 0, correct = 0, answered = false;
const $ = s => document.querySelector(s);
function render() {
  if (i >= ITEMS.length) {
    const pass = correct >= 15;
    $("#app").innerHTML = `<div class="card done" style="grid-column:1/-1">
      <h2>ক্যালিব্রেশন সম্পন্ন! আপনার স্কোর: ${correct} / ${ITEMS.length} (${Math.round(100*correct/ITEMS.length)}%)</h2>
      <p style="font-size:16px">${pass ? "✅ দারুণ! আপনি এখন আসল ৩২৫টি ছবির ফাইল (<b>BD_labelling_tool_v2.html</b>) খুলে লেবেলিং শুরু করার জন্য সম্পূর্ণ প্রস্তুত।" : "⚠️ ১৫/১৮-এর নিচে হয়েছে — অনুগ্রহ করে উপরের HR বনাম AP নিয়মটি দেখে আরেকবার অনুশীলন করুন।"}</p>
      <button onclick="location.reload()" style="display:inline-block;background:#1f6fd1;color:#fff;border:none;padding:10px 20px;font-weight:700">আবার অনুশীলন করুন</button>
    </div>`;
    return;
  }
  answered = false;
  const it = ITEMS[i];
  $("#cid").textContent = `${it.cid}  (ছবি ${i+1} / ${ITEMS.length})`;
  $("#pic").src = it.img;
  $("#prog").textContent = `${i+1} / ${ITEMS.length}`;
  $("#score").textContent = `স্কোর: ${correct} / ${i}`;
  $("#fb").className = "fb"; $("#fb").innerHTML = "";
  $("#next").style.display = "none";
}
function pick(choice) {
  if (answered) return;
  answered = true;
  const it = ITEMS[i];
  const ok = choice === it.label;
  if (ok) correct++;
  $("#score").textContent = `স্কোর: ${correct} / ${i+1}`;
  $("#fb").className = "fb " + (ok ? "ok" : "bad");
  $("#fb").innerHTML = `<b>${ok ? "✔ সঠিক!" : "✘ ভুল — সঠিক উত্তর: " + it.label}</b><br>${it.why_bn}<br><span style="font-size:12px;opacity:.85">${it.why_en}</span>`;
  $("#next").style.display = "block";
}
document.querySelectorAll("button[data-l]").forEach(b => b.onclick = () => pick(b.dataset.l));
$("#next").onclick = () => { i++; render(); };
document.addEventListener("keydown", e => {
  if (!answered && {"1":"SD","2":"HR","3":"AP"}[e.key]) pick({"1":"SD","2":"HR","3":"AP"}[e.key]);
  else if (answered && (e.key === "Enter" || e.key === "ArrowRight")) { i++; render(); }
});
render();
</script></body></html>"""

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html.replace("__QUIZ__", json.dumps(quiz_items, ensure_ascii=False)))
    return len(quiz_items), os.path.getsize(out_path)


def build_labelling_tool(out_path, all_419=False):
    df = pd.read_csv(BD_CSV, dtype=str, keep_default_na=False)
    if not all_419:
        df = df[df["final_label"].isin(["SD", "HR", "AP"])].copy()

    # Deterministic shuffle (seed=42) to prevent consecutive-event inertia
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(df))
    df = df.iloc[perm].reset_index(drop=True)

    items = []
    for r in df.itertuples():
        fp = os.path.join(BD_IMG_DIR, r.file)
        assert os.path.exists(fp), f"Missing BD image: {fp}"
        items.append({"id": r.image_id, "f": img_to_b64(fp, max_dim=480, quality=82)})

    html = r"""<!doctype html><html lang="bn"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ধাপ ২: স্বাধীন ছবি লেবেলিং (v2) — বাংলাদেশের দুর্যোগ</title>
<style>
:root{--bg:#f6f6f4;--card:#fff;--ink:#1a1a1a;--mute:#666;--line:#ddd;--sd:#c0392b;--hr:#1f6fd1;--ap:#d97a00;--ex:#777}
*{box-sizing:border-box}body{margin:0;font-family:"Noto Sans Bengali","Segoe UI",sans-serif;background:var(--bg);color:var(--ink)}
header{background:#fff;border-bottom:1px solid var(--line);padding:10px 16px;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
header b{font-size:18px}.bar{flex:1;min-width:160px;height:10px;background:#eee;border-radius:6px;overflow:hidden}
.bar i{display:block;height:100%;background:#2e9d5b;width:0}
main{display:grid;grid-template-columns:1fr 390px;gap:16px;padding:16px;max-width:1300px;margin:auto}
@media(max-width:900px){main{grid-template-columns:1fr}}
.img{background:#fff;border:1px solid var(--line);border-radius:8px;padding:10px;text-align:center}
.img img{max-width:100%;max-height:70vh;object-fit:contain}
.id{font-size:20px;font-weight:700;margin:6px 0}
.side{display:flex;flex-direction:column;gap:10px}
button{font:inherit;cursor:pointer;border-radius:8px;border:1px solid var(--line);background:#fff;padding:10px}
.lab{display:flex;flex-direction:column;align-items:flex-start;text-align:left;border-width:2px;padding:10px 12px}
.lab span{font-size:13px;color:var(--mute)}.lab b{font-size:17px}
.lab.sd{border-color:var(--sd)}.lab.hr{border-color:var(--hr)}.lab.ap{border-color:var(--ap)}.lab.ex{border-color:var(--ex)}
.lab.on.sd{background:#fbe9e7}.lab.on.hr{background:#e7f0fc}.lab.on.ap{background:#fdf1e0}.lab.on.ex{background:#eee}
.nav{display:flex;gap:8px}.nav button{flex:1}
.dl{background:#2e9d5b;color:#fff;border:none;font-weight:700;padding:12px}
.warn{background:#fffbe6;border:1px solid #f0d57a;border-radius:8px;padding:10px 12px;font-size:13px;line-height:1.45}
.hint{font-size:13px;color:var(--mute)}
</style></head><body>
<header><b>স্বাধীন ছবি লেবেলিং (v2)</b><span id="who"></span><div class="bar"><i id="prog"></i></div><span id="cnt"></span></header>
<main>
 <div class="img"><div class="id" id="iid"></div><img id="pic" alt=""><div id="last" class="hint" style="color:#2e9d5b;font-weight:600;min-height:18px"></div><div class="hint">কীবোর্ড: 1 = SD · 2 = HR · 3 = AP · 4 = EX · → বা Enter = পরের · ← = আগের</div></div>
 <div class="side">
  <button class="lab sd" data-l="SD"><b>1 · SD — মারাত্মক ক্ষয়ক্ষতি</b><span>ভাঙা/ডুবে যাওয়া ঘরবাড়ি, রাস্তা, সেতু, গাছ, নষ্ট গাড়ি/নৌকা</span></button>
  <button class="lab hr" data-l="HR"><b>2 · HR — উদ্ধার ও ত্রাণ কার্যক্রম</b><span>উদ্ধারকাজ, ত্রাণ বিতরণ, ত্রাণের লাইন/প্যাকেট, সেনা/স্বেচ্ছাসেবক, মেডিকেল ক্যাম্প</span></button>
  <button class="lab ap" data-l="AP"><b>3 · AP — ক্ষতিগ্রস্ত মানুষ</b><span>পানিতে/আশ্রয়কেন্দ্রে দুর্গত মানুষ (কোনো উদ্ধারকারী বা ত্রাণ বিতরণ নেই)</span></button>
  <button class="lab ex" data-l="EX"><b>4 · EX — বাদ (শুধু জরুরি হলে)</b><span>মানচিত্র, satellite, পোস্টার, অস্পষ্ট বা দুর্যোগ-বহির্ভূত</span></button>
  <div class="nav"><button id="prev">← আগের</button><button id="next">পরের →</button><button id="skip">প্রথম বাকি</button></div>
  <div class="warn"><b>⚠️ HR বনাম AP নিয়ম (সবচেয়ে জরুরি):</b><br>
   • দুর্গত মানুষ ত্রাণ নিচ্ছে / উদ্ধারকর্মী সাহায্য করছে → <b>HR</b><br>
   • দুর্গত মানুষ একা পানিতে বা আশ্রয়কেন্দ্রে (ত্রাণকর্মী নেই) → <b>AP</b><br>
   • ক্ষয়ক্ষতি/ডুবে থাকা এলাকা মূল বিষয় (মানুষ দূরে) → <b>SD</b><br>
   <span class="hint">সম্পূর্ণ একা লেবেল দিন; অন্য কারও উত্তর বা AI ব্যবহার করবেন না।</span>
  </div>
  <button class="dl" id="dl">⬇ ফলাফল ডাউনলোড (শেষে চাপুন)</button>
  <div class="hint">কাজ ব্রাউজারে অটো সেভ হয় — পরে আবার খুললে যেখান থেকে থেমেছিলেন সেখান থেকেই শুরু হবে।</div>
 </div>
</main>
<script>
const ITEMS = __ITEMS__;
const KEY = "bd_labels_q2_v2";
let st = JSON.parse(localStorage.getItem(KEY) || "{}");
st.labels = st.labels || {}; st.i = st.i || 0;
while (!st.name) { st.name = (prompt("আপনার নাম লিখুন (ইংরেজিতে, যেমন Karim):") || "").trim(); }
const save = () => localStorage.setItem(KEY, JSON.stringify(st));
const $ = s => document.querySelector(s);
function show() {
  const it = ITEMS[st.i]; $("#pic").src = it.f; $("#iid").textContent = `${it.id}  (${st.i + 1} / ${ITEMS.length})`;
  document.querySelectorAll(".lab").forEach(b => b.classList.toggle("on", st.labels[it.id] === b.dataset.l));
  const n = Object.keys(st.labels).length;
  $("#cnt").textContent = `${n} / ${ITEMS.length} সম্পন্ন`; $("#prog").style.width = (100 * n / ITEMS.length) + "%";
  $("#who").textContent = "স্বাধীন লেবেলার: " + st.name; save();
}
function go(d) { st.i = Math.max(0, Math.min(ITEMS.length - 1, st.i + d)); $("#last").textContent = ""; show(); }
function label(l) {
  const id = ITEMS[st.i].id; st.labels[id] = l;
  $("#last").textContent = `✔ ${id} → ${l} সেভ হয়েছে — পরের ছবিতে যেতে "পরের →" বা Enter চাপুন`;
  show();
}
document.querySelectorAll(".lab").forEach(b => b.onclick = () => label(b.dataset.l));
$("#prev").onclick = () => go(-1); $("#next").onclick = () => go(1);
$("#skip").onclick = () => { const k = ITEMS.findIndex(x => !st.labels[x.id]); if (k >= 0) { st.i = k; show(); } };
document.addEventListener("keydown", e => {
  const m = {"1": "SD", "2": "HR", "3": "AP", "4": "EX"};
  if (m[e.key]) label(m[e.key]); else if (e.key === "ArrowLeft") go(-1); else if (e.key === "ArrowRight" || e.key === "Enter") go(1);
});
$("#dl").onclick = () => {
  const left = ITEMS.filter(x => !st.labels[x.id]).length;
  if (left && !confirm(`${left}টি ছবি এখনো বাকি। তবুও ডাউনলোড করবেন?`)) return;
  const csv = "image_id,label,labeller\n" + ITEMS.map(x => `${x.id},${st.labels[x.id] || ""},${st.name}`).join("\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob(["\ufeff" + csv], {type: "text/csv"}));
  a.download = `labels_v2_${st.name.replace(/\W+/g, "_")}.csv`; a.click();
};
show();
</script></body></html>"""

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html.replace("__ITEMS__", json.dumps(items, ensure_ascii=False)))
    return len(items), os.path.getsize(out_path), list(df["image_id"].values)


def main():
    ap = argparse.ArgumentParser(description="Build Q2 v2 BD calibration quiz & blind labelling tool")
    ap.add_argument("--all-419", action="store_true", help="Include all 419 candidates instead of the 325 verified BD photos")
    args = ap.parse_args()

    os.makedirs(OUT_HTML_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(OUT_MANIFEST), exist_ok=True)

    quiz_path = os.path.join(OUT_HTML_DIR, "BD_calibration_quiz_v2.html")
    tool_path = os.path.join(OUT_HTML_DIR, "BD_labelling_tool_v2.html")

    n_q, sz_q = build_calibration_quiz(quiz_path)
    n_t, sz_t, img_ids = build_labelling_tool(tool_path, all_419=args.all_419)

    manifest = {
        "calibration_source": "data/processed/ (CrisisMMD grouped_split train split only; 0 overlap with BD external set)",
        "calibration_count": n_q,
        "calibration_by_class": {
            "SD": sum(1 for a in CALIBRATION_ANCHORS if a["label"] == "SD"),
            "HR": sum(1 for a in CALIBRATION_ANCHORS if a["label"] == "HR"),
            "AP": sum(1 for a in CALIBRATION_ANCHORS if a["label"] == "AP"),
        },
        "calibration_anchors": [
            {"cid": a["cid"], "path": a["path"], "label": a["label"]}
            for a in CALIBRATION_ANCHORS
        ],
        "bd_labelling_count": n_t,
        "bd_shuffle_seed": 42,
        "bd_first5_ids": img_ids[:5],
        "target_fleiss_kappa": 0.70,
        "author_excluded": True,
    }
    with open(OUT_MANIFEST, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"[+] Calibration quiz : {quiz_path} ({n_q} CrisisMMD train anchors, {sz_q/1e6:.2f} MB)")
    print(f"[+] Labelling tool   : {tool_path} ({n_t} BD external photos, {sz_t/1e6:.2f} MB)")
    print(f"[+] Audit manifest   : {OUT_MANIFEST}")


if __name__ == "__main__":
    main()

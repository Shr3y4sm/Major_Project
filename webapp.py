"""Custom FastAPI presentation layer for NeuroVista.

The analysis backend remains in :mod:`app`; this module deliberately owns only
HTTP, uploads, result serialization, and the client interface.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import io
import json
import re
import shutil
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image as PILImage
from PIL import ImageDraw as PILImageDraw
import numpy as np

from src.atlas_learning import atlas_learning_figure
from src.learning_simulation import generic_neuroanatomy_figure
from src.surgical_planning import build_preoperative_plan

PROJECT_ROOT = Path(__file__).resolve().parent
ATLAS_TEMPLATE = PROJECT_ROOT / "data" / "atlas" / "MNI152_T1_2mm_brain.nii.gz"
ATLAS_LABELS = PROJECT_ROOT / "data" / "atlas" / "AAL_atlas.nii.gz"

_ANALYSIS_JOBS: dict[str, dict[str, Any]] = {}
_ANALYSIS_RESULTS: dict[str, dict[str, Any]] = {}
_ANALYSIS_LOCK = threading.Lock()
_ANALYSIS_EXECUTOR = ThreadPoolExecutor(
    max_workers=1, thread_name_prefix="neurovista-analysis"
)


def _set_analysis_job(token: str, **updates: Any) -> None:
    with _ANALYSIS_LOCK:
        job = _ANALYSIS_JOBS.get(token)
        if job is not None:
            job.update(updates)


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>NeuroVista — MRI review</title>
<script src="/static/vendor/plotly.min.js"></script>
<style>
:root{--bg:#f5f5f7;--card:#fff;--ink:#1d1d1f;--muted:#6e6e73;--line:#d2d2d7;--blue:#0071e3;--soft:#eef6ff;--radius:22px}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}header{background:rgba(255,255,255,.82);backdrop-filter:blur(18px);border-bottom:1px solid #e7e7e9}.bar{max-width:1280px;margin:auto;padding:16px 24px;display:flex;justify-content:space-between;align-items:center}.brand{font-weight:700;letter-spacing:-.03em}.brand i{display:inline-block;width:9px;height:9px;background:var(--blue);border-radius:50%;margin-right:8px}.tag{font-size:12px;color:var(--muted)}main{max-width:1280px;margin:auto;padding:46px 24px 72px}.intro{max-width:690px;margin:0 0 36px}.eyebrow{color:var(--blue);font-weight:700;font-size:11px;letter-spacing:.1em;text-transform:uppercase}.intro h1{font-size:clamp(34px,5vw,58px);line-height:1.02;letter-spacing:-.055em;margin:9px 0 14px}.intro p{color:var(--muted);font-size:17px;margin:0}.workflow{display:flex;gap:20px;margin-top:28px}.workflow div{border-left:1px solid var(--line);padding-left:13px;font-size:13px;color:var(--muted)}.workflow b{display:block;color:var(--ink);font-size:12px}.grid{display:grid;grid-template-columns:340px 1fr;gap:20px;align-items:start}.panel{background:var(--card);border:1px solid #e1e1e5;border-radius:var(--radius);box-shadow:0 10px 30px rgba(0,0,0,.035)}.source{padding:20px;position:sticky;top:16px}.section-title{font-size:11px;letter-spacing:.1em;color:var(--muted);font-weight:700;text-transform:uppercase;margin:0 0 15px}.ready{background:#f0faf6;border:1px solid #c7eadb;border-radius:13px;padding:10px 12px;font-size:12px;color:#356151;margin-bottom:14px}.ready b{color:var(--ink)}.mode{display:grid;grid-template-columns:1fr 1fr;background:#eeeeF0;padding:4px;border-radius:12px;margin-bottom:14px}.mode label{padding:7px;text-align:center;font-size:13px;border-radius:8px}.mode input{accent-color:var(--blue)}fieldset{border:1px solid var(--line);border-radius:14px;padding:12px;margin:10px 0}legend{font-size:12px;font-weight:700;padding:0 5px}label{display:block;font-size:12px;font-weight:600;margin:9px 0 5px}input[type=file]{display:block;width:100%;font:12px inherit;color:var(--muted);padding:8px;border:1px dashed #b7c5d8;border-radius:10px;background:#fbfdff}details{border:1px solid #c9dcf3;background:var(--soft);border-radius:14px;padding:11px 12px;margin-top:12px}summary{cursor:pointer;font-weight:700;font-size:13px}details p{font-size:12px;color:var(--muted);margin:8px 0}input[type=checkbox]{accent-color:var(--blue)}.check{display:flex;gap:8px;font-weight:500;color:var(--ink);line-height:1.3}.check input{margin-top:2px}.primary{width:100%;border:0;border-radius:999px;background:var(--blue);color:white;font-weight:700;padding:13px;margin-top:16px;cursor:pointer}.primary:hover{background:#0077ed}.note{font-size:11px;color:var(--muted);margin:10px 0 0}.review{padding:28px;min-height:700px}.empty{display:grid;place-items:center;min-height:580px;text-align:center;color:var(--muted)}.empty strong{display:block;color:var(--ink);font-size:20px;margin-bottom:6px}.hidden{display:none!important}.status{padding:12px 14px;border-radius:12px;background:#eff6ff;color:#174a7e;margin-bottom:16px}.error{background:#fff1f1;color:#9b1c1c}.metrics{line-height:1.65}.tabs{display:flex;gap:20px;border-bottom:1px solid var(--line);margin-top:22px}.tab{padding:11px 1px;color:var(--muted);border:0;background:transparent;font:600 13px inherit;cursor:pointer}.tab.active{color:var(--blue);border-bottom:2px solid var(--blue)}.view{padding-top:18px}.plot{width:100%;min-height:510px}.surgical{background:#202023;border-radius:18px;padding:24px;color:#f5f5f7}.surgical h2{margin:5px 0;font-size:28px;letter-spacing:-.03em}.surgical p{color:#c6c6cc}.surgical .metrics{color:#e9e9ed}.downloads a{display:inline-block;margin:7px 8px 0 0;padding:8px 12px;border:1px solid var(--line);border-radius:999px;color:var(--blue);text-decoration:none;font-size:12px}@media(max-width:850px){main{padding:28px 16px}.grid{grid-template-columns:1fr}.source{position:static}.workflow{gap:10px}.intro h1{font-size:38px}}
</style></head><body><header><div class="bar"><div class="brand"><i></i>NeuroVista</div><div class="tag">MRI review workspace</div></div></header><main><section class="intro"><div class="eyebrow">Clinical review</div><h1>Clarity before the next decision.</h1><p>Review a complete brain MRI study, inspect the draft segmentation, and prepare a concise export for the care team.</p><div class="workflow"><div><b>01 · Import</b>Complete MRI study</div><div><b>02 · Analyse</b>Draft segmentation</div><div><b>03 · Review</b>Verify and export</div></div></section><div class="grid"><form class="panel source" id="study"><p class="section-title">Study input</p><div class="ready"><b>Analysis ready</b><br>Pretrained BraTS model available locally.</div><div class="mode"><label><input type="radio" name="mode" value="nifti" checked> NIfTI</label><label><input type="radio" name="mode" value="dicom"> DICOM ZIP</label></div><div id="nifti"><fieldset><legend>Required MRI sequences</legend><label>T1<input required type="file" name="t1" accept=".nii,.nii.gz"></label><label>T1ce<input required type="file" name="t1ce" accept=".nii,.nii.gz"></label><label>T2<input required type="file" name="t2" accept=".nii,.nii.gz"></label><label>FLAIR<input required type="file" name="flair" accept=".nii,.nii.gz"></label></fieldset></div><div id="dicom" class="hidden"><fieldset><legend>DICOM study</legend><label>DICOM ZIP<input type="file" name="dicom_zip" accept=".zip"></label><label class="check"><input type="checkbox" name="anonymize" checked>Strip patient identifiers before local processing</label></fieldset></div><details><summary>Add surgical planning data</summary><p>Optional review candidates only. No trajectory or distance is generated.</p><label>TOF-MRA / CTA<input type="file" name="vascular" accept=".nii,.nii.gz"></label><details><summary>Diffusion MRI</summary><label>DWI<input type="file" name="dwi" accept=".nii,.nii.gz"></label><label>b-values<input type="file" name="bval" accept=".bval,.txt"></label><label>b-vectors<input type="file" name="bvec" accept=".bvec,.txt"></label><label class="check"><input type="checkbox" name="same_patient">Same patient and pre-operative session</label></details></details><button class="primary">Run analysis</button><p class="note">Research review only — clinician verification required.</p></form><section class="panel review"><div id="message" class="hidden"></div><div id="empty" class="empty"><div><strong>Ready when your study is.</strong>Upload a complete MRI study to begin review.</div></div><div id="results" class="hidden"><div id="metrics" class="metrics"></div><nav class="tabs"><button class="tab active" data-view="surface">3D surface</button><button class="tab" data-view="mpr">MPR viewer</button><button class="tab" data-view="planning">Surgical review</button></nav><div class="view" id="surface"><div id="surface-plot" class="plot"></div></div><div class="view hidden" id="mpr"><div id="mpr-plot" class="plot"></div></div><div class="view hidden" id="planning"><div class="surgical"><div class="eyebrow">Pre-operative review</div><h2>Plan around what matters.</h2><div id="planning-summary" class="metrics"></div><div id="planning-plot" class="plot"></div></div></div><div class="downloads" id="downloads"></div></div></section></div></main><script>
const q=s=>document.querySelector(s),qa=s=>document.querySelectorAll(s);qa('input[name=mode]').forEach(x=>x.onchange=()=>{q('#nifti').classList.toggle('hidden',x.value!=='nifti'||!x.checked);q('#dicom').classList.toggle('hidden',x.value!=='dicom'||!x.checked)});qa('.tab').forEach(b=>b.onclick=()=>{qa('.tab').forEach(x=>x.classList.remove('active'));qa('.view').forEach(x=>x.classList.add('hidden'));b.classList.add('active');q('#'+b.dataset.view).classList.remove('hidden')});function text(s){return (s||'').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/\n/g,'<br>')}q('#study').onsubmit=async e=>{e.preventDefault();const f=new FormData(e.target),msg=q('#message');msg.className='status';msg.textContent='Analysing the MRI study…';q('#empty').classList.add('hidden');try{const r=await fetch('/api/analyse',{method:'POST',body:f}),d=await r.json();if(!r.ok)throw Error(d.detail||'Analysis failed');msg.classList.add('hidden');q('#results').classList.remove('hidden');q('#metrics').innerHTML=text(d.metrics);q('#planning-summary').innerHTML=text(d.planning);Plotly.react('surface-plot',d.surface.data,d.surface.layout,{responsive:true});Plotly.react('mpr-plot',d.mpr.data,d.mpr.layout,{responsive:true});Plotly.react('planning-plot',d.surgical.data,d.surgical.layout,{responsive:true});q('#downloads').innerHTML=d.downloads.map(x=>`<a href="/api/download/${d.token}/${x.name}">${x.name}</a>`).join('')}catch(err){msg.className='status error';msg.textContent=err.message}};
</script></body></html>"""

SURGICAL_INPUTS = """<details><summary>Add surgical mapping layers</summary>
<p>Upload same-patient, pre-operative, clinician-derived masks. The app reports
geometry for review; it does not generate a surgical route.</p>
<label>TOF-MRA / CTA source image<input type="file" name="vascular" accept=".nii,.nii.gz"></label>
<label>Registered vessel mask<input type="file" name="vessel_mask" accept=".nii,.nii.gz"></label>
<label>Registered white-matter tract mask<input type="file" name="tract_mask" accept=".nii,.nii.gz"></label>
<label>Registered functional cortex map<input type="file" name="functional_mask" accept=".nii,.nii.gz"></label>
<details><summary>Diffusion source data</summary><label>DWI<input type="file" name="dwi" accept=".nii,.nii.gz"></label>
<label>b-values<input type="file" name="bval" accept=".bval,.txt"></label>
<label>b-vectors<input type="file" name="bvec" accept=".bvec,.txt"></label></details>
<label class="check"><input type="checkbox" name="same_patient">I confirm planning data is from the same patient and pre-operative session</label></details>"""
PAGE = re.sub(r'<details><summary>Add surgical planning data</summary>.*?</details></details>',
              SURGICAL_INPUTS, PAGE, count=1)
PAGE = PAGE.replace(
    '<button class="tab" data-view="planning">Surgical review</button>',
    '<button class="tab" data-view="planning">Surgical review</button>'
    '<button class="tab" data-view="learning">Learning simulation</button>')
PAGE = PAGE.replace(
    '<div class="downloads" id="downloads"></div>',
    '<div class="view hidden" id="learning"><div class="surgical">'
    '<div class="eyebrow">Educational anatomy projection</div><h2>See the lesion in anatomical context.</h2>'
    '<p>The patient tumour is affine-registered to a labelled MNI anatomy atlas for '
    'learning and discussion. It is not a navigation transform, a patient-specific '
    'vessel map, or a clearance measurement.</p>'
    '<div id="learning-summary" class="metrics"></div>'
    '<div id="learning-plot" class="plot"></div></div></div>'
    '<div class="downloads" id="downloads"></div>')
PAGE = PAGE.replace(
    "Plotly.react('planning-plot',d.surgical.data,d.surgical.layout,{responsive:true});",
    "Plotly.react('planning-plot',d.surgical.data,d.surgical.layout,{responsive:true});"
    "q('#learning-summary').innerHTML=report(d.learning_summary);"
    "Plotly.react('learning-plot',d.learning.data,d.learning.layout,{responsive:true});")
PAGE = PAGE.replace("</style>", """
.metrics h3{margin:20px 0 10px;font-size:18px;letter-spacing:-.02em;color:#1d1d1f}.metrics h3:first-child{margin-top:0}
.atlas-note{margin:22px 0 8px!important;padding:10px 12px;border-left:3px solid #a78bfa;background:#30283a;border-radius:0 9px 9px 0;color:#ede9fe!important;font-size:12px}
.metrics table{width:100%;border-collapse:separate;border-spacing:0;border:1px solid #e1e1e5;border-radius:13px;overflow:hidden;margin:12px 0}
.metrics th{background:#f7f7f8;text-align:left;font-size:12px;color:#6e6e73;padding:10px 12px}.metrics td{padding:11px 12px;border-top:1px solid #ececef}.metrics th:last-child,.metrics td:last-child{text-align:right;font-variant-numeric:tabular-nums}
.metrics blockquote{margin:12px 0;padding:10px 13px;border-left:3px solid #0071e3;background:#f3f8ff;border-radius:0 10px 10px 0;color:#38485d;font-size:13px}.metrics hr{border:0;border-top:1px solid #e1e1e5;margin:22px 0}.metrics p{margin:10px 0;color:#4a4a4f}
</style>""")
PAGE = PAGE.replace(
    "function text(s){return (s||'').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/\\n/g,'<br>')}",
    """function esc(s){return String(s||'').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')}
function inline(s){return esc(s).replace(/\\*\\*(.*?)\\*\\*/g,'<strong>$1</strong>')}
function report(s){const l=String(s||'').split('\\n');let h='',i=0;while(i<l.length){const x=l[i];if(!x.trim()){i++;continue}if(x.startsWith('### ')){h+=`<h3>${inline(x.slice(4))}</h3>`;i++;continue}if(x==='---'){h+='<hr>';i++;continue}if(x.startsWith('> ')){let b=[];while(i<l.length&&l[i].startsWith('> ')){b.push(l[i].slice(2));i++}h+=`<blockquote>${inline(b.join(' '))}</blockquote>`;continue}if(x.startsWith('|')){const rows=[];while(i<l.length&&l[i].startsWith('|')){if(!/^\\|[- :|]+\\|$/.test(l[i]))rows.push(l[i].split('|').slice(1,-1).map(v=>v.trim()));i++}if(rows.length){h+='<table><thead><tr>'+rows[0].map(v=>`<th>${inline(v)}</th>`).join('')+'</tr></thead><tbody>'+rows.slice(1).map(r=>'<tr>'+r.map(v=>`<td>${inline(v)}</td>`).join('')+'</tr>').join('')+'</tbody></table>'}continue}let p=[];while(i<l.length&&l[i].trim()&&!l[i].startsWith('### ')&&!l[i].startsWith('> ')&&!l[i].startsWith('|')&&l[i]!=='---'){p.push(l[i]);i++}h+=`<p>${inline(p.join(' '))}</p>`}return h}""")
PAGE = PAGE.replace("q('#metrics').innerHTML=text(d.metrics);q('#planning-summary').innerHTML=text(d.planning);",
                    "q('#metrics').innerHTML=report(d.metrics);q('#planning-summary').innerHTML=report(d.planning);")
PAGE = PAGE.replace("</style>", """
.mpr-panes{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}
.mpr-pane h3{margin:0 0 8px;font-size:15px}
.mpr-pane img{display:block;width:100%;height:390px;object-fit:contain;background:#050505}
.mpr-controls{display:flex;align-items:center;gap:10px;margin-top:8px}
.mpr-controls input[type=range]{flex:1;min-width:0}
.mpr-controls output{min-width:58px;text-align:right;font-size:12px;color:#6e6e73}
@media(max-width:850px){.mpr-panes{grid-template-columns:1fr}}
</style>""")
PAGE = PAGE.replace(
    '<div class="view hidden" id="mpr"><div id="mpr-plot" class="plot"></div></div>',
    """<div class="view hidden" id="mpr"><div class="mpr-panes">
<section class="mpr-pane"><h3>Axial</h3><img id="mpr-axial" alt="Axial MRI slice">
<div class="mpr-controls"><input type="range" id="slider-axial" min="0" max="0" value="0" disabled>
<output id="label-axial">0 / 0</output></div></section>
<section class="mpr-pane"><h3>Sagittal</h3><img id="mpr-sagittal" alt="Sagittal MRI slice">
<div class="mpr-controls"><input type="range" id="slider-sagittal" min="0" max="0" value="0" disabled>
<output id="label-sagittal">0 / 0</output></div></section>
<section class="mpr-pane"><h3>Coronal</h3><img id="mpr-coronal" alt="Coronal MRI slice">
<div class="mpr-controls"><input type="range" id="slider-coronal" min="0" max="0" value="0" disabled>
<output id="label-coronal">0 / 0</output></div></section>
</div></div>""")
PAGE = PAGE.replace(
    "Plotly.react('mpr-plot',d.mpr.data,d.mpr.layout,{responsive:true});",
    "renderMpr(d);")
PAGE = PAGE.replace(
    "q('#study').onsubmit",
    """function renderMpr(d){for(const axis of ['axial','sagittal','coronal']){
const config=d.mpr[axis],img=q(`#mpr-${axis}`),slider=q(`#slider-${axis}`),label=q(`#label-${axis}`);
slider.max=String(config.length-1);slider.value=String(config.initial);slider.disabled=false;
const update=()=>{img.src=`/api/mpr_slice?token=${encodeURIComponent(d.token)}&axis=${axis}&i=${slider.value}`};
label.textContent=`${slider.value} / ${config.length-1}`;update();let timer;
slider.oninput=()=>{label.textContent=`${slider.value} / ${config.length-1}`;clearTimeout(timer);timer=setTimeout(update,80)};
}}q('#study').onsubmit""")
PAGE = PAGE.replace(
    '<div id="empty" class="empty">',
    """<div id="analysis-loading" class="analysis-loading hidden" aria-hidden="true">
<div class="analysis-progress"></div><div class="analysis-skeleton">
<div class="skeleton-volume"><div class="skeleton-heading"></div><div class="skeleton-table">
<div class="skeleton-table-head"><i></i><i></i></div>
<div class="skeleton-table-row"><i></i><i></i></div>
<div class="skeleton-table-row"><i></i><i></i></div>
<div class="skeleton-table-row"><i></i><i></i></div>
</div></div><div class="skeleton-panes">
<div class="skeleton-pane"><i></i><b></b></div>
<div class="skeleton-pane"><i></i><b></b></div>
<div class="skeleton-pane"><i></i><b></b></div>
</div></div></div><div id="empty" class="empty">""",
    1,
)
PAGE = PAGE.replace("</style>", """
.analysis-loading{width:100%;margin:0 0 22px}
.analysis-progress{height:3px;overflow:hidden;border-radius:99px;background:#e7e7eb}
.analysis-progress:before{content:"";display:block;width:32%;height:100%;background:var(--blue);animation:analysis-progress 1.2s ease-in-out infinite}
@keyframes analysis-progress{from{transform:translateX(-110%)}to{transform:translateX(340%)}}
.analysis-skeleton{margin-top:20px}
.skeleton-heading,.skeleton-table i,.skeleton-pane i,.skeleton-pane b{display:block;background:#e8e8ec;border-radius:6px}
.skeleton-heading{width:34%;height:16px;margin-bottom:12px}
.skeleton-table{border:1px solid #e1e1e5;border-radius:12px;padding:14px}
.skeleton-table-head,.skeleton-table-row{display:grid;grid-template-columns:1fr 2fr;gap:14px;padding:9px 0}
.skeleton-table-head{border-bottom:1px solid #ececef}
.skeleton-table i{height:11px}
.skeleton-panes{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin-top:22px}
.skeleton-pane i{height:12px;width:42%;margin-bottom:9px}
.skeleton-pane b{height:210px;border-radius:10px}
@media(max-width:850px){.skeleton-panes{grid-template-columns:1fr}.skeleton-pane b{height:180px}}
@media(prefers-reduced-motion:reduce){.analysis-progress:before{animation:none;width:100%}}
</style>""")
_analysis_handler_start = PAGE.index("q('#study').onsubmit=async e=>")
_analysis_handler_end = PAGE.index("</script>", _analysis_handler_start)
PAGE = (
    PAGE[:_analysis_handler_start]
    + """function clearResults(){
q('#results').classList.add('hidden');q('#metrics').replaceChildren();
q('#planning-summary').replaceChildren();q('#learning-summary').replaceChildren();
q('#downloads').replaceChildren();
for(const id of ['surface-plot','planning-plot','learning-plot']){
const plot=q(`#${id}`);if(plot.data)Plotly.purge(plot);
}
for(const axis of ['axial','sagittal','coronal']){
q(`#mpr-${axis}`).removeAttribute('src');const slider=q(`#slider-${axis}`);
slider.disabled=true;slider.value='0';slider.max='0';q(`#label-${axis}`).textContent='0 / 0';
}}
q('#study').onsubmit=async e=>{
e.preventDefault();const form=e.currentTarget,button=form.querySelector('button.primary');
const msg=q('#message'),started=performance.now();let timer;
clearResults();button.disabled=true;q('#empty').classList.add('hidden');
q('#analysis-loading').classList.remove('hidden');msg.className='status';
msg.textContent='Uploading MRI files… 0.0 s';
timer=setInterval(()=>{msg.textContent=`Uploading MRI files… ${((performance.now()-started)/1000).toFixed(1)} s`},500);
try{
const start=await fetch('/api/analyse',{method:'POST',body:new FormData(form)}),startedJob=await start.json();
if(!start.ok)throw Error(startedJob.detail||'Could not start analysis');
clearInterval(timer);let status;
while(true){
const response=await fetch(`/api/status?token=${encodeURIComponent(startedJob.token)}`),current=await response.json();
if(!response.ok)throw Error(current.detail||'Could not read analysis progress');
status=current;msg.textContent=`${status.stage} · ${status.elapsed.toFixed(1)} s`;
if(status.done){if(status.error)throw Error(status.error);break}
await new Promise(resolve=>setTimeout(resolve,500));
}
const response=await fetch(`/api/result?token=${encodeURIComponent(startedJob.token)}`),d=await response.json();
if(!response.ok)throw Error(d.detail||'Could not load analysis results');
msg.classList.add('hidden');q('#results').classList.remove('hidden');
q('#metrics').innerHTML=report(d.metrics);q('#planning-summary').innerHTML=report(d.planning);
Plotly.react('surface-plot',d.surface.data,d.surface.layout,{responsive:true});renderMpr(d);
Plotly.react('planning-plot',d.surgical.data,d.surgical.layout,{responsive:true});
Plotly.react('learning-plot',d.learning.data,d.learning.layout,{responsive:true});
q('#learning-summary').innerHTML=report(d.learning_summary);
q('#downloads').innerHTML=d.downloads.map(x=>`<a href="/api/download/${d.token}/${x.name}">${x.name}</a>`).join('');
}catch(err){clearResults();q('#empty').classList.add('hidden');msg.className='status error';msg.textContent=err.message}
finally{clearInterval(timer);q('#analysis-loading').classList.add('hidden');button.disabled=false}
};"""
    + PAGE[_analysis_handler_end:]
)


def _mpr_controls(pred_orig: np.ndarray) -> dict[str, dict[str, int]]:
    tumour = pred_orig > 0
    axis_specs = {
        "axial": (pred_orig.shape[2], (0, 1)),
        "sagittal": (pred_orig.shape[0], (1, 2)),
        "coronal": (pred_orig.shape[1], (0, 2)),
    }
    controls = {}
    for axis, (length, reduced_axes) in axis_specs.items():
        counts = np.count_nonzero(tumour, axis=reduced_axes)
        initial = int(np.argmax(counts)) if np.any(counts) else length // 2
        controls[axis] = {"length": int(length), "initial": initial}
    return controls


def create_app(backend: Any) -> FastAPI:
    """Create the standalone custom client using the existing analysis code."""
    api = FastAPI(title="NeuroVista")
    api.mount("/static", StaticFiles(directory=PROJECT_ROOT / "static"), name="static")
    exports: dict[str, dict[str, Path]] = {}
    mpr_opacity = 0.8
    mpr_show_classes = [1, 2, 3]

    @api.get("/", response_class=HTMLResponse)
    def index() -> str:
        return PAGE

    def save(upload: UploadFile | None, directory: Path) -> str | None:
        if upload is None or not upload.filename:
            return None
        target = directory / Path(upload.filename).name
        with target.open("wb") as handle:
            shutil.copyfileobj(upload.file, handle)
        return str(target)

    def run_analysis_job(
        token: str,
        source: str | dict[str, str],
        upload_dir: Path,
        planning_paths: dict[str, str | None],
        anonymize: bool,
        same_patient: bool,
    ) -> None:
        anonymized_zip: Path | None = None
        payload: dict[str, Any] | None = None
        error: Exception | None = None
        try:
            if isinstance(source, str) and anonymize:
                anonymized_zip = Path(backend.anonymize_dicom_zip(source))
                source = str(anonymized_zip)
            result = backend._run_pipeline(
                source, 78, 120, 120, "flair",
                mpr_opacity, mpr_show_classes, 50,
                planning_vascular_path=planning_paths["vascular"],
                planning_dwi_path=planning_paths["dwi"],
                planning_bval_path=planning_paths["bval"],
                planning_bvec_path=planning_paths["bvec"],
                planning_same_patient_confirmed=same_patient,
                mpr_token=token,
                progress_callback=lambda stage: _set_analysis_job(token, stage=stage),
            )
            surface, _mpr, metrics, warnings, _report, downloads, surgical, planning = result
            mpr_arrays = backend.get_mpr_arrays(token)
            if mpr_arrays is None:
                raise RuntimeError("MPR volume cache is unavailable.")
            mpr_controls = _mpr_controls(mpr_arrays[1])
            layer_paths = {
                "Vessels": planning_paths["vessel_mask"],
                "White-matter tracts": planning_paths["tract_mask"],
                "Functional cortex": planning_paths["functional_mask"],
            }
            if any(layer_paths.values()) and not same_patient:
                raise ValueError(
                    "Confirm that planning data is from the same patient and pre-operative session."
                )
            segmentation = next(
                (path for path in downloads
                 if Path(path).name == "segmentation.nii.gz"),
                None,
            )
            learning = generic_neuroanatomy_figure(show_simulated_tumour=False)
            learning_summary = (
                "### Anatomy explorer\n\n"
                "> Patient-to-atlas projection was unavailable for this study. The displayed anatomy "
                "reference is generic and is not patient-specific."
            )
            if segmentation:
                plan_report = Path(segmentation).parent / "preoperative_mapping_review.json"
                plan, _layers, surgical = build_preoperative_plan(
                    segmentation, layer_paths, str(plan_report)
                )
                planning = plan.markdown()
                downloads = [*downloads, str(plan_report)]
                if isinstance(source, dict) and ATLAS_TEMPLATE.is_file() and ATLAS_LABELS.is_file():
                    try:
                        learning, note, learning_summary = atlas_learning_figure(
                            source["t1"], segmentation, str(ATLAS_TEMPLATE), str(ATLAS_LABELS)
                        )
                        learning_summary += (
                            "\n\n> The purple lesion is the model segmentation "
                            "projected into a labelled MNI reference atlas. " + note
                        )
                    except Exception as atlas_error:
                        learning_summary = (
                            "### Anatomy explorer\n\n"
                            "> Atlas projection could not be created for this study ("
                            + str(atlas_error)
                            + "). The generic reference shown is not patient-specific."
                        )
            exports[token] = {
                Path(path).name: Path(path)
                for path in downloads
                if Path(path).is_file()
            }
            payload = {
                "surface": json.loads(surface.to_json()),
                "mpr": mpr_controls,
                "surgical": json.loads(surgical.to_json()),
                "learning": json.loads(learning.to_json()),
                "metrics": metrics + ("\n\n" + warnings if warnings else ""),
                "planning": planning,
                "learning_summary": learning_summary,
                "token": token,
                "downloads": [{"name": name} for name in exports[token]],
            }
        except Exception as exc:
            error = exc

        cleanup_error: Exception | None = None
        try:
            shutil.rmtree(upload_dir)
        except Exception as exc:
            cleanup_error = exc
        if anonymized_zip is not None:
            try:
                anonymized_zip.unlink(missing_ok=True)
            except Exception as exc:
                if cleanup_error is None:
                    cleanup_error = exc
        if error is None:
            error = cleanup_error

        if error is not None:
            _set_analysis_job(token, stage="error", done=True, error=str(error))
            return
        if payload is None:
            _set_analysis_job(
                token, stage="error", done=True,
                error="Analysis finished without producing results.",
            )
            return
        with _ANALYSIS_LOCK:
            _ANALYSIS_RESULTS[token] = payload
            _ANALYSIS_JOBS[token].update(stage="complete", done=True, error=None)

    @api.post("/api/analyse")
    def analyse(
        mode: str = Form("nifti"),
        t1: UploadFile | None = File(None), t1ce: UploadFile | None = File(None),
        t2: UploadFile | None = File(None), flair: UploadFile | None = File(None),
        dicom_zip: UploadFile | None = File(None), vascular: UploadFile | None = File(None),
        dwi: UploadFile | None = File(None), bval: UploadFile | None = File(None),
        bvec: UploadFile | None = File(None), vessel_mask: UploadFile | None = File(None),
        tract_mask: UploadFile | None = File(None), functional_mask: UploadFile | None = File(None),
        anonymize: bool = Form(False),
        same_patient: bool = Form(False),
    ) -> JSONResponse:
        token = uuid.uuid4().hex
        started_at = time.time()
        with _ANALYSIS_LOCK:
            _ANALYSIS_JOBS[token] = {
                "stage": "uploading",
                "done": False,
                "error": None,
                "started_at": started_at,
            }
        upload_dir = Path(tempfile.mkdtemp(prefix="neurovista_upload_"))
        try:
            if mode == "nifti":
                files = {key: save(value, upload_dir) for key, value in {
                    "t1": t1, "t1ce": t1ce, "t2": t2, "flair": flair}.items()}
                if not all(files.values()):
                    raise ValueError("Upload T1, T1ce, T2, and FLAIR to run analysis.")
                source: str | dict[str, str] = files  # type: ignore[assignment]
            else:
                source = save(dicom_zip, upload_dir)
                if not source:
                    raise ValueError("Upload a DICOM ZIP to run analysis.")
            planning_paths = {
                "vascular": save(vascular, upload_dir),
                "dwi": save(dwi, upload_dir),
                "bval": save(bval, upload_dir),
                "bvec": save(bvec, upload_dir),
                "vessel_mask": save(vessel_mask, upload_dir),
                "tract_mask": save(tract_mask, upload_dir),
                "functional_mask": save(functional_mask, upload_dir),
            }
            _ANALYSIS_EXECUTOR.submit(
                run_analysis_job,
                token,
                source,
                upload_dir,
                planning_paths,
                anonymize,
                same_patient,
            )
            return JSONResponse({"token": token}, status_code=202)
        except Exception as exc:  # user-visible validation / inference errors
            shutil.rmtree(upload_dir)
            with _ANALYSIS_LOCK:
                _ANALYSIS_JOBS.pop(token, None)
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.get("/api/status")
    def analysis_status(token: str) -> JSONResponse:
        with _ANALYSIS_LOCK:
            job = _ANALYSIS_JOBS.get(token)
            if job is None:
                raise HTTPException(status_code=404, detail="Analysis job was not found.")
            status = dict(job)
        status["elapsed"] = max(0.0, time.time() - status["started_at"])
        return JSONResponse(status)

    @api.get("/api/result")
    def analysis_result(token: str) -> JSONResponse:
        with _ANALYSIS_LOCK:
            job = _ANALYSIS_JOBS.get(token)
            if job is None:
                raise HTTPException(status_code=404, detail="Analysis job was not found.")
            if not job["done"]:
                raise HTTPException(status_code=409, detail="Analysis is still running.")
            if job["error"] is not None:
                raise HTTPException(status_code=409, detail=str(job["error"]))
            result = _ANALYSIS_RESULTS.get(token)
        if result is None:
            raise HTTPException(status_code=500, detail="Completed analysis has no result.")
        return JSONResponse(result)

    @api.get("/api/mpr_slice")
    def mpr_slice(token: str, axis: str, i: int) -> Response:
        arrays = backend.get_mpr_arrays(token)
        if arrays is None:
            return Response(status_code=404)
        (
            scan_volume, pred_orig, confidence_map, confidence_cutoff,
            axial_diameters,
        ) = arrays

        if axis == "axial":
            index = min(max(i, 0), scan_volume.shape[2] - 1)
            scan_slice = scan_volume[:, :, index]
            pred_slice = pred_orig[:, :, index]
            confidence_slice = (
                None if confidence_map is None else confidence_map[:, :, index]
            )
        elif axis == "sagittal":
            index = min(max(i, 0), scan_volume.shape[0] - 1)
            scan_slice = scan_volume[index, :, :]
            pred_slice = pred_orig[index, :, :]
            confidence_slice = (
                None if confidence_map is None else confidence_map[index, :, :]
            )
        elif axis == "coronal":
            index = min(max(i, 0), scan_volume.shape[1] - 1)
            scan_slice = scan_volume[:, index, :]
            pred_slice = pred_orig[:, index, :]
            confidence_slice = (
                None if confidence_map is None else confidence_map[:, index, :]
            )
        else:
            raise HTTPException(status_code=422, detail="Invalid MPR axis.")

        overlay = backend._overlay_segmentation(
            scan_slice,
            pred_slice,
            opacity=mpr_opacity,
            show_classes=mpr_show_classes,
            confidence_slice=confidence_slice,
            confidence_cutoff=confidence_cutoff,
        )
        image = PILImage.fromarray(overlay)
        if axis == "axial" and axial_diameters:
            draw = PILImageDraw.Draw(image)
            for measurement in axial_diameters.values():
                if measurement is None or measurement.slice_index != index:
                    continue
                draw.line(measurement.major_line, fill=(253, 224, 71), width=2)
                draw.line(
                    measurement.perpendicular_line,
                    fill=(103, 232, 249),
                    width=2,
                )
                midpoint = (
                    (measurement.major_line[0][0]
                     + measurement.major_line[1][0]) / 2,
                    (measurement.major_line[0][1]
                     + measurement.major_line[1][1]) / 2,
                )
                draw.text(
                    midpoint,
                    (f"{measurement.max_diameter_mm:.1f} × "
                     f"{measurement.perpendicular_diameter_mm:.1f} mm"),
                    fill=(255, 255, 255),
                    anchor="mm",
                    stroke_width=2,
                    stroke_fill=(0, 0, 0),
                )
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return Response(
            content=buffer.getvalue(),
            media_type="image/png",
            headers={"Cache-Control": "private, max-age=300"},
        )

    @api.get("/api/download/{token}/{name}")
    def download(token: str, name: str) -> FileResponse:
        path = exports.get(token, {}).get(name)
        if path is None or not path.is_file():
            raise HTTPException(status_code=404, detail="Export is no longer available.")
        return FileResponse(path, filename=name)

    return api

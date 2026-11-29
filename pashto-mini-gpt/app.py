"""Pashto Mini-GPT demo (Gradio).

  python app.py                 # loads every trained model found in out/
  python app.py out/bpe         # start with a specific model
  python app.py --no-browser    # do not open a browser tab
"""
import argparse
import html
import inspect
import re
import sys
import time
import urllib.parse
from pathlib import Path

import gradio as gr
import torch

from data_prep import normalize
from evaluate import load_model
from tok import load_tokenizer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ------------------------------------------------------------------ content
STARTERS = [  # (Pashto start, plain English meaning)
    ("پښتو د افغانستان", "Pashto, of Afghanistan"),
    ("کابل د افغانستان", "Kabul is Afghanistan's"),
    ("پېښور یو ښار دی", "Peshawar is a city"),
    ("افغانستان یو هېواد دی", "Afghanistan is a country"),
    ("د پښتو ژبې", "Of the Pashto language"),
]

PRESETS = {  # name: (temperature, top_k, note)
    "Careful": (0.5, 20, "Sticks to common words. Safer, but it repeats itself more."),
    "Balanced": (0.8, 40, "A mix of common and surprising words."),
    "Wild": (1.1, 100, "Takes risks. More variety, more mistakes."),
}

HELP = """
**It continues text; it does not answer questions.** Give it the start of a sentence and it keeps
writing in the style of the Pashto it was trained on.

**Gold-underlined words are the model's.** Your own start stays plain.

**Expect Pashto-looking words and sentence rhythm, with shaky meaning.** A model this small learns
spelling and common phrases first. Use *Translate to English* to see what it actually says.

**Judge the model with numbers, not only by reading.** Use `evaluate.py` and compare bits per
character between the character-level and BPE models.
"""

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,400;12..96,600;12..96,700&family=Noto+Naskh+Arabic:wght@400;500;600&display=swap');

.gradio-container.gradio-container {
  --ink: #0C1230; --ink-2: #131C4B; --line: #2B3B86;
  --bone: #EFE9DC; --mist: #AAB3D3; --lapis: #1F3B8C; --saffron: #F4B63F; --pomegranate: #E5586B;
  --body-background-fill: var(--ink);
  --background-fill-primary: var(--ink-2);
  --background-fill-secondary: var(--ink-2);
  --block-background-fill: transparent;
  --block-border-color: transparent;
  --block-border-width: 0px;
  --block-shadow: none;
  --block-radius: 20px;
  --block-label-background-fill: transparent;
  --block-label-text-color: var(--mist);
  --block-title-text-color: var(--bone);
  --body-text-color: var(--bone);
  --body-text-color-subdued: var(--mist);
  --border-color-primary: var(--line);
  --border-color-accent: var(--saffron);
  --color-accent: var(--saffron);
  --color-accent-soft: #3a3a52;
  --input-background-fill: #0A1030;
  --input-background-fill-focus: #0A1030;
  --input-border-color: var(--line);
  --input-border-color-focus: var(--saffron);
  --input-radius: 12px;
  --input-shadow: none;
  --input-shadow-focus: 0 0 0 2px rgba(244,182,63,.35);
  --button-primary-background-fill: var(--saffron);
  --button-primary-background-fill-hover: #ffc656;
  --button-primary-text-color: #1a1305;
  --button-primary-border-color: var(--saffron);
  --button-secondary-background-fill: transparent;
  --button-secondary-background-fill-hover: var(--ink-2);
  --button-secondary-text-color: var(--bone);
  --button-secondary-border-color: var(--line);
  --button-large-radius: 12px;
  --button-small-radius: 999px;
  --slider-color: var(--saffron);
  --checkbox-background-color: #0A1030;
  --checkbox-background-color-selected: var(--saffron);
  --checkbox-border-color: var(--line);
  --checkbox-border-color-selected: var(--saffron);
  --checkbox-label-background-fill: transparent;
  --checkbox-label-background-fill-hover: var(--ink-2);
  --checkbox-label-background-fill-selected: var(--saffron);
  --checkbox-label-text-color: var(--bone);
  --checkbox-label-text-color-selected: #1a1305;
  --checkbox-label-border-color: var(--line);
  --checkbox-label-border-color-selected: var(--saffron);
  color-scheme: dark;
  font-family: 'Bricolage Grotesque', 'Segoe UI', system-ui, sans-serif;
  max-width: 1180px !important;
  margin: 0 auto !important;
  background: transparent !important;
}
body, gradio-app {
  background-color: #0C1230 !important;
  background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='72' height='72' viewBox='0 0 72 72'%3E%3Cg fill='none' stroke='%23ffffff' stroke-opacity='.045' stroke-width='1'%3E%3Crect x='18' y='18' width='36' height='36'/%3E%3Crect x='18' y='18' width='36' height='36' transform='rotate(45 36 36)'/%3E%3C/g%3E%3C/svg%3E") !important;
}
footer, .show-api, .built-with, .settings { display: none !important; }

/* header */
.top { display: flex; justify-content: space-between; align-items: flex-end; gap: 24px; padding: 34px 4px 10px; }
.top h1 { font-size: 46px; font-weight: 700; letter-spacing: -0.025em; line-height: 1.05; margin: 0 0 10px; color: var(--bone); }
.top p { margin: 0; max-width: 46ch; font-size: 17px; line-height: 1.5; color: var(--mist); }
.top .mark { font-family: 'Noto Naskh Arabic', serif; font-size: 112px; line-height: .9; color: #2C48A8; user-select: none; }
@media (max-width: 700px) { .top .mark { display: none; } .top h1 { font-size: 36px; } }

/* left panel */
#left { background: var(--ink-2) !important; border: 1px solid var(--line) !important; border-radius: 20px !important; padding: 22px !important; gap: 14px !important; }
#left .form, #right .form { background: transparent !important; border: none !important; gap: 14px !important; box-shadow: none !important; }
.sec { margin: 8px 0 -6px !important; font-size: 15px; font-weight: 600; color: var(--bone); }
.sec p { margin: 0 !important; }
#prompt textarea { font-family: 'Noto Naskh Arabic', serif; font-size: 25px; line-height: 1.9; text-align: right; padding: 10px 16px; border: 1px solid var(--line) !important; border-radius: 12px !important; background: #0A1030 !important; }
#prompt textarea:focus { border-color: var(--saffron) !important; outline: none; box-shadow: 0 0 0 2px rgba(244,182,63,.35); }
#chips { flex-wrap: wrap !important; gap: 8px !important; }
button.chip { font-size: 14px !important; padding: 7px 14px !important; min-width: 0 !important; flex: 0 1 auto !important; border: 1px solid var(--line) !important; background: transparent !important; color: var(--bone) !important; }
button.chip:hover { border-color: var(--saffron) !important; }
#voice div.wrap:not([data-testid]), #model div.wrap:not([data-testid]) { display: grid !important; grid-auto-flow: column; grid-auto-columns: 1fr; gap: 6px; }
#voice label, #model label { justify-content: center; text-align: center; border-radius: 12px !important; padding: 10px 8px !important; font-weight: 600; cursor: pointer; }
#voice input, #model input { display: none !important; }
#voice, #model { border: none !important; padding: 0 !important; overflow: visible !important; }
#voice div.wrap:not([data-testid]), #model div.wrap:not([data-testid]) { padding: 0 !important; overflow: visible !important; }
#voice label, #model label { min-width: 0 !important; margin: 0 !important; box-sizing: border-box; }
.sec, .sec * { overflow: visible !important; }
.sec { padding-left: 3px !important; }
#paper, #paper > *, #paper .prose, #paper .html-container { padding: 0 !important; margin: 0 !important; max-width: none !important; }
.note { margin: -6px 0 0; font-size: 14px; color: var(--mist); }
#left .label-wrap, #left .label-wrap *, #help .label-wrap, #help .label-wrap * { color: var(--bone) !important; font-weight: 600; }
#left .label-wrap { border-top: 1px solid var(--line); padding-top: 14px; }
#go { font-size: 17px; font-weight: 700; padding: 14px 18px; }
#stop { border: 1px solid var(--line) !important; background: transparent !important; color: var(--bone) !important; }
#stop:hover { border-color: var(--pomegranate) !important; }

/* right: the writing page */
#paper { padding: 0 !important; border: none !important; background: transparent !important; }
.paper { background: var(--bone); color: #141A3A; border-radius: 20px; padding: 30px 34px 18px; min-height: 340px; display: flex; flex-direction: column; justify-content: space-between; }
.paper .page { font-family: 'Noto Naskh Arabic', 'Amiri', 'Segoe UI', serif; font-size: 31px; line-height: 2.05; text-align: right; white-space: pre-wrap; word-break: break-word; color: #141A3A; }
.paper .seed { color: #141A3A; }
.paper .gen { color: #14246B; background: linear-gradient(transparent 62%, rgba(244,182,63,.65) 62%); -webkit-box-decoration-break: clone; box-decoration-break: clone; }
.paper .caret { display: inline-block; width: 3px; height: 1.1em; margin-inline-start: 3px; vertical-align: -0.2em; background: #14246B; animation: blink 1s steps(2, start) infinite; }
@keyframes blink { to { visibility: hidden; } }
@media (prefers-reduced-motion: reduce) { .paper .caret { animation: none; } }
.paper .foot { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; margin-top: 20px; padding-top: 12px; border-top: 1px solid rgba(20,26,58,.16); font-size: 14px; color: #4A5073; }
.paper a.translate { color: #14246B !important; font-weight: 700; text-decoration: underline; text-underline-offset: 3px; }
.paper.empty { justify-content: center; }
.paper .hint { font-size: 18px; line-height: 1.6; color: #4A5073; max-width: 34ch; }
.paper .hint b { color: #14246B; background: linear-gradient(transparent 62%, rgba(244,182,63,.65) 62%); font-weight: 600; }

#help { background: transparent !important; border: 1px solid var(--line) !important; border-radius: 20px !important; padding: 6px 14px; }
#help, #help .prose, #help .md, #help p { overflow: visible !important; }
#help .prose, #help .md { padding: 0 6px !important; }
#help p { font-size: 15px; line-height: 1.6; color: var(--mist); }
#help code { background: #0A1030; color: var(--saffron); padding: 1px 6px; border-radius: 6px; }
#right { gap: 14px !important; }
"""

EMPTY = (
    '<div class="paper empty"><div class="hint">Your sentence appears here.<br>'
    "Words the model writes get a <b>gold underline</b>.</div></div>"
)


# ------------------------------------------------------------------ models
def find_runs(first=None):
    runs = sorted(p.parent.as_posix() for p in Path("out").glob("*/ckpt.pt"))
    if first:
        first = Path(first).as_posix().rstrip("/")
        if not (Path(first) / "ckpt.pt").exists():
            sys.exit(f"No checkpoint found at {first}/ckpt.pt. Train a model first.")
        if first in runs:
            runs.remove(first)
        runs.insert(0, first)
    if not runs:
        sys.exit("No trained model found in out/. Train one first, e.g.:\n"
                 "  python train.py --tokenizer tokenizers/bpe.json --out_dir out/bpe --preset tiny")
    return runs


_cache = {}
_LATIN = re.compile(r"[A-Za-z]")


def get(run):
    if run not in _cache:
        tok = load_tokenizer(f"{run}/tokenizer.json")
        model = load_model(run, DEVICE)
        V = model.cfg.vocab_size
        mask = torch.zeros(V, dtype=torch.bool)
        for i in range(V):  # tokens that would print English letters (or nothing)
            s = tok.decode([i])
            if _LATIN.search(s) or (tok.kind == "char" and i == 0):
                mask[i] = True
        _cache[run] = dict(tok=tok, model=model, mask=mask.to(DEVICE),
                           params=sum(p.numel() for p in model.parameters()))
    return _cache[run]


# ------------------------------------------------------------------ output
def render(seed, cont, done, stats=""):
    caret = "" if done else '<span class="caret"></span>'
    foot = ""
    if done:
        url = "https://translate.google.com/?sl=ps&tl=en&op=translate&text=" + urllib.parse.quote((seed + cont)[:1800])
        foot = (f'<div class="foot"><span>{html.escape(stats)}</span>'
                f'<a class="translate" href="{url}" target="_blank" rel="noopener">Translate to English</a></div>')
    return (f'<div class="paper"><div class="page" dir="rtl" lang="ps">'
            f'<span class="seed">{html.escape(seed)}</span><span class="gen">{html.escape(cont)}</span>{caret}'
            f"</div>{foot}</div>")


def stream(prompt, length, temperature, top_k, pashto_only, run):
    m = get(run)
    tok, model = m["tok"], m["model"]
    seed = normalize(prompt or "")
    ids = tok.encode(seed) if seed.strip() else tok.encode("\n")
    base = tok.decode(ids)
    target = int(length)
    x = torch.tensor([ids], device=DEVICE)
    new, t0, last = [], time.time(), 0.0
    cont = ""
    with torch.no_grad():
        for _ in range(target * 3):
            logits = model(x[:, -model.cfg.block_size:])[0][0, -1].float() / max(float(temperature), 1e-3)
            if pashto_only:
                logits[m["mask"]] = -float("inf")
            k = int(top_k)
            if k > 0:
                kth = torch.topk(logits, min(k, logits.numel())).values[-1]
                logits[logits < kth] = -float("inf")
            nxt = torch.multinomial(torch.softmax(logits, -1), 1)
            x = torch.cat([x, nxt[None]], dim=1)
            new.append(int(nxt))
            cont = tok.decode(ids + new)[len(base):].rstrip("�")
            if len(cont) >= target:
                break
            if time.time() - last > 0.05:
                last = time.time()
                yield render(seed, cont, done=False)
    dt = max(time.time() - t0, 1e-3)
    stats = f"{len(cont)} characters in {dt:.1f} s with {Path(run).name} ({m['params'] / 1e6:.1f}M parameters)"
    yield render(seed, cont, done=True, stats=stats)


def settle(current):  # used by the Stop button: remove the blinking cursor
    return (current or EMPTY).replace('<span class="caret"></span>', "")


def apply_preset(name):
    t, k, note = PRESETS[name]
    return t, k, f'<p class="note">{note}</p>'


# ------------------------------------------------------------------ ui
def build(runs):
    # Newer Gradio takes css in launch(); older versions take it in gr.Blocks().
    css_in_launch = "css" in inspect.signature(gr.Blocks.launch).parameters
    kw = dict(title="Pashto Mini-GPT")
    if not css_in_launch and "css" in inspect.signature(gr.Blocks.__init__).parameters:
        kw["css"] = CSS
    with gr.Blocks(**kw) as demo:
        gr.HTML('<header class="top"><div><h1>Pashto Mini-GPT</h1>'
                "<p>Type the start of a Pashto sentence. A small GPT, trained from scratch on Pashto text, "
                'finishes it one piece at a time.</p></div><div class="mark" aria-hidden="true">پښتو</div></header>')
        with gr.Row(equal_height=False):
            with gr.Column(scale=5, min_width=340, elem_id="left"):
                gr.Markdown("Start the sentence", elem_classes="sec")
                prompt = gr.Textbox(value=STARTERS[0][0], lines=2, rtl=True, show_label=False,
                                    placeholder="افغانستان یو هېواد دی", elem_id="prompt", container=False)
                with gr.Row():
                    go = gr.Button("Continue writing", variant="primary", elem_id="go", scale=3)
                    stop = gr.Button("Stop", variant="secondary", elem_id="stop", scale=1, min_width=90)
                gr.Markdown("Or pick a starter", elem_classes="sec")
                with gr.Row(elem_id="chips"):
                    for ps, en in STARTERS:
                        b = gr.Button(f"{ps}  ({en})", variant="secondary", size="sm", elem_classes="chip")
                        b.click(lambda ps=ps: ps, None, prompt)
                gr.Markdown("How it should write", elem_classes="sec")
                voice = gr.Radio(list(PRESETS), value="Balanced", show_label=False, container=False, elem_id="voice")
                note = gr.HTML(f'<p class="note">{PRESETS["Balanced"][2]}</p>')
                length = gr.Slider(40, 600, value=160, step=10, label="Length in characters",
                                   info="About 160 is one or two sentences.")
                pashto_only = gr.Checkbox(True, label="Pashto letters only",
                                          info="Stops the model from writing English letters.")
                with gr.Accordion("Fine-tune sampling", open=False):
                    temp = gr.Slider(0.2, 1.5, value=0.8, step=0.05, label="Temperature",
                                     info="Low is predictable, high is surprising.")
                    topk = gr.Slider(5, 200, value=40, step=1, label="Top-k",
                                     info="How many candidate pieces it picks from at each step.")
            with gr.Column(scale=7, min_width=420, elem_id="right"):
                model_sel = gr.Radio(runs, value=runs[0], show_label=False, container=False, elem_id="model",
                                     visible=len(runs) > 1)
                paper = gr.HTML(EMPTY, elem_id="paper")
                with gr.Accordion("What am I looking at?", open=False, elem_id="help"):
                    gr.Markdown(HELP)
        voice.change(apply_preset, voice, [temp, topk, note])
        ev = go.click(stream, [prompt, length, temp, topk, pashto_only, model_sel], paper)
        stop.click(settle, paper, paper, cancels=[ev])
    return demo, css_in_launch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt_dir", nargs="?", default=None)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()

    demo, css_in_launch = build(find_runs(a.ckpt_dir))
    launch = dict(server_port=a.port, inbrowser=not a.no_browser)
    if css_in_launch:
        launch["css"] = CSS
    demo.launch(**launch)


if __name__ == "__main__":
    main()
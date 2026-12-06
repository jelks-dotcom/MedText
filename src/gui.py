"""
Graphical interface for MedText (Gradio), for the live demo and final output.

render_html() turns one prediction (MedText.predict_text) into a result card;
build_app() wraps the model in a small web app:

    app = build_app(model)
    app.launch(share=True)     # share=True gives a public link for the audience

Everything shown comes from the model: the spelling corrections and recognized
terms (NLP), the top-3 conditions (Naive Bayes), and the symptom terms that drove
the prediction (symptom-term extractor).
"""
import html

DISCLAIMER = ("This is a dataset-based classification for educational use only. "
              "It is not a medical diagnosis. Please consult a health professional.")

# Example inputs shown under the text box (clicking one fills it in)
EXAMPLES = [
    "I have a high fever, my joints hurt and there is pain behind my eyes",
    "it burns when i pee and i keep needing to go",
    "My chest hurts and I cough up brown phlegm, but I have no fever",
    "my skin is itchy w/ red scaly patches on my elbows and my nails have little dents",
    "i have a high fevr, terible chills and my muscels ache",
    "what is the weather tomorrow",
]

COLORS = {"bar": "#2563eb", "bar_bg": "#e5e7eb", "chip": "#dbeafe", "chip_text": "#1e3a8a",
          "fix": "#fef3c7", "fix_text": "#78350f", "warn_bg": "#fff7ed", "warn": "#c2410c",
          "card": "#ffffff", "text": "#111827", "muted": "#6b7280", "border": "#e5e7eb"}


def _esc(text):
    return html.escape(str(text))


def term_label(token):
    """Show negated tokens in plain words: NOT_fever -> 'not fever'."""
    return "not " + token[4:] if token.startswith("NOT_") else token


def _chips(words, bg, fg):
    return " ".join(
        f'<span style="display:inline-block;background:{bg};color:{fg};border-radius:999px;'
        f'padding:3px 10px;margin:2px 4px 2px 0;font-size:14px;">{_esc(w)}</span>'
        for w in words)


def _card(inner):
    c = COLORS
    return (f'<div style="font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;'
            f'background:{c["card"]};color:{c["text"]};border:1px solid {c["border"]};'
            f'border-radius:12px;padding:20px 22px;line-height:1.5;">{inner}'
            f'<p style="margin:18px 0 0;font-size:12.5px;color:{c["muted"]};">{_esc(DISCLAIMER)}</p>'
            f'</div>')


def _section(title):
    return (f'<div style="font-size:12.5px;font-weight:600;letter-spacing:.04em;'
            f'text-transform:uppercase;color:{COLORS["muted"]};margin:16px 0 6px;">{_esc(title)}</div>')


def render_placeholder():
    return _card(f'<div style="color:{COLORS["muted"]};font-size:15px;">Describe how you are '
                 f'feeling, then press <b>Analyze symptoms</b>. The most likely condition '
                 f'categories and the words that led to them will appear here.</div>')


def render_html(r):
    """Result card for one prediction dictionary from MedText.predict_text()."""
    c = COLORS
    if r["status"] == "rejected":
        inner = (f'<div style="font-size:18px;font-weight:600;color:{c["warn"]};">'
                 f'Could not classify this input</div>'
                 f'<div style="margin-top:6px;font-size:15px;">{_esc(r["reason"])}</div>'
                 f'<div style="margin-top:6px;font-size:14px;color:{c["muted"]};">'
                 f'Try describing your symptoms in a sentence, for example: '
                 f'"I have a fever and a sore throat".</div>')
        return _card(inner)

    parts = []
    if r.get("warning"):
        parts.append(f'<div style="background:{c["warn_bg"]};color:{c["warn"]};border-radius:8px;'
                     f'padding:8px 12px;font-size:14px;margin-bottom:10px;">'
                     f'&#9888; {_esc(r["warning"])}</div>')

    top_label, top_p = r["top_k"][0]
    parts.append(f'<div style="font-size:13px;color:{c["muted"]};">Most likely condition category</div>'
                 f'<div style="font-size:26px;font-weight:700;text-transform:capitalize;">'
                 f'{_esc(top_label)}</div>')

    parts.append(_section("Top 3 condition categories"))
    for label, p in r["top_k"]:
        pct = p * 100
        parts.append(
            f'<div style="display:flex;align-items:center;gap:10px;margin:5px 0;">'
            f'<div style="width:42%;font-size:14.5px;text-transform:capitalize;">{_esc(label)}</div>'
            f'<div style="flex:1;background:{c["bar_bg"]};border-radius:6px;height:12px;overflow:hidden;">'
            f'<div style="width:{max(pct, 0.5):.1f}%;background:{c["bar"]};height:100%;"></div></div>'
            f'<div style="width:56px;text-align:right;font-size:14px;font-variant-numeric:tabular-nums;">'
            f'{pct:.1f}%</div></div>')
    parts.append(f'<div style="font-size:12px;color:{c["muted"]};">Naive Bayes probabilities are '
                 f'often overconfident; read them as a ranking, not as certainty.</div>')

    if r.get("symptom_terms"):
        parts.append(_section(f"Symptom terms that drove “{top_label}”"))
        parts.append(_chips([term_label(w) for w, _ in r["symptom_terms"]], c["chip"], c["chip_text"]))

    if r.get("denied"):
        parts.append(_section("Symptoms you said you don't have (counted against)"))
        parts.append(_chips(sorted(set(r["denied"])), c["bar_bg"], c["muted"]))

    if r.get("corrections"):
        parts.append(_section("Spelling corrected"))
        parts.append(_chips([f"{term_label(a)} → {term_label(b)}" for a, b in r["corrections"]],
                            c["fix"], c["fix_text"]))

    parts.append(_section("All symptom terms recognized"))
    parts.append(f'<div style="font-size:14px;color:{c["muted"]};">'
                 f'{_esc(", ".join(term_label(t) for t in r["known"]))}</div>')
    return _card("".join(parts))


def build_app(model):
    """Gradio web app around a trained MedText model."""
    import gradio as gr

    def analyze(text):
        return render_html(model.predict_text(text or ""))

    with gr.Blocks(title="MedText") as app:
        gr.Markdown(
            "# MedText\n"
            "**Describe how you are feeling in your own words.** MedText suggests the most "
            "likely of 22 condition categories and shows which of your words led to its "
            "answer.\n\n"
            "*Educational project (DS 170). Not a medical diagnosis.*")
        with gr.Row():
            with gr.Column(scale=1):
                box = gr.Textbox(label="How are you feeling?", lines=4,
                                 placeholder="e.g. I have had a fever for 3 days, my joints "
                                             "hurt and there is pain behind my eyes")
                with gr.Row():
                    clear = gr.Button("Clear")
                    go = gr.Button("Analyze symptoms", variant="primary")
                gr.Examples(examples=[[e] for e in EXAMPLES], inputs=[box])
            with gr.Column(scale=1):
                out = gr.HTML(render_placeholder())
        go.click(analyze, inputs=[box], outputs=[out])
        box.submit(analyze, inputs=[box], outputs=[out])
        clear.click(lambda: ("", render_placeholder()), inputs=None, outputs=[box, out])
    return app

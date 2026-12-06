"""
MedText desktop app (Tkinter): a normal window on Windows, macOS or Linux.

Run from the project folder:   python desktop_app.py
(Tkinter comes with the standard Python installer for Windows. Run evaluate.py once
first so the settings chosen by cross-validation are used.)

Type how you are feeling and press Analyze (or Enter; Shift+Enter adds a new line).
The window shows the top 3 condition categories, the symptom terms that drove the
prediction, spelling corrections, warnings, and the disclaimer.
"""
import random
import tkinter as tk
from tkinter import ttk

import numpy as np

from src.data_loader import load_data
from src.pipeline import MedText, load_best_settings, DISCLAIMER

random.seed(42)
np.random.seed(42)

EXAMPLES = [
    "I have a high fever, my joints hurt and there is pain behind my eyes",
    "it burns when i pee and i keep needing to go",
    "My chest hurts and I cough up brown phlegm, but I have no fever",
    "i have a high fevr, terible chills and my muscels ache",
    "what is the weather tomorrow",
]

# colours and fonts
BG = "#f3f4f6"
CARD = "#ffffff"
TEXT = "#111827"
MUTED = "#6b7280"
BLUE = "#2563eb"
BAR_BG = "#e5e7eb"
CHIP_BG, CHIP_FG = "#dbeafe", "#1e3a8a"
FIX_BG, FIX_FG = "#fef3c7", "#78350f"
WARN_BG, WARN_FG = "#fff7ed", "#c2410c"
FONT = "Segoe UI"


def term_label(token):
    """Show negated tokens in plain words: NOT_fever -> 'not fever'."""
    return "not " + token[4:] if token.startswith("NOT_") else token


class MedTextApp:
    def __init__(self, root):
        self.root = root
        self.model = None
        root.title("MedText - Symptom Text Classifier")
        root.geometry("980x660")
        root.minsize(860, 560)
        root.configure(bg=BG)

        # ---- header ----
        header = tk.Frame(root, bg=BG)
        header.pack(fill="x", padx=20, pady=(16, 6))
        tk.Label(header, text="MedText", font=(FONT, 22, "bold"), bg=BG, fg=TEXT).pack(anchor="w")
        tk.Label(header, text="Describe how you are feeling in your own words. MedText suggests "
                              "the most likely of 22 condition categories and shows which of your "
                              "words led to its answer.",
                 font=(FONT, 10), bg=BG, fg=MUTED, wraplength=900, justify="left").pack(anchor="w")

        body = tk.Frame(root, bg=BG)
        body.pack(fill="both", expand=True, padx=20, pady=8)
        body.columnconfigure(0, weight=1, uniform="col")
        body.columnconfigure(1, weight=1, uniform="col")
        body.rowconfigure(0, weight=1)

        # ---- left: input ----
        left = tk.Frame(body, bg=CARD, highlightbackground=BAR_BG, highlightthickness=1)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        tk.Label(left, text="How are you feeling?", font=(FONT, 12, "bold"),
                 bg=CARD, fg=TEXT).pack(anchor="w", padx=16, pady=(14, 6))
        self.entry = tk.Text(left, height=6, wrap="word", font=(FONT, 11), relief="solid",
                             borderwidth=1, padx=8, pady=6)
        self.entry.pack(fill="x", padx=16)
        self.entry.bind("<Return>", self._on_enter)
        tk.Label(left, text="Press Enter to analyze (Shift+Enter for a new line).",
                 font=(FONT, 9), bg=CARD, fg=MUTED).pack(anchor="w", padx=16, pady=(4, 0))

        buttons = tk.Frame(left, bg=CARD)
        buttons.pack(fill="x", padx=16, pady=10)
        self.analyze_btn = tk.Button(buttons, text="Analyze symptoms", command=self.analyze,
                                     font=(FONT, 11, "bold"), bg=BLUE, fg="white",
                                     activebackground="#1d4ed8", activeforeground="white",
                                     relief="flat", padx=14, pady=6, state="disabled")
        self.analyze_btn.pack(side="right")
        tk.Button(buttons, text="Clear", command=self.clear, font=(FONT, 11),
                  relief="flat", bg=BAR_BG, padx=14, pady=6).pack(side="right", padx=8)

        tk.Label(left, text="Examples (click to try):", font=(FONT, 10, "bold"),
                 bg=CARD, fg=TEXT).pack(anchor="w", padx=16, pady=(6, 4))
        for ex in EXAMPLES:
            tk.Button(left, text=ex, anchor="w", justify="left", wraplength=400,
                      font=(FONT, 9), relief="flat", bg=BG, fg=TEXT, padx=8, pady=3,
                      command=lambda e=ex: self.use_example(e)).pack(fill="x", padx=16, pady=2)

        # ---- right: results (scrollable) ----
        right = tk.Frame(body, bg=CARD, highlightbackground=BAR_BG, highlightthickness=1)
        right.grid(row=0, column=1, sticky="nsew", padx=(10, 0))
        self.canvas = tk.Canvas(right, bg=CARD, highlightthickness=0)
        scroll = ttk.Scrollbar(right, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.results = tk.Frame(self.canvas, bg=CARD)
        self.results_window = self.canvas.create_window((0, 0), window=self.results, anchor="nw")
        self.results.bind("<Configure>",
                          lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>",
                         lambda e: self.canvas.itemconfigure(self.results_window, width=e.width))

        # ---- footer ----
        tk.Label(root, text=DISCLAIMER, font=(FONT, 9), bg=BG, fg=MUTED,
                 wraplength=900, justify="left").pack(anchor="w", padx=20, pady=(0, 12))

        self._message("Loading the model, please wait...")
        root.after(100, self.load_model)

    # ---------- model ----------
    def load_model(self):
        X_train, y_train, _, _ = load_data(verbose=False)
        self.model = MedText(**load_best_settings()).fit(X_train, y_train)
        self.analyze_btn.configure(state="normal")
        self._message("Describe how you are feeling, then press Analyze symptoms. The most "
                      "likely condition categories and the words that led to them will "
                      "appear here.")
        self.entry.focus_set()

    # ---------- actions ----------
    def _on_enter(self, event):
        if event.state & 0x0001:          # Shift held: normal new line
            return None
        self.analyze()
        return "break"                    # stop the Text widget from adding a new line

    def use_example(self, text):
        self.entry.delete("1.0", "end")
        self.entry.insert("1.0", text)
        self.analyze()

    def clear(self):
        self.entry.delete("1.0", "end")
        self._message("Describe how you are feeling, then press Analyze symptoms.")
        self.entry.focus_set()

    def analyze(self):
        if self.model is None:
            return
        text = self.entry.get("1.0", "end").strip()
        self.show(self.model.predict_text(text))

    # ---------- drawing the results ----------
    def _clear_results(self):
        for w in self.results.winfo_children():
            w.destroy()
        self.canvas.yview_moveto(0)

    def _message(self, text, color=MUTED):
        self._clear_results()
        tk.Label(self.results, text=text, font=(FONT, 11), bg=CARD, fg=color,
                 wraplength=400, justify="left").pack(anchor="w", padx=16, pady=16)

    def _section(self, title):
        tk.Label(self.results, text=title.upper(), font=(FONT, 9, "bold"), bg=CARD,
                 fg=MUTED).pack(anchor="w", padx=16, pady=(14, 4))

    def _chips(self, words, bg, fg):
        row = tk.Frame(self.results, bg=CARD)
        row.pack(anchor="w", padx=16, fill="x")
        line = None
        for i, w in enumerate(words):
            if i % 3 == 0:                # three chips per line keeps them inside the panel
                line = tk.Frame(row, bg=CARD)
                line.pack(anchor="w")
            tk.Label(line, text=w, font=(FONT, 10), bg=bg, fg=fg,
                     padx=10, pady=3).pack(side="left", padx=(0, 6), pady=2)

    def show(self, r):
        self._clear_results()
        if r["status"] == "rejected":
            tk.Label(self.results, text="Could not classify this input", font=(FONT, 14, "bold"),
                     bg=CARD, fg=WARN_FG).pack(anchor="w", padx=16, pady=(16, 4))
            tk.Label(self.results, text=r["reason"], font=(FONT, 11), bg=CARD, fg=TEXT,
                     wraplength=400, justify="left").pack(anchor="w", padx=16)
            tk.Label(self.results, text='Try a sentence such as "I have a fever and a sore '
                                        'throat".', font=(FONT, 10), bg=CARD, fg=MUTED,
                     wraplength=400, justify="left").pack(anchor="w", padx=16, pady=(6, 0))
            return

        if r.get("warning"):
            tk.Label(self.results, text="⚠  " + r["warning"], font=(FONT, 10), bg=WARN_BG,
                     fg=WARN_FG, wraplength=400, justify="left", padx=10, pady=6
                     ).pack(anchor="w", fill="x", padx=16, pady=(14, 0))

        top_label = r["top_k"][0][0]
        tk.Label(self.results, text="Most likely condition category", font=(FONT, 10),
                 bg=CARD, fg=MUTED).pack(anchor="w", padx=16, pady=(14, 0))
        tk.Label(self.results, text=top_label.title(), font=(FONT, 20, "bold"),
                 bg=CARD, fg=TEXT).pack(anchor="w", padx=16)

        self._section("Top 3 condition categories")
        for label, p in r["top_k"]:
            pct = p * 100
            row = tk.Frame(self.results, bg=CARD)
            row.pack(fill="x", padx=16, pady=3)
            tk.Label(row, text=label.title(), font=(FONT, 10), bg=CARD, fg=TEXT,
                     width=24, anchor="w").pack(side="left")
            bar = tk.Canvas(row, width=170, height=12, bg=BAR_BG, highlightthickness=0)
            bar.pack(side="left", padx=6)
            bar.create_rectangle(0, 0, max(2, 170 * p), 12, fill=BLUE, width=0)
            tk.Label(row, text=f"{pct:.1f}%", font=(FONT, 10), bg=CARD, fg=TEXT,
                     width=6, anchor="e").pack(side="left")
        tk.Label(self.results, text="Naive Bayes probabilities are often overconfident; "
                                    "read them as a ranking, not as certainty.",
                 font=(FONT, 8), bg=CARD, fg=MUTED, wraplength=400,
                 justify="left").pack(anchor="w", padx=16, pady=(2, 0))

        if r.get("symptom_terms"):
            self._section(f'Symptom terms that drove "{top_label}"')
            self._chips([term_label(w) for w, _ in r["symptom_terms"]], CHIP_BG, CHIP_FG)

        if r.get("denied"):
            self._section("Symptoms you said you don't have (counted against)")
            self._chips(sorted(set(r["denied"])), BAR_BG, MUTED)

        if r.get("corrections"):
            self._section("Spelling corrected")
            self._chips([f"{term_label(a)} → {term_label(b)}" for a, b in r["corrections"]],
                        FIX_BG, FIX_FG)

        self._section("All symptom terms recognized")
        tk.Label(self.results, text=", ".join(term_label(t) for t in r["known"]),
                 font=(FONT, 10), bg=CARD, fg=MUTED, wraplength=400,
                 justify="left").pack(anchor="w", padx=16, pady=(0, 16))


if __name__ == "__main__":
    root = tk.Tk()
    MedTextApp(root)
    root.mainloop()

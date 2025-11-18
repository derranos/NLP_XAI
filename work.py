import random
import pandas as pd
import numpy as np
from transformers import pipeline
from lime.lime_text import LimeTextExplainer
import tkinter as tk
from tkinter import scrolledtext, messagebox
import warnings
warnings.filterwarnings("ignore")


def get_toxic_prediction_with_lime(text=None, csv_path="labeled.csv", random_mode=False):
    # Модель — обычный pipeline, без return_all_scores
    classifier = pipeline("text-classification", model="s-nlp/russian_toxicity_classifier")

    # LIME — с правильным classifier_fn, который возвращает numpy array
    explainer = LimeTextExplainer(class_names=["neutral", "toxic"])

    # Текст
    true_label = None
    if random_mode:
        df = pd.read_csv(csv_path)
        row = df.sample(1).iloc[0]
        text = str(row["comment"])
        true_label = "toxic" if float(row["toxic"]) == 1.0 else "neutral"
    if not text:
        raise ValueError("Текст пустой")

    # Предсказание
    pred = classifier(text)[0]
    score = pred["score"]
    label = pred["label"]
    toxic_prob = score if label == "toxic" else 1 - score
    predicted = "toxic" if toxic_prob > 0.5 else "neutral"

 
    def classifier_fn(texts):
        predictions = classifier(texts)
        probs = []
        for p in predictions:
            s = p["score"]
            l = p["label"]
            neutral = 1 - s if l == "toxic" else s
            toxic = s if l == "toxic" else 1 - s
            probs.append([neutral, toxic])
        return np.array(probs)  

    # LIME
    exp = explainer.explain_instance(
        text,
        classifier_fn,
        num_features=10,
        num_samples=1000
    )

    return {
        "text": text,
        "true_label": true_label,
        "predicted_label": predicted,
        "toxic_probability": round(toxic_prob, 5),
        "lime_weights": exp.as_list(),
    }

# GUI 
def show(r):
    out.delete(1.0, tk.END)
    out.insert(tk.END, f"Текст:\n{r['text']}\n\n")
    if r["true_label"]:
        out.insert(tk.END, f"Настоящий: {r['true_label']}\n")
    out.insert(tk.END, f"Предсказание: {r['predicted_label']} ({r['toxic_probability']})\n\n")
    out.insert(tk.END, "ТОП-10 слов (LIME):\n")
    for word, w in r["lime_weights"]:
        color = "red" if w > 0 else "green"
        out.insert(tk.END, f"{word:>25} → {w:+.5f}\n", color)

def rand():
    try:
        show(get_toxic_prediction_with_lime(random_mode=True))
    except Exception as e:
        messagebox.showerror("Ошибка", f"{e}")

def custom():
    t = entry.get("1.0", tk.END).strip()
    if not t:
        messagebox.showwarning("Эй", "Введи текст")
        return
    try:
        show(get_toxic_prediction_with_lime(text=t))
    except Exception as e:
        messagebox.showerror("Ошибка", f"{e}")

# Запуск
if __name__ == "__main__":
    root = tk.Tk()
    root.title("ТОКСИК + LIME")
    root.geometry("1000x750")
    root.configure(bg="#111")

    tk.Button(root, text="СЛУЧАЙНЫЙ", command=rand, font=("Arial", 16), bg="#ff6600", fg="white").pack(pady=15)
    
    tk.Label(root, text="СВОЙ ТЕКСТ:", font=("Arial", 14), bg="#111", fg="white").pack()
    entry = scrolledtext.ScrolledText(root, height=6, font=("Arial", 12), bg="#222", fg="#0f0")
    entry.pack(padx=20, fill=tk.X, pady=10)

    tk.Button(root, text="ПРОВЕРИТЬ", command=custom, font=("Arial", 16), bg="#ff0066", fg="white").pack(pady=10)

    out = scrolledtext.ScrolledText(root, font=("Consolas", 12), bg="#000", fg="#0f0")
    out.tag_config("red", foreground="#ff4444")
    out.tag_config("green", foreground="#44ff44")
    out.pack(padx=20, pady=20, fill=tk.BOTH, expand=True)

    root.mainloop()
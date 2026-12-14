"""python app.py          -> demo na laptopie
python app.py --share  -> publiczny link HTTPS do otwarcia na telefonie"""
import csv, sys, uuid
from datetime import datetime, timezone
from pathlib import Path
import gradio as gr
import torch
from common import DEVICE, EVAL_TF, load

# klasa: (nazwa, orientacyjne ryzyko deszczu - reguła ekspercka, NIE wytrenowana)
CLOUDS = {"Ci": ("Cirrus", .15), "Cs": ("Cirrostratus", .35), "Cc": ("Cirrocumulus", .2),
          "Ac": ("Altocumulus", .3), "As": ("Altostratus", .55), "Cu": ("Cumulus", .15),
          "Cb": ("Cumulonimbus (burzowa)", .85), "Ns": ("Nimbostratus (deszczowa)", .9),
          "Sc": ("Stratocumulus", .25), "St": ("Stratus", .35), "Ct": ("Smuga kondensacyjna", .1)}
clouds = load("clouds.pt") if Path("clouds.pt").exists() else None
rain = load("rain.pt") if Path("rain.pt").exists() else None

def predict(img, lat, lon, save):
    if img is None:
        return "Najpierw dodaj zdjęcie nieba.", {}
    if clouds is None:
        return "Brak clouds.pt - uruchom: python train.py clouds", {}
    img = img.convert("RGB")
    x = EVAL_TF(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        pc = clouds[0](x).softmax(1)[0].tolist()
        by_name = {CLOUDS[c][0]: p for c, p in zip(clouds[1], pc)}
        if rain:
            risk, source = rain[0](x).softmax(1)[0, 1].item(), "model deszczu (wynik nieskalibrowany)"
        else:
            risk, source = sum(CLOUDS[c][1] * p for c, p in zip(clouds[1], pc)), "reguła wg typu chmury"
    if save:
        folder = Path("my_photos"); folder.mkdir(exist_ok=True)
        path = folder / f"{uuid.uuid4().hex}.jpg"
        img.save(path)
        log = folder / "log.csv"
        new = not log.exists()
        with log.open("a", newline="") as f:
            w = csv.writer(f)
            if new: w.writerow(["path", "utc", "lat", "lon"])
            w.writerow([path, datetime.now(timezone.utc).isoformat(), lat, lon])
    verdict = "🌧️ Możliwy deszcz" if risk >= 0.5 else "🌤️ Raczej bez deszczu"
    return f"## {verdict}\nWskaźnik ryzyka (ok. 3 h): **{risk:.0%}** — {source}", by_name

with gr.Blocks(title="Czy będzie padać?") as demo:
    gr.Markdown("# Czy będzie padać?\nZrób zdjęcie nieba, najlepiej bez budynków w kadrze.")
    img = gr.Image(type="pil", sources=["upload", "webcam"], label="Niebo")
    with gr.Row():
        lat = gr.Number(50.06, label="Szerokość")
        lon = gr.Number(19.94, label="Długość")
    save = gr.Checkbox(False, label="Zapisz do zbioru treningowego (tylko zdjęcie zrobione teraz)")
    btn = gr.Button("Sprawdź", variant="primary")
    out, bars = gr.Markdown(), gr.Label(num_top_classes=3, label="Chmury")
    btn.click(predict, [img, lat, lon, save], [out, bars])

demo.launch(share="--share" in sys.argv)

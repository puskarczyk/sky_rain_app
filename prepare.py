"""Buduje rain.csv (path, day, rain): czy spadnie deszcz w ciągu 3 h od zdjęcia.
  python prepare.py nrel   # dane NREL z Hugging Face
  python prepare.py own    # Twoje zdjęcia z aplikacji (po min. 6 dniach)
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
import requests
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image

REPO, H = "knl2366/NREL_Sky_Imagery", pd.Timedelta(hours=3)

def nrel(dry_per_rainy=2):
    repo_files = HfApi().list_repo_files(REPO, repo_type="dataset")
    files = [f for f in repo_files if f.endswith(".parquet")]
    images = {f.rsplit("/", 1)[-1]: f for f in repo_files if f.endswith(".jpg")}
    frames = [pd.read_parquet(hf_hub_download(REPO, f, repo_type="dataset")) for f in files]
    df = pd.concat(frames).sort_values("datetime_utc").reset_index(drop=True)
    p = df["Precipitation [mm]"].fillna(0).clip(lower=0)
    # jeśli czujnik podaje sumę narastającą w ciągu dnia, liczymy przyrosty
    day = df.datetime_utc.dt.date
    if p.groupby(day).apply(lambda s: s.is_monotonic_increasing).mean() > 0.9:
        p = p.groupby(day).diff().fillna(0).clip(lower=0)
    s = pd.Series(p.values, index=pd.DatetimeIndex(df.datetime_utc))
    rows = []
    for _, r in df[df.datetime_utc.dt.minute % 10 == 0].iterrows():
        t = r.datetime_utc
        now = s[t - pd.Timedelta(minutes=15):t]
        future = s[t + pd.Timedelta(minutes=15):t + H]
        # pomijamy: już pada albo brak pomiarów do końca horyzontu
        if now.sum() > 0 or future.empty or future.index[-1] < t + H * 0.9:
            continue
        rows.append((r.filename, str(t.date()), int(future.sum() > 0.1)))
    data = pd.DataFrame(rows, columns=["file", "day", "rain"])
    missing = ~data.file.isin(images)
    print("Pomijam zdjęcia, których nie ma w repozytorium:", missing.sum())
    data = data[~missing]
    wet = data[data.rain == 1]
    dry = data[data.rain == 0]
    data = pd.concat([wet, dry.sample(min(len(dry), len(wet) * dry_per_rainy), random_state=0)])
    print(data.rain.value_counts())
    out = Path("data/nrel"); out.mkdir(parents=True, exist_ok=True)

    def fetch(name):
        small = out / name
        try:
            if not small.exists():
                src = hf_hub_download(REPO, images[name], repo_type="dataset")
                tmp = small.with_suffix(".tmp")
                Image.open(src).convert("RGB").resize((384, 384)).save(tmp, "JPEG")
                tmp.replace(small)  # przerwane pobieranie nie zostawi uszkodzonego pliku
            return str(small)
        except Exception as e:  # pojedynczy błąd nie przerywa całości
            print("Pominięto", name, type(e).__name__)
            return None

    with ThreadPoolExecutor(8) as pool:
        data = data.assign(path=list(pool.map(fetch, data.file)))
    data = data.dropna(subset=["path"])
    print("Zapisano do rain.csv:")
    print(data.rain.value_counts())
    data[["path", "day", "rain"]].to_csv("rain.csv", index=False)

def own():
    log = pd.read_csv("my_photos/log.csv", parse_dates=["utc"])
    rows = []
    for _, r in log.iterrows():
        if pd.Timestamp.now("UTC") - r.utc < pd.Timedelta(days=6):
            continue  # archiwum pogody ma kilka dni opóźnienia
        j = requests.get("https://archive-api.open-meteo.com/v1/archive", timeout=30, params={
            "latitude": r.lat, "longitude": r.lon, "hourly": "precipitation", "timezone": "UTC",
            "start_date": r.utc.date(), "end_date": (r.utc + H).date()}).json()["hourly"]
        s = pd.Series(j["precipitation"], index=pd.to_datetime(j["time"], utc=True))
        future = s[r.utc.floor("h") + pd.Timedelta(hours=1):r.utc + H]
        if future.isna().any() or future.empty:
            continue
        rows.append((r.path, str(r.utc.date()), int(future.sum() > 0.1)))
    new = pd.DataFrame(rows, columns=["path", "day", "rain"])
    if Path("rain.csv").exists():
        new = pd.concat([pd.read_csv("rain.csv"), new]).drop_duplicates("path", keep="last")
    new.to_csv("rain.csv", index=False)
    print(len(rows), "Twoich zdjęć dodanych")

if __name__ == "__main__":
    {"nrel": nrel, "own": own}[sys.argv[1]]()

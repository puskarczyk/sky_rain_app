# Czy będzie padać?

```
pip install -r requirements.txt
# 1. CCSN: https://doi.org/10.7910/DVN/CADDPD -> rozpakuj do data/CCSN/<klasa>/
python train.py clouds
python app.py            # demo na laptopie
python app.py --share    # telefon: otwórz wypisany link
# 2. prawdziwa prognoza
python prepare.py nrel
python train.py rain
# 3. dostrajanie na własnych zdjęciach
python prepare.py own && python train.py rain
```

Dane: CCSN (Liu 2019, Harvard Dataverse, 2543 zdjęcia, 11 klas);
NREL Sky Imagery (Hammond & Korgel 2026, CC BY 4.0, huggingface.co/datasets/knl2366/NREL_Sky_Imagery);
etykiety własnych zdjęć: Open-Meteo.

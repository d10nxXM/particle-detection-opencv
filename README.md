# Dion Mustafa 9/24 D

# Detekcija feromagnetnih čestica na mikroskopskim slikama

Rješenje koristi isključivo klasičnu obradu slike (OpenCV + NumPy). Nema modela mašinskog učenja.

## Pokretanje

Potrebno: Python 3.9+ i paketi `opencv-python` i `numpy`.

```
pip install opencv-python numpy
python detect.py images/ predictions/
python grade.py gt/ predictions/
```

Opciono, slike sa iscrtanim detekcijama:

```
python detect.py images/ predictions/ --viz viz/

```

Za svaku sliku `images/<ime>.jpg` nastaje `predictions/<ime>.csv` sa kolonama
`centroid_x, centroid_y, area_px, major_axis_px, minor_axis_px, orientation_deg`.
\

## Sadržaj

| Putanja | Opis |
|---|---|
| `detect.py` | kompletna implementacija |
| `predictions/` | izlazni CSV fajlovi koje `detect.py` daje na datim slikama |
| `viz/` | iste detekcije iscrtane preko slika (samo za pregled) |
| `grade.py`, `gt/`, `images/` | dati materijal zadatka |

## Rezultat

`python grade.py gt/ predictions/` daje:

| Slika | mean_f1 |
|---|---|
| V1 | 0.8801 |
| V2 | 0.8220 |
| V3 | 0.5960 |
| V4 | 0.7886 |
| V5 | 0.5487 |
| V6 | 0.8066 |
| **prosjek** | **0.7403** |

## Postupak

1. **Maska čestica.** Crveni kanal (uz mali udio zelenog i plavog) se zamuti
   (`cv2.GaussianBlur`, sigma = 2) i binarizuje Otsu pragom. Čestice su bakarne i
   svijetle, a izolacija tamna, pa je crveni kanal najjači signal.
2. **Pukotine.** Uske tamne linije između čestica koje prag ne uhvati nalaze se
   black top-hat operacijom (`cv2.morphologyEx`) i privremeno se izbacuju iz maske.
3. **Bazeni.** Računa se `cv2.distanceTransform`. Svaki piksel se "penje" ka
   najbližem lokalnom maksimumu udaljenosti, pa se maska dijeli na mnogo malih
   regiona (bazena).
4. **Spajanje bazena.** Susjedni bazeni se spajaju redom, od najšireg spoja ka
   najužem. Spoj ostaje presječen samo ako je pravo "usko grlo" između dvije
   čestice. Odluka zavisi od tri mjere:
   - koliko je grlo usko u odnosu na manju česticu,
   - koliko udubljenje bi nastalo spajanjem (konveksni omotač, `cv2.convexHull`),
   - koliko je granica tamnija od unutrašnjosti čestica.
5. **Mjerenje.** Za svaku česticu `cv2.findContours` + `cv2.minAreaRect` daju
   orijentisani bounding box. Čestice manje od 100 px se odbacuju.


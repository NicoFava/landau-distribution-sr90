# Analisi Spettro di Perdita di Energia — Distribuzione di Landau ($^{90}\text{Sr}/^{90}\text{Y}$, Si $200\,\mu\text{m}$)

Pipeline Python pulita e riproducibile per ispezionare, convertire e analizzare spettri MCA in formato binario standard **ORTEC `.CHN`** relativi alla perdita di energia di elettroni da sorgente $^{90}\text{Sr}/^{90}\text{Y}$ su un rivelatore al silicio di spessore **$200\,\mu\text{m}$** (analisi interamente in **canali MCA**, senza calibrazione in energia).

## Struttura del Repository

```text
.
├── src/
│   ├── chn_parser.py        # Parser binario ORTEC .CHN (header 32B, uint32, trailer 512B) + controlli anomalie
│   ├── convert_chn.py       # Ispezione e conversione .Chn -> CSV, metadata.json, spectra.root (opzionale)
│   ├── landau_models.py     # Landau pura, Langaus (convenzione ROOT via scipy.stats.landau), modelli 2-componenti
│   └── analyze_landau.py    # Sottrazione fondo, stima range, fit chi2, stabilita' range, diagnostica residui
├── tests/
│   └── test_pipeline.py     # Suite di test automatici (pytest)
├── outputs/
│   ├── fit_summary.md       # Tabella riassuntiva completa (Markdown)
│   ├── fit_summary.tex      # Tabella comparativa pronta per LaTeX (booktabs)
│   └── plots/               # Grafici ad alta risoluzione (PNG 300 DPI + PDF)
├── requirements.txt
├── pyproject.toml
├── .gitignore               # Esclude dati grezzi (*.Chn) e processati (data/), mantiene tracciati i grafici
└── LICENSE
```

> **Nota sui dati**: i file sperimentali grezzi (`landau.Chn`, `background.Chn`) e i file convertiti in `data/processed/` sono esclusi dal controllo di versione tramite `.gitignore`, mentre tutti i grafici (`outputs/plots/`) e le tabelle riassuntive (`outputs/fit_summary.*`) sono inclusi nel repository.

---

## Requisiti e Installazione

Richiede Python `>= 3.10` con **`scipy >= 1.15`** (per `scipy.stats.landau`):

```bash
pip install -r requirements.txt
```

Dipendenze opzionali (rilevate automaticamente, non bloccanti se assenti):
- `iminuit` per la minimizzazione $\chi^2$ via `MIGRAD + HESSE` (altrimenti viene usato `scipy.optimize.curve_fit(..., absolute_sigma=True)`).
- `ROOT` (PyROOT) o `uproot` per l'esportazione opzionale di `data/processed/spectra.root` con istogrammi `TH1D`.

---

## Utilizzo

Posizionare i file `.Chn` del segnale e del fondo nella directory di lavoro (oppure indicarne i percorsi da CLI):

### 1. Ispezione e conversione dei file `.Chn`

```bash
python src/convert_chn.py --signal landau.Chn --background background.Chn
```

Estrae `n_channels`, `real_time`, `live_time`, `dead_time`, conteggi totali e rate medio, verifica eventuali anomalie nei tempi e genera in `data/processed/`:
- `landau.csv` e `background.csv` (`channel,counts,sigma_counts`, con $\sigma = \sqrt{N}$)
- `metadata.json`
- `spectra.root` (solo se PyROOT o `uproot` sono disponibili)

### 2. Analisi, fit e generazione dei grafici

```bash
python src/analyze_landau.py
```

Opzioni principali da CLI (es. per sostituire la misura di fondo o raffinare il range di fit):

```bash
# Riesecuzione con una nuova misura di fondo
python src/convert_chn.py --signal landau.Chn --background background_v2.Chn
python src/analyze_landau.py

# Override manuale del range di fit (es. escludendo il cutoff oltre ch ~4550)
python src/analyze_landau.py --ch-min 448 --ch-max 4400
```

### 3. Test automatici

```bash
pytest -v
```

*(Il test sui file `.Chn` reali viene saltato automaticamente se `landau.Chn` e `background.Chn` non sono presenti nel clone locale.)*

---

## Convenzione dei Parametri di Fit

I parametri `MPV` e `Width` ($\xi$) di `src/landau_models.py` sono mappati **esattamente** sulla convenzione standard **`ROOT::TMath::Landau` / `langaus.C`** usando `scipy.stats.landau`:

$$\text{scale}_{\text{scipy}} = \frac{\pi}{2}\cdot\text{Width}, \qquad \text{loc}_{\text{scipy}} = \text{MPV} + \text{Width}\cdot\left(0.22278298 + \ln\frac{\pi}{2}\right)$$

---

## Riepilogo dei Risultati (Acquisizione $^{90}\text{Sr}/^{90}\text{Y}$, Si $200\,\mu\text{m}$)

- **Segnale**: `live_time = 80270.58 s`, `dead_time = 1.0024%`, `20,061,709` conteggi (`249.93 counts/s`)
- **Fondo**: `live_time = 86011.48 s`, `dead_time = 0.0038%`, `2,025` conteggi (`0.0235 counts/s`)
- **Fattore di scala sul live time**: $k = t_{\text{live, sig}} / t_{\text{live, bkg}} = 0.933254$

| Modello | Spettro | Range [ch] | MPV [ch] | Width ($\xi$) [ch] | $\sigma_G$ [ch] | $\chi^2 / \text{ndf}$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Landau pura** | Fondo sottratto (A) | `[448, 4854]` | `899.38 ± 0.06` | `126.09 ± 0.03` | — | `928097.0 / 4404` (**210.74**) |
| **Langaus (A)** | Fondo sottratto (A) | `[448, 4854]` | `920.99 ± 0.07` | `90.67 ± 0.05` | `146.15 ± 0.09` | `105623.9 / 4403` (**23.99**) |
| **Langaus (B)** | Non sottratto (B) | `[464, 4854]` | `921.02 ± 0.07` | `90.62 ± 0.05` | `146.41 ± 0.10` | `105449.2 / 4387` (**24.04**) |

La tabella completa (incluso lo studio di stabilità e il confronto LaTeX) è disponibile in [`outputs/fit_summary.md`](outputs/fit_summary.md) e [`outputs/fit_summary.tex`](outputs/fit_summary.tex).

---

## Galleria Grafici

### Fit Langaus principale e residui normalizzati
![Fit Langaus su spettro con fondo sottratto](outputs/plots/fit_langaus_subtracted.png)

### Confronto Landau pura vs Langaus (A) vs Langaus (B)
![Confronto modelli Landau pura e Langaus](outputs/plots/fit_models_comparison.png)

### Stabilità dei parametri rispetto al range di fit
![Studio di stabilità rispetto al range di fit](outputs/plots/fit_range_stability.png)

### Diagnostica residui in scala logaritmica e fit bonus a due componenti
![Diagnostica residui in scala logaritmica](outputs/plots/diagnostic_langaus_residuals_log.png)

![Fit bonus a due componenti sulla spalla secondaria](outputs/plots/bonus_two_component_fit.png)

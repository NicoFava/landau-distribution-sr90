# Riepilogo Analisi e Fit Distribuzione di Landau ($^{90}$Sr / $^{90}$Y)

## Contesto Sperimentale e Pre-analisi
- **Rivelatore**: Silicio, spessore `200 um`, analisi in **canali MCA** (nessuna calibrazione in energia).
- **Segnale**: `landau.Chn` — `live_time = 80270.58 s`, `real_time = 81083.38 s`, `dead_time = 1.0024%`, conteggi totali = `20,061,709`.
- **Fondo**: `background.Chn` — `live_time = 86011.48 s`, `real_time = 86014.72 s`, `dead_time = 0.0038%`, conteggi totali = `2,025`.
- **Fattore di scala del fondo**: $k = t_{\text{live, sig}} / t_{\text{live, bkg}} = 0.933254$.
- **Range di fit utilizzato**: `[448, 4500]` (sottratto A), `[464, 4500]` (non sottratto B).
- **Nota stima automatica**: Nessun picco di rumore a bassi canali (taglio LLD hardware attivo); ch_min=448 scelto sul fronte di salita oltre la soglia LLD (>=1.5% del picco), ch_max=4854 dove i conteggi smussati scendono sotto 20/bin.
- **Ottimizzatore**: `scipy.optimize.curve_fit (trf, absolute_sigma=True)` (convenzione parametri identica a `ROOT::TMath::Landau` / `langaus.C`).

## Confronto Fit Baseline (Landau pura vs Langaus)

| Modello | Spettro | Range [ch] | MPV [ch] | Width ($\xi$) [ch] | $\sigma_G$ [ch] | Area | Picco curva [ch] | $\chi^2 / \text{ndf}$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Landau pura | Fondo sottratto (A) | [448, 4500] | 899.90 ± 0.06 | 128.08 ± 0.03 | — | (2.0016e+07 ± 4.57e+03) | 899.9 | 793084.1 / 4050 (**195.82**) |
| Langaus (A) | Fondo sottratto (A) | [448, 4500] | 919.67 ± 0.07 | 93.28 ± 0.05 | 142.80 ± 0.10 | (2.0577e+07 ± 4.62e+03) | 976.9 | 48034.0 / 4049 (**11.86**) |
| Langaus (B) | Non sottratto (B) | [464, 4500] | 919.69 ± 0.07 | 93.26 ± 0.05 | 142.97 ± 0.10 | (2.0579e+07 ± 4.62e+03) | 976.7 | 47824.4 / 4033 (**11.86**) |

### Confronto sistematico (A) Fondo sottratto vs (B) Non sottratto
- $\Delta \text{MPV} = -0.015$ ch (-0.0016%)
- $\Delta \text{Width} = +0.025$ ch (+0.0263%)
- $\Delta \sigma_G = -0.172$ ch (-0.1207%)

## Studio di Stabilita' rispetto al Range di Fit (Langaus sottratto)

| Tipo scan | Range [ch] | MPV [ch] | Width [ch] | $\sigma_G$ [ch] | Picco curva [ch] | $\chi^2 / \text{ndf}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `scan_ch_max` | [448, 1628] | 918.38 ± 0.07 | 105.48 ± 0.11 | 129.83 ± 0.15 | 968.8 | 7.81 (ndf=1177) |
| `scan_ch_max` | [448, 1916] | 918.72 ± 0.07 | 96.32 ± 0.08 | 139.23 ± 0.12 | 974.0 | 15.93 (ndf=1465) |
| `scan_ch_max` | [448, 2203] | 919.36 ± 0.07 | 93.60 ± 0.07 | 142.26 ± 0.11 | 976.4 | 15.84 (ndf=1752) |
| `scan_ch_max` | [448, 2682] | 918.79 ± 0.07 | 95.23 ± 0.06 | 140.30 ± 0.10 | 974.8 | 15.70 (ndf=2231) |
| `scan_ch_max` | [448, 3353] | 918.82 ± 0.07 | 95.21 ± 0.06 | 140.34 ± 0.10 | 974.7 | 13.00 (ndf=2902) |
| `scan_ch_max` | [448, 4023] | 919.35 ± 0.07 | 93.97 ± 0.05 | 141.92 ± 0.10 | 976.3 | 12.26 (ndf=3572) |
| `scan_ch_max` | [448, 4500] | 919.67 ± 0.07 | 93.28 ± 0.05 | 142.80 ± 0.10 | 976.9 | 11.86 (ndf=4049) |
| `scan_ch_min_default` | [388, 4500] | 919.50 ± 0.07 | 93.53 ± 0.05 | 141.80 ± 0.09 | 976.2 | 12.02 (ndf=4109) |
| `scan_ch_min_core` | [388, 1628] | 918.35 ± 0.07 | 105.61 ± 0.11 | 129.56 ± 0.14 | 968.5 | 7.86 (ndf=1237) |
| `scan_ch_min_default` | [418, 4500] | 919.64 ± 0.07 | 93.33 ± 0.05 | 142.57 ± 0.09 | 976.4 | 11.80 (ndf=4079) |
| `scan_ch_min_core` | [418, 1628] | 918.41 ± 0.07 | 105.33 ± 0.11 | 130.13 ± 0.14 | 969.0 | 7.69 (ndf=1207) |
| `scan_ch_min_default` | [448, 4500] | 919.67 ± 0.07 | 93.28 ± 0.05 | 142.80 ± 0.10 | 976.9 | 11.86 (ndf=4049) |
| `scan_ch_min_core` | [448, 1628] | 918.38 ± 0.07 | 105.48 ± 0.11 | 129.83 ± 0.15 | 968.8 | 7.81 (ndf=1177) |
| `scan_ch_min_default` | [498, 4500] | 919.75 ± 0.07 | 93.08 ± 0.05 | 143.65 ± 0.10 | 977.4 | 11.88 (ndf=3999) |
| `scan_ch_min_core` | [498, 1628] | 918.37 ± 0.07 | 105.59 ± 0.11 | 129.58 ± 0.16 | 968.5 | 8.09 (ndf=1127) |
| `scan_ch_min_default` | [548, 4500] | 919.75 ± 0.07 | 92.65 ± 0.05 | 145.68 ± 0.11 | 977.9 | 11.63 (ndf=3949) |
| `scan_ch_min_core` | [548, 1628] | 918.36 ± 0.07 | 105.25 ± 0.12 | 130.38 ± 0.17 | 969.0 | 8.33 (ndf=1077) |
| `scan_ch_min_default` | [598, 4500] | 919.37 ± 0.07 | 91.95 ± 0.05 | 149.28 ± 0.13 | 979.5 | 11.05 (ndf=3899) |
| `scan_ch_min_core` | [598, 1628] | 918.21 ± 0.07 | 104.28 ± 0.12 | 132.87 ± 0.20 | 970.2 | 8.22 (ndf=1027) |

## Diagnostica Residui (Scala Logaritmica) ed Eventuale Fit Bonus
Rilevate le seguenti regioni con eccesso coerente (media mobile 31 bin dei residui normalizzati $> +3\sigma$):
- **[695, 859] ch** (`near_peak_shape_deviation`): picco eccesso a ch `782`, max media mobile = `+6.48 sigma`, media nella regione = `+4.92 sigma`, max Dati/Fit = `1.05`.
- **[1241, 1539] ch** (`near_peak_shape_deviation`): picco eccesso a ch `1372`, max media mobile = `+6.53 sigma`, media nella regione = `+5.21 sigma`, max Dati/Fit = `1.07`.
- **[2391, 2764] ch** (`high_channel_shoulder`): picco eccesso a ch `2569`, max media mobile = `+5.89 sigma`, media nella regione = `+4.74 sigma`, max Dati/Fit = `1.22`.

### Confronto Fit Bonus a Due Componenti (sullo stesso range della Langaus A)

| Modello | Range [ch] | Parametri principali | $\chi^2 / \text{ndf}$ |
| :--- | :---: | :--- | :---: |
| Langaus singola (A) | [448, 4500] | MPV=919.67±0.07, W=93.28±0.05, $\sigma_G$=142.80±0.10 | 48034.0 / 4049 (**11.86**) |
| Bonus: Langaus + Gauss | [448, 4500] | MPV=920.47±0.07, W=91.03±0.06, $\sigma_G$=145.45±0.10; Gauss: $\mu$=2571.5±2.0, $\sigma$=164.0±2.1 | 37095.2 / 4046 (**9.17**) |
| Bonus: Doppia Langaus | [448, 4500] | C1: MPV=920.48±0.07, W=91.01±0.06, $\sigma_G$=145.47±0.10; C2: MPV=2551.7±7.4, W=5.0±2.6, $\sigma_G$=157.6±3.2 | 37167.4 / 4045 (**9.19**) |

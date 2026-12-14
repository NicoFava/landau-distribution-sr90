# Riepilogo Analisi e Fit Distribuzione di Landau ($^{90}$Sr / $^{90}$Y)

## Contesto Sperimentale e Pre-analisi
- **Rivelatore**: Silicio, spessore `200 um`, analisi in **canali MCA** (nessuna calibrazione in energia).
- **Segnale**: `landau.Chn` — `live_time = 80270.58 s`, `real_time = 81083.38 s`, `dead_time = 1.0024%`, conteggi totali = `20,061,709`.
- **Fondo**: `background.Chn` — `live_time = 86011.48 s`, `real_time = 86014.72 s`, `dead_time = 0.0038%`, conteggi totali = `2,025`.
- **Fattore di scala del fondo**: $k = t_{\text{live, sig}} / t_{\text{live, bkg}} = 0.933254$.
- **Range di fit utilizzato**: `[448, 4854]` (sottratto A), `[464, 4854]` (non sottratto B).
- **Nota stima automatica**: Nessun picco di rumore a bassi canali (taglio LLD hardware attivo); ch_min=448 scelto sul fronte di salita oltre la soglia LLD (>=1.5% del picco), ch_max=4854 dove i conteggi smussati scendono sotto 20/bin.
- **Ottimizzatore**: `scipy.optimize.curve_fit (trf, absolute_sigma=True)` (convenzione parametri identica a `ROOT::TMath::Landau` / `langaus.C`).

## Confronto Fit Baseline (Landau pura vs Langaus)

| Modello | Spettro | Range [ch] | MPV [ch] | Width ($\xi$) [ch] | $\sigma_G$ [ch] | Area | Picco curva [ch] | $\chi^2 / \text{ndf}$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Landau pura | Fondo sottratto (A) | [448, 4854] | 899.38 ± 0.06 | 126.09 ± 0.03 | — | (1.9815e+07 ± 4.54e+03) | 899.7 | 928097.0 / 4404 (**210.74**) |
| Langaus (A) | Fondo sottratto (A) | [448, 4854] | 920.99 ± 0.07 | 90.67 ± 0.05 | 146.15 ± 0.09 | (2.0477e+07 ± 4.59e+03) | 980.2 | 105623.9 / 4403 (**23.99**) |
| Langaus (B) | Non sottratto (B) | [464, 4854] | 921.02 ± 0.07 | 90.62 ± 0.05 | 146.41 ± 0.10 | (2.0479e+07 ± 4.60e+03) | 980.0 | 105449.2 / 4387 (**24.04**) |

### Confronto sistematico (A) Fondo sottratto vs (B) Non sottratto
- $\Delta \text{MPV} = -0.028$ ch (-0.0030%)
- $\Delta \text{Width} = +0.049$ ch (+0.0538%)
- $\Delta \sigma_G = -0.260$ ch (-0.1782%)

## Studio di Stabilita' rispetto al Range di Fit (Langaus sottratto)

| Tipo scan | Range [ch] | MPV [ch] | Width [ch] | $\sigma_G$ [ch] | Picco curva [ch] | $\chi^2 / \text{ndf}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `scan_ch_max` | [448, 1628] | 918.38 ± 0.07 | 105.48 ± 0.11 | 129.83 ± 0.15 | 968.8 | 7.81 (ndf=1177) |
| `scan_ch_max` | [448, 1916] | 918.72 ± 0.07 | 96.32 ± 0.08 | 139.23 ± 0.12 | 974.0 | 15.93 (ndf=1465) |
| `scan_ch_max` | [448, 2203] | 919.36 ± 0.07 | 93.60 ± 0.07 | 142.26 ± 0.11 | 976.4 | 15.84 (ndf=1752) |
| `scan_ch_max` | [448, 2682] | 918.79 ± 0.07 | 95.23 ± 0.06 | 140.30 ± 0.10 | 974.8 | 15.70 (ndf=2231) |
| `scan_ch_max` | [448, 3353] | 918.82 ± 0.07 | 95.21 ± 0.06 | 140.34 ± 0.10 | 974.7 | 13.00 (ndf=2902) |
| `scan_ch_max` | [448, 4023] | 919.35 ± 0.07 | 93.97 ± 0.05 | 141.92 ± 0.10 | 976.3 | 12.26 (ndf=3572) |
| `scan_ch_max` | [448, 4854] | 920.99 ± 0.07 | 90.67 ± 0.05 | 146.15 ± 0.09 | 980.2 | 23.99 (ndf=4403) |
| `scan_ch_min_default` | [388, 4854] | 920.77 ± 0.07 | 90.97 ± 0.05 | 144.91 ± 0.09 | 978.8 | 24.08 (ndf=4463) |
| `scan_ch_min_core` | [388, 1628] | 918.35 ± 0.07 | 105.61 ± 0.11 | 129.56 ± 0.14 | 968.5 | 7.86 (ndf=1237) |
| `scan_ch_min_default` | [418, 4854] | 920.94 ± 0.07 | 90.75 ± 0.05 | 145.81 ± 0.09 | 979.3 | 23.88 (ndf=4433) |
| `scan_ch_min_core` | [418, 1628] | 918.41 ± 0.07 | 105.33 ± 0.11 | 130.13 ± 0.14 | 969.0 | 7.69 (ndf=1207) |
| `scan_ch_min_default` | [448, 4854] | 920.99 ± 0.07 | 90.67 ± 0.05 | 146.15 ± 0.09 | 980.2 | 23.99 (ndf=4403) |
| `scan_ch_min_core` | [448, 1628] | 918.38 ± 0.07 | 105.48 ± 0.11 | 129.83 ± 0.15 | 968.8 | 7.81 (ndf=1177) |
| `scan_ch_min_default` | [498, 4854] | 921.10 ± 0.07 | 90.41 ± 0.05 | 147.29 ± 0.10 | 980.5 | 24.06 (ndf=4353) |
| `scan_ch_min_core` | [498, 1628] | 918.37 ± 0.07 | 105.59 ± 0.11 | 129.58 ± 0.16 | 968.5 | 8.09 (ndf=1127) |
| `scan_ch_min_default` | [548, 4854] | 921.11 ± 0.07 | 89.89 ± 0.05 | 149.74 ± 0.11 | 981.9 | 23.79 (ndf=4303) |
| `scan_ch_min_core` | [548, 1628] | 918.36 ± 0.07 | 105.25 ± 0.12 | 130.38 ± 0.17 | 969.0 | 8.33 (ndf=1077) |
| `scan_ch_min_default` | [598, 4854] | 920.68 ± 0.07 | 89.09 ± 0.05 | 153.92 ± 0.13 | 982.2 | 23.13 (ndf=4253) |
| `scan_ch_min_core` | [598, 1628] | 918.21 ± 0.07 | 104.28 ± 0.12 | 132.87 ± 0.20 | 970.2 | 8.22 (ndf=1027) |

## Diagnostica Residui (Scala Logaritmica) ed Eventuale Fit Bonus
Rilevate le seguenti regioni con eccesso coerente (media mobile 31 bin dei residui normalizzati $> +3\sigma$):
- **[687, 872] ch** (`near_peak_shape_deviation`): picco eccesso a ch `782`, max media mobile = `+7.53 sigma`, media nella regione = `+5.59 sigma`, max Dati/Fit = `1.06`.
- **[1255, 1574] ch** (`near_peak_shape_deviation`): picco eccesso a ch `1391`, max media mobile = `+6.71 sigma`, media nella regione = `+5.35 sigma`, max Dati/Fit = `1.07`.
- **[2363, 2825] ch** (`high_channel_shoulder`): picco eccesso a ch `2569`, max media mobile = `+6.75 sigma`, media nella regione = `+5.19 sigma`, max Dati/Fit = `1.26`.

### Confronto Fit Bonus a Due Componenti (sullo stesso range della Langaus A)

| Modello | Range [ch] | Parametri principali | $\chi^2 / \text{ndf}$ |
| :--- | :---: | :--- | :---: |
| Langaus singola (A) | [448, 4854] | MPV=920.99±0.07, W=90.67±0.05, $\sigma_G$=146.15±0.09 | 105623.9 / 4403 (**23.99**) |
| Bonus: Langaus + Gauss | [448, 4854] | MPV=922.15±0.07, W=87.68±0.06, $\sigma_G$=149.63±0.10; Gauss: $\mu$=2565.8±2.0, $\sigma$=203.2±2.1 | 88998.5 / 4400 (**20.23**) |
| Bonus: Doppia Langaus | [448, 4854] | C1: MPV=922.15±0.07, W=87.68±0.06, $\sigma_G$=149.64±0.10; C2: MPV=2545.6±7.5, W=5.0±2.5, $\sigma_G$=195.7±3.1 | 89167.5 / 4399 (**20.27**) |

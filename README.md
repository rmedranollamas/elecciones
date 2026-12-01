# Elecciones España — Tracker Electoral y Predictor Probabilístico del Congreso (LOREG Art. 163)

Sistema estadístico completo para el **seguimiento demoscópico continuo y la predicción probabilística de escaños al Congreso de los Diputados**, calibrado fuera de muestra sobre las **seis convocatorias generales de 2015 a 2026 (`2015-D` .. `2026-N` · `312` carreras provinciales · `2.100` escaños)**, anclado en los resultados provinciales del **29 de noviembre de 2026 (29-N)** y compilado en un tablero editorial autónomo (`docs/index.html`).

> Por defecto (`--cycle next`), el modelo opera como **tracker electoral continuo** (*nowcast* "si hoy se celebraran elecciones", calibrando sesgos y precisión histórica con el mayor peso en el 29-N). Con `--cycle 2026-11 --as-of YYYY-MM-DD` se puede reproducir íntegramente la campaña del 29-N en cualquier fecha histórica.

---

## Características principales

- **Motor exacto LOREG Art. 163 (`dhondt.py`)**:
  - Barrera legal del **3%** sobre voto válido provincial (**candidaturas + voto en blanco**), regla de mayoría simple (`0%`) en **Ceuta (51)** y **Melilla (52)**, y desempate legal estricto por mayor número total de votos (`Art. 163.1.d`).
  - Verificado con **0 discrepancias sobre 2.100 escaños históricos** (`2015-D`, `2016-J`, `2019-A`, `2019-N`, `2023-J`, `2026-N`) y `0` discrepancias en las elecciones europeas de junio de 2024 (`BOE-A-2024-15344`).
- **Ingesta oficial y demoscópica (`fetch`)**:
  - Resultados oficiales por circunscripción (`data/elections/congress_2015_12.csv` .. `congress_2026_11.csv`), catálogo electoral actualizado (`BOE-A-2026-20742` y proclamación `BOE-A-2026-23103`: **Madrid 38 escaños**, **Cádiz 8 escaños**, máscara binaria exacta $M_{c,p} \in \{0,1\}$ con `UPN_PP` en Navarra).
  - Parser de tablas MediaWiki de Wikipedia histórico y continuo (`national_2015_2023.csv`, `national_2026.csv`, `regional_2026.csv`, `national_tracker.csv`, `regional_tracker.csv`), tabulaciones del **CIS Preelectoral #3584 (`N = 45.074`)** con desesgado IPF (`cis_3584_provincial.csv`), verificación cruzada *Brújula 29N* y parches manuales (`manual_polls_next.csv` y `manual_polls_2026.csv`).
- **Modelado estadístico en cuatro etapas**:
  - **Etapa 1 — Calibración demoscópica y agregación nacional**:
    - Índice de encuestadoras (`pollster_ratings.csv`): MAE ponderado por recencia (mayor peso en el ciclo **29-N** con encogimiento *Empirical Bayes* proporcional a la profundidad muestral), grados `A/B/C`, detección de *herding* y efectos de casa anclados en resultados reales preservando sesgos direccionales.
    - **Etapa 1A (`kernel`)**: promedio ponderado por grado, decaimiento exponencial de recencia (vida media de campaña/no-campaña), tope de tamaño muestral efectivo (`N_eff`), penalización por solapamiento en *trackings* diarios, ajuste de *house effects* a lo Jackman y conmutador `--exclude-cis-headline`.
    - **Etapa 1B (`state_space`)**: filtro/suavizador dinámico en espacio de razón logarítmica aditiva (**ALR**) con deriva estocástica entre olas o durante veda electoral.
    - **Ensemble calibrado (`ensemble`)**: combinación lineal convexa calibrada mediante backtest LOOCV (`0.05 Kernel + 0.95 Espacio-Estado`).
  - **Etapa 2 — Proyección provincial IPF (`provincial.py`)**:
    - En modo continuo (`--cycle next`), parte directamente del vector provincial exacto del **29-N (`congress_2026_11.csv`)** y rastrilla el *swing* nacional mediante IPF respetando la máscara $M_{c,p}$ y el voto en blanco real del 29-N, integrando encuestas autonómicas/provinciales posteriores (`regional_tracker.csv`).
    - En modo histórico (`--cycle 2026-11`), utiliza el prior provincial + matrices de transferencia de coaliciones (`UPN–PP`, `FA`/`Podemos`/`Compromís-FV`/`UPC`/`Ara Més`/`Adelante`, `SALF`, `AC`) y desesgado *Empirical Bayes* con el CIS #3584 y sondeos regionales.
  - **Etapa 3 — Simulador Monte Carlo jerárquico Student-$t$ (`covariance.py`, `simulator.py`)**:
    - `50.000` simulaciones vectorizadas sobre celdas activas ($M_{c,p}=1$).
    - Descomposición jerárquica de errores en log-razón (**Nacional + CCAA + Provincial**) con colas pesadas Student-$t$ ($\nu = 4.5$, $\sigma_{\text{nac}}=0.1351$, $\sigma_{\text{CCAA}}=0.0977$, $\sigma_{\text{prov}}=0.0653$), choques correlacionados de bloque izquierda/derecha, covariancia posterior de Etapa 1 y variación estocástica de participación y voto en blanco.
    - Clasificación de escaños en niveles de certidumbre: **Seguro** ($\ge 99\%$), **Probable** ($75\text{–}99\%$), **En juego** ($25\text{–}75\%$), **Remoto** ($5\text{–}25\%$).
  - **Etapa 4 — Investidura Art. 99 CE (`investiture.py`)**:
    - Probabilidades de **1.ª votación** ($\ge 176$ escaños, mayoría absoluta), **2.ª votación** (mayoría simple estricta $\text{Sí} > \text{No}$ con reglas explícitas de abstención) y riesgo de bloqueo institucional / repetición electoral (**Art. 99.5 CE**).
- **Tablero editorial cero-backend (`docs/index.html`)**:
  - Hemiciclo interactivo SVG de 350 escaños, cartograma de las 52 circunscripciones con inspector D'Hondt dinámico (en modo base y bajo escenarios contrafactuales / *"What-If"*), serie temporal continua desde el 29-N, simulador en vivo *"What-If"* sobre las 52 circunscripciones y constructor de pactos de investidura.

---

## Calibración histórica fuera de muestra (LOOCV 2015–2026)

Evaluado de manera estricta fuera de muestra dejando fuera cada elección completa (calibrando sesgos/pesos históricos y proyecciones provinciales de forma causal únicamente con convocatorias anteriores, sin datos de veda ni proyecciones futuras en 29-N; `312` carreras provinciales · `2.100` escaños · horizontes `T-15d`, `T-6d`, `T-1d`):

| Motor | MAE Voto (P / N) | MAE Esc. (P / N) | Brier / LogLoss | Cob. Voto 80/95 (P) | Cob. Voto 80/95 (N) | Cob. Esc. 80/95 (N) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Stage 1B Espacio-Estado** | 2.41 / 0.95 pp | 0.361 / 3.08 | 0.0696 / 0.240 | 74.7% / 84.2% | 88.4% / 98.3% | 89.2% / 94.2% |
| **Ensemble Calibrado** | 2.39 / 0.96 pp | 0.358 / 3.06 | 0.0698 / 0.242 | 74.9% / 84.3% | 89.5% / 98.3% | 87.3% / 93.8% |
| **Stage 1A Kernel** | 2.50 / 1.02 pp | 0.364 / 3.33 | 0.0717 / 0.244 | 75.2% / 86.3% | 84.3% / 98.3% | 86.2% / 95.3% |

*(En el horizonte final `T-1d`, el ensemble alcanza un MAE de **0.85 pp** en voto nacional, **2.23 pp** en voto provincial y **2.73 escaños** nacionales; en el fold causal `2026-11`, logra **0.60 pp** en voto nacional y **1.75 escaños**).*

Tasa empírica de acierto por nivel de certidumbre fuera de muestra (`2015–2026`):
- **Seguro ($\ge 99\%$)** → **99.8%** (`2.247 / 2.252`)
- **Probable ($75\text{–}99\%$)** → **94.8%** (`2.531 / 2.671`)
- **En juego ($25\text{–}75\%$)** → **53.5%** (`1.346 / 2.518`)
- **Remoto ($5\text{–}25\%$)** → **5.8%** (`140 / 2.396`)

---

## Instalación y uso del CLI

```bash
# Instalar dependencias con uv
uv sync --frozen

# Ejecutar toda la cadena en modo tracker continuo (ingesta -> ratings -> backtest -> forecast -> dashboard)
uv run elecciones run-all --offline

# Comandos individuales (tracker por defecto: --cycle next)
uv run elecciones fetch --offline                              # Validar snapshots, tracker y metadata BOE
uv run elecciones ratings                                      # Calcular MAE y sesgos calibrados (2015-2026)
uv run elecciones backtest                                     # Calibración LOOCV 2015-2026 (312 carreras)
uv run elecciones forecast --n-sims 50000                      # Simulación 50k -> forecast_tracker.json
uv run elecciones forecast --exclude-cis-headline              # Sensibilidad sin CIS en titular
uv run elecciones dashboard                                    # Compilar docs/index.html (modo tracker)

# Replay histórico de la campaña del 29-N
uv run elecciones forecast --cycle 2026-11 --as-of 2026-11-23  # Simular 29-N -> forecast_29n.json
uv run elecciones dashboard --cycle 2026-11                    # Compilar tablero histórico 29-N

# Reparto LOREG Art. 163 ad-hoc
uv run elecciones allocate -i distrito.json --json
```

### Añadir, corregir o excluir encuestas manualmente

Edita [`data/polls/manual_polls_next.csv`](data/polls/manual_polls_next.csv) (o [`data/polls/manual_polls_2026.csv`](data/polls/manual_polls_2026.csv) para *replays* del 29-N, o pasa `--manual-polls /ruta/overlay.csv` a `elecciones forecast`) con filas `action=add`, `action=override` o `action=exclude` para incorporar sondeos nuevos, corregir erratas o descartar olas concretas antes de simular.

### Experimentación, sensibilidad y barridos de parámetros

Consulta la guía completa en **[`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md)** para ejecutar experimentos aislados sin sobrescribir `data/outputs/` ni `docs/index.html`:
- Aislamiento de salidas (`-o /tmp/...`) y *sandboxes* completos con `ELECCIONES_REPO_ROOT`.
- Ablaciones de motor (`--engine ensemble|kernel|state_space`), exclusión de CIS (`--exclude-cis-headline`), ciclo (`--cycle next|2026-11`) y *replays* históricos en el tiempo (`--as-of YYYY-MM-DD`).
- Superposición de sondeos hipotéticos (`--manual-polls`) y horizontes personalizados en LOOCV (`elecciones backtest --horizons ...`).
- Barridos programáticos en Python sobre colas Student-$t$ (`HierarchicalCovarianceConfig`), hiperparámetros de Etapas 1–2 (`ModelHyperparameters`), matrices de transferencia de coaliciones (`coalition_transfers.json`) y pactos de investidura Art. 99 personalizados.

---

## Cumplimiento legal: Veda Electoral (LOREG Art. 69.7)

En cumplimiento del **artículo 69.7 de la LOREG** (prohibición de publicación y difusión de sondeos electorales durante los cinco días anteriores a la votación), tanto el CLI (`fetch`, `run-all` cuando aplica a una convocatoria con fecha de votación fijada como `--cycle 2026-11`) como el flujo automático [`.github/workflows/update_forecast.yml`](.github/workflows/update_forecast.yml) comprueban la zona horaria `Europe/Madrid` y bloquean la ingesta/publicación durante la ventana electoral (`2026-11-24 00:00:00 CET` a `2026-11-29 20:00:00 CET` en `2026-11`). El modo continuo inter-electoral (`--cycle next`) no está sujeto a veda activa.

Puedes verificar el guardián localmente con:
```bash
uv run elecciones fetch --offline --cycle 2026-11 --respect-blackout --now 2026-11-25T12:00:00+01:00
```

---

## Calidad, pruebas y CI/CD

```bash
uv run ruff check .
uv run mypy src tests
uv run pytest
```

- [`.github/workflows/ci.yml`](.github/workflows/ci.yml): ejecuta `ruff`, toda la batería `pytest`, pruebas de humo del CLI y verificación del bloqueo Art. 69.7 en cada *push* y *pull request*.
- [`.github/workflows/update_forecast.yml`](.github/workflows/update_forecast.yml): cron dos veces al día (`07:17` y `19:17 UTC`) con corte legal LOREG Art. 69.7 y despliegue automático en GitHub Pages desde `docs/`.

---

This is not an official Google product.

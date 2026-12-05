# Diseño del Sistema: AlphaPulse Engine con Transformer Multi-Horizonte y API `yfinance`

**Basado en:** [Proyecto_Propuesta.pdf](../Proyecto_Propuesta.pdf)  
**Institución:** IPN — ESCOM | Redes Neuronales y Aprendizaje Profundo  
**Objetivo:** Diseñar e implementar la arquitectura modular **AlphaPulse Engine** adaptada a datos reales de mercado mediante la API de `yfinance`, integrando un **Transformer Temporal Multi-Horizonte en PyTorch** dentro del Módulo 5 (Núcleo Predictivo Profundo Multimodal) para pronosticar precios futuros ($t+1, \dots, t+H$) bajo validación cronológica estricta (*walk-forward validation*).

---

## 1. Visión General y Adaptación de la Propuesta a `yfinance`

La propuesta original concibe el análisis financiero como un **proceso secuencial y jerárquico de refinamiento de información** en 5 módulos alineados al programa académico, conectados sobre un flujo común de datos con interfaz homogénea (`fit`, `predict`, `get_state`).

Dado que la fuente de datos seleccionada es **`yfinance`** (Yahoo Finance API), la tabla siguiente documenta cómo se mapean las entradas de la propuesta original a señales reales observables sin pérdida de rigor teórico ni *lookahead bias*:

| Entrada / Concepto en `Proyecto_Propuesta.pdf` | Fuente real vía `yfinance` / Proxy Cuantitativo | Módulo que la consume |
| :--- | :--- | :--- |
| Series de precios y retornos multi-activo | `yf.download(tickers)` — OHLCV ajustado (`Close`, `Open`, `High`, `Low`, `Volume`) e índices (`^VIX`, `^GSPC`) | Todos (Módulos 1–5) |
| Dispersión *bid-ask* y profundidad de libro de órdenes | **Proxies de microestructura OHLCV**: rango relativo $(H-L)/C$, estimador de spread *High-Low* de Corwin-Schultz y ratio de iliquidez de Amihud $|r_t| / \text{DollarVolume}_t$ | Módulo 1 (Salvaguarda) y Módulo 5 |
| Superficie de volatilidad implícita (opciones) | `yf.Ticker(t).options` + `option_chain(exp)` (strike, vencimiento, `impliedVolatility`); con *fallback* a superficie de volatilidad realizada multi-ventana si el activo no lista opciones | Módulo 3 (Redes RBF) |
| Noticias corporativas y sentimiento | `yf.Ticker(t).news` (titulares y resúmenes recientes) procesados mediante codificador sintáctico/léxico estructurado | Módulo 1 (choque) y Módulo 5 |

---

## 2. Arquitectura General y Flujo de Datos

```mermaid
flowchart TD
    ING["Ingesta de Mercado (yfinance)<br/>OHLCV multi-activo, ^VIX, Opciones, Noticias"] --> FEAT["Ingeniería de Características<br/>(Sin lookahead bias)"]
    FEAT --> M1{"¿Riesgo Crítico?<br/>Módulo 1: McCulloch-Pitts<br/>y = Θ(Σ w_i x_i - θ) · (1 - z_1)"}

    M1 -- "y = 0 (z_1 = 1 o fallo)" --> CB["Bloqueo Operacional<br/>(Circuit Breaker Activo)"]
    M1 -- "y = 1 (Mercado Seguro)" --> M4["Módulo 4: Contexto No Supervisado<br/>Kohonen SOM 2D + Fuzzy ART"]
    M1 -- "y = 1 (Mercado Seguro)" --> M2["Módulo 2: Línea Base Lineal<br/>Perceptrón Simple & MLP"]

    M4 --> M3["Módulo 3: Memoria y Ajuste Local<br/>Red Hopfield + Redes RBF + RNN Base"]
    M4 --> M5["Módulo 5: Núcleo Profundo Multimodal<br/>Autoencoder + CNN 2D (GAF) + Sentimiento<br/>+ Temporal Transformer Multi-Horizonte"]
    M2 --> M5
    M3 --> SIG["Generación de Señal, Pronóstico P_(t+1..t+H)<br/>y Portafolio / Backtest Walk-Forward"]
    M5 --> SIG
```

### Contrato de Desacoplamiento Modular (`core/base.py`)

Cada módulo hereda de `AlphaPulseModule` y expone exactamente la interfaz especificada en la Sección 5.2 de la propuesta:

- `fit(data, **kwargs) -> self`: Entrena o calibra el módulo **exclusivamente** sobre el segmento temporal de entrenamiento del fold actual.
- `predict(data, **kwargs) -> dict | np.ndarray`: Ejecuta inferencia causal sobre datos nuevos sin mutar estado interno de entrenamiento.
- `get_state() -> dict`: Serializa métricas internas, parámetros aprendidos, diagnósticos y estado operacional para auditoría y trazabilidad.

---

## 3. Diseño Detallado por Módulo

### 3.1. Módulo 1: Motor Lógico de Salvaguarda (Unidad I — McCulloch-Pitts)
- **Propósito:** Actuar como *circuit breaker* determinista antes de generar señales de inversión o inferencia de portafolio.
- **Entradas excitatorias binarias ($x_i \in \{0, 1\}$, pesos $w_i = +1$):**
  1. $x_1$: Proxy de dispersión intradía $(H_t - L_t) / C_t \le \tau_{\text{spread}}$.
  2. $x_2$: Liquidez mínima operativa $\text{Volume}_t / \text{SMA}_{20}(\text{Volume}) \ge \tau_{\text{liq}}$.
  3. $x_3$: Varianza local acotada $\sigma_{20, t} \le \tau_{\text{var}}$.
- **Entrada inhibitoria absoluta ($z_1 \in \{0, 1\}$):** Se activa ($z_1 = 1$) ante valores `NaN`/corruptos, caída/gap diario extremo $|r_t| > k_{\text{shock}} \cdot \sigma_{60}$, o choque de volatilidad implícita (`^VIX` $> \tau_{\text{vix}}$).
- **Regla de disparo:**
  $$y = \Theta\!\left(\sum_{i=1}^{3} w_i x_i - \theta\right) \cdot (1 - z_1), \quad \theta = 2 \text{ (o } 3 \text{ en modo estricto)}$$

### 3.2. Módulo 2: Clasificación de Tendencia y Línea Base (Unidad II — El Perceptrón)
- **Perceptrón Simple:** Clasificador lineal $\hat{y}_t = \text{sign}(\mathbf{w}^T \mathbf{x}_t + b)$ entrenado con la regla del perceptrón sobre $\mathbf{x}_t = [\Delta P_{t-1}, \Delta V_{t-1}]$ para establecer la cota inferior de separabilidad lineal en datos bursátiles.
- **Perceptrón Multicapa (MLP en PyTorch):** Red feedforward no lineal (`Linear -> BatchNorm -> ReLU -> Dropout -> Linear`) entrenada con BCEWithLogitsLoss sobre indicadores técnicos y variables macroeconómicas (`^VIX`, `^GSPC`) para contrastar convergencia y F1-Score frente al perceptrón simple.

### 3.3. Módulo 3: Reconocedor de Patrones y Estimación de Volatilidad (Unidad III)
- **Memoria Asociativa de Hopfield:** Almacena prototipos bipolares $S \in \{-1, 1\}^{N \times N}$ ($8 \times 8$) de patrones técnicos clásicos (*Doble Suelo*, *Doble Techo*, *Hombro-Cabeza-Hombro*, *Vela Doji*). Ante una ventana ruidosa binarizada, converge de manera asíncrona minimizando la función de energía:
  $$E = -\frac{1}{2}\sum_i \sum_j w_{ij} s_i s_j$$
  entregando el patrón recuperado, su similitud coseno y energía normalizada como señal auxiliar.
- **Red de Función de Base Radial (RBF):** Interpolador gaussiano $\phi(r) = \exp(-\gamma r^2)$ con centros determinados por $K$-Means sobre pares $(\text{Moneyness } K/S, \text{DTE})$ y pesos resueltos por regresión Ridge sobre la volatilidad implícita de cadenas de opciones de `yfinance` (con respaldo en superficie de volatilidad realizada si el ticker carece de opciones).
- **MLP Recurrente (RNN supervisada):** Red recurrente ligera para estimar retorno a corto plazo ($t+1$) condicionado a la trayectoria inmediata, sirviendo como comparativa supervisada clásica frente al Transformer.

### 3.4. Módulo 4: Detección No Supervisada de Regímenes y Portafolio (Unidad IV)
- **Mapa Auto-Organizado de Kohonen (SOM 2D):** Proyecta el espacio de métricas financieras de múltiples activos $(\text{Beta}, \text{Sharpe}, \text{Max Drawdown}, \text{Volatilidad}, \text{Retorno})$ sobre una retícula $G_x \times G_y$ preservando relaciones topológicas. Permite construir un portafolio diversificado seleccionando activos con mayor distancia euclidiana en la retícula y menor correlación empírica.
- **Fuzzy ART (Adaptive Resonance Theory):** Clasifica dinámicamente el régimen vigente del mercado usando codificación complementaria $[a, 1-a]$ y parámetro de vigilancia $\rho \in [0, 1]$:
  $$\frac{\|\mathbf{I} \wedge \mathbf{w}_J\|_1}{\|\mathbf{I}\|_1} \ge \rho$$
  Si ningún prototipo satisface el criterio de vigilancia, crea una nueva categoría de régimen (plasticidad ante crisis o rupturas estructurales inéditas).

---

## 4. Módulo 5: Núcleo Predictivo Profundo Multimodal con Transformer

Este módulo constituye el corazón predictivo del sistema para estimar precios futuros $\hat{P}_{t+1}, \dots, \hat{P}_{t+H}$.

```mermaid
flowchart LR
    SEQ["Ventana Temporal X_(t-L+1..t)<br/>OHLCV + Técnicos + Macro (^VIX, ^GSPC)"] --> PROJ["Proyección Lineal +<br/>Positional Encoding"]
    AE["Autoencoder Profundo<br/>Retornos Multi-Activo -> z_ae + Error Sistémico"] --> CTX["Fusión Multimodal<br/>Context Token [CTX]"]
    GAF["CNN 2D sobre GAF<br/>(Gramian Angular Field) -> z_gaf"] --> CTX
    MOD34["Contexto Módulos 3 y 4<br/>Régimen Fuzzy ART + Hopfield + RBF + Sentimiento"] --> CTX

    CTX --> ENC["Pre-LN Transformer Encoder<br/>(N capas Multi-Head Attention + GELU)"]
    PROJ --> ENC
    ENC --> DEC["Horizon Cross-Attention Decoder<br/>Queries aprendibles para h = 1..H"]
    DEC --> HEAD["Cabeza Cuantílica Multi-Horizonte<br/>r̂_(t+h) para q = 0.10, 0.50, 0.90"]
    HEAD --> REC["Reconstrucción de Precio Futuro<br/>P̂_(t+h) = P_t · exp(r̂_(t→t+h))"]
```

### Decisiones Clave de Diseño del Transformer
1. **Predicción de Retornos Logarítmicos Acumulados + Reconstrucción de Precio:**  
   Predecir directamente precios brutos ($P_{t+h}$) falla ante tendencias no estacionarias y cambios de régimen de escala. Por ello, el Transformer predice los retornos logarítmicos acumulados $\hat{r}_{t \to t+h} = \ln(\hat{P}_{t+h} / P_t)$ para $h \in \{1, \dots, H\}$ y reconstruye:
   $$\hat{P}_{t+h}^{(q)} = P_t \cdot \exp\!\left(\hat{r}_{t \to t+h}^{(q)}\right)$$
2. **Incertidumbre vía Cuantiles (Pinball Loss + Huber):**  
   La cabeza de salida produce tres cuantiles $(q_{0.10}, q_{0.50}, q_{0.90})$ por cada horizonte $h$, entrenados con la pérdida combinada:
   $$\mathcal{L} = \sum_{q \in \{0.1, 0.5, 0.9\}} \mathcal{L}_{\text{pinball}}(y, \hat{y}^{(q)}; q) + \lambda_{\text{huber}} \mathcal{L}_{\text{Huber}}(y, \hat{y}^{(0.5)})$$
   Esto entrega tanto el precio esperado (mediana $q_{0.50}$) como bandas de confianza probabilísticas $[P^{(0.10)}, P^{(0.90)}]$ para gestión de riesgo.
3. **Regularización Contra Ruido Financiero:**  
   - Arquitectura **Pre-LN** (`norm_first=True`) para estabilidad de gradientes en secuencias ruidosas.
   - **Dropout** en embeddings, atención y FFN ($0.15 - 0.25$).
   - **Weight Decay ($L_2$)** en AdamW ($10^{-3}$) + *Cosine Annealing LR* + *Gradient Clipping* ($\|\nabla\|_2 \le 1.0$) + *Early Stopping* sobre ventana de validación temporal.
4. **Ramas Multimodales Auxiliares:**
   - **Autoencoder Profundo:** Comprime el vector transversal de retornos diarios de todo el universo de tickers; su error de reconstrucción mide estrés sistémico de mercado.
   - **CNN 2D sobre GAF (Gramian Angular Summation Field):** Transforma la serie reciente de cierres normalizados en $[-1, 1]$ a matriz angular $\text{GASF}_{i,j} = \cos(\phi_i + \phi_j)$ de $32 \times 32$ y extrae patrones geométricos de simetría e inflexión.
   - **Sentimiento Corporativo:** Codifica titulares de `yf.Ticker.news` mediante un árbol/agregador léxico-estructural ligero cuando hay noticias disponibles.

---

## 5. Validación Walk-Forward y Métricas (Sección 5 de la Propuesta)

### 5.1. Partición Temporal Estricta (*Walk-Forward Validation*)
Para eliminar cualquier fuga de información hacia el pasado (*lookahead bias*):
1. El conjunto cronológico $[t_0, t_T]$ se divide en ventanas sucesivas `(train_window, val_window, test_window)` con separación (*embargo/gap*) de $H$ días entre el fin de `train`/`val` y el inicio de `test`.
2. Los normalizadores (`TemporalScaler`) y todos los módulos (`Module 1`–`Module 5`) ejecutan `.fit()` **únicamente** con datos hasta el final del bloque de entrenamiento de cada fold.

### 5.2. Métricas de Evaluación
- **Predictivas (ML):** MSE, RMSE, MAE, MAPE (sobre precio reconstruido $\hat{P}_{t+h}$), Exactitud Direccional ($\text{sign}(\hat{r}_{t+1}) = \text{sign}(r_{t+1})$) y F1-Score.
- **Financieras (Estrategia Simulada con Circuit Breaker del Módulo 1):**
  - **Ratio de Sharpe anualizado:** $\text{SR} = \sqrt{252} \cdot \frac{\mathbb{E}[R_{\text{strat}}]}{\sigma(R_{\text{strat}})}$
  - **Máximo Drawdown (MDD):** Máxima caída pico-a-valle de la curva de capital.
  - **Calmar Ratio:** $\text{CAGR} / |\text{MDD}|$.

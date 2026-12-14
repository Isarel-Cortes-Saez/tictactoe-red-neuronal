# Tres en Raya vs. Red Neuronal (COMP 4480)

Videojuego de **Tres en Raya (Tic-Tac-Toe)** desarrollado en Python y `pygame-ce` donde un jugador humano compite contra una **Red Neuronal real** entrenada con TensorFlow/Keras, con visualización en vivo del mapa de probabilidades sobre el tablero y un comentarista generativo híbrido.

**[Jugar ahora en el navegador (GitHub Pages)](https://isarel-cortes-saez.github.io/tictactoe-red-neuronal/)** — sin instalar Python ni dependencias (funciona en PC y móvil mediante WebAssembly / Pygbag).

## Características principales

- **Red Neuronal real (no Minimax disfrazado):** Modelo supervisado entrenado sobre los `4,520` estados únicos alcanzables del tablero (`data/tictactoe_dataset.csv`), guardado en `models/modelo_tictactoe.keras`.
- **Mapa de probabilidades en vivo (`Mapa IA: ON/OFF`):** Muestra en tiempo real el porcentaje de confianza que asigna la red neuronal a cada casilla vacía, resaltando con mayor intensidad la jugada preferida.
- **Motor de inferencia dual (Escritorio + Web):**
  - En escritorio ejecuta TensorFlow/Keras (`Motor NN: KERAS`).
  - En navegador (WebAssembly) ejecuta exactamente los mismos pesos exportados a `models/pesos_web.json` en Python puro (`Motor NN: JSON`), con resultados verificados idénticos hasta el cuarto decimal.
- **Comentarista generativo híbrido (`src/commentator.py`):**
  - En escritorio detecta automáticamente si **LM Studio** está ejecutándose localmente (`http://localhost:1234/v1`) y genera comentarios tácticos en segundo plano sin congelar la interfaz.
  - En la web o sin LM Studio cambia automáticamente a un modelo generativo ligero basado en **Cadenas de Markov** en Python puro.
- **Cambio de bando y marcador de sesión:** Permite jugar como `X` o como `O` usando la misma red neuronal gracias a la transformación de perspectiva del tablero.

## Resultados de experimentación (10 configuraciones de Red Neuronal)

Todos los experimentos se ejecutaron en `notebooks/02_experimentos_10_modelos.ipynb` con división estratificada 80/20 (`3,616` entrenamiento / `904` prueba) y semillas fijas (`1234`):

| Exp | Configuración | Epochs | Parámetros | Train Acc | Test Acc | Test Loss | Tiempo |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `1 capa (16)` | 25 | 313 | 61.93% | 60.51% | 1.1925 | 10.19s |
| 2 | `1 capa (64)` | 35 | 1,225 | 86.72% | 84.62% | 0.4376 | 14.49s |
| 3 | `2 capas (32-16)` | 35 | 1,001 | 78.82% | 75.66% | 0.7098 | 17.08s |
| 4 | `2 capas (64-32)` | 45 | 3,017 | 91.31% | 85.40% | 0.3994 | 20.92s |
| 5 | `2 capas (128-64)` | 55 | 10,121 | 97.95% | 88.05% | 0.3252 | 20.11s |
| 6 | `3 capas (128-64-32)` | 60 | 11,913 | 99.77% | 85.62% | 0.4647 | 35.73s |
| 7 | `3 capas (256-128-64)` | 60 | 44,297 | 99.93% | 87.94% | 0.5093 | 35.61s |
| 8 | `3 capas + Dropout 0.2` | 60 | 11,913 | 81.16% | 86.39% | 0.3826 | 34.93s |
| 9 | `3 capas + LR bajo (0.0005)` | 80 | 11,913 | 98.96% | 87.83% | 0.3940 | 40.77s |
| **10** | **`4 capas (256-128-64-32)`** | **80** | **46,089** | **100.00%** | **88.83%** | **0.4789** | **48.14s** |

El **Experimento #10** obtuvo la mayor exactitud en datos de prueba (**88.83%**) y se seleccionó como el modelo final del videojuego.

## Evaluación comparativa en partidas completas

Resultados obtenidos en `notebooks/03_evaluacion_agentes.ipynb` enfrentando la Red Neuronal contra un jugador aleatorio y contra Minimax (referencia óptima):

| Torneo | Partidas | Victorias | Empates | Derrotas | No Derrotas |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Red Neuronal vs. Aleatorio** | 400 | 87.8% | 10.0% | 2.2% | **97.8%** |
| **Minimax (Ref.) vs. Aleatorio** | 400 | 90.0% | 10.0% | 0.0% | 100.0% |
| **Red Neuronal vs. Minimax (aperturas variadas)** | 200 | 26.5% | 41.0% | 32.5% | **67.5%** |

En duelo determinista directo desde tablero vacío contra Minimax, la Red Neuronal logró **empate tanto jugando como `X` como jugando como `O`**.

## Estructura del proyecto

```text
proyecto_tictactoe_ia/
├── data/
│   └── tictactoe_dataset.csv           # 4,520 estados únicos limpios (validación GIGO)
├── models/
│   ├── modelo_tictactoe.keras          # Modelo ganador entrenado en TensorFlow/Keras
│   └── pesos_web.json                  # Pesos exportados para inferencia en Python puro (web)
├── notebooks/
│   ├── 00_verificacion_entorno.ipynb   # Comprobación de entorno y lógica base
│   ├── 01_generacion_y_limpieza.ipynb  # Generación del dataset y validación GIGO
│   ├── 02_experimentos_10_modelos.ipynb# Comparación de 10 arquitecturas y exportación
│   └── 03_evaluacion_agentes.ipynb     # Torneos comparativos y gráficas
├── src/
│   ├── game_logic.py                   # Reglas del juego y cambio de perspectiva
│   ├── minimax_ref.py                  # Referencia óptima para datos y evaluación
│   ├── nn_agent.py                     # Agente de Red Neuronal (dual: Keras / JSON)
│   ├── commentator.py                  # Comentarista generativo (LM Studio / Markov)
│   └── ui_pygame.py                    # Interfaz gráfica en pygame-ce + asyncio
├── main.py                             # Punto de entrada principal
├── preparar_web.py                     # Empaquetado limpio para Pygbag (WebAssembly)
└── requirements.txt                    # Dependencias del proyecto
```

## Cómo ejecutarlo localmente

1. Crea y activa un entorno de Python 3.11 (por ejemplo, con Anaconda):
   ```bash
   conda create -n tictactoe_ia python=3.11 -y
   conda activate tictactoe_ia
   pip install -r requirements.txt
   ```
2. Ejecuta el videojuego:
   ```bash
   python main.py
   ```
3. *(Opcional)* Para activar el comentarista con LLM local, abre **LM Studio**, carga un modelo ligero (1B–4B) e inicia el servidor local en `http://localhost:1234` antes de correr `python main.py`.

## Compilación para web (Pygbag)

```bash
python preparar_web.py
cd web_app
python -m pygbag --build --PYBUILD 3.12 --ume_block 0 .
```

Los archivos listos para GitHub Pages se generan dentro de `web_app/build/web/`.

## Contexto académico

Proyecto final desarrollado para el curso **COMP 4480 — Inteligencia Artificial** (Universidad Interamericana de Puerto Rico, Prof. José A. Rodríguez Ortega) por **Isarel Cortés**.

# Riego con cuota de agua: control por aprendizaje por refuerzo

Trabajo parcial del curso MIA-08, Maestría en Inteligencia Artificial (UNI-FIIS). Entorno propio con API
Gymnasium y comparación de SARSA, Expected SARSA, Q-learning y Double Q-learning.

Repositorio: <https://github.com/sergiomc12/riego-rl-cuota-agua>

Grupo 6, sección A. Docente: MEng. Maria Fernanda Tejada Begazo. Código de uso libre bajo
licencia MIT (`LICENSE`).

| Integrante | Correo |
|---|---|
| Flavio César Amayo Gamboa | flavio.amayo.g@uni.pe |
| Gustavo Adolfo Huarcaya Delgado | gustavo.huarcaya.d@uni.pe |
| Jhordy Joel Maximiliano Cusi | jmaximilianoc@uni.pe |
| Sergio Mondragon Contreras | sergio.mondragon.c@uni.pe |

Se usó el asistente de IA Claude (Anthropic), mediante Claude Code, en el desarrollo; el
alcance de ese uso se declara en el artículo y en el cuaderno.

El artículo en formato IEEE es `articulo_riego_rl.pdf`. El cuaderno `informe_riego_rl.ipynb`
desarrolla lo mismo con el código y las salidas.

## Contenido

| Ruta | Qué es |
|---|---|
| `articulo_riego_rl.pdf` | Artículo según la plantilla IEEE del curso |
| `articulo/` | Fuente LaTeX, figuras, tablas y los scripts que las generan |
| `informe_riego_rl.ipynb` | Informe técnico: formulación, algoritmos, experimentos y análisis |
| `riego_rl/entorno.py` | MDP: estados, acciones, transiciones y recompensa |
| `riego_rl/algoritmos.py` | Los cuatro algoritmos (selección de acciones y actualizaciones) |
| `riego_rl/planificacion.py` | Programación dinámica y evaluación exacta (solo para medir) |
| `riego_rl/experimentos.py` | Configuraciones, semillas, ejecución y estadística |
| `riego_rl/diagnostico.py` | Regla que mira solo humedad y clima: mide si el día y el agua restante importan |
| `riego_rl/graficos.py` | Figuras |
| `tests/` | Pruebas del entorno, la planificación y las reglas de actualización |
| `resultados/` | Caché de la corrida completa (se regenera si cambia el código) |

## Cómo ejecutarlo

Desde esta carpeta, con Python 3.12:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
python -m pytest -q             # pruebas
jupyter notebook informe_riego_rl.ipynb
```

Opciones de la primera celda de código del cuaderno:

- `MODO = "completo"`: 300 000 episodios por corrida, 20 semillas en el experimento 1 y 10
  en los demás. Con la caché de `resultados/` el cuaderno se ejecuta en segundos.
- `MODO = "rapido"`: 30 000 episodios y 3 semillas, para comprobar que todo funciona. Los
  números no coinciden con los que se comentan en el texto.
- `RECALCULAR = True`: ignora la caché y vuelve a entrenar. La corrida completa son 520
  entrenamientos; el tiempo depende del número de núcleos.

## Cómo regenerar el artículo

```bash
python articulo/generar_resultados.py      # figuras y tablas desde resultados/
cd articulo
pdflatex articulo_riego_rl.tex             # dos veces, para las referencias cruzadas
pdflatex articulo_riego_rl.tex
copy articulo_riego_rl.pdf ..              # Linux/Mac: cp
```

Hace falta una distribución de LaTeX con la clase `IEEEtran` (MiKTeX, TeX Live u Overleaf).
En Overleaf se sube la carpeta `articulo/` completa. `python articulo/medir_costo.py` repite
la medición de tiempos que reporta la sección de costo computacional.

## Tablas Q

`resultados/tablas_q_semilla0.npz` guarda las tablas Q de la semilla 0 para los cuatro algoritmos,
con la configuración base (`base__...`) y con tasa decreciente (`decreciente__...`). Cada una es un
arreglo de 5 400 × 3 con NaN en las acciones no factibles. Se regeneran, y se comprueban contra
`resultados/`, con `python articulo/guardar_tablas_q.py`.

## Semillas e hiperparámetros

Semillas `0..19` (experimento 1) y `0..9` (resto). La semilla fija el generador del agente
(`random.Random`) y el del entorno (`reset(seed=...)`). Hiperparámetros base: α = 0.1,
γ = 1, ε lineal de 1 a 0.05 en el 60 % de los episodios, Q inicial 0. Están en
`ConfigEntrenamiento` y en `riego_rl/experimentos.py`.

## En Google Colab

Subir la carpeta completa (incluida `resultados/`), entrar en ella con `%cd` e instalar
`gymnasium` si hace falta.

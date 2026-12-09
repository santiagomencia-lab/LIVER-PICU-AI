# LIVER-PICU AI

**Trabajo Fin de Máster — Máster en Inteligencia Artificial aplicada a la Salud (CEMP)**
Proyecto 3: Proyecto Técnico Libre

Modelo de aprendizaje automático explicable para predecir la **estancia prolongada en la UCIP** (> 7 días o muerte) tras el **trasplante hepático pediátrico**, con la información disponible al ingreso (T0) y a las 48 horas (T48).

> ⚠️ **Todos los datos de este repositorio son SINTÉTICOS.** Ningún registro corresponde a un paciente real, ni procede del Hospital Universitario La Paz ni del sistema ICCA. Los datos reales no se publican.

## Contenido

| Archivo | Descripción |
|---|---|
| `TFM LIVER-PICU AI memoria revisada.docx` | Memoria del TFM (el código completo está en su Anexo D) |
| `generar_cohorte_sintetica.py` | Simulador que genera la cohorte sintética |
| `analisis_tfm.py` | Análisis completo: limpieza, análisis exploratorio, modelos (LASSO, Random Forest, XGBoost), validación, calibración, curva de decisión, validación externa sintética, curva de aprendizaje y explicabilidad SHAP |
| `notebook_TFM_LIVER-PICU_AI (1).ipynb` | El mismo análisis en formato cuaderno, con los resultados y las figuras ya ejecutados |
| `Cohorte sintetica TxHepático pediatr_n90.xlsx` | Cohorte sintética de 90 episodios: episodios, series horarias de UCIP de 0 a 48 h, laboratorio, Doppler, resultados y diccionario de variables |
| `LIVER-PICU_AI_defensa_TFM.pptx` | Presentación de la defensa en vídeo |

## Cohorte sintética

- 90 episodios de trasplante (89 pacientes), noviembre de 2023 – octubre de 2026: el tamaño y el periodo previstos para la cohorte real.
- Misma estructura que la extracción prevista desde ICCA: 5 tablas relacionadas y 124 variables.
- Parámetros basados en la literatura (serie de La Paz; Siddiqui 2023; Zhang 2026).
- Incluye problemas de calidad introducidos a propósito (duplicados, datos faltantes, unidades mezcladas, artefactos) para la fase de limpieza.

## Cómo reproducir los resultados

En una misma carpeta:

```bash
python generar_cohorte_sintetica.py 90 2026   # crea la cohorte sintética
python analisis_tfm.py                         # análisis completo (unos 13-15 minutos)
```

Requisitos: Python 3 con `numpy`, `pandas`, `scipy`, `scikit-learn`, `xgboost`, `shap`, `matplotlib` y `pillow`.

## Resultados principales (cohorte sintética)

| Modelo | AUROC (validación cruzada 5 × 20) |
|---|---|
| LASSO, variables al ingreso (T0) | 0,57 |
| LASSO, T0 + primeras 48 h | 0,72 |
| Random Forest, T0 + 48 h | 0,72 |
| XGBoost, T0 + 48 h | 0,67 |

- Añadir la información de las primeras 48 horas mejora la predicción (diferencia de AUROC 0,13; IC 95 % 0,02–0,25).
- Los algoritmos complejos no superan a la regresión logística LASSO, que además es interpretable.
- En una cohorte sintética externa de 1.690 episodios, los AUROC reales fueron 0,76 (T0) y 0,81 (T0 + 48 h): con 90 episodios, la validación interna puede alejarse del rendimiento real más de 0,15 puntos.

Al tratarse de datos sintéticos, **las conclusiones son metodológicas, no clínicas**. El siguiente paso es aplicar el mismo pipeline a los datos reales de ICCA, con la aprobación del CEIm y del Delegado de Protección de Datos.

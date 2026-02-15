# HidroGen

**Sistema Inteligente basado en Algoritmos Genéticos para la optimización de la distribución de agua potable en redes hidráulicas por sectores.**

## Descripción

HidroGen optimiza la asignación de horarios y volúmenes de suministro de agua potable a distintos sectores de una red hidráulica en zonas rurales y semiurbanas. Utiliza un algoritmo genético para generar planes de distribución que maximizan la cobertura, minimizan el desperdicio y mantienen la estabilidad operativa.

## Características

- **Variables de decisión:** Volumen asignado por sector, horario de suministro, duración y orden de abastecimiento
- **Objetivos de optimización:** Maximizar demanda satisfecha, minimizar desperdicio, estabilidad de presión y tiempo de operación
- **Salidas:** Gráficas de evolución, tabla de mejores soluciones, demanda vs suministro y desperdicio por sector

## Instalación

```bash
pip install -r requirements.txt
```

## Ejecución

```bash
python hidrogen.py
```

## Salidas generadas

| Archivo | Descripción |
|---------|-------------|
| `evolucion_aptitud.png` | Evolución del fitness del algoritmo genético por generación |
| `mejores_individuos.csv` | Tabla con los 3 mejores planes (horarios, volúmenes, % demanda cubierta) |
| `demanda_vs_suministro.png` | Comparativa entre demanda y suministro asignado por sector |
| `desperdicio_por_sector.png` | Visualización del desperdicio de agua por sector |

## Estructura del proyecto

```
Propuesta/
├── hidrogen.py          # Código principal del sistema
├── requirements.txt     # Dependencias (numpy, matplotlib)
├── README.md            # Este archivo
├── evolucion_aptitud.png
├── mejores_individuos.csv
├── demanda_vs_suministro.png
└── desperdicio_por_sector.png
```

## Parámetros configurables

En `hidrogen.py` se pueden ajustar:

- `poblacion_size`: Tamaño de la población (default: 100)
- `generaciones`: Número de generaciones (default: 80)
- `prob_cruce`: Probabilidad de cruce (default: 0.85)
- `prob_mutacion`: Probabilidad de mutación (default: 0.15)
- `CAPACIDAD_TOTAL_DIARIA`: Agua disponible en m³/día
- Sectores y sus características en `crear_sectores_simulados()`

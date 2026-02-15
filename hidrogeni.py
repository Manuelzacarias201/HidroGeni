"""
HidroGeni - Sistema Inteligente basado en Algoritmos Genéticos
para la optimización de la distribución de agua potable en redes hidráulicas.

Autor: Proyecto IA - Cuatrimestre 8
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Backend sin interfaz gráfica para compatibilidad
import matplotlib.pyplot as plt
import csv
from dataclasses import dataclass
from typing import List, Tuple


# =============================================================================
# ESTRUCTURA DE DATOS - BASE DE CONOCIMIENTO
# =============================================================================

@dataclass
class Sector:
    """Representa un sector de distribución con sus características."""
    id: int
    nombre: str
    poblacion: int           # Población estimada
    demanda_promedio: float  # m³/día
    capacidad_tanque: float  # m³
    presion_min: float       # psi
    presion_max: float       # psi
    
    @property
    def demanda_horaria(self) -> float:
        """Demanda promedio por hora (distribuida en 24h)."""
        return self.demanda_promedio / 24


# =============================================================================
# DATOS SIMULADOS DEL SISTEMA
# =============================================================================

def crear_sectores_simulados() -> List[Sector]:
    """Crea la lista de sectores con datos simulados de zonas rurales/semiurbanas."""
    return [
        Sector(0, "Sector Norte", 2500, 180, 250, 15, 65),
        Sector(1, "Sector Sur", 3200, 220, 280, 15, 65),
        Sector(2, "Sector Este", 1800, 130, 200, 15, 65),
        Sector(3, "Sector Oeste", 2100, 150, 220, 15, 65),
        Sector(4, "Sector Centro", 4000, 280, 350, 15, 65),
        Sector(5, "Sector Periferia", 1500, 100, 180, 15, 65),
    ]


# Capacidad total del sistema (tanque principal)
CAPACIDAD_TOTAL_DIARIA = 1200  # m³/día disponibles
HORARIO_OPERATIVO_INICIO = 5   # 5:00 AM
HORARIO_OPERATIVO_FIN = 22     # 10:00 PM


# =============================================================================
# ALGORITMO GENÉTICO
# =============================================================================

class HidroGenGA:
    """Algoritmo Genético para optimización de distribución de agua."""
    
    def __init__(
        self,
        sectores: List[Sector],
        capacidad_total: float = CAPACIDAD_TOTAL_DIARIA,
        poblacion_size: int = 100,
        generaciones: int = 80,
        prob_cruce: float = 0.85,
        prob_mutacion: float = 0.15,
        elitismo: int = 2,
    ):
        self.sectores = sectores
        self.n_sectores = len(sectores)
        self.capacidad_total = capacidad_total
        self.poblacion_size = poblacion_size
        self.generaciones = generaciones
        self.prob_cruce = prob_cruce
        self.prob_mutacion = prob_mutacion
        self.elitismo = elitismo
        
        # Historial para gráficas
        self.mejor_fitness_historial: List[float] = []
        self.promedio_fitness_historial: List[float] = []
        self.mejores_individuos: List[dict] = []
        
    def _reparar_volumenes(self, volumenes: np.ndarray) -> np.ndarray:
        """Restringe volúmenes a capacidad de tanques y normaliza al total disponible."""
        caps = np.array([s.capacidad_tanque for s in self.sectores])
        volumenes = np.minimum(volumenes, caps)
        total = np.sum(volumenes)
        if total > self.capacidad_total:
            volumenes = volumenes / total * self.capacidad_total
        elif total < self.capacidad_total * 0.95:
            # Redistribuir el sobrante sin exceder capacidades
            sobrante = self.capacidad_total - total
            espacio = caps - volumenes
            for _ in range(10):
                if sobrante < 0.1:
                    break
                idx = np.argmax(espacio)
                anadido = min(sobrante, espacio[idx])
                volumenes[idx] += anadido
                sobrante -= anadido
                espacio[idx] = caps[idx] - volumenes[idx]
        return volumenes

    def _crear_individuo_aleatorio(self) -> dict:
        """Crea un individuo aleatorio (cromosoma)."""
        # Volúmenes: fracciones que suman 1 (normalizadas)
        volumenes = np.random.dirichlet(np.ones(self.n_sectores))
        volumenes = volumenes * self.capacidad_total
        volumenes = self._reparar_volumenes(volumenes)
        
        # Horas de inicio (dentro del horario operativo)
        horas_disponibles = HORARIO_OPERATIVO_FIN - HORARIO_OPERATIVO_INICIO
        horas_inicio = HORARIO_OPERATIVO_INICIO + np.random.rand(self.n_sectores) * horas_disponibles
        
        # Duraciones (1 a 6 horas)
        duraciones = 1 + np.random.rand(self.n_sectores) * 5
        
        # Orden de abastecimiento (permutación)
        orden = np.random.permutation(self.n_sectores)
        
        return {
            'volumenes': volumenes.copy(),
            'horas_inicio': horas_inicio.copy(),
            'duraciones': duraciones.copy(),
            'orden': orden.copy()
        }
    
    def _calcular_fitness(self, individuo: dict) -> Tuple[float, dict]:
        """
        Calcula el fitness multi-objetivo.
        Retorna: (fitness_total, metricas_detalladas)
        """
        volumenes = individuo['volumenes']
        horas_inicio = individuo['horas_inicio']
        duraciones = individuo['duraciones']
        orden = individuo['orden']
        
        # 1. Demanda satisfecha por sector
        demanda_satisfecha = np.zeros(self.n_sectores)
        for i in range(self.n_sectores):
            demanda = self.sectores[i].demanda_promedio
            suministrado = volumenes[i]
            demanda_satisfecha[i] = min(suministrado, demanda) / demanda if demanda > 0 else 1.0
        
        pct_demanda_satisfecha = np.mean(demanda_satisfecha)
        
        # 2. Agua desperdiciada (desbordamiento del tanque + exceso sobre demanda)
        desperdicio_total = 0
        desperdicio_por_sector = np.zeros(self.n_sectores)
        for i in range(self.n_sectores):
            capacidad = self.sectores[i].capacidad_tanque
            demanda = self.sectores[i].demanda_promedio
            suministrado = volumenes[i]
            # Desbordamiento: agua que excede la capacidad del tanque
            desbordamiento = max(0, suministrado - capacidad)
            # Exceso: agua asignada que supera la demanda (se acumula innecesariamente)
            exceso_demanda = max(0, min(suministrado, capacidad) - demanda) * 0.3
            desperdicio_sector = desbordamiento + exceso_demanda
            desperdicio_por_sector[i] = desperdicio_sector
            desperdicio_total += desperdicio_sector
        
        desperdicio_normalizado = desperdicio_total / (self.capacidad_total + 1e-6)
        
        # 3. Estabilidad de presión (variaciones por orden y traslapes)
        # Penalizar traslapes excesivos que causarían caídas de presión
        hora_fin = horas_inicio + duraciones
        traslapes = 0
        for i in range(self.n_sectores):
            for j in range(i + 1, self.n_sectores):
                if not (hora_fin[i] <= horas_inicio[j] or hora_fin[j] <= horas_inicio[i]):
                    traslapes += 1
        inestabilidad_presion = traslapes / (self.n_sectores * (self.n_sectores - 1) / 2 + 1e-6)
        
        # 4. Tiempo total de operación
        # Usar la ventana desde el primer inicio hasta el último fin
        tiempo_total = np.max(hora_fin) - np.min(horas_inicio) if self.n_sectores > 0 else 0
        tiempo_normalizado = min(tiempo_total / 24, 1.0)
        
        # Fitness ponderado (maximizar)
        # Pesos: demanda_satisfecha es lo más importante
        w_demanda = 0.45
        w_desperdicio = -0.30   # Minimizar
        w_presion = -0.15      # Minimizar inestabilidad
        w_tiempo = -0.10       # Minimizar tiempo
        
        fitness = (
            w_demanda * pct_demanda_satisfecha +
            w_desperdicio * desperdicio_normalizado +
            w_presion * inestabilidad_presion +
            w_tiempo * tiempo_normalizado
        )
        
        # Normalizar a escala 0-1 para mejor interpretación
        fitness = (fitness + 0.5)  # Ajuste para que sea positivo
        
        metricas = {
            'demanda_satisfecha': demanda_satisfecha,
            'pct_demanda_promedio': pct_demanda_satisfecha,
            'desperdicio_por_sector': desperdicio_por_sector,
            'desperdicio_total': desperdicio_total,
            'inestabilidad_presion': inestabilidad_presion,
            'tiempo_operacion': tiempo_total,
            'volumenes': volumenes,
            'horas_inicio': horas_inicio,
            'duraciones': duraciones,
            'orden': orden
        }
        
        return fitness, metricas
    
    def _seleccion_torneo(self, poblacion: List[dict], fitness: np.ndarray, k: int = 3) -> dict:
        """Selección por torneo."""
        idx = np.random.choice(len(poblacion), k, replace=False)
        ganador = idx[np.argmax(fitness[idx])]
        return poblacion[ganador].copy()
    
    def _copiar_individuo(self, ind: dict) -> dict:
        """Copia profunda de un individuo."""
        return {
            'volumenes': ind['volumenes'].copy(),
            'horas_inicio': ind['horas_inicio'].copy(),
            'duraciones': ind['duraciones'].copy(),
            'orden': ind['orden'].copy()
        }
    
    def _cruzar(self, padre: dict, madre: dict) -> Tuple[dict, dict]:
        """Cruce uniforme para volúmenes, horas y duraciones. Cruce de orden (OX)."""
        hijo1 = self._copiar_individuo(padre)
        hijo2 = self._copiar_individuo(madre)
        
        # Cruce uniforme para arrays continuos
        mask = np.random.rand(self.n_sectores) < 0.5
        hijo1['volumenes'] = np.where(mask, padre['volumenes'], madre['volumenes'])
        hijo2['volumenes'] = np.where(mask, madre['volumenes'], padre['volumenes'])
        hijo1['horas_inicio'] = np.where(mask, padre['horas_inicio'], madre['horas_inicio'])
        hijo2['horas_inicio'] = np.where(mask, madre['horas_inicio'], padre['horas_inicio'])
        hijo1['duraciones'] = np.where(mask, padre['duraciones'], madre['duraciones'])
        hijo2['duraciones'] = np.where(mask, madre['duraciones'], padre['duraciones'])
        
        # Normalizar y restringir volúmenes
        for hijo in [hijo1, hijo2]:
            total = np.sum(hijo['volumenes'])
            if total > 0:
                hijo['volumenes'] = hijo['volumenes'] / total * self.capacidad_total
            hijo['volumenes'] = self._reparar_volumenes(hijo['volumenes'])
        
        # Cruce OX para orden (permutación)
        punto1, punto2 = sorted(np.random.choice(self.n_sectores, 2, replace=False))
        segmento_padre = padre['orden'][punto1:punto2]
        segmento_madre = madre['orden'][punto1:punto2]
        
        resto_hijo1 = [x for x in madre['orden'] if x not in segmento_padre]
        resto_hijo2 = [x for x in padre['orden'] if x not in segmento_madre]
        
        hijo1['orden'] = np.array(resto_hijo1[:punto1] + list(segmento_padre) + resto_hijo1[punto1:])
        hijo2['orden'] = np.array(resto_hijo2[:punto1] + list(segmento_madre) + resto_hijo2[punto1:])
        
        return hijo1, hijo2
    
    def _mutar(self, individuo: dict) -> None:
        """Mutación in-place."""
        # Mutación de volúmenes
        if np.random.rand() < self.prob_mutacion:
            idx = np.random.randint(self.n_sectores)
            individuo['volumenes'][idx] *= (0.5 + np.random.rand())
            total = np.sum(individuo['volumenes'])
            individuo['volumenes'] = individuo['volumenes'] / total * self.capacidad_total
            individuo['volumenes'] = self._reparar_volumenes(individuo['volumenes'])
        
        # Mutación de hora de inicio
        if np.random.rand() < self.prob_mutacion:
            idx = np.random.randint(self.n_sectores)
            horas_disp = HORARIO_OPERATIVO_FIN - HORARIO_OPERATIVO_INICIO
            individuo['horas_inicio'][idx] = HORARIO_OPERATIVO_INICIO + np.random.rand() * horas_disp
        
        # Mutación de duración
        if np.random.rand() < self.prob_mutacion:
            idx = np.random.randint(self.n_sectores)
            individuo['duraciones'][idx] = 1 + np.random.rand() * 5
        
        # Mutación de orden (intercambio)
        if np.random.rand() < self.prob_mutacion:
            i, j = np.random.choice(self.n_sectores, 2, replace=False)
            individuo['orden'][i], individuo['orden'][j] = individuo['orden'][j], individuo['orden'][i]
    
    def ejecutar(self) -> Tuple[dict, dict]:
        """Ejecuta el algoritmo genético. Retorna (mejor_individuo, metricas)."""
        # Inicializar población
        poblacion = [self._crear_individuo_aleatorio() for _ in range(self.poblacion_size)]
        
        for _ in range(self.generaciones):
            # Evaluar fitness
            fitness_values = []
            metricas_lista = []
            for ind in poblacion:
                f, m = self._calcular_fitness(ind)
                fitness_values.append(f)
                metricas_lista.append(m)
            
            fitness_values = np.array(fitness_values)
            
            # Guardar historial
            mejor_idx = np.argmax(fitness_values)
            self.mejor_fitness_historial.append(fitness_values[mejor_idx])
            self.promedio_fitness_historial.append(np.mean(fitness_values))
            
            # Ordenar por fitness (mayor es mejor)
            ordenados = np.argsort(fitness_values)[::-1]
            
            # Nueva población con elitismo
            nueva_poblacion = []
            for i in range(self.elitismo):
                nueva_poblacion.append(self._copiar_individuo(poblacion[ordenados[i]]))
            
            # Generar resto por selección, cruce y mutación
            while len(nueva_poblacion) < self.poblacion_size:
                padre = self._seleccion_torneo(poblacion, fitness_values)
                madre = self._seleccion_torneo(poblacion, fitness_values)
                
                if np.random.rand() < self.prob_cruce:
                    hijo1, hijo2 = self._cruzar(padre, madre)
                    self._mutar(hijo1)
                    self._mutar(hijo2)
                    nueva_poblacion.append(hijo1)
                    if len(nueva_poblacion) < self.poblacion_size:
                        nueva_poblacion.append(hijo2)
                else:
                    hijo = self._copiar_individuo(padre)
                    self._mutar(hijo)
                    nueva_poblacion.append(hijo)
            
            poblacion = nueva_poblacion[:self.poblacion_size]
        
        # Obtener los 3 mejores individuos finales
        fitness_final = np.array([self._calcular_fitness(ind)[0] for ind in poblacion])
        mejores_3_idx = np.argsort(fitness_final)[::-1][:3]
        
        self.mejores_individuos = []
        for idx in mejores_3_idx:
            _, metricas = self._calcular_fitness(poblacion[idx])
            self.mejores_individuos.append({
                'individuo': self._copiar_individuo(poblacion[idx]),
                'metricas': metricas,
                'fitness': fitness_final[idx]
            })
        
        return self.mejores_individuos[0]['individuo'], self.mejores_individuos[0]['metricas']


# =============================================================================
# VISUALIZACIONES
# =============================================================================

def graficar_evolucion_fitness(ga: HidroGenGA, ruta: str = "evolucion_aptitud.png"):
    """Gráfica de la evolución de la aptitud del Algoritmo Genético."""
    _, ax = plt.subplots(figsize=(10, 6))
    generaciones = range(1, len(ga.mejor_fitness_historial) + 1)
    
    ax.plot(generaciones, ga.mejor_fitness_historial, 'b-', linewidth=2, label='Mejor individuo')
    ax.plot(generaciones, ga.promedio_fitness_historial, 'g--', alpha=0.7, label='Promedio población')
    
    ax.set_xlabel('Generación', fontsize=12)
    ax.set_ylabel('Aptitud (Fitness)', fontsize=12)
    ax.set_title('Evolución de la Aptitud - Algoritmo Genético HidroGeni', fontsize=14)
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(1, len(generaciones))
    
    plt.tight_layout()
    plt.savefig(ruta, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Gráfica guardada: {ruta}")


def crear_tabla_mejores_individuos(ga: HidroGenGA, sectores: List[Sector], ruta: str = "mejores_individuos.csv"):
    """Tabla con los mejores tres individuos."""
    columnas = ['Ranking', 'Sector', 'Volumen_asignado_m3', 'Hora_inicio', 'Hora_fin',
                'Duracion_h', 'Orden_abastecimiento', 'Demanda_cubierta_%', 'Desperdicio_m3']
    
    with open(ruta, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=columnas)
        writer.writeheader()
        
        for rank, item in enumerate(ga.mejores_individuos, 1):
            m = item['metricas']
            ind = item['individuo']
            for i, sector in enumerate(sectores):
                hora_inicio = ind['horas_inicio'][i]
                hora_fin = hora_inicio + ind['duraciones'][i]
                orden_pos = int(np.where(ind['orden'] == i)[0][0]) + 1
                writer.writerow({
                    'Ranking': rank,
                    'Sector': sector.nombre,
                    'Volumen_asignado_m3': round(m['volumenes'][i], 2),
                    'Hora_inicio': f"{int(hora_inicio)}:00",
                    'Hora_fin': f"{int(hora_fin)}:00",
                    'Duracion_h': round(ind['duraciones'][i], 1),
                    'Orden_abastecimiento': orden_pos,
                    'Demanda_cubierta_%': round(m['demanda_satisfecha'][i] * 100, 1),
                    'Desperdicio_m3': round(m['desperdicio_por_sector'][i], 2),
                })
    
    # Mostrar tabla formateada en consola
    print("\n" + "="*100)
    print("TABLA DE LOS MEJORES TRES INDIVIDUOS")
    print("="*100)
    for rank in [1, 2, 3]:
        item = ga.mejores_individuos[rank - 1]
        m, ind = item['metricas'], item['individuo']
        print(f"\n--- RANKING #{rank} (Fitness: {item['fitness']:.4f}) ---")
        for i, sector in enumerate(sectores):
            hora_inicio = ind['horas_inicio'][i]
            hora_fin = hora_inicio + ind['duraciones'][i]
            orden_pos = int(np.where(ind['orden'] == i)[0][0]) + 1
            print(f"  {sector.nombre}: {m['volumenes'][i]:.1f} m³ | "
                  f"{int(hora_inicio)}:00-{int(hora_fin)}:00 | {ind['duraciones'][i]:.1f}h | "
                  f"Orden #{orden_pos} | Demanda cubierta: {m['demanda_satisfecha'][i]*100:.1f}% | "
                  f"Desperdicio: {m['desperdicio_por_sector'][i]:.2f} m³")
    print("\n" + "="*100)
    print(f"  ✓ Tabla guardada: {ruta}")


def graficar_demanda_vs_suministro(ga: HidroGenGA, sectores: List[Sector], ruta: str = "demanda_vs_suministro.png"):
    """Gráfica comparativa de demanda vs suministro."""
    mejor = ga.mejores_individuos[0]['metricas']
    
    nombres = [s.nombre for s in sectores]
    demandas = [s.demanda_promedio for s in sectores]
    suministros = mejor['volumenes']
    
    x = np.arange(len(nombres))
    ancho = 0.35
    
    _, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - ancho/2, demandas, ancho, label='Demanda (m³/día)', color='#3498db', alpha=0.8)
    ax.bar(x + ancho/2, suministros, ancho, label='Suministro asignado (m³/día)', color='#2ecc71', alpha=0.8)
    
    ax.set_xlabel('Sector', fontsize=12)
    ax.set_ylabel('Volumen (m³/día)', fontsize=12)
    ax.set_title('Comparativa: Demanda vs Suministro por Sector', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(nombres, rotation=45, ha='right')
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(ruta, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Gráfica guardada: {ruta}")


def graficar_desperdicio_por_sector(ga: HidroGenGA, sectores: List[Sector], ruta: str = "desperdicio_por_sector.png"):
    """Visualización del desperdicio de agua por sector."""
    mejor = ga.mejores_individuos[0]['metricas']
    
    nombres = [s.nombre for s in sectores]
    desperdicios = mejor['desperdicio_por_sector']
    
    colores = ['#e74c3c' if d > 0 else '#2ecc71' for d in desperdicios]
    
    x = np.arange(len(nombres))
    _, ax = plt.subplots(figsize=(10, 6))
    barras = ax.bar(x, desperdicios, color=colores, alpha=0.8, edgecolor='black', linewidth=0.5)
    
    ax.set_xlabel('Sector', fontsize=12)
    ax.set_ylabel('Desperdicio (m³)', fontsize=12)
    ax.set_title('Desperdicio de Agua por Sector', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(nombres, rotation=45, ha='right')
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax.grid(True, alpha=0.3, axis='y')
    
    for bar, val in zip(barras, desperdicios):
        if val > 0:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
                    f'{val:.1f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(ruta, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Gráfica guardada: {ruta}")


# =============================================================================
# FUNCIÓN PRINCIPAL
# =============================================================================

def main():
    """Ejecuta el sistema HidroGeni completo."""
    print("\n" + "="*70)
    print("  HidroGeni - Sistema de Optimización de Distribución de Agua Potable")
    print("  Basado en Algoritmos Genéticos")
    print("="*70)
    
    # Cargar datos
    sectores = crear_sectores_simulados()
    print(f"\n  Sectores cargados: {len(sectores)}")
    print(f"  Capacidad total diaria: {CAPACIDAD_TOTAL_DIARIA} m³")
    print(f"  Demanda total: {sum(s.demanda_promedio for s in sectores):.1f} m³/día")
    
    # Crear y ejecutar algoritmo genético
    print("\n  Ejecutando Algoritmo Genético...")
    ga = HidroGenGA(
        sectores=sectores,
        poblacion_size=100,
        generaciones=80,
        prob_cruce=0.85,
        prob_mutacion=0.15,
    )
    
    _, metricas = ga.ejecutar()
    
    print("\n  ✓ Optimización completada.")
    print(f"    Demanda satisfecha (promedio): {metricas['pct_demanda_promedio']*100:.1f}%")
    print(f"    Desperdicio total: {metricas['desperdicio_total']:.2f} m³")
    print(f"    Tiempo de operación: {metricas['tiempo_operacion']:.1f} horas")
    
    # Generar salidas
    print("\n  Generando salidas del sistema...")
    
    graficar_evolucion_fitness(ga)
    crear_tabla_mejores_individuos(ga, sectores)
    graficar_demanda_vs_suministro(ga, sectores)
    graficar_desperdicio_por_sector(ga, sectores)
    
    print("\n  ✓ Todas las salidas generadas correctamente.")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()

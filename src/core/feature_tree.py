"""[HITO 1] Árbol Binario de Búsqueda (BST) para indexación por puntaje de Data Drift.

Análisis de Complejidad Computacional (Big-O):

Notación:
- n: Número total de vectores (FeatureVector) almacenados en el árbol.
- h: Altura del árbol (niveles desde la raíz hasta la hoja más profunda).
- m: Número de vectores que comparten exactamente el mismo `drift_score` dentro de un nodo.
- k: Cantidad de vectores devueltos dentro del intervalo [min_drift, max_drift] en `range_query`.

1. `insert(record)`:
   - Tiempo promedio: O(log n + m). En un árbol balanceado (h ≈ log n), bajar hasta la posición
     correspondiente toma O(log n) y revisar la lista `records` por duplicados toma O(m).
   - Tiempo peor caso: O(n + m). Si los datos llegan ordenados, el árbol degenera en una lista
     enlazada (h = n), obligando a recorrer todos los niveles antes de insertar.
   - Espacio auxiliar: O(1). La implementación iterativa con ciclo `while` solo mantiene una
     referencia fija (`current`) sin apilar llamadas recursivas.

2. `search(drift_score)`:
   - Tiempo promedio: O(log n + m). Descarta la mitad del árbol en cada comparación hasta
     ubicar el nodo en O(log n), más O(m) para copiar la lista `records` con `list()`.
   - Tiempo peor caso: O(n + m). En un árbol degenerado (h = n) recorre todos los nodos
     en fila antes de encontrar el puntaje o llegar a `None`.
   - Espacio auxiliar: O(m). El recorrido usa O(1) en punteros, pero se reserva memoria
     para devolver una copia defensiva de `node.records` de tamaño m.

3. `range_query(min_drift, max_drift)`:
   - Tiempo promedio: O(log n + k). La poda recursiva descarta subárboles fuera del rango
     en O(log n) y solo visita y recolecta los k registros que caen dentro del intervalo.
   - Tiempo peor caso: O(n). Ocurre si el árbol está degenerado (h = n) o si el rango
     abarca casi todo el dominio [0.0, 1.0] (k ≈ n), visitando todos los nodos.
   - Espacio auxiliar: O(h + k), es decir, O(log n + k) en promedio y O(n) en el peor caso,
     combinando la pila de llamadas recursivas O(h) y la lista de resultados O(k).

4. `inorder_traversal()`:
   - Tiempo promedio y peor caso: O(n). Siempre visita cada nodo y agrega cada vector
     una sola vez con `.extend()`, sin importar qué tan balanceado esté el árbol.
   - Espacio auxiliar: O(n). Requiere O(n) para construir la lista ordenada de salida más
     O(h) en la pila de recursión (O(log n) promedio, O(n) peor caso).

Nota sobre degeneración y recursión en Python:
Cuando los `drift_score` se insertan en orden ascendente o descendente, el BST pierde su
estructura logarítmica y se comporta como una lista enlazada (h = n). En árboles muy grandes
y desbalanceados, los métodos recursivos (`inorder_traversal` y `range_query`) pueden
alcanzar el límite máximo de profundidad de recursión de Python (`RecursionError`).
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional

from config.settings import FeatureVector

@dataclass
class BSTNode:
    """Nodo del Árbol Binario de Búsqueda indexado por `drift_score`.

    Attributes:
        drift_score: Clave numérica de ordenamiento en el rango [0.0, 1.0].
        records: Lista de vectores que comparten exactamente este `drift_score`.
        left: Subárbol izquierdo (`drift_score` menores).
        right: Subárbol derecho (`drift_score` mayores).
    """

    drift_score: float
    records: list[FeatureVector] = field(default_factory=list)
    left: Optional[BSTNode] = None
    right: Optional[BSTNode] = None


class DriftIndexBST:
    """Árbol Binario de Búsqueda que organiza vectores según su Drift Score [0.0, 1.0]."""

    def __init__(self) -> None:
        """Inicializa un árbol BST vacío."""
        self.root: Optional[BSTNode] = None
        self._size: int = 0

    def __len__(self) -> int:
        """Devuelve la cantidad total de vectores indexados en el árbol."""
        return self._size

    def insert(self, record: FeatureVector) -> None:
        """Inserta un registro `FeatureVector` en el árbol según su `drift_score`.

        Requisitos de evaluación (Casos Borde):
        - Validar que `record` sea instancia de `FeatureVector` (`TypeError` si no).
        - Validar que `0.0 <= record.drift_score <= 1.0` (`ValueError` si está fuera de rango).
        - Soportar múltiples vectores con el mismo `drift_score` almacenándolos en `node.records`.
        - Si el `feature_id` ya existe en ese nodo, actualizarlo sin incrementar `_size`.
        """
        if not isinstance(record, FeatureVector):
            raise TypeError("record debe ser una instancia de FeatureVector")

        if not (0.0 <= record.drift_score <= 1.0):
            raise ValueError("drift_score debe estar en el rango [0.0, 1.0]")

        if self.root is None:
            self.root = BSTNode(drift_score=record.drift_score, records=[record])
            self._size += 1
            return

        current = self.root
        while True:
            if record.drift_score < current.drift_score:
                if current.left is None:
                    current.left = BSTNode(drift_score=record.drift_score, records=[record])
                    self._size += 1
                    return
                current = current.left
            elif record.drift_score > current.drift_score:
                if current.right is None:
                    current.right = BSTNode(drift_score=record.drift_score, records=[record])
                    self._size += 1
                    return
                current = current.right

            else:
                for i, existing_record in enumerate(current.records):
                    if existing_record.feature_id == record.feature_id:
                        current.records[i] = record
                        return
                current.records.append(record)
                self._size += 1
                return

    def search(self, drift_score: float) -> list[FeatureVector]:
        """Busca todos los vectores que tengan exactamente el `drift_score` indicado.

        Requisitos de evaluación:
        - Validar que `drift_score` esté en `[0.0, 1.0]` (`ValueError` si no).
        - Retornar lista vacía `[]` si el árbol está vacío o el puntaje no existe.
        """

        if not (0.0 <= drift_score <= 1.0):
            raise ValueError("drift_score debe estar en el rango [0.0, 1.0]")

        current = self.root
        while current is not None:
            if drift_score < current.drift_score:
                current = current.left
            elif drift_score > current.drift_score:
                current = current.right
            else:
                return list(current.records)

        return []

    def range_query(self, min_drift: float, max_drift: float) -> list[FeatureVector]:
        """Extrae en orden ascendente todos los vectores cuyo drift esté en [min_drift, max_drift].

        Requisitos de evaluación:
        - Validar que `0.0 <= min_drift <= 1.0` y `0.0 <= max_drift <= 1.0`.
        - Lanzar `ValueError` si `min_drift > max_drift`.
        - Aplicar poda recursiva (no recorrer subárbol izquierdo si `node.drift_score <= min_drift`,
          ni subárbol derecho si `node.drift_score >= max_drift`) para lograr O(log n + k).
        """
        if not (0.0 <= min_drift <= 1.0) or not (0.0 <= max_drift <= 1.0):
            raise ValueError("min_drift y max_drift deben estar en el rango [0.0, 1.0]")
        if min_drift > max_drift:
            raise ValueError("min_drift no puede ser mayor que max_drift")

        result: list[FeatureVector] = []
        self._range_query_helper(self.root, min_drift, max_drift, result)
        return result

    def _range_query_helper(
        self, node: Optional[BSTNode], min_drift: float, max_drift: float, result: list[FeatureVector]
    ) -> None:
        if node is None:
            return
        if node.drift_score > min_drift:
            self._range_query_helper(node.left, min_drift, max_drift, result)
        if min_drift <= node.drift_score <= max_drift:
            result.extend(node.records)
        if node.drift_score < max_drift:
            self._range_query_helper(node.right, min_drift, max_drift, result)

    def inorder_traversal(self) -> list[FeatureVector]:
        """Devuelve todos los vectores almacenados ordenados ascendentemente por `drift_score`."""
        result: list[FeatureVector] = []
        self._inorder_helper(self.root, result)
        return result

    def _inorder_helper(
        self, node: Optional[BSTNode], result: list[FeatureVector]
    ) -> None:
        if node is None:
            return
        self._inorder_helper(node.left, result)
        result.extend(node.records)
        self._inorder_helper(node.right, result)

    def clear(self) -> None:
        """Vacía el árbol por completo."""
        self.root = None
        self._size = 0


# Alias de compatibilidad requerido por el enunciado
BinarySearchTree = DriftIndexBST


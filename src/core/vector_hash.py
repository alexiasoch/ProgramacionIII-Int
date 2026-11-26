"""[HITO 1] Tabla Hash con resolución de colisiones por encadenamiento (Separate Chaining).

Análisis de Complejidad Computacional (Big-O):

Notación:
- n: Número total de vectores (FeatureVector) únicos almacenados en la tabla.
- m (capacity): Número total de buckets (cubetas) en el arreglo `self.buckets`.
- alpha (α = n / m): Factor de carga promedio (cantidad esperada de nodos por bucket).
- L: Longitud en caracteres de la clave `feature_id`.

1. `_hash(key)`:
   - Tiempo promedio y peor caso: O(L), ya que recorre carácter por carácter la cadena `key`.
     Como en la práctica los identificadores `feature_id` tienen una longitud acotada,
     se considera O(1) respecto al tamaño n de la tabla.
   - Espacio auxiliar: O(1). Solo utiliza variables escalares fijas (`h` y `char`) y aplica
     `% self.capacity` en cada iteración para evitar que el acumulador crezca en memoria.

2. `put(record)`:
   - Tiempo promedio: O(1 + α). Calcula el índice en O(1) y recorre en promedio α nodos
     del bucket para verificar si la clave ya existe; si no está, inserta al inicio en O(1).
     Cuando α se mantiene acotado (α <= 1), se simplifica a O(1).
   - Tiempo peor caso: O(n). Si todas las claves colisionan en un mismo bucket (α = n),
     debe recorrer toda la lista enlazada de longitud n antes de actualizar o insertar.
   - Espacio auxiliar: O(1) por operación (puntero `current` y un `HashNode` si es nuevo).

3. `search(feature_id)`:
   - Tiempo promedio: O(1 + α) -> O(1) con factor de carga bajo, al saltar directamente
     al bucket correspondiente y revisar en promedio α nodos de su cadena.
   - Tiempo peor caso: O(n). Ocurre cuando todas las claves caen en el mismo bucket
     y el elemento buscado está al final de la cadena o no existe.
   - Espacio auxiliar: O(1). Recorre la cadena de forma iterativa sin memoria extra.

4. `delete(feature_id)`:
   - Tiempo promedio: O(1 + α) -> O(1) con factor de carga bajo, al localizar el nodo
     en la cadena promedio de longitud α y reenlazar punteros en O(1).
   - Tiempo peor caso: O(n). Si todos los elementos colisionan en un único bucket,
     requiere recorrer hasta n nodos para encontrar y desvincular el registro.
   - Espacio auxiliar: O(1). Solo mantiene dos referencias fijas (`prev` y `current`).

Espacio total de la estructura:
La tabla hash completa ocupa O(m + n) en memoria: O(m) para el arreglo base de buckets
(`self.buckets`) más O(n) para los nodos `HashNode` enlazados dinámicamente.

Nota sobre degradación y redimensionamiento (rehashing):
Esta implementación mantiene una capacidad fija (`self.capacity`) sin redimensionamiento
dinámico. Si n crece mucho respecto a m (α >> 1) o si las claves provocan colisiones
masivas en un mismo bucket, las cadenas se alargan y las operaciones se degradan de O(1)
a O(n) lineal. Además, a diferencia del BST, no soporta consultas por rango ordenadas
porque la función hash destruye el orden relativo entre claves.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from tomlkit import key

from config.settings import DEFAULT_HASH_CAPACITY, FeatureVector


@dataclass
class HashNode:
    """Nodo de lista simplemente enlazada para un bucket de la Tabla Hash."""

    key: str
    value: FeatureVector
    next: Optional[HashNode] = None


class FeatureHashTable:
    """Tabla Hash con encadenamiento separado para indexar objetos `FeatureVector` por ID.

    IMPORTANTE: Prohibido delegar el almacenamiento a un `dict` nativo de Python.
    Debe manipularse la lista `self.buckets` y los nodos enlazados `HashNode`.
    """

    def __init__(self, capacity: int = DEFAULT_HASH_CAPACITY) -> None:
        """Inicializa la tabla hash con un número fijo de buckets.

        Raises:
            ValueError: Si `capacity <= 0` o no es un entero válido.
        """
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity <= 0:
            raise ValueError("La capacidad de la tabla hash debe ser un entero positivo.")
        self.capacity: int = capacity
        self.buckets: list[Optional[HashNode]] = [None] * self.capacity
        self._size: int = 0

    def __len__(self) -> int:
        """Devuelve la cantidad de registros únicos almacenados."""
        return self._size

    def _hash(self, key: str) -> int:
        """Calcula el índice del bucket en `[0, self.capacity - 1]` para la clave `key`.

        Requisitos de evaluación:
        - Validar que `key` sea un `str` no vacío (`ValueError` si está vacío o solo espacios).
        - Implementar una función de dispersión determinista módulo `self.capacity`.
        """
        if not isinstance(key, str):
            raise TypeError("key debe ser una cadena de texto (str)")

        if key.strip() == "":
            raise ValueError("key no puede estar vacía ni contener solo espacios")

        h = 0
        for char in key:
            h = (h * 31 + ord(char)) % self.capacity

        return h

    def put(self, record: FeatureVector) -> None:
        """Inserta o actualiza un `FeatureVector` en la tabla hash en O(1) promedio.

        Requisitos de evaluación (Casos Borde):
        - Validar que `record` sea instancia de `FeatureVector`.
        - Si `record.feature_id` ya existe en la lista enlazada del bucket, actualizar
          `current.value = record` sin incrementar `_size`.
        - Si hay colisión con otra clave distinta, enlazar un nuevo `HashNode` en el bucket.
        """
        if not isinstance(record, FeatureVector):
            raise TypeError("record debe ser una instancia de FeatureVector")

        index = self._hash(record.feature_id)

        current = self.buckets[index]
        while current is not None:
            if current.key == record.feature_id:
                current.value = record
                return
            current = current.next

        new_node = HashNode(key=record.feature_id, value=record, next=self.buckets[index])
        self.buckets[index] = new_node
        self._size += 1

    def search(self, feature_id: str) -> Optional[FeatureVector]:
        """Recupera un `FeatureVector` por su identificador en O(1) promedio.

        Returns:
            La instancia `FeatureVector` si se encuentra en la cadena del bucket, o `None`.
        """
        if not isinstance(feature_id, str):
            raise TypeError("feature_id debe ser una cadena de texto (str)")

        index = self._hash(feature_id)
        current = self.buckets[index]

        while current is not None:
            if current.key == feature_id:
                return current.value
            current = current.next

        return None

    def delete(self, feature_id: str) -> bool:
        """Elimina un registro de la lista enlazada del bucket correspondiente.

        Returns:
            `True` si el nodo fue encontrado y desvinculado; `False` si no existía.
        """
        index = self._hash(feature_id)

        prev: Optional[HashNode] = None
        current = self.buckets[index]
        while current is not None:
            if current.key == feature_id:
                if prev is None:
                    self.buckets[index] = current.next
                else:
                    prev.next = current.next
                self._size -= 1
                return True
            prev = current
            current = current.next

        return False

    def load_factor(self) -> float:
        """Calcula el factor de carga actual `alpha = n / capacity`."""
        return self._size / self.capacity

    def clear(self) -> None:
        """Reinicia todos los buckets de la tabla hash."""
        self.buckets = [None] * self.capacity
        self._size = 0


# Alias de compatibilidad requerido por el enunciado
CustomHashTable = FeatureHashTable


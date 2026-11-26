# Bitácora de Implementación: FeatureForge AI

**Curso:** Programación III · **Proyecto integrador:** FeatureForge AI
**Inicio:** 2026-11-19

> **Alcance de la entrega (indicación del docente):** solo el **Hito 1** es obligatorio: `src/core/feature_tree.py` y `src/core/vector_hash.py`. Los Hitos 2 a 4 son opcionales. Si se usa un chat o agente de IA, debe documentarse todo el proceso (ver la sección *Registro de interacciones con el agente de IA*).

> Este documento registra, método por método, cómo pasé del problema al algoritmo, del algoritmo a la estructura, y de la estructura al código, junto con el análisis Big-O de cada decisión. Al terminar cada hito, su análisis de complejidad se copia al docstring del módulo correspondiente.

## Cómo se llena cada entrada

Cada método pasa por cuatro etapas, en orden:

1. **Algoritmo:** los pasos en español, con entradas, salidas y casos borde.
2. **Objetos y estructuras de control:** qué atributos intervienen y por qué elegí `if`, `while`, `for`, recursión o `try`.
3. **Implementación:** decisiones de sintaxis, errores que encontré y cómo los resolví.
4. **Complejidad y verificación:** Big-O temporal y espacial (caso promedio y peor caso) y el resultado de las pruebas.

Estados posibles: ⬜ Pendiente · 🟨 En progreso · ✅ Completado

---

## Tablero de avance

| Hito | Método | Estado | Pruebas |
|---|---|---|---|
| 1 | `DriftIndexBST.insert()` | ✅ | 9/9 casos (script temporal) |
| 1 | `DriftIndexBST.search()` | ✅ | 2/2 pruebas oficiales |
| 1 | `DriftIndexBST.inorder_traversal()` | ✅ | 1/1 prueba oficial |
| 1 | `DriftIndexBST.range_query()` | ✅ | 3/3 pruebas que lo usan |
| 1 | `FeatureHashTable._hash()` | ✅ | 9/9 casos (script temporal) |
| 1 | `FeatureHashTable.put()` | ✅ | 3 pruebas oficiales (con `search`) |
| 1 | `FeatureHashTable.search()` | ✅ (origen documentado) | 3 pruebas oficiales |
| 1 | `FeatureHashTable.delete()` | ✅ | 2/2 pruebas oficiales + 10/10 casos (script temporal) |
| 1 | Informe Big-O en los docstrings | ✅ `feature_tree.py` · ✅ `vector_hash.py` | `__doc__` verificado en ambos |
| — | *Hitos 2 a 4: opcionales* | | |
| 2 | `EmbeddingJSONManager.validate_schema()` | ⬜ | — |
| 2 | `EmbeddingJSONManager.stream_parse_json()` | ⬜ | — |
| 2 | `EmbeddingJSONManager.save_json()` | ⬜ | — |
| 2 | `EmbeddingJSONManager.json_to_csv()` | ⬜ | — |
| 2 | `EmbeddingJSONManager.csv_to_json()` | ⬜ | — |
| 3 | `compute_metrics_summary()` | ⬜ | — |
| 3 | `MLOpsDashboard.validate_drift_inputs()` | ⬜ | — |
| 3 | `MLOpsDashboard.index_records()` | ⬜ | — |
| 3 | `MLOpsDashboard.load_dataset_from_json()` | ⬜ | — |
| 3 | `MLOpsDashboard.on_filter_drift_event()` | ⬜ | — |
| 3 | `MLOpsDashboard.on_search_id_event()` | ⬜ | — |
| 4 | `FeatureStoreDB.initialize_schema()` | ⬜ | — |
| 4 | `FeatureStoreDB.upsert_feature()` | ⬜ | — |
| 4 | `FeatureStoreDB.bulk_upsert()` | ⬜ | — |
| 4 | `FeatureStoreDB.get_feature()` | ⬜ | — |
| 4 | `FeatureStoreDB.get_all_features()` | ⬜ | — |
| 4 | `FeatureStoreDB.delete_feature()` | ⬜ | — |
| 4 | `FeatureStoreDB.get_drift_report()` | ⬜ | — |
| 4 | `bootstrap_system()` en `main.py` | ⬜ | — |

### Estado de las pruebas

| Fecha | Suite | Resultado |
|---|---|---|
| 2026-11-19 | `test_hito1_*.py` | 13 pruebas, 11 con error (`NotImplementedError`): punto de partida |
| 2026-11-25 | `test_search_exact_drift_score` y `test_edge_case_duplicate_drift_scores_preserved` | 2 de 2 ok: primeras pruebas oficiales superadas (`insert` + `search`) |
| 2026-11-25 | `test_hito1_*.py` (suite completa) | **7 de 13 ok** · 1 falla (`range_query`, orden) · 5 con error (tabla hash, `NotImplementedError`) |
| 2026-11-25 | `test_hito1_*.py` (suite completa) | **8 de 13 ok**: las **7 pruebas del BST pasan** · 5 con error (tabla hash, sin implementar) |
| 2026-11-26 | `test_hito1_*.py` (suite completa) | **8 de 13 ok**: `feature_tree.py` **terminado** (código + docstring) · 5 con error (tabla hash) |
| 2026-11-26 | `test_hito1_*.py` (suite completa) | **11 de 13 ok** · 2 con error: `delete()` sin implementar |
| 2026-11-26 | `test_hito1_*.py` (suite completa) | ✅ **13 de 13 ok**: todo el código del Hito 1 funciona |
| 2026-11-26 | `test_hito1_*.py` (verificación final) | ✅ **13 de 13 ok** · 0 `TODO` y 0 `NotImplementedError` en `src/core/` · `__doc__` con el informe Big-O en ambos módulos |

---

## Hito 1: Núcleo algorítmico (`src/core/`)

### 1.1 `DriftIndexBST.insert(record)` ✅

**Archivo:** `src/core/feature_tree.py`

#### Etapa 1: Algoritmo

- **Entradas:** `record`, un objeto que se espera sea `FeatureVector`.
- **Salidas / efectos:** no retorna nada (`None`); modifica el árbol y, a veces, `_size`.
- **Validaciones previas:** ✅
  - Si `record` no es instancia de `FeatureVector` → `TypeError`.
  - Si `record.drift_score` no cumple `0.0 <= drift_score <= 1.0` → `ValueError`.
- **Pasos:** *(se completa al cerrar los casos borde)*
  1. Validar el tipo (`TypeError`) y el rango del `drift_score` (`ValueError`).
  2. Si `self.root` es `None`, crear el nodo raíz y sumar 1 a `_size`.
  3. Si no, empezar en la raíz y comparar el `drift_score` del record con el del nodo actual:
     - **Menor:** ir a la izquierda. **Mayor:** ir a la derecha. Todo lo menor que un nodo vive en su subárbol izquierdo; todo lo mayor, en el derecho.
     - Si el hijo de ese lado es `None`, crear ahí el `BSTNode` nuevo, engancharlo como `left` o `right` y sumar 1 a `_size`.
     - Si el hijo existe, moverse a él y repetir la misma comparación. Se repite nivel por nivel (con un ciclo o con recursión) hasta encontrar un hueco `None` o un nodo con el mismo `drift_score`.
  4. Si se llega a un nodo con el **mismo** `drift_score`, no se crea un nodo nuevo: se recorre `records` comparando el `feature_id` de cada vector guardado con el del record.
     - Si se encuentra, se reemplaza el vector en esa misma posición y `_size` **no** cambia.
     - Si se termina de recorrer la lista sin encontrarlo, se agrega al final (`append`) y `_size` aumenta en 1.
- **Casos borde:** ✅
  - Árbol vacío: se crea un `BSTNode` con el `drift_score` del record, `records` con **el objeto `FeatureVector` completo** (no solo su `feature_id`), y `left` y `right` en `None`. Ese nodo se asigna a `self.root` y `self._size` pasa de 0 a 1.
  - `drift_score` repetido con `feature_id` nuevo: se reutiliza el nodo existente y el vector se agrega a `records`. `_size` aumenta, porque cuenta **vectores**, no nodos. Lo verifica `test_edge_case_duplicate_drift_scores_preserved`.
  - `feature_id` repetido en el mismo nodo: el vector se actualiza en su posición, sin duplicarlo, y `_size` no cambia, porque no entró ningún vector nuevo.

**✅ Etapa 1 cerrada (2026-11-25).**

#### Etapa 2: Objetos y estructuras de control

- **Objetos que intervienen:** el árbol (`self`, con `self.root` y `self._size`), los nodos `BSTNode` (`drift_score`, `records`, `left`, `right`) y el `record` (`FeatureVector`, del que uso `drift_score` y `feature_id`).
- **Recorrido: ciclo `while` (iterativo), no recursión.**
  - No consume memoria extra en la pila de llamadas, lo que importa si el árbol se desbalancea y se vuelve muy profundo.
  - Una variable `current` empieza en la raíz y baja nivel por nivel.
  - Antes de mover `current` a un hijo, reviso si ese hijo es `None`. Si lo es, engancho ahí el nodo nuevo y termino con `return`, así que el ciclo nunca "se pasa" a un `None`.
- **Comparación de tres vías: `if / elif / else`.** Menor, mayor e igual son mutuamente excluyentes: en cada nodo solo se cumple una. Con `elif`, Python deja de evaluar en cuanto entra a una rama, y así evito que un cambio hecho en un bloque active otro `if` en la misma vuelta.
- **Búsqueda del `feature_id` en `records`: `for` con `enumerate`.** Necesito el índice `i` para reemplazar con `node.records[i] = ...`. Si solo uso `for item in node.records`, asignar `item = nuevo` cambia la variable local del ciclo, no la lista.

**✅ Etapa 2 cerrada (2026-11-25).**

#### Etapa 3: Implementación

Se escribe un bloque lógico a la vez.

- **Bloque 1: validaciones** ✅ (2026-11-25)
  - Primero `isinstance(record, FeatureVector)` → `TypeError`. Después la comparación encadenada `0.0 <= record.drift_score <= 1.0` negada con `not (...)` → `ValueError`.
  - El tipo se revisa primero porque, si `record` no es un `FeatureVector`, leer `record.drift_score` podría fallar con un `AttributeError` en lugar del `TypeError` esperado.
- **Bloque 2: árbol vacío** ✅ (2026-11-25)
  - `if self.root is None:` → `BSTNode(drift_score=..., records=[record])` asignado a `self.root`, `self._size += 1` y `return`.
  - El módulo vuelve a importarse sin errores.
  - **Por qué el `return`:** sin él, después de crear la raíz Python seguiría al bloque 3, compararía el `record` contra la raíz recién creada, encontraría el mismo `drift_score` y lo procesaría otra vez como si fuera un duplicado. El `return` termina el método en cuanto el trabajo está hecho.
- **Por qué el `return` importa aunque el resultado saliera bien:** además de evitar el trabajo de volver a comparar la raíz recién creada, separa los casos base del recorrido. Sin él, el bloque 3 actualizaría un nodo que se acaba de crear, el flujo sería difícil de razonar y aparecerían bugs si luego cambia la forma de manejar los duplicados.
- **Bloque 3: recorrido con `while` y comparación `if/elif/else`** 🟨 (2026-11-25)
  - Lógica correcta: `current` empieza en la raíz y `while True` repite. En las ramas menor y mayor se revisa si el hijo es `None`: si lo es, se engancha un `BSTNode`, se suma 1 a `_size` y se hace `return`; si no, se avanza a ese hijo. La rama "igual" queda temporalmente en `pass  # Bloque 4`.
  - **Riesgo identificado:** con `pass` en la rama "igual", un `drift_score` repetido produce un **ciclo infinito**. `pass` no sale del `while True` (no hay `return`) ni mueve `current`, así que cada vuelta evalúa el mismo nodo. No se ejecutan pruebas hasta completar el bloque 4.
  - Indentación corregida; el módulo se importa sin errores. ✅
- **Bloque 4: mismo `drift_score` (búsqueda en `records` con `enumerate`)** 🟨 (2026-11-25)
  - **Diseño:** en cada vuelta del `for`, comparar el `feature_id` del vector guardado en esa posición con el `feature_id` del `record` nuevo.
  - **Si coincide:** reemplazar en la misma posición (`current.records[i] = record`) y salir con `return`. No se suma a `_size`, y el `return` corta a la vez el `for` y el `while True`, así que tampoco se ejecuta el `append` posterior.
  - **Si el `for` termina sin encontrarlo:** `append` del `record`, sumar 1 a `_size` y `return`.
  - **Por qué el `append` va fuera del `for`:** si estuviera dentro, se ejecutaría en la primera vuelta que no coincida, sin revisar el resto de la lista. Si el `feature_id` estaba más adelante, el vector quedaría duplicado y `_size` se inflaría. Al dejarlo al nivel del `for`, solo se agrega cuando se recorrió toda la lista sin coincidencias.
  - Código del `for` y del `append` correcto; `else` duplicado eliminado. ✅

**Verificación de `insert()` (2026-11-25).** Script temporal fuera del repositorio; las pruebas oficiales también necesitan `inorder_traversal()`. 9 de 9 casos pasan:

| # | Caso | Resultado |
|---|---|---|
| 1 | Árbol vacío: la raíz es 0.42 y `_size == 1` | ✅ |
| 2 | Menor: 0.30 queda en `root.left` | ✅ |
| 3 | Mayor: 0.80 queda en `root.right` | ✅ |
| 4 | Dos niveles: 0.35 queda en `root.left.right` | ✅ |
| 5 | Mismo drift con ID nuevo: `records = [vec_002, vec_003]` y `_size == 5` | ✅ |
| 6 | Mismo drift con ID existente: se reemplaza en su posición, sin duplicar, y `_size` sigue en 5 | ✅ |
| 7 | `TypeError` con un tipo inválido | ✅ |
| 8 | `ValueError` con drift fuera de rango | ✅ |
| 9 | `_size` no cambia tras los errores | ✅ |

**✅ Etapa 3 cerrada (2026-11-25).**
- **Errores encontrados y cómo los resolví:**
  - **`IndentationError` (bloque 2):** la línea `if self.root is None:` quedó en la columna 0, fuera del método. Python cerró `insert()` en ese punto y, al llegar a `def search(...)`, encontró una indentación que no coincidía con ningún nivel anterior. Por eso el archivo completo no se podía importar. *Cómo lo resolví:* indenté la línea con 8 espacios, igual que las validaciones, y **guardé el archivo**. El primer intento no funcionó porque el cambio estaba solo en el editor y no en el disco. *Lección:* Python reporta dónde **detecta** el error (línea 65), no necesariamente dónde **empieza** (línea 60).
  - **`IndentationError` (bloque 3):** las líneas 65-66 (`current = self.root` y `while True:`) tienen **9 espacios** en lugar de 8. Un solo espacio de más basta para que Python no las reconozca como parte de ningún bloque abierto. *Cómo lo resolví:* las dejé con 8 espacios, usando el indicador de columna de VS Code (Col 9 = 8 espacios), y guardé.
  - **`SyntaxError: invalid syntax` (bloque 4):** agregué un segundo `else:` con el código nuevo, pero dejé el `else: pass  # Bloque 4` anterior. Una cadena `if / elif / else` solo admite **un** `else`, y tiene que ser el último eslabón. Python no sabe a qué `if` pertenece el segundo. *Cómo lo resolví:* borré las líneas `else:` y `pass  # Bloque 4`. *Lección:* un marcador provisional como `pass` hay que **reemplazarlo**, no escribir debajo de él.

#### Etapa 4: Complejidad y verificación

*n* = número de nodos (`drift_score` distintos) · *h* = altura del árbol · *m* = vectores en el nodo con el mismo `drift_score`.

| Caso | Tiempo | Espacio auxiliar | Justificación |
|---|---|---|---|
| Promedio (árbol balanceado) | O(log n + m) | O(1) | El `while` baja un nivel por vuelta, así que hace O(h) vueltas. Cada nivel duplica la capacidad (2⁰, 2¹, …, 2ʰ ≈ n), de modo que h ≈ log₂ n. El `for` sobre `records` cuesta O(m), y m suele ser O(1) si casi no hay drifts repetidos |
| Peor caso (datos ordenados) | O(n + m) | O(1) | Si los drifts llegan ordenados (0.10, 0.20, 0.30…), el árbol degenera en una lista inclinada hacia un solo lado y h = n |

- **Espacio:** la versión iterativa solo reasigna la referencia `current`, así que su memoria auxiliar es O(1). Una versión **recursiva** apilaría un marco por nivel en la pila de llamadas: O(h), es decir, O(log n) en promedio y O(n) en el peor caso. Esto confirma la decisión de la Etapa 2.
- **Pruebas relacionadas:** `test_insert_and_inorder_traversal_sorted` y `test_edge_case_duplicate_drift_scores_preserved`. Se ejecutarán cuando estén listos `search()` e `inorder_traversal()`.

**✅ Etapa 4 cerrada · `insert()` completo (2026-11-25).**

---

### 1.2 `DriftIndexBST.search(drift_score)` ✅

**Archivo:** `src/core/feature_tree.py`

#### Etapa 1: Algoritmo

- **Entradas:** `drift_score`, un número (`float`), no un `FeatureVector`.
- **Salidas:** `list[FeatureVector]`, con los vectores de ese puntaje o `[]`.
- **Validación:** solo el rango `0.0 <= drift_score <= 1.0` → `ValueError`. No hace falta `isinstance(..., FeatureVector)`, porque no se recibe un vector.
- **Pasos:**
  1. Validar el rango.
  2. Empezar en la raíz y comparar con el `drift_score` del nodo actual: si es menor, bajar a la izquierda; si es mayor, a la derecha. Es la misma lógica que en `insert`, pero **sin detenerse antes del `None` ni modificar el árbol**: se avanza directamente al hijo.
  3. Si es igual, devolver los `records` del nodo. Conviene devolver una **copia** (`list(...)`) para que quien llame al método no altere por accidente la lista interna del nodo.
  4. Si la referencia actual llega a `None`, el puntaje no existe: devolver `[]`.
- **Casos borde:** ✅
  - No encontrado (ej. 0.55 en un árbol con 0.42, 0.30 y 0.80): 0.42 → derecha → 0.80 → izquierda → `None` → `[]`.
  - Árbol vacío: no necesita un caso aparte. La referencia empieza en `self.root`, que ya es `None`, así que no se entra al ciclo y se devuelve `[]`.

**✅ Etapa 1 cerrada (2026-11-25).**

#### Etapa 2: Objetos y estructuras de control

- **Ciclo: `while current is not None`, no `while True`.** La condición natural para seguir buscando es tener un nodo válido que revisar. Si se llega a un hueco `None`, o si el árbol empieza vacío, el ciclo termina solo y de forma limpia, sin preguntar en cada rama si el hijo es `None` antes de moverse.
  - **Contraste con `insert`:** allí se usó `while True` porque había que detenerse **antes** del `None` para enganchar un nodo. Aquí se deja que la referencia **llegue** a `None`, porque eso significa "no existe".
- **`return []` después del ciclo, fuera del `while`.** Se ejecuta cuando el ciclo termina de forma natural: se bajó hasta el fondo sin encontrar el puntaje, o `self.root` era `None` desde el inicio.
- **`if / elif / else` de tres ramas:** menor → izquierda, mayor → derecha, igual → encontrado. Solo el `else` tiene `return` (`list(current.records)`); las otras dos solo mueven `current`.

**✅ Etapa 2 cerrada (2026-11-25).**

#### Etapa 3: Implementación

- **Código** 🟨 (2026-11-25): la validación del parámetro, `while current is not None`, las tres ramas, `return list(current.records)` y `return []` después del ciclo. La lógica es correcta.
- **Predicción antes de la prueba:** al buscar 0.55, el ciclo baja comparando hasta llegar a un hijo `None`. `current` se vuelve `None`, el `while` termina sin entrar al `else` y se ejecuta el `return []` final, sin lanzar errores ni modificar el árbol.
- **Errores encontrados y cómo los resolví:**
  - **`IndentationError: expected an indented block after function definition`:** el método completo (con su línea `def search(...)` y su docstring) quedó pegado **dentro** del método original, en vez de reemplazar solo el `raise NotImplementedError`. Python ve un primer `def search` cuyo cuerpo no está indentado correctamente. *Cómo lo resolví:* borré la segunda firma `def search` y el docstring duplicado, para que después del primer docstring siga directamente el `if not` con 8 espacios. *Lección:* al reemplazar un `TODO`, sustituir **solo** el `raise NotImplementedError`, no volver a pegar la firma del método.
- **Pruebas oficiales** ✅ (2026-11-25):
  - `test_search_exact_drift_score`: ok. La búsqueda de 0.55 devolvió `[]`, como se predijo.
  - `test_edge_case_duplicate_drift_scores_preserved`: ok. También valida `insert()` con drifts repetidos.

**✅ Etapa 3 cerrada (2026-11-25).**

#### Etapa 4: Complejidad y verificación

| Caso | Tiempo | Espacio auxiliar | Justificación |
|---|---|---|---|
| Promedio (árbol balanceado) | O(log n + m) | O(m) | El descenso es igual que en `insert()`: O(h) con h ≈ log₂ n. Al encontrar el nodo, la copia `list(current.records)` cuesta O(m) en tiempo y reserva O(m) de memoria para la lista devuelta |
| Peor caso (árbol degenerado) | O(n + m) | O(m) | Con datos ordenados, h = n |

- **Diferencia con `insert()`:** al encontrar el nodo no hay que recorrer `records` buscando un `feature_id` ni crear nodos. El costo O(m) viene de la **copia**, no de una búsqueda.
- **En la práctica:** si casi no hay drifts repetidos, m ≈ 1 y la copia se comporta como O(1).
- **Decisión de diseño:** la copia vale la pena. m suele ser muy pequeño, y el costo es mínimo frente al riesgo de que código externo modifique la lista interna y corrompa `_size` o los datos del árbol sin pasar por `insert()`. Es **encapsulamiento**.

**✅ Etapa 4 cerrada · `search()` completo (2026-11-25).**

---

### 1.3 `DriftIndexBST.inorder_traversal()` ✅

*(Se implementa antes que `range_query`, porque `range_query` es un recorrido en orden con poda.)*

**Archivo:** `src/core/feature_tree.py`

#### Etapa 1: Algoritmo

- **Entradas:** ninguna (solo `self`).
- **Salidas:** `list[FeatureVector]` con **todos** los vectores, ordenados de menor a mayor `drift_score`. Si el árbol está vacío, `[]`.
- **Diferencia con `insert` y `search`:** ya no se baja por un solo camino; hay que visitar **todos** los nodos.
- **Descubrimiento con un ejemplo** (árbol 50 → 30 [20, 40], 70 [—, 80]): la lista ordenada es 20, 30, 40, 50, 70, 80. Lo que queda a la izquierda del 50 en la lista (20, 30, 40) es exactamente su subárbol izquierdo, y lo que queda a la derecha (70, 80), su subárbol derecho.
- **Regla (recorrido en orden):** para listar un subárbol en orden, primero se lista el subárbol **izquierdo**, después el **nodo actual** y al final el subárbol **derecho**.
- **Técnica: recursión.** Cada subárbol es a su vez un BST más pequeño que sigue la misma regla.
  - **Caso base:** el nodo es `None` (un hijo vacío o el árbol entero vacío). Se regresa sin hacer nada.
- **Visitar un nodo:** se agregan **todos** sus `records` al resultado (por ejemplo, con `.extend(node.records)`), para incluir todos los vectores que comparten ese `drift_score`.

**✅ Etapa 1 cerrada (2026-11-25).**

#### Etapa 2: Objetos y estructuras de control

- **Problema de diseño:** la recursión necesita recibir un nodo, pero `inorder_traversal(self)` no tiene ese parámetro. **Solución:** un método auxiliar privado, `self._inorder_helper(node, result)`. El método público crea la lista y llama al auxiliar con `self.root`.
- **Acumulación: opción (A), una sola lista compartida.** `inorder_traversal()` crea una lista vacía y se la pasa por referencia al auxiliar. Cada nodo hace `result.extend(node.records)` sobre esa misma lista y el auxiliar no retorna nada.
  - **Por qué no la opción (B)** (cada llamada retorna su lista y se concatena `izquierda + nodo + derecha`): cada concatenación crea una lista nueva y copia otra vez todos los elementos de los subárboles al subir de nivel. Eso desperdicia memoria en listas temporales y degrada el tiempo (ver Etapa 4). Con (A) solo existe una lista, y cada vector se agrega una vez en O(1) amortizado.
- **Por qué aquí sí recursión (a diferencia de `insert` y `search`):** en `insert()` y `search()` se baja por **una** sola rama sin volver atrás, y una variable `current` basta. En el recorrido en orden, al terminar el subárbol izquierdo hay que **volver** al nodo padre para procesarlo e irse a su subárbol derecho. La pila de llamadas guarda automáticamente esos nodos pendientes. Con un `while` habría que mantener una pila manual (`stack = []`), que gasta la misma memoria O(h) pero con un código más enredado.

**✅ Etapa 2 cerrada (2026-11-25).**

#### Etapa 3: Implementación

- **Código** ✅ (2026-11-25):
  - `inorder_traversal()` crea `result`, llama a `self._inorder_helper(self.root, result)` y retorna `result`.
  - `_inorder_helper(node, result)` tiene el caso base `if node is None: return` y luego: recursión izquierda → `result.extend(node.records)` → recursión derecha.
- **Pregunta de control:** si el `extend` va **antes** de la recursión izquierda, el recorrido deja de ser en orden y se vuelve **preorden** (nodo → izquierdo → derecho). En el árbol de ejemplo saldría 50, 30, 20, 40, 70, 80, que **no** está ordenado.
- **Prueba oficial:** `test_insert_and_inorder_traversal_sorted`: ok.

**✅ Etapa 3 cerrada (2026-11-25).**

#### Etapa 4: Complejidad y verificación

*n* = número total de vectores · *h* = altura del árbol.

| Caso | Tiempo | Espacio: lista `result` | Espacio: pila de recursión |
|---|---|---|---|
| Promedio (árbol balanceado) | O(n) | O(n) | O(log n) |
| Peor caso (árbol degenerado) | O(n) | O(n) | O(n) |

- **Tiempo O(n) en ambos casos:** la forma del árbol no importa, porque el método **tiene** que visitar todos los nodos y agregar cada vector una sola vez.
- **Espacio:** la lista de salida siempre ocupa O(n). La pila de llamadas ocupa O(h): O(log n) si el árbol está balanceado y O(n) si está degenerado.
- **Pregunta pendiente de la Etapa 2, la opción (B) descartada:** en un árbol degenerado, el vector más profundo se copia una vez por cada nivel que sube la recursión al concatenar (n veces), el siguiente n − 1 veces, y así sucesivamente. El total es n + (n − 1) + … + 1 = n(n + 1)/2, así que **(B) se degrada a O(n²)**. La opción (A) elegida se mantiene en O(n).
- **Límite práctico de la recursión en Python:** la pila de llamadas tiene un límite por defecto de unas 1000 llamadas (`sys.getrecursionlimit()`). En un árbol degenerado con más de ~1000 nodos, como cuando los vectores llegan ordenados, el auxiliar lanzaría `RecursionError`. No afecta las pruebas del curso, pero es un costo real de elegir recursión frente a un recorrido iterativo con pila manual, o frente a un árbol autobalanceado (AVL, rojo-negro).
- **Prueba oficial:** `test_insert_and_inorder_traversal_sorted`: ok.

**✅ Etapa 4 cerrada · `inorder_traversal()` completo (2026-11-26).**

### 1.4 `DriftIndexBST.range_query(min_drift, max_drift)` ✅

> **Nota (2026-11-25):** al ejecutar la suite completa del Hito 1, el agente encontró que `range_query()` y un auxiliar `_range_query_helper()` ya tenían código en `feature_tree.py`, aunque este método no se había trabajado en las etapas de esta bitácora. **Origen del código (declarado por mí, 2026-11-25):** el código de este método, y en general el del proyecto, lo generé combinando varias fuentes: la guía de Claude Code en esta conversación (que explica, revisa y ejecuta pruebas, pero no escribe código en `src/`), el **autocompletado de VS Code** y, para lo que no sabía hacer, **otros dos LLM: Qwen y Gemini**. Las validaciones funcionan (pasan las pruebas de árbol vacío y de rango inválido), pero `test_range_query_extracts_matching_subset` **falla**: el resultado no sale en orden ascendente.

**Diagnóstico de la falla (mis respuestas, 2026-11-25):**
1. En `_range_query_helper`, el bloque `if min_drift <= node.drift_score <= max_drift: result.extend(...)` está **antes** de la llamada recursiva al subárbol izquierdo: justo después del `if node is None: return` y antes de revisar `node.left`.
2. Ese orden produce un recorrido en **preorden**: mete primero los datos del nodo padre y después los de sus hijos menores, así que el resultado no queda ascendente.
3. **Corrección propuesta:** mover el bloque `if min_drift <= ...` **entre** el `if` que baja al subárbol izquierdo y el `if` que baja al derecho. Así queda izquierdo → nodo → derecho (en orden) y se conservan los `if` de poda.

**Corrección aplicada (2026-11-25):** moví el bloque entre las dos llamadas recursivas. El cuerpo del auxiliar quedó en el orden correcto, pero al editar la línea `def _range_query_helper(` perdió sus 4 espacios y quedó en la columna 0. Eso provoca un `IndentationError` que impide cargar todo el módulo. *Cómo lo resolví:* devolví los 4 espacios a la línea del `def`, igual que los demás métodos de la clase.

**Prueba oficial:** `test_range_query_extracts_matching_subset`: ok ✅. Las etapas se documentan a continuación, después de corregir el código, para poder explicarlo y defenderlo.

#### Etapa 1: Algoritmo (documentado después de corregir el código)

- **Entradas:** `min_drift` y `max_drift`, ambos números.
- **Salidas:** `list[FeatureVector]` con los vectores cuyo drift está en `[min_drift, max_drift]`, en orden ascendente.
- **Validaciones:** ambos límites en `[0.0, 1.0]`, y `min_drift <= max_drift`. Si no se cumplen → `ValueError`.
- **Idea:** es un **recorrido en orden con poda**. Se aplica la regla izquierdo → nodo → derecho, pero solo se baja por las ramas que **pueden** contener valores del rango.
- **Las tres reglas del auxiliar:** bajar a la izquierda solo si `node > min`; agregar el nodo solo si `min <= node <= max`; bajar a la derecha solo si `node < max`.
- **Simulación con el rango [35, 75]** en el árbol 50 → 30 [20, 40], 70 [—, 80]:
  - **50:** 50 > 35, baja a la izquierda.
    - **30:** 30 no es > 35, así que **no** baja a la izquierda. 30 está fuera del rango y no se agrega. 30 < 75, baja a la derecha.
      - **40:** a la izquierda hay `None`. Se **agrega 40**. A la derecha hay `None`.
  - De vuelta en **50:** se **agrega 50**. 50 < 75, baja a la derecha.
    - **70:** a la izquierda hay `None`. Se **agrega 70**. 70 < 75, baja a la derecha.
      - **80:** a la izquierda hay `None`. 80 > 75, no se agrega. 80 no es < 75, así que no baja a la derecha.
  - **Resultado:** `[40, 50, 70]`, en orden ascendente.
- **Poda:** el nodo **20 nunca se visita**. Lo evita la primera regla estando en el 30, porque 30 no es mayor que 35. Si el 80 tuviera un hijo derecho, la tercera regla tampoco lo visitaría.
- **Por qué es seguro podar:** por la propiedad del BST, todo valor del subárbol izquierdo de un nodo es estrictamente menor que ese nodo. Estando en el 30 con `min = 35`, todo lo que cuelga a la izquierda es menor que 30 y, por lo tanto, menor que 35. Es imposible que entre en el rango.
- **Relación con la búsqueda binaria:** `search()` es una búsqueda binaria en el árbol: un solo camino, O(log n). `range_query()` también descarta mitades como la búsqueda binaria, pero no se detiene en un valor: recoge **todos** los que caen en el rango.

**✅ Etapa 1 cerrada (2026-11-26).**

#### Etapa 2: Objetos y estructuras de control

- **Igual que `inorder_traversal()`:** un auxiliar privado recursivo (`_range_query_helper`) con caso base `None` y una sola lista `result` compartida por referencia (opción A).
- **Diferencia clave: tres `if` independientes, no `if / elif / else`.** En el nodo 50 con el rango [35, 75] se cumplieron **las tres reglas a la vez**: bajar a la izquierda (50 > 35), agregar (35 ≤ 50 ≤ 75) y bajar a la derecha (50 < 75).
  - **Con `if / elif / else`** solo se ejecutaría la primera rama verdadera (bajar a la izquierda). Se perdería el propio 50 y nunca se bajaría al subárbol derecho, así que también se perdería el 70. El resultado quedaría incompleto: `[40]`.
- **Regla general:** `if / elif / else` cuando los caminos son **mutuamente excluyentes**, es decir, solo puede pasar uno por vuelta (como en `search()`). Varios `if` independientes cuando **varias acciones pueden cumplirse a la vez** sobre el mismo elemento (como en `range_query()`).

**✅ Etapa 2 cerrada (2026-11-26).**

#### Etapa 3: Implementación

- Código existente, corregido por mí: el bloque del `extend` pasó de preorden a quedar entre las dos recursiones, y la línea del `def` recuperó su indentación (ver la nota y la corrección arriba).

**✅ Etapa 3 cerrada (2026-11-26).**

#### Etapa 4: Complejidad y verificación

*n* = número total de vectores · *h* = altura · *k* = vectores devueltos (longitud de `result`). En la simulación con [35, 75], k = 3.

| Caso | Tiempo | Espacio | Justificación |
|---|---|---|---|
| Promedio (árbol balanceado) | O(log n + k) | O(log n + k) | La poda baja por los bordes del rango como una búsqueda binaria: O(log n) para ubicar ambos límites. Recoger lo que queda en medio cuesta O(k) |
| Rango completo [0.0, 1.0] | O(n) | O(n) | k = n y n domina sobre log n. Equivale a `inorder_traversal()`, porque no hay ninguna rama que podar |
| Peor caso (árbol degenerado) | O(n) | O(n) | Con una sola rama no hay mitades que descartar: hay que pasar nodo por nodo y h = n. O(n + k) se simplifica a O(n) porque k ≤ n |

- **Espacio:** la lista `result` ocupa O(k) y la pila de recursión O(h). En total O(h + k): O(log n + k) en promedio y O(n) en el peor caso.
- **Prueba oficial:** `test_range_query_extracts_matching_subset`: ok. También pasan `test_edge_case_empty_tree` y `test_edge_case_invalid_drift_score_and_inverted_range`.

**✅ Etapa 4 cerrada · `range_query()` completo (2026-11-26).**

### Informe Big-O en el docstring de `feature_tree.py` ✅

- **Contenido** ✅ (2026-11-26): notación (n, h, m, k); tiempo promedio, peor caso y espacio para los 4 métodos; y una nota sobre la degeneración y el límite de recursión.
- **Error encontrado:** `SyntaxError: from __future__ imports must occur at the beginning of the file`. El informe se escribió como un **segundo** docstring debajo del original, que conserva el `TODO`, en lugar de reemplazarlo.
  - Python solo reconoce como docstring del módulo la **primera** cadena del archivo. La segunda es una instrucción más.
  - `from __future__ import ...` debe ser la primera instrucción después del docstring. Con la segunda cadena en medio, deja de serlo y el módulo no carga. Las 13 pruebas fallan al importar.
  - *Primer intento (2026-11-26):* moví `from __future__ import annotations` a la línea 1. El módulo vuelve a cargar y las 8 pruebas pasan, pero el problema de fondo sigue: los **dos** docstrings continúan en el archivo, el `TODO` sigue presente, y como el `import` es ahora lo primero, **ninguna** de las dos cadenas es el docstring del módulo (`__doc__ == None`). El informe no es visible para `help()` ni para el evaluador.
  - *Cómo lo resolví:* borré el docstring original con el `TODO` y dejé `from __future__ import annotations` **debajo** de mi informe. Verificación: `__doc__` muestra el informe (45 líneas), no queda ningún `TODO` en el archivo y las 7 pruebas del BST pasan.
  - *Lección:* que las pruebas pasen no garantiza que la entrega esté completa. Las pruebas revisan el comportamiento, no la documentación.

---

### 1.5 `FeatureHashTable._hash(key)` ✅

**Archivo:** `src/core/vector_hash.py`

**Contexto de la estructura** (leído del código, 2026-11-26):
- `self.buckets` es una lista de tamaño `capacity`. Cada posición es `None` o el primer `HashNode` de una lista enlazada (`key`, `value`, `next`).
- `_hash(key)` convierte un `feature_id` (texto) en un índice de `self.buckets`.
- Prohibido usar `dict`: hay que manipular `self.buckets` y los `HashNode` directamente.
- Las pruebas exigen que `search("   ")` lance `ValueError`, así que `search` debe pasar por la validación de `_hash`.

#### Etapa 1: Algoritmo

- **Entrada:** `key` (el `feature_id`, texto). **Salida:** un entero en `[0, capacity - 1]`.
- **Validación:**
  - Si `key` no es `str` → `TypeError`. Es la misma convención que en `insert()`; el docstring no lo especifica, así que la decisión queda documentada aquí.
  - Si `key` está vacía o solo tiene espacios (`key.strip() == ""`) → `ValueError`.
- **Texto a número:** recorrer la clave carácter por carácter y usar `ord(c)`, que da el código Unicode (`ord('a') == 97`).
- **Combinar los caracteres:** una simple suma es un mal hash, porque los anagramas colisionan (`"abc"` y `"cba"` suman 294). Eso genera cadenas largas y degrada las búsquedas de O(1) a O(n). Para que importe la **posición** de cada carácter se usa un acumulado polinomial: `h = h * 31 + ord(c)`, con 31 como constante prima.
- **Ajustar al rango:** `h % self.capacity` siempre cae en `[0, capacity - 1]`, un índice válido de `self.buckets`.
- **Determinismo:** la misma clave debe dar siempre el mismo índice. Por eso **no** se usa el `hash()` nativo de Python, cuya semilla para `str` cambia en cada ejecución, ni números aleatorios. Si el índice cambiara, `put()` guardaría el vector en un bucket y `search()` lo buscaría en otro, y diría que no existe.

**✅ Etapa 1 cerrada (2026-11-26).**

#### Etapa 2: Objetos y estructuras de control

- **Orden de las validaciones:** primero `isinstance(key, str)` y después `key.strip()`. `.strip()` solo existe en las cadenas: llamarlo sobre `42` o `None` lanzaría un `AttributeError` en vez de la excepción controlada (`TypeError`).
- **Ciclo `for c in key`:** la clave es una secuencia finita con un número conocido de caracteres. En el árbol se usaba `while` porque se avanzaba por referencias sin saber cuántos niveles había hasta `None`.
- **Acumulador `h = 0`:** 0 es el neutro aditivo, así que el valor depende solo de los caracteres. Empezar en 1 sumaría un desplazamiento constante (1 · 31ⁿ) que no aporta nada, aunque el resultado seguiría siendo determinista.
- **`%` en cada vuelta:** `h = (h * 31 + ord(c)) % self.capacity`.
  - Si el `%` se aplicara solo al final, con una clave de 50 caracteres `h` llegaría a ~31⁵⁰. Python no desborda, porque sus enteros tienen precisión arbitraria, pero operar con números enormes es más lento y usa más memoria.
  - Aplicado en cada vuelta, `h` se mantiene en `[0, capacity - 1]`.
  - Por las propiedades de la aritmética modular, **ambas opciones dan el mismo resultado**. La diferencia es solo de eficiencia.

**✅ Etapa 2 cerrada (2026-11-26).**

#### Etapa 3: Implementación

- **Código** ✅ (2026-11-26): `isinstance` → `TypeError`; `key.strip() == ""` → `ValueError`; `h = 0`; `for char in key: h = (h * 31 + ord(char)) % self.capacity`; `return h`. Escrito y guardado al primer intento, sin errores de indentación.
- **Predicción:** con `capacity = 1`, `_hash` devuelve siempre 0, porque `x % 1 == 0`. Por eso sirve como prueba de colisiones forzadas: todo cae en un único bucket y obliga a encadenar todos los nodos en una sola lista, lo que verifica que `put`, `search` y `delete` manejan bien las cadenas.
- **Verificación temporal** (script fuera del repositorio): 9 de 9 casos pasan.

| # | Caso | Resultado |
|---|---|---|
| 1 | Índices en `[0, 10]` con `capacity = 11` | ✅ |
| 2 | Determinista: dos llamadas dan el mismo índice | ✅ |
| 3 | Determinista entre **tres ejecuciones distintas** de Python (`"vec_gamma"` → 5 siempre) | ✅ |
| 4 | `"abc"` y `"cba"` dan índices distintos (33 y 13 con `capacity = 97`) | ✅ |
| 5 | `capacity = 1` → siempre 0 | ✅ |
| 6 | `""` y `"   "` → `ValueError`; `42` y `None` → `TypeError` | ✅ |

- **Observación:** los 6 vectores de prueba caen en los buckets `[0, 5, 5, 6, 8, 10]` con `capacity = 11`. Dos claves distintas **colisionan de forma natural** en el bucket 5, sin forzarlo. El encadenamiento no es un caso raro.

**✅ Etapa 3 cerrada (2026-11-26).**

#### Etapa 4: Complejidad y verificación

*L* = longitud de la clave · *n* = registros en la tabla.

| Medida | Complejidad | Justificación |
|---|---|---|
| Tiempo exacto | O(L) | El `for` da L vueltas, una por carácter. Cada vuelta hace operaciones de costo constante (`ord`, multiplicación, suma, `%`) |
| Tiempo respecto a n | O(1) | No depende de n: `_hash("vec_gamma")` hace las mismas 9 vueltas con 10 o con 10 millones de registros. Como los `feature_id` tienen longitud acotada (unos 10 a 20 caracteres), L se comporta como una constante |
| Espacio auxiliar | O(1) | Solo usa `h` y `char`. Gracias al `%` en cada vuelta, `h` nunca supera `capacity - 1` y no se convierte en un entero gigante que ocupe más bytes al crecer L |

**✅ Etapa 4 cerrada · `_hash()` completo (2026-11-26).**

---

### 1.6 `FeatureHashTable.put(record)` ✅

**Archivo:** `src/core/vector_hash.py`

#### Etapa 1: Algoritmo

- **Validación:** si `record` no es instancia de `FeatureVector` → `TypeError`. No hace falta validar `record.feature_id` aquí, porque `self._hash()` ya verifica que sea un `str` no vacío.
- **Bucket vacío** (ej. `_hash` → 4 y `buckets[4]` es `None`): crear `HashNode(key=record.feature_id, value=record)` con `next = None`, guardarlo en `buckets[4]` y sumar 1 a `_size`.
- **Clave existente** (ej. `"vec_b"` en `buckets[2] → vec_a → vec_b → None`): empezar en la cabeza (`current = buckets[2]`) y avanzar con `current = current.next`, comparando `current.key == record.feature_id`. Al encontrarlo, actualizar `current.value = record` y salir **sin** tocar `_size`, porque no se agregó ningún registro.
- **Colisión con clave nueva** (ej. `"vec_c"` en el bucket 2): recorrer toda la cadena sin encontrarlo, crear el `HashNode` nuevo y sumar 1 a `_size`.
- **Inserción al inicio, no al final:**
  - Se hace con dos líneas: `new_node.next = buckets[index]` y `buckets[index] = new_node`.
  - Insertar al final exigiría guardar una referencia extra al nodo anterior (`prev`), o detener el ciclo un paso antes (`while current.next is not None`), y además un `if` aparte para el bucket vacío.
  - **Insertar al inicio cubre también el caso del bucket vacío:** si `buckets[index]` es `None`, `new_node.next` queda en `None` y el resultado es el mismo. El caso "bucket vacío" y el caso "colisión" son el **mismo código**.

**✅ Etapa 1 cerrada (2026-11-26).**

#### Etapa 2: Objetos y estructuras de control

- **Orden de los primeros pasos:** primero `isinstance(record, FeatureVector)` → `TypeError`, y después `index = self._hash(record.feature_id)`. Si llega `None`, un número o un `dict`, leer `record.feature_id` antes de validar lanzaría un `AttributeError` en lugar del `TypeError` del contrato.
- **Ciclo `while current is not None`**, como en `search()` del árbol. Como se inserta al inicio, no hace falta detenerse antes del `None` ni guardar un puntero al nodo anterior. Si el bucket está vacío, ni siquiera se entra al ciclo.
- **Inserción al inicio después del ciclo, fuera del `while`.** Solo se llega ahí si el ciclo recorrió toda la cadena sin encontrar la clave, o si el bucket estaba vacío. Ahí se crea el `HashNode`, se enlaza al inicio de `buckets[index]` y se suma 1 a `_size`.
- **`return` dentro del ciclo al actualizar:** sin él, el ciclo seguiría hasta `None` y se ejecutaría la inserción al inicio. Quedaría un nodo **duplicado** con el mismo `feature_id` y `_size` se inflaría. Es el mismo bug que se evitó en el bloque 4 de `insert()` con el `return` dentro del `for`.

**✅ Etapa 2 cerrada (2026-11-26).**

#### Etapa 3: Implementación

- **Código** 🟨 (2026-11-26): validación, `index = self._hash(...)`, `while current is not None` con actualización y `return`, y la inserción al inicio después del ciclo. La lógica es correcta.
  - **Variante elegante:** en lugar de dos líneas (`new_node.next = ...` y luego `buckets[index] = new_node`), pasé `next=self.buckets[index]` **directamente al constructor** del `HashNode`. Así el enlace queda hecho al crear el nodo, antes de reasignar la cabeza.
- **Orden de la inserción al inicio:** si primero se hiciera `buckets[index] = new_node`, se sobrescribiría la referencia al primer nodo y **se perdería toda la cadena**. Además, `new_node.next` terminaría apuntando a sí mismo y se formaría un ciclo infinito. Por eso primero se engancha `next` a la cabeza actual y después se actualiza la cabeza.
- **Errores encontrados y cómo los resolví:**
  - **`IndentationError` (línea 78):** `if not isinstance(record, FeatureVector):` tiene **7 espacios** en lugar de 8. Como `src/core/__init__.py` importa **ambos** módulos, este error en `vector_hash.py` también impide cargar `feature_tree.py`, y la suite completa falla, incluidas las 7 pruebas del BST. *Cómo lo resolví:* dejé la línea con 8 espacios.
  - *Lección (pruebas de regresión):* los módulos se importan entre sí, así que un error de sintaxis en un archivo puede detener la carga de otros que funcionaban bien. Ejecutar **toda** la suite después de cada cambio detecta al instante si una modificación rompió importaciones o contratos en otra parte, en vez de acumular errores silenciosos para el final.
- **Pruebas oficiales que pasan con `put()`:** `test_put_and_search_o1`, `test_edge_case_update_existing_key_does_not_duplicate` y `test_edge_case_invalid_capacity_and_empty_key` (las tres también usan `search()`).

**✅ Etapa 3 cerrada (2026-11-26).**

#### Etapa 4: Complejidad y verificación

Ver el análisis conjunto de `put`, `search` y `delete` en la sección 1.8, Etapa 4: O(1 + α) en promedio, O(n) en el peor caso y O(1) de espacio auxiliar. **✅ `put()` completo (2026-11-26).**

---

### 1.7 `FeatureHashTable.search(feature_id)` ✅

> **Nota (2026-11-26):** al ejecutar la suite después de corregir `put()`, el agente encontró que `search()` ya tenía código en `vector_hash.py`, aunque este método no se había trabajado en las etapas de esta bitácora. **Origen del código (declarado por mí, 2026-11-26):** lo generaron el **autocompletado de VS Code** y **Gemini** mientras revisaba el archivo. El código es correcto: valida el tipo, calcula `index = self._hash(feature_id)`, recorre la cadena con `while current is not None`, devuelve `current.value` si la clave coincide y `None` al terminar el ciclo. Hace pasar 3 pruebas oficiales.
>
> **Big-O:** ver el análisis conjunto en la sección 1.8, Etapa 4.
>
> **Observación:** el `isinstance(feature_id, str)` de `search()` repite una validación que `_hash()` ya hace, y con la misma excepción (`TypeError`). No es un error, pero es redundante. En `put()` se decidió delegar esa validación a `_hash`.

### 1.8 `FeatureHashTable.delete(feature_id)` ✅

**Archivo:** `src/core/vector_hash.py`

#### Etapa 1: Algoritmo

Ejemplo: `buckets[2] → vec_a → vec_b → vec_c → None`.

- **Borrar un nodo del medio (`vec_b`):** cambiar el `.next` del nodo **anterior** (`vec_a`) para que apunte al siguiente del que se borra: `vec_a.next = current.next`, es decir, a `vec_c`. Así `vec_b` queda saltado y desenganchado de la cadena.
- **Borrar la cabeza (`vec_a`):** no hay nodo anterior, así que se cambia la entrada del arreglo: `self.buckets[2] = current.next`, es decir, `vec_b`. La cadena empieza ahora en `vec_b → vec_c`.
- **La referencia que falta:** la lista es **simplemente enlazada** (solo `.next`, sin `.prev`), así que no se puede volver atrás. Hay que guardar una variable extra `prev`, que empieza en `None`. Antes de avanzar con `current = current.next`, se actualiza `prev = current`. Así, cuando `current` llega a `vec_b`, `prev` ya tiene a `vec_a`.
- **Resultados y `_size`:**
  - Si la clave se encuentra y se desengancha (cabeza o medio): `_size -= 1` y `return True`.
  - Si `current` llega a `None` sin encontrarla, o el bucket estaba vacío: `return False` sin tocar `_size`.

**✅ Etapa 1 cerrada (2026-11-26).**

#### Etapa 2: Objetos y estructuras de control

- **Validación delegada a `_hash`:** `feature_id` se pasa directamente a `self._hash(feature_id)` en la primera línea, sin leer ningún atributo antes. `_hash` ya lanza `TypeError` si no es `str` y `ValueError` si está vacío o solo tiene espacios. Es la misma decisión que en `put()` y evita duplicar código.
- **Ciclo `while current is not None`**, el mismo que en `put()` y `search()`. Si el bucket está vacío, no se entra al ciclo y se llega directo al `return False`.
- **Cabeza o medio: `if prev is None`.** `prev` empieza en `None`, así que si la clave aparece en la primera vuelta se está en la cabeza → `self.buckets[index] = current.next`. Si no, es un nodo del medio o del final → `prev.next = current.next`.
- **Orden al avanzar: primero `prev = current` y después `current = current.next`.** Al revés, se perdería la referencia al nodo actual y ambas variables quedarían apuntando al mismo nodo siguiente, sin rastro del anterior.

**✅ Etapa 2 cerrada (2026-11-26).**

#### Etapa 3: Implementación

- **Predicción para `test_edge_case_forced_collisions_chaining`** (`capacity = 1`, inserción en orden alpha → zeta): como `put()` inserta al inicio y se comporta como una **pila (LIFO)**, la cadena queda en orden inverso: `buckets[0] → vec_zeta → vec_epsilon → vec_delta → vec_gamma → vec_beta → vec_alpha → None`. Al borrar `vec_delta`, `prev` es `vec_epsilon` (no `None`), así que se ejecuta la rama del **medio**: `prev.next = current.next` enlaza `vec_epsilon` con `vec_gamma`.
- **Primer intento (2026-11-26):** al ejecutar la suite, `delete()` seguía con su `raise NotImplementedError` en el archivo guardado. El código no llegó al disco: no se guardó, o se escribió en otro lugar.
- **Código** ✅ (2026-11-26): `index = self._hash(feature_id)`; `prev = None` y `current = self.buckets[index]`; `while current is not None`. Si la clave coincide: `if prev is None` → `self.buckets[index] = current.next`, si no → `prev.next = current.next`; luego `self._size -= 1` y `return True`. Si no coincide: `prev = current` y `current = current.next`. Después del ciclo, `return False`.
- **Pruebas oficiales:** `test_delete_existing_and_missing` y `test_edge_case_forced_collisions_chaining`: ok. **Suite del Hito 1: 13 de 13 ✅.**
- **Verificación temporal adicional** (las pruebas oficiales solo borran nodos del medio): 10 de 10 casos pasan.

| Caso | Resultado |
|---|---|
| Cadena inicial en orden LIFO `[d, c, b, a]` | ✅ |
| Borrar la **cabeza** (`d`): `True`, cadena `[c, b, a]`, `_size == 3` | ✅ |
| Borrar la **cola** (`a`): `True`, cadena `[c, b]`, `_size == 2` | ✅ |
| Clave inexistente: `False`, sin tocar `_size` | ✅ |
| Borrar todo: bucket en `None`, `_size == 0` | ✅ |
| Borrar en un bucket vacío: `False` | ✅ |
| `delete("   ")` → `ValueError`; `delete(42)` → `TypeError` (delegado a `_hash`) | ✅ |

**✅ Etapa 3 cerrada (2026-11-26).**

#### Etapa 4: Complejidad y verificación (análisis conjunto de `put`, `search` y `delete`)

*n* = registros · *capacity* = número de buckets · **α = n / capacity** (factor de carga: nodos promedio por bucket).

| Caso | Tiempo | Justificación |
|---|---|---|
| Promedio (dispersión uniforme) | O(1 + α) → **O(1)** si α ≤ 1 | `_hash` es O(1) (clave acotada) y se recorren en promedio α nodos de la cadena. Con α acotado, la cadena promedio tiene a lo sumo 1 nodo |
| Peor caso (todas las claves en un bucket) | **O(n)** | Como en la prueba con `capacity = 1` o con un hash mal distribuido: una sola cadena de n nodos (α = n) que hay que recorrer completa |

- **Espacio auxiliar por operación:** O(1). Recorren la cadena de forma iterativa con referencias fijas (`current`, `prev`). El `HashNode` que crea `put` pasa a formar parte de la estructura, no es memoria auxiliar.
- **Espacio total de la tabla:** O(capacity + n): el arreglo `self.buckets` de tamaño fijo más los n `HashNode` de las cadenas.
- **Comparación con el BST:**
  - Para la **búsqueda exacta por `feature_id`**, la tabla hash es más rápida: O(1) promedio frente a O(log n), porque `_hash` salta directo al bucket sin comparar niveles.
  - **No sirve para `range_query` por `drift_score`:** el `%` dispersa los datos de forma pseudoaleatoria y destruye el orden y la cercanía entre claves. Buscar un rango obligaría a revisar todos los buckets, O(n + capacity). El BST mantiene el orden y poda ramas en O(log n + k).
  - Por eso el proyecto usa **las dos estructuras**: cada una para el tipo de consulta en que es mejor.
- **Limitación de esta implementación (observación del agente):** la tabla **no redimensiona**; `capacity` es fija desde el constructor. Si n crece mucho más que `capacity`, α crece sin límite y el promedio O(1 + α) se acerca a O(n / capacity). Las tablas hash de producción duplican `capacity` y redistribuyen los nodos cuando α supera un umbral (≈ 0.75), para mantener α acotado.

**✅ Etapa 4 cerrada para `put`, `search` y `delete` (2026-11-26).**

---

### Informe Big-O en el docstring de `vector_hash.py` ✅

- **Contenido** (2026-11-26): notación (n, m = capacity, α = n / m, L); tiempo promedio, peor caso y espacio auxiliar de `_hash`, `put`, `search` y `delete`; espacio total O(m + n); y una nota sobre la degradación sin redimensionamiento y la falta de soporte para rangos.
- **Verificación:** un solo docstring al inicio del archivo, antes de `from __future__`. `__doc__` muestra el informe (49 líneas) y no queda ningún `TODO`. Escrito correctamente al primer intento, aplicando la lección del docstring de `feature_tree.py`.

---

### 1.9 Informe Big-O del Hito 1 (resumen para los docstrings)

| Estructura | Operación | Tiempo (promedio) | Tiempo (peor caso) | Espacio |
|---|---|---|---|---|
| `DriftIndexBST` | `insert` | O(log n + m) | O(n + m) | O(1) auxiliar (iterativo) |
| `DriftIndexBST` | `search` | O(log n + m) | O(n + m) | O(m) por la copia de `records` |
| `DriftIndexBST` | `range_query` | O(log n + k) | O(n) | O(h + k): O(log n + k) promedio, O(n) peor caso |
| `DriftIndexBST` | `inorder_traversal` | O(n) | O(n) | O(n) de salida + O(h) de pila (O(log n) promedio, O(n) peor caso) |
| `FeatureHashTable` | `_hash` | O(L) ≈ O(1) | O(L) ≈ O(1) | O(1) |
| `FeatureHashTable` | `put` | O(1 + α) → O(1) | O(n) | O(1) auxiliar |
| `FeatureHashTable` | `search` | O(1 + α) → O(1) | O(n) | O(1) auxiliar |
| `FeatureHashTable` | `delete` | O(1 + α) → O(1) | O(n) | O(1) auxiliar |

---

## Hito 2: Pipeline JSON/CSV, streaming y excepciones (`src/io/`)

*(Se abre cuando se cierre el Hito 1.)*

## Hito 3: Dashboard GUI y eventos (`src/ui/`)

*(Se abre cuando se cierre el Hito 2.)*

## Hito 4: Persistencia SQLite y orquestación (`src/database/`, `main.py`)

*(Se abre cuando se cierre el Hito 3.)*

---

## Registro de interacciones con el agente de IA

**Herramientas utilizadas:**
- **Claude Code** (extensión de VS Code), configurado en modo tutor por `CLAUDE.md`, `AGENTS.md` y `promt_ayuda.md`. Las interacciones están registradas en la tabla de abajo.
- **Autocompletado de VS Code**, mientras escribía el código.
- **Qwen y Gemini** (otros LLM), consultados para lo que no sabía resolver, y para redactar las lecciones aprendidas y la respuesta de repaso. Esas conversaciones ocurrieron fuera de Claude Code y no están en esta tabla; varias respuestas que entregué como "texto pegado" pueden provenir de ellas.
**Regla de uso:** el agente no escribe código en `src/`, `config/` ni `main.py`. Explica conceptos, revisa mis respuestas, ejecuta las pruebas y registra mi razonamiento en esta bitácora. Todo el código lo escribo yo.

| # | Fecha | Lo que pedí | Lo que hizo el agente | Lo que hice yo |
|---|---|---|---|---|
| 1 | 2026-11-19 | Entender el objetivo, los pasos y la estrategia del proyecto | Leyó el repositorio, ejecutó las pruebas del Hito 1 (13 pruebas, 11 con error) y explicó los 4 hitos y el orden de trabajo | Leí el plan y decidí empezar por `DriftIndexBST.insert()` |
| 2 | 2026-11-19 | Crear una bitácora para documentar el proceso | Creó este archivo con la plantilla de 4 etapas por método | — |
| 3 | 2026-11-25 | Revisar mis respuestas de la Etapa 1 de `insert()` | Confirmó la respuesta 1 (validaciones). Señaló que en la 2 y la 3 pegué código en lugar de explicar, y explicó la propiedad del BST con un ejemplo numérico | Respondí la pregunta 1; quedaron pendientes la 2 y la 3 |
| 4 | 2026-11-25 | Ajustar el trabajo a la indicación del docente (solo Hito 1 y documentar el uso del agente) | Agregó el alcance y esta sección de registro | — |
| 5 | 2026-11-25 | Revisar mi respuesta sobre el caso "árbol vacío" | Confirmó `drift_score`, `left`/`right`, `self.root` y `_size`. Corrigió `records`: debe guardar el objeto `FeatureVector`, no el texto `"vec_001"`, según la anotación `list[FeatureVector]` | Entregué la respuesta como texto pegado; quedó pendiente confirmar el punto de `records` con mis palabras |
| 6 | 2026-11-25 | Revisar mi razonamiento sobre cómo bajar por el árbol (0.30 frente a la raíz 0.42) | Confirmó las tres respuestas y las registró como pasos del algoritmo | Expliqué con mis palabras la comparación menor/mayor, el enganche en un hueco `None` y la repetición nivel por nivel |
| 7 | 2026-11-25 | Revisar los casos de `drift_score` repetido (ID nuevo e ID existente) | Confirmó ambos casos, los relacionó con la prueba `test_edge_case_duplicate_drift_scores_preserved` y cerró la Etapa 1 de `insert()` | Entregué la respuesta como texto pegado: reutilizar el nodo, `append` o reemplazo según el `feature_id`, y cuándo cambia `_size` |
| 8 | 2026-11-25 | Revisar mis decisiones de la Etapa 2 (ciclo o recursión, `if/elif/else`, `enumerate`) | Confirmó las tres decisiones y cerró la Etapa 2 de `insert()` | Elegí `while` iterativo, `if/elif/else` y `enumerate`, y justifiqué cada uno. Me apoyé en una IA para validar la lógica de estas decisiones |
| 9 | 2026-11-25 | Revisar el bloque de validaciones de `insert()` | Leyó el archivo (sin modificarlo) y confirmó que el bloque es correcto y está en el orden correcto | Escribí en `feature_tree.py` las dos validaciones (`TypeError` y `ValueError`) |
| 10 | 2026-11-25 | Revisar el bloque del árbol vacío | Confirmó que la lógica es correcta. Intentó importar el módulo, encontró un `IndentationError` y explicó la causa sin corregirla | Escribí el bloque del árbol vacío; me falta corregir la indentación |
| 11 | 2026-11-25 | Confirmar la corrección de la indentación y explicar para qué sirve el `return` | Volvió a importar el módulo: el `IndentationError` sigue, porque la línea 60 en disco aún está en la columna 0 (probablemente el archivo no se guardó). Confirmó mi explicación del `return` | Expliqué qué pasaría sin el `return`; me falta guardar la corrección |
| 12 | 2026-11-25 | Confirmar la corrección después de guardar | Verificó que la línea 60 tiene 8 espacios (no tabulaciones) y que el módulo se importa sin errores. Cerró el bloque 2 | Guardé el archivo con la indentación corregida |
| 13 | 2026-11-25 | Revisar el bloque 3 (recorrido con `while`) | Confirmó la lógica y mis dos explicaciones (el ciclo infinito con `pass` y el valor del `return`). Al importar el módulo encontró un `IndentationError`: las líneas 65-66 tienen 9 espacios | Escribí el bloque 3 y respondí las dos preguntas pendientes; me falta corregir la indentación |
| 14 | 2026-11-25 | Confirmar la indentación del bloque 3 y revisar mi diseño del bloque 4 | Verificó que el módulo se importa sin errores y cerró el bloque 3. Confirmó el diseño del bloque 4 | Corregí la indentación. Entregué el diseño del bloque 4 como texto pegado: la condición del `for`, el reemplazo en `records[i]` y el `return` |
| 15 | 2026-11-25 | Revisar el bloque 4 | Confirmó que el `for` con `enumerate` y el `append` son correctos. Al importar el módulo encontró un `SyntaxError` por un `else` duplicado y explicó la causa sin corregirla | Escribí el bloque 4 y expliqué por qué el `append` va fuera del `for`; me falta eliminar el `else` anterior |
| 16 | 2026-11-25 | Confirmar la corrección del bloque 4 y verificar `insert()` | Importó el módulo sin errores y ejecutó un script temporal con 9 casos (fuera del repositorio, sin modificar mi código): 9 de 9 pasan. Cerró la Etapa 3 | Borré el `else` duplicado y el `pass` |
| 17 | 2026-11-25 | Revisar mi análisis Big-O de `insert()` | Confirmó las cinco respuestas, las registró en la Etapa 4 y en la tabla resumen del Hito 1, y cerró `insert()`. Abrió `search()` | Entregué el análisis como texto pegado con formato de fórmulas: O(h), h ≈ log n, degeneración a O(n), O(m) del `for`, y espacio O(1) frente a O(h) con recursión |
| 18 | 2026-11-25 | Revisar mi algoritmo de `search()` (Etapa 1) | Confirmó las cinco respuestas y cerró la Etapa 1 | Me parecieron preguntas difíciles; entregué la respuesta como texto pegado: validación del rango, recorrido sin modificar el árbol, devolver una copia de `records`, `[]` al llegar a `None`, y que el árbol vacío ya queda cubierto |
| 19 | 2026-11-25 | Revisar mis estructuras de control de `search()` (Etapa 2) | Confirmó las tres decisiones y cerró la Etapa 2 | Elegí y justifiqué con mis palabras `while current is not None`, el `return []` después del ciclo y que solo la rama `else` tenga `return` |
| 20 | 2026-11-25 | Revisar `search()` y preguntar cuánto falta según las indicaciones del docente | Confirmó la lógica y mi predicción sobre 0.55. Al intentar la prueba oficial encontró un `IndentationError`: la firma y el docstring quedaron duplicados. Hizo el inventario de lo que falta del Hito 1 | Escribí `search()` completo; me falta quitar la firma y el docstring duplicados |
| 21 | 2026-11-25 | Confirmar la corrección de `search()` | Ejecutó 2 pruebas oficiales: 2 de 2 ok. Cerró la Etapa 3 | Borré la firma y el docstring duplicados |
| 22 | 2026-11-25 | Revisar mi análisis Big-O de `search()` | Confirmó el análisis, lo registró en la Etapa 4 y en la tabla resumen, y cerró `search()`. Abrió `inorder_traversal()` | Analicé con mis palabras el descenso O(h), el costo O(m) de la copia y por qué vale la pena (encapsulamiento) |
| 23 | 2026-11-25 | Revisar mi algoritmo de `inorder_traversal()` (Etapa 1) | Confirmó las cuatro respuestas y cerró la Etapa 1 | Ordené el ejemplo numérico, deduje la regla izquierdo → nodo → derecho, elegí la recursión con caso base `None` y propuse `.extend(node.records)` |
| 24 | 2026-11-25 | Revisar mis decisiones de la Etapa 2 de `inorder_traversal()` | Confirmó el método auxiliar, la opción (A) y la justificación de la recursión, y cerró la Etapa 2. Señaló que en mi respuesta quedó incompleta la complejidad de la opción (B) | Elegí con mis palabras la opción (A) con `_inorder_helper`. Entregué las justificaciones como texto pegado |
| 25 | 2026-11-25 | Revisar `inorder_traversal()` y saber qué porcentaje llevo del proyecto | Ejecutó la prueba del método (ok) y la suite completa del Hito 1 (7 de 13 ok). Encontró que `range_query()` ya tenía código no trabajado en la bitácora y que su prueba principal falla por el orden. Calculó el avance | Escribí `inorder_traversal()` y su auxiliar. Respondí que poner el `extend` antes de la llamada izquierda produce un recorrido en preorden |
| 26 | 2026-11-25 | Diagnosticar por qué falla `range_query()` | Hizo preguntas comparando `_range_query_helper` con mi `_inorder_helper`, sin corregir el código. Confirmó mi diagnóstico | Identifiqué que el `extend` está antes de la recursión izquierda (preorden) y propuse moverlo entre las dos recursiones. Falta documentar el origen del código |
| 27 | 2026-11-25 | Confirmar la corrección de `range_query()` y documentar el origen del código | Verificó que el cuerpo del auxiliar quedó en orden. Al ejecutar la suite encontró un `IndentationError` (la línea `def _range_query_helper(` quedó en la columna 0) y lo explicó sin corregirlo. Registró el origen del código | Moví el bloque `if min_drift` y guardé. Declaré las fuentes del código: la guía de Claude Code, el autocompletado de VS Code, Qwen y Gemini |
| 28 | 2026-11-25 | Confirmar la corrección de indentación y ejecutar la suite | Ejecutó la suite del Hito 1: 8 de 13 ok, con las 7 del BST aprobadas. Los 5 errores restantes corresponden a la tabla hash, aún sin implementar | Devolví los 4 espacios a `def _range_query_helper(` y guardé |
| 29 | 2026-11-26 | Revisar mi análisis Big-O de `inorder_traversal()` | Confirmó el análisis y lo registró en la Etapa 4 y en la tabla resumen. Agregó como nota el límite de recursión de Python. Cerró `inorder_traversal()` y abrió la documentación de `range_query()` | Analicé con mis palabras el tiempo O(n), el espacio O(n) + O(h) y que la opción (B) se degrada a O(n²) |
| 30 | 2026-11-26 | Documentar el algoritmo de `range_query()` (Etapa 1) y entender si tengo que hacer una búsqueda binaria | Confirmó la simulación, la poda y la justificación con la propiedad del BST. Explicó la relación con la búsqueda binaria. Cerró la Etapa 1 | Entregué como texto pegado la simulación del rango [35, 75], los nodos podados y por qué es seguro podar |
| 31 | 2026-11-26 | Revisar por qué `range_query()` usa tres `if` independientes (Etapa 2) | Confirmó las tres respuestas y cerró las Etapas 2 y 3 | Expliqué con mis palabras que en el nodo 50 se cumplen las tres reglas, que con `if/elif/else` el resultado sería solo `[40]`, y cuándo conviene cada estructura |
| 32 | 2026-11-26 | Revisar mi análisis Big-O de `range_query()` | Confirmó el análisis, lo registró en la Etapa 4 y en la tabla resumen, y cerró `range_query()`: los 4 métodos del BST quedan completos y documentados | Analicé con mis palabras qué es k, de dónde salen O(log n + k) y O(n), y el espacio O(h + k) |
| 33 | 2026-11-26 | Revisar el informe Big-O del docstring de `feature_tree.py` | Confirmó que el contenido es correcto. Al ejecutar la suite encontró un `SyntaxError`: hay dos docstrings y el `from __future__` dejó de ser la primera instrucción. Lo explicó sin corregirlo | Escribí el informe Big-O en el módulo; me falta eliminar el docstring original con el `TODO`. Anticipé que `while current is not None` se usará para recorrer la cadena de un bucket en la tabla hash |
| 34 | 2026-11-26 | Confirmar la corrección del docstring | Ejecutó la suite: 8 de 13 ok. Verificó con `__doc__` que el módulo quedó **sin** docstring, porque el `import` se movió arriba y los dos docstrings siguen ahí, con el `TODO` incluido. Lo explicó sin corregirlo | Moví el `from __future__` a la línea 1 en lugar de borrar el docstring original |
| 35 | 2026-11-26 | Confirmar la corrección final del docstring | Verificó que el docstring del módulo es el informe, que no queda ningún `TODO` y que las 7 pruebas del BST pasan. Declaró `feature_tree.py` terminado | Borré el docstring original y dejé el `from __future__` debajo de mi informe |
| 36 | 2026-11-26 | Empezar `vector_hash.py` | Leyó el archivo y sus pruebas, registró en la bitácora el contexto de la estructura y abrió la Etapa 1 de `_hash()` | — |
| 37 | 2026-11-26 | Revisar mi algoritmo de `_hash()` (Etapa 1) y saber qué porcentaje llevo | Confirmó las cinco respuestas, recomendó `TypeError` para claves que no sean texto y cerró la Etapa 1. Calculó el avance: 5 de 10 entregables del Hito 1 | Entregué como texto pegado: la validación, `ord()`, el hash polinomial con 31, el módulo y el determinismo |
| 38 | 2026-11-26 | Revisar mis decisiones de la Etapa 2 de `_hash()` | Confirmó las cuatro respuestas y cerró la Etapa 2 | Entregué como texto pegado: el orden de las validaciones, el `for`, `h = 0` y el `%` en cada vuelta |
| 39 | 2026-11-26 | Revisar `_hash()` y mi predicción con `capacity = 1` | Ejecutó una verificación temporal con 9 casos (rango, determinismo entre ejecuciones, anagramas, `capacity = 1` y excepciones): 9 de 9 pasan. Mostró que hay una colisión natural en el bucket 5. Cerró la Etapa 3 | Escribí `_hash()` al primer intento, sin errores, y expliqué por qué `capacity = 1` fuerza las colisiones |
| 40 | 2026-11-26 | Revisar mi análisis Big-O de `_hash()` | Confirmó el análisis, lo registró en la Etapa 4 y en la tabla resumen, y cerró `_hash()`. Abrió `put()` | Analicé con mis palabras O(L), por qué equivale a O(1) respecto a n, y el espacio O(1) gracias al `%` en cada vuelta |
| 41 | 2026-11-26 | Revisar mi algoritmo de `put()` (Etapa 1) | Confirmó las cuatro respuestas, destacó que la inserción al inicio cubre también el bucket vacío y cerró la Etapa 1 | Expliqué con mis palabras la validación y la delegación a `_hash`. Entregué como texto pegado los casos de bucket vacío, clave existente y colisión, y la comparación entre insertar al inicio o al final |
| 42 | 2026-11-26 | Revisar mis decisiones de la Etapa 2 de `put()` | Confirmó las cuatro respuestas y cerró la Etapa 2 | Entregué como texto pegado: `while current is not None`, la inserción al inicio después del ciclo, el `return` para evitar duplicados y el orden validar → `_hash` |
| 43 | 2026-11-26 | Revisar `put()`, explicar el orden de la inserción al inicio y saber qué porcentaje llevo | Confirmó la lógica y mi explicación. Encontró un `IndentationError` en la línea 78 (7 espacios) que además rompe las pruebas del BST, porque `src/core/__init__.py` importa ambos módulos. Lo explicó sin corregirlo y recalculó el avance | Escribí `put()`, pasando `next=` directamente al constructor, y expliqué por qué el orden importa. Me falta corregir la indentación |
| 44 | 2026-11-26 | Confirmar la corrección de indentación de `put()` | Ejecutó la suite: 11 de 13 ok. Encontró que `search()` de la tabla hash ya tenía código correcto no trabajado en la bitácora y pidió documentar su origen. Las 2 pruebas restantes necesitan `delete()` | Corregí la línea 78 a 8 espacios. Entregué como texto pegado la explicación sobre las pruebas de regresión |
| 45 | 2026-11-26 | Revisar mi algoritmo de `delete()` (Etapa 1) | Confirmó las cuatro respuestas y cerró la Etapa 1 | Expliqué con mis palabras cómo desenganchar un nodo del medio y la cabeza, por qué hace falta `prev` y qué devolver en cada caso |
| 46 | 2026-11-26 | Revisar mis decisiones de la Etapa 2 de `delete()` | Confirmó las cuatro respuestas y cerró la Etapa 2 | Entregué como texto pegado: la validación delegada a `_hash`, el `while`, la condición `prev is None` y el orden `prev` → `current` |
| 47 | 2026-11-26 | Ejecutar la suite con `delete()` y revisar mi predicción | Confirmó la predicción (cadena en orden LIFO y rama del medio). La suite sigue en 11 de 13, porque en el archivo guardado `delete()` todavía tiene el `raise NotImplementedError` | Predije el orden de la cadena y la rama que se ejecuta. El código de `delete()` no quedó guardado |
| 48 | 2026-11-26 | Confirmar `delete()` después de guardar | Ejecutó la suite completa: **13 de 13 ok**. Verificó con un script temporal los casos que las pruebas no cubren (cabeza, cola, bucket vacío, inexistente): 10 de 10. Cerró la Etapa 3 | Guardé `delete()` dentro del método correcto |
| 49 | 2026-11-26 | Revisar mi análisis Big-O de la tabla hash | Confirmó el análisis y lo registró como Etapa 4 conjunta y en la tabla resumen. Agregó una observación: la tabla no redimensiona, así que α puede crecer sin límite. Cerró `put()` y `delete()` | Entregué como texto pegado con formato de fórmulas: O(1 + α), el peor caso O(n), la comparación con el BST y el espacio O(capacity + n) |
| 50 | 2026-11-26 | Revisar el docstring de `vector_hash.py`, documentar el origen de `search()` y saber cuánto falta | Verificó 13 de 13 pruebas, `__doc__` en ambos módulos y 0 `TODO` en `src/core/`. Registró el origen de `search()`. Declaró el código y la documentación técnica del Hito 1 completos | Escribí el docstring Big-O de `vector_hash.py` al primer intento. Declaré que `search()` lo generaron el autocompletado de VS Code y Gemini |
| 51 | 2026-11-26 | Incorporar las lecciones aprendidas, responder la pregunta de repaso y preparar un commit para un repositorio nuevo en mi GitHub | Confirmó que la respuesta de repaso es correcta. Incorporó las lecciones y la respuesta con nota de autoría, y creó un `.gitignore` para `__pycache__`. Antes de hacer el commit detectó tres cosas por resolver: no hay identidad de git configurada, `origin` apunta al repositorio del docente y no está instalada la CLI de GitHub (`gh`) | Entregué como texto pegado (generado con otro LLM) las lecciones aprendidas y la respuesta de repaso. Pedí preparar el commit |

---

## Lecciones aprendidas

*Redactadas con apoyo de otro LLM (Gemini o Qwen) a partir del contenido de esta bitácora, y revisadas por mí antes de incorporarlas (2026-11-26).*

1. **El sistema necesita dos estructuras complementarias (BST + tabla hash).** Ninguna estructura de datos lo resuelve todo por sí sola. La tabla hash recupera un registro puntual por `feature_id` en O(1) promedio gracias a la función de dispersión, pero al transformar las claves con módulo (`%`) destruye cualquier noción de orden. Para las consultas por intervalo (`range_query` sobre `drift_score`) se necesita el BST, que mantiene los datos ordenados y permite podar ramas enteras en O(log n + k).
2. **El control de flujo depende de si los caminos se excluyen.** Al comparar `search()` con `_range_query_helper()` entendí que `if / elif / else` se usa cuando los caminos son mutuamente excluyentes (en `search` solo se toma una dirección por nivel), mientras que en `range_query` hacen falta tres `if` independientes, porque en un mismo nodo pueden cumplirse las tres acciones a la vez. El **orden** de esas llamadas define si el recorrido sale ordenado (en orden) o no (preorden).
3. **El orden importa al manipular referencias en listas enlazadas.** En `put()`, enlazar `new_node.next = self.buckets[index]` antes de actualizar la cabeza evita perder la cadena existente. En `delete()`, mantener dos referencias (`prev` y `current`) y actualizar `prev = current` antes de `current = current.next` permite desenganchar nodos intermedios sin romper la lista.
4. **Pruebas de regresión y disciplina al editar.** Un error mínimo de indentación, o un bloque duplicado al reemplazar un `TODO`, detiene las importaciones y hace fallar pruebas de módulos que ni siquiera se tocaron. Ejecutar **toda** la suite después de cada cambio, y no solo la prueba del método actual, evita errores silenciosos. Además, que las pruebas pasen garantiza que el código funciona, pero documentar la complejidad Big-O y los casos borde es igual de importante para defender el diseño.

## Pregunta de repaso para la defensa

- **Buscar `"vec_gamma"`:** tabla hash, `FeatureHashTable.search("vec_gamma")`. O(1 + α) en promedio, que se simplifica a O(1) con α ≤ 1. Es una búsqueda por clave exacta: `_hash` calcula directamente el índice del bucket.
- **Todos los vectores con drift entre 0.6 y 0.9:** BST, `DriftIndexBST.range_query(0.6, 0.9)`. O(log n + k) en promedio, donde k es la cantidad de vectores del rango. El BST mantiene los puntajes ordenados y poda las ramas menores a 0.6 y mayores a 0.9. En la tabla hash habría que revisar todos los buckets en O(n), porque el hash destruye el orden numérico.
- *Respuesta redactada con apoyo de otro LLM y confirmada como correcta por el agente.*

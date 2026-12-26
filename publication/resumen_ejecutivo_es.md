# Resumen Ejecutivo (Español) — `WP-2026-FCC-01` (v1.1.0, Post-R3)

**Título:** *Do FCC Stencils Help? A Controlled Ablation of $O_h$-Equivariant 3D Neural Surrogates*  
**Autor:** José Luis Costumero Burgos (ORCID `0009-0009-6913-6954`)  
**Licencia:** CC-BY-4.0 (manuscrito) / MIT (código) / CC0-1.0 (datos)

---

## Conclusión Definitiva (tras el control decisivo `Cubic-Sym6` de R3)

La respuesta controlada a *"¿Ayudan los estenciles FCC en sustitutos neuronales 3D?"* es **NO** — y el experimento de control ha descubierto **una lección arquitectónica más útil y limpia**:

1. **En *Denoising 3D* (`~4.000` nodos, 5 semillas, descriptores estrictos `[h, lap_s]`):**  
   La aparente ganancia del `−35 %` de FCC era un **artefacto espurio de interpolación trilineal** (ruido añadido antes de muestrear). Al añadir ruido *después* del muestreo y usar la misma arquitectura `[h, lap_s]`, **`BCC-Sym8` (`0.1356`) y `Cubic-Sym6` (`0.1452`) superan a `FCC-Sym12` (`0.1553`)**.
2. **En *Ondas 3D* en malla gruesa (`Medium ~1.350` nodos, 15 semillas pareadas):**  
   Al añadir el control decisivo **`Cubic-Sym6` (1 sola capa, mismo ancho `C=43` y exactamente `11.397` parámetros que `FCC-Sym12`)**, se demuestra que la ventaja anterior frente a `Cubic-Sym27` (`10/15` divergencias, `p = 0.00006`) y `FCC-Sym18` (`2/15` divergencias, `p = 0.00043`) **no provenía de la geometría FCC, sino de usar una sola capa (`S=1`) con mayor anchura oculta y menor carga CFL**:
   - **`Cubic-Sym6`:** `20p = 0.0595`, `50p = 0.2042`, `0/15` divergencias (es el único modelo cuya mediana a 50 pasos bate al FDTD clásico `0.2433`).
   - **`FCC-Sym12`:** `20p = 0.0686`, `50p = 0.3086` (peor que FDTD en `8/15` semillas, `5/15 > 0.5`), `0/15` divergencias. Empate estadístico con `Cubic-Sym6` (`p = 0.359` a 20p, `p = 0.303` a 50p).
3. **En *Ondas 3D* en malla fina (`Large ~4.000` nodos, 5 semillas):**  
   **`Cubic-Sym6` (`0.0227` a 20p, `0.0680` a 50p)** duplica o triplica la precisión de `FCC-Sym12` (`0.0401` / `0.2022`), `FCC-Sym18` (`0.0447` / `0.1894`), `Cubic-Sym27` (`0.0435` / `0.2078`) y supera al FDTD clásico (`0.1055` a 50p).
4. **Explicación física (auditoría CFL):**  
   Bajo la misma inicialización de acoplamientos `k_s`, la carga espectral de Gershgorin ($\sum d_s k_s$, límite estable $\le 2.0$) queda holgada en `Cubic-Sym6` (`0.70`), intermedia en `FCC-Sym12` (`1.44`) y peligrosa en los modelos multicapa `Cubic-Sym27` (`1.64`, `10/15` div) y `FCC-Sym18` (`1.72`, `2/15` div).

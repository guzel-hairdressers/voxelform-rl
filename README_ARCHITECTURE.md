# VoxelForm-RL · Density, daylight, and the urban block

> **Interactive Browser Demo:** Generate massings locally in WebAssembly on six urban blocks at [**guzel-hairdressers.github.io/voxelform-rl**](https://guzel-hairdressers.github.io/voxelform-rl/).

![Paris rollout showing changes to the building and cores, direct-sun exposure, and distance to a circulation core](docs/media/episode-rollout.gif)

*Paris, one edit sequence. Left shows the mass and reserved cores. Center shows sampled direct sun. Right shows walking distance to the closest core.*

## How the form is carved

![Three stages of form-making, from extruding the parcel to carving a court and refining the perimeter](docs/media/form-carving-sequence.gif)

The sequence shows three moments in a massing study. An initial extrusion establishes the envelope, a carve opens a court, and successive edits refine the perimeter towards the target floor area ratio (FAR).

## Voxel to 3D model

| Tokyo · Shinjuku (`xl_tokyo_0185`, XL) | Hong Kong · Central (`l_hk_0228`, L) |
| --- | --- |
| ![Tokyo Shinjuku voxel massing and procedural 3D architectural model](docs/media/tokyo-3d-plate.jpg) | ![Hong Kong Central voxel massing and procedural 3D architectural model](docs/media/hong-kong-3d-plate.jpg) |

Procedural 3D models assembled directly from VoxelForm-RL occupancy, reserved vertical cores, and surrounding OpenStreetMap context.

## Generated massing atlas

![Animated 16-site atlas cycling through white voxel massing, direct sun, and geodesic core distance](docs/media/atlas-4x4-visualizations.gif)

*Sixteen parcels across five size tiers in Barcelona, Hong Kong, New York, Paris, Singapore, and Tokyo. Each view cycles through white voxel massing with yellow cores, direct sun with white cores, and geodesic distance to the nearest core.*

## Architectural precedents & acknowledgements

- **Daylight as Form.** Daniel Koehler’s lab-eds catalogue reads courts, stepped sections, and other light-shaping devices across precedents in the dense city. It provides a typological reference for the Barcelona court and the Singapore terraces. [View the Daylight as Form gallery](https://lab-eds.org/work/daylight-as-form)
- **Maison Partino.** Rasa Navasaityte used reinforcement learning to assemble prefabricated housing components and evaluate the voids between them. It provides a precedent for treating the space created by sequential operations as part of the design objective. [View the Maison Partino gallery](https://lab-eds.org/work/maison-partino)

| [*Daylight as Form*](https://lab-eds.org/work/daylight-as-form) (2026) · Daniel Koehler / lab-eds, UT Austin | [*Maison Partino*](https://lab-eds.org/work/maison-partino) (2019) · Rasa Navasaityte / lab-eds, Prague Biennale |
| --- | --- |
| ![Daylight as Form architectural section study by lab-eds](docs/media/ack-labeds-daylight.webp) | ![Maison Partino reinforcement-learning part assembly study by lab-eds](docs/media/ack-labeds-partino.webp) |

*Images &copy; [lab-eds](https://lab-eds.org/).*

## From the voxel grid to the architectural model

A floor area target leaves the shape of a building open. VoxelForm-RL uses reinforcement learning to test how courts, stepped wings, and breaks in street frontage emerge from successive edits that account for density, daylight, and circulation.

Each voxel is **1 × 1 × 3 m** and contributes **1 m²** of gross floor area. FAR divides the total by the original parcel area. The policy proposes where to remove, add, or exchange groups of voxels. A geometric decoder checks those patches, and larger parcels pass through a coarse stage before finer edits. Each committed edit updates the occupancy used in the next evaluation. [Experiment protocol](docs/EXPERIMENT_PROTOCOL.md)

![Sequential editing loop and coarse-to-fine network architecture](docs/media/mdp-architecture.png)

The evaluation keeps three design questions distinct. **Plan depth** measures horizontal distance to the nearest exterior wall on the same storey. **Direct sun and diffuse sky access** are separate exposure estimates that account for self-shading and neighbors. **Circulation** is represented by height-graded stair and lift reservations and a same-floor walking-distance check. These are schematic design measures. Detailed daylight, structure, and egress require separate studies. [Core layout library](docs/CORE_LAYOUTS.md)

## What transfers across sites

![Selected FAR-compliant layouts across five parcel tiers, from small infill to urban blocks](docs/media/multitier-showcase.png)

Selected layouts across five parcel sizes show how the same policy adapts to narrow infill, perimeter wings, and larger blocks with several circulation cores.

![Untrained seed-4211 and 400-episode FAR-gated tier_meso2 rollouts compared on the same New York, Paris, and Singapore parcels](docs/media/heldout-generalization.png)

The upper and lower rows compare untrained and trained rollouts on the same held-out parcels (`l_nyc_0019`, `m_prs_0320`, `l_sgp_0327`) and evaluation seeds. With the unified `2×2×1 → 1×1×1` cascade and FAR-gated editing, five-seed single-stage RL (`0.803`, `100%` FAR) leads the greedy heuristic (`0.734`) across all seven held-out validation and test plots ([L/XL ablation report](results/control-all-tiers-400ep-mps-2026-11-22.md)). Across an untouched **eight-site blind holdout (`XS`–`XL`)**, FAR-gated RL reaches `0.864 ± 0.046` (`99.5%` FAR) stochastically and `0.929 ± 0.027` (`100%` FAR) under deterministic MAP decoding on blind `L/XL` parcels (outscoring `5×` best-of-5 Fair Greedy `0.850` on `4/4` blind `L/XL` parcels), while the matched `400`-episode, five-seed auxiliary ablation confirms `20%`-warmup cosine annealing (`1.2 → 0.0`) holds `0.767` (`99%` FAR) at episode `400` and `0.883` on blind `L/XL` parcels versus `0.420` (`0.501` blind `L/XL`) for pure RL from scratch.

### Research figures

| Blind 8-site holdout & 400-ep aux ablation | Five-seed L/XL ablation (`400` ep) |
| --- | --- |
| [![Blind 8-site zero-shot holdout and matched 400-episode auxiliary ablation](docs/media/blind-8site-and-aux-ablation.png)](docs/media/blind-8site-and-aux-ablation.png) | [![Five-seed L/XL validation curves and held-out ablation](docs/media/l-xl-ablation-400ep.png)](docs/media/l-xl-ablation-400ep.png) |

<details>
<summary>Historical five-seed M-tier baseline chart (<code>600</code> ep, <code>tier_adaptive</code>)</summary>

[![Five-seed M-tier training curves and held-out comparisons](docs/media/training-curves-600ep.png)](docs/media/training-curves-600ep.png)

</details>

Open a figure at full size for metrics and legends. [Technical README](README.md) · [Results index](results/README.md)

## Explore a plot

| 3D workspace | Training diagnostics |
| --- | --- |
| ![Paris study in the interactive voxel workspace](docs/media/voxel-workspace.jpg) | ![Training dashboard showing FAR, exposure, and episode timing](docs/media/training-diagnostics.jpg) |

Run `uv run --frozen python main.py` and open [the local 3D workspace](http://127.0.0.1:8011). Choose a catalog site or open **Context source → Module Lab custom plots** to load a saved parcel from a local Module Lab checkout.

Surrounding building and street data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright).

<!-- Barcelona l_bcn_0074 (evaluation seed 9008) and Singapore l_sgp_0379 (evaluation seed 9205)
use the guided L/XL run's local validation-selected episode-450 checkpoint (training seed 4215,
SHA-256 a8d49b006675347b84a3a419a66bcc099aae4ea4eb7c2607756c58806e392423).
The two panels in each comparison use the same occupancy and core masks and the bundled urban contexts. -->

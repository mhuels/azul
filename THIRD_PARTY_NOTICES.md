# Third-Party Notices

This project includes files and resources derived from third-party Azul projects.
The upstream repositories below are listed in chronological order of influence.

## 1) Michelle Blom - AZUL

- Repository: https://github.com/michelleblom/AZUL
- Role in this project: original core game files/baseline.
- License: GPL-3.0-or-later (as represented by this repository's licensing).

## 2) Guang Hu and Ruihan Zhang - AZUL fork

- Repository: https://github.com/guanghuhappysf128/AZUL
- Role in this project: GUI and execution-flow improvements over the original baseline.
- License: treated as GPL-3.0-or-later-compatible project lineage.

## 3) Aaron Yau, Alan Ung and Aoqi Zuo - Azul-MCTS-AI

- Repository: https://github.com/mgsweet/Azul-MCTS-AI
- Role in this project: limited reuse, including resources and displayer lineage.
- Notable upstream delta: minor displayer differences and resource format conversion from PNG to GIF.
- License: treated as GPL-3.0-or-later-compatible project lineage.

## Files/areas in this repository with explicit third-party lineage

- `azul/ui/displayer.py`:
  - Derived through the lineage above.
  - Includes Yau et al. note about minor displayer differences and PNG->GIF resource conversion.
- `resources/`:
  - Resource assets include material derived from the upstream lineage above.
  - Yau et al. fork includes conversion of resources from PNG to GIF.

## Local modifications

Local changes have been made in this repository on top of upstream sources.
Where practical, modified files include in-file provenance/modification notices.

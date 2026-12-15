# Third-party source and dependency notes

The UniAD Apache-2.0 text and V-JEPA 2 MIT notice are included under [licenses/](licenses/).

| Source | Relationship |
|---|---|
| UniAD (OpenDriveLab) | Frozen inference port, heads, configuration and numerical compatibility adaptations; [Apache-2.0 text](licenses/UniAD-Apache-2.0.txt) |
| V-JEPA 2 (Meta) | Attention and patch-embedding implementation adapted by the bundled `ac_modules.py` files; [MIT notice](licenses/V-JEPA2-MIT.txt) |
| FlowSim (hanfeng-wu) | Locked runtime and reference evaluation interfaces |
| NAVSIM (autonomousvision) | External dataset/model interfaces used through the FlowSim checkout |
| nuScenes devkit (nutonomy) | External SDK, split definitions, geometry and map API interfaces |
| MMDetection / MMDetection3D / MMCV / MMEngine | External frozen-UniAD runtime dependencies |
| SplatAD / neurad-studio, OmniRe / drivestudio, Street Gaussians | Reconstruction backends used by the integration adapters |
| NVIDIA Difix | Optional external image-correction model used through an adapter |
| timm | DropPath and external LTF backbone support |

Provider links for frozen host weights, datasets and motion anchors appear in the integration guides.
Local checkpoint handling is described in [models/README.md](models/README.md).

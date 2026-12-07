# Model weights license

The PointZero model weights distributed with this project are licensed under
**Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)**.

Full terms: https://creativecommons.org/licenses/by-nc/4.0/legalcode

This is deliberately narrower than the Apache-2.0 license covering the code in
this repository. The code and the weights are separate artifacts with separate
terms.

## Why the weights are noncommercial

The weights were trained on the PointZero synthetic dataset. Parts of that
dataset are rendered from PartNet-Mobility assets, which carry noncommercial
research-and-education terms and incorporate the ShapeNet terms. We release the
weights under terms consistent with the data they were trained on.

Downstream users remain responsible for their own position under the upstream
asset terms. Read the dataset's `LICENSE.md` and `ATTRIBUTION.md` before
building on these weights.

## Attribution

```bibtex
@inproceedings{duisterhof2026pointzero,
  title={PointZero: 3D Point Track Completion for Learning Transferable 3D Dynamics},
  author={Duisterhof, Bardienus P. and Zhang, Kaifeng and Hung, Adam and Wen, Bowen and
          Birchfield, Stan and Li, Yunzhu and Ramanan, Deva and Ichnowski, Jeffrey},
  booktitle={Advances in Neural Information Processing Systems},
  year={2026}
}
```

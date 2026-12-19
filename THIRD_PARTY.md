# Third-party components

- [NeurCross](Neurcross/NeurCross/) contains training and export code. Its project metadata declares AGPL-3.0-only. See the [license](Neurcross/NeurCross/LICENSE). Original upstream: [QiujieDong/NeurCross](https://github.com/QiujieDong/NeurCross).
- [PyQuadWild](Neurcross/pyquadwild/pyquadwild/) contains the Python wrapper. Its [MIT license](Neurcross/pyquadwild/pyquadwild/LICENSE) credits dickoah. Original upstream: [dickoah/pyquadwild](https://github.com/dickoah/pyquadwild).
- The wrapper directory includes native QuadWild and QuadPatches libraries for Windows, Linux and macOS. The [wrapper build notes](Neurcross/pyquadwild/pyquadwild/README.md) reference [QRemeshify](https://github.com/ksami/QRemeshify) and [QuadWild + Bi-MDF](https://github.com/cgg-bern/quadwild-bimdf). Exact native build revisions and redistribution terms for these binaries have not been verified.

The upstream origins above were confirmed by the project maintainer on 2026-12-19. These directories contain locally adapted copies. The exact imported revisions and a complete upstream diff have not been recovered. Local work includes training validation/export, CLI and packaging integration, and field-driven extraction. Original licenses and copyright notices apply to upstream code.

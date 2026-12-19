# NeurCross training sources

This bundle contains the per-mesh training code, model definitions and field exporter.
It requires Python 3.10 or newer and the dependencies declared in pyproject.toml.
From this directory, `python -m neurcross train-quad-mesh --help` lists the training options.

From the NeuralQuad project root, run `python -m neuralquad train-crossfield --help`
for the adapter that validates the resulting directions against the source triangles.
The standalone NeurCross CLI generates training artifacts without publishing a NeuralQuad mesh/field pair.

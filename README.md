# scala-autograd (mini demo)

A tiny from-scratch autograd toy project in Scala. It builds a computation graph of `Tensor`s, computes a simple AND gate loss, backprops gradients, and runs a few SGD steps.

## Running

```bash
scala-cli run main.scala
```

## What it does
- Defines `Tensor` nodes with add/mul operations and a manual backward pass
- Trains a single-layer neuron to approximate AND
- Prints loss over epochs and a small truth table at the end
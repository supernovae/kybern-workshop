# Gradient routing

[All experiments](../README.md) | [Original recipe and results](../../experiments/tinystories/gradient-routing/README.md)

Test whether full-rank head factorization changes learning from a matched initial function.

## Run or modify

Choose the documented CPU adaptation or the historical ROCm recipe. They are different experiments. From this directory, the recipe root is:

```sh
RECIPE="$(cd ../../experiments/tinystories/gradient-routing && pwd)"
```

Use the native commands in the recipe README. For a new variant, work in a clean checkout or outside Git and keep its inputs and output location separate. The recorded configuration and result paths stay fixed so published run references still resolve.

- [Reproduction](../../experiments/tinystories/gradient-routing/REPRODUCE.md)
- [Protocol](../../experiments/tinystories/gradient-routing/PROTOCOL.md)
- [Results](../../experiments/tinystories/gradient-routing/results)

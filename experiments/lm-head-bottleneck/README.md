# LM-head gradient bottleneck

[All experiments](../README.md) | [Original recipe and results](../../experiments/tinystories/lm-head-bottleneck/README.md)

Test gradient projection and head rank at matched budgets on TinyStories.

## Run or modify

Start with the named arm and sweeps in the original recipe. For a smaller CPU run use the TinyStories microlab, not the historical GPU budget. From this directory, the recipe root is:

```sh
RECIPE="$(cd ../../experiments/tinystories/lm-head-bottleneck && pwd)"
```

Use the native commands in the recipe README. For a new variant, work in a clean checkout or outside Git and keep its inputs and output location separate. The recorded configuration and result paths stay fixed so published run references still resolve.

- [CPU adaptation](../../examples/tinystories-microlab/README.md)
- [Baseline arm](../../experiments/tinystories/lm-head-bottleneck/arm.yaml)

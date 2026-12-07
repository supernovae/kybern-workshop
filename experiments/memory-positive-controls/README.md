# Sparse-memory positive controls

[All experiments](../README.md) | [Original recipe and results](../../experiments/darkmatter/capability-directed/a2-positive-controls/README.md)

Verify that memory interventions can detect a learned signal before using them to rank models.

## Run or modify

Follow the controls in the original recipe. Treat a failed positive control as a measurement problem rather than evidence of no memory utility. From this directory, the recipe root is:

```sh
RECIPE="$(cd ../../experiments/darkmatter/capability-directed/a2-positive-controls && pwd)"
```

Use the native commands in the recipe README. For a new variant, work in a clean checkout or outside Git and keep its inputs and output location separate. The recorded configuration and result paths stay fixed so published run references still resolve.

- [Results](../../experiments/darkmatter/capability-directed/a2-positive-controls/results)

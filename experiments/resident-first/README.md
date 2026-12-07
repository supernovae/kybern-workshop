# Resident-first model qualification

[All experiments](../README.md) | [Original recipe and results](../../experiments/darkmatter/resident-first/README.md)

Compare device-resident sparse hybrids and verify what fits, trains, and serves locally.

## Run or modify

Use the recorded native compose path and supply your own local paths overlay. Keep the 4.66B fit check distinct from the smaller width comparison. From this directory, the recipe root is:

```sh
RECIPE="$(cd ../../experiments/darkmatter/resident-first && pwd)"
```

Use the native commands in the recipe README. For a new variant, work in a clean checkout or outside Git and keep its inputs and output location separate. The recorded configuration and result paths stay fixed so published run references still resolve.

- [Pilot](../../experiments/darkmatter/resident-first/pilot.yaml)
- [VRAM model](../../experiments/darkmatter/resident-first/model-vram.yaml)
- [Optimizer](../../experiments/darkmatter/resident-first/optimizer.yaml)

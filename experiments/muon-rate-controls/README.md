# Muon and AdamW rate controls

[All experiments](../README.md) | [Original recipe and results](../../experiments/tinystories/muon-k2-rate-controls/README.md)

Separate group learning rates under fixed RMS matching instead of moving warmup, decay, and both optimizers at once.

## Run or modify

Follow **Rerun** and copy both declarations to a fresh work directory before deriving new arms. From this directory, the recipe root is:

```sh
RECIPE="$(cd ../../experiments/tinystories/muon-k2-rate-controls && pwd)"
```

Copy the pinned declarations into your own work directory before changing a rate:

~~~sh
mkdir -p "$WORK"
cp "$RECIPE"/base.json "$RECIPE"/tokenizer.json "$WORK/"
cd "$WORK"
klab config validate base.json --kind run
~~~

Set WORK to a fresh directory first. Prepare the TinyStories inputs and then train with the commands in the recipe README. For a new variant, work in a clean checkout or outside Git and keep its inputs and output location separate. The recorded configuration and result paths stay fixed so published run references still resolve.

- [Base declaration](../../experiments/tinystories/muon-k2-rate-controls/base.json)
- [Tokenizer](../../experiments/tinystories/muon-k2-rate-controls/tokenizer.json)
- [Results](../../experiments/tinystories/muon-k2-rate-controls/results.json)

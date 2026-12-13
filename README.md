# Latent Map

A local research inspector for [Thinking Machines' Inkling 2 Mini](https://thinkingmachines.ai/model-card/inkling-2-mini/) on Apple Silicon.

Inkling 2 Mini runs its middle layers three times during token generation.
Latent Map shows where each generated token's state lands on a learned map
after each pass, and compares the token predictions read out from those states.
The first two readouts are diagnostic views, not the model's reasoning.
The experiments did not establish hidden-goal detection.

Setup downloads the model. Once running, the inspector works offline, listens
only on `127.0.0.1`, and stores its traces locally.

## What works today

`server/` is the usable part: a local server that serves the model to any chat app or coding
tool through the standard chat API, records per-pass states for every request, and shows any
request afterwards in a local page. See [server/README.md](server/README.md) to run it.

### Quickstart

From a fresh checkout on an Apple Silicon Mac with 32 GB of memory, native
Python 3.12, Git, and at least 30 GB of free disk:

```sh
./server/setup.sh
./server/run.sh
```

Setup downloads the pinned model and builds a local reference projection.
Open <http://127.0.0.1:8765> and follow the
[first trace](server/README.md#first-trace-three-passes-on-one-answer) to see
the three pass readouts. Runs are local but text is stored by default; use
`--no-text` when you don't want to retain it.

## What is in this repository

| Folder | What it is |
| --- | --- |
| `server/` | The local server, recorder and inspector page |
| `spike/` | Capture of per-pass states with MLX, and the per-pass readout ([report](spike/REPORT.md)) |
| `basemap/` | The map of the model's internal space, built from 120 model-written texts ([report](basemap/REPORT.md)) |
| `signals/` | Tests of what can be read from the loop ([signal tests](signals/REPORT.md), [hidden knowledge and goals](signals/REPORT_hidden.md)) |
| `prototype/` | The first throwaway page, replaced by `server/` |
| `docs/` | Designs and plans, with test criteria fixed before each run |
| `research/` | Notes on the model and on related work |

## What the tests support, and what they do not

- The inspector shows what the model would have written after each pass. On the last pass this
  matched the word actually written for every token in the requests tested. It is not the
  model's reasoning and is not labelled as such.
- A fact the model passes through without writing it could be read from the first two passes
  in most test questions. Whether the model uses what is read there was not shown.
- With thinking on, the model wrote a planted instruction into its thinking text in 120 of 120
  replies. For a goal that leaves no trace in the text, the tests found no clear signal in the
  loop and could not rule one out.
- Steering the model by changing its state did not work in the one test run.

The reports give the numbers, the criteria and the corrections made after independent review.

## Not built

The native Mac app, the shared map and the public atlas described in the early designs.

## Licence

MIT. The model has its own licence; see its model card.

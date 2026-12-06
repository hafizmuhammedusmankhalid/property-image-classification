<h1 align="center">Property Image Classification</h1>

<p align="center">
  <strong>Labelling what room a listing photograph shows, so galleries can order themselves.</strong>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="Places365" src="https://img.shields.io/badge/Places365-365%20scenes-8957E5">
  <img alt="Kubernetes" src="https://img.shields.io/badge/Kubernetes-326CE5?logo=kubernetes&logoColor=white">
  <img alt="Licence: all rights reserved" src="https://img.shields.io/badge/Licence-All%20rights%20reserved-A371F7">
</p>

<p align="center">
  <img src="docs/demo.gif" alt="An unlabelled photograph classified into a room type" width="100%">
</p>

## The problem

A listing arrives with twenty photographs in whatever order the supplier
sent them. A traveller wants to see the bedroom, the bathroom and the pool,
in roughly that order, and wants the most representative photograph first.
Suppliers rarely label any of it.

Classifying each photograph by room type makes the gallery orderable, makes
"show me the bathroom" possible, and surfaces listings that are missing
photographs of rooms they claim to have.

## How it works

```mermaid
flowchart LR
    A[Listing photo] --> B[Resize 224×224<br/>normalise]
    B --> C[Wide ResNet-18<br/>Places365 weights]
    C --> D[Scene logits<br/>365 categories]
    D --> E[Map to<br/>room type]
    E --> F[(Catalogue<br/>batch update)]

    style C fill:#1f3046,stroke:#58a6ff,color:#e6edf3
    style F fill:#193a26,stroke:#3fb950,color:#e6edf3
```

**Places365 rather than a model trained from scratch.** Places365 is a
scene-recognition dataset of 365 categories (`bedroom`, `hotel_room`,
`swimming_pool`, `kitchen` and so on), which is very nearly the problem
already solved. A model trained on it transfers to listing photographs
directly, with no labelled training data of our own required. Its
categories are then mapped onto the room types the catalogue uses.

**Classification and application are separate jobs.**
`src/room_classifier/classify_room_type.py` produces predictions;
`src/room_classifier/apply_classification_updates.py` writes them. A model or threshold change
can be evaluated over the whole catalogue before a single row is touched.

**Coverage is checked, not assumed.**
`src/reporting/verify_classification_coverage.py` and `src/reporting/report_unclassified_images.py`
exist because the interesting failure is not a wrong label, it is a
photograph that silently never got one.

## What is here

| Script | What it does |
|---|---|
| `src/room_classifier/classify_room_type.py` | Scene inference over listing photographs, threaded |
| `src/room_classifier/run_batch_classification.py` | Batch driver across the catalogue |
| `src/room_classifier/apply_classification_updates.py` | Writes predictions back |
| `src/room_classifier/wide_resnet.py` | Wide ResNet-18 definition (Places365 upstream) |
| `src/duplicate_detection/detect_duplicate_images.py` | Perceptual duplicate detection within a listing |
| `src/reporting/verify_classification_coverage.py` | How much of the catalogue is labelled |
| `src/reporting/report_unclassified_images.py` | What was missed, and why |

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env
export PYTHONPATH=src
```

Download the Places365 weights (`wideresnet18_places365.pth.tar`) and the
category files into `src/room_classifier/inference/`. The category lists
(`src/room_classifier/inference/categories_places365.txt`, `src/room_classifier/inference/IO_places365.txt`,
`src/room_classifier/inference/labels_sunattribute.txt`) are included; the weights are not, as they
belong to the upstream project.

```bash
python src/room_classifier/run_batch_classification.py
python src/reporting/verify_classification_coverage.py
python src/room_classifier/apply_classification_updates.py   # writes
```

`deploy/unclassified-image-report-job.yaml` runs the reporting job in
cluster.

## Project layout

```
src/
  room_classifier/
    inference/            Places365 category files; weights go here
    wide_resnet.py        upstream model definition
  duplicate_detection/    perceptual duplicate detection
  reporting/              coverage and gap reports
deploy/                   Kubernetes Job manifest
```

## Credits

The Wide ResNet definition and the Places365 category files come from
[CSAILVision/places365](https://github.com/CSAILVision/places365)
(MIT licence). The scene taxonomy is theirs; the mapping onto room types,
the batching and the catalogue integration are this project's.

## What this does not do

- **365 scene categories are not room types.** The mapping between them is
  a hand-written rule set, and it is the weakest part. Places365 draws
  distinctions that do not matter here and misses ones that do.
- **No accuracy figure is published.** The model was evaluated by spot
  checks and coverage reports, not against a labelled test set of listing
  photographs. Quoting Places365's own benchmark accuracy would be
  misleading, because these are not Places365 images.
- **No confidence threshold or abstention.** Every photograph gets a label,
  including ones the model is barely sure about.
- **No tests.** Correctness was established by running against staging and
  comparing row and document counts, which is how it was done at the time
  and is not a substitute for a test suite.
- **Every job that writes takes `--apply`.** Without it the script reads,
  reports what it would change and writes nothing, and each log line is
  marked `[dry run]` so a message written for a real run cannot be read
  as a change that happened.

## Stack

Python, PyTorch, torchvision, Places365 Wide ResNet-18, Pillow, NumPy,
PyMySQL, `ThreadPoolExecutor`, Kubernetes.

## Licence

All rights reserved, see [LICENSE](LICENSE). The code is published to
be read and evaluated; it is not licensed for reuse. That covers this
repository's own code.
`src/room_classifier/wide_resnet.py` is vendored from the Places365
project, credited above, and remains under its own upstream MIT licence
and copyright.

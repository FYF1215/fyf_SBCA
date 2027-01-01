# SBCA: Temporally Coupled Acoustic–Semantic Fusion for Cognitive Impairment Screening

This repository is the public code entry for our work, **“Temporally Coupled Acoustic–Semantic Fusion Measurement Framework for Cognitive Impairment Screening.”** The work explores how acoustic and linguistic cues can be modelled jointly, with their temporal relationship taken into account, for cognitive impairment screening.

## Repository structure

```text
.
├── README.md
└── sbca_open/
    ├── __init__.py
    ├── encoders.py
    ├── sbca.py
    └── model.py
```

## What each file contains

- **`sbca_open/__init__.py`**  
  Package initialization.

- **`sbca_open/encoders.py`**  
  The acoustic and semantic encoding paths. It contains the TFA-ResNet acoustic backbone, acoustic token projection, BERT semantic encoder wrapper, and the layer-adaptive fine-tuning helper.

- **`sbca_open/sbca.py`**  
  The core SBCA module: the temporal-locality prior together with the bidirectional, gated acoustic–semantic coupling block.

- **`sbca_open/model.py`**  
  The top-level SBCA classifier. It connects the encoders, SBCA and the prediction head, and returns the screening logits.

## Coming soon

Further components are being prepared and will be released in future updates.
These are expected to include:

- further data preparation and preprocessing utilities;
- extended support for training, evaluation and inference;
- expanded documentation and usage examples.

## Citation

Citation information will be completed after publication. In the meantime,
please refer to the work by its title above.

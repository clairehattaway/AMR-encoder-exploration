[![LeaderBoard](https://img.shields.io/badge/DCASE-LeaderBoard-orange)](https://dcase.community/challenge2026/task-audio-moment-retrieval-from-long-audio-results)
[![Paper](https://img.shields.io/badge/Paper-DCASE-green)](https://dcase.community/documents/challenge2026/technical_reports/DCASE2026_Chunarkar_82_t6.pdf)
[![ClothoMoment](https://img.shields.io/badge/Features-Clotho--Moment-blue?logo=zenodo)](https://zenodo.org/records/20770460)
[![CASTELLA](https://img.shields.io/badge/Features-CASTELLA-blue?logo=zenodo)](https://zenodo.org/records/20772071)
[![Checkpoints](https://img.shields.io/badge/Model-Checkpoints-navy?logo=zenodo)](https://zenodo.org/records/21626882)
[![dcase2026_task6_baseline](https://img.shields.io/badge/GitHub-Baseline-black?logo=GitHub)](https://github.com/awkrail/dcase2026_task6_baseline)
[![Video_Presentation](https://img.shields.io/badge/Video-white?logo=google%20drive)](https://drive.google.com/file/d/17Kh-yZWQoHnkyK9VAxJxv0b5IYnZyDsy/view?usp=drive_link)
# Audio Moment Retrieval: Contrastive Alignment and BiMamba Encoders
Machine Listening final project- DCASE 2026 Task 6 (Audio Moment Retrieval from Long Audio) 

Team: Philippa Scroggins, Claire Hattaway

Modification implementations are based on Chunarkar et al.'s approach and employed using copy of the original repository found here: https://github.com/Snehitc/AMR-encoder-exploration.
## Chunarkar et al.'s Pipeline
![Figure](docs/AMR_pipeline.png)

### Changes to the pipeline
1. Contrastive alignment heads following the audio and text feature encoders.
2. A BiMamba temporal encoder, replacing the transformer encoder found in the AM-DETR block.

## Repository Structure
```
├── notebooks/               ← Colab notebooks that ran every experiment
├── alignment/               ← NEW: contrastive alignment heads
│   ├── train_alignment.py    train BEATs/T5 projection heads on Clotho
│   ├── frame_check.py        
│   ├── export_aligned.py     apply the heads to the released features → BEATsAl / T5Al folders
│   ├── finetune_beats.py     not used in the report: contrastive fine-tuning of BEATs itself
│   └── heads/d512_fixT_crop_mlp.pt   the selected heads
├── feature_extraction/     ← NEW
│   ├── extract_beats.py      BEATs extraction that exactly reproduces the released features
│   └── beats_ft.py           top-k / LoRA options for finetune_beats.py
├── scripts/fetch_features.py ← NEW: fetch released features
├── src/                    ← AM-DETR training/eval code
│   ├── bimamba.py            NEW: bidirectional Mamba encoder
│   └── standalone_eval/      official task metric code
├── config.yml                       CASTELLA fine-tuning (Transformer)
├── config_pretraining.yml           Clotho-Moment pretraining (Transformer)
├── config_bimamba.yml               NEW: CASTELLA fine-tuning (BiMamba)
├── config_pretraining_bimamba.yml   NEW: Clotho-Moment pretraining (BiMamba)
├── data/                 
├── docs/feature_recipe.md            NEW: the verified BEATs/T5 extraction recipe and its evidence
└── features/, results_pretraining/   empty; filled at runtime
```

## Changes in ```src/```
| File | Change |
| :-: | :-: |
| ```src/bimamba.py``` | BiMamba Encoder implementation imported for full AM-DETR block. |
| ```src/qd_detr_transformer.py``` | New encoder_type option (transformer | bimamba). |
| ```config_bimamba.yml``` and ```config_pretraining_bimamba.yml``` | Additional configuration keys for Mamba implementation. |

## Dataset - _Extracted Features_
| Dataset | Link |
| :-: | :-: |
| CASTELLA | [CASTELLA dataset](https://zenodo.org/records/20772071) |
| Clotho-Moment | [Clotho-Moment dataset](https://zenodo.org/records/20770460) |

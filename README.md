# AudioMap: Cloze-and-Choice Reinforcement Learning for Time-Aware Dense Audio Captioning

[![Project Page](https://img.shields.io/badge/Project%20Page-AudioMap--Captioner-1B2838?logo=githubpages&logoColor=white)](https://ryysayhi.github.io/AudioMap/)
[![Paper](https://img.shields.io/badge/arXiv-2608.09559-b31b1b)](https://arxiv.org/pdf/2608.09559)
![Model](https://img.shields.io/badge/🤗%20Hugging%20Face-Model%20Coming%20Soon-blue)
![Dataset](https://img.shields.io/badge/🤗%20Hugging%20Face-Dataset%20Coming%20Soon-green)

---

## ✨ Abstract
Time-aware dense audio captioning (TDAC) aims to generate multiple fine-grained attributes (dense) of the audio with precise time boundaries (time-aware). Existing methods struggle to achieve these two goals and mainly rely on supervised fine-tuning, yielding sub-optimal performance. While reinforcement learning (RL) shows promise, applying it to TDAC faces two main challenges: (1) existing rewards are too coarse to supervise multi-event, multi-attribute, and multi-relation descriptions in a fine-grained manner; and (2) temporal supervision is difficult for free-form captions, where flexible event-time expressions make reliable event-time correspondence challenging. To address these challenges, we propose AudioMap, a novel RL-based TDAC framework, which shifts to a unified cloze-and-choice reward paradigm. Specifically, we introduce the Evidence Sufficiency Reward (ESR) with an asymmetric hierarchical scoring mechanism to promote fine-grained accuracy and descriptive richness across diverse acoustic dimensions. Furthermore, we design the Event-Conditioned Temporal Reward (ECTR) to structurally bind timestamps to event semantics via temporal IoU, accompanied by a dual-curriculum learning strategy to facilitate the training process. Finally, to support this task, we construct the first time-aware fine-grained audio captioning dataset, AudioMapCap-44K, which contains 44K carefully annotated captions. Extensive experiments across diverse benchmarks show that AudioMap achieves state-of-the-art (SOTA) performance among open-source models and delivers competitive or superior results relative to proprietary models.

## 🌟 Method

<p align="center">
  <img src="docs/assets/framework.png" width="98%"/>
</p>

<p align="center"><strong>Overview of the AudioMap Framework.</strong></p>

## 📀 Checkpoints and Quick Start

coming soon...

## 📚 Citation

If you find our work useful, please consider citing:

```
@article{rong2026audiomap,
  title={AudioMap: Cloze-and-Choice Reinforcement Learning for Time-Aware Dense Audio Captioning},
  author={Rong, Yan and Ma, Fengji and Li, Xu and Wang, Jinting and Zhang, Chen and Liu, Li},
  journal={arXiv preprint arXiv:2608.09559},
  year={2026}
}
```

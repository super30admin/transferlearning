# Week 8 — Day 1: Transfer Learning & Fine-Tuning

## Goal
Practice the core workflow behind modern transfer learning:
- pretrain a representation on a *source* task
- reuse that representation on a *target* task
- compare **frozen features** vs **fine-tuning** vs **training from scratch**

We’ll do this in a fully runnable, framework-free way (NumPy), so you understand what “freezing layers” and “fine-tuning” actually mean.

## Outcome
By the end you will be able to:
- Define *feature extractor* vs *classifier head*
- Implement freezing (stop updating) a subset of parameters
- Explain when to:
  - train from scratch
  - freeze most layers
  - fine-tune all layers
- Debug transfer failures (domain shift, small data, overfitting)

## How to Start
Open:
- `transfer_student_lab.ipynb`

Run cells top-to-bottom.

## Lab Rules
- No hardcoding outputs.
- Deterministic seeds.
- Keep shapes explicit and assert them.

## Out of Scope
- Real ImageNet / large models (we simulate the workflow)
- PyTorch/HuggingFace APIs

## Notebook Rules
- Must run top-to-bottom.
- Do not rename notebooks.

## Dataset + Why
We use `sklearn.datasets.load_digits`:
- built-in (no downloads)
- small 8×8 grayscale images
- fast enough to train small models from scratch

Source vs target tasks (within digits):
- **Source (pretrain)**: parity classification (even vs odd)
- **Target (fine-tune)**: full 10-class digit classification

---

## Sections / Tasks (Student Notebook)

### Section 0 — Data splits
- Create a **small target train set** (simulate low-data regime).
- Keep a validation set.

### Section 1 — Baselines
- Train a simple MLP **from scratch** on the small target set.

### Section 2 — Pretraining
- Pretrain the same feature extractor on the source task (even/odd) using more data.

### Section 3 — Transfer
- **Frozen features**: reuse pretrained feature extractor, train only a new head.
- **Fine-tuning**: start from pretrained weights and update all layers.

### Section 4 — Compare + interpret
- Compare validation accuracy across:
  - scratch
  - frozen
  - fine-tune
- Answer checkpoint questions.

---

## Checkpoint Questions
1. What changes between “frozen features” and “fine-tuning” in optimization terms?
2. Why does transfer help most in low-data settings?
3. When can fine-tuning hurt vs freezing?
4. What is “domain shift” and how does it show up in metrics?

## Interview Angles / Gotchas
- Freezing prevents catastrophic forgetting but may underfit the target.
- Fine-tuning needs smaller learning rates and good regularization.
- Always compare to scratch; transfer is not guaranteed to help.

## Submission Expectations
- Completed notebook
- Short answers to checkpoint questions

## Stretch Problems
- Add weight decay / early stopping and see how it affects fine-tuning.
- Try a different source task (e.g., digit < 5 vs >= 5).
- Try partial unfreezing: only last layer of the feature extractor.

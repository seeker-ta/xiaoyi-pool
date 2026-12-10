# Preprint submission package

Target: **bioRxiv** (Neuroscience → Cognitive Neuroscience / Behavioral Neuroscience). arXiv `q-bio.NC` is an alternative but requires endorsement.

The upload itself must be done from your account (bioRxiv requires the submitting author to approve the submission). Everything below is ready to paste.

## What to upload

- PDF: `paper/hippocampus-window.pdf` (3 pages, fonts embedded)
- License: CC BY 4.0 (recommended for maximal reuse) — or CC BY-NC-ND if you prefer.
- Category: Neuroscience → Cognitive Neuroscience (secondary: Behavioral Neuroscience)
- Title: *The working-memory window is inertial extrapolation, not surprise*

## Authors on the bioRxiv record

bioRxiv requires every author to be a person with an account who approves the submission. So the record's author list should contain **only you**:

> seeker-ta

The AI co-authorship stays on the GitHub/Zenodo record and in the PDF byline, and is disclosed on bioRxiv in the **Acknowledgements** (paste the text below). This is the compliant way to do it; journals will later require the same.

## Abstract

> A threshold-based pool network keeps a small working-memory window as an interface to a large, homogeneous population of leaky accumulators. We show that this window is naturally written as w = s + λ·e, where s is the current firing-progress observable and e = s − h is the perturbation value of a first-order lag h. We argue this is an inertial extrapolation: it reproduces the pool's next state within its coherence time, and it does not predict, evaluate, or gate content. The "surprise" construct currently used to describe working-memory updating reduces, at the read–write layer, to a velocity term; at the weight-learning layer it retains content. A controlled ablation shows that a surprise gate on the window freezes it on most steps and costs alignment, while surprise weighting is indistinguishable from the fixed window. We state the minimal model, its boundaries, a small numerical check, the ablation, and the exact conditions under which the claim fails.

## Acknowledgements (disclosure)

> The text was drafted with the assistance of DeepSeek Harness (an AI agent, deepseek-flash) under the author's direction; all claims were stated by the author and verified against the repository scripts. The AI is listed as co-author on the GitHub/Zenodo record but cannot bear responsibility for the content, which rests with the author.

## Statements

- **Conflict of interest:** none.
- **Funding:** none.
- **Data and code availability:** https://github.com/seeker-ta/xiaoyi-pool (concept DOI 10.5281/zenodo.25026436; this version 10.5281/zenodo.25049957).
- **AI use:** see Acknowledgements.

## Steps (≈20 minutes)

1. Log in to https://www.biorxiv.org with GitHub/ORCID.
2. "Submit a preprint" → New submission → upload the PDF.
3. Paste title, abstract, authors (seeker-ta only), category.
4. Paste Acknowledgements and the statements above.
5. Choose license, confirm the submission by email.
6. Moderation usually takes 1–2 days. The preprint gets its own DOI, separate from the Zenodo one — link both in the repo afterwards.

## Alternatives

- **arXiv q-bio.NC** — free and fast, but a new submitter needs an endorsement code from an existing author.
- **Zenodo only** — already done (DOI 10.5281/zenodo.25026436). A preprint server adds discoverability, not validity.

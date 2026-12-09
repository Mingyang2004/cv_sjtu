**Overall verdict: partial.** The evidence supports a conditional benefit from diffusion replacement and CLIP filtering in the exploratory PACS Photo→Sketch setting.

- **Q1.** Historical Photo-only reached 22.42% Top-1. Three of nine unfiltered settings improved on it. The exploratory best reached 30.29% at 0.65 strength and 60% replacement. With all training images replaced, 0.45 led at 25.76% and 12.13% Macro-F1. The gains depend on training composition, and the traditional augmentation comparison remains open.
- **Q2.** Under the old prompt, stronger edits made images less photo-like while increasing semantic drift. CLIP agreement fell from 1,488/1,503 to 959/1,503, and clear drift in the blinded assistant audit rose from 0/70 to 25/70. The full class-aware 0.65 sweep restored CLIP agreement to 1,500/1,503. With identical synthetic source IDs, it added 3.08 Top-1 points and 0.92 Macro-F1 points over the old prompt. The strict sparse-outline style remains unverified.
- **Q3.** In the matched run, filtering improved Top-1 from 27.84% to 31.84% and Macro-F1 from 17.32% to 25.30%, a gain of 7.99 points from the unrounded values. The same real images and synthetic class quotas support a comparison of the selection procedures. Only 23 of 210 selected source IDs overlapped. D predicted giraffe for 83.79% of the target images and had zero recall for dog and person.

**Next experiments, in order**

1. Run traditional appearance augmentation B with the same 1,503-image and optimizer-step budget.
2. Repeat the fixed A/B/C-old/C-class/D comparisons over at least three paired model seeds with the Photo split fixed. Report variation and per-class recall. Lock the protocol before evaluating an untouched target.
3. Test source-only adaptive strength selection against fixed-strength class-aware generation and D at equal quotas. Hold the prompt constant across strengths and select using class agreement and sketch-minus-photo preference.

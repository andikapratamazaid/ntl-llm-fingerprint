# Data

* `extra/ntl_extra_passages_claude.csv` and `extra/prompts.csv`: the **Extra API Passages** dataset by seyitkaangunes on Kaggle (`seyitkaangunes/ntl-extra-api-passages`), downloaded 30 Nov 2026. 4,998 passages from 5 Claude models answering 1,000 shared prompts. This is the dataset the analysis runs on; on Kaggle, attach that dataset to the notebook instead of using this copy.
* The reference model dataset `zbigniewkirchner/ntl-qwen3-8b-lora-claude-head` (Qwen3-8B LoRA adapter, heads, and precomputed features, about 321 MB) is **not** included in this repository because of its size. It is discussed as the reference point (within-Claude accuracy 0.69) and can be downloaded from its Kaggle page.

*✅ Day 2: Dataset EDA & Model Design*

Goals:

1. Explore and visualize the dataset.
2. Decide model structure and tuning plan.

Tasks:

*_Load dataset and check:_*
1. Label distribution (imbalanced classes?)
2. Sample duration, video size, missing data

*_Use visual tools (e.g., matplotlib, tqdm) to plot:_*

1. Class frequencies
2. Average video frame lengths
3. Token lengths (if applicable)

*_Decide:_*

1. Frame count, frame resolution
2. Label categories (7-class)

*_Finalize TimeSformer configuration and build CLI structure:_*

1. train_video_improved.py
2. train_harness.py
3. tune_timesformer.py

*_Discuss manual vs. automated tuning:_*

1. Why manual sweeps on CLI (low-VRAM GPU, reproducibility, speed)

*DATASET*:
https://huggingface.co/datasets/ZhangHanXD/AvaMERG
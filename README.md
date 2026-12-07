# Super AI Engineering Season 6 : Individual Hackathon

My solutions for the five individual challenges in Super AI Engineer Season 6. The repository groups the original implementation files by task.

## Projects and results

| Challenge | Approach | Normalized points |
| --- | --- | ---: |
| [Chest Disease Detection](chest-xray/train_predict.py) | Multilabel chest X-ray classification with PyTorch and EfficientNet-B0 | 91.27 |
| [Thai Call Center ASR](thai-call-center-asr/transcribe.py) | Thai call-center speech recognition with Whisper, audio preprocessing, and text normalization | 50.81 |
| [Heart Disease Prediction](heart-disease/train_predict.py) | Tabular prediction with LightGBM and CatBoost, cross-validation, and F2 threshold selection | 93.51 |
| [Sleep Stage Classification](sleep-stage/sleep_staging.ipynb) | Sleep stage classification with wearable-signal features and LightGBM | 31.33 |
| [Thai Math VQA](thai-math-vqa/run.py) | Thai math question answering from images with an open-weight Qwen2.5-VL model | 79.71 |

**Rank 18 of 156 · 346.63 / 500 points · 5 of 5 challenges**

The aggregate is calculated from local copies of the five individual leaderboards. Within each challenge, first place receives 100 points and last place receives 0, with linear scaling by rank. The five two-decimal values are then added. The table shows rank-based points, while each leaderboard uses its own model metric. This is a calculated aggregate from the local export, rather than an organizer-issued overall placement. The code is a portfolio snapshot and can differ from the exact versions used for leaderboard submissions.

## Running the project files

Use your authorized copies of the original challenge data. The chest X-ray and ASR scripts target Kaggle with their respective competition datasets attached. The heart disease script reads its input CSVs from its own directory. The sleep notebook expects a mounted Kaggle dataset and documents the input path in its first code cell. The VQA folder contains a command-line runner, answer normalization, local evaluation, and its dependency list. Run the VQA runner with the matching model weights and GPU setup.

The published files contain source code and a notebook with cleared outputs. Challenge datasets, raw submissions, model checkpoints, and full ranking exports are kept outside this repository.

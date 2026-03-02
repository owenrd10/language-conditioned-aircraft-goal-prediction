# Language Conditioning Improves Aircraft Goal Prediction in Non-Towered Airspace

Install [pixi](https://pixi.prefix.dev/latest/installation/), this repository uses pixi for package management.

- To train the goal prediction model, run `pixi run python scripts/train.py`.
- To evaluate the model, run `pixi run python scripts/test.py`
- Training, evaluation, and model hyperparameters are defined in `config/default.py`

## TODOs
- [x] Training script
- [x] Trained model
- [x] Main experiment
- [ ] Supplementary experiments
- [ ] Transcribing radio calls and classifying intent (already transcribed and labeled data for `7daysJune` in `data/` folder)
- [ ] Processing TrajAirNet raw data (processed data for `7daysJune` in `data/` folder)


## Citation
Please cite our paper if you use this code in your work:
```bibtex
@article{vinodhsangeetha2025language,
  title={Language Conditioning Improves Accuracy of Aircraft Goal Prediction in Untowered Airspace},
  author={Vinodh Sangeetha, Sundhar and Chiu, Chih-Yuan and Li, Sarah HQ and Kousik, Shreyas},
  journal={arXiv preprint arXiv:2509.14063},
  year={2025}
}
```

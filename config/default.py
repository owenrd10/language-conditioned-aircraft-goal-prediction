from dataclasses import dataclass, field


@dataclass
class PathConfig:
    intent_csv: str = "./data/7daysJune/radio_calls.csv"
    train_data: str = "./data/7daysJune/processed_data/train"
    test_data: str = "./data/7daysJune/processed_data/test"
    checkpoint_save: str = "checkpoints/best_model.pt"
    test_results: str = "./results/test_results.csv"


@dataclass
class ModelConfig:
    num_channels: list = field(default_factory=lambda: [64, 128, 256])
    kernel_size: int = 3
    dropout: float = 0.2881599302981626
    intent_dim: int = 64
    num_gmm_components: int = 15
    mlp_hidden_dims: list = field(default_factory=lambda: [128, 64])


@dataclass
class TrainConfig:
    num_epochs: int = 150
    lr: float = 0.00010054344330870464
    weight_decay: float = 4.8215629323423714e-05
    warmup_epochs: int = 3
    warmup_start_factor: float = 0.1
    cosine_eta_min_factor: float = 0.01
    gradient_clip_max_norm: float = 0.6177672907490186
    early_stopping_patience: int = 25
    early_stopping_tolerance: float = 1e-4
    batch_size: int = 64


@dataclass
class DatasetConfig:
    obs_len: int = 11
    pred_len: int = 120
    step: int = 10
    time_delta_threshold_minutes: float = 10.0


@dataclass
class TestConfig:
    batch_size: int = 512
    num_gmm_samples: int = 10


@dataclass
class Config:
    paths: PathConfig = field(default_factory=PathConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    test: TestConfig = field(default_factory=TestConfig)

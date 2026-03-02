import torch
import torch.nn as nn
from .tcn_model import TemporalConvNet

from config import cfg

INPUT_DIM = 3   # x, y, z coordinates
GOAL_DIM = 3    # x, y, z goal
NUM_INTENTS = 17  # intent categories 0-16


class GoalPredictor(nn.Module):
    def __init__(self, input_dim=INPUT_DIM, num_channels=None, intent_dim=None, goal_dim=GOAL_DIM, num_intents=NUM_INTENTS, num_gmm_components=None):
        super(GoalPredictor, self).__init__()

        num_channels = num_channels or cfg.model.num_channels
        intent_dim = intent_dim or cfg.model.intent_dim
        num_gmm_components = num_gmm_components or cfg.model.num_gmm_components

        # TCN for trajectory encoding
        self.trajectory_encoder = TemporalConvNet(
            num_inputs=input_dim,
            num_channels=num_channels,
            kernel_size=cfg.model.kernel_size,
            dropout=cfg.model.dropout
        )

        # Intent embedding layer (0-16 intents)
        self.intent_embedding = nn.Embedding(num_intents, intent_dim)

        # Feature fusion and goal prediction
        tcn_output_dim = num_channels[-1]  # Last channel size from TCN
        fused_dim = tcn_output_dim + intent_dim
        h1, h2 = cfg.model.mlp_hidden_dims

        self.mlp_body = nn.Sequential(
            nn.Linear(fused_dim, h1),
            nn.ReLU(),
            nn.Dropout(cfg.model.dropout),
            nn.Linear(h1, h2),
            nn.ReLU()
        )

        # --- Create three separate heads for GMM parameters ---
        hidden_dim = h2

        # Predicts the means for each of the K components
        self.mean_head = nn.Linear(hidden_dim, num_gmm_components * goal_dim)

        # Predicts the log variance for stability
        self.log_var_head = nn.Linear(hidden_dim, num_gmm_components * goal_dim)

        # Predicts the mixing weights (as logits)
        self.pi_head = nn.Linear(hidden_dim, num_gmm_components)

        self.num_components = num_gmm_components
        self.goal_dim = goal_dim


    def forward(self, obs_traj, intent_labels):
        """
        Forward pass for goal prediction

        Args:
            obs_traj: (obs_len, num_agents, 3) - observed absolute trajectories
            intent_labels: (num_agents,) - discrete intent labels (0-16)

        Returns:
            goal_pred: (num_agents, 3) - predicted goal positions
        """
        obs_len, num_agents, input_dim = obs_traj.shape

        # Reshape for TCN: (num_agents, input_dim, obs_len)
        traj_input = obs_traj.permute(1, 2, 0)

        # Encode trajectories through TCN
        traj_features = self.trajectory_encoder(traj_input)  # (num_agents, num_channels[-1], obs_len)

        # Global average pooling over time dimension
        traj_features = traj_features.mean(dim=2)  # (num_agents, num_channels[-1])

        # Embed intent labels
        intent_features = self.intent_embedding(intent_labels)  # (num_agents, intent_dim)

        # Concatenate trajectory and intent features
        fused_features = torch.cat([traj_features, intent_features], dim=1)  # (num_agents, fused_dim)

        # Pass fused features through the shared MLP body
        shared_features = self.mlp_body(fused_features)

        # Get GMM parameters from each head
        means = self.mean_head(shared_features).view(-1, self.num_components, self.goal_dim)
        log_vars = self.log_var_head(shared_features).view(-1, self.num_components, self.goal_dim)
        pi_logits = self.pi_head(shared_features)

        return pi_logits, means, log_vars


class TrajectoryOnlyGoalPredictor(nn.Module):
    """
    Goal predictor that uses only trajectory information (no intent labels)
    """
    def __init__(self, input_dim=INPUT_DIM, num_channels=None, goal_dim=GOAL_DIM, num_gmm_components=None):
        super(TrajectoryOnlyGoalPredictor, self).__init__()

        num_channels = num_channels or cfg.model.num_channels
        num_gmm_components = num_gmm_components or cfg.model.num_gmm_components

        # TCN for trajectory encoding
        self.trajectory_encoder = TemporalConvNet(
            num_inputs=input_dim,
            num_channels=num_channels,
            kernel_size=cfg.model.kernel_size,
            dropout=cfg.model.dropout
        )

        # No intent embedding - only trajectory features
        tcn_output_dim = num_channels[-1]  # Last channel size from TCN
        h1, h2 = cfg.model.mlp_hidden_dims

        self.mlp_body = nn.Sequential(
            nn.Linear(tcn_output_dim, h1),
            nn.ReLU(),
            nn.Dropout(cfg.model.dropout),
            nn.Linear(h1, h2),
            nn.ReLU()
        )

        hidden_dim = h2

        # Predicts the means for each of the K components
        self.mean_head = nn.Linear(hidden_dim, num_gmm_components * goal_dim)

        # Predicts the log variance
        self.log_var_head = nn.Linear(hidden_dim, num_gmm_components * goal_dim)

        # Predicts the mixing weights (as logits)
        self.pi_head = nn.Linear(hidden_dim, num_gmm_components)

        self.num_components = num_gmm_components
        self.goal_dim = goal_dim


    def forward(self, obs_traj, intent_labels=None):
        """
        Forward pass for goal prediction using only trajectory information

        Args:
            obs_traj: (obs_len, num_agents, 3) - observed absolute trajectories
            intent_labels: Ignored (for compatibility with regular GoalPredictor)

        Returns:
            pi_logits, means, log_vars: GMM parameters
        """
        obs_len, num_agents, input_dim = obs_traj.shape

        # Reshape for TCN: (num_agents, input_dim, obs_len)
        traj_input = obs_traj.permute(1, 2, 0)

        # Encode trajectories through TCN
        traj_features = self.trajectory_encoder(traj_input)  # (num_agents, num_channels[-1], obs_len)

        # Global average pooling over time dimension
        traj_features = traj_features.mean(dim=2)  # (num_agents, num_channels[-1])

        # Pass trajectory features through the MLP body (no intent fusion)
        shared_features = self.mlp_body(traj_features)

        # Get GMM parameters from each head
        means = self.mean_head(shared_features).view(-1, self.num_components, self.goal_dim)
        log_vars = self.log_var_head(shared_features).view(-1, self.num_components, self.goal_dim)
        pi_logits = self.pi_head(shared_features)

        return pi_logits, means, log_vars

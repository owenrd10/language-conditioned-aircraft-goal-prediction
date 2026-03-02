import torch
from model.utils import TrajectoryDataset, seq_collate, loss_func, load_model_checkpoint
from model.goal_predictor import GoalPredictor
from model.loss import gmm_loss
from config import cfg
from torch.utils.data import DataLoader
from tqdm import tqdm
import pandas as pd
import numpy as np
import argparse

# model = GoalPredictor(input_dim=3, num_channels=[64, 128], intent_dim=32, goal_dim=3)
# model.load_state_dict(torch.load("best_model.pt",weights_only=False))

checkpoint = torch.load(cfg.paths.checkpoint_save, map_location='cpu', weights_only=False)

# Get model config from checkpoint
model_config = checkpoint.get('model_config', {})

model = GoalPredictor(
    input_dim=model_config.get('input_dim', 3),
    num_channels=model_config.get('num_channels', cfg.model.num_channels),
    intent_dim=model_config.get('intent_dim', cfg.model.intent_dim),
    goal_dim=model_config.get('goal_dim', 3),
    num_intents=model_config.get('num_intents', 17),
    num_gmm_components=model_config.get('num_gmm_components', cfg.model.num_gmm_components)
)

model.load_state_dict(checkpoint['model_state_dict'])
print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")

device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)

parser = argparse.ArgumentParser(description="Goal Estimator Test Script")
parser.add_argument('--intent_csv_path', type=str, required=False, help='Path to intent CSV file')
parser.add_argument('--dataset_path', type=str, required=False, help='Path to processed test dataset')
parser.add_argument('--use_iqr', action='store_true', default=True, help='Use IQR instead of standard deviation (default: True)')
parser.add_argument('--use_std', dest='use_iqr', action='store_false', help='Use standard deviation instead of IQR')
args = parser.parse_args()

intent_csv_path = args.intent_csv_path or cfg.paths.intent_csv
dataset_test = TrajectoryDataset(
    args.dataset_path or cfg.paths.test_data,
    obs_len=cfg.dataset.obs_len,
    pred_len=cfg.dataset.pred_len,
    skip=1,
    step=cfg.dataset.step,
    time_delta_threshold_minutes=cfg.dataset.time_delta_threshold_minutes,
    intent_csv_path=intent_csv_path
)
loader_test = DataLoader(dataset_test, batch_size=cfg.test.batch_size, shuffle=False, collate_fn=seq_collate, num_workers=4)
print("# of test samples:", len(dataset_test))

model.eval()
test_loss = 0.0

results_data = []

with torch.no_grad():
    for batch in tqdm(loader_test, desc="Processing test data"):
        obs_traj, pred_traj, _, _, context, intent_labels, time_delta_features, _ = batch

        obs_traj = obs_traj.to(device).float()
        pred_traj = pred_traj.to(device).float()
        intent_labels = intent_labels.to(device).long()
        time_delta_features = time_delta_features.to(device).float()
        num_agents = obs_traj.shape[1]

        pi_logits, means, log_vars = model(obs_traj, intent_labels)
        goal_gt = pred_traj[-1]

        loss = gmm_loss(pi_logits, means, log_vars, goal_gt)
        test_loss += loss.item()

        # FDE (Final Displacement Error) calculation
        # Expand dims for broadcasting: goal_gt becomes (batch, 1, 3)
        # means is (batch, num_components, 3)
        distances = torch.norm(means - goal_gt.unsqueeze(1), dim=2)

        # Find the minimum distance for each sample in the batch
        min_distances, _ = torch.min(distances, dim=1)

        # Calculate standard deviation of FDE across GMM components for each agent
        fde_std_per_agent = torch.std(distances, dim=1)  # (num_agents,)

        # Sampled FDE: Sample from GMM and find closest to ground truth
        pi = torch.softmax(pi_logits, dim=1)  # (num_agents, num_components)
        vars_diag = torch.exp(log_vars)  # (num_agents, num_components, 3)

        # Create GMM using MixtureSameFamily
        mix = torch.distributions.Categorical(probs=pi)
        comp = torch.distributions.Independent(
            torch.distributions.Normal(means, torch.sqrt(vars_diag + 1e-9)), 1
        )
        gmm = torch.distributions.MixtureSameFamily(mix, comp)

        # Sample points from GMM for each agent
        samples = gmm.sample((cfg.test.num_gmm_samples,))  # (num_samples, num_agents, 3)

        # Calculate distances from samples to ground truth for each agent
        sample_distances = torch.norm(samples - goal_gt.unsqueeze(0), dim=2)  # (num_samples, num_agents)

        # Find minimum distance for each agent
        min_sampled_distances, _ = torch.min(sample_distances, dim=0)  # (num_agents,)
        sampled_fde_np = min_sampled_distances.cpu().numpy()
        sampled_fde_std_per_agent = torch.std(sample_distances, dim=0)  # (num_agents,)
        sampled_fde_std_np = sampled_fde_std_per_agent.cpu().numpy()

        intent_labels_np = intent_labels.cpu().numpy()
        time_delta_np = time_delta_features.cpu().numpy()
        fde_np = min_distances.cpu().numpy()
        fde_std_np = fde_std_per_agent.cpu().numpy()

        # Get the best predicted goals (closest to ground truth)
        best_component_indices = torch.argmin(distances, dim=1)  # (num_agents,)
        predicted_goals_np = means[torch.arange(num_agents), best_component_indices].cpu().numpy()  # (num_agents, 3)
        true_goals_np = goal_gt.cpu().numpy()  # (num_agents, 3)

        # Collect data for each agent in the batch
        for i in range(num_agents):
            results_data.append({
                'intent_label': int(intent_labels_np[i]),
                'time_delta_minutes': float(time_delta_np[i]),
                'final_displacement_error': float(fde_np[i]),
                'fde_sampled': float(sampled_fde_np[i]),
                'fde_std_across_components': float(fde_std_np[i]),
                'fde_sampled_std_across_samples': float(sampled_fde_std_np[i]),
                'predicted_goal': tuple(predicted_goals_np[i].astype(float)),
                'true_goal': tuple(true_goals_np[i].astype(float))
            })

results_df = pd.DataFrame(results_data)

results_df['intent_label'] = results_df['intent_label'].astype('int64')
results_df['time_delta_minutes'] = results_df['time_delta_minutes'].astype('float64')
results_df['final_displacement_error'] = results_df['final_displacement_error'].astype('float64')
results_df['fde_sampled'] = results_df['fde_sampled'].astype('float64')
results_df['fde_std_across_components'] = results_df['fde_std_across_components'].astype('float64')

csv_filename = cfg.paths.test_results
results_df.to_csv(csv_filename, index=False)

print(f"\nResults saved to {csv_filename}")
print(f"Total predictions: {len(results_df)}")

# overall statistics
avg_test_loss = test_loss / len(loader_test)
avg_test_fde = results_df['final_displacement_error'].mean()
avg_sampled_fde = results_df['fde_sampled'].mean()

if args.use_iqr:
    # Calculate IQR (interquartile range) but keep same variable names for compatibility
    q75_oracle = results_df['final_displacement_error'].quantile(0.75)
    q25_oracle = results_df['final_displacement_error'].quantile(0.25)
    std_test_fde = q75_oracle - q25_oracle

    q75_sampled = results_df['fde_sampled'].quantile(0.75)
    q25_sampled = results_df['fde_sampled'].quantile(0.25)
    std_sampled_fde = q75_sampled - q25_sampled

    spread_type = "IQR"
else:
    std_test_fde = results_df['final_displacement_error'].std()
    std_sampled_fde = results_df['fde_sampled'].std()
    spread_type = "std"

print(f"Average Test Loss: {avg_test_loss:.4f}")
print(f"Average Test FDE (oracle): {avg_test_fde:.4f} ± {std_test_fde:.4f} ({spread_type})")
print(f"Average Test FDE (sampled): {avg_sampled_fde:.4f} ± {std_sampled_fde:.4f} ({spread_type})")

q25_fde = results_df['final_displacement_error'].quantile(0.25)
q75_fde = results_df['final_displacement_error'].quantile(0.75)
print(f"25th percentile FDE: {q25_fde:.4f}")
print(f"75th percentile FDE: {q75_fde:.4f}")

print(f"\nDataFrame info:")
print(results_df.info())
print(f"\nFirst few rows:")
print(results_df.head())

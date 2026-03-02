from model.utils import TrajectoryDataset, seq_collate, loss_func
from model.goal_predictor import GoalPredictor
from config import cfg

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from torch.utils.data import DataLoader
from model.loss import gmm_loss

def train_goal_predictor(model, loader_train, loader_test, num_epochs=20, lr=1e-3, device="cuda", random_intent_labels=False, early_stopping_patience=10, early_stopping_tolerance=1e-4, save_model_path=None, use_iqr=True, return_raw_data=False):
    model = model.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg.train.weight_decay)
    warmup_epochs = cfg.train.warmup_epochs

    # Cosine annealing with warmup
    scheduler1 = optim.lr_scheduler.LinearLR(optimizer, start_factor=cfg.train.warmup_start_factor, end_factor=1.0, total_iters=warmup_epochs)
    scheduler2 = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs-warmup_epochs, eta_min=lr*cfg.train.cosine_eta_min_factor)
    scheduler = optim.lr_scheduler.SequentialLR(optimizer, schedulers=[scheduler1, scheduler2], milestones=[warmup_epochs])

    # Early stopping variables
    best_fde = float('inf')
    patience_counter = 0

    epoch_progress = tqdm(range(num_epochs), desc="Training Progress")

    for epoch in epoch_progress:
        model.train()
        train_loss = 0.0

        for batch in loader_train:
            obs_traj, pred_traj, _, _, context, intent_labels, _, _ = batch

            obs_traj = obs_traj.to(device).float()
            pred_traj = pred_traj.to(device).float()
            intent_labels = intent_labels.to(device).long()
            num_agents = obs_traj.shape[1]

            if random_intent_labels:
                intent_labels = torch.randint(0, 17, (num_agents,), device=device)
                intent_labels = intent_labels.long()

            # Forward pass
            pi_logits, means, log_vars = model(obs_traj, intent_labels)

            # Ground truth = final position of relative trajectory
            goal_gt = pred_traj[-1]

            loss = gmm_loss(pi_logits, means, log_vars, goal_gt)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.train.gradient_clip_max_norm)
            optimizer.step()

            train_loss += loss.item()

        avg_train_loss = train_loss / len(loader_train)

        model.eval()
        test_loss = 0.0
        fde_oracle_values = []
        fde_sampled_values = []
        raw_data = [] if return_raw_data else None
        with torch.no_grad():
            for batch in loader_test:
                obs_traj, pred_traj, _, _, context, intent_labels, time_delta_features, _ = batch
                obs_traj = obs_traj.to(device).float()
                pred_traj = pred_traj.to(device).float()
                intent_labels = intent_labels.to(device).long()
                num_agents = obs_traj.shape[1]

                if random_intent_labels:
                    intent_labels = torch.randint(0, 17, (num_agents,), device=device)
                    intent_labels = intent_labels.long()

                pi_logits, means, log_vars = model(obs_traj, intent_labels)
                goal_gt = pred_traj[-1]

                loss = gmm_loss(pi_logits, means, log_vars, goal_gt)
                test_loss += loss.item()

                # Oracle FDE (Final Displacement Error) calculation
                # Expand dims for broadcasting: goal_gt becomes (batch, 1, 3)
                # means is (batch, num_components, 3)
                distances = torch.norm(means - goal_gt.unsqueeze(1), dim=2)

                # Find the minimum distance for each sample in the batch
                min_distances, _ = torch.min(distances, dim=1)
                fde_oracle_values.extend(min_distances.cpu().numpy())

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
                fde_sampled_values.extend(min_sampled_distances.cpu().numpy())

                if return_raw_data:
                    # Calculate FDE std per agent
                    fde_std_per_agent = torch.std(distances, dim=1)  # (num_agents,)
                    sampled_fde_std_per_agent = torch.std(sample_distances, dim=0)  # (num_agents,)

                    # Get the best predicted goals (closest to ground truth)
                    best_component_indices = torch.argmin(distances, dim=1)  # (num_agents,)
                    predicted_goals_np = means[torch.arange(num_agents), best_component_indices].cpu().numpy()  # (num_agents, 3)
                    true_goals_np = goal_gt.cpu().numpy()  # (num_agents, 3)

                    # Convert to numpy for processing
                    intent_labels_np = intent_labels.cpu().numpy()
                    time_delta_np = time_delta_features.cpu().numpy()
                    fde_np = min_distances.cpu().numpy()
                    fde_std_np = fde_std_per_agent.cpu().numpy()
                    sampled_fde_np = min_sampled_distances.cpu().numpy()
                    sampled_fde_std_np = sampled_fde_std_per_agent.cpu().numpy()

                    # Collect data for each agent in the batch
                    for i in range(num_agents):
                        raw_data.append({
                            'intent_label': int(intent_labels_np[i]),
                            'time_delta_minutes': float(time_delta_np[i]),
                            'final_displacement_error': float(fde_np[i]),
                            'fde_sampled': float(sampled_fde_np[i]),
                            'fde_std_across_components': float(fde_std_np[i]),
                            'fde_sampled_std_across_samples': float(sampled_fde_std_np[i]),
                            'predicted_goal': tuple(predicted_goals_np[i].astype(float)),
                            'true_goal': tuple(true_goals_np[i].astype(float))
                        })

        avg_test_loss = test_loss / len(loader_test)

        # Calculate FDE statistics
        fde_oracle_values = torch.tensor(fde_oracle_values)
        fde_sampled_values = torch.tensor(fde_sampled_values)

        avg_test_fde_oracle = fde_oracle_values.mean().item()
        avg_test_fde_sampled = fde_sampled_values.mean().item()

        if use_iqr:
            # Calculate IQR (interquartile range) but keep same variable names for compatibility
            q75_oracle, q25_oracle = torch.quantile(fde_oracle_values, torch.tensor([0.75, 0.25]))
            q75_sampled, q25_sampled = torch.quantile(fde_sampled_values, torch.tensor([0.75, 0.25]))
            std_test_fde_oracle = (q75_oracle - q25_oracle).item()
            std_test_fde_sampled = (q75_sampled - q25_sampled).item()
        else:
            # Use standard deviation
            std_test_fde_oracle = fde_oracle_values.std().item()
            std_test_fde_sampled = fde_sampled_values.std().item()

        scheduler.step()

        # Early stopping check
        if avg_test_fde_sampled < best_fde - early_stopping_tolerance:
            # Significant improvement (magnitude > tolerance) - reset patience counter
            best_fde = avg_test_fde_sampled
            patience_counter = 0
        else:
            # No significant improvement, update best_fde, but still increment patience counter
            if avg_test_fde_sampled < best_fde:
                best_fde = avg_test_fde_sampled
            patience_counter += 1

        spread_type = "IQR" if use_iqr else "std"
        epoch_progress.set_description(
            f"Epoch {epoch+1}/{num_epochs} | Train: {avg_train_loss:.4f} | Test: {avg_test_loss:.4f} | FDE_oracle: {avg_test_fde_oracle:.4f}±{std_test_fde_oracle:.4f}({spread_type}) | FDE_sampled: {avg_test_fde_sampled:.4f}±{std_test_fde_sampled:.4f}({spread_type}) | Best: {best_fde:.4f} | Patience: {patience_counter}/{early_stopping_patience}"
        )

        # Early stopping
        if patience_counter >= early_stopping_patience:
            print(f"\nEarly stopping at epoch {epoch+1}. Best FDE: {best_fde:.4f}")
            break

    # Save the best model
    if save_model_path is not None: torch.save(model.state_dict(), save_model_path)

    if return_raw_data:
        return avg_train_loss, avg_test_loss, avg_test_fde_oracle, std_test_fde_oracle, avg_test_fde_sampled, std_test_fde_sampled, raw_data
    else:
        return avg_train_loss, avg_test_loss, avg_test_fde_oracle, std_test_fde_oracle, avg_test_fde_sampled, std_test_fde_sampled

if __name__ == "__main__":
    model = GoalPredictor()

    dataset_kwargs = dict(
        obs_len=cfg.dataset.obs_len,
        pred_len=cfg.dataset.pred_len,
        skip=1,
        step=cfg.dataset.step,
        time_delta_threshold_minutes=cfg.dataset.time_delta_threshold_minutes,
        intent_csv_path=cfg.paths.intent_csv,
    )
    dataset_train = TrajectoryDataset(cfg.paths.train_data, **dataset_kwargs)
    dataset_test = TrajectoryDataset(cfg.paths.test_data, **dataset_kwargs)

    loader_train = DataLoader(dataset_train, batch_size=cfg.train.batch_size, shuffle=True, collate_fn=seq_collate, num_workers=4)
    loader_test = DataLoader(dataset_test, batch_size=cfg.train.batch_size, shuffle=False, collate_fn=seq_collate, num_workers=4)

    train_goal_predictor(
        model=model,
        loader_train=loader_train,
        loader_test=loader_test,
        num_epochs=cfg.train.num_epochs,
        lr=cfg.train.lr,
        early_stopping_patience=cfg.train.early_stopping_patience,
        device="cuda" if torch.cuda.is_available() else "cpu",
        save_model_path=cfg.paths.checkpoint_save,
    )

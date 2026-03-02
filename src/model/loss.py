import torch.distributions as D
import torch

def gmm_loss(pi_logits, means, log_vars, target_goals, entropy_weight=0.1):
    """
    Calculates the Negative Log-Likelihood for a GMM.

    Args:
        pi_logits: (batch_size, num_components) - Mixing coefficient logits.
        means: (batch_size, num_components, goal_dim) - Means of components.
        log_vars: (batch_size, num_components, goal_dim) - Log variances.
        target_goals: (batch_size, goal_dim) - The ground truth goals.
        entropy_weight: Weight for the entropy regularization term.
    """
    # Create the mixture distribution
    mix = D.Categorical(logits=pi_logits)

    # Create the component distributions
    variances = torch.exp(log_vars) + 1e-5
    comp = D.Independent(D.Normal(loc=means, scale=torch.sqrt(variances)), 1)

    # The full GMM
    gmm = D.MixtureSameFamily(mix, comp)

    # Calculate the negative log probability of the ground truth goals
    nll_loss = -gmm.log_prob(target_goals).mean()

    pi = torch.softmax(pi_logits, dim=-1)
    pi_entropy = -(pi * pi.clamp_min(1e-8).log()).sum(dim=-1).mean()
    return nll_loss - entropy_weight * pi_entropy

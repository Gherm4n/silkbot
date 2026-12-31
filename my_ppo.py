"""Pure PyTorch PPO for the Silksong MultiDiscrete policy."""
import math
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, action_dims, state_dim=186):
        super().__init__()
        self.action_dims = tuple(action_dims)
        self.state_dim = state_dim
        self.state_branch = nn.Sequential(
            nn.Linear(state_dim, 256), nn.ReLU(), nn.LayerNorm(256),
            nn.Linear(256, 128), nn.ReLU(),
        )
        self.ray_branch = nn.Sequential(
            nn.Linear(obs_dim - state_dim, 256), nn.ReLU(), nn.LayerNorm(256),
            nn.Linear(256, 128), nn.ReLU(),
        )
        self.shared = nn.Sequential(
            nn.Linear(256, 256), nn.ReLU(), nn.LayerNorm(256),
            nn.Linear(256, 256), nn.ReLU(),
        )
        self.actor = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, sum(action_dims)),
        )
        self.critic = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 1),
        )
        # SB3 orthogonal initialization, including the feature extractor.
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=math.sqrt(2))
                nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)

    def features(self, obs):
        state = self.state_branch(obs[..., :self.state_dim])
        rays = self.ray_branch(obs[..., self.state_dim:])
        return self.shared(torch.cat((state, rays), dim=-1))

    def get_value(self, obs):
        return self.critic(self.features(obs)).squeeze(-1)

    def get_action_and_value(self, obs, action=None):
        features = self.features(obs)
        logits = self.actor(features)
        dists = [Categorical(logits=x) for x in
                 torch.split(logits, self.action_dims, dim=-1)]
        if action is None:
            action = torch.stack([d.sample() for d in dists], dim=-1)
        log_prob = torch.stack([d.log_prob(action[..., i])
                                for i, d in enumerate(dists)], dim=-1).sum(-1)
        entropy = torch.stack([d.entropy() for d in dists], dim=-1).sum(-1)
        value = self.critic(features).squeeze(-1)
        return action, log_prob, entropy, value


class RewardNormalizer:
    """SB3-style running variance of discounted raw returns; no obs normalization."""
    def __init__(self, num_envs, gamma=0.99, clip=10.0, epsilon=1e-8):
        self.gamma = gamma
        self.clip = clip
        self.epsilon = epsilon
        self.mean = 0.0
        self.var = 1.0
        self.count = 1e-4
        self.discounted_returns = np.zeros(num_envs, dtype=np.float64)

    def __call__(self, rewards, dones):
        rewards = np.asarray(rewards, dtype=np.float64)
        self.discounted_returns = self.gamma * self.discounted_returns + rewards
        # Parallel running mean/variance (population variance).
        batch = self.discounted_returns
        n = batch.size
        delta = float(batch.mean()) - self.mean
        total = self.count + n
        m2 = (self.var * self.count + float(batch.var()) * n
              + delta**2 * self.count * n / total)
        self.mean += delta * n / total
        self.var = m2 / total
        self.count = total
        normalized = np.clip(rewards / np.sqrt(self.var + self.epsilon),
                             -self.clip, self.clip).astype(np.float32)
        self.discounted_returns[np.asarray(dones, dtype=bool)] = 0.0
        return normalized

    def state_dict(self):
        return dict(mean=self.mean, var=self.var, count=self.count,
                    gamma=self.gamma, clip=self.clip, epsilon=self.epsilon)

    def load_state_dict(self, state):
        for key in ('mean', 'var', 'count', 'gamma', 'clip', 'epsilon'):
            setattr(self, key, float(state[key]))
        # A resumed run starts fresh episodes; never carry old episode returns.
        self.discounted_returns.fill(0.0)


@torch.no_grad()
def compute_gae(rewards, values, dones, next_value, gamma=0.99, gae_lambda=0.95):
    advantages = torch.zeros_like(rewards)
    last_gae = torch.zeros_like(next_value)
    for t in reversed(range(rewards.shape[0])):
        next_v = next_value if t == rewards.shape[0] - 1 else values[t + 1]
        mask = 1.0 - dones[t]
        delta = rewards[t] + gamma * mask * next_v - values[t]
        last_gae = delta + gamma * gae_lambda * mask * last_gae
        advantages[t] = last_gae
    return advantages, advantages + values


def ppo_update(agent, optimizer, obs, actions, old_log_probs, advantages,
               returns, values, minibatch_size=512, update_epochs=4,
               clip_coef=0.1, ent_coef=0.03, vf_coef=0.5, max_grad_norm=0.3):
    b_obs = obs.reshape(-1, obs.shape[-1]).detach()
    b_actions = actions.reshape(-1, actions.shape[-1]).detach()
    b_log_probs = old_log_probs.reshape(-1).detach()
    b_advantages = advantages.reshape(-1).detach()
    b_returns = returns.reshape(-1).detach()
    b_values = values.reshape(-1).detach()
    metrics = {k: [] for k in ('policy_loss', 'value_loss', 'entropy_loss',
                               'entropy', 'loss', 'approx_kl', 'clip_fraction')}
    for _ in range(update_epochs):
        indices = torch.randperm(len(b_obs), device=b_obs.device)
        for start in range(0, len(b_obs), minibatch_size):
            idx = indices[start:start + minibatch_size]
            _, new_log_probs, entropy, new_values = agent.get_action_and_value(
                b_obs[idx], b_actions[idx])
            log_ratio = new_log_probs - b_log_probs[idx]
            ratio = log_ratio.exp()
            adv = b_advantages[idx]
            if adv.numel() > 1:
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            policy_loss = -torch.minimum(
                ratio * adv, ratio.clamp(1-clip_coef, 1+clip_coef) * adv).mean()
            value_loss = (new_values - b_returns[idx]).square().mean()
            entropy_loss = -entropy.mean()
            loss = policy_loss + vf_coef * value_loss + ent_coef * entropy_loss
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite PPO loss')
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm,
                                     error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                approx_kl = ((ratio - 1) - log_ratio).mean()
                clip_fraction = ((ratio - 1).abs() > clip_coef).float().mean()
                for key, val in zip(metrics, (policy_loss, value_loss, entropy_loss,
                                              entropy.mean(), loss, approx_kl, clip_fraction)):
                    metrics[key].append(val.item())
    result = {k: sum(v)/len(v) for k, v in metrics.items()}
    var = b_returns.var(unbiased=False)
    result['explained_variance'] = (float('nan') if var.item() == 0 else
        (1 - (b_returns - b_values).var(unbiased=False)/var).item())
    result['optimizer_steps'] = len(metrics['loss'])
    return result

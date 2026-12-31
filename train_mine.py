from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / '.env')

import argparse
import copy
from collections import deque
from datetime import datetime
import time
import uuid
import numpy as np
import torch
from my_ppo import ActorCritic, RewardNormalizer, compute_gae, ppo_update

GAMMA = 0.99
ACTION_DIMS = (3, 3, 2, 2, 2, 2, 2, 2)


def make_env(i):
    def thunk():
        from silksong.env import SilksongBossEnv
        return SilksongBossEnv(id=i + 1, time_scale=4.0, nofx=True)
    return thunk


def make_vector_env(n):
    import gymnasium as gym
    factories = [make_env(i) for i in range(n)]
    mode = gym.vector.AutoresetMode.SAME_STEP
    if n == 1:
        return gym.vector.SyncVectorEnv(factories, autoreset_mode=mode)
    return gym.vector.AsyncVectorEnv(factories, context='spawn', autoreset_mode=mode)


def unbatch_info(info, i):
    """Gymnasium vector info is a nested dict of arrays with boolean masks."""
    result = {}
    for key, value in info.items():
        if key.startswith('_'):
            continue
        mask = info.get('_' + key)
        if mask is not None and not mask[i]:
            continue
        result[key] = unbatch_info(value, i) if isinstance(value, dict) else value[i]
    return result


@torch.no_grad()
def collect_rollout(envs, agent, obs, num_steps, normalizer, device,
                    print_first_info=False):
    n = envs.num_envs
    obs_buffer = torch.empty((num_steps, n, obs.shape[-1]), device=device)
    actions = torch.empty((num_steps, n, len(agent.action_dims)),
                          dtype=torch.long, device=device)
    log_probs, rewards, dones, values = [torch.empty((num_steps, n), device=device)
                                         for _ in range(4)]
    episodes = []
    printed = False
    for t in range(num_steps):
        x = torch.as_tensor(obs, dtype=torch.float32, device=device)
        obs_buffer[t] = x
        action, log_prob, _, value = agent.get_action_and_value(x)
        actions[t], log_probs[t], values[t] = action, log_prob, value
        obs, raw_rewards, terminated, truncated, info = envs.step(action.cpu().numpy())
        done = np.logical_or(terminated, truncated)
        # SB3 normalizes the raw reward BEFORE adding the truncation bootstrap.
        r = (normalizer(raw_rewards, done) if normalizer is not None
             else np.asarray(raw_rewards, dtype=np.float32).copy())
        if done.any():
            if print_first_info and not printed:
                print('First vector episode-end info:', info, flush=True)
                printed = True
            for i in np.flatnonzero(done):
                item = unbatch_info(info, i)
                if 'final_info' not in item:
                    raise RuntimeError('Missing final_info; check SAME_STEP autoreset')
                episodes.append(item['final_info'])
                if truncated[i] and not terminated[i]:
                    # obs[i] is already the RESET observation, not the final one.
                    if 'final_obs' not in item:
                        raise RuntimeError('Missing final_obs for truncation')
                    final_obs = torch.as_tensor(item['final_obs'], dtype=torch.float32,
                                                device=device).unsqueeze(0)
                    r[i] += GAMMA * agent.get_value(final_obs).item()
        rewards[t] = torch.as_tensor(r, device=device)
        dones[t] = torch.as_tensor(done, dtype=torch.float32, device=device)
    return obs_buffer, actions, log_probs, rewards, dones, values, obs, episodes, printed


def snapshot(agent, optimizer, normalizer, global_step, updates, history, total_episodes):
    # A consistent snapshot at the last completed PPO update. On Ctrl+C during
    # collection/update we discard the partial iteration rather than save mixed state.
    return dict(model=copy.deepcopy(agent.state_dict()),
                optimizer=copy.deepcopy(optimizer.state_dict()),
                reward_normalizer=None if normalizer is None else normalizer.state_dict(),
                global_step=global_step, updates=updates,
                episode_history=copy.deepcopy(list(history)), total_episodes=total_episodes,
                action_dims=list(agent.action_dims), architecture='two_branch_v1')


def save_checkpoint(state, directory, reason):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'ppo_{state["global_step"]}_steps_{reason}_{uuid.uuid4().hex[:8]}.pt'
    tmp = path.with_suffix('.tmp')
    torch.save(state, tmp)
    tmp.replace(path)
    print(f'Checkpoint: {path}', flush=True)
    return path


def log_metrics(writer, diagnostics, history, step, sps, total_episodes):
    for key, value in diagnostics.items():
        writer.add_scalar(f'train/{key}', value, step)
    tags = {'rollout/ep_rew_mean': 'episode_reward',
            'rollout/ep_len_mean': 'total_steps',
            'episode/attack_count_mean': 'attack_count',
            'episode/hurt_count_mean': 'hurt_count',
            'episode/heal_count_mean': 'heal_count',
            'episode/lowest_boss_hp_mean': 'lowest_boss_hp'}
    for tag, key in tags.items():
        values = [float(item[key]) for item in history if key in item]
        if values:
            writer.add_scalar(tag, sum(values)/len(values), step)
    writer.add_scalar('time/sps', sps, step)
    writer.add_scalar('rollout/total_episodes', total_episodes, step)
    writer.flush()

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--n_envs', type=int, default=3)
    p.add_argument('--num_steps', type=int, default=2048)
    p.add_argument('--total_steps', type=int, default=10_000_000)
    p.add_argument('--minibatch_size', type=int, default=512)
    p.add_argument('--save_every', type=int, default=30_000)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--no_reward_norm', action='store_true')
    p.add_argument('--print_first_info', action='store_true')
    args = p.parse_args()
    if min(args.n_envs, args.num_steps, args.total_steps, args.save_every) < 1 or args.minibatch_size < 2:
        p.error('Use positive sizes and minibatch_size >= 2')
    return args


def main():
    from torch.utils.tensorboard import SummaryWriter
    from silksong.constants import OBSERVATION_DIM, STATE_DIM
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu')
                          if args.device == 'auto' else args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    agent = ActorCritic(OBSERVATION_DIM, ACTION_DIMS, STATE_DIM).to(device)
    optimizer = torch.optim.Adam(agent.parameters(), lr=5e-4, eps=1e-5)
    normalizer = None if args.no_reward_norm else RewardNormalizer(args.n_envs, GAMMA)
    step = updates = total_episodes = 0
    history = deque(maxlen=100)
    if args.checkpoint:
        # Only load checkpoints you trust; our snapshots include episode metadata.
        state = torch.load(args.checkpoint, map_location=device, weights_only=False)
        if state['architecture'] != 'two_branch_v1' or tuple(state['action_dims']) != ACTION_DIMS:
            raise ValueError('Checkpoint architecture/action space mismatch')
        agent.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        if (normalizer is None) != (state['reward_normalizer'] is None):
            raise ValueError('Resume with the same reward normalization setting')
        if normalizer is not None:
            normalizer.load_state_dict(state['reward_normalizer'])
        step, updates = state['global_step'], state['updates']
        history.extend(state['episode_history'])
        total_episodes = state['total_episodes']
    run = datetime.now().strftime('my_ppo_%Y%m%d_%H%M%S_') + uuid.uuid4().hex[:6]
    directory = Path('models') / run
    writer = SummaryWriter(str(Path('logs') / run))
    envs = None
    committed = snapshot(agent, optimizer, normalizer, step, updates, history, total_episodes)
    next_save = (step // args.save_every + 1) * args.save_every
    start_step = step
    show_info = args.print_first_info
    try:
        if step >= args.total_steps:
            print('Checkpoint already reached requested total_steps.')
            return
        envs = make_vector_env(args.n_envs)
        obs, _ = envs.reset(seed=args.seed)
        start_time = time.monotonic()
        print(f'Run: {run} | device: {device} | start step: {step}', flush=True)
        while step < args.total_steps:
            ob, ac, lp, rw, dn, val, obs, episodes, printed = collect_rollout(
                envs, agent, obs, args.num_steps, normalizer, device, show_info)
            if printed:
                show_info = False
            with torch.no_grad():
                next_value = agent.get_value(torch.as_tensor(obs, dtype=torch.float32, device=device))
                adv, ret = compute_gae(rw, val, dn, next_value)
            diagnostics = ppo_update(agent, optimizer, ob, ac, lp, adv, ret, val,
                                     minibatch_size=args.minibatch_size)
            step += args.num_steps * args.n_envs
            updates += 1
            history.extend(episodes)
            total_episodes += len(episodes)
            committed = snapshot(agent, optimizer, normalizer, step, updates, history, total_episodes)
            sps = (step - start_step) / max(time.monotonic() - start_time, 1e-8)
            log_metrics(writer, diagnostics, history, step, sps, total_episodes)
            for info in episodes:
                print('Episode:', {k: info.get(k) for k in ('episode_reward', 'total_steps', 'attack_count', 'lowest_boss_hp')})
            print(f'Update {updates} | steps {step}/{args.total_steps} | '
                  f'KL {diagnostics["approx_kl"]:.5f} | clip {diagnostics["clip_fraction"]:.3f} | '
                  f'entropy {diagnostics["entropy"]:.3f} | SPS {sps:.1f}', flush=True)
            if step >= next_save:
                save_checkpoint(committed, directory, 'periodic')
                next_save = (step // args.save_every + 1) * args.save_every
        save_checkpoint(committed, directory, 'final')
    except KeyboardInterrupt:
        print('\nInterrupted; saving last completed update before closing environments.', flush=True)
        save_checkpoint(committed, directory, 'interrupted')
    finally:
        writer.close()
        if envs is not None:
            envs.close()


if __name__ == '__main__':
    main()
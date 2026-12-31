# silksong-ppo

PPO written from scratch in PyTorch, trained against Grandmother Silk in *Hollow Knight: Silksong*.

Based on [deeean/silksong-agent](https://github.com/deeean/silksong-agent) (game plugin + environment), with the Stable-Baselines3 training replaced by our own implementation.

## Files

| File | What it does |
|---|---|
| `my_ppo.py` | Two-branch actor-critic network, GAE, reward normalizer, clipped PPO update |
| `train_mine.py` | Training loop: 3 parallel games, rollouts, checkpoints, TensorBoard |
| `silksong/` | Gymnasium environment talking to the game through shared memory |
| `plugin/` | BepInEx plugin (C#) that runs the game in step mode and exposes its state |

## Setup

1. Install BepInEx 5 in the game folder, then build the plugin:
   ```
   cd plugin && cp Directory.Build.props.example Directory.Build.props   # set the game path inside
   dotnet build -c Release
   ```
2. `cp .env.example .env` and set `SILKSONG_PATH` to the game executable.
3. `uv sync`

## Train

```
uv run train_mine.py                                  # new run
uv run train_mine.py --checkpoint models/<run>/<file>.pt   # resume
uv run tensorboard --logdir logs                      # metrics at http://localhost:6006
```

Ctrl+C saves the last completed update. Keep the game windows visible: hidden windows run about half as fast.

## Hyperparameters

lr 5e-4 · 2048 steps × 3 envs per update · minibatch 512 · 4 epochs · γ 0.99 · λ 0.95 · clip 0.1 · entropy 0.03 · value 0.5 · grad norm 0.3

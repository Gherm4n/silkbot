PLAYER_MAX_HEALTH = 9
PLAYER_MAX_SILK = 12
PLAYER_BASE_ATTACK_DAMAGE = 21

SILK_COST_CLAWLINE = 1
SILK_COST_SKILL = 4
SILK_COST_HEAL = 9


MAX_EPISODE_STEPS = 7000  # measured 0.0856 s of game time per step (4 physics ticks) => ~10 min; a full fight is ~3-5 min

NUM_RAYS = 32
NUM_HIT_TYPES = 6

NUM_BOSS_ANIMATION_STATES = 80  # Grandmother Silk Attack Control states (last = unknown); must equal Constants.NumBossAttackStates
NUM_PLAYER_ANIMATION_STATES = 83

BASE_STATE_DIM = 21
STATE_DIM = BASE_STATE_DIM + NUM_BOSS_ANIMATION_STATES + 1 + NUM_PLAYER_ANIMATION_STATES + 1  # 186
RAYCAST_DIM = NUM_RAYS + NUM_RAYS * NUM_HIT_TYPES  # 32 + 192 = 224
OBSERVATION_DIM = STATE_DIM + RAYCAST_DIM  # 410

# shortcut: rough Cradle_03 bounds from a few F5 readings (Hornet x 39-48 on floor y 133.6, boss y 115-140).
# Only used to scale positions to ~0..1; replace with F5 readings at both walls and the ceiling.
ARENA_MIN_X = 20.0
ARENA_MAX_X = 65.0
ARENA_MIN_Y = 110.0
ARENA_MAX_Y = 160.0

HERO_VEL_X_RANGE = (-70.0, 70.0)
HERO_VEL_Y_RANGE = (-35.0, 22.0)
BOSS_VEL_X_RANGE = (-67.0, 67.0)
BOSS_VEL_Y_RANGE = (-65.0, 60.0)

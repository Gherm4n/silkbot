namespace SilksongAgent;

public static class Constants
{
    // Physics ticks per agent decision. 4 (~0.08 s) instead of 2 so random exploration holds buttons long enough
    // for full jumps and committed movement; must match MAX_EPISODE_STEPS in constants.py.
    public const int FramesPerStep = 4;

    public const int RayCount = 32;
    public const float MaxRayDistance = 25.0f;

    public const int TerrainLayer = 8;
    public const int EnemyLayer = 11;
    public const int ProjectileLayer = 12;

    public const float LaceCircleSlashRadius = 3.0f;
    public const float CircleSlashMultiRadius = 5.0f;

    // Grandmother Silk. Her HP per phase is read at runtime from Phase Control's "P1 HP".."P6 HP".
    public const string BossObjectName = "Silk Boss";
    public const string BossPhaseFsm = "Phase Control";
    public const string BossAttackFsm = "Attack Control";
    public const string BossControlFsm = "Control";

    // One-hot slots for her Attack Control state; the last slot means "unknown". Must equal
    // NUM_BOSS_ANIMATION_STATES in constants.py. FindBoss logs the real state count and errors if it doesn't fit.
    public const int NumBossAttackStates = 80;  // Attack Control has 73 states + 1 unknown, with room to spare
    // Time in the current attack state is reported as 0..1 over this many seconds.
    public const float MaxAttackStateTime = 2f;

    // Where Hornet stands when the fight is triggered (from F5 scouting).
    public const float HeroSpawnX = 42.2f;
    public const float HeroSpawnY = 133.57f;
    public const float BossSpawnX = 35.14f;
    public const float BossSpawnY = 138.96f;

    public const string BossTowerScene = "Cradle_03";
    public const string MenuTitleScene = "Menu_Title";
    // The arena's doors are far below the fight; Hornet enters here and is then teleported up.
    public const string BossTowerEntryGate = "left2";

    // The down-arrow prompt: this FSM in state "In Region" + event "INTERACT" starts the fight.
    public const string ChallengeObject = "Challenge Region";
    public const string ChallengeFsm = "Challenge";
    public const string IntroObject = "Intro Sequence";
    public const string IntroFsm = "First Challenge";

    public const int ConsecutiveFrameThreshold = 3;

    public const int NumPlayerAnimationStates = 83;
}

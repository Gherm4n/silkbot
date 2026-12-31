using System.Collections.Generic;
using System.Linq;
using UnityEngine;

namespace SilksongAgent;

public static class BossStateManager
{
    public static HealthManager CurrentBoss { get; private set; }
    public static Rigidbody2D CurrentBossRb { get; private set; }

    // Her phase machine (P1..P6, stagger cutscene, death) and her attack machine (what she's doing right now).
    public static PlayMakerFSM PhaseFsm { get; private set; }
    public static PlayMakerFSM AttackFsm { get; private set; }
    public static PlayMakerFSM StunFsm { get; private set; }

    // HP pool of each phase, read from Phase Control's "P1 HP".."P6 HP" variables (100, 192, 240, 110, 242, 340).
    private static int[] phaseHealth = new int[6];

    private static int currentBossPhase = 0;
    private static string lastPhaseState = "";
    private static string lastAttackState = "";
    private static string lastStunState = "";
    private static float attackStateStartTime;

    // Phase Control states, from the F5 graph dump. Anything else that isn't death is the mid-fight stagger cutscene.
    private static readonly HashSet<string> FirstHalfStates = new()
    {
        "Init", "Set P1", "P1", "HP Check 1", "Set P2", "P2", "HP Check 2",
        "Set P3", "Set P3 Web Strand", "P3", "HP Check 3",
    };
    private static readonly HashSet<string> DeathStates = new()
    {
        "Death Hit", "Death Type", "Start Death Sequence", "Start Death Sequence Curse", "Disappear",
    };

    public static int CurrentPhase => currentBossPhase;

    public static int MaxHealth => phaseHealth.Sum();

    private static string PhaseState => PhaseFsm != null ? PhaseFsm.ActiveStateName : "";

    // True once the stagger cutscene has started: the arena is broken from then on.
    public static bool ReachedSecondHalf => !string.IsNullOrEmpty(PhaseState) && !FirstHalfStates.Contains(PhaseState);

    // HP left in the whole fight: current hp plus every later phase's pool. At each phase change the game ADDS the
    // next pool to her hp, overkill included (P2 starts at 192 - 17 = 175), so hp can be negative and must not be
    // clamped: hp + later pools stays continuous across phase changes and reaches 0 after exactly MaxHealth damage.
    public static int EffectiveHealth
    {
        get
        {
            if (CurrentBoss == null) return MaxHealth;
            if (DeathStates.Contains(PhaseState)) return 0;
            return Mathf.Clamp(CurrentBoss.hp + phaseHealth.Skip(currentBossPhase + 1).Sum(), 0, MaxHealth);
        }
    }

    // Index of her current Attack Control state in that FSM's state list; the last slot means "unknown".
    public static int AttackStateIndex
    {
        get
        {
            if (AttackFsm == null) return Constants.NumBossAttackStates - 1;
            var index = System.Array.FindIndex(AttackFsm.FsmStates, s => s.Name == AttackFsm.ActiveStateName);
            return index < 0 ? Constants.NumBossAttackStates - 1 : index;
        }
    }

    // Seconds spent in the current attack state, scaled to 0..1 over MaxAttackStateTime.
    public static float AttackStateProgress => Mathf.Clamp01((Time.time - attackStateStartTime) / Constants.MaxAttackStateTime);

    public static string AttackStateName => AttackFsm != null ? AttackFsm.ActiveStateName : "?";

    public static void FindBoss()
    {
        CurrentBoss = Object.FindObjectsByType<HealthManager>(FindObjectsSortMode.None)
            .FirstOrDefault(hm => hm != null && hm.name == Constants.BossObjectName);

        if (CurrentBoss == null)
        {
            CurrentBossRb = null;
            PhaseFsm = null;
            AttackFsm = null;
            Plugin.Logger.LogWarning("No boss found in scene");
            return;
        }

        CurrentBossRb = CurrentBoss.GetComponent<Rigidbody2D>();
        PhaseFsm = FindFsm(Constants.BossObjectName, Constants.BossPhaseFsm);
        AttackFsm = FindFsm(Constants.BossObjectName, Constants.BossAttackFsm);

        for (int i = 0; i < phaseHealth.Length; i++)
        {
            var v = PhaseFsm?.FsmVariables.FindFsmInt($"P{i + 1} HP");
            phaseHealth[i] = v != null ? v.Value : 0;
        }
        Plugin.Logger.LogInfo($"Boss phase HP: {string.Join(", ", phaseHealth)} (total {MaxHealth})");
        if (MaxHealth == 0)
        {
            Plugin.Logger.LogError("Could not read phase HP from Phase Control; boss health will be wrong");
        }

        // Listed so a "boss is stunned" reward can be keyed on the right state later.
        StunFsm = FindFsm(Constants.BossObjectName, "Stun Control");
        if (StunFsm != null)
        {
            Plugin.Logger.LogInfo($"Stun Control states: {string.Join(" | ", StunFsm.FsmStates.Select(s => s.Name))}");
        }

        if (AttackFsm == null)
        {
            Plugin.Logger.LogError($"FSM {Constants.BossObjectName}/{Constants.BossAttackFsm} not found; agent won't see her attacks");
        }
        else
        {
            var names = AttackFsm.FsmStates.Select(s => s.Name).ToArray();
            Plugin.Logger.LogInfo($"Attack Control has {names.Length} states: {string.Join(" | ", names)}");
            // The last slot is reserved for "unknown", so every real state needs its own slot below it.
            if (names.Length > Constants.NumBossAttackStates - 1)
            {
                Plugin.Logger.LogError($"Attack Control has {names.Length} states but only {Constants.NumBossAttackStates - 1} slots; raise NumBossAttackStates here and NUM_BOSS_ANIMATION_STATES in constants.py");
            }
        }
    }

    public static PlayMakerFSM FindFsm(string objectName, string fsmName)
    {
        return Object.FindObjectsByType<PlayMakerFSM>(FindObjectsSortMode.None)
            .FirstOrDefault(f => f.gameObject.name == objectName && f.FsmName == fsmName);
    }

    public static void ResetBoss()
    {
        if (CurrentBoss != null)
        {
            Plugin.Logger.LogInfo($"[Reset] Clearing previous boss reference: {CurrentBoss.name}");
        }
        CurrentBoss = null;
        CurrentBossRb = null;
        PhaseFsm = null;
        AttackFsm = null;
        StunFsm = null;
    }

    public static void ResetBossPhase()
    {
        currentBossPhase = 0;
        lastPhaseState = "";
        lastAttackState = "";
        lastStunState = "";
        attackStateStartTime = Time.time;
    }

    // Called once per step, before the state is read.
    public static void UpdateBossPhase()
    {
        var attack = AttackStateName;
        if (attack != lastAttackState)
        {
            lastAttackState = attack;
            attackStateStartTime = Time.time;
        }

        // shortcut: only logged, not yet in the reward; once the logs show which state is her stunned window, add a
        // "boss stunned" flag to the shared state and bring back the stun bonus in env.py.
        var stun = StunFsm != null ? StunFsm.ActiveStateName : "";
        if (stun != lastStunState)
        {
            lastStunState = stun;
            Plugin.Logger.LogInfo($"Stun state: {stun}");
        }

        var state = PhaseState;
        if (string.IsNullOrEmpty(state) || state == lastPhaseState)
            return;

        lastPhaseState = state;

        // "P4", "Set P4", "HP Check 4" all end in the phase number; 0-based for the observation.
        var last = state[state.Length - 1];
        if (last >= '1' && last <= '6')
        {
            currentBossPhase = last - '1';
        }
        Plugin.Logger.LogInfo($"Phase state: {state}, boss hp {CurrentBoss?.hp}, effective {EffectiveHealth}/{MaxHealth}");
    }
}

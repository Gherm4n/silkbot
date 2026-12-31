using HarmonyLib;
using UnityEngine;

namespace SilksongAgent;

[HarmonyPatch]
public class PlayerDeathPatch
{
    [HarmonyPatch(typeof(HeroController), nameof(HeroController.Die))]
    [HarmonyPrefix]
    private static bool HeroController_Die(HeroController __instance)
    {
        // A lethal hit calls Die() without lowering health, so with Die() blocked Hornet would sit at
        // 1 mask forever. Python ends the episode on health <= 0, so report the death that way.
        __instance.playerData.health = 0;
        Plugin.Logger.LogInfo("Hornet death blocked, health set to 0");
        return false;
    }

    [HarmonyPatch(typeof(GameManager), nameof(GameManager.PlayerDead))]
    [HarmonyPrefix]
    private static bool GameManager_PlayerDead()
    {
        return false;
    }
}

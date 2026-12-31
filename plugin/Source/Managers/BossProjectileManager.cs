using System.Collections.Generic;
using HutongGames.PlayMaker;
using UnityEngine;

namespace SilksongAgent;

public class BossProjectileManager : MonoBehaviour
{
    public static BossProjectileManager Instance { get; private set; }

    private HashSet<int> _dealtDamageProjectiles = new HashSet<int>();
    private HashSet<int> _activeColliderProjectiles = new HashSet<int>();
    private int _lastStrandCount;

    private void Awake()
    {
        if (Instance != null && Instance != this)
        {
            Destroy(gameObject);
            return;
        }
        Instance = this;
        DontDestroyOnLoad(gameObject);
    }

    public void RefreshProjectileCache()
    {
        RaycastSensor.ClearProjectiles();

        var allObjects = FindObjectsByType<GameObject>(FindObjectsSortMode.None);
        var currentCircleSlashIds = new HashSet<int>();
        int strandCount = 0;

        foreach (var obj in allObjects)
        {
            if (obj == null || !obj.activeInHierarchy) continue;

            if (obj.name.Contains("lace_circle_slash"))
            {
                var damagerTransform = obj.transform.Find("damager");
                if (damagerTransform == null) continue;

                int projectileId = obj.GetInstanceID();
                currentCircleSlashIds.Add(projectileId);

                var damagerCollider = damagerTransform.GetComponent<Collider2D>();
                bool colliderEnabled = damagerCollider != null && damagerCollider.enabled;

                if (colliderEnabled)
                {
                    _activeColliderProjectiles.Add(projectileId);
                }
                else if (_activeColliderProjectiles.Contains(projectileId))
                {
                    _activeColliderProjectiles.Remove(projectileId);
                    _dealtDamageProjectiles.Add(projectileId);
                }

                if (_dealtDamageProjectiles.Contains(projectileId)) continue;

                RaycastSensor.AddProjectile(damagerTransform.position, Constants.LaceCircleSlashRadius);
            }
            else if (obj.name == "web_strand_single")
            {
                // The strand is drawn from the moment it appears (the warning); its catcher is a long thin triangle,
                // so its two farthest corners give the line Hornet must not touch.
                var catcher = obj.transform.Find("hair/hero_catcher")?.GetComponent<PolygonCollider2D>();
                if (catcher == null || catcher.pathCount == 0) continue;
                var pts = catcher.GetPath(0);
                Vector2 a = Vector2.zero, b = Vector2.zero;
                float best = -1f;
                for (int i = 0; i < pts.Length; i++)
                for (int j = i + 1; j < pts.Length; j++)
                {
                    Vector2 pi = catcher.transform.TransformPoint(pts[i] + catcher.offset);
                    Vector2 pj = catcher.transform.TransformPoint(pts[j] + catcher.offset);
                    float d = (pi - pj).sqrMagnitude;
                    if (d > best) { best = d; a = pi; b = pj; }
                }
                RaycastSensor.AddStrand(a, b);
                strandCount++;
            }
            else if (obj.name == "Cross Slash")
            {
                var heroDamagerTransform = obj.transform.Find("hero damager");
                if (heroDamagerTransform == null) continue;

                var fsm = obj.GetComponent<PlayMakerFSM>();
                if (fsm == null) continue;

                if (fsm.ActiveStateName != "Idle" && fsm.ActiveStateName != "Attacking") continue;

                RaycastSensor.AddProjectile(heroDamagerTransform.position, Constants.CircleSlashMultiRadius);
            }
        }

        if (strandCount != _lastStrandCount)
        {
            _lastStrandCount = strandCount;
            Plugin.Logger.LogInfo($"Web strands visible: {strandCount} (attack state {BossStateManager.AttackStateName})");
        }

        _dealtDamageProjectiles.RemoveWhere(id => !currentCircleSlashIds.Contains(id));
        _activeColliderProjectiles.RemoveWhere(id => !currentCircleSlashIds.Contains(id));
    }

    public void ClearProjectileCache()
    {
        RaycastSensor.ClearProjectiles();
        _dealtDamageProjectiles.Clear();
        _activeColliderProjectiles.Clear();
    }
}
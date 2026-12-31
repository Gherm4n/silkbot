using System;
using System.Collections;
using UnityEngine;

namespace SilksongAgent;

public class StepModeManager : MonoBehaviour
{
    public static StepModeManager Instance { get; private set; }

    private bool isEnabled = false;
    private bool isSteppingFrame = false;

    public bool IsEnabled => isEnabled;
    public bool IsSteppingFrame => isSteppingFrame;

    private void Awake()
    {
        Instance = this;
    }
    
    public void EnableStepMode()
    {
        if (CommandLineArgs.Manual)
            return;

        isEnabled = true;
        Time.timeScale = 0f;
    }
    
    public void DisableStepMode()
    {
        isEnabled = false;
        Time.timeScale = CommandLineArgs.TimeScale;
    }

    public IEnumerator Step()
    {
        isSteppingFrame = true;
        // A slow frame must not run several physics ticks, or one step covers more than FramesPerStep ticks.
        // Only while stepping: capping during loading/resets makes a slow-starting game miss Python's connect timeout.
        float previousMaxDelta = Time.maximumDeltaTime;
        Time.maximumDeltaTime = Time.fixedDeltaTime;
        Time.timeScale = CommandLineArgs.TimeScale;

        for (int i = 0; i < Constants.FramesPerStep; i++)
        {
            yield return new WaitForFixedUpdate();
        }

        Time.timeScale = 0f;
        Time.maximumDeltaTime = previousMaxDelta;
        SharedMemoryManager.Instance.WriteGameState();
        SharedMemoryManager.Instance.WriteState(StateType.Step);
        DebugOverlayManager.Instance?.RecordStep();
        isSteppingFrame = false;
    }
}
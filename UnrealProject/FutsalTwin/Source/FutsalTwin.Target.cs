using UnrealBuildTool;
using System.Collections.Generic;

public class FutsalTwinTarget : TargetRules
{
    public FutsalTwinTarget(TargetInfo Target) : base(Target)
    {
        Type = TargetType.Game;
        DefaultBuildSettings = BuildSettingsVersion.V5;
        IncludeOrderVersion = EngineIncludeOrderVersion.Latest;
        ExtraModuleNames.Add("FutsalTwin");
        // Meshcapade's runtime module includes editor-only headers; the packaged replay
        // does not use it (players are Ch38), so leave it out of game builds.
        DisablePlugins.Add("Meshcapade");
    }
}

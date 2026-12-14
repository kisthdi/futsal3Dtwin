using UnrealBuildTool;
using System.Collections.Generic;

public class FutsalTwinEditorTarget : TargetRules
{
    public FutsalTwinEditorTarget(TargetInfo Target) : base(Target)
    {
        Type = TargetType.Editor;
        DefaultBuildSettings = BuildSettingsVersion.V5;
        IncludeOrderVersion = EngineIncludeOrderVersion.Latest;
        ExtraModuleNames.Add("FutsalTwin");
    }
}

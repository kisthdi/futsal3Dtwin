using UnrealBuildTool;

public class FutsalTwin : ModuleRules
{
    public FutsalTwin(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        PublicDependencyModuleNames.AddRange(new string[] {
            "Core", "CoreUObject", "Engine", "InputCore",
            "Json", "JsonUtilities",
            "AnimGraphRuntime", "CinematicCamera",
            "LevelSequence", "MovieScene", "ImageWrapper", "ProceduralMeshComponent"
        });
        PrivateDependencyModuleNames.AddRange(new string[] {
            "Slate", "SlateCore"
        });
    }
}

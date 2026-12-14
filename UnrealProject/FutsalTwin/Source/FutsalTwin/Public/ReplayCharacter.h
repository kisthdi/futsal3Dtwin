#pragma once
#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "ReplayCharacter.generated.h"

class UPoseableMeshComponent;
class USkeletalMesh;

USTRUCT(BlueprintType)
struct FPoseFrame
{
    GENERATED_BODY()
    UPROPERTY() int32   Frame = 0;
    UPROPERTY() float   TSec = 0.f;
    UPROPERTY() bool    bPresent = false;
    UPROPERTY() FVector Pelvis = FVector::ZeroVector;     // world meters (court frame)
    UPROPERTY() float   RootYawDeg = 0.f;
    // COMPONENT-space SMPL quaternion per joint (24 joints), in SMPL frame.
    // Joint 0 = pelvis/root, joints 1..23 = body pose in SMPL joint order.
    // The C++ retarget converts SMPL frame -> UE frame per bone.
    UPROPERTY() TArray<FQuat> BoneQuatSMPL;
};

UCLASS()
class FUTSALTWIN_API AReplayCharacter : public AActor
{
    GENERATED_BODY()

public:
    AReplayCharacter();

    UPROPERTY(VisibleAnywhere, BlueprintReadOnly)
    UPoseableMeshComponent* PoseMesh = nullptr;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Pose")
    FString Jersey;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Pose")
    TSoftObjectPtr<USkeletalMesh> Mesh;

    UFUNCTION(BlueprintCallable, Category="Pose")
    bool LoadPoseCSV(const FString& CsvPath);

    UFUNCTION(BlueprintCallable, Category="Pose")
    void SetTimeSeconds(float TSec);

protected:
    virtual void BeginPlay() override;

private:
    TArray<FPoseFrame> Frames;
    // Mapping: SMPL joint index (0..23) -> UE Manny bone name. NAME_None = skip.
    static const TArray<FName>& SmplToMannyBoneNames();
    // Rest component-space rotation per mapped bone (cached at BeginPlay).
    TMap<FName, FQuat> RestComponentRot;
    bool bRestCached = false;
    void CacheRestPose();

public:
    /** Master switch: apply per-bone SMPL rotations. Off = T-pose at world position. */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Pose")
    bool bDriveBones = true;
};

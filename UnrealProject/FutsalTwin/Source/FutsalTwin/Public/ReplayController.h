#pragma once
#include "CoreMinimal.h"
#include "Misc/Paths.h"
#include "GameFramework/Actor.h"
#include "ReplayController.generated.h"

class USkeletalMesh;
class UAnimSequenceBase;
class ASkeletalMeshActor;

USTRUCT(BlueprintType)
struct FTrackFrame
{
    GENERATED_BODY()
    UPROPERTY() int32   Frame = 0;
    UPROPERTY() float   TSec = 0.f;
    UPROPERTY() float   X = 0.f;      // meters, court frame (RH, Y = short axis)
    UPROPERTY() float   Y = 0.f;
    UPROPERTY() float   Z = 0.f;
    UPROPERTY() float   YawDeg = 0.f;
};

USTRUCT(BlueprintType)
struct FPlayerTrack
{
    GENERATED_BODY()
    UPROPERTY() FString Jersey;
    UPROPERTY() FString Team;
    UPROPERTY() TArray<FTrackFrame> Rows;
    UPROPERTY() TWeakObjectPtr<AActor> Actor = nullptr;   // ASkeletalMeshActor for players, AStaticMeshActor for ball
    UPROPERTY() TWeakObjectPtr<AActor> Marker = nullptr;  // team-color floating orb
};

UCLASS()
class FUTSALTWIN_API AReplayController : public AActor
{
    GENERATED_BODY()

public:
    AReplayController();

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Replay")
    FString ExportDir = FPaths::Combine(FPaths::ProjectDir(), TEXT("../../Reconstruction/export/664481WE_Q01"));

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Replay")
    float PlaybackSpeed = 1.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Replay")
    bool bAutoPlay = true;

    /** Manny skeletal mesh — assigned in ctor. */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Replay")
    TSoftObjectPtr<USkeletalMesh> PlayerMesh;

    /** Walk animation for legs — plays looped, play rate scales with speed. */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Replay")
    TSoftObjectPtr<UAnimSequenceBase> WalkAnim;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Replay")
    TSoftObjectPtr<UStaticMesh> BallMesh;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Replay")
    TSoftObjectPtr<UStaticMesh> MarkerMesh;   // small sphere / capsule above head

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Replay")
    TMap<FString, FLinearColor> TeamColors;

    UFUNCTION(BlueprintCallable, Category="Replay") void Play();
    UFUNCTION(BlueprintCallable, Category="Replay") void Pause();
    UFUNCTION(BlueprintCallable, Category="Replay") void SeekSeconds(float TSec);

protected:
    virtual void BeginPlay() override;
    virtual void Tick(float DeltaSeconds) override;

private:
    bool LoadExport();
    void SpawnActors();
    void ApplyFrame(float TSec);

    static FORCEINLINE FVector CourtToUE(float Xm, float Ym, float Zm)
    {
        return FVector(Xm * 100.f, -Ym * 100.f, Zm * 100.f);
    }

    TArray<FPlayerTrack> Players;
    FPlayerTrack Ball;
    float CourtLm = 26.7f, CourtWm = 13.1f;
    float Fps = 30.f;
    int32 FrameStart = 0;
    float DurationSec = 0.f;
    bool  bPlaying = false;
    float PlayheadSec = 0.f;
    bool  bLoaded = false;
};

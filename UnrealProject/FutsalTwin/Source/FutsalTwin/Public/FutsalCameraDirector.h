#pragma once
#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "FutsalCameraDirector.generated.h"

class ACameraActor;
class ALevelSequenceActor;
class UTexture2D;
class SWidget;

UENUM(BlueprintType)
enum class EFutsalCamMode : uint8 { Fixed, PlayerView, Free };

/**
 * Drives a single runtime view camera from tagged scene cameras.
 * Scene cameras carry the tag "FutsalCam" plus a name tag ("Main", "Video", "POV_B1"...).
 *   M main | V video camera | 1-5 Blue POV | 6-0 Red POV | F free camera | Tab next | R reset look
 *   Mouse: hold a button + drag = orbit (free) / look around (player view); wheel = zoom; WASD = pan (free).
 */
UCLASS()
class FUTSALTWIN_API AFutsalCameraDirector : public AActor
{
    GENERATED_BODY()

public:
    AFutsalCameraDirector();

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Cameras")
    TArray<FName> Order = { "Main", "Video", "POV_B1", "POV_B2", "POV_B3", "POV_B4", "POV_B5",
                            "POV_R1", "POV_R2", "POV_R3", "POV_R4", "POV_R5" };
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Cameras") FName StartCamera = "Main";
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Cameras") float BlendTime = 0.5f;
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Cameras") float MouseSensitivity = 0.25f;
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Cameras") float FreeFov = 60.f;
    /** Player view aims at the ball (actor tagged "FutsalBall") instead of following the head; B toggles.
     *  Off by default; -PovFollowBall on the command line turns it on. */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Cameras") bool bPovFollowBall = false;
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Cameras") float PovSmoothSpeed = 5.f;

    UFUNCTION(BlueprintCallable, Category="Cameras") void SwitchTo(FName CamName);
    UFUNCTION(BlueprintCallable, Category="Cameras") void Next();
    UFUNCTION(BlueprintCallable, Category="Cameras") void EnterFreeCamera();
    UFUNCTION(BlueprintCallable, Category="Cameras") void ResetLook();
    /** Mouse-style input, also callable from scripts (degrees). */
    UFUNCTION(BlueprintCallable, Category="Cameras") void AddLookInput(float DeltaYaw, float DeltaPitch);
    UFUNCTION(BlueprintCallable, Category="Cameras") void AddZoomInput(float Wheel);
    UFUNCTION(BlueprintCallable, Category="Cameras") void AddPanInput(float Forward, float Right, float DeltaSeconds);
    /** Script-driven orbit (switches to the free camera): used by the highlight follow camera. */
    UFUNCTION(BlueprintCallable, Category="Cameras") void SetOrbit(FVector InFocus, float Yaw, float Pitch, float Dist);
    /** World rotation of a tagged scene camera (e.g. "Main"). */
    UFUNCTION(BlueprintCallable, Category="Cameras") bool GetCameraRotation(FName CamName, FRotator& Out) const;
    UFUNCTION(BlueprintPure, Category="Cameras") ACameraActor* GetViewCamera() const { return ViewCam; }
    UFUNCTION(BlueprintPure, Category="Cameras") EFutsalCamMode GetMode() const { return Mode; }
    UFUNCTION(BlueprintPure, Category="Cameras") FName GetCurrentCamera() const { return Current; }

    /** Reconstructed quarters: sequence /Game/Sequences/LS_<Q>_full, video frames Content/Movies/<Q>Frames.
     *  F1-F3 pick a quarter, N the next one. */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Quarters") TArray<FString> QuarterNames = { TEXT("Q01"), TEXT("Q04"), TEXT("Q07") };
    /** Match frame (30 fps video frame index) at which each quarter's sequence starts. */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Quarters") TArray<int32> QuarterFirstFrames = { 11220, 78990, 147870 };
    UFUNCTION(BlueprintCallable, Category="Quarters") void SetQuarter(int32 Index);
    UFUNCTION(BlueprintPure, Category="Quarters") int32 GetQuarter() const { return Quarter; }
    UFUNCTION(BlueprintPure, Category="Quarters") int32 GetQuarterFirstFrame() const { return QuarterFirstFrames.IsValidIndex(Quarter) ? QuarterFirstFrames[Quarter] : 0; }
    /** Quarter whose sequence contains this match frame (-1 if none). */
    UFUNCTION(BlueprintPure, Category="Quarters") int32 QuarterForFrame(int32 MatchFrame) const;

    /** Source-video window, frame-locked to the replay sequence. Frames: Content/<VideoFramesDir>/f_%05d.jpg */
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Video") FString VideoFramesDir = TEXT("Movies/Q01Frames");
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Video") int32 VideoFrameCount = 22050;
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="Video") bool bShowVideo = true;
    UFUNCTION(BlueprintCallable, Category="Video") void ToggleVideo();
    /** Index of the video frame for the current replay time (-1 if unknown). */
    UFUNCTION(BlueprintPure, Category="Video") int32 GetVideoFrameIndex() const;
    UFUNCTION(BlueprintPure, Category="Video") int32 GetShownVideoFrame() const { return ShownFrame; }

protected:
    virtual void BeginPlay() override;
    virtual void Tick(float DeltaSeconds) override;
    virtual void EndPlay(const EEndPlayReason::Type Reason) override;

private:
    void CollectCameras();
    void BindInput();
    void ShowLabel(const FString& Text, float Seconds) const;
    bool SourcePose(FVector& Loc, FRotator& Rot, float& Fov) const;
    void StartBlend();

    void OnMouseX(float V);
    void OnMouseY(float V);
    void OnWheel(float V);

    UPROPERTY() ACameraActor* ViewCam = nullptr;
    TMap<FName, TWeakObjectPtr<AActor>> Cams;
    FName Current;
    EFutsalCamMode Mode = EFutsalCamMode::Fixed;

    // player-view look offset and zoom
    FRotator LookOffset = FRotator::ZeroRotator;
    float PovZoom = 1.f;
    // free orbit camera
    FVector Focus = FVector::ZeroVector;
    float OrbitYaw = -90.f, OrbitPitch = -35.f, OrbitDist = 3000.f;
    // blending between cameras
    FTransform BlendFrom; float BlendFromFov = 90.f; float BlendElapsed = 1e6f;
    int32 DragButtons = 0;
    TWeakObjectPtr<AActor> HiddenPlayer;   // player whose body is hidden in their own POV
    void UpdateSelfHide();
    void SetupVideo();
    void UpdateVideo();
    TWeakObjectPtr<ALevelSequenceActor> SeqActor;
    int32 Quarter = 0;
    int32 VideoFrameOffset = 0;
    UPROPERTY() UTexture2D* VideoTex = nullptr;
    TSharedPtr<SWidget> VideoWidget;
    TSharedPtr<struct FSlateBrush> VideoBrush;
    int32 ShownFrame = -1;
    void HideDefaultPawn();
    TWeakObjectPtr<AActor> Ball;
    FRotator PovRot = FRotator::ZeroRotator; bool bPovRotInit = false;
    FRotator BallAim(const FVector& Eye, const FRotator& Head, float Dt);
};

#pragma once
#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "KillerPassDirector.generated.h"

class UProceduralMeshComponent;
class UMaterialInterface;
class ALevelSequenceActor;
class AFutsalCameraDirector;
class SWidget;
class SVerticalBox;

struct FKPRun { FString Player; int32 Start = 0, End = 0; TArray<FVector> Trail; };

struct FKPHighlight
{
    int32 Id = 0;
    FString Type, Team, Passer, Receiver, Kind, What, Verdict, Caption;
    int32 Start = 0, End = 0, Focus = 0, Release = 0, Reception = 0;
    float XPass = 0.f, Gain = 0.f;
    bool bShot = false, bGoal = false;
    FVector A = FVector::ZeroVector, B = FVector::ZeroVector;   // lane (UE cm, on the floor)
    TArray<FVector> Ball;
    TArray<FKPRun> Runs;
    bool IsMade() const { return Type == TEXT("made"); }
    bool IsRun() const { return Type == TEXT("run"); }
};

UENUM() enum class EKPView : uint8 { Follow, Wide, PasserPOV, ReceiverPOV, Free, Orbit };

/**
 * Killer-pass highlights (M5/killer_pass.py -> highlights.json, reviewed by Opus).
 * Explore: overlays appear on the pitch whenever a highlight is on (O toggles).
 * Highlights: H opens the list, Up/Down choose, Enter plays it (slow motion at the key moment),
 *   C cycles the view (follow / wide / passer's eyes / receiver's eyes / free), K filters
 *   (reviewed / made / missed / all), Space pauses, Backspace replays.
 * Record: -KPRecord=<dir> [-KPPlan=<plan.json>] [-KPHighlights=<file>] [-KPNoUI] renders every reviewed highlight (broadcast + passer POV) to
 *   PNG frames under <dir> (+ frames.csv: shot, image, quarter frame) and quits (-KPOnly=3,7 for chosen ids) (run with -benchmark -fps=30 for a fixed 30 fps step).
 */
UCLASS()
class FUTSALTWIN_API AKillerPassDirector : public AActor
{
    GENERATED_BODY()
public:
    AKillerPassDirector();

    UPROPERTY(EditAnywhere, Category="KillerPass") FString HighlightsFile = TEXT("Data/killer_highlights.json");
    UPROPERTY(EditAnywhere, Category="KillerPass") UMaterialInterface* OverlayMaterial = nullptr;
    UPROPERTY(EditAnywhere, Category="KillerPass") int32 QuarterFirstFrame = 11220;
    UPROPERTY(EditAnywhere, Category="KillerPass") float SlowMoRate = 0.35f;
    UPROPERTY(EditAnywhere, Category="KillerPass") int32 SlowMoHalfWindow = 24;   // frames around the key moment
    UPROPERTY(EditAnywhere, Category="KillerPass") bool bOverlays = true;

    UFUNCTION(BlueprintCallable, Category="KillerPass") void ToggleHighlightMode();
    UFUNCTION(BlueprintCallable, Category="KillerPass") void PlayHighlight(int32 ListIndex);
    UFUNCTION(BlueprintCallable, Category="KillerPass") void SelectDelta(int32 Delta);
    UFUNCTION(BlueprintCallable, Category="KillerPass") void CycleView();
    UFUNCTION(BlueprintCallable, Category="KillerPass") void CycleFilter();

protected:
    virtual void BeginPlay() override;
    virtual void Tick(float DeltaSeconds) override;
    virtual void EndPlay(const EEndPlayReason::Type Reason) override;

private:
    UPROPERTY(VisibleAnywhere) UProceduralMeshComponent* Mesh = nullptr;
    TArray<FKPHighlight> All;
    TArray<int32> List;            // indices into All after the filter
    int32 Sel = 0, Playing = -1, Filter = 0;
    bool bHighlightMode = false, bPaused = false;
    EKPView View = EKPView::Follow;
    FVector FollowFocus = FVector::ZeroVector; bool bFollowInit = false; float MainYaw = -90.f;
    void UpdateFollow(const FKPHighlight& H, float Q, float Dt);
    TWeakObjectPtr<ALevelSequenceActor> SeqActor;
    TWeakObjectPtr<AFutsalCameraDirector> CamDir;
    TMap<FString, TWeakObjectPtr<AActor>> Players;
    int32 SeqOffset = 0;           // quarter frame = sequence frame + QuarterFirstFrame + SeqOffset

    // record mode
    FString RecordDir;
    struct FShot { int32 H; EKPView View; int32 From, To; float Rate; FString Name; float OrbitDeg = 0.f; bool bSlowMo = true; FString Pov; };
    bool LoadPlan(const FString& Path);
    TArray<FShot> Shots; int32 ShotIdx = -1, ShotFrame = 0, Warmup = 0; TArray<FString> RecordLog;
    void BuildShots(); void RecordTick();

    bool LoadHighlights();
    void ApplyFilter();
    void BindInput();
    float QuarterFrame() const;
    int32 CurrentFirstFrame() const;
    void Seek(int32 QFrame, float Rate);
    void ApplyView(const FKPHighlight& H);
    FVector PlayerGround(const FString& J) const;

    // overlay geometry
    TArray<FVector> V; TArray<int32> T; TArray<FLinearColor> C;
    void Ribbon(const TArray<FVector>& Pts, float W, const FLinearColor& Col, bool bArrow = false, bool bDashed = false);
    void Ring(const FVector& P, float R, float W, const FLinearColor& Col);
    void DrawHighlight(const FKPHighlight& H, float Q);
    void RebuildOverlay(float Q);

    // UI
    TSharedPtr<SWidget> Root;
    TSharedPtr<SVerticalBox> ListBox;
    TSharedPtr<SWidget> ListPanel;
    FText CaptionText() const;
    void RefreshList();
};

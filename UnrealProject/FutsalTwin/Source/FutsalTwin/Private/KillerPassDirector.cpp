#include "KillerPassDirector.h"
#include "FutsalCameraDirector.h"
#include "ProceduralMeshComponent.h"
#include "EngineUtils.h"
#include "Engine/Engine.h"
#include "Engine/GameViewportClient.h"
#include "Components/InputComponent.h"
#include "Components/SkeletalMeshComponent.h"
#include "GameFramework/PlayerController.h"
#include "LevelSequenceActor.h"
#include "LevelSequencePlayer.h"
#include "Materials/MaterialInterface.h"
#include "Misc/CommandLine.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Dom/JsonObject.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "UnrealClient.h"
#include "Widgets/SBoxPanel.h"
#include "Widgets/Layout/SBox.h"
#include "Widgets/Layout/SBorder.h"
#include "Widgets/Text/STextBlock.h"
#include "Styling/CoreStyle.h"

static const TCHAR* FilterNames[] = { TEXT("reviewed (Opus confirmed + plausible)"), TEXT("made"), TEXT("missed"), TEXT("all") };
static const TCHAR* ViewNames[] = { TEXT("follow"), TEXT("wide"), TEXT("passer's eyes"), TEXT("receiver's eyes"), TEXT("free camera"), TEXT("orbit") };
static const FLinearColor ColMade(0.05f, 1.f, 0.25f), ColMissed(1.f, 0.18f, 0.01f), ColRun(0.1f, 0.85f, 1.f),
                          ColPasser(1.f, 1.f, 1.f), ColBall(1.f, 1.f, 1.f);
static constexpr float FloorZ = 2.5f;

static FVector Court(const TArray<TSharedPtr<FJsonValue>>& P)   // court metres -> UE cm (Y flipped)
{
    return FVector(P[0]->AsNumber() * 100.0, -P[1]->AsNumber() * 100.0, FloorZ);
}

AKillerPassDirector::AKillerPassDirector()
{
    PrimaryActorTick.bCanEverTick = true;
    PrimaryActorTick.TickGroup = TG_PostUpdateWork;
    Mesh = CreateDefaultSubobject<UProceduralMeshComponent>(TEXT("Overlay"));
    RootComponent = Mesh;
    Mesh->SetCastShadow(false);
    Mesh->SetCollisionEnabled(ECollisionEnabled::NoCollision);
}

// ---------------------------------------------------------------- data
bool AKillerPassDirector::LoadHighlights()
{
    FString Text;
    FString Override; FParse::Value(FCommandLine::Get(), TEXT("KPHighlights="), Override);
    const FString Cands[] = { Override, FPaths::ProjectDir() / HighlightsFile, FPaths::ProjectContentDir() / TEXT("KillerPassData/killer_highlights.json") };
    for (const FString& P : Cands) if (!P.IsEmpty() && FFileHelper::LoadFileToString(Text, *P)) break;
    TSharedPtr<FJsonObject> Root;
    if (Text.IsEmpty() || !FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text), Root) || !Root.IsValid()) return false;
    QuarterFirstFrame = Root->GetIntegerField(TEXT("first_frame"));
    for (const TSharedPtr<FJsonValue>& HV : Root->GetArrayField(TEXT("highlights")))
    {
        const TSharedPtr<FJsonObject> O = HV->AsObject();
        FKPHighlight H;
        H.Id = O->GetIntegerField(TEXT("id"));
        H.Type = O->GetStringField(TEXT("type")); H.Team = O->GetStringField(TEXT("team"));
        H.Passer = O->GetStringField(TEXT("passer")); H.Receiver = O->GetStringField(TEXT("receiver"));
        O->TryGetStringField(TEXT("kind"), H.Kind); O->TryGetStringField(TEXT("what_happened"), H.What);
        H.Start = O->GetIntegerField(TEXT("start")); H.End = O->GetIntegerField(TEXT("end"));
        H.Focus = O->GetIntegerField(TEXT("t_focus"));
        H.Release = O->HasField(TEXT("release")) ? O->GetIntegerField(TEXT("release")) : H.Focus;
        H.Reception = O->HasField(TEXT("reception")) ? O->GetIntegerField(TEXT("reception")) : H.Focus + 20;
        H.XPass = O->GetNumberField(TEXT("xpass")); H.Gain = O->GetNumberField(TEXT("value_gain"));
        O->TryGetBoolField(TEXT("shot"), H.bShot); O->TryGetBoolField(TEXT("goal"), H.bGoal);
        const TArray<TSharedPtr<FJsonValue>>& Lane = O->GetArrayField(TEXT("lane"));
        H.A = Court(Lane[0]->AsArray()); H.B = Court(Lane[1]->AsArray());
        const TArray<TSharedPtr<FJsonValue>>* Ball;
        if (O->TryGetArrayField(TEXT("ball"), Ball)) for (const auto& P : *Ball) H.Ball.Add(Court(P->AsArray()));
        for (const auto& RV : O->GetArrayField(TEXT("runs")))
        {
            const TSharedPtr<FJsonObject> R = RV->AsObject(); FKPRun Run;
            Run.Player = R->GetStringField(TEXT("player"));
            Run.Start = R->GetIntegerField(TEXT("start")); Run.End = R->GetIntegerField(TEXT("end"));
            for (const auto& P : R->GetArrayField(TEXT("trail"))) Run.Trail.Add(Court(P->AsArray()));
            H.Runs.Add(Run);
        }
        const TSharedPtr<FJsonObject>* Rev;
        if (O->TryGetObjectField(TEXT("review"), Rev))
        {
            H.Verdict = (*Rev)->GetStringField(TEXT("verdict")); H.Caption = (*Rev)->GetStringField(TEXT("caption"));
        }
        All.Add(H);
    }
    return All.Num() > 0;
}

void AKillerPassDirector::ApplyFilter()
{
    List.Reset();
    for (int32 i = 0; i < All.Num(); ++i)
    {
        const FKPHighlight& H = All[i];
        const bool bOk = Filter == 0 ? (H.Verdict == TEXT("confirmed") || H.Verdict == TEXT("plausible"))
                       : Filter == 1 ? H.IsMade() : Filter == 2 ? !H.IsMade() : true;
        if (bOk) List.Add(i);
    }
    Sel = FMath::Clamp(Sel, 0, FMath::Max(0, List.Num() - 1));
    RefreshList();
}

// ---------------------------------------------------------------- lifecycle
void AKillerPassDirector::BeginPlay()
{
    Super::BeginPlay();
    if (OverlayMaterial == nullptr) OverlayMaterial = LoadObject<UMaterialInterface>(nullptr, TEXT("/Game/KillerPass/M_KP_Overlay.M_KP_Overlay"));
    for (TActorIterator<ALevelSequenceActor> It(GetWorld()); It; ++It) { SeqActor = *It; break; }
    for (TActorIterator<AFutsalCameraDirector> It(GetWorld()); It; ++It) { CamDir = *It; break; }
    if (SeqActor.IsValid() && SeqActor->GetSequence() && SeqActor->GetSequence()->GetName().Contains(TEXT("clip")))
        SeqOffset = 25120 - 11220;
    for (TActorIterator<AActor> It(GetWorld()); It; ++It)       // players = parents of the POV cameras
        for (const FName& Tag : It->Tags)
            if (Tag.ToString().StartsWith(TEXT("POV_")) && It->GetAttachParentActor())
                Players.Add(Tag.ToString().RightChop(4), It->GetAttachParentActor());
    FRotator MainRot;
    if (CamDir.IsValid() && CamDir->GetCameraRotation(TEXT("Main"), MainRot)) MainYaw = MainRot.Yaw;
    if (!LoadHighlights()) UE_LOG(LogTemp, Warning, TEXT("[KillerPass] no highlights loaded"));
    UE_LOG(LogTemp, Display, TEXT("[KillerPass] %d highlights, %d players"), All.Num(), Players.Num());

    // UI: caption bar (top) + highlight list (left)
    ListBox = SNew(SVerticalBox);
    ListPanel = SNew(SBorder).Padding(10.f).BorderBackgroundColor(FLinearColor(0, 0, 0, 0.75f))[ ListBox.ToSharedRef() ];
    Root = SNew(SVerticalBox)
        + SVerticalBox::Slot().AutoHeight().HAlign(HAlign_Center).Padding(0, 18, 0, 0)
        [
            SNew(SBorder).Padding(FMargin(16, 8)).BorderBackgroundColor(FLinearColor(0, 0, 0, 0.7f))
            .Visibility_Lambda([this]() { return CaptionText().IsEmpty() ? EVisibility::Collapsed : EVisibility::HitTestInvisible; })
            [ SNew(STextBlock).Text_UObject(this, &AKillerPassDirector::CaptionText).Justification(ETextJustify::Center)
                .Font(FCoreStyle::GetDefaultFontStyle("Bold", 22)).ColorAndOpacity(FLinearColor::White) ]
        ]
        + SVerticalBox::Slot().FillHeight(1.f).HAlign(HAlign_Left).VAlign(VAlign_Top).Padding(24, 24, 0, 0)
        [ ListPanel.ToSharedRef() ];
    if (GEngine && GEngine->GameViewport) GEngine->GameViewport->AddViewportWidgetContent(Root.ToSharedRef(), 20);
    ListPanel->SetVisibility(EVisibility::Collapsed);
    ApplyFilter();
    BindInput();

    FString Dir;
    if (FParse::Value(FCommandLine::Get(), TEXT("KPRecord="), Dir))
    {
        RecordDir = Dir; bOverlays = true;
        // clean frames: no camera blends, no on-screen labels, no video window (the real footage is composited in post)
        if (CamDir.IsValid()) { CamDir->BlendTime = 0.f; if (CamDir->bShowVideo) CamDir->ToggleVideo(); }
        if (GEngine) GEngine->bEnableOnScreenDebugMessages = false;
        FString Plan;
        if (!(FParse::Value(FCommandLine::Get(), TEXT("KPPlan="), Plan) && LoadPlan(Plan))) BuildShots();
        if (FParse::Param(FCommandLine::Get(), TEXT("KPNoUI")) && Root.IsValid()) Root->SetVisibility(EVisibility::Collapsed);
        FString Only;   // -KPOnly=3,7 records just those highlight ids
        if (FParse::Value(FCommandLine::Get(), TEXT("KPOnly="), Only))
        {
            TArray<FString> Ids; Only.ParseIntoArray(Ids, TEXT(","));
            Shots.RemoveAll([this, &Ids](const FShot& S) { return !Ids.Contains(FString::FromInt(All[S.H].Id)); });
        }
        UE_LOG(LogTemp, Display, TEXT("[KillerPass] recording %d shots to %s"), Shots.Num(), *RecordDir);
    }
}

void AKillerPassDirector::EndPlay(const EEndPlayReason::Type Reason)
{
    if (Root.IsValid() && GEngine && GEngine->GameViewport) GEngine->GameViewport->RemoveViewportWidgetContent(Root.ToSharedRef());
    Root.Reset();
    Super::EndPlay(Reason);
}

void AKillerPassDirector::BindInput()
{
    APlayerController* PC = GetWorld() ? GetWorld()->GetFirstPlayerController() : nullptr;
    if (!PC) return;
    EnableInput(PC);
    if (!InputComponent) return;
    InputComponent->Priority = 11;
    auto Key = [this](const FKey& K, TFunction<void()> Fn)
    {
        FInputKeyBinding KB(FInputChord(K), IE_Pressed); KB.bConsumeInput = true;
        KB.KeyDelegate.GetDelegateForManualSet().BindLambda([Fn]() { Fn(); });
        InputComponent->KeyBindings.Add(KB);
    };
    Key(EKeys::H, [this]() { ToggleHighlightMode(); });
    Key(EKeys::Up, [this]() { SelectDelta(-1); });
    Key(EKeys::Down, [this]() { SelectDelta(1); });
    Key(EKeys::Enter, [this]() { PlayHighlight(Sel); });
    Key(EKeys::BackSpace, [this]() { if (Playing >= 0) PlayHighlight(List.IndexOfByKey(Playing)); });
    Key(EKeys::C, [this]() { CycleView(); });
    Key(EKeys::K, [this]() { CycleFilter(); });
    Key(EKeys::O, [this]() { bOverlays = !bOverlays; });
    Key(EKeys::SpaceBar, [this]()
    {
        ULevelSequencePlayer* P = SeqActor.IsValid() ? SeqActor->GetSequencePlayer() : nullptr;
        if (!P) return;
        bPaused = !bPaused;
        if (bPaused) P->Pause(); else P->Play();
    });
}

// ---------------------------------------------------------------- playback
int32 AKillerPassDirector::CurrentFirstFrame() const
{
    // the camera director knows which quarter's sequence is playing; the highlight file's own first frame is Q01's
    return CamDir.IsValid() && SeqOffset == 0 ? CamDir->GetQuarterFirstFrame() : QuarterFirstFrame;
}

float AKillerPassDirector::QuarterFrame() const
{
    ULevelSequencePlayer* P = SeqActor.IsValid() ? SeqActor->GetSequencePlayer() : nullptr;
    if (!P) return -1.f;
    return (float)P->GetCurrentTime().Time.AsDecimal() + CurrentFirstFrame() + SeqOffset;
}

void AKillerPassDirector::Seek(int32 QFrame, float Rate)
{
    ULevelSequencePlayer* P = SeqActor.IsValid() ? SeqActor->GetSequencePlayer() : nullptr;
    if (!P) return;
    FMovieSceneSequencePlaybackParams Params;
    if (CamDir.IsValid())                 // highlights carry match frames: open their quarter first
    {
        const int32 Qi = CamDir->QuarterForFrame(QFrame);
        if (Qi >= 0 && Qi != CamDir->GetQuarter()) { CamDir->SetQuarter(Qi); P = SeqActor->GetSequencePlayer(); }
    }
    Params.Frame = FFrameTime(FFrameNumber(QFrame - CurrentFirstFrame() - SeqOffset));
    Params.PositionType = EMovieScenePositionType::Frame;
    Params.UpdateMethod = EUpdatePositionMethod::Jump;
    P->SetPlaybackPosition(Params);
    P->SetPlayRate(Rate);
    P->Play(); bPaused = false;
}

void AKillerPassDirector::ApplyView(const FKPHighlight& H)
{
    if (!CamDir.IsValid()) return;
    switch (View)
    {
    case EKPView::Follow:      bFollowInit = false; break;          // driven every tick by UpdateFollow
    case EKPView::Wide:        CamDir->SwitchTo(TEXT("Main")); break;
    case EKPView::PasserPOV:   CamDir->SwitchTo(FName(*(TEXT("POV_") + H.Passer))); break;
    case EKPView::ReceiverPOV: CamDir->SwitchTo(FName(*(TEXT("POV_") + H.Receiver))); break;
    case EKPView::Free:        CamDir->EnterFreeCamera(); break;
    }
}

void AKillerPassDirector::ToggleHighlightMode()
{
    bHighlightMode = !bHighlightMode;
    ListPanel->SetVisibility(bHighlightMode ? EVisibility::HitTestInvisible : EVisibility::Collapsed);
    if (!bHighlightMode)
    {
        Playing = -1;
        if (ULevelSequencePlayer* P = SeqActor.IsValid() ? SeqActor->GetSequencePlayer() : nullptr) { P->SetPlayRate(1.f); P->Play(); }
        bPaused = false;
    }
    RefreshList();
}

void AKillerPassDirector::SelectDelta(int32 Delta)
{
    if (!bHighlightMode || List.Num() == 0) return;
    Sel = (Sel + Delta + List.Num()) % List.Num();
    RefreshList();
}

void AKillerPassDirector::PlayHighlight(int32 ListIndex)
{
    if (!List.IsValidIndex(ListIndex)) return;
    if (!bHighlightMode) ToggleHighlightMode();
    Sel = ListIndex; Playing = List[ListIndex];
    const FKPHighlight& H = All[Playing];
    Seek(H.Start, 1.f);
    ApplyView(H);
    RefreshList();
}

void AKillerPassDirector::CycleView()
{
    View = (EKPView)(((uint8)View + 1) % 5);
    if (Playing >= 0) ApplyView(All[Playing]);
    if (GEngine) GEngine->AddOnScreenDebugMessage(0x7FD, 2.f, FColor::White, FString::Printf(TEXT("Highlight view: %s"), ViewNames[(uint8)View]));
    RefreshList();
}

void AKillerPassDirector::CycleFilter()
{
    Filter = (Filter + 1) % 4; Sel = 0;
    ApplyFilter();
    if (GEngine) GEngine->AddOnScreenDebugMessage(0x7FD, 2.f, FColor::White, FString::Printf(TEXT("Highlights: %s (%d)"), FilterNames[Filter], List.Num()));
}

// ---------------------------------------------------------------- UI text
static FString Describe(const FKPHighlight& H)
{
    const int32 S = (H.Focus - 11220) / 30;
    FString T = FString::Printf(TEXT("%02d:%02d  %s  %s -> %s"), S / 60, S % 60, H.IsMade() ? TEXT("KILLER PASS") : H.IsRun() ? TEXT("RUN TO MAKE") : TEXT("MISSED"), *H.Passer, *H.Receiver);
    if (H.bGoal) T += TEXT("  GOAL"); else if (H.bShot) T += TEXT("  shot");
    return T;
}

FText AKillerPassDirector::CaptionText() const
{
    const FKPHighlight* H = nullptr;
    if (Playing >= 0) H = &All[Playing];
    else if (bOverlays && !bHighlightMode)
    {
        const float Q = QuarterFrame();
        for (int32 i : List) if (Q >= All[i].Start && Q <= All[i].End) { H = &All[i]; break; }
    }
    if (!H) return FText::GetEmpty();
    FString T = Describe(*H) + FString::Printf(TEXT("   xPass %.0f%%"), H->XPass * 100.f);
    if (!H->Caption.IsEmpty()) T += TEXT("\n") + H->Caption;
    else if (!H->IsMade()) T += TEXT("\nactually: ") + H->What;
    return FText::FromString(T);
}

void AKillerPassDirector::RefreshList()
{
    if (!ListBox.IsValid()) return;
    ListBox->ClearChildren();
    ListBox->AddSlot().AutoHeight().Padding(0, 0, 0, 6)
    [ SNew(STextBlock).Font(FCoreStyle::GetDefaultFontStyle("Bold", 13)).ColorAndOpacity(FLinearColor::White)
        .Text(FText::FromString(FString::Printf(TEXT("HIGHLIGHTS: %s   view: %s"), FilterNames[Filter], ViewNames[(uint8)View]))) ];
    for (int32 n = 0; n < List.Num(); ++n)
    {
        const FKPHighlight& H = All[List[n]];
        const FLinearColor Col = n == Sel ? FLinearColor(1.f, 0.9f, 0.2f) : (H.IsMade() ? ColMade : ColMissed);
        FString Line = FString::Printf(TEXT("%s %s"), n == Sel ? TEXT(">") : TEXT("  "), *Describe(H));
        if (!H.Verdict.IsEmpty()) Line += FString::Printf(TEXT("   [%s]"), *H.Verdict);
        ListBox->AddSlot().AutoHeight()[ SNew(STextBlock).Font(FCoreStyle::GetDefaultFontStyle("Regular", 12)).ColorAndOpacity(Col).Text(FText::FromString(Line)) ];
    }
    ListBox->AddSlot().AutoHeight().Padding(0, 8, 0, 0)
    [ SNew(STextBlock).Font(FCoreStyle::GetDefaultFontStyle("Regular", 10)).ColorAndOpacity(FLinearColor(0.8f, 0.8f, 0.8f))
        .Text(FText::FromString(TEXT("Up/Down choose | Enter play | Backspace replay | C view | K filter | Space pause | O overlays | H close"))) ];
}

// ---------------------------------------------------------------- overlay geometry
void AKillerPassDirector::Ribbon(const TArray<FVector>& Pts, float W, const FLinearColor& Col, bool bArrow, bool bDashed)
{
    if (Pts.Num() < 2) return;
    // resample into a dense polyline so dashes and arrow sit right
    TArray<FVector> P; P.Add(Pts[0]);
    for (int32 i = 1; i < Pts.Num(); ++i)
    {
        const int32 N = FMath::Max(1, FMath::CeilToInt(FVector::Dist2D(Pts[i - 1], Pts[i]) / 20.f));
        for (int32 k = 1; k <= N; ++k) P.Add(FMath::Lerp(Pts[i - 1], Pts[i], (float)k / N));
    }
    float Along = 0.f;
    const float HeadLen = bArrow ? FMath::Min(90.f, 0.35f * FVector::Dist2D(P[0], P.Last())) : 0.f;
    float Total = 0.f; for (int32 i = 1; i < P.Num(); ++i) Total += FVector::Dist2D(P[i - 1], P[i]);
    for (int32 i = 1; i < P.Num(); ++i)
    {
        const float Seg = FVector::Dist2D(P[i - 1], P[i]);
        Along += Seg;
        if (bArrow && Along > Total - HeadLen) break;
        if (bDashed && FMath::Fmod(Along, 100.f) > 60.f) continue;
        const FVector D = (P[i] - P[i - 1]).GetSafeNormal2D();
        const FVector N(-D.Y * W * 0.5f, D.X * W * 0.5f, 0.f);
        const int32 B = V.Num();
        V.Append({ P[i - 1] + N, P[i - 1] - N, P[i] + N, P[i] - N });
        C.Append({ Col, Col, Col, Col });
        T.Append({ B, B + 2, B + 1, B + 1, B + 2, B + 3 });
    }
    if (bArrow && HeadLen > 1.f)
    {
        const FVector Tip = P.Last(), D = (P.Last() - P[0]).GetSafeNormal2D(), Base = Tip - D * HeadLen;
        const FVector N(-D.Y * W * 1.6f, D.X * W * 1.6f, 0.f);
        const int32 B = V.Num();
        V.Append({ Base + N, Base - N, Tip }); C.Append({ Col, Col, Col }); T.Append({ B, B + 2, B + 1 });
    }
}

void AKillerPassDirector::Ring(const FVector& P, float R, float W, const FLinearColor& Col)
{
    const int32 N = 40;
    for (int32 i = 0; i < N; ++i)
    {
        const float A0 = 2 * PI * i / N, A1 = 2 * PI * (i + 1) / N;
        const FVector U0(FMath::Cos(A0), FMath::Sin(A0), 0), U1(FMath::Cos(A1), FMath::Sin(A1), 0);
        const int32 B = V.Num();
        V.Append({ P + U0 * (R - W / 2), P + U0 * (R + W / 2), P + U1 * (R - W / 2), P + U1 * (R + W / 2) });
        C.Append({ Col, Col, Col, Col });
        T.Append({ B, B + 2, B + 1, B + 1, B + 2, B + 3 });
    }
}

FVector AKillerPassDirector::PlayerGround(const FString& J) const
{
    const TWeakObjectPtr<AActor>* A = Players.Find(J);
    if (!A || !A->IsValid()) return FVector(NAN);
    const USkeletalMeshComponent* SK = (*A)->FindComponentByClass<USkeletalMeshComponent>();
    FVector L = SK ? SK->GetSocketLocation(TEXT("Hips")) : (*A)->GetActorLocation();
    L.Z = FloorZ; return L;
}

void AKillerPassDirector::DrawHighlight(const FKPHighlight& H, float Q)
{
    const float Fade = FMath::Clamp(FMath::Min(Q - H.Start, H.End - Q) / 12.f, 0.f, 1.f);
    if (Fade <= 0.f) return;
    auto A = [Fade](FLinearColor Col, float Al) { Col.A = Al * Fade; return Col; };
    const float Pulse = 0.65f + 0.35f * FMath::Sin(Q * 0.35f);

    // off-ball runs, drawn as they happen
    for (const FKPRun& R : H.Runs)
    {
        if (Q < R.Start) continue;
        const int32 Upto = FMath::Clamp(FMath::FloorToInt((Q - R.Start) / 3.f) + 1, 0, R.Trail.Num());
        TArray<FVector> Tr(R.Trail.GetData(), Upto);
        Ribbon(Tr, 24.f, A(ColRun, 0.9f), Q < R.End && Upto >= 2);
    }
    // passer + receiver / target player rings
    const FVector Pp = PlayerGround(H.Passer), Pr = PlayerGround(H.Receiver);
    if (!Pp.ContainsNaN()) Ring(Pp, 60.f, 15.f, A(ColPasser, 0.95f));
    if (!Pr.ContainsNaN()) Ring(Pr, 60.f, 15.f, A(H.IsMade() ? ColMade : H.IsRun() ? ColRun : ColMissed, 0.95f));

    if (H.IsMade())
    {
        if (Q >= H.Release - 20 && Q < H.Release) Ribbon({ H.A, H.B }, 14.f, A(ColMade, 0.25f), true);     // the lane about to open
        if (Q >= H.Release)
        {
            const float F = FMath::Clamp((Q - H.Release) / FMath::Max(1, H.Reception - H.Release), 0.f, 1.f);
            Ribbon({ H.A, FMath::Lerp(H.A, H.B, F) }, 38.f, A(ColMade, 0.95f), F > 0.25f);
            if (H.Ball.Num() > 1)
            {
                const int32 Upto = FMath::Clamp(FMath::FloorToInt(F * (H.Ball.Num() - 1)) + 1, 2, H.Ball.Num());
                TArray<FVector> B(H.Ball.GetData(), Upto); for (FVector& p : B) p.Z += 1.f;
                Ribbon(B, 6.f, A(ColBall, 0.8f));
            }
        }
    }
    else if (H.IsRun())
    {
        if (Q >= H.Focus - 25)                                        // the run that was on: player -> open space
        {
            Ribbon({ H.A, H.B }, 34.f, A(ColRun, 0.9f * Pulse), true, true);
            Ring(H.B, 80.f * (0.9f + 0.2f * Pulse), 16.f, A(ColRun, 0.95f));
        }
    }
    else if (Q >= H.Focus - 20)
    {
        Ribbon({ H.A, H.B }, 36.f, A(ColMissed, 0.9f * Pulse), true, true);
        Ring(H.B, 75.f * (0.9f + 0.2f * Pulse), 16.f, A(ColMissed, 0.95f));
    }
}

void AKillerPassDirector::RebuildOverlay(float Q)
{
    V.Reset(); T.Reset(); C.Reset();
    if (bOverlays && Q >= 0.f)
    {
        if (Playing >= 0) DrawHighlight(All[Playing], Q);
        else if (!bHighlightMode) for (int32 i : List) if (Q >= All[i].Start && Q <= All[i].End) DrawHighlight(All[i], Q);
    }
    Mesh->ClearAllMeshSections();
    if (V.Num())
    {
        TArray<FVector> Nrm; Nrm.Init(FVector::UpVector, V.Num());
        Mesh->CreateMeshSection_LinearColor(0, V, T, Nrm, {}, C, {}, false);
        if (OverlayMaterial) Mesh->SetMaterial(0, OverlayMaterial);
    }
}

void AKillerPassDirector::UpdateFollow(const FKPHighlight& H, float Q, float Dt)
{
    if (!CamDir.IsValid()) return;
    const FVector Pp = PlayerGround(H.Passer), Pr = PlayerGround(H.Receiver);
    FVector Tgt = Pp.ContainsNaN() ? H.A : Pp;
    if (!Pr.ContainsNaN()) Tgt = (Q > H.Reception && H.IsMade()) ? FMath::Lerp(Tgt, Pr, 0.7f) : (Tgt + Pr) * 0.5f;
    const float Spread = Pr.ContainsNaN() ? 0.f : FVector::Dist2D(Pp.ContainsNaN() ? H.A : Pp, Pr);
    const float Dist = FMath::Clamp(1300.f + Spread * 1.1f, 1500.f, 3200.f);
    FollowFocus = bFollowInit ? FMath::VInterpTo(FollowFocus, Tgt, Dt, 2.5f) : Tgt;
    bFollowInit = true;
    CamDir->SetOrbit(FollowFocus, MainYaw, -42.f, Dist);
}

// ---------------------------------------------------------------- tick + record
void AKillerPassDirector::Tick(float DeltaSeconds)
{
    Super::Tick(DeltaSeconds);
    const float Q = QuarterFrame();
    if (!RecordDir.IsEmpty()) RecordTick();
    else if (Playing >= 0 && !bPaused)
    {
        const FKPHighlight& H = All[Playing];
        ULevelSequencePlayer* P = SeqActor->GetSequencePlayer();
        P->SetPlayRate(FMath::Abs(Q - H.Focus) < SlowMoHalfWindow ? SlowMoRate : 1.f);
        if (Q >= H.End) { P->Pause(); bPaused = true; }
    }
    if (Playing >= 0 && View == EKPView::Follow) UpdateFollow(All[Playing], QuarterFrame(), RecordDir.IsEmpty() ? DeltaSeconds : 1.f / 30.f);
    RebuildOverlay(QuarterFrame());
}

void AKillerPassDirector::BuildShots()
{
    Shots.Reset();
    FString Only; TArray<FString> OnlyIds;                        // -KPOnly=3,7 restricts to these highlight ids
    if (FParse::Value(FCommandLine::Get(), TEXT("KPOnly="), Only)) Only.ParseIntoArray(OnlyIds, TEXT(","));
    for (int32 i : List)
    {
        const FKPHighlight& H = All[i];
        if (OnlyIds.Num() && !OnlyIds.Contains(FString::FromInt(H.Id))) continue;
        Shots.Add({ i, EKPView::Follow, H.Start, H.End, 1.f, FString::Printf(TEXT("h%02d_a_broadcast"), H.Id) });
        Shots.Add({ i, EKPView::PasserPOV, H.Focus - 45, H.Focus + 45, 0.5f, FString::Printf(TEXT("h%02d_b_passer_pov"), H.Id) });
        if (H.IsMade()) Shots.Add({ i, EKPView::ReceiverPOV, H.Reception - 30, H.Reception + 45, 0.5f, FString::Printf(TEXT("h%02d_c_receiver_pov"), H.Id) });
        else Shots.Add({ i, EKPView::ReceiverPOV, H.Focus - 30, H.Focus + 45, 0.5f, FString::Printf(TEXT("h%02d_c_receiver_pov"), H.Id) });   // the free man
    }
}

bool AKillerPassDirector::LoadPlan(const FString& Path)
{
    FString Text; TSharedPtr<FJsonObject> Root_;
    if (!FFileHelper::LoadFileToString(Text, *Path) || !FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text), Root_) || !Root_.IsValid()) return false;
    static const TMap<FString, EKPView> Views = { {TEXT("follow"), EKPView::Follow}, {TEXT("wide"), EKPView::Wide},
        {TEXT("passer"), EKPView::PasserPOV}, {TEXT("receiver"), EKPView::ReceiverPOV}, {TEXT("pov"), EKPView::PasserPOV}, {TEXT("orbit"), EKPView::Orbit} };
    Shots.Reset();
    for (const auto& V_ : Root_->GetArrayField(TEXT("shots")))
    {
        const TSharedPtr<FJsonObject> O = V_->AsObject();
        const int32 Id = O->GetIntegerField(TEXT("id"));
        const int32 Hi = All.IndexOfByPredicate([Id](const FKPHighlight& H) { return H.Id == Id; });
        if (Hi == INDEX_NONE) continue;
        FShot S{ Hi, Views.FindRef(O->GetStringField(TEXT("view"))), (int32)O->GetIntegerField(TEXT("from")), (int32)O->GetIntegerField(TEXT("to")),
                 (float)O->GetNumberField(TEXT("rate")), O->GetStringField(TEXT("name")) };
        O->TryGetNumberField(TEXT("orbit"), S.OrbitDeg); O->TryGetBoolField(TEXT("slowmo"), S.bSlowMo); O->TryGetStringField(TEXT("pov"), S.Pov);
        Shots.Add(S);
    }
    UE_LOG(LogTemp, Display, TEXT("[KillerPass] plan %s: %d shots"), *Path, Shots.Num());
    return Shots.Num() > 0;
}

void AKillerPassDirector::RecordTick()
{
    ULevelSequencePlayer* P = SeqActor.IsValid() ? SeqActor->GetSequencePlayer() : nullptr;
    if (!P) return;
    auto StartShot = [this, P](int32 k)
    {
        ShotIdx = k; ShotFrame = 0; Warmup = 5;
        if (!Shots.IsValidIndex(k))
        {
            FFileHelper::SaveStringArrayToFile(RecordLog, *(RecordDir / TEXT("frames.csv")));
            UE_LOG(LogTemp, Display, TEXT("[KillerPass] recording done"));
            if (APlayerController* PC = GetWorld()->GetFirstPlayerController()) PC->ConsoleCommand(TEXT("quit"));
            return;
        }
        const FShot& S = Shots[k];
        Playing = S.H; View = S.View;
        Seek(S.From, S.View == EKPView::Orbit ? 1.f : S.Rate);
        if (!S.Pov.IsEmpty() && CamDir.IsValid()) CamDir->SwitchTo(FName(*(TEXT("POV_") + S.Pov))); else ApplyView(All[S.H]);
    };
    if (ShotIdx < 0) { StartShot(0); return; }
    if (!Shots.IsValidIndex(ShotIdx)) return;
    const FShot& S = Shots[ShotIdx];
    const FKPHighlight& H = All[S.H];
    const float Q = QuarterFrame();
    const bool bOrbit = S.View == EKPView::Orbit;
    const float Rate = S.View == EKPView::Follow && S.bSlowMo && FMath::Abs(Q - H.Focus) < SlowMoHalfWindow ? SlowMoRate : S.Rate;
    if (bOrbit) { if (P->IsPlaying()) P->Pause(); }                  // frozen moment, the camera moves instead
    else P->SetPlayRate(Rate);
    if (Warmup > 0)
    {
        if (--Warmup == 0)
        {
            Seek(S.From, bOrbit ? 1.f : S.Rate); if (bOrbit) P->Pause();
            if (!S.Pov.IsEmpty() && CamDir.IsValid()) CamDir->SwitchTo(FName(*(TEXT("POV_") + S.Pov))); else if (!bOrbit) ApplyView(H);
        }
        return;
    }
    if (bOrbit && CamDir.IsValid())
    {
        const FVector Pp = PlayerGround(H.Passer), Pr = PlayerGround(H.Receiver);
        FVector F = (H.A + H.B) * 0.5f;
        if (!Pp.ContainsNaN() && !Pr.ContainsNaN()) F = (Pp + Pr + H.B) / 3.f;
        const float Span = FMath::Max(FVector::Dist2D(H.A, H.B), Pr.ContainsNaN() || Pp.ContainsNaN() ? 0.f : FVector::Dist2D(Pp, Pr));
        const float T01 = FMath::Clamp(ShotFrame / FMath::Max(1.f, float(S.To - S.From)), 0.f, 1.f);
        const float E = 0.5f - 0.5f * FMath::Cos(PI * T01);                               // ease in/out
        CamDir->SetOrbit(F, MainYaw - S.OrbitDeg * 0.5f + S.OrbitDeg * E, -30.f + 8.f * FMath::Sin(PI * T01), FMath::Clamp(900.f + Span * 0.9f, 1000.f, 2600.f));
    }
    if (RecordLog.Num() == 0) RecordLog.Add(TEXT("shot,image,quarter_frame"));
    RecordLog.Add(FString::Printf(TEXT("%s,%d,%.3f"), *S.Name, ShotFrame, Q));
    FScreenshotRequest::RequestScreenshot(RecordDir / S.Name / FString::Printf(TEXT("f_%05d.png"), ShotFrame++), true, false);
    if (bOrbit ? ShotFrame >= S.To - S.From : Q >= S.To) StartShot(ShotIdx + 1);
}

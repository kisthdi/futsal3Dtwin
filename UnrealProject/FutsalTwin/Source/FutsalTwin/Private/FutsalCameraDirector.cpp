#include "FutsalCameraDirector.h"
#include "Misc/CommandLine.h"
#include "EngineUtils.h"
#include "Engine/Engine.h"
#include "Camera/CameraActor.h"
#include "Camera/CameraComponent.h"
#include "CineCameraComponent.h"
#include "GameFramework/PlayerController.h"
#include "Components/InputComponent.h"
#include "InputCoreTypes.h"
#include "GameFramework/Pawn.h"
#include "Components/PrimitiveComponent.h"
#include "LevelSequenceActor.h"
#include "LevelSequencePlayer.h"
#include "LevelSequence.h"
#include "Engine/Texture2D.h"
#include "Engine/GameViewportClient.h"
#include "IImageWrapperModule.h"
#include "IImageWrapper.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Modules/ModuleManager.h"
#include "Styling/SlateBrush.h"
#include "Widgets/Images/SImage.h"
#include "Widgets/Layout/SBox.h"
#include "Widgets/Layout/SBorder.h"

static const FName FutsalCamTag(TEXT("FutsalCam"));

AFutsalCameraDirector::AFutsalCameraDirector()
{
    PrimaryActorTick.bCanEverTick = true;
    PrimaryActorTick.TickGroup = TG_PostUpdateWork;   // after sequencer + animation + attachments
}

void AFutsalCameraDirector::BeginPlay()
{
    Super::BeginPlay();
    CollectCameras();
    FActorSpawnParameters SP; SP.Name = TEXT("FutsalViewCam"); SP.NameMode = FActorSpawnParameters::ESpawnActorNameMode::Requested;
    ViewCam = GetWorld()->SpawnActor<ACameraActor>(ACameraActor::StaticClass(), FTransform::Identity, SP);
    if (ViewCam) ViewCam->GetCameraComponent()->SetConstraintAspectRatio(false);
    if (APlayerController* PC = GetWorld()->GetFirstPlayerController())
    {
        PC->SetViewTarget(ViewCam);
        PC->SetInputMode(FInputModeGameOnly());
        PC->bShowMouseCursor = false;
    }
    BindInput();
    SetupVideo();
    SwitchTo(StartCamera);
    BlendElapsed = 1e6f;
    ShowLabel(TEXT("F1-F3 / N quarter Q01, Q04, Q07 | M main | V video cam | 1-5 Blue | 6-0 Red | F free | Tab next | R reset | P video window | B player view: ball/head | hold mouse+drag to look/orbit, wheel zoom, WASD pan"), 10.f);
}

void AFutsalCameraDirector::CollectCameras()
{
    Cams.Reset();
    for (TActorIterator<AActor> It(GetWorld()); It; ++It)
    {
        AActor* A = *It;
        if (!A->Tags.Contains(FutsalCamTag)) continue;
        for (const FName& T : A->Tags) { if (T != FutsalCamTag) { Cams.Add(T, A); break; } }
    }
    for (TActorIterator<AActor> It(GetWorld()); It; ++It) if (It->Tags.Contains(TEXT("FutsalBall"))) { Ball = *It; break; }
    if (FParse::Param(FCommandLine::Get(), TEXT("PovFollowBall"))) bPovFollowBall = true;
    UE_LOG(LogTemp, Display, TEXT("[FutsalCameraDirector] found %d cameras, ball %s, follow ball %d"), Cams.Num(), Ball.IsValid() ? TEXT("yes") : TEXT("no"), bPovFollowBall);
}

void AFutsalCameraDirector::BindInput()
{
    APlayerController* PC = GetWorld() ? GetWorld()->GetFirstPlayerController() : nullptr;
    if (!PC) return;
    EnableInput(PC);
    if (!InputComponent) return;
    InputComponent->Priority = 10;

    auto Key = [this](const FKey& K, EInputEvent Ev, TFunction<void()> Fn)
    {
        FInputKeyBinding KB(FInputChord(K), Ev);
        KB.bConsumeInput = true;
        KB.KeyDelegate.GetDelegateForManualSet().BindLambda([Fn]() { Fn(); });
        InputComponent->KeyBindings.Add(KB);
    };
    Key(EKeys::M, IE_Pressed, [this]() { SwitchTo("Main"); });
    Key(EKeys::V, IE_Pressed, [this]() { SwitchTo("Video"); });
    Key(EKeys::F, IE_Pressed, [this]() { EnterFreeCamera(); });
    Key(EKeys::R, IE_Pressed, [this]() { ResetLook(); });
    Key(EKeys::Tab, IE_Pressed, [this]() { Next(); });
    Key(EKeys::P, IE_Pressed, [this]() { ToggleVideo(); });
    Key(EKeys::F1, IE_Pressed, [this]() { SetQuarter(0); });
    Key(EKeys::F2, IE_Pressed, [this]() { SetQuarter(1); });
    Key(EKeys::F3, IE_Pressed, [this]() { SetQuarter(2); });
    Key(EKeys::N, IE_Pressed, [this]() { if (QuarterNames.Num()) SetQuarter((Quarter + 1) % QuarterNames.Num()); });
    Key(EKeys::B, IE_Pressed, [this]() { bPovFollowBall = !bPovFollowBall; bPovRotInit = false;
        ShowLabel(bPovFollowBall ? TEXT("Player view follows the ball") : TEXT("Player view follows the head"), 2.f); });
    const FKey Digits[10] = { EKeys::One, EKeys::Two, EKeys::Three, EKeys::Four, EKeys::Five,
                              EKeys::Six, EKeys::Seven, EKeys::Eight, EKeys::Nine, EKeys::Zero };
    for (int32 i = 0; i < 10; ++i)
    {
        const FName Name(*FString::Printf(TEXT("POV_%s%d"), i < 5 ? TEXT("B") : TEXT("R"), i % 5 + 1));
        Key(Digits[i], IE_Pressed, [this, Name]() { SwitchTo(Name); });
    }
    for (const FKey& B : { EKeys::LeftMouseButton, EKeys::RightMouseButton, EKeys::MiddleMouseButton })
    {
        Key(B, IE_Pressed,  [this]() { ++DragButtons; });
        Key(B, IE_Released, [this]() { DragButtons = FMath::Max(0, DragButtons - 1); });
    }
    InputComponent->BindAxisKey(EKeys::MouseX, this, &AFutsalCameraDirector::OnMouseX);
    InputComponent->BindAxisKey(EKeys::MouseY, this, &AFutsalCameraDirector::OnMouseY);
    InputComponent->BindAxisKey(EKeys::MouseWheelAxis, this, &AFutsalCameraDirector::OnWheel);
}

void AFutsalCameraDirector::OnMouseX(float V) { if (DragButtons > 0 && V != 0.f) AddLookInput(V * MouseSensitivity * 4.f, 0.f); }
void AFutsalCameraDirector::OnMouseY(float V) { if (DragButtons > 0 && V != 0.f) AddLookInput(0.f, V * MouseSensitivity * 4.f); }
void AFutsalCameraDirector::OnWheel(float V)  { if (V != 0.f) AddZoomInput(V); }

bool AFutsalCameraDirector::SourcePose(FVector& Loc, FRotator& Rot, float& Fov) const
{
    const TWeakObjectPtr<AActor>* Src = Cams.Find(Current);
    if (!Src || !Src->IsValid()) return false;
    AActor* A = Src->Get();
    Loc = A->GetActorLocation(); Rot = A->GetActorRotation(); Fov = 90.f;
    if (UCineCameraComponent* Cine = A->FindComponentByClass<UCineCameraComponent>()) Fov = Cine->GetHorizontalFieldOfView();
    else if (UCameraComponent* Cam = A->FindComponentByClass<UCameraComponent>()) Fov = Cam->FieldOfView;
    return true;
}

void AFutsalCameraDirector::StartBlend()
{
    if (!ViewCam) return;
    BlendFrom = ViewCam->GetActorTransform();
    BlendFromFov = ViewCam->GetCameraComponent()->FieldOfView;
    BlendElapsed = 0.f;
}

void AFutsalCameraDirector::SwitchTo(FName CamName)
{
    const TWeakObjectPtr<AActor>* Cam = Cams.Find(CamName);
    if (!Cam || !Cam->IsValid()) { ShowLabel(FString::Printf(TEXT("Camera '%s' not found"), *CamName.ToString()), 2.f); return; }
    const bool bPOV = CamName.ToString().StartsWith(TEXT("POV_"));
    if (bPOV || Mode == EFutsalCamMode::PlayerView) BlendElapsed = 1e6f; else StartBlend();
    Current = CamName;
    Mode = bPOV ? EFutsalCamMode::PlayerView : EFutsalCamMode::Fixed;
    LookOffset = FRotator::ZeroRotator; PovZoom = 1.f; bPovRotInit = false;
    ShowLabel(bPOV ? FString::Printf(TEXT("Player view: %s  (drag to look around, wheel to zoom, R reset)"), *CamName.ToString().RightChop(4))
                   : FString::Printf(TEXT("Camera: %s"), *CamName.ToString()), 3.f);
}

void AFutsalCameraDirector::Next()
{
    if (Order.Num() == 0) return;
    const int32 Idx = Order.IndexOfByKey(Current);
    for (int32 Step = 1; Step <= Order.Num(); ++Step)
    {
        const FName Cand = Order[(Idx + Step + Order.Num()) % Order.Num()];
        if (Cams.Contains(Cand)) { SwitchTo(Cand); return; }
    }
}

void AFutsalCameraDirector::EnterFreeCamera()
{
    if (!ViewCam) return;
    // Start the orbit from the current view: focus = where the view ray meets the ground.
    const FVector L = ViewCam->GetActorLocation();
    const FVector D = ViewCam->GetActorRotation().Vector();
    float T = (D.Z < -0.05f) ? -L.Z / D.Z : 3000.f;
    T = FMath::Clamp(T, 300.f, 8000.f);
    Focus = L + D * T; Focus.Z = 0.f;
    const FRotator R = ViewCam->GetActorRotation();
    OrbitYaw = R.Yaw; OrbitPitch = FMath::Clamp(R.Pitch, -85.f, -5.f); OrbitDist = T;
    Mode = EFutsalCamMode::Free; BlendElapsed = 1e6f;
    ShowLabel(TEXT("Free camera: drag to orbit, wheel to zoom, WASD to pan"), 4.f);
}

void AFutsalCameraDirector::ResetLook()
{
    LookOffset = FRotator::ZeroRotator; PovZoom = 1.f;
    if (Mode == EFutsalCamMode::Free) EnterFreeCamera();
}

void AFutsalCameraDirector::AddLookInput(float DeltaYaw, float DeltaPitch)
{
    if (Mode == EFutsalCamMode::Free)
    {
        OrbitYaw += DeltaYaw;
        OrbitPitch = FMath::Clamp(OrbitPitch + DeltaPitch, -85.f, -5.f);
    }
    else if (Mode == EFutsalCamMode::PlayerView)
    {
        LookOffset.Yaw = FMath::Clamp(LookOffset.Yaw + DeltaYaw, -170.f, 170.f);
        LookOffset.Pitch = FMath::Clamp(LookOffset.Pitch + DeltaPitch, -70.f, 60.f);
    }
}

void AFutsalCameraDirector::AddZoomInput(float Wheel)
{
    if (Mode == EFutsalCamMode::Free) OrbitDist = FMath::Clamp(OrbitDist * FMath::Pow(0.88f, Wheel), 250.f, 9000.f);
    else if (Mode == EFutsalCamMode::PlayerView) PovZoom = FMath::Clamp(PovZoom * FMath::Pow(0.9f, Wheel), 0.35f, 1.3f);
}

void AFutsalCameraDirector::AddPanInput(float Forward, float Right, float DeltaSeconds)
{
    if (Mode != EFutsalCamMode::Free) return;
    const FRotator YawOnly(0.f, OrbitYaw, 0.f);
    const float Speed = FMath::Max(300.f, OrbitDist * 0.8f);
    Focus += (YawOnly.Vector() * Forward + FRotationMatrix(YawOnly).GetUnitAxis(EAxis::Y) * Right) * Speed * DeltaSeconds;
    Focus.X = FMath::Clamp(Focus.X, -2500.f, 2500.f); Focus.Y = FMath::Clamp(Focus.Y, -1800.f, 1800.f);
}

void AFutsalCameraDirector::SetOrbit(FVector InFocus, float Yaw, float Pitch, float Dist)
{
    if (Mode != EFutsalCamMode::Free) BlendElapsed = 1e6f;
    Mode = EFutsalCamMode::Free;
    Focus = InFocus; OrbitYaw = Yaw; OrbitPitch = FMath::Clamp(Pitch, -85.f, -5.f); OrbitDist = Dist;
}

bool AFutsalCameraDirector::GetCameraRotation(FName CamName, FRotator& Out) const
{
    const TWeakObjectPtr<AActor>* Cam = Cams.Find(CamName);
    if (!Cam || !Cam->IsValid()) return false;
    Out = (*Cam)->GetActorRotation(); return true;
}

void AFutsalCameraDirector::HideDefaultPawn()
{
    // The game mode spawns a default pawn (a sphere) at the level origin = centre spot.
    APlayerController* PC = GetWorld() ? GetWorld()->GetFirstPlayerController() : nullptr;
    APawn* P = PC ? PC->GetPawn() : nullptr;
    if (P && !P->IsHidden()) { P->SetActorHiddenInGame(true); P->SetActorEnableCollision(false); }
}

void AFutsalCameraDirector::UpdateSelfHide()
{
    // Hide the viewed player's own body (bOwnerNoSee meshes) by making the view camera
    // its owner; restore the previously hidden player.
    AActor* Want = nullptr;
    if (Mode == EFutsalCamMode::PlayerView)
        if (const TWeakObjectPtr<AActor>* Src = Cams.Find(Current))
            if (Src->IsValid()) Want = (*Src)->GetAttachParentActor();
    if (HiddenPlayer.Get() == Want) return;
    if (HiddenPlayer.IsValid()) HiddenPlayer->SetOwner(nullptr);
    if (Want)
    {
        Want->SetOwner(ViewCam);
        TArray<UPrimitiveComponent*> Prims; Want->GetComponents<UPrimitiveComponent>(Prims);
        for (UPrimitiveComponent* Prim : Prims) Prim->SetOwnerNoSee(true);
    }
    HiddenPlayer = Want;
}

void AFutsalCameraDirector::Tick(float DeltaSeconds)
{
    Super::Tick(DeltaSeconds);
    if (!ViewCam) return;
    HideDefaultPawn();
    UpdateSelfHide();
    UpdateVideo();
    FVector Loc; FRotator Rot; float Fov = FreeFov;

    if (Mode == EFutsalCamMode::Free)
    {
        if (APlayerController* PC = GetWorld()->GetFirstPlayerController())
        {
            const float F = (PC->IsInputKeyDown(EKeys::W) ? 1.f : 0.f) - (PC->IsInputKeyDown(EKeys::S) ? 1.f : 0.f);
            const float R = (PC->IsInputKeyDown(EKeys::D) ? 1.f : 0.f) - (PC->IsInputKeyDown(EKeys::A) ? 1.f : 0.f);
            if (F != 0.f || R != 0.f) AddPanInput(F, R, DeltaSeconds);
        }
        Rot = FRotator(OrbitPitch, OrbitYaw, 0.f);
        Loc = Focus - Rot.Vector() * OrbitDist;
    }
    else
    {
        if (!SourcePose(Loc, Rot, Fov)) return;
        if (Mode == EFutsalCamMode::PlayerView)
        {
            if (bPovFollowBall && Ball.IsValid()) Rot = BallAim(Loc, Rot, DeltaSeconds);
            Rot = FRotator(FMath::Clamp(Rot.Pitch + LookOffset.Pitch, -85.f, 85.f), Rot.Yaw + LookOffset.Yaw, 0.f);
            Fov = FMath::Clamp(Fov * PovZoom, 20.f, 120.f);
        }
    }

    if (BlendElapsed < BlendTime)
    {
        BlendElapsed += DeltaSeconds;
        const float A = FMath::InterpEaseInOut(0.f, 1.f, FMath::Clamp(BlendElapsed / BlendTime, 0.f, 1.f), 2.f);
        Loc = FMath::Lerp(BlendFrom.GetLocation(), Loc, A);
        Rot = FQuat::Slerp(BlendFrom.GetRotation(), Rot.Quaternion(), A).Rotator();
        Fov = FMath::Lerp(BlendFromFov, Fov, A);
    }
    ViewCam->SetActorLocationAndRotation(Loc, Rot);
    ViewCam->GetCameraComponent()->SetFieldOfView(Fov);
}

FRotator AFutsalCameraDirector::BallAim(const FVector& Eye, const FRotator& Head, float Dt)
{
    // Aim from the eyes at the ball. When the ball is at the player's own feet (< ~1-3 m), looking straight
    // down shows nothing, so blend back to the head direction there; pitch is kept in a natural range.
    const FVector D = Ball->GetActorLocation() - Eye;
    const float Horiz = FVector(D.X, D.Y, 0.f).Size();
    const float W = FMath::Clamp((Horiz - 100.f) / 200.f, 0.f, 1.f);
    const float YawBall = FMath::RadiansToDegrees(FMath::Atan2(D.Y, D.X));
    const float PitchBall = FMath::Clamp(FMath::RadiansToDegrees(FMath::Atan2(D.Z, FMath::Max(Horiz, 1.f))), -25.f, 15.f);
    const float Yaw = Head.Yaw + W * FMath::FindDeltaAngleDegrees(Head.Yaw, YawBall);
    const float Pitch = FMath::Lerp(FMath::Clamp(Head.Pitch, -25.f, 15.f), PitchBall, W);
    const FRotator Target(Pitch, Yaw, 0.f);
    PovRot = bPovRotInit ? FMath::RInterpTo(PovRot, Target, Dt, PovSmoothSpeed) : Target;
    bPovRotInit = true;
    return PovRot;
}

void AFutsalCameraDirector::ShowLabel(const FString& Text, float Seconds) const
{
    if (GEngine) GEngine->AddOnScreenDebugMessage(0x7FC, Seconds, FColor::White, Text, true, FVector2D(1.4f, 1.4f));
}

// ---------------------------------------------------------------- quarters
int32 AFutsalCameraDirector::QuarterForFrame(int32 MatchFrame) const
{
    for (int32 i = 0; i < QuarterFirstFrames.Num(); ++i)
    {
        const int32 Len = 30 * 60 * 14;   // a quarter's sequence is 12-14 minutes; the quarters are far apart in the match
        if (MatchFrame >= QuarterFirstFrames[i] && MatchFrame < QuarterFirstFrames[i] + Len) return i;
    }
    return -1;
}

void AFutsalCameraDirector::SetQuarter(int32 Index)
{
    if (!QuarterNames.IsValidIndex(Index) || !SeqActor.IsValid()) return;
    const FString Q = QuarterNames[Index];
    ULevelSequence* Seq = LoadObject<ULevelSequence>(nullptr, *FString::Printf(TEXT("/Game/Sequences/LS_%s_full.LS_%s_full"), *Q, *Q));
    ULevelSequencePlayer* P = SeqActor->GetSequencePlayer();
    if (!Seq || !P) { ShowLabel(FString::Printf(TEXT("Quarter %s not found"), *Q), 2.f); return; }
    if (Index != Quarter || SeqActor->GetSequence() != Seq)
    {
        P->Stop();
        SeqActor->SetSequence(Seq);
        Quarter = Index;
    }
    P = SeqActor->GetSequencePlayer();
    P->SetPlaybackPosition(FMovieSceneSequencePlaybackParams(FFrameTime(0), EUpdatePositionMethod::Jump));
    P->Play();
    VideoFramesDir = FString::Printf(TEXT("Movies/%sFrames"), *Q);
    VideoFrameCount = P->GetFrameDuration(); VideoFrameOffset = 0; ShownFrame = -1;
    bPovRotInit = false;
    ShowLabel(FString::Printf(TEXT("Quarter %s (%d of %d reconstructed)"), *Q, Index + 1, QuarterNames.Num()), 3.f);
}

// ---------------------------------------------------------------- video window
void AFutsalCameraDirector::SetupVideo()
{
    for (TActorIterator<ALevelSequenceActor> It(GetWorld()); It; ++It) { SeqActor = *It; break; }
    if (SeqActor.IsValid() && SeqActor->GetSequence())
    {
        // The clip sequence starts at quarter frame 25120 (= video frame index 13900).
        if (SeqActor->GetSequence()->GetName().Contains(TEXT("clip"))) VideoFrameOffset = 25120 - 11220;
        for (int32 i = 0; i < QuarterNames.Num(); ++i)
            if (SeqActor->GetSequence()->GetName().Contains(QuarterNames[i])) { Quarter = i; VideoFramesDir = FString::Printf(TEXT("Movies/%sFrames"), *QuarterNames[i]); }
    }
    VideoTex = UTexture2D::CreateTransient(480, 270, PF_B8G8R8A8);
    if (!VideoTex || !GEngine || !GEngine->GameViewport) return;
    VideoTex->SRGB = true;
    VideoTex->UpdateResource();
    VideoBrush = MakeShared<FSlateBrush>();
    VideoBrush->SetResourceObject(VideoTex);
    VideoBrush->ImageSize = FVector2D(480.f, 270.f);
    VideoWidget =
        SNew(SBox).HAlign(HAlign_Right).VAlign(VAlign_Bottom).Padding(FMargin(0.f, 0.f, 24.f, 24.f))
        [
            SNew(SBorder).Padding(3.f).BorderBackgroundColor(FLinearColor::Black)
            [
                SNew(SBox).WidthOverride(480.f).HeightOverride(270.f)
                [ SNew(SImage).Image(VideoBrush.Get()) ]
            ]
        ];
    GEngine->GameViewport->AddViewportWidgetContent(VideoWidget.ToSharedRef(), 10);
    VideoWidget->SetVisibility(bShowVideo ? EVisibility::HitTestInvisible : EVisibility::Collapsed);
}

void AFutsalCameraDirector::EndPlay(const EEndPlayReason::Type Reason)
{
    if (VideoWidget.IsValid() && GEngine && GEngine->GameViewport)
        GEngine->GameViewport->RemoveViewportWidgetContent(VideoWidget.ToSharedRef());
    VideoWidget.Reset();
    Super::EndPlay(Reason);
}

void AFutsalCameraDirector::ToggleVideo()
{
    bShowVideo = !bShowVideo;
    if (VideoWidget.IsValid()) VideoWidget->SetVisibility(bShowVideo ? EVisibility::HitTestInvisible : EVisibility::Collapsed);
    ShowLabel(bShowVideo ? TEXT("Video window on") : TEXT("Video window off"), 2.f);
}

int32 AFutsalCameraDirector::GetVideoFrameIndex() const
{
    if (!SeqActor.IsValid()) return -1;
    ULevelSequencePlayer* P = SeqActor->GetSequencePlayer();
    if (!P) return -1;
    const int32 F = P->GetCurrentTime().Time.FrameNumber.Value + VideoFrameOffset;   // display-rate frames (30 fps)
    return FMath::Clamp(F, 0, VideoFrameCount - 1);
}

void AFutsalCameraDirector::UpdateVideo()
{
    if (!bShowVideo || !VideoTex) return;
    const int32 Idx = GetVideoFrameIndex();
    if (Idx < 0 || Idx == ShownFrame) return;
    const FString Path = FPaths::ProjectContentDir() / VideoFramesDir / FString::Printf(TEXT("f_%05d.jpg"), Idx);
    TArray<uint8> Bytes;
    if (!FFileHelper::LoadFileToArray(Bytes, *Path)) return;
    IImageWrapperModule& IW = FModuleManager::LoadModuleChecked<IImageWrapperModule>(TEXT("ImageWrapper"));
    TSharedPtr<IImageWrapper> W = IW.CreateImageWrapper(EImageFormat::JPEG);
    TArray<uint8> Raw;
    if (!W.IsValid() || !W->SetCompressed(Bytes.GetData(), Bytes.Num()) || !W->GetRaw(ERGBFormat::BGRA, 8, Raw)) return;
    if (W->GetWidth() != 480 || W->GetHeight() != 270) return;
    uint8* Buf = static_cast<uint8*>(FMemory::Malloc(Raw.Num()));
    FMemory::Memcpy(Buf, Raw.GetData(), Raw.Num());
    FUpdateTextureRegion2D* Region = new FUpdateTextureRegion2D(0, 0, 0, 0, 480, 270);
    VideoTex->UpdateTextureRegions(0, 1, Region, 480 * 4, 4, Buf,
        [](uint8* SrcData, const FUpdateTextureRegion2D* Regions) { FMemory::Free(SrcData); delete Regions; });
    ShownFrame = Idx;
}

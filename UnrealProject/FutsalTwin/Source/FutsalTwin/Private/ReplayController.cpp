#include "ReplayController.h"
#include "ReplayCharacter.h"
#include "Engine/StaticMesh.h"
#include "Engine/StaticMeshActor.h"
#include "Engine/SkeletalMesh.h"
#include "Animation/SkeletalMeshActor.h"
#include "Animation/AnimSequenceBase.h"
#include "Components/StaticMeshComponent.h"
#include "Components/SkeletalMeshComponent.h"
#include "Components/PoseableMeshComponent.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Materials/Material.h"
#include "UObject/ConstructorHelpers.h"
#include "Kismet/GameplayStatics.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "Dom/JsonObject.h"

// ---- helpers ----------------------------------------------------------------
namespace
{
    static bool ReadTextFile(const FString& Path, FString& Out)
    {
        return FFileHelper::LoadFileToString(Out, *Path);
    }

    static void SplitCSV(const FString& Line, TArray<FString>& Out)
    {
        Out.Reset();
        int32 Start = 0;
        for (int32 i = 0; i < Line.Len(); ++i)
        {
            if (Line[i] == TEXT(','))
            {
                Out.Add(Line.Mid(Start, i - Start));
                Start = i + 1;
            }
        }
        Out.Add(Line.Mid(Start));
    }

    static int32 IndexOf(const TArray<FString>& Header, const TCHAR* Name)
    {
        return Header.IndexOfByPredicate([&](const FString& S){ return S.Equals(Name, ESearchCase::IgnoreCase); });
    }

    static bool ParseCSV(const FString& Path, TArray<FTrackFrame>& OutRows, bool bBall)
    {
        FString Text;
        if (!ReadTextFile(Path, Text)) return false;
        TArray<FString> Lines;
        Text.ParseIntoArrayLines(Lines);
        if (Lines.Num() < 2) return false;
        TArray<FString> Header;
        SplitCSV(Lines[0], Header);
        const int32 iFrame = IndexOf(Header, TEXT("frame"));
        const int32 iT     = IndexOf(Header, TEXT("t_s"));
        const int32 iX     = IndexOf(Header, TEXT("x_m"));
        const int32 iY     = IndexOf(Header, TEXT("y_m"));
        const int32 iZ     = IndexOf(Header, TEXT("z_m"));
        const int32 iYaw   = IndexOf(Header, TEXT("yaw_deg"));
        if (iFrame < 0 || iX < 0 || iY < 0) return false;
        OutRows.Reserve(Lines.Num() - 1);
        TArray<FString> Cols;
        for (int32 i = 1; i < Lines.Num(); ++i)
        {
            if (Lines[i].Len() == 0) continue;
            SplitCSV(Lines[i], Cols);
            if (Cols.Num() <= iX) continue;
            FTrackFrame R;
            R.Frame  = FCString::Atoi(*Cols[iFrame]);
            R.TSec   = iT   >= 0 ? FCString::Atof(*Cols[iT])   : 0.f;
            R.X      = FCString::Atof(*Cols[iX]);
            R.Y      = FCString::Atof(*Cols[iY]);
            R.Z      = (bBall && iZ >= 0) ? FCString::Atof(*Cols[iZ]) : 0.f;
            R.YawDeg = iYaw >= 0 ? FCString::Atof(*Cols[iYaw]) : 0.f;
            OutRows.Add(R);
        }
        return OutRows.Num() > 0;
    }
}

// ---- AReplayController ------------------------------------------------------

AReplayController::AReplayController()
{
    PrimaryActorTick.bCanEverTick = true;
    PrimaryActorTick.bStartWithTickEnabled = true;

    // Assets: Manny mesh + walk animation, sphere for ball + marker
    static ConstructorHelpers::FObjectFinder<USkeletalMesh> MannyFinder(
        TEXT("/Game/Characters/Mannequins/Meshes/SKM_Manny.SKM_Manny"));
    static ConstructorHelpers::FObjectFinder<UAnimSequenceBase> WalkFinder(
        TEXT("/Game/Characters/Mannequins/Animations/Manny/MM_Walk_Fwd.MM_Walk_Fwd"));
    static ConstructorHelpers::FObjectFinder<UStaticMesh> SphMeshFinder(
        TEXT("/Engine/BasicShapes/Sphere.Sphere"));
    if (MannyFinder.Succeeded())    PlayerMesh = MannyFinder.Object;
    if (WalkFinder.Succeeded())     WalkAnim   = WalkFinder.Object;
    if (SphMeshFinder.Succeeded()) { BallMesh = SphMeshFinder.Object; MarkerMesh = SphMeshFinder.Object; }

    TeamColors.Add(TEXT("R"), FLinearColor(0.86f, 0.16f, 0.16f, 1.f));
    TeamColors.Add(TEXT("B"), FLinearColor(0.16f, 0.35f, 0.86f, 1.f));
    TeamColors.Add(TEXT("Y"), FLinearColor(0.94f, 0.84f, 0.23f, 1.f));
}

void AReplayController::BeginPlay()
{
    Super::BeginPlay();
    if (!LoadExport())
    {
        UE_LOG(LogTemp, Error, TEXT("[Replay] LoadExport failed for %s"), *ExportDir);
        return;
    }
    SpawnActors();
    bPlaying = bAutoPlay;
    PlayheadSec = 0.f;
    ApplyFrame(0.f);
    UE_LOG(LogTemp, Display, TEXT("[Replay] Loaded %d players + ball, %.1f s, autoplay=%d"),
           Players.Num(), DurationSec, (int32)bAutoPlay);
}

bool AReplayController::LoadExport()
{
    if (ExportDir.IsEmpty()) return false;
    FString MetaStr, CourtStr;
    if (!ReadTextFile(FPaths::Combine(ExportDir, TEXT("meta.json")),  MetaStr)) return false;
    if (!ReadTextFile(FPaths::Combine(ExportDir, TEXT("court.json")), CourtStr)) return false;

    TSharedPtr<FJsonObject> Meta;
    TSharedRef<TJsonReader<>> MetaReader = TJsonReaderFactory<>::Create(MetaStr);
    if (!FJsonSerializer::Deserialize(MetaReader, Meta) || !Meta.IsValid()) return false;

    TSharedPtr<FJsonObject> Court;
    TSharedRef<TJsonReader<>> CourtReader = TJsonReaderFactory<>::Create(CourtStr);
    if (!FJsonSerializer::Deserialize(CourtReader, Court) || !Court.IsValid()) return false;

    Fps = Meta->GetNumberField(TEXT("fps"));
    DurationSec = Meta->GetNumberField(TEXT("duration_s"));
    const TArray<TSharedPtr<FJsonValue>>* FrameRange = nullptr;
    if (Meta->TryGetArrayField(TEXT("frame_range"), FrameRange) && FrameRange && FrameRange->Num() == 2)
    {
        FrameStart = (int32)(*FrameRange)[0]->AsNumber();
    }
    const TArray<TSharedPtr<FJsonValue>>* SizeArr = nullptr;
    if (Court->TryGetArrayField(TEXT("size_m"), SizeArr) && SizeArr && SizeArr->Num() == 2)
    {
        CourtLm = (float)(*SizeArr)[0]->AsNumber();
        CourtWm = (float)(*SizeArr)[1]->AsNumber();
    }

    const FString PlayersDir = FPaths::Combine(ExportDir, TEXT("players"));
    TArray<FString> Files;
    IFileManager::Get().FindFiles(Files, *FPaths::Combine(PlayersDir, TEXT("*.csv")), true, false);
    Files.Sort();
    Players.Reset();
    for (const FString& F : Files)
    {
        FPlayerTrack Track;
        Track.Jersey = FPaths::GetBaseFilename(F);
        Track.Team   = Track.Jersey.Left(1);
        if (!ParseCSV(FPaths::Combine(PlayersDir, F), Track.Rows, false)) continue;
        Players.Add(Track);
    }

    Ball = FPlayerTrack{};
    ParseCSV(FPaths::Combine(ExportDir, TEXT("ball.csv")), Ball.Rows, true);

    bLoaded = (Players.Num() > 0);
    return bLoaded;
}

void AReplayController::SpawnActors()
{
    UWorld* World = GetWorld();
    if (!World) return;

    USkeletalMesh*   SKM  = PlayerMesh.LoadSynchronous();
    UAnimSequenceBase* Walk = WalkAnim.LoadSynchronous();
    UStaticMesh*     BMesh = BallMesh.LoadSynchronous();
    UStaticMesh*     MMesh = MarkerMesh.LoadSynchronous();

    UMaterialInterface* MarkerBase = LoadObject<UMaterialInterface>(nullptr,
        TEXT("/Engine/BasicShapes/BasicShapeMaterial.BasicShapeMaterial"));

    const FString PoseDir = FPaths::Combine(ExportDir, TEXT("pose_bones"));

    for (FPlayerTrack& P : Players)
    {
        FActorSpawnParameters SP;
        SP.Name = FName(*FString::Printf(TEXT("Player_%s"), *P.Jersey));
        SP.NameMode = FActorSpawnParameters::ESpawnActorNameMode::Requested;
        AReplayCharacter* A = World->SpawnActor<AReplayCharacter>(AReplayCharacter::StaticClass(),
            FVector::ZeroVector, FRotator::ZeroRotator, SP);
        if (!A) continue;
#if WITH_EDITOR
        A->SetActorLabel(SP.Name.ToString());
#endif
        A->Tags.AddUnique(FName(*P.Jersey));
        A->Tags.AddUnique(FName(*P.Team));
        A->Jersey = P.Jersey;
        if (SKM) A->Mesh = SKM;
        if (A->PoseMesh)
        {
            A->PoseMesh->SetMobility(EComponentMobility::Movable);
            if (SKM) A->PoseMesh->SetSkeletalMesh(SKM);
        }
        // Load per-frame SMPL pose CSV
        const FString CsvPath = FPaths::Combine(PoseDir, P.Jersey + TEXT(".csv"));
        if (FPaths::FileExists(CsvPath))
        {
            const bool bOk = A->LoadPoseCSV(CsvPath);
            UE_LOG(LogTemp, Display, TEXT("[Replay] pose CSV %s loaded=%d"), *P.Jersey, (int)bOk);
        }
        else
        {
            UE_LOG(LogTemp, Warning, TEXT("[Replay] pose CSV missing: %s"), *CsvPath);
        }
        P.Actor = A;

        // Team-color marker floating just above the head (~2 m)
        if (MMesh && MarkerBase)
        {
            FActorSpawnParameters MP;
            MP.Name = FName(*FString::Printf(TEXT("Marker_%s"), *P.Jersey));
            MP.NameMode = FActorSpawnParameters::ESpawnActorNameMode::Requested;
            AStaticMeshActor* M = World->SpawnActor<AStaticMeshActor>(AStaticMeshActor::StaticClass(),
                FVector::ZeroVector, FRotator::ZeroRotator, MP);
            if (M)
            {
                UStaticMeshComponent* SMC = M->GetStaticMeshComponent();
                if (SMC) SMC->SetMobility(EComponentMobility::Movable);
                if (SMC)
                {
                    SMC->SetStaticMesh(MMesh);
                    SMC->SetWorldScale3D(FVector(0.25f, 0.25f, 0.25f));
                    UMaterialInstanceDynamic* MID = UMaterialInstanceDynamic::Create(MarkerBase, M);
                    if (MID)
                    {
                        const FLinearColor Col = TeamColors.Contains(P.Team) ? TeamColors[P.Team] : FLinearColor::White;
                        MID->SetVectorParameterValue(TEXT("Color"), Col);
                        SMC->SetMaterial(0, MID);
                    }
                }
                P.Marker = M;
            }
        }
    }

    // Ball
    FActorSpawnParameters BS;
    BS.Name = TEXT("Ball");
    BS.NameMode = FActorSpawnParameters::ESpawnActorNameMode::Requested;
    AStaticMeshActor* BA = World->SpawnActor<AStaticMeshActor>(AStaticMeshActor::StaticClass(),
        FVector::ZeroVector, FRotator::ZeroRotator, BS);
    if (BA)
    {
        UStaticMeshComponent* SMCb = BA->GetStaticMeshComponent();
        if (SMCb) SMCb->SetMobility(EComponentMobility::Movable);
#if WITH_EDITOR
        BA->SetActorLabel(TEXT("Ball"));
#endif
        BA->Tags.AddUnique(TEXT("ball"));
        if (BMesh && SMCb) SMCb->SetStaticMesh(BMesh);
        if (SMCb) SMCb->SetWorldScale3D(FVector(0.22f, 0.22f, 0.22f));
        Ball.Actor = BA;
    }
}

static void SampleTrack(const TArray<FTrackFrame>& Rows, float TSec, FTrackFrame& Out)
{
    if (Rows.Num() == 0) { Out = FTrackFrame{}; return; }
    if (TSec <= Rows[0].TSec)                { Out = Rows[0]; return; }
    if (TSec >= Rows.Last().TSec)            { Out = Rows.Last(); return; }
    int32 Lo = 0, Hi = Rows.Num() - 1;
    while (Hi - Lo > 1)
    {
        int32 Mid = (Lo + Hi) / 2;
        if (Rows[Mid].TSec <= TSec) Lo = Mid; else Hi = Mid;
    }
    const FTrackFrame& A = Rows[Lo];
    const FTrackFrame& B = Rows[Hi];
    const float Denom = FMath::Max(1e-6f, B.TSec - A.TSec);
    const float U = FMath::Clamp((TSec - A.TSec) / Denom, 0.f, 1.f);
    Out.Frame  = A.Frame;
    Out.TSec   = TSec;
    Out.X      = FMath::Lerp(A.X, B.X, U);
    Out.Y      = FMath::Lerp(A.Y, B.Y, U);
    Out.Z      = FMath::Lerp(A.Z, B.Z, U);
    const float DYaw = FMath::UnwindDegrees(B.YawDeg - A.YawDeg);
    Out.YawDeg = A.YawDeg + DYaw * U;
}

void AReplayController::ApplyFrame(float TSec)
{
    for (FPlayerTrack& P : Players)
    {
        if (!P.Actor.IsValid()) continue;
        if (AReplayCharacter* RC = Cast<AReplayCharacter>(P.Actor.Get()))
        {
            // AReplayCharacter positions its own pelvis + drives bones from pose CSV
            RC->SetTimeSeconds(TSec);
        }

        // Team marker follows the tracked (x_m, y_m) position at 2.1 m
        if (P.Marker.IsValid())
        {
            FTrackFrame S; SampleTrack(P.Rows, TSec, S);
            P.Marker->SetActorLocation(CourtToUE(S.X, S.Y, 2.1f));
        }
    }

    if (Ball.Actor.IsValid())
    {
        FTrackFrame S; SampleTrack(Ball.Rows, TSec, S);
        Ball.Actor->SetActorLocation(CourtToUE(S.X, S.Y, S.Z));
    }
}

void AReplayController::Play()  { bPlaying = true;  }
void AReplayController::Pause() { bPlaying = false; }
void AReplayController::SeekSeconds(float TSec)
{
    PlayheadSec = FMath::Clamp(TSec, 0.f, DurationSec);
    if (bLoaded) ApplyFrame(PlayheadSec);
}

void AReplayController::Tick(float DeltaSeconds)
{
    Super::Tick(DeltaSeconds);
    if (!bLoaded || !bPlaying) return;
    PlayheadSec += DeltaSeconds * PlaybackSpeed;
    if (PlayheadSec >= DurationSec) PlayheadSec = 0.f;
    ApplyFrame(PlayheadSec);
}

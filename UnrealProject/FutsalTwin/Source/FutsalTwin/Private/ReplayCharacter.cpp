#include "ReplayCharacter.h"
#include "Components/PoseableMeshComponent.h"
#include "Engine/SkeletalMesh.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "UObject/ConstructorHelpers.h"

// ----- CSV helpers ------------------------------------------------------------
namespace
{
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
    static int32 IndexOf(const TArray<FString>& H, const TCHAR* Name)
    {
        return H.IndexOfByPredicate([&](const FString& S){ return S.Equals(Name, ESearchCase::IgnoreCase); });
    }

    /**
     * SMPL -> UE coordinate frame transform for a rotation quaternion.
     * SMPL: right-handed, +X right, +Y up, +Z forward, w-first (w,x,y,z).
     * UE:   left-handed,  +X forward, +Y right, +Z up, FQuat is (x,y,z,w).
     *
     * Change-of-basis matrix M with v_ue = M v_smpl:
     *     x_ue = z_smpl (forward),  y_ue = x_smpl (right),  z_ue = -y_smpl (up)
     * det(M) = -1 (proper RH->LH reflection).
     *
     * For a rotation R_smpl -> R_ue = M R_smpl M^-1. In axis-angle form the axis
     * transforms as n_ue = M n_smpl and the angle sign flips (because det = -1).
     * For a quaternion q_smpl = (w, x, y, z):
     *     q_ue = (w, -z, -x, y)   [w unchanged, xyz negated after permutation]
     * In UE's FQuat(x, y, z, w) constructor order: FQuat(-Z, -X, Y, W).
     */
    static FQuat SMPLQuatToUE(float W, float X, float Y, float Z)
    {
        return FQuat(-Z, -X, Y, W).GetNormalized();
    }

    /** Parse a floating-point cell to double, robust to blanks. */
    static float PF(const FString& S) { return S.IsEmpty() ? 0.f : FCString::Atof(*S); }
}

// ----- SMPL joint -> Manny bone mapping --------------------------------------
// body_pose indices 1..23 come from SMPL. Index 0 = pelvis (root/global orient).
const TArray<FName>& AReplayCharacter::SmplToMannyBoneNames()
{
    static const TArray<FName> Names = {
        TEXT("pelvis"),       // 0  root
        TEXT("thigh_l"),      // 1  left_hip
        TEXT("thigh_r"),      // 2  right_hip
        TEXT("spine_01"),     // 3  spine1
        TEXT("calf_l"),       // 4  left_knee
        TEXT("calf_r"),       // 5  right_knee
        TEXT("spine_02"),     // 6  spine2
        TEXT("foot_l"),       // 7  left_ankle
        TEXT("foot_r"),       // 8  right_ankle
        TEXT("spine_03"),     // 9  spine3
        TEXT("ball_l"),       // 10 left_foot
        TEXT("ball_r"),       // 11 right_foot
        TEXT("neck_01"),      // 12 neck
        TEXT("clavicle_l"),   // 13 left_collar
        TEXT("clavicle_r"),   // 14 right_collar
        TEXT("head"),         // 15 head
        TEXT("upperarm_l"),   // 16 left_shoulder
        TEXT("upperarm_r"),   // 17 right_shoulder
        TEXT("lowerarm_l"),   // 18 left_elbow
        TEXT("lowerarm_r"),   // 19 right_elbow
        TEXT("hand_l"),       // 20 left_wrist
        TEXT("hand_r"),       // 21 right_wrist
        NAME_None,            // 22 left_hand (finger group not driven)
        NAME_None,            // 23 right_hand
    };
    return Names;
}

// ----- Actor lifecycle -------------------------------------------------------
AReplayCharacter::AReplayCharacter()
{
    PrimaryActorTick.bCanEverTick = false;
    PoseMesh = CreateDefaultSubobject<UPoseableMeshComponent>(TEXT("PoseMesh"));
    RootComponent = PoseMesh;
    static ConstructorHelpers::FObjectFinder<USkeletalMesh> MannyFinder(
        TEXT("/Game/Characters/Mannequins/Meshes/SKM_Manny.SKM_Manny"));
    if (MannyFinder.Succeeded()) Mesh = MannyFinder.Object;
}

void AReplayCharacter::BeginPlay()
{
    Super::BeginPlay();
    USkeletalMesh* M = Mesh.LoadSynchronous();
    if (M && PoseMesh) PoseMesh->SetSkeletalMesh(M);
    CacheRestPose();
}

void AReplayCharacter::CacheRestPose()
{
    RestComponentRot.Reset();
    if (!PoseMesh) return;
    const TArray<FName>& Names = SmplToMannyBoneNames();
    for (const FName& Bone : Names)
    {
        if (Bone == NAME_None) continue;
        const FRotator R = PoseMesh->GetBoneRotationByName(Bone, EBoneSpaces::ComponentSpace);
        RestComponentRot.Add(Bone, FQuat(R));
    }
    bRestCached = true;
    UE_LOG(LogTemp, Display, TEXT("[Pose] cached rest for %d bones"), RestComponentRot.Num());
}

// ----- CSV loader -------------------------------------------------------------
bool AReplayCharacter::LoadPoseCSV(const FString& CsvPath)
{
    FString Text;
    if (!FFileHelper::LoadFileToString(Text, *CsvPath)) return false;
    TArray<FString> Lines; Text.ParseIntoArrayLines(Lines);
    if (Lines.Num() < 2) return false;

    TArray<FString> Header; SplitCSV(Lines[0], Header);
    const int32 iFrame = IndexOf(Header, TEXT("frame"));
    const int32 iT     = IndexOf(Header, TEXT("t_s"));
    const int32 iP     = IndexOf(Header, TEXT("present"));
    const int32 iPX    = IndexOf(Header, TEXT("pelvis_x"));
    const int32 iPY    = IndexOf(Header, TEXT("pelvis_y"));
    const int32 iPZ    = IndexOf(Header, TEXT("pelvis_z"));
    const int32 iYaw   = IndexOf(Header, TEXT("root_yaw"));

    // Locate j00_qw..j23_qz. Store index of j??_qw for each joint; other components at +1..+3.
    TArray<int32> JQW; JQW.Init(-1, 24);
    for (int32 k = 0; k < 24; ++k)
    {
        FString Name = FString::Printf(TEXT("j%02d_qw"), k);
        JQW[k] = IndexOf(Header, *Name);
    }
    if (iFrame < 0 || iP < 0 || JQW[0] < 0)
    {
        UE_LOG(LogTemp, Warning, TEXT("[Pose] CSV missing required columns: %s"), *CsvPath);
        return false;
    }

    Frames.Reset(Lines.Num() - 1);
    TArray<FString> Cols;
    for (int32 li = 1; li < Lines.Num(); ++li)
    {
        if (Lines[li].Len() == 0) continue;
        SplitCSV(Lines[li], Cols);
        if (Cols.Num() < JQW[23] + 4) continue;

        FPoseFrame F;
        F.Frame      = FCString::Atoi(*Cols[iFrame]);
        F.TSec       = PF(Cols[iT]);
        F.bPresent   = FCString::Atoi(*Cols[iP]) != 0;
        F.Pelvis     = FVector(PF(Cols[iPX]), PF(Cols[iPY]), PF(Cols[iPZ]));
        F.RootYawDeg = PF(Cols[iYaw]);
        F.BoneQuatSMPL.SetNum(24);
        for (int32 k = 0; k < 24; ++k)
        {
            const int32 c = JQW[k];
            const float qw = PF(Cols[c + 0]);
            const float qx = PF(Cols[c + 1]);
            const float qy = PF(Cols[c + 2]);
            const float qz = PF(Cols[c + 3]);
            // Store as FQuat but keeping SMPL semantics; conversion is done at
            // runtime so we can iterate on the mapping without re-parsing.
            F.BoneQuatSMPL[k] = FQuat(qx, qy, qz, qw);
        }
        Frames.Add(F);
    }
    UE_LOG(LogTemp, Display, TEXT("[Pose] loaded %d frames from %s"), Frames.Num(), *CsvPath);
    return Frames.Num() > 0;
}

static void SampleFrames(const TArray<FPoseFrame>& Rows, float TSec, FPoseFrame& Out)
{
    if (Rows.Num() == 0) { Out = FPoseFrame{}; return; }
    if (TSec <= Rows[0].TSec) { Out = Rows[0]; return; }
    if (TSec >= Rows.Last().TSec) { Out = Rows.Last(); return; }
    int32 Lo = 0, Hi = Rows.Num() - 1;
    while (Hi - Lo > 1)
    {
        int32 Mid = (Lo + Hi) / 2;
        if (Rows[Mid].TSec <= TSec) Lo = Mid; else Hi = Mid;
    }
    // Nearest neighbour to avoid rotation lerp issues near flip frames.
    Out = (TSec - Rows[Lo].TSec) < (Rows[Hi].TSec - TSec) ? Rows[Lo] : Rows[Hi];
}

// ----- Per-frame pose apply ---------------------------------------------------
void AReplayCharacter::SetTimeSeconds(float TSec)
{
    if (!PoseMesh || Frames.Num() == 0) return;
    FPoseFrame F; SampleFrames(Frames, TSec, F);
    if (!F.bPresent) return;

    // Root actor placement: pelvis is in court meters (RH, +X toward one end, +Y toward
    // one side). UE world is LH cm, so we flip Y and scale to cm. Z is on the ground
    // (feet locked to floor); Manny hip is ~0.95 m above ground already in the mesh.
    const FVector RootLoc(F.Pelvis.X * 100.f, -F.Pelvis.Y * 100.f, 0.f);
    const FRotator RootRot(0.f, -F.RootYawDeg, 0.f);
    SetActorLocationAndRotation(RootLoc, RootRot);

    if (!bDriveBones || !bRestCached) return;

    // Delta retarget: SMPL rest has identity local rotations everywhere, so the
    // COMPONENT rotation at rest is identity for every joint, and Delta[k] = the
    // exported component quat. Applied in component space:
    //     NewComp[B] = Delta_UE * MannyRestComp[B]
    // which rotates the bone in world/component space by Delta_UE from its rest.
    // The pelvis (joint 0) is intentionally NOT driven here — the actor yaw
    // already carries the tracked heading, and driving pelvis would double-rotate.
    const TArray<FName>& Names = SmplToMannyBoneNames();
    for (int32 k = 1; k < 24; ++k)
    {
        const FName& Bone = Names[k];
        if (Bone == NAME_None) continue;
        const FQuat* RestQ = RestComponentRot.Find(Bone);
        if (!RestQ) continue;

        const FQuat& Q = F.BoneQuatSMPL[k];
        // DIAGNOSTIC: force identity delta. If Manny stays in rest pose, the
        // retarget setter chain is OK and only SMPLQuatToUE needs fixing.
        // If Manny is still upside-down, the setter or rest cache is wrong.
        const FQuat Delta = FQuat::Identity;
        (void)Q;
        const FQuat NewQ = Delta * (*RestQ);
        PoseMesh->SetBoneRotationByName(Bone, NewQ.Rotator(), EBoneSpaces::ComponentSpace);
    }
}

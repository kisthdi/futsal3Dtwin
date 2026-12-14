"""Venue textures are projected footage with non-power-of-two sizes (e.g. 1092 x 144). UE builds no mipmaps
for those, so fine detail (awning stripes, board lettering, court lines) aliases and shimmers grey <-> photo
as the camera moves. Stretch every texture under /Game/Venue to a power of two so it gets a full mip chain."""
import unreal
EAL = unreal.EditorAssetLibrary
n = 0
for p in EAL.list_assets('/Game/Venue', recursive=True, include_folder=False):
    a = unreal.load_asset(p)
    if not isinstance(a, unreal.Texture2D): continue
    a.set_editor_property('power_of_two_mode', unreal.TexturePowerOfTwoSetting.STRETCH_TO_POWER_OF_TWO)
    a.set_editor_property('mip_gen_settings', unreal.TextureMipGenSettings.TMGS_FROM_TEXTURE_GROUP)
    a.set_editor_property('filter', unreal.TextureFilter.TF_TRILINEAR)
    EAL.save_asset(p, only_if_is_dirty=False); n += 1
print('mip fix: textures', n)

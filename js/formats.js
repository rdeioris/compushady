// Pixel formats (DXGI values, as in compushady.formats). Generated from python/compushady/formats.py.

export const R32G32B32A32_FLOAT = 2;
export const R32G32B32A32_UINT = 3;
export const R32G32B32A32_SINT = 4;
export const R32G32B32_FLOAT = 6;
export const R32G32B32_UINT = 7;
export const R32G32B32_SINT = 8;
export const R16G16B16A16_FLOAT = 10;
export const R16G16B16A16_UNORM = 11;
export const R16G16B16A16_UINT = 12;
export const R16G16B16A16_SNORM = 13;
export const R16G16B16A16_SINT = 14;
export const R32G32_FLOAT = 16;
export const R32G32_UINT = 17;
export const R32G32_SINT = 18;
export const R10G10B10A2_UNORM = 24;
export const R10G10B10A2_UINT = 25;
export const R8G8B8A8_UNORM = 28;
export const R8G8B8A8_UNORM_SRGB = 29;
export const R8G8B8A8_UINT = 30;
export const R8G8B8A8_SNORM = 31;
export const R8G8B8A8_SINT = 32;
export const R16G16_FLOAT = 34;
export const R16G16_UNORM = 35;
export const R16G16_UINT = 36;
export const R16G16_SNORM = 37;
export const R16G16_SINT = 38;
export const D32_FLOAT = 40;
export const R32_FLOAT = 41;
export const R32_UINT = 42;
export const R32_SINT = 43;
export const R8G8_UNORM = 49;
export const R8G8_UINT = 50;
export const R8G8_SNORM = 51;
export const R8G8_SINT = 52;
export const R16_FLOAT = 54;
export const R16_UNORM = 55;
export const R16_UINT = 57;
export const R16_SNORM = 58;
export const R16_SINT = 59;
export const R8_UNORM = 61;
export const R8_UINT = 62;
export const R8_SNORM = 63;
export const R8_SINT = 64;
export const B8G8R8A8_UNORM = 87;
export const B8G8R8A8_UNORM_SRGB = 91;

const PIXEL_SIZE = {
  [R32G32B32A32_FLOAT]: 16,
  [R32G32B32A32_UINT]: 16,
  [R32G32B32A32_SINT]: 16,
  [R32G32B32_FLOAT]: 12,
  [R32G32B32_UINT]: 12,
  [R32G32B32_SINT]: 12,
  [R16G16B16A16_FLOAT]: 8,
  [R16G16B16A16_UNORM]: 8,
  [R16G16B16A16_UINT]: 8,
  [R16G16B16A16_SNORM]: 8,
  [R16G16B16A16_SINT]: 8,
  [R32G32_FLOAT]: 8,
  [R32G32_UINT]: 8,
  [R32G32_SINT]: 8,
  [R10G10B10A2_UNORM]: 4,
  [R10G10B10A2_UINT]: 4,
  [R8G8B8A8_UNORM]: 4,
  [R8G8B8A8_UNORM_SRGB]: 4,
  [R8G8B8A8_UINT]: 4,
  [R8G8B8A8_SNORM]: 4,
  [R8G8B8A8_SINT]: 4,
  [R16G16_FLOAT]: 4,
  [R16G16_UNORM]: 4,
  [R16G16_UINT]: 4,
  [R16G16_SNORM]: 4,
  [R16G16_SINT]: 4,
  [D32_FLOAT]: 4,
  [R32_FLOAT]: 4,
  [R32_UINT]: 4,
  [R32_SINT]: 4,
  [R8G8_UNORM]: 2,
  [R8G8_UINT]: 2,
  [R8G8_SNORM]: 2,
  [R8G8_SINT]: 2,
  [R16_FLOAT]: 2,
  [R16_UNORM]: 2,
  [R16_UINT]: 2,
  [R16_SNORM]: 2,
  [R16_SINT]: 2,
  [R8_UNORM]: 1,
  [R8_UINT]: 1,
  [R8_SNORM]: 1,
  [R8_SINT]: 1,
  [B8G8R8A8_UNORM]: 4,
  [B8G8R8A8_UNORM_SRGB]: 4,
};

/** Bytes per pixel of `format`. */
export function getPixelSize(format) {
  const size = PIXEL_SIZE[format];
  if (size === undefined) throw new Error(`unknown pixel format ${format}`);
  return size;
}

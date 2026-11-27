// Pixel formats (DXGI values, as in compushady.formats).

export declare const R32G32B32A32_FLOAT: 2;
export declare const R32G32B32A32_UINT: 3;
export declare const R32G32B32A32_SINT: 4;
export declare const R32G32B32_FLOAT: 6;
export declare const R32G32B32_UINT: 7;
export declare const R32G32B32_SINT: 8;
export declare const R16G16B16A16_FLOAT: 10;
export declare const R16G16B16A16_UNORM: 11;
export declare const R16G16B16A16_UINT: 12;
export declare const R16G16B16A16_SNORM: 13;
export declare const R16G16B16A16_SINT: 14;
export declare const R32G32_FLOAT: 16;
export declare const R32G32_UINT: 17;
export declare const R32G32_SINT: 18;
export declare const R10G10B10A2_UNORM: 24;
export declare const R10G10B10A2_UINT: 25;
export declare const R8G8B8A8_UNORM: 28;
export declare const R8G8B8A8_UNORM_SRGB: 29;
export declare const R8G8B8A8_UINT: 30;
export declare const R8G8B8A8_SNORM: 31;
export declare const R8G8B8A8_SINT: 32;
export declare const R16G16_FLOAT: 34;
export declare const R16G16_UNORM: 35;
export declare const R16G16_UINT: 36;
export declare const R16G16_SNORM: 37;
export declare const R16G16_SINT: 38;
/** Depth target of a `Rasterizer`. */
export declare const D32_FLOAT: 40;
export declare const R32_FLOAT: 41;
export declare const R32_UINT: 42;
export declare const R32_SINT: 43;
export declare const R8G8_UNORM: 49;
export declare const R8G8_UINT: 50;
export declare const R8G8_SNORM: 51;
export declare const R8G8_SINT: 52;
export declare const R16_FLOAT: 54;
export declare const R16_UNORM: 55;
export declare const R16_UINT: 57;
export declare const R16_SNORM: 58;
export declare const R16_SINT: 59;
export declare const R8_UNORM: 61;
export declare const R8_UINT: 62;
export declare const R8_SNORM: 63;
export declare const R8_SINT: 64;
export declare const B8G8R8A8_UNORM: 87;
export declare const B8G8R8A8_UNORM_SRGB: 91;

/** Bytes per pixel of `format`. */
export declare function getPixelSize(format: number): number;

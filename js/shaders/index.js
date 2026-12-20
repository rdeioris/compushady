// compushady/shaders: the shader compilers, as in Python's `compushady.shaders`.
//
//   import { wgsl } from 'compushady/shaders';
//   const shader = wgsl.compile(source);
export * as wgsl from './wgsl.js';
export * as glsl from './glsl.js';
export * as spirv from './spirv.js';
export { Shader as ShaderBlob } from '../compushady.js';

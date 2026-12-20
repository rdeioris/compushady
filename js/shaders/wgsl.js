// compushady/shaders/wgsl, as in Python's `compushady.shaders.wgsl`: `compile(source, entryPoint, target)`.
// Resources are assigned to CBV/SRV/UAV/sampler slots in `@group/@binding` order.
import { wgsl } from '../compushady.js';

export const compile = wgsl.compile;

Fifth alpha of the Rust rewrite: a fix for the Raspberry Pi 5, and the Linux aarch64 wheel that 1.0.0a4 was missing. If you come from 1.0.0a3, read the [1.0.0a4 notes](https://github.com/rdeioris/compushady/releases/tag/v1.0.0a4) too: most of what is new, and the breaking changes, are there.

## Fixed

* **Vulkan**: a shader writing to several textures of one HLSL type (two `RWTexture2D<float4>`, for example) stored wrong values on GPUs without `shaderStorageImageWriteWithoutFormat`, such as the Raspberry Pi 5's. This was new in 1.0.0a4. Shaders mixing one- and four-channel textures, wrong there in earlier versions too, are fixed as well.

## Changed

* The wheels and the npm package no longer contain folder names of the machines that built them.
* Updated dependencies that had been yanked from crates.io (`serde`, `pin-project-lite`, `owned_ttf_parser`), and `ab_glyph` to match.

## Known problems

* On those same GPUs, a texture that is still a function argument in the compiled shader keeps the old behaviour.
* HTML pages: on a system with no fonts at all, Backspace does nothing in text inputs. Install a font, or give the page one with `add_font`.

## Install

* **Python**: `pip install compushady==1.0.0a5`. The wheels are attached below: Windows x64, Linux x86_64, Linux aarch64 and macOS universal2, for Python 3.6+.
* **Rust**: `compushady = "1.0.0-alpha.5"`.
* **Browsers**: `npm install compushady@alpha`.

**Full changelog:** https://github.com/rdeioris/compushady/compare/v1.0.0a4...v1.0.0a5

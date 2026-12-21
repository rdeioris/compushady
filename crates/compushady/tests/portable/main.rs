//! Tests that run natively and in a browser (scripts/test_web.py).
//!
//! Each test is an `async` body over one device, written with the calls a browser allows: no
//! blocking readbacks (`readback_async`), devices from `Device::request_async`. Natively it is
//! a `#[test]` that runs the body on every backend `BackendKind::for_tests()` lists
//! (`COMPUSHADY_TEST_BACKEND` picks one); on wasm32 a `#[wasm_bindgen_test]` on the browser's
//! WebGPU device, or its WebGL2 one (`COMPUSHADY_TEST_WEB_BACKEND=webgl2` when building; what
//! needs compute is skipped there).

#[cfg(target_arch = "wasm32")]
wasm_bindgen_test::wasm_bindgen_test_configure!(run_in_browser);

/// `portable_test!(async fn name(device) { ... })`: see the module documentation.
macro_rules! portable_test {
    ($(#[$meta:meta])* async fn $name:ident($device:ident) $body:block) => {
        $(#[$meta])*
        #[cfg(not(target_arch = "wasm32"))]
        #[test]
        fn $name() {
            for $device in crate::common::native_devices() {
                pollster::block_on(async { $body });
            }
        }

        $(#[$meta])*
        #[cfg(target_arch = "wasm32")]
        #[wasm_bindgen_test::wasm_bindgen_test]
        async fn $name() {
            let $device = crate::common::web_device().await;
            $body
        }
    };
}

mod common;

mod buffer;
mod compute;
mod rasterizer;
mod texture;

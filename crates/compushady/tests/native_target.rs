//! Adopting a texture someone else owns and wants back as a render target (an OpenXR swapchain
//! image): a D3D12 resource made here, outside compushady, in RENDER_TARGET or DEPTH_WRITE.
#![cfg(all(windows, feature = "d3d12"))]

mod debug_common;
use compushady::*;
use debug_common::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
const GREEN: [f32; 4] = [0.0, 1.0, 0.0, 1.0];

fn d3d12() -> Option<Device> {
    devices().into_iter().find(|d| d.backend() == BackendKind::D3D12)
}

/// A committed 16x16 texture of the device behind `device`, created in `state`.
fn foreign(device: &Device, format: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
    let raw = device.export_native().unwrap().handles[0] as usize as *mut std::ffi::c_void;
    let d3d: ID3D12Device = unsafe { windows::core::IUnknown::from_raw_borrowed(&raw) }.unwrap().cast().unwrap();
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 16,
        Height: 16,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: flags,
        ..Default::default()
    };
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut out: Option<ID3D12Resource> = None;
    unsafe { d3d.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut out) }.unwrap();
    out.unwrap()
}

fn native(resource: &ID3D12Resource, state: u32) -> NativeResource {
    NativeResource { version: NATIVE_VERSION, handles: [resource.as_raw() as usize as u64, 0], offset: 0, state }
}

fn pixels(device: &Device, t: &Texture) -> Vec<u8> {
    let rb = device.create_buffer(BufferDesc { size: t.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    t.copy_to(&rb, &CopyRegion::default()).unwrap();
    rb.readback2d(t.row_pitch(), t.info().width(), t.info().height(), 4).unwrap()
}

fn clear(device: &Device, target: &Texture, colour: [f32; 4]) {
    let mut list = device.create_command_list().unwrap();
    list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: target, load: Load::Clear(colour), store: true }], depth: None }).unwrap();
    list.end_render().unwrap();
    device.submit(list).unwrap().wait().unwrap();
}

/// Frame after frame into a texture that rests in RENDER_TARGET, with copies in between (which
/// leave it elsewhere inside their list): the debug layer checks every state the lists assume.
#[test]
fn a_render_target_is_drawn_to_where_it_rests() {
    let Some(device) = d3d12() else { return };
    let resource = foreign(&device, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_RENDER_TARGET);
    let desc = TextureDesc::d2(16, 16, Format::R8G8B8A8_UNORM);
    let t = unsafe { device.adopt_texture(&native(&resource, NATIVE_STATE_RENDER_TARGET), desc) }.unwrap();
    clear(&device, &t, RED);
    clear(&device, &t, GREEN);
    assert_eq!(&pixels(&device, &t)[..4], &[0, 255, 0, 255]);
    clear(&device, &t, RED);
    assert_eq!(&pixels(&device, &t)[..4], &[255, 0, 0, 255]);
    // A recorded list: its settle tail returns the texture after the body's copy.
    let rb = device.create_buffer(BufferDesc { size: t.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    let mut list = device.create_reusable_command_list().unwrap();
    list.copy(&t, &rb, &CopyRegion::default()).unwrap();
    let recorded = list.finish().unwrap();
    for _ in 0..2 {
        device.submit_recorded(&recorded).unwrap().wait().unwrap();
        clear(&device, &t, GREEN);
    }
    assert!(matches!(t.export_native(), Err(Error::Unsupported(_))));
    drop(t);
    clean(&device);
}

#[test]
fn a_depth_target_rests_in_depth_write() {
    let Some(device) = d3d12() else { return };
    let colour = device.create_texture(TextureDesc::d2(16, 16, Format::R8G8B8A8_UNORM)).unwrap();
    let resource = foreign(&device, DXGI_FORMAT_D32_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_STATE_DEPTH_WRITE);
    let desc = TextureDesc::d2(16, 16, Format::D32_FLOAT);
    let depth = unsafe { device.adopt_texture(&native(&resource, NATIVE_STATE_DEPTH_WRITE), desc) }.unwrap();
    for _ in 0..2 {
        let mut list = device.create_command_list().unwrap();
        list.begin_render(&RenderPassDesc {
            color: &[ColorTarget { view: &colour, load: Load::Clear(RED), store: true }],
            depth: Some(DepthTarget { view: &depth, load: Load::Clear(1.0), store: true, stencil: Load::DontCare }),
        })
        .unwrap();
        list.end_render().unwrap();
        device.submit(list).unwrap().wait().unwrap();
    }
    drop(depth);
    clean(&device);
}

#[test]
fn the_state_must_fit_the_resource() {
    let Some(device) = d3d12() else { return };
    let resource = foreign(&device, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_RENDER_TARGET);
    let desc = TextureDesc::d2(16, 16, Format::R8G8B8A8_UNORM);
    assert!(matches!(unsafe { device.adopt_texture(&native(&resource, NATIVE_STATE_DEPTH_WRITE), desc) }, Err(Error::Value(_))));
    assert!(matches!(unsafe { device.adopt_texture(&native(&resource, 9), desc) }, Err(Error::Value(_))));
    let buffer = BufferDesc { size: 64, ..Default::default() };
    assert!(matches!(unsafe { device.adopt_buffer(&native(&resource, NATIVE_STATE_RENDER_TARGET), buffer) }, Err(Error::Value(_))));
}

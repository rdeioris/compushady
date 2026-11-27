//! Batched, asynchronous tile mappings of sparse resources.
use compushady::*;

fn devices() -> Vec<Device> {
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    BackendKind::available()
        .into_iter()
        .filter(|b| only.is_none_or(|o| o == *b))
        .filter_map(|b| Device::best(b).ok())
        .filter(|d| d.capabilities().sparse)
        .collect()
}

const TILE: u64 = 64 * 1024;

#[test]
fn sparse_buffer_batch_and_alias() {
    for device in devices() {
        let b = device.backend();
        let heap = device.create_heap(HeapType::Default, 4 * TILE).unwrap();
        let sparse = device.create_buffer(BufferDesc { size: 4 * TILE, sparse: true, ..Default::default() }).unwrap();
        // buffer tiles are the driver's sparse granularity (64KB on D3D12, 4KB on RADV)
        let tile = sparse.tiles().tile_width as u64;
        let tiles_x = sparse.tiles().tiles_x;
        // tiles 0, 1, 2 on heap tiles 0, 1, 2; tile 3 aliases heap tile 0 (same memory as tile 0)
        let fence = sparse
            .bind_tiles_submit(&[
                TileMapping::map(0, 0, 0, &heap, 0),
                TileMapping::map(1, 0, 0, &heap, tile),
                TileMapping::map(2, 0, 0, &heap, 2 * tile),
                TileMapping::map(3, 0, 0, &heap, 0),
            ])
            .unwrap();
        // no wait: the copies are ordered after the mapping on the GPU
        let up = device.create_buffer(BufferDesc { size: 16, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        up.upload(b"compushady tile!", 0).unwrap();
        up.copy_to_submit(&sparse, &CopyRegion { size: 16, ..Default::default() }).unwrap();
        let rb = device.create_buffer(BufferDesc { size: 16, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        sparse.copy_to(&rb, &CopyRegion { size: 16, src_offset: 3 * tile, ..Default::default() }).unwrap();
        assert!(fence.is_done(), "{b:?}");
        assert_eq!(rb.readback(16, 0).unwrap(), b"compushady tile!", "{b:?}: tile 3 shows tile 0's memory");
        // unmap a batch, then remap
        sparse.bind_tiles(&[TileMapping::unmap(3, 0, 0), TileMapping::unmap(2, 0, 0)]).unwrap();
        sparse.bind_tiles(&[TileMapping::map(2, 0, 0, &heap, 0)]).unwrap();
        sparse.copy_to(&rb, &CopyRegion { size: 16, src_offset: 2 * tile, ..Default::default() }).unwrap();
        assert_eq!(rb.readback(16, 0).unwrap(), b"compushady tile!", "{b:?}: tile 2 remapped");
        // validation
        assert!(sparse.bind_tiles(&[TileMapping::map(tiles_x, 0, 0, &heap, 0)]).is_err());
        assert!(sparse.bind_tiles(&[TileMapping::map(0, 0, 0, &heap, 4 * TILE)]).is_err());
    }
}

#[test]
fn sparse_texture_batch() {
    for device in devices() {
        let b = device.backend();
        let texture = device.create_texture(TextureDesc { sparse: true, ..TextureDesc::d2(1024, 1024, Format::R8G8B8A8_UNORM) }).unwrap();
        let (tw, th) = (texture.tiles().tile_width, texture.tiles().tile_height);
        assert!(tw > 0 && th > 0, "{b:?}");
        let heap = device.create_heap(HeapType::Default, 4 * TILE).unwrap();
        // a 2x2 block of tiles in one batch, plus tile (3, 3) aliasing tile (0, 0)
        texture
            .bind_tiles_submit(&[
                TileMapping::map(0, 0, 0, &heap, 0),
                TileMapping::map(1, 0, 0, &heap, TILE),
                TileMapping::map(0, 1, 0, &heap, 2 * TILE),
                TileMapping::map(1, 1, 0, &heap, 3 * TILE),
                TileMapping::map(3, 3, 0, &heap, 0),
            ])
            .unwrap();
        // fill tile (0, 0) through a staging texture, read tile (3, 3)
        let staging = device.create_texture(TextureDesc::d2(tw, th, Format::R8G8B8A8_UNORM)).unwrap();
        let up = device.create_buffer(BufferDesc { size: staging.size(), heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        let data: Vec<u8> = (0..tw * th).flat_map(|i| [(i % 251) as u8, 7, 9, 255]).collect();
        up.upload2d(&data, staging.row_pitch(), tw, th, 4).unwrap();
        up.copy_to(&staging, &CopyRegion::default()).unwrap();
        staging.copy_to(&texture, &CopyRegion { width: tw, height: th, ..Default::default() }).unwrap();
        let back = device.create_texture(TextureDesc::d2(tw, th, Format::R8G8B8A8_UNORM)).unwrap();
        texture.copy_to(&back, &CopyRegion { src_x: 3 * tw, src_y: 3 * th, width: tw, height: th, ..Default::default() }).unwrap();
        let rb = device.create_buffer(BufferDesc { size: back.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        back.copy_to(&rb, &CopyRegion::default()).unwrap();
        assert_eq!(rb.readback2d(back.row_pitch(), tw, th, 4).unwrap(), data, "{b:?}: tile (3, 3) aliases tile (0, 0)");
        // out of range tile
        assert!(texture.bind_tiles(&[TileMapping::map(texture.tiles().tiles_x, 0, 0, &heap, 0)]).is_err());
    }
}

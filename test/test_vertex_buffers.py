import struct
import unittest

import compushady
from compushady import (
    ATTRIBUTE_FLOAT32X2,
    ATTRIBUTE_UNORM8X4,
    CULL_NONE,
    HEAP_DEFAULT,
    HEAP_READBACK,
    HEAP_UPLOAD,
    INDEX_U16,
    Buffer,
    CommandList,
    Rasterizer,
    Texture2D,
    VertexAttribute,
    VertexBufferLayout,
)
from compushady.formats import R8G8B8A8_UNORM
from compushady.shaders import wgsl

SHADER = """
struct Out { @builtin(position) pos: vec4<f32>, @location(0) colour: vec4<f32> };

@vertex
fn vs(@location(0) p: vec2<f32>, @location(3) shift: vec2<f32>, @location(5) colour: vec4<f32>) -> Out {
    var o: Out;
    o.pos = vec4<f32>(p + shift, 0.0, 1.0);
    o.colour = colour;
    return o;
}

@fragment
fn ps(i: Out) -> @location(0) vec4<f32> {
    return i.colour;
}
"""

SIZE = 16
BLACK = (0.0, 0.0, 0.0, 1.0)
RED, GREEN = (255, 0, 0, 255), (0, 255, 0, 255)
# The left half of the target as two triangles, after 16 bytes.
VERTICES = bytes(16) + struct.pack("12f", -1, -1, 0, -1, -1, 1, -1, 1, 0, -1, 0, 1)
# Red where it is, green shifted onto the right half.
INSTANCES = struct.pack("2f4B", 0, 0, *RED) + struct.pack("2f4B", 1, 0, *GREEN)
EXPECTED = ([RED] * (SIZE // 2) + [GREEN] * (SIZE // 2)) * SIZE


def layouts():
    return [
        VertexBufferLayout(8, [VertexAttribute(0, ATTRIBUTE_FLOAT32X2)]),
        VertexBufferLayout(12, [VertexAttribute(3, ATTRIBUTE_FLOAT32X2), VertexAttribute(5, ATTRIBUTE_UNORM8X4, 8)], per_instance=True),
    ]


def raster(**kwargs):
    kwargs.setdefault("vertex_buffers", layouts())
    kwargs.setdefault("rtv_formats", [R8G8B8A8_UNORM])
    return Rasterizer(vs=wgsl.compile(SHADER, "vs"), ps=wgsl.compile(SHADER, "ps"), cull=CULL_NONE, **kwargs)


def upload(data):
    buffer = Buffer(len(data), HEAP_UPLOAD)
    buffer.upload(data)
    return buffer


def pixels(texture):
    readback = Buffer(texture.size, HEAP_READBACK)
    texture.copy_to(readback)
    data = readback.readback2d(texture.row_pitch, texture.width, texture.height, 4)
    return [tuple(data[i : i + 4]) for i in range(0, len(data), 4)]


class VertexBufferTests(unittest.TestCase):
    def setUp(self):
        device = compushady.get_current_device()
        try:
            CommandList()
        except NotImplementedError as e:
            self.skipTest(str(e))
        if not device.has_vertex_buffers:
            self.assertRaises(NotImplementedError, raster)
            self.skipTest("no vertex buffers on this device")
        self.target = Texture2D(SIZE, SIZE, R8G8B8A8_UNORM)
        self.vertices, self.instances = upload(VERTICES), upload(INSTANCES)

    def test_vertices_and_instances(self):
        r = raster()
        cl = CommandList()
        cl.begin_render(color=[(self.target, BLACK)])
        cl.set_vertex_buffer(0, self.vertices, offset=16)
        cl.set_vertex_buffer(1, self.instances)
        cl.draw(r, 6, 2)
        cl.end_render()
        cl.submit().wait()
        self.assertEqual(pixels(self.target), EXPECTED)

    def test_indexed_from_video_memory(self):
        r = raster()
        vertices, instances = Buffer(len(VERTICES), HEAP_DEFAULT), Buffer(len(INSTANCES), HEAP_DEFAULT)
        self.vertices.copy_to(vertices)
        self.instances.copy_to(instances)
        cl = CommandList()
        cl.begin_render(color=[(self.target, BLACK)])
        cl.set_vertex_buffer(0, vertices, 16)
        cl.set_vertex_buffer(1, instances)
        cl.set_index_buffer(upload(struct.pack("6H", *range(6))), format=INDEX_U16)
        cl.draw_indexed(r, 6, 2)
        cl.end_render()
        cl.submit().wait()
        self.assertEqual(pixels(self.target), EXPECTED)

    def test_refusals(self):
        r = raster()
        cl = CommandList()
        with self.assertRaises(Exception):
            cl.set_vertex_buffer(0, self.vertices)  # outside a pass
        cl.begin_render(color=[(self.target, BLACK)])
        self.assertRaises(ValueError, cl.set_vertex_buffer, 0, self.vertices, 2)
        self.assertRaises(ValueError, cl.set_vertex_buffer, 16, self.vertices)
        cl.set_vertex_buffer(0, self.vertices, 16)
        self.assertRaises(ValueError, cl.draw, r, 6, 2)  # slot 1 has no buffer
        cl.set_vertex_buffer(1, self.instances)
        self.assertRaises(ValueError, cl.draw, r, 7, 2)  # past the end
        cl.end_render()

    def test_layouts(self):
        slot = VertexBufferLayout(8, [VertexAttribute(0, ATTRIBUTE_FLOAT32X2)])
        for bad in (VertexBufferLayout(6, slot.attributes), VertexBufferLayout(8, [VertexAttribute(0, 21)]), VertexBufferLayout(8, [VertexAttribute(0, ATTRIBUTE_FLOAT32X2, 4)])):
            self.assertRaises(ValueError, raster, vertex_buffers=[bad])
        # Baked targets draw outside passes, where nothing binds vertex buffers.
        self.assertRaises(ValueError, raster, rtv_formats=None, rtv=[self.target])


if __name__ == "__main__":
    unittest.main()

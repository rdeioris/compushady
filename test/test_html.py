import threading
import unittest

import compushady
import compushady.config
from compushady import Buffer, CommandList, Texture2D, HEAP_READBACK
from compushady.formats import R8G8B8A8_UNORM, R8_UNORM

compushady.config.set_debug(True)

try:
    from compushady.html import Click, Cursor, HtmlView, Input, Navigate
except ImportError as e:
    raise unittest.SkipTest(str(e))

BOX = """<style>html, body { margin: 0 } #box { position: absolute; left: 8px; top: 4px;
width: 16px; height: 8px; background: #f00 }</style><div id=box></div>"""


def pixels(texture):
    """The texture's rows, each a list of 4-byte pixels."""
    readback = Buffer(texture.size, HEAP_READBACK)
    texture.copy_to(readback)
    data, pitch = readback.readback(), texture.row_pitch
    return [[data[y * pitch + x * 4:y * pitch + x * 4 + 4] for x in range(texture.width)] for y in range(texture.height)]


class HtmlTests(unittest.TestCase):
    def view(self, html, width=64, height=32, **kwargs):
        view = HtmlView(width, height, **kwargs)
        view.load_html(html)
        self.assertTrue(view.update(0))
        return view

    def test_render_to(self):
        target = Texture2D(64, 32, R8G8B8A8_UNORM)
        self.view(BOX).render_to(target, clear=(0, 0, 1, 1))
        rows = pixels(target)
        red, blue = b"\xff\x00\x00\xff", b"\x00\x00\xff\xff"
        for y in range(32):
            for x in range(64):
                inside = 8 <= x < 24 and 4 <= y < 12
                self.assertEqual(rows[y][x], red if inside else blue, (x, y))

    def test_draw_records_over_the_target(self):
        target = Texture2D(64, 32, R8G8B8A8_UNORM)
        view = self.view(BOX)
        view.render_to(target, clear=(0, 1, 0, 1))
        view.set_style(view.query("#box"), "background", "#00f")
        self.assertTrue(view.update(0.1))
        commands = CommandList()
        view.draw(commands, target, x=20, y=10)
        commands.submit().wait()
        rows = pixels(target)
        self.assertEqual(rows[5][9], b"\xff\x00\x00\xff")  # the first draw is still there
        self.assertEqual(rows[15][29], b"\x00\x00\xff\xff")  # the second, moved by (20, 10)
        self.assertEqual(rows[0][0], b"\x00\xff\x00\xff")
        self.assertFalse(view.update(0.2))

    def test_invalidate_after_a_dropped_list(self):
        target = Texture2D(64, 32, R8G8B8A8_UNORM)
        view = self.view(BOX)
        dropped = CommandList()
        view.draw(dropped, target)
        del dropped
        view.invalidate()
        view.render_to(target, clear=(0, 0, 0, 1))
        self.assertEqual(pixels(target)[5][9], b"\xff\x00\x00\xff")

    def test_nodes(self):
        view = self.view("<p id=a class=x>one</p><p>two</p>")
        a = view.query("#a")
        self.assertIsInstance(a, int)
        self.assertIsNone(view.query("#none"))
        self.assertEqual([view.text(n) for n in view.query_all("p")], ["one", "two"])
        self.assertEqual(view.query_all("p")[0], a)
        view.set_text(a, "h\u00e9 <b>")
        self.assertEqual(view.text(a), "h\u00e9 <b>")
        self.assertEqual(view.attribute(a, "class"), "x")
        view.set_attribute(a, "class", "")
        self.assertEqual(view.attribute(a, "class"), "")
        view.remove_attribute(a, "class")
        self.assertIsNone(view.attribute(a, "class"))
        view.set_inner_html(a, "".join("<i>{0}</i>".format(i) for i in range(40)))
        self.assertEqual([view.text(n) for n in view.query_all("i")], [str(i) for i in range(40)])

    def test_bounds(self):
        view = self.view(BOX, width=128, height=64, scale=2.0)
        self.assertEqual(view.bounds(view.query("#box")), (16.0, 8.0, 32.0, 16.0))
        view.resize(64, 32)
        view.update(0.1)
        self.assertEqual(view.bounds(view.query("#box")), (8.0, 4.0, 16.0, 8.0))

    def test_errors(self):
        view = self.view("<p id=a>one</p>")
        a = view.query("#a")
        with self.assertRaises(ValueError):
            view.query("p[")
        with self.assertRaises(ValueError):
            view.set_text(a, "a\0b")
        with self.assertRaises(OSError):
            view.set_base_dir("no/such/directory")
        with self.assertRaises(ValueError):
            view.key("NoSuchKey")
        with self.assertRaises(ValueError):
            view.pointer_down(0, 0, button=9)
        for node in (-1, 1 << 96, a + 100000, a + (1 << 64)):
            with self.assertRaises(ValueError):
                view.text(node)
        view.load_html("<p id=a>two</p>")
        with self.assertRaises(ValueError):
            view.text(a)
        self.assertEqual(view.text(view.query("#a")), "two")
        view.update(0.1)
        with self.assertRaises(ValueError) as raised:
            view.render_to(Texture2D(8, 8, R8_UNORM))
        self.assertIn("draw", str(raised.exception))

    def test_events(self):
        view = self.view("""<style>html, body { margin: 0 } a, input { position: absolute; left: 0;
            width: 64px; height: 10px; margin: 0; padding: 0; border: 0 }</style>
            <div id=box style="position: absolute; top: 0; width: 64px; height: 10px; cursor: crosshair"><b>b</b></div>
            <a href="app:go" style="top: 10px">go</a><input id=name style="top: 20px">""")
        view.pointer_move(30, 5)
        view.pointer_down(30, 5)
        view.pointer_up(30, 5)
        events = view.poll_events()
        self.assertIn(Cursor("crosshair"), events)
        self.assertIn(Click(view.query("#box"), "box"), events)
        self.assertEqual(view.poll_events(), [])

        view.pointer_move(5, 15)
        view.pointer_down(5, 15)
        view.pointer_up(5, 15)
        self.assertIn(Navigate("app:go", "GET"), view.poll_events())

        view.pointer_move(5, 25)
        view.pointer_down(5, 25)
        view.pointer_up(5, 25)
        view.update(0.1)
        view.poll_events()
        view.text_input("a")
        view.text_input("\u00e9")
        self.assertEqual([e for e in view.poll_events() if isinstance(e, Input)][-1], Input(view.query("#name"), "name", "a\u00e9"))
        view.key("Backspace")
        view.key("Backspace", pressed=False)
        self.assertEqual([e for e in view.poll_events() if isinstance(e, Input)][-1].value, "a")

    def test_add_resource(self):
        view = HtmlView(64, 32)
        view.add_resource("style.css", b"#box { width: 7px; height: 3px }")
        view.load_html("<link rel=stylesheet href=style.css><div id=box></div>")
        view.update(0)
        self.assertEqual(view.bounds(view.query("#box"))[2:], (7.0, 3.0))

    def test_a_view_belongs_to_its_thread(self):
        views = [self.view("<p id=a>0</p>")]
        errors = []

        def work():
            try:
                views[0].update()
            except ValueError as e:
                errors.append(str(e))
            views.pop()  # freed here, dropped by the next view of the main thread

        thread = threading.Thread(target=work)
        thread.start()
        thread.join()
        self.assertEqual(errors, ["an HTML view is used on the thread that made it"])
        self.assertEqual(views, [])
        self.view(BOX).render_to(Texture2D(64, 32, R8G8B8A8_UNORM))


if __name__ == "__main__":
    unittest.main()

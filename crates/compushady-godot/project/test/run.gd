## The extension's tests: `godot --headless --path project -s test/run.gd` for the CPU, and with a
## window (`--rendering-driver vulkan`, not headless) for the GPU too. The exit code is 0 when all
## pass. The models are those of models/make.py.
extends SceneTree

var failures := 0
var checks := 0
var gpu := RenderingServer.get_rendering_device() != null


func _initialize() -> void:
	# The first frame: before it, no signal of the tree comes.
	await process_frame
	for backend in (["gpu", "cpu"] if gpu else ["cpu"]):
		for test in [models, rows, blocking, pictures, letterbox, output_textures, slices, errors, dropped, many]:
			await test.call(backend)
			print("%s %s: %s" % [backend, test.get_method(), "ok" if failures == 0 else "%d failures so far" % failures])
	await fallback()
	print("%d checks, %d failures" % [checks, failures])
	quit(1 if failures else 0)


func check(what: String, passed: bool) -> void:
	checks += 1
	if not passed:
		failures += 1
		printerr("FAILED: ", what)


func near(what: String, a: PackedFloat32Array, b: PackedFloat32Array, most := 1e-5) -> void:
	var worst := INF if a.size() != b.size() else 0.0
	for i in mini(a.size(), b.size()):
		worst = maxf(worst, absf(a[i] - b[i]))
	check("%s: %d and %d values, off by %s" % [what, a.size(), b.size(), worst], worst <= most)


## The outputs of a run, by the signals; null when it does not end.
func outputs_of(session: OnnxSession, inputs: Dictionary) -> Variant:
	var got := []
	var done := func(outputs: Dictionary) -> void: got.append(outputs)
	var failed := func(error: String) -> void: got.append(error)
	session.completed.connect(done)
	session.failed.connect(failed)
	var error := session.run_async(inputs)
	check("run_async", error == OK)
	check("busy", session.is_busy())
	for frame in 2000:
		if got or error:
			break
		await process_frame
	session.completed.disconnect(done)
	session.failed.disconnect(failed)
	check("one answer", got.size() == 1)
	return got[0] if got else null


func ready(session: OnnxSession) -> void:
	for frame in 2000:
		if session.is_prepared():
			return
		await process_frame
	check("prepared", false)


func models(_backend: String) -> void:
	var model: OnnxModel = load("res://test/models/rows.onnx")
	check("load", model != null)
	check("inputs", model.get_inputs() == ([
		{"name": "x", "type": "float", "shape": PackedInt64Array([-1, 4])},
		{"name": "n", "type": "int64", "shape": PackedInt64Array([3])},
	] as Array[Dictionary]))
	check("outputs", model.get_outputs().map(func(o: Dictionary) -> String: return o.name) == ["y", "twice"])
	var bytes := FileAccess.get_file_as_bytes("res://test/models/rows.onnx")
	check("from_bytes", OnnxModel.from_bytes(bytes).get_inputs() == model.get_inputs())
	check("load_file", OnnxModel.load_file("res://test/models/rows.onnx").get_inputs() == model.get_inputs())
	print("(errors expected from here ...")
	check("no file", OnnxModel.load_file("res://nothing.onnx") == null)
	check("no model", OnnxModel.from_bytes("no model".to_utf8_buffer()) == null)
	check("too few", OnnxTensor.from_float32([2, 2], [1.0]) == null)
	print("... to here)")
	var tensor := OnnxTensor.from_bytes("uint8", [2, 2], [1, 2, 3, 255])
	check("uint8", tensor.get_element_type() == "uint8" and tensor.to_int64_array() == PackedInt64Array([1, 2, 3, 255]))
	check("shape", tensor.get_shape() == PackedInt64Array([2, 2]))


## Free shapes, that change from run to run, and integers.
func rows(backend: String) -> void:
	var session := OnnxSession.create(load("res://test/models/rows.onnx"), {"backend": backend})
	check("waits for shapes", not session.is_prepared() and session.get_backend() == "")
	for count in [1, 3, 3, 2]:
		var x := PackedFloat32Array()
		var y := PackedFloat32Array()
		for row in count:
			for column in 4:
				x.append(row - column * 0.5)
				y.append(x[-1] * 2.0 + 1.0)
		var outputs: Variant = await outputs_of(session, {"x": x, "n": PackedInt64Array([1, -2, 1000000])})
		if not outputs is Dictionary:
			check("rows: %s" % outputs, false)
			return
		check("backend", session.get_backend() == backend)
		near("y", outputs.y.to_float32_array(), y)
		check("y's shape", outputs.y.get_shape() == PackedInt64Array([count, 4]))
		check("twice", outputs.twice.to_int64_array() == PackedInt64Array([2, -4, 2000000]) and outputs.twice.get_element_type() == "int64")


func blocking(backend: String) -> void:
	var session := OnnxSession.create(load("res://test/models/rows.onnx"), {"backend": backend, "shapes": {"x": [2, 4]}})
	var x := PackedFloat32Array([1, 2, 3, 4, 5, 6, 7, 8])
	for time in 3:
		var outputs := session.run({"x": x, "n": PackedInt64Array([time, 0, 0])})
		check("blocking", outputs.size() == 2 and not session.is_busy())
		if outputs.size() == 2:
			near("blocking y", outputs.y.to_float32_array(), [3, 5, 7, 9, 11, 13, 15, 17])
			check("blocking twice", outputs.twice.to_int64_array() == PackedInt64Array([2 * time, 0, 0]))


func picture(width: int, height: int, format := Image.FORMAT_RGBA8) -> Image:
	var image := Image.create(width, height, false, format)
	for y in height:
		for x in width:
			image.set_pixel(x, y, Color8((x * 37 + y * 11) % 256, (x * 5 + y * 71) % 256, (x * y) % 256))
	return image


## What the model sees of a picture.
func seen(session: OnnxSession, source: Variant) -> PackedFloat32Array:
	var outputs: Variant = await outputs_of(session, {"image": source})
	if not outputs is Dictionary:
		check("picture: %s" % outputs, false)
		return []
	var values: PackedFloat32Array = outputs.inverted.to_float32_array()
	for i in values.size():
		values[i] = 1.0 - values[i]
	return values


## An image and every kind of texture, of the input's size and resized.
func pictures(backend: String) -> void:
	var session := OnnxSession.create(load("res://test/models/invert.onnx"), {"backend": backend})
	var image := picture(32, 24)
	var expected := PackedFloat32Array()
	for channel in 3:
		for y in 24:
			for x in 32:
				expected.append(image.get_pixel(x, y)[channel])
	near("image", await seen(session, image), expected, 1e-6)
	near("image of 3 channels", await seen(session, picture(32, 24, Image.FORMAT_RGB8)), expected, 1e-6)
	near("image of floats", await seen(session, picture(32, 24, Image.FORMAT_RGBAF)), expected, 1e-6)
	check("the image is as it was", image.get_format() == Image.FORMAT_RGBA8)
	var scaled := OnnxImage.create(image, {"mean": Vector3(0.1, 0.2, 0.3), "std": 0.5, "order": "bgr"})
	var normal := PackedFloat32Array()
	for channel in 3:
		for i in 32 * 24:
			normal.append((expected[(2 - channel) * 32 * 24 + i] - [0.1, 0.2, 0.3][channel]) / 0.5)
	near("mean, std and order", await seen(session, scaled), normal)
	# Larger and smaller: the GPU and the CPU do the same sums.
	var other := OnnxSession.create(load("res://test/models/invert.onnx"), {"backend": "cpu"})
	for size: Vector2i in [Vector2i(50, 9), Vector2i(7, 61)]:
		var resized := picture(size.x, size.y)
		near("resized", await seen(session, resized), await seen(other, resized), 2e-3)
	if RenderingServer.get_rendering_device() == null:
		return # A headless Godot keeps no pixels of a texture.
	var texture := ImageTexture.create_from_image(image)
	near("texture", await seen(session, texture), expected, 1e-6)
	texture.update(picture(32, 24, Image.FORMAT_RGBA8))
	near("texture again", await seen(session, texture), expected, 1e-6)
	texture.set_image(picture(50, 9))
	near("texture of another size", await seen(session, texture), await seen(other, picture(50, 9)), 2e-3)
	var atlas := AtlasTexture.new()
	atlas.atlas = ImageTexture.create_from_image(picture(64, 48))
	atlas.region = Rect2(0, 0, 32, 24)
	near("part of a texture", await seen(session, atlas), expected, 1e-6)
	var viewport := SubViewport.new()
	viewport.size = Vector2i(32, 24)
	viewport.render_target_update_mode = SubViewport.UPDATE_ALWAYS
	var rect := ColorRect.new()
	rect.color = Color8(51, 102, 204)
	rect.size = viewport.size
	viewport.add_child(rect)
	root.add_child(viewport)
	await process_frame
	await process_frame
	var plain := PackedFloat32Array()
	for value: float in [0.2, 0.4, 0.8]:
		for i in 32 * 24:
			plain.append(value)
	near("viewport", await seen(session, viewport.get_texture()), plain, 5e-3)
	viewport.queue_free()


func letterbox(backend: String) -> void:
	var session := OnnxSession.create(load("res://test/models/invert.onnx"), {"backend": backend})
	var white := Image.create(20, 20, false, Image.FORMAT_RGBA8)
	white.fill(Color.WHITE)
	for fit: String in ["letterbox", "letterbox_top_left"]:
		var image := OnnxImage.create(white, {"fit": fit, "pad": 0.25})
		var place := image.get_placement(Vector2i(32, 24))
		check("placement", place == Rect2i(4 if fit == "letterbox" else 0, 0, 24, 24))
		check("to_source", image.to_source(place.position + Vector2i(12, 6), Vector2i(32, 24)).is_equal_approx(Vector2(10, 5)))
		var expected := PackedFloat32Array()
		for channel in 3:
			for y in 24:
				for x in 32:
					expected.append(1.0 if place.has_point(Vector2i(x, y)) else 0.25)
		near(fit, await seen(session, image), expected, 1e-6)


func output_textures(backend: String) -> void:
	var session := OnnxSession.create(load("res://test/models/invert.onnx"), {"backend": backend, "read_outputs": false})
	await ready(session)
	var shown := session.output_texture("inverted")
	var dark := session.output_texture("inverted", {"scale": 0.5, "order": "bgr"})
	check("textures", shown != null and dark != null)
	var image := picture(32, 24)
	for time in 2:
		var outputs: Variant = await outputs_of(session, {"image": image})
		check("nothing read back", outputs is Dictionary and outputs.is_empty())
		if RenderingServer.get_rendering_device() == null:
			return
		await process_frame
		await process_frame
		var a := shown.get_image()
		var b := dark.get_image()
		check("size", a.get_size() == Vector2i(32, 24))
		var worst := 0.0
		for y in 24:
			for x in 32:
				var from := image.get_pixel(x, y)
				for c in 3:
					worst = maxf(worst, absf(a.get_pixel(x, y)[c] - (1.0 - from[c])))
					worst = maxf(worst, absf(b.get_pixel(x, y)[c] - (1.0 - from[2 - c]) * 0.5))
		check("texture off by %s" % worst, worst < 0.005)
		# And back into a model without leaving the GPU.
		var reader := OnnxSession.create(load("res://test/models/invert.onnx"), {"backend": backend})
		var twice: PackedFloat32Array = await seen(reader, shown)
		check("a texture of a model into one", absf(twice[5] - (1.0 - image.get_pixel(5, 0).r)) < 0.005)
		image = picture(32, 24)
		image.adjust_bcs(0.5, 1.0, 1.0)


## A run that takes many frames has the result of one that does not.
func slices(backend: String) -> void:
	var x := PackedFloat32Array([0.1, 0.2, -0.3, 0.4, 0.5, -0.6, 0.7, 0.8, -0.9, 1.0])
	var y := x.duplicate()
	for turn in 12:
		for row in 5:
			var a := y[row * 2]
			var b := y[row * 2 + 1]
			y[row * 2] = tanh(a * cos(PI / 6) - b * sin(PI / 6))
			y[row * 2 + 1] = tanh(a * sin(PI / 6) + b * cos(PI / 6))
	for count in [0, 1, 5]:
		var session := OnnxSession.create(load("res://test/models/turns.onnx"), {"backend": backend, "dispatches_per_frame": count})
		await ready(session)
		var before := Engine.get_process_frames()
		var outputs: Variant = await outputs_of(session, {"x": x})
		var frames := Engine.get_process_frames() - before
		if outputs is Dictionary:
			near("slices of %d" % count, outputs.y.to_float32_array(), y)
		else:
			check("slices: %s" % outputs, false)
		if backend == "gpu":
			check("more than one dispatch", session.get_dispatch_count() >= 12)
			if count:
				check("%d frames" % frames, frames >= session.get_dispatch_count() / count)


func errors(backend: String) -> void:
	var model: OnnxModel = load("res://test/models/rows.onnx")
	var session := OnnxSession.create(model, {"backend": backend})
	var x := PackedFloat32Array([1, 2, 3, 4])
	var n := PackedInt64Array([1, 2, 3])
	print("(errors expected from here ...")
	check("an unknown option", OnnxSession.create(model, {"back": "gpu"}) == null)
	check("a wrong option", OnnxSession.create(model, {"backend": "tpu"}) == null)
	check("an unknown shape", OnnxSession.create(model, {"shapes": {"z": [1]}}) == null)
	check("no value", session.run_async({"x": x}) == ERR_INVALID_PARAMETER)
	check("an unknown input", session.run_async({"x": x, "n": n, "z": x}) == ERR_INVALID_PARAMETER)
	check("a wrong size", session.run_async({"x": PackedFloat32Array([1, 2, 3]), "n": n}) == ERR_INVALID_PARAMETER)
	check("a wrong type", session.run_async({"x": n, "n": n}) == ERR_INVALID_PARAMETER)
	check("no tensor", session.run_async({"x": "four", "n": n}) == ERR_INVALID_PARAMETER)
	check("no picture", session.run_async({"x": picture(2, 2), "n": n}) == ERR_INVALID_PARAMETER)
	check("no such output", session.output_texture("z") == null)
	check("a wrong fit", OnnxImage.create(picture(2, 2), {"fit": "crop"}) == null)
	check("no image", OnnxImage.create(Resource.new()) == null)
	print("... to here)")
	var wrong: Variant = await outputs_of(session, {"x": OnnxTensor.from_float32([2, 5], [1, 2, 3, 4, 5, 6, 7, 8, 9, 0]), "n": n})
	check("a shape that the model does not take", wrong is String)
	# It goes on after a failure.
	var outputs: Variant = await outputs_of(session, {"x": x, "n": n})
	check("after a failure: %s" % outputs, outputs is Dictionary)
	check("run", session.run_async({"x": x, "n": n}) == OK)
	check("busy", session.run_async({"x": x, "n": n}) == ERR_BUSY)
	await session.completed


## Sessions that go while they compile and run.
func dropped(backend: String) -> void:
	for frames in 6:
		var session := OnnxSession.create(load("res://test/models/turns.onnx"), {"backend": backend, "dispatches_per_frame": 2})
		var gone := [false]
		session.completed.connect(func(_outputs: Dictionary) -> void: check("a dropped session", not gone[0]))
		session.run_async({"x": PackedFloat32Array([1, 2, 3, 4, 5, 6, 7, 8, 9, 0])})
		var weak: WeakRef = weakref(session)
		for frame in frames:
			await process_frame
		gone[0] = true
		if session.is_busy():
			session = null
			check("nothing holds a dropped session", weak.get_ref() == null)
		else:
			session = null
	for frame in 10:
		await process_frame


## Several at once, each started again by its own signal.
func many(backend: String) -> void:
	var left := [12]
	var sessions := []
	for index in 3:
		var session := OnnxSession.create(load("res://test/models/rows.onnx"), {"backend": backend})
		var row: PackedFloat32Array = PackedFloat32Array([index, 0, 0, 0])
		var inputs := {"x": row, "n": PackedInt64Array([index, 0, 0])}
		var weak: WeakRef = weakref(session)
		session.completed.connect(func(outputs: Dictionary) -> void:
			near("many", outputs.y.to_float32_array(), [index * 2 + 1, 1, 1, 1])
			left[0] -= 1
			if left[0] > 2:
				check("from the signal", weak.get_ref().run_async(inputs) == OK))
		session.run_async(inputs)
		sessions.append(session)
	for frame in 3000:
		if left[0] <= 0:
			break
		await process_frame
	check("all came back: %d" % left[0], left[0] == 0)


## A model that the GPU does not take runs on the CPU, unless that is ruled out.
func fallback() -> void:
	var model: OnnxModel = load("res://test/models/nonzero.onnx")
	var x := PackedFloat32Array([0, 1, 0, 0, 2, 3])
	var session := OnnxSession.create(model)
	var outputs: Variant = await outputs_of(session, {"x": x})
	check("fallback: %s" % outputs, outputs is Dictionary and outputs.where.to_int64_array() == PackedInt64Array([1, 4, 5]))
	check("reason", session.get_backend() == "cpu" and session.get_cpu_reason() != "")
	print("on the CPU because: ", session.get_cpu_reason())
	var alone := OnnxSession.create(model, {"backend": "gpu"})
	check("not on the GPU", await outputs_of(alone, {"x": x}) is String)

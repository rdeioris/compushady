# The trial: godot --path project -- MODELS_DIR NAME...
# Each model on a local RenderingDevice and on the one Godot draws with, against onnxruntime.
extends Node

var failed := false

func _ready() -> void:
	var arguments := OS.get_cmdline_user_args()
	print("device: ", RenderingServer.get_video_adapter_name(), " ", RenderingServer.get_video_adapter_api_version())
	for index in range(1, arguments.size()):
		var path := arguments[0].path_join(arguments[index])
		local(path)
		await on_main(path)
	print("TRIAL ", "FAILED" if failed else "PASSED")
	get_tree().quit(1 if failed else 0)

func shape_of(path: String) -> PackedInt64Array:
	var shape := PackedInt64Array()
	for size in FileAccess.get_file_as_string(path + ".shape").split(" ", false):
		shape.append(int(size))
	return shape

func create(rd: RenderingDevice, path: String) -> OnnxRdSession:
	var start := Time.get_ticks_usec()
	var session := OnnxRdSession.create(rd, FileAccess.get_file_as_bytes(path + ".onnx"), shape_of(path))
	print("  built in ", (Time.get_ticks_usec() - start) / 1000, " ms, ", session.dispatch_count(), " dispatches")
	return session

func compare(where: String, path: String, index: int, data: PackedByteArray) -> void:
	var expected := FileAccess.get_file_as_bytes("%s.output%d.f32" % [path, index]).to_float32_array()
	var actual := data.to_float32_array()
	var worst := 0.0
	var finite := actual.size() >= expected.size() and expected.size() > 0
	for i in expected.size():
		if not finite or not is_finite(actual[i]):
			finite = false
			break
		worst = maxf(worst, absf(actual[i] - expected[i]) / maxf(1.0, absf(expected[i])))
	var good := finite and worst <= 1e-3
	failed = failed or not good
	print("  ", where, " output ", index, ": ", expected.size(), " values, largest relative difference ", worst, "" if good else "  WRONG")

func median(times: Array) -> String:
	times.sort()
	return "median %.2f ms, best %.2f ms" % [times[times.size() / 2] / 1000.0, times[0] / 1000.0]

func local(path: String) -> void:
	print(path.get_file(), ", local device")
	var rd := RenderingServer.create_local_rendering_device()
	var session := create(rd, path)
	var input := FileAccess.get_file_as_bytes(path + ".input.f32")
	rd.buffer_update(session.input_buffer(0), 0, input.size(), input)
	var times := []
	var recording := []
	for run in 51:
		var start := Time.get_ticks_usec()
		session.record(0, session.dispatch_count())
		var recorded := Time.get_ticks_usec()
		rd.submit()
		rd.sync()
		# The first run also uploads the weights.
		if run > 0:
			times.append(Time.get_ticks_usec() - start)
			recording.append(recorded - start)
	print("  run: ", median(times), "; of it recording: ", median(recording))
	for index in session.output_count():
		compare("local", path, index, rd.buffer_get_data(session.output_buffer(index)))
	session.free_all()
	rd.free()

# On Godot's own device, a part of the model a frame.
func on_main(path: String) -> void:
	print(path.get_file(), ", Godot's own device")
	var rd := RenderingServer.get_rendering_device()
	var session := create(rd, path)
	var input := FileAccess.get_file_as_bytes(path + ".input.f32")
	for part: int in [session.dispatch_count(), 20]:
		# Zeros, then the input: the outputs are of this run.
		rd.buffer_clear(session.output_buffer(0), 0, 4)
		rd.buffer_update(session.input_buffer(0), 0, input.size(), input)
		await get_tree().process_frame
		var results := {}
		var start_frame := Engine.get_process_frames()
		var start := Time.get_ticks_usec()
		var first := 0
		while first < session.dispatch_count():
			session.record(first, part)
			first += part
			if first < session.dispatch_count():
				await get_tree().process_frame
		for index in session.output_count():
			rd.buffer_get_data_async(session.output_buffer(index), func(data: PackedByteArray) -> void: results[index] = data)
		var recorded := Engine.get_process_frames()
		while results.size() < session.output_count():
			await get_tree().process_frame
		print("  ", part, " dispatches a frame: recorded over ", recorded - start_frame + 1, " frames, read ", Engine.get_process_frames() - recorded, " frames later, ", (Time.get_ticks_usec() - start) / 1000.0, " ms in all")
		for index in session.output_count():
			compare("main", path, index, results[index])
	session.free_all()

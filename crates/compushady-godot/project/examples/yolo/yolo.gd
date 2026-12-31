## Finds things in a picture with YOLO11n and draws boxes around them.
##
## The model is not part of this project (its licence is AGPL-3.0). Make it with Ultralytics' own
## package, `yolo export model=yolo11n.pt format=onnx`, and put yolo11n.onnx next to this file.
extends Control

const MODEL := "res://examples/yolo/yolo11n.onnx"
const INPUT := Vector2i(640, 640)
const SCORE := 0.25
const OVERLAP := 0.45
const NAMES := "person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,fire hydrant,stop sign,parking meter,bench,bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe,backpack,umbrella,handbag,tie,suitcase,frisbee,skis,snowboard,sports ball,kite,baseball bat,baseball glove,skateboard,surfboard,tennis racket,bottle,wine glass,cup,fork,knife,spoon,bowl,banana,apple,sandwich,orange,broccoli,carrot,hot dog,pizza,donut,cake,chair,couch,potted plant,bed,dining table,toilet,tv,laptop,mouse,remote,keyboard,cell phone,microwave,oven,toaster,sink,refrigerator,book,clock,vase,scissors,teddy bear,hair drier,toothbrush"

@export var picture: Texture2D

var session: OnnxSession
var input: OnnxImage
var started := 0
## Of a Dictionary each: box (Rect2, in the picture's pixels), score, name.
var found: Array[Dictionary] = []

@onready var status: Label = $Status


func _ready() -> void:
	if not ResourceLoader.exists(MODEL):
		show_status("There is no %s: see yolo.gd" % MODEL)
		return
	# The size is needed for models that leave it open.
	session = OnnxSession.create(load(MODEL), {"shapes": {"images": [1, 3, INPUT.y, INPUT.x]}})
	session.failed.connect(func(error: String) -> void: show_status("failed: " + error))
	session.completed.connect(_on_completed)
	session.prepared.connect(func() -> void: print("runs on the ", session.get_backend(), " ", session.get_cpu_reason()))
	# As Ultralytics does it: the picture in the middle of a grey square, values from 0 to 1.
	input = OnnxImage.create(picture, {"fit": "letterbox", "pad": 114.0 / 255.0})
	started = Time.get_ticks_msec()
	session.run_async({"images": input})
	show_status("...")


func _on_completed(outputs: Dictionary) -> void:
	var time := Time.get_ticks_msec() - started
	var values: PackedFloat32Array = outputs["output0"].to_float32_array()
	# 700000 numbers are too many for GDScript in one frame: on a thread.
	var task := WorkerThreadPool.add_task(func() -> void: found = boxes(values))
	while not WorkerThreadPool.is_task_completed(task):
		await get_tree().process_frame
	WorkerThreadPool.wait_for_task_completion(task)
	for thing in found:
		print("%s %.2f %s" % [thing.name, thing.score, thing.box])
	show_status("%d found, %d ms on the %s with the model's start" % [found.size(), time, session.get_backend()])
	queue_redraw()


## The boxes in YOLO's output of [1, 84, N]: a row each for the middle, the width and the height,
## then a row for each class.
func boxes(values: PackedFloat32Array) -> Array[Dictionary]:
	var names := NAMES.split(",")
	var count := values.size() / (4 + names.size())
	var candidates: Array[Dictionary] = []
	for i in count:
		var best := 0
		var score := 0.0
		for c in names.size():
			var s := values[(4 + c) * count + i]
			if s > score:
				score = s
				best = c
		if score > SCORE:
			var middle := Vector2(values[i], values[count + i])
			var half := Vector2(values[2 * count + i], values[3 * count + i]) / 2.0
			var from := input.to_source(middle - half, INPUT)
			var to := input.to_source(middle + half, INPUT)
			candidates.append({"box": Rect2(from, to - from), "score": score, "name": names[best]})
	candidates.sort_custom(func(a: Dictionary, b: Dictionary) -> bool: return a.score > b.score)
	# The best box of those that overlap.
	var kept: Array[Dictionary] = []
	for thing in candidates:
		var same := func(other: Dictionary) -> bool:
			var shared: float = other.box.intersection(thing.box).get_area()
			return other.name == thing.name and shared > OVERLAP * (other.box.get_area() + thing.box.get_area() - shared)
		if not kept.any(same):
			kept.append(thing)
	return kept


func show_status(text: String) -> void:
	status.text = text
	print(text)


func _draw() -> void:
	draw_texture(picture, Vector2.ZERO)
	var font := get_theme_default_font()
	for thing in found:
		draw_rect(thing.box, Color.ORANGE_RED, false, 3.0)
		var label := "%s %.2f" % [thing.name, thing.score]
		var at: Vector2 = thing.box.position + Vector2(4, 20)
		draw_string_outline(font, at, label, HORIZONTAL_ALIGNMENT_LEFT, -1, 18, 6, Color.BLACK)
		draw_string(font, at, label, HORIZONTAL_ALIGNMENT_LEFT, -1, 18)

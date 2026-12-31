use std::sync::Arc;

use compushady::onnx::{Dim, Model, ValueInfo};
use godot::classes::file_access::ModeFlags;
use godot::classes::{
    FileAccess, IResourceFormatLoader, Resource, ResourceFormatLoader, ResourceLoader,
};
use godot::global::Error as GdError;
use godot::prelude::*;

/// An ONNX model: the contents of a `.onnx` file.
///
/// `load("res://model.onnx")` gives one, and `.onnx` files go into exported games as other
/// resources do. The weights must be in the file itself, not in external data files.
#[derive(GodotClass)]
#[class(no_init, tool, base = Resource)]
pub struct OnnxModel {
    pub model: Arc<Model>,
    base: Base<Resource>,
}

fn describe(values: &[ValueInfo]) -> Array<VarDictionary> {
    values
        .iter()
        .map(|value| {
            let shape = value.shape.as_ref().map(|dims| {
                dims.iter()
                    .map(|dim| match dim {
                        Dim::Fixed(size) => *size as i64,
                        Dim::Free(_) => -1,
                    })
                    .collect::<PackedInt64Array>()
            });
            vdict! {
                "name" => value.name.as_str(),
                "type" => &GString::from(&value.element_type.to_string()),
                "shape" => &shape.map_or(Variant::nil(), |shape| shape.to_variant()),
            }
        })
        .collect()
}

impl OnnxModel {
    fn read(bytes: &[u8]) -> Result<Gd<Self>, String> {
        let model = Model::load(bytes).map_err(|error| error.to_string())?;
        Ok(Gd::from_init_fn(|base| OnnxModel {
            model: Arc::new(model),
            base,
        }))
    }
}

#[godot_api]
impl OnnxModel {
    /// Reads a file outside of the project (`user://` or a path of the system), or inside. Null,
    /// and an error in the log, when it cannot be read or is no model.
    #[func]
    fn load_file(path: GString) -> Option<Gd<OnnxModel>> {
        let bytes = FileAccess::get_file_as_bytes(&path);
        if bytes.is_empty() {
            godot_error!("{path}: {:?}", FileAccess::get_open_error());
            return None;
        }
        OnnxModel::read(bytes.as_slice())
            .inspect_err(|error| godot_error!("{path}: {error}"))
            .ok()
    }

    /// A model of the bytes of a `.onnx` file. Null, and an error in the log, when they are none.
    #[func]
    fn from_bytes(bytes: PackedByteArray) -> Option<Gd<OnnxModel>> {
        OnnxModel::read(bytes.as_slice())
            .inspect_err(|error| godot_error!("{error}"))
            .ok()
    }

    /// The inputs, in the model's order: a Dictionary each, of its `name`, its `type` ("float",
    /// "int64" and so on) and its `shape`, where -1 is a dimension that the model leaves open.
    /// The shape is null when the file has none.
    #[func]
    fn get_inputs(&self) -> Array<VarDictionary> {
        describe(self.model.inputs())
    }

    /// The outputs, described as the inputs are.
    #[func]
    fn get_outputs(&self) -> Array<VarDictionary> {
        describe(self.model.outputs())
    }
}

/// Makes `load()` read `.onnx` files.
#[derive(GodotClass)]
#[class(init, tool, internal, base = ResourceFormatLoader)]
struct OnnxModelLoader {
    base: Base<ResourceFormatLoader>,
}

#[godot_api]
impl IResourceFormatLoader for OnnxModelLoader {
    fn get_recognized_extensions(&self) -> PackedStringArray {
        PackedStringArray::from(["onnx".into()])
    }

    fn handles_type(&self, class: StringName) -> bool {
        class == "OnnxModel" || class == "Resource"
    }

    fn get_resource_type(&self, path: GString) -> GString {
        let onnx = path.get_extension().to_lower() == "onnx";
        if onnx { "OnnxModel".into() } else { "".into() }
    }

    fn load(&self, path: GString, _: GString, _: bool, _: i32) -> Variant {
        let Some(mut file) = FileAccess::open(&path, ModeFlags::READ) else {
            return FileAccess::get_open_error().to_variant();
        };
        let size = file.get_length() as i64;
        let bytes = file.get_buffer(size);
        match OnnxModel::read(bytes.as_slice()) {
            Ok(model) => model.to_variant(),
            Err(error) => {
                godot_error!("{path}: {error}");
                GdError::ERR_FILE_CORRUPT.to_variant()
            }
        }
    }
}

thread_local! {
    static LOADER: std::cell::RefCell<Option<Gd<OnnxModelLoader>>> = const { std::cell::RefCell::new(None) };
}

pub fn register() {
    let loader = OnnxModelLoader::new_gd();
    ResourceLoader::singleton().add_resource_format_loader(&loader);
    LOADER.set(Some(loader));
}

pub fn unregister() {
    if let Some(loader) = LOADER.take() {
        ResourceLoader::singleton().remove_resource_format_loader(&loader);
    }
}

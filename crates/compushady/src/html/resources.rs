//! Where a page's stylesheets, images and fonts come from: bytes registered by name, `data:`
//! URLs, and files under a base directory. Nothing else, and never the network.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use blitz_dom::FontContext;
use blitz_traits::net::{Bytes, NetHandler, NetProvider, Request, Url};

use crate::html::{Error, Page, Result};

/// Relative URLs resolve against this until a base directory is set. No such directory is read.
const VIRTUAL_BASE: &str = "file:///compushady-html/";

pub(crate) struct LocalNet {
    base: Mutex<Url>,
    /// Canonical path of the base directory: files are read only from inside it.
    dir: Mutex<Option<PathBuf>>,
    /// Registered bytes, by their name relative to the base URL.
    files: Mutex<HashMap<String, Bytes>>,
}

impl LocalNet {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self {
            base: Mutex::new(Url::parse(VIRTUAL_BASE).unwrap()),
            dir: Mutex::new(None),
            files: Mutex::new(HashMap::new()),
        })
    }

    pub(crate) fn base_url(&self) -> String {
        self.base.lock().unwrap().to_string()
    }

    pub(crate) fn register(&self, name: &str, bytes: Vec<u8>) {
        self.files
            .lock()
            .unwrap()
            .insert(name.to_string(), Bytes::from(bytes));
    }

    pub(crate) fn set_base_dir(&self, dir: &Path) -> Result<()> {
        let canonical = dir
            .canonicalize()
            .map_err(|e| Error::Resource(format!("{}: {e}", dir.display())))?;
        let absolute = std::path::absolute(dir)
            .map_err(|e| Error::Resource(format!("{}: {e}", dir.display())))?;
        let url = Url::from_directory_path(&absolute)
            .map_err(|_| Error::Resource(format!("{}: not a directory path", dir.display())))?;
        *self.base.lock().unwrap() = url;
        *self.dir.lock().unwrap() = Some(canonical);
        Ok(())
    }

    fn load(&self, url: &Url) -> std::result::Result<Bytes, String> {
        if let Some(name) = self.base.lock().unwrap().make_relative(url) {
            if let Some(bytes) = self.files.lock().unwrap().get(&name) {
                return Ok(bytes.clone());
            }
        }
        match url.scheme() {
            "data" => {
                let data =
                    data_url::DataUrl::process(url.as_str()).map_err(|e| format!("{e:?}"))?;
                let (body, _) = data.decode_to_vec().map_err(|e| format!("{e:?}"))?;
                Ok(Bytes::from(body))
            }
            "file" => {
                // A host makes Windows open `\\host\share` over the network, even just to canonicalize.
                if url
                    .host_str()
                    .is_some_and(|h| !h.is_empty() && h != "localhost")
                {
                    return Err("file URLs with a host are not loaded".to_string());
                }
                let dir = self
                    .dir
                    .lock()
                    .unwrap()
                    .clone()
                    .ok_or("no base directory is set")?;
                let path = url
                    .to_file_path()
                    .map_err(|_| "not a file path".to_string())?;
                let path = path.canonicalize().map_err(|e| e.to_string())?;
                if !path.starts_with(&dir) {
                    return Err("outside the base directory".to_string());
                }
                std::fs::read(&path)
                    .map(Bytes::from)
                    .map_err(|e| e.to_string())
            }
            other => Err(format!("{other}: URLs are not loaded")),
        }
    }
}

impl NetProvider for LocalNet {
    fn fetch(&self, _doc_id: usize, request: Request, handler: Box<dyn NetHandler>) {
        let url = request.url.to_string();
        match self.load(&request.url) {
            Ok(bytes) => handler.bytes(url, bytes),
            Err(error) => handler.error(url, error),
        }
    }
}

/// System fonts, the marker font and these font files, or `None` (Blitz's default) when there are none.
pub(crate) fn font_context(fonts: &[Vec<u8>]) -> Option<FontContext> {
    use parley::fontique::Blob;
    if fonts.is_empty() {
        return None;
    }
    let mut ctx = FontContext::default();
    // The list markers and <details> arrows: Blitz adds this font only to its own default.
    ctx.collection
        .register_fonts(Blob::new(Arc::new(blitz_dom::BULLET_FONT) as _), None);
    for font in fonts {
        let decoded = blitz_dom::decode_font_bytes(font).into_owned();
        ctx.collection
            .register_fonts(Blob::new(Arc::new(decoded) as _), None);
    }
    Some(ctx)
}

impl Page {
    /// Serve these bytes for `name` (an image, stylesheet or font URL relative to the page).
    /// Affects documents loaded afterwards and resources not fetched yet.
    ///
    /// Names match exactly, with no query string or fragment removed: `hud.css` does not
    /// serve `hud.css?v=2` or `hud.css#a`. Register the name as the HTML writes it.
    pub fn add_resource(&mut self, name: &str, bytes: Vec<u8>) {
        self.net.register(name, bytes);
    }

    /// Resolve relative URLs against this directory and allow reading files inside it.
    ///
    /// Call it before `load_html`: resources are fetched while the document loads, so those
    /// of a document already loaded were resolved against the previous base.
    pub fn set_base_dir(&mut self, dir: impl AsRef<Path>) -> Result<()> {
        self.net.set_base_dir(dir.as_ref())?;
        self.doc.set_base_url(&self.net.base_url());
        Ok(())
    }

    /// Make a font file (TTF, OTF, WOFF, WOFF2) available by its family name, next to the
    /// system fonts. Applies to documents loaded afterwards.
    pub fn add_font(&mut self, bytes: Vec<u8>) {
        self.fonts.push(bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pages_with_their_own_fonts_have_the_marker_font() {
        assert!(font_context(&[]).is_none(), "Blitz's default has it");
        let mut ctx = font_context(&[Vec::new()]).unwrap();
        assert!(ctx.collection.family_id("Bullet").is_some());
    }

    const REFUSED: &str = "file URLs with a host are not loaded";

    #[test]
    fn file_urls_with_a_host_are_refused_before_the_filesystem() {
        let net = LocalNet::new();
        net.set_base_dir(&std::env::temp_dir()).unwrap();

        let url = Url::parse("file://compushady-html-no-such-host.invalid/share/x.css").unwrap();
        assert_eq!(net.load(&url).unwrap_err(), REFUSED);

        let base = net.base.lock().unwrap().clone();
        let relative = base
            .join("//compushady-html-no-such-host.invalid/share/x.css")
            .unwrap();
        assert_eq!(net.load(&relative).unwrap_err(), REFUSED);
    }
}

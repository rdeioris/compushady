use blitz_dom::{LocalName, NodeId};

use crate::{Error, Page, Result};

/// A node of the page's current document. Stale once `Page::load_html` replaces the document.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NodeHandle {
    pub(crate) id: NodeId,
    pub(crate) generation: u32,
}

impl Page {
    pub(crate) fn handle(&self, id: NodeId) -> NodeHandle {
        NodeHandle { id, generation: self.generation }
    }

    pub(crate) fn check(&self, node: NodeHandle) -> Result<NodeId> {
        if node.generation != self.generation || self.doc.get_node(node.id).is_none() {
            return Err(Error::StaleNode);
        }
        Ok(node.id)
    }

    /// The first element matching a CSS selector.
    pub fn query(&self, selector: &str) -> Result<Option<NodeHandle>> {
        let id = self.doc.query_selector(selector).map_err(|e| Error::Selector(format!("{selector}: {e:?}")))?;
        Ok(id.map(|id| self.handle(id)))
    }

    /// Every element matching a CSS selector, in document order.
    pub fn query_all(&self, selector: &str) -> Result<Vec<NodeHandle>> {
        let ids = self.doc.query_selector_all(selector).map_err(|e| Error::Selector(format!("{selector}: {e:?}")))?;
        Ok(ids.into_iter().map(|id| self.handle(id)).collect())
    }

    /// The text inside a node (`textContent`).
    pub fn text(&self, node: NodeHandle) -> Result<String> {
        let id = self.check(node)?;
        Ok(self.doc.get_node(id).ok_or(Error::StaleNode)?.text_content())
    }

    pub fn attribute(&self, node: NodeHandle, name: &str) -> Result<Option<String>> {
        let id = self.check(node)?;
        let node = self.doc.get_node(id).ok_or(Error::StaleNode)?;
        if !node.is_element() {
            return Err(Error::NotElement);
        }
        Ok(node.attr(LocalName::from(name)).map(str::to_string))
    }

    /// Position and size (x, y, width, height) in view pixels, as of the last `update`.
    /// `None` for a node without a box.
    pub fn bounds(&self, node: NodeHandle) -> Result<Option<[f32; 4]>> {
        let id = self.check(node)?;
        let s = self.desc.scale as f64;
        Ok(self.doc.get_client_bounding_rect(id).map(|r| [(r.x * s) as f32, (r.y * s) as f32, (r.width * s) as f32, (r.height * s) as f32]))
    }
}

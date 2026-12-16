use blitz_dom::{LocalName, Namespace, NodeData, NodeId, QualName};

use crate::html::{Error, Page, Result};

/// A node of the page's current document. Stale once `Page::load_html` replaces the document.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NodeHandle {
    pub(crate) id: NodeId,
    pub(crate) generation: u32,
}

impl NodeHandle {
    /// The handle as two numbers (the node, then its document), for handing it through another
    /// language. Not for storing: they mean nothing to another view.
    pub fn to_raw(self) -> (u64, u32) {
        (self.id.as_u64(), self.generation)
    }

    /// The handle [`to_raw`](Self::to_raw) gave. Other numbers make a stale handle.
    pub fn from_raw(node: u64, document: u32) -> Self {
        Self { id: NodeId::from_u64(node), generation: document }
    }
}

impl Page {
    pub(crate) fn handle(&self, id: NodeId) -> NodeHandle {
        NodeHandle {
            id,
            generation: self.generation,
        }
    }

    pub(crate) fn check(&self, node: NodeHandle) -> Result<NodeId> {
        if node.generation != self.generation || self.doc.get_node(node.id).is_none() {
            return Err(Error::StaleNode);
        }
        Ok(node.id)
    }

    /// The first element matching a CSS selector.
    pub fn query(&self, selector: &str) -> Result<Option<NodeHandle>> {
        let id = self
            .doc
            .query_selector(selector)
            .map_err(|e| Error::Selector(format!("{selector}: {e:?}")))?;
        Ok(id.map(|id| self.handle(id)))
    }

    /// Every element matching a CSS selector, in document order.
    pub fn query_all(&self, selector: &str) -> Result<Vec<NodeHandle>> {
        let ids = self
            .doc
            .query_selector_all(selector)
            .map_err(|e| Error::Selector(format!("{selector}: {e:?}")))?;
        Ok(ids.into_iter().map(|id| self.handle(id)).collect())
    }

    /// The text inside a node (`textContent`).
    pub fn text(&self, node: NodeHandle) -> Result<String> {
        let id = self.check(node)?;
        Ok(self
            .doc
            .get_node(id)
            .ok_or(Error::StaleNode)?
            .text_content())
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
        Ok(self.doc.get_client_bounding_rect(id).map(|r| {
            [
                (r.x * s) as f32,
                (r.y * s) as f32,
                (r.width * s) as f32,
                (r.height * s) as f32,
            ]
        }))
    }
}

fn attr_name(name: &str) -> QualName {
    QualName::new(None, Namespace::from(""), LocalName::from(name))
}

impl Page {
    fn element(&self, node: NodeHandle) -> Result<NodeId> {
        let id = self.check(node)?;
        if !self.doc.get_node(id).ok_or(Error::StaleNode)?.is_element() {
            return Err(Error::NotElement);
        }
        Ok(id)
    }

    /// Replace what is inside an element with this text (`textContent = text`), or change a
    /// text node. An element holding a single text node keeps it, so only its text is redone.
    pub fn set_text(&mut self, node: NodeHandle, text: &str) -> Result<()> {
        let id = self.check(node)?;
        let n = self.doc.get_node(id).ok_or(Error::StaleNode)?;
        let is_text = |id: NodeId| {
            self.doc
                .get_node(id)
                .is_some_and(|n| matches!(n.data, NodeData::Text(_)))
        };
        let target = if is_text(id) {
            Some(id)
        } else if n.children.len() == 1 && is_text(n.children[0]) {
            Some(n.children[0])
        } else {
            None
        };
        let mut m = self.doc.mutate();
        match target {
            Some(text_node) => m.set_node_text(text_node, text),
            None => {
                m.remove_and_drop_all_children(id);
                let child = m.create_text_node(text);
                m.append_children(id, &[child]);
            }
        }
        drop(m);
        Ok(())
    }

    pub fn set_attribute(&mut self, node: NodeHandle, name: &str, value: &str) -> Result<()> {
        let id = self.element(node)?;
        self.doc.mutate().set_attribute(id, attr_name(name), value);
        Ok(())
    }

    pub fn remove_attribute(&mut self, node: NodeHandle, name: &str) -> Result<()> {
        let id = self.element(node)?;
        self.doc.mutate().clear_attribute(id, attr_name(name));
        Ok(())
    }

    /// Set one property of the element's inline style, e.g. `("width", "40%")`.
    pub fn set_style(&mut self, node: NodeHandle, property: &str, value: &str) -> Result<()> {
        let id = self.element(node)?;
        self.doc.mutate().set_style_property(id, property, value);
        Ok(())
    }

    /// Replace what is inside an element with parsed HTML.
    pub fn set_inner_html(&mut self, node: NodeHandle, html: &str) -> Result<()> {
        let id = self.element(node)?;
        self.doc.mutate().set_inner_html(id, html);
        Ok(())
    }
}

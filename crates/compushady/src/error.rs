use thiserror::Error;

/// Every failure compushady can report.
///
/// The variants mirror the exception classes of the historical Python module
/// (`BufferException`, `Texture2DException`, ...) so the bindings can map them 1:1.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum Error {
    #[error("{0}")]
    Buffer(String),
    #[error("{0}")]
    Texture1D(String),
    #[error("{0}")]
    Texture2D(String),
    #[error("{0}")]
    Texture3D(String),
    #[error("{0}")]
    Sampler(String),
    #[error("{0}")]
    Heap(String),
    /// Invalid argument (maps to Python's `ValueError`).
    #[error("{0}")]
    Value(String),
    /// The feature exists in compushady but not on this backend/device.
    #[error("unsupported: {0}")]
    Unsupported(String),
    /// DXC is missing, could not be loaded, or could not create a compiler instance (a broken
    /// install, not a broken shader).
    #[error("{0}")]
    Compiler(String),
    /// A shader failed to compile. `message` is the compiler's full output; `diagnostics` holds
    /// at least one entry.
    #[error("{message}")]
    Shader { message: String, diagnostics: Vec<crate::shaders::Diagnostic> },
    /// A backend/driver failure.
    #[error("{0}")]
    Backend(String),
    /// A file could not be read or written (compushady::utils): the path and the OS message.
    #[error("{0}")]
    Io(String),
    /// The GPU device was lost (removed, hung, reset). Sticky: every later fallible call on the
    /// device or its objects returns the same error. `report` is set when breadcrumbs were
    /// enabled ([`BackendOptions::breadcrumbs`](crate::BackendOptions::breadcrumbs)).
    #[error("device lost: {reason}")]
    DeviceLost { reason: String, report: Option<Box<crate::DeviceLostReport>> },
    #[error("unknown backend: {0}")]
    UnknownBackend(String),
}

pub type Result<T> = std::result::Result<T, Error>;


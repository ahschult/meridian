pub mod duckdb;
pub mod excel;
pub mod json;
pub mod lenex_writer;

/// Errors that can occur during any export operation.
#[derive(Debug)]
pub enum ExportError {
    Io(String),
    Serialise(String),
    Format(String),
}

impl std::fmt::Display for ExportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ExportError::Io(msg)        => write!(f, "I/O error: {msg}"),
            ExportError::Serialise(msg) => write!(f, "Serialisation error: {msg}"),
            ExportError::Format(msg)    => write!(f, "Format error: {msg}"),
        }
    }
}

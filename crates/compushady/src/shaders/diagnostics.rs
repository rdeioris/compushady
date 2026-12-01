//! Structured compile errors (spec docs/superpowers/specs/2026-11-28-shader-compile-options-design.md §3.3).

use crate::Error;

/// The main source's file name in diagnostics when the caller gave none.
pub(crate) const SOURCE_NAME: &str = "<source>";

/// One message of a failed compile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diagnostic {
    /// `None`: the compiler gave no location.
    pub file: Option<String>,
    /// 1-based; 0 when unknown.
    pub line: u32,
    /// 1-based; 0 when unknown.
    pub column: u32,
    pub severity: Severity,
    pub message: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Severity {
    Error,
    Warning,
    Note,
}

/// `Error::Shader`, with at least one diagnostic: when parsing found none, the whole output
/// becomes one error with no location.
pub(crate) fn shader_error(message: impl Into<String>, mut diagnostics: Vec<Diagnostic>) -> Error {
    let message = message.into();
    if diagnostics.is_empty() {
        diagnostics.push(Diagnostic { file: None, line: 0, column: 0, severity: Severity::Error, message: message.clone() });
    }
    Error::Shader { message, diagnostics }
}

/// An include path as resolvers and diagnostics see it: forward slashes, no `.` or empty
/// segments, `..` collapsed (a leading `..` that would leave the root is kept, so resolvers
/// can refuse it).
#[cfg_attr(not(feature = "dxc"), allow(dead_code))]
pub(crate) fn normalize_include_path(path: &str) -> String {
    let path = path.replace('\\', "/");
    let absolute = path.starts_with('/');
    let mut parts: Vec<&str> = Vec::new();
    for part in path.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                if parts.last().is_some_and(|p| *p != "..") {
                    parts.pop();
                } else if !absolute {
                    parts.push("..");
                }
            }
            p => parts.push(p),
        }
    }
    let joined = parts.join("/");
    if absolute { format!("/{joined}") } else { joined }
}

/// Clang-style output (DXC, the Metal compiler): `file:line:col: severity: message` lines become
/// diagnostics; source excerpts and caret lines are dropped (they stay in the full message).
/// `In file included from file:line:` lines become notes placed after the diagnostic they
/// introduce. The first error, with the notes that follow it, is moved to the front (the rest
/// keep their order), so the first diagnostic is always the real error when there is one.
#[cfg_attr(not(feature = "dxc"), allow(dead_code))]
pub(crate) fn parse_clang(output: &str, map_file: &dyn Fn(&str) -> String) -> Vec<Diagnostic> {
    let mut out = Vec::new();
    let mut chain: Vec<Diagnostic> = Vec::new();
    for line in output.lines() {
        let include = line.strip_prefix("In file included from ").or_else(|| (!chain.is_empty()).then(|| line.trim_start().strip_prefix("from ")).flatten());
        if let Some(rest) = include {
            let rest = rest.trim_end().trim_end_matches([':', ',']);
            if let Some((file, number)) = rest.rsplit_once(':') {
                if let Ok(number) = number.parse::<u32>() {
                    let file = map_file(file);
                    chain.push(Diagnostic { message: format!("in file included from {file}:{number}"), file: Some(file), line: number, column: 0, severity: Severity::Note });
                    continue;
                }
            }
        }
        if let Some(d) = parse_clang_line(line, map_file) {
            let primary = d.severity != Severity::Note;
            out.push(d);
            if primary {
                out.append(&mut chain);
            }
        }
    }
    out.append(&mut chain);
    if let Some(first) = out.iter().position(|d| d.severity == Severity::Error) {
        let end = out[first + 1..].iter().position(|d| d.severity != Severity::Note).map_or(out.len(), |n| first + 1 + n);
        out[..end].rotate_right(end - first);
    }
    out
}

#[cfg_attr(not(feature = "dxc"), allow(dead_code))]
fn parse_clang_line(line: &str, map_file: &dyn Fn(&str) -> String) -> Option<Diagnostic> {
    const PREFIXES: [(&str, Severity); 4] =
        [("fatal error: ", Severity::Error), ("error: ", Severity::Error), ("warning: ", Severity::Warning), ("note: ", Severity::Note)];
    for (prefix, severity) in PREFIXES {
        if let Some(message) = line.strip_prefix(prefix) {
            return Some(Diagnostic { file: None, line: 0, column: 0, severity, message: message.trim().to_string() });
        }
    }
    let (pos, kind, severity) = PREFIXES
        .iter()
        .filter_map(|(prefix, severity)| {
            let kind = format!(": {prefix}");
            line.find(&kind).map(|p| (p, kind, *severity))
        })
        .min_by_key(|(p, ..)| *p)?;
    let location = &line[..pos];
    let message = line[pos + kind.len()..].trim().to_string();
    let mut parts = location.rsplitn(3, ':');
    let last = parts.next()?.parse::<u32>().ok()?;
    let middle = parts.next().and_then(|m| m.parse::<u32>().ok());
    let (file, number, column) = match (middle, parts.next()) {
        (Some(number), Some(file)) => (file, number, last),
        _ => (location.rsplit_once(':')?.0, last, 0),
    };
    Some(Diagnostic { file: Some(map_file(file)), line: number, column, severity, message })
}

/// The Metal compiler rejected MSL: its `program_source:L:C:` lines point into generated MSL.
#[cfg_attr(not(all(feature = "metal", target_vendor = "apple")), allow(dead_code))]
pub(crate) fn msl_error(message: String) -> Error {
    let diagnostics = parse_clang(&message, &|file| if file == "program_source" { "<msl>".to_string() } else { normalize_include_path(file) });
    shader_error(message, diagnostics)
}

/// A naga front-end error: its span as line and column against the source.
#[cfg(feature = "naga")]
pub(crate) fn naga_diagnostic(message: String, location: Option<naga::SourceLocation>) -> Diagnostic {
    match location {
        Some(l) => Diagnostic { file: Some(SOURCE_NAME.to_string()), line: l.line_number, column: l.line_position, severity: Severity::Error, message },
        None => Diagnostic { file: None, line: 0, column: 0, severity: Severity::Error, message },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(output: &str) -> Vec<Diagnostic> {
        parse_clang(output, &|f| normalize_include_path(f))
    }

    #[test]
    fn dxc_output() {
        let out = "In file included from main.hlsl:1:\n./lib/bad.hlsl:3:12: error: use of undeclared identifier 'missing'\n    return missing;\n           ^\nmain.hlsl:9:5: warning: implicit truncation of vector type [-Wconversion]\n    float2 t = v;\n    ^\nmain.hlsl:12:1: note: candidate function\n";
        let d = parse(out);
        assert_eq!(d.len(), 4, "{d:#?}");
        assert_eq!(d[0], Diagnostic { file: Some("lib/bad.hlsl".into()), line: 3, column: 12, severity: Severity::Error, message: "use of undeclared identifier 'missing'".into() });
        assert_eq!(d[1], Diagnostic { file: Some("main.hlsl".into()), line: 1, column: 0, severity: Severity::Note, message: "in file included from main.hlsl:1".into() });
        assert_eq!((d[2].file.as_deref(), d[2].line, d[2].column, d[2].severity), (Some("main.hlsl"), 9, 5, Severity::Warning));
        assert_eq!((d[3].line, d[3].severity), (12, Severity::Note));
    }

    #[test]
    fn nested_include_chains() {
        let d = parse("In file included from a.hlsl:1:\n                 from b.hlsl:2:\nc.hlsl:3:4: error: x\n");
        assert_eq!(d.iter().map(|d| (d.file.clone().unwrap(), d.line, d.severity)).collect::<Vec<_>>(), vec![
            ("c.hlsl".to_string(), 3, Severity::Error),
            ("a.hlsl".to_string(), 1, Severity::Note),
            ("b.hlsl".to_string(), 2, Severity::Note),
        ]);
        let d = parse("In file included from a.hlsl:1:\nIn file included from b.hlsl:2:\nc.hlsl:3:4: error: x\n");
        assert_eq!(d.len(), 3);
        assert_eq!(d[0].severity, Severity::Error);
    }

    #[test]
    fn windows_paths_and_fatal_errors() {
        let d = parse("C:\\work\\pass.hlsl:2:10: fatal error: 'x.hlsl' file not found\n#include \"x.hlsl\"\n         ^\n");
        assert_eq!(d, vec![Diagnostic { file: Some("C:/work/pass.hlsl".into()), line: 2, column: 10, severity: Severity::Error, message: "'x.hlsl' file not found".into() }]);
    }

    #[test]
    fn lines_without_a_location() {
        let d = parse("error: validation errors\nsomething else\nfile.hlsl:4: warning: no column\n");
        assert_eq!(d.len(), 2, "{d:#?}");
        assert_eq!(d[0], Diagnostic { file: None, line: 0, column: 0, severity: Severity::Error, message: "validation errors".into() });
        assert_eq!((d[1].file.as_deref(), d[1].line, d[1].column), (Some("file.hlsl"), 4, 0));
    }

    #[test]
    fn drive_letter_paths_without_a_column() {
        let d = parse("C:\\x.hlsl:4: warning: no column\n");
        assert_eq!(d, vec![Diagnostic { file: Some("C:/x.hlsl".into()), line: 4, column: 0, severity: Severity::Warning, message: "no column".into() }]);
    }

    #[test]
    fn the_first_error_leads() {
        let d = parse("a.hlsl:1:2: warning: first\nIn file included from a.hlsl:5:\nb.hlsl:3:4: error: real\nb.hlsl:6:1: note: see this\nb.hlsl:7:1: warning: later\nb.hlsl:8:1: error: second\n");
        assert_eq!(d.iter().map(|d| (d.line, d.severity)).collect::<Vec<_>>(), vec![
            (3, Severity::Error),
            (5, Severity::Note),
            (6, Severity::Note),
            (1, Severity::Warning),
            (7, Severity::Warning),
            (8, Severity::Error),
        ]);
        assert_eq!(d[0].message, "real");
        // Without an error the order is the output's.
        let d = parse("a.hlsl:1:2: warning: one\na.hlsl:2:2: note: two\n");
        assert_eq!(d.iter().map(|d| d.line).collect::<Vec<_>>(), vec![1, 2]);
    }

    #[test]
    fn remarks_and_continuations_stay_in_the_message_only() {
        let out = "a.hlsl:1:1: remark: loop unrolled\na.hlsl:2:3: error: first line of a message\n    that continues here\n";
        let Error::Shader { message, diagnostics } = shader_error(out, parse(out)) else { panic!() };
        assert_eq!(diagnostics, vec![Diagnostic { file: Some("a.hlsl".into()), line: 2, column: 3, severity: Severity::Error, message: "first line of a message".into() }]);
        assert!(message.contains("remark: loop unrolled") && message.contains("that continues here"), "{message}");
    }

    #[test]
    fn metal_output() {
        let Error::Shader { message, diagnostics } = msl_error("Compilation failed: \n\nprogram_source:3:5: error: use of undeclared identifier 'x'\n    x = 1;\n    ^\n".into()) else { panic!() };
        assert!(message.starts_with("Compilation failed"));
        assert_eq!((diagnostics[0].file.as_deref(), diagnostics[0].line, diagnostics[0].column), (Some("<msl>"), 3, 5));
        // As the Metal backend builds it (backend/metal/compute.rs).
        let Error::Shader { message, diagnostics } = msl_error("unable to compile MSL: Compilation failed: \n\nprogram_source:3:5: error: use of undeclared identifier 'x'\n    x = 1;\n    ^\n".into()) else { panic!() };
        assert!(message.starts_with("unable to compile MSL: Compilation failed"));
        assert_eq!(diagnostics, vec![Diagnostic { file: Some("<msl>".into()), line: 3, column: 5, severity: Severity::Error, message: "use of undeclared identifier 'x'".into() }]);
    }

    #[test]
    fn shader_errors_always_have_a_diagnostic() {
        let Error::Shader { diagnostics, .. } = shader_error("SPIRV-Cross: boom", Vec::new()) else { panic!() };
        assert_eq!(diagnostics, vec![Diagnostic { file: None, line: 0, column: 0, severity: Severity::Error, message: "SPIRV-Cross: boom".into() }]);
    }

    #[test]
    fn include_paths() {
        assert_eq!(normalize_include_path(".\\lib/./a.hlsl"), "lib/a.hlsl");
        assert_eq!(normalize_include_path("lib/../b.hlsl"), "b.hlsl");
        assert_eq!(normalize_include_path("../x.hlsl"), "../x.hlsl");
        assert_eq!(normalize_include_path("a/b/../../../x"), "../x");
        assert_eq!(normalize_include_path("/abs/./x"), "/abs/x");
        assert_eq!(normalize_include_path("/../x"), "/x");
    }
}

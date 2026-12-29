//! Pure-Rust ROOT `TBufferFile` / `TStreamerInfo` recursive object-graph reader.
//!
//! Decodes arbitrary streamed ROOT objects (including ROOT 6 RooFit and CMS Combine
//! `RooWorkspace` object graphs) strictly from the file's `TStreamerInfo` table plus
//! ROOT/RooFit's hand-written custom streamers (`TObject`, `TNamed`, `TList`, `TObjArray`,
//! `TRefArray`, `TRef`, `TArray*`, `TMatrixTSym<double>`, `RooRealVar`, `RooLinkedList`,
//! `RooRefArray`, `RooCategory`, `RooWorkspace::CodeRepo`, `RooAbsBinning`, `RooBinning`,
//! `TBasket`).
//!
//! Safety invariants:
//! - No `unsafe` code (`#![forbid(unsafe_code)]` at crate root).
//! - No `.unwrap()` / `.expect()` on untrusted binary bytes; all counts are validated
//!   against remaining buffer bytes before allocation.
//! - Hard recursion depth cap ([`DEEPEST`]) executed on a dedicated scoped stack thread
//!   ([`on_deep_stack`]) so deeply linked RooFit graphs never overflow a 2 MiB test stack.
//! - Bounded allocation budget ([`BUDGET_PER_BYTE`] bytes per buffer byte + [`BUDGET_FLOOR`])
//!   so malformed streamer infos cannot trigger unbounded memory expansion.

use std::borrow::Borrow;
use std::collections::HashMap;
use std::fmt;
use std::ops::Deref;
use std::sync::Arc;

use hep_root::cursor::{
    Cursor, BYTE_COUNT_MASK, CLASS_MASK, MAP_OFFSET, NEW_CLASS_TAG, STREAMED_MEMBER_WISE,
};
use hep_root::streamer_info::{stl, types, ElementKind, StreamerElement, StreamerInfo};

/// Result alias for binary streamer decoding.
pub type DecodeResult<T> = Result<T, String>;

/// Maximum object nesting depth across members, containers, and pointers.
pub const DEEPEST: usize = 10_000;

/// Stack size reserved for the scoped reader thread (virtual pages; only touched pages commit).
const STACK_BYTES: usize = DEEPEST * 16 * 1024 + (1 << 20);

/// Maximum decoded object-graph memory per input buffer byte.
pub const BUDGET_PER_BYTE: usize = 64;

/// Minimum decoded memory budget for small buffers.
pub const BUDGET_FLOOR: usize = 2 << 20;

/// Hard upper bound on the total decoded object-graph allocation budget (2 GiB) so a large
/// legitimate buffer cannot expand by `BUDGET_PER_BYTE` into tens of gigabytes (`WS-15`).
pub const MAX_DECODED_GRAPH_BUDGET: usize = 2 << 30;

/// Maximum length of a class or C++ type name parsed from the stream.
const LONGEST_TYPE_NAME: usize = 1024;

/// Run `f` on a scoped thread with a large stack so deeply nested RooFit object graphs
/// (which can reach several thousand levels) cannot overflow the caller's stack.
pub fn on_deep_stack<T: Send>(f: impl FnOnce() -> DecodeResult<T> + Send) -> DecodeResult<T> {
    std::thread::scope(|scope| {
        let handle = std::thread::Builder::new()
            .name("hep-combine-rooworkspace-reader".into())
            .stack_size(STACK_BYTES)
            .spawn_scoped(scope, f)
            .map_err(|e| format!("failed to spawn RooWorkspace reader thread: {e}"))?;
        match handle.join() {
            Ok(res) => res,
            Err(_) => Err("RooWorkspace reader thread panicked unexpectedly".into()),
        }
    })
}

/// Shared interned class/member name.
#[derive(Clone, PartialEq, Eq, Hash, Default)]
pub struct Name(Arc<str>);

impl Name {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Deref for Name {
    type Target = str;
    fn deref(&self) -> &str {
        &self.0
    }
}

impl Borrow<str> for Name {
    fn borrow(&self) -> &str {
        &self.0
    }
}

impl From<&str> for Name {
    fn from(s: &str) -> Self {
        Self(Arc::from(s))
    }
}

impl From<String> for Name {
    fn from(s: String) -> Self {
        Self(Arc::from(s))
    }
}

impl PartialEq<str> for Name {
    fn eq(&self, other: &str) -> bool {
        &*self.0 == other
    }
}

impl PartialEq<&str> for Name {
    fn eq(&self, other: &&str) -> bool {
        &*self.0 == *other
    }
}

impl fmt::Debug for Name {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&*self.0, f)
    }
}

impl fmt::Display for Name {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// A decoded ROOT member value.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// A null object pointer or null counted array.
    Null,
    Bool(bool),
    Int(i64),
    UInt(u64),
    Float(f64),
    /// A `TString`, `std::string`, or `char*`.
    Str(String),
    /// A numeric floating-point array (`Double_t*`, `TArrayD`, `vector<double>`, etc.).
    Doubles(Vec<f64>),
    /// Any other fixed array, counted array, or STL container.
    Array(Vec<Value>),
    /// An embedded sub-object streamed in place.
    Object(Box<Object>),
    /// Raw payload bytes (e.g. an inline `TBasket` data buffer).
    Bytes(Vec<u8>),
    /// An object streamed through an object pointer, indexed into [`Reader::objects`].
    Pointer(usize),
}

impl Value {
    pub fn kind_name(&self) -> &'static str {
        match self {
            Value::Null => "null",
            Value::Bool(_) => "bool",
            Value::Int(_) | Value::UInt(_) => "integer",
            Value::Float(_) => "float",
            Value::Str(_) => "string",
            Value::Doubles(_) | Value::Array(_) => "array",
            Value::Bytes(_) => "bytes",
            Value::Object(_) | Value::Pointer(_) => "object",
        }
    }
}

/// A decoded ROOT object: class name, class version, base classes, and ordered members.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Object {
    pub class: Name,
    pub version: i32,
    pub bases: Vec<Object>,
    pub members: Vec<(Name, Value)>,
}

impl Object {
    pub fn new(class: impl Into<Name>, version: i32) -> Self {
        Self {
            class: class.into(),
            version,
            bases: Vec::new(),
            members: Vec::new(),
        }
    }

    pub fn with(mut self, name: &str, value: Value) -> Self {
        self.members.push((name.into(), value));
        self
    }

    /// Look up member `name` on this object, falling back depth-first through base classes.
    pub fn get(&self, name: &str) -> Option<&Value> {
        self.members
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| v)
            .or_else(|| self.bases.iter().find_map(|b| b.get(name)))
    }

    /// Look up base class `class` at any inheritance depth.
    pub fn base(&self, class: &str) -> Option<&Object> {
        self.bases.iter().find_map(|b| {
            if b.class == class {
                Some(b)
            } else {
                b.base(class)
            }
        })
    }

    /// Whether this object is of `class` or inherits from `class`.
    pub fn is(&self, class: &str) -> bool {
        self.class == class || self.base(class).is_some()
    }

    pub fn get_str(&self, name: &str) -> Option<&str> {
        match self.get(name) {
            Some(Value::Str(s)) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn get_f64(&self, name: &str) -> Option<f64> {
        match self.get(name) {
            Some(Value::Float(v)) => Some(*v),
            _ => None,
        }
    }

    pub fn get_i64(&self, name: &str) -> Option<i64> {
        match self.get(name) {
            Some(Value::Int(v)) => Some(*v),
            Some(Value::UInt(v)) => i64::try_from(*v).ok(),
            _ => None,
        }
    }

    pub fn get_bool(&self, name: &str) -> Option<bool> {
        match self.get(name) {
            Some(Value::Bool(v)) => Some(*v),
            _ => None,
        }
    }
}

/// Pre-parsed streamer element with cached normalized names and container type AST.
struct Element {
    e: StreamerElement,
    name: Name,
    what: Name,
    class: Name,
    ty: Option<CppType>,
}

struct Info {
    class: Name,
    version: i32,
    elements: Vec<Element>,
}

impl Info {
    fn from_streamer(info: &StreamerInfo) -> Self {
        let class = Name::from(normalise(&info.class));
        let elements = info
            .elements
            .iter()
            .cloned()
            .map(|e| {
                let of = if e.kind == ElementKind::Base {
                    e.name.as_str()
                } else {
                    e.type_name.trim_end_matches('*')
                };
                let ty = if matches!(e.type_code, types::STL | types::STL_POINTER) {
                    parse_type(e.type_name.trim_end_matches('*'))
                        .ok()
                        .map(|mut t| {
                            // ROOT writes STL containers of C++ enums (e.g.
                            // `vector<CMSHistFunc::VerticalSetting>`) with a scalar `fCtype`
                            // (`types::INT = 3`), even though the C++ type string names the enum.
                            if let (Some((_, ctype)), CppType::Stl { kind, args }) = (e.stl, &mut t)
                            {
                                if !is_map(*kind)
                                    && args.len() == 1
                                    && matches!(args[0], CppType::Class(_))
                                    && is_scalar_basic_type(ctype)
                                {
                                    args[0] = CppType::Basic(ctype);
                                }
                            }
                            t
                        })
                } else {
                    None
                };
                Element {
                    name: Name::from(e.name.as_str()),
                    what: Name::from(format!("{}::{}", info.class, e.name)),
                    class: Name::from(normalise(of)),
                    ty,
                    e,
                }
            })
            .collect();
        Info {
            class,
            version: info.version,
            elements,
        }
    }
}

/// Indexed `TStreamerInfo` table for one ROOT file.
pub struct Infos {
    list: Vec<Info>,
    by_version: HashMap<Name, HashMap<i32, usize>>,
    by_checksum: HashMap<Name, HashMap<u32, usize>>,
    nonzero: HashMap<Name, bool>,
}

impl Infos {
    /// Construct an empty streamer-info registry (for unit/integration tests without a ROOT file).
    #[doc(hidden)]
    pub fn empty() -> Self {
        Self::new(&[])
    }

    pub(crate) fn new(list: &[StreamerInfo]) -> Self {
        let mut by_version: HashMap<Name, HashMap<i32, usize>> = HashMap::new();
        let mut by_checksum: HashMap<Name, HashMap<u32, usize>> = HashMap::new();
        let mut nonzero = HashMap::new();
        let parsed: Vec<Info> = list
            .iter()
            .enumerate()
            .map(|(i, raw)| {
                let info = Info::from_streamer(raw);
                by_version
                    .entry(info.class.clone())
                    .or_default()
                    .entry(info.version)
                    .or_insert(i);
                by_checksum
                    .entry(info.class.clone())
                    .or_default()
                    .entry(raw.checksum)
                    .or_insert(i);
                *nonzero.entry(info.class.clone()).or_insert(false) |= info.version != 0;
                info
            })
            .collect();
        Self {
            list: parsed,
            by_version,
            by_checksum,
            nonzero,
        }
    }

    fn at_version(&self, class: &str, version: i32) -> Option<&Info> {
        self.by_version
            .get(class)
            .and_then(|m| m.get(&version))
            .map(|&i| &self.list[i])
    }

    fn at_checksum(&self, class: &str, checksum: u32) -> Option<&Info> {
        self.by_checksum
            .get(class)
            .and_then(|m| m.get(&checksum))
            .map(|&i| &self.list[i])
    }

    fn has_info(&self, class: &str) -> bool {
        self.nonzero.contains_key(class)
    }
}

/// Normalize a C++ type name by stripping `std::`, `const `, and spaces around template/pointer tokens.
pub fn normalise(name: &str) -> String {
    let name = name.replace("std::", "").replace("const ", "");
    let words: Vec<&str> = name.split_whitespace().collect();
    let mut out = String::with_capacity(name.len());
    for (i, w) in words.iter().enumerate() {
        if i > 0 {
            let prev = out.chars().last().unwrap_or(' ');
            let next = w.chars().next().unwrap_or(' ');
            if !matches!(prev, '<' | '>' | ',' | '*' | '&')
                && !matches!(next, '<' | '>' | ',' | '*' | '&')
            {
                out.push(' ');
            }
        }
        out.push_str(w);
    }
    out
}

#[derive(Debug, Clone, PartialEq)]
enum CppType {
    Basic(i32),
    StdString,
    TString,
    Pointer(String),
    Class(String),
    Stl { kind: i32, args: Vec<CppType> },
}

fn basic_code(name: &str) -> Option<i32> {
    use types::*;
    Some(match name {
        "bool" | "Bool_t" => BOOL,
        "char" | "Char_t" => CHAR,
        "unsigned char" | "UChar_t" => UCHAR,
        "short" | "Short_t" => SHORT,
        "unsigned short" | "UShort_t" => USHORT,
        "int" | "Int_t" => INT,
        "unsigned int" | "unsigned" | "UInt_t" => UINT,
        "long" | "Long_t" => LONG,
        "unsigned long" | "ULong_t" => ULONG,
        "long long" | "Long64_t" => LONG64,
        "unsigned long long" | "ULong64_t" => ULONG64,
        "float" | "Float_t" => FLOAT,
        "double" | "Double_t" => DOUBLE,
        "Double32_t" => DOUBLE32,
        "Float16_t" => FLOAT16,
        _ => return None,
    })
}

fn basic_name(code: i32) -> &'static str {
    use types::*;
    match code {
        BOOL => "bool",
        CHAR => "char",
        UCHAR => "unsigned char",
        SHORT => "short",
        USHORT => "unsigned short",
        INT => "int",
        UINT => "unsigned int",
        LONG => "long",
        ULONG => "unsigned long",
        LONG64 => "Long64_t",
        ULONG64 => "ULong64_t",
        FLOAT => "float",
        DOUBLE32 => "Double32_t",
        FLOAT16 => "Float16_t",
        _ => "double",
    }
}

fn template_args(name: &str) -> Option<(&str, Vec<&str>)> {
    let open = name.find('<')?;
    if !name.ends_with('>') {
        return None;
    }
    let inner = &name[open + 1..name.len() - 1];
    let mut args = Vec::new();
    let mut depth = 0i32;
    let mut from = 0usize;
    for (i, ch) in inner.char_indices() {
        match ch {
            '<' => depth += 1,
            '>' => depth -= 1,
            ',' if depth == 0 => {
                args.push(&inner[from..i]);
                from = i + 1;
            }
            _ => {}
        }
    }
    args.push(&inner[from..]);
    Some((&name[..open], args))
}

fn stl_kind(name: &str) -> Option<i32> {
    let open = name.find('<')?;
    let outer = &name[..open];
    Some(match outer {
        "vector" => stl::VECTOR,
        "list" => stl::LIST,
        "deque" => stl::DEQUE,
        "map" => stl::MAP,
        "multimap" => stl::MULTIMAP,
        "set" => stl::SET,
        "multiset" => stl::MULTISET,
        "unordered_set" => stl::UNORDERED_SET,
        "unordered_multiset" => stl::UNORDERED_MULTISET,
        "unordered_map" => stl::UNORDERED_MAP,
        "unordered_multimap" => stl::UNORDERED_MULTIMAP,
        _ => return None,
    })
}

fn is_map(kind: i32) -> bool {
    matches!(
        kind,
        stl::MAP | stl::MULTIMAP | stl::UNORDERED_MAP | stl::UNORDERED_MULTIMAP
    )
}

fn parse_type(name: &str) -> DecodeResult<CppType> {
    let norm = normalise(name);
    if norm.len() > LONGEST_TYPE_NAME {
        return Err(format!("C++ type name exceeds {LONGEST_TYPE_NAME} bytes"));
    }
    parse_normalised(&norm, 0)
}

fn parse_normalised(name: &str, depth: usize) -> DecodeResult<CppType> {
    if depth > 64 {
        return Err(format!("C++ type nesting too deep: {name}"));
    }
    if let Some(class) = name.strip_suffix('*') {
        if class.ends_with('*')
            || basic_code(class).is_some()
            || (class.contains('<') && stl_kind(class).is_some())
        {
            return Err(format!("unsupported container pointer element: {name}"));
        }
        return Ok(CppType::Pointer(class.to_string()));
    }
    if let Some(code) = basic_code(name) {
        return Ok(CppType::Basic(code));
    }
    match name {
        "string" => return Ok(CppType::StdString),
        "TString" => return Ok(CppType::TString),
        _ => {}
    }
    if let Some(kind) = stl_kind(name) {
        let (_, raw_args) =
            template_args(name).ok_or_else(|| format!("malformed STL container type: {name}"))?;
        let mut parsed = Vec::with_capacity(raw_args.len());
        for a in raw_args {
            parsed.push(parse_normalised(a, depth + 1)?);
        }
        let wanted = if is_map(kind) { 2 } else { 1 };
        if parsed.len() < wanted {
            return Err(format!("STL container missing template args: {name}"));
        }
        parsed.truncate(wanted);
        return Ok(CppType::Stl { kind, args: parsed });
    }
    Ok(CppType::Class(name.to_string()))
}

fn value_class(kind: i32, args: &[CppType]) -> Option<String> {
    fn type_name(t: &CppType) -> String {
        match t {
            CppType::Basic(code) => basic_name(*code).to_string(),
            CppType::StdString => "string".into(),
            CppType::TString => "TString".into(),
            CppType::Pointer(c) => format!("{c}*"),
            CppType::Class(c) => c.clone(),
            CppType::Stl { kind, args } => {
                let outer = match *kind {
                    stl::VECTOR => "vector",
                    stl::LIST => "list",
                    stl::DEQUE => "deque",
                    stl::MAP => "map",
                    stl::MULTIMAP => "multimap",
                    stl::SET => "set",
                    stl::MULTISET => "multiset",
                    stl::UNORDERED_SET => "unordered_set",
                    stl::UNORDERED_MULTISET => "unordered_multiset",
                    stl::UNORDERED_MAP => "unordered_map",
                    _ => "unordered_multimap",
                };
                let joined = args.iter().map(type_name).collect::<Vec<_>>().join(",");
                format!("{outer}<{joined}>")
            }
        }
    }
    if is_map(kind) {
        let first = args.first()?;
        let second = args.get(1)?;
        Some(format!("pair<{},{}>", type_name(first), type_name(second)))
    } else {
        match args.first()? {
            CppType::Class(c) => Some(c.clone()),
            _ => None,
        }
    }
}

/// Synthesize a `pair<K, V>` `Info` when ROOT elides a streamer info for a pair type.
fn synth_pair_info(kind: i32, args: &[CppType]) -> Option<Info> {
    let pair_args = if is_map(kind) {
        args.to_vec()
    } else if let Some(CppType::Class(c)) = args.first() {
        if !c.starts_with("pair<") {
            return None;
        }
        let (_, inner) = template_args(c)?;
        inner
            .into_iter()
            .map(|a| parse_normalised(a, 0))
            .collect::<DecodeResult<Vec<_>>>()
            .ok()?
    } else {
        return None;
    };
    let [first, second] = pair_args.as_slice() else {
        return None;
    };
    let make_el = |name: &str, t: &CppType| -> Option<StreamerElement> {
        let (ekind, type_code, type_name, stl) = match t {
            CppType::Basic(code) => (ElementKind::BasicType, *code, String::new(), None),
            CppType::StdString => (
                ElementKind::StlString,
                types::STL,
                "string".into(),
                Some((types::STL_STRING, types::STL_STRING)),
            ),
            CppType::TString => (ElementKind::String, types::TSTRING, "TString".into(), None),
            CppType::Pointer(cls) => (
                ElementKind::ObjectPointer,
                types::OBJECT_POINTER,
                format!("{cls}*"),
                None,
            ),
            CppType::Class(cls) => (ElementKind::Object, types::OBJECT, cls.clone(), None),
            CppType::Stl { .. } => return None,
        };
        Some(StreamerElement {
            kind: ekind,
            name: name.into(),
            title: String::new(),
            type_code,
            type_name,
            size: 0,
            array_length: 0,
            array_dim: 0,
            max_index: [0; 5],
            counter: None,
            base_version: None,
            stl,
        })
    };
    let elements = vec![make_el("first", first)?, make_el("second", second)?];
    let class = value_class(stl::MAP, &pair_args)?;
    Some(Info::from_streamer(&StreamerInfo {
        class,
        version: 1,
        checksum: 0,
        elements,
    }))
}

/// Minimum class version where ROOT's `Streamer` delegates to `ReadClassBuffer`.
const CLASS_BUFFER_FROM: &[(&str, i32)] = &[
    ("TAttAxis", 4),
    ("TAxis", 6),
    ("TH1", 3),
    ("TH2", 3),
    ("TH1C", 2),
    ("TH1S", 2),
    ("TH1I", 2),
    ("TH1F", 2),
    ("TH1D", 2),
    ("TTree", 5),
    ("TBranch", 10),
    ("TLeaf", 2),
    ("TVectorT<double>", 2),
    ("TMatrixT<double>", 3),
    ("RooFitResult", 4),
    ("RooDataHist", 3),
    ("RooDataSet", 2),
    ("RooBinning", 2),
];

type Counters = Vec<(Name, i64)>;

const OBJECT_BYTES: usize = std::mem::size_of::<Object>();
const MEMBER_BYTES: usize = std::mem::size_of::<(Name, Value)>();
const VALUE_BYTES: usize = std::mem::size_of::<Value>();

/// Recursive `TBufferFile` object-graph reader over one decompressed ROOT key buffer.
pub struct Reader<'i> {
    infos: &'i Infos,
    /// Objects read via object pointers (and the top-level object at index 0).
    pub objects: Vec<Option<Object>>,
    /// Buffer displacement -> index in `objects`.
    tags: HashMap<u64, usize>,
    /// Buffer displacement -> normalized class name.
    classes: HashMap<u64, Name>,
    depth: usize,
    budget: usize,
}

impl<'i> Reader<'i> {
    pub fn new(infos: &'i Infos, buffer_len: usize) -> Self {
        let budget = buffer_len
            .saturating_mul(BUDGET_PER_BYTE)
            .saturating_add(BUDGET_FLOOR)
            .min(MAX_DECODED_GRAPH_BUDGET);
        Self {
            infos,
            objects: Vec::new(),
            tags: HashMap::new(),
            classes: HashMap::new(),
            depth: 0,
            budget,
        }
    }

    fn charge(&mut self, c: &Cursor, bytes: usize) -> DecodeResult<()> {
        match self.budget.checked_sub(bytes) {
            Some(left) => {
                self.budget = left;
                Ok(())
            }
            None => Err(format!(
                "at offset {}: decoded object graph exceeded memory allocation budget (min({BUDGET_PER_BYTE}x buffer size + {BUDGET_FLOOR}, {MAX_DECODED_GRAPH_BUDGET} bytes))",
                c.displacement()
            )),
        }
    }

    fn charge_n(&mut self, c: &Cursor, n: usize, size: usize) -> DecodeResult<()> {
        self.charge(c, n.saturating_mul(size))
    }

    fn enter(&mut self, c: &Cursor) -> DecodeResult<()> {
        self.depth += 1;
        if self.depth > DEEPEST {
            return Err(format!(
                "at offset {}: object nesting exceeded maximum depth ({DEEPEST})",
                c.displacement()
            ));
        }
        Ok(())
    }

    /// Read the top-level object of a `TKey` buffer, registering displacement `1`
    /// (matching ROOT `TKey`'s `MapObject`) so internal self-references resolve.
    pub(crate) fn read_top(&mut self, c: &mut Cursor, class: &str) -> DecodeResult<usize> {
        let index = self.objects.len();
        self.objects.push(None);
        self.tags.insert(1, index);
        let obj = self.class(c, class)?;
        self.objects[index] = Some(obj);
        if !c.at_end() {
            return Err(format!(
                "{} trailing bytes after top-level {class}",
                c.remaining()
            ));
        }
        Ok(index)
    }

    /// Fetch the object stored at `index`.
    pub fn object(&self, index: usize) -> DecodeResult<&Object> {
        self.objects
            .get(index)
            .and_then(Option::as_ref)
            .ok_or_else(|| format!("object pointer #{index} is unresolved"))
    }

    /// Resolve a `Value::Pointer`, `Value::Object`, or `Value::Null`.
    pub fn pointee<'a>(&'a self, value: &'a Value, what: &str) -> DecodeResult<Option<&'a Object>> {
        match value {
            Value::Null => Ok(None),
            Value::Pointer(i) => match self.objects.get(*i) {
                Some(Some(obj)) => Ok(Some(obj)),
                _ => Err(format!("{what}: reference to object #{i} still being read")),
            },
            Value::Object(obj) => Ok(Some(obj.as_ref())),
            other => Err(format!(
                "{what}: expected object/pointer, got {}",
                other.kind_name()
            )),
        }
    }

    /// Decode a ROOT object pointer (`TBufferFile::ReadObjectAny`).
    pub(crate) fn pointer(&mut self, c: &mut Cursor) -> DecodeResult<Value> {
        let beginning = c.displacement();
        let first = c.u32().map_err(|e| e.to_string())?;
        if first == 0 {
            return Ok(Value::Null);
        }
        if first & BYTE_COUNT_MASK == 0 || first == NEW_CLASS_TAG {
            if first & CLASS_MASK != 0 {
                return Err(format!(
                    "at offset {}: class tag {first:#x} without byte count",
                    c.displacement()
                ));
            }
            return self
                .tags
                .get(&(first as u64))
                .copied()
                .map(Value::Pointer)
                .ok_or_else(|| {
                    format!(
                        "at offset {}: back-reference {first} to unknown object",
                        c.displacement()
                    )
                });
        }
        let byte_count = (first & !BYTE_COUNT_MASK) as usize;
        let end = c
            .pos()
            .checked_add(byte_count)
            .filter(|&end| end <= c.pos() + c.remaining())
            .ok_or_else(|| {
                format!(
                    "at offset {}: object byte count {byte_count} exceeds remaining {} bytes",
                    c.displacement(),
                    c.remaining()
                )
            })?;
        let tag_pos = c.displacement();
        let tag = c.u32().map_err(|e| e.to_string())?;
        let class = if tag == NEW_CLASS_TAG {
            let raw_name = c.cstring().map_err(|e| e.to_string())?;
            if raw_name.len() > LONGEST_TYPE_NAME {
                return Err(format!(
                    "class name exceeds {LONGEST_TYPE_NAME} bytes ({} bytes)",
                    raw_name.len()
                ));
            }
            let norm = Name::from(normalise(&raw_name));
            self.classes.insert(tag_pos + MAP_OFFSET, norm.clone());
            norm
        } else if tag & CLASS_MASK != 0 {
            let at = (tag & !CLASS_MASK) as u64;
            self.classes.get(&at).cloned().ok_or_else(|| {
                format!(
                    "at offset {}: class back-reference {at} not found",
                    c.displacement()
                )
            })?
        } else {
            return Err(format!(
                "at offset {}: unexpected object tag {tag:#x} after byte count",
                c.displacement()
            ));
        };
        if c.pos() > end {
            return Err(format!(
                "class name {class} runs past object byte count end"
            ));
        }
        self.charge(c, OBJECT_BYTES + 32)?;
        let index = self.objects.len();
        self.objects.push(None);
        self.tags.insert(beginning + MAP_OFFSET, index);
        let obj = self.class(c, &class)?;
        if c.pos() != end {
            return Err(format!(
                "{class} object ended {} bytes from its byte count",
                c.pos() as i64 - end as i64
            ));
        }
        self.objects[index] = Some(obj);
        Ok(Value::Pointer(index))
    }

    /// Decode an object of `class` (including its version header if applicable).
    pub(crate) fn class(&mut self, c: &mut Cursor, class: &str) -> DecodeResult<Object> {
        self.charge(c, 2 * OBJECT_BYTES + 4 * MEMBER_BYTES)?;
        self.enter(c)?;
        let result = self.dispatch(c, class);
        self.depth -= 1;
        result
    }

    fn dispatch(&mut self, c: &mut Cursor, class: &str) -> DecodeResult<Object> {
        match class {
            "TObject" => self.read_tobject(c),
            "TNamed" => self.read_tnamed(c),
            "TString" => Ok(Object::new("TString", 0).with(
                "fString",
                Value::Str(c.string().map_err(|e| e.to_string())?),
            )),
            "TList" | "THashList" => self.read_tlist(c, class),
            "TObjArray" => self.read_tobjarray(c),
            "TRefArray" => self.read_trefarray(c),
            "TRef" => self.read_tref(c),
            "TArrayC" | "TArrayS" | "TArrayI" | "TArrayL" | "TArrayL64" | "TArrayF" | "TArrayD" => {
                self.read_tarray(c, class)
            }
            "TMatrixTSym<double>" => self.read_matrix_sym_f64(c),
            "RooRealVar" => self.read_roo_real_var(c),
            "RooLinkedList" => self.read_roo_linked_list(c),
            "RooRefArray" => self.read_roo_ref_array(c),
            "RooCategory" => self.read_roo_category(c),
            "RooWorkspace::CodeRepo" => self.read_code_repo(c),
            "RooAbsBinning" => self.read_roo_abs_binning(c),
            "RooBinning" => self.read_roo_binning(c),
            "RooMappedCategory::Entry" if !self.infos.has_info(class) => {
                self.read_mapped_cat_entry(c)
            }
            "TBasket" => self.read_tbasket(c),
            _ => self.read_class_buffer(c, class),
        }
    }

    fn read_class_buffer(&mut self, c: &mut Cursor, class: &str) -> DecodeResult<Object> {
        let (version, checksum, end) = self.read_version(c, class)?;
        self.read_members(c, class, version, checksum, end)
    }

    fn read_version(
        &mut self,
        c: &mut Cursor,
        class: &str,
    ) -> DecodeResult<(i32, Option<u32>, usize)> {
        let (version_u16, end) = counted_version(c, class)?;
        let version = version_u16 as i16 as i32;
        let checksum = if version <= 0 && self.infos.nonzero.get(class).copied().unwrap_or(true) {
            Some(c.u32().map_err(|e| e.to_string())?)
        } else {
            None
        };
        Ok((version, checksum, end))
    }

    fn read_members(
        &mut self,
        c: &mut Cursor,
        class: &str,
        version: i32,
        checksum: Option<u32>,
        end: usize,
    ) -> DecodeResult<Object> {
        if let Some(&(_, min_ver)) = CLASS_BUFFER_FROM.iter().find(|(n, _)| *n == class) {
            if version < min_ver {
                return Err(format!(
                    "{class} version {version} is older than supported minimum version {min_ver}"
                ));
            }
        }
        let info =
            match checksum {
                Some(sum) => self.infos.at_checksum(class, sum).ok_or_else(|| {
                    format!("{class}: no TStreamerInfo matching checksum {sum:#x}")
                })?,
                None => self.infos.at_version(class, version).ok_or_else(|| {
                    format!("{class} version {version}: no TStreamerInfo in file")
                })?,
            };
        let mut object = Object::new(info.class.clone(), info.version);
        let mut counters = Counters::new();
        self.read_elements(c, info, &mut object, &mut counters)?;
        exact(c, end, class, version.max(0) as u16)?;
        Ok(object)
    }

    fn read_elements(
        &mut self,
        c: &mut Cursor,
        info: &Info,
        object: &mut Object,
        counters: &mut Counters,
    ) -> DecodeResult<()> {
        for el in &info.elements {
            if el.e.kind == ElementKind::Base {
                let base = match el.e.type_code {
                    types::TOBJECT => self.read_tobject(c)?,
                    types::TNAMED => self.read_tnamed(c)?,
                    types::BASE => self.class(c, &el.class)?,
                    other => {
                        return Err(format!(
                            "{}: unsupported base class {} type code {other}",
                            info.class, el.name
                        ));
                    }
                };
                collect_counters(&base, counters);
                object.bases.push(base);
            } else {
                self.charge(c, MEMBER_BYTES)?;
                let value = self.read_member(c, el, el.e.type_code, counters)?;
                if el.e.type_code == types::COUNTER {
                    if let Value::Int(n) = value {
                        counters.push((el.name.clone(), n));
                    }
                }
                object.members.push((el.name.clone(), value));
            }
        }
        Ok(())
    }

    fn read_member(
        &mut self,
        c: &mut Cursor,
        el: &Element,
        t: i32,
        counters: &Counters,
    ) -> DecodeResult<Value> {
        use types::*;
        let e = &el.e;
        let array_len = || -> DecodeResult<usize> {
            match usize::try_from(e.array_length) {
                Ok(n) if n > 0 => Ok(n),
                _ => Err(format!(
                    "{}: invalid fixed array length {}",
                    el.what, e.array_length
                )),
            }
        };
        match t {
            CHAR..=FLOAT16 => self.read_basic(c, t, &el.name, &e.title),
            _ if OFFSET_L < t && t < OFFSET_P => {
                let n = array_len()?;
                self.read_basics(c, t - OFFSET_L, n, &el.name, &e.title)
            }
            _ if OFFSET_P < t && t < OFFSET_P + 20 => {
                let cname = e
                    .counter
                    .as_ref()
                    .map(|k| k.name.as_str())
                    .unwrap_or_default();
                let count_val = counters
                    .iter()
                    .rev()
                    .find(|(k, _)| k == cname)
                    .map(|(_, n)| *n)
                    .ok_or_else(|| format!("{}: missing counter {cname}", el.what))?;
                let n = usize::try_from(count_val)
                    .map_err(|_| format!("{}: negative counter {count_val}", el.what))?;
                if c.u8().map_err(|err| err.to_string())? == 0 {
                    return Ok(Value::Null);
                }
                self.read_basics(c, t - OFFSET_P, n, &el.name, &e.title)
            }
            OBJECT | ANY | OBJECT_P_NOT_NULL | ANY_P_NOT_NULL => {
                Ok(Value::Object(Box::new(self.class(c, &el.class)?)))
            }
            OBJECT_POINTER | ANY_POINTER => self.pointer(c),
            TSTRING => Ok(Value::Str(c.string().map_err(|err| err.to_string())?)),
            TOBJECT => Ok(Value::Object(Box::new(self.read_tobject(c)?))),
            TNAMED => Ok(Value::Object(Box::new(self.read_tnamed(c)?))),
            _ if t == e.type_code
                && ((OFFSET_L + OBJECT..=OFFSET_L + TNAMED).contains(&t)
                    || t == OFFSET_L + ANY_P_NOT_NULL
                    || t == OFFSET_L + ANY_POINTER) =>
            {
                let n = array_len()?;
                let mut out = Vec::with_capacity(n.min(c.remaining()));
                for _ in 0..n {
                    if c.remaining() == 0 {
                        return Err(format!("{}: fixed array of {n} runs past buffer", el.what));
                    }
                    self.charge(c, VALUE_BYTES)?;
                    out.push(self.read_member(c, el, t - OFFSET_L, counters)?);
                }
                Ok(Value::Array(out))
            }
            STL | STL_POINTER if t == e.type_code => self.read_stl_member(c, el),
            STREAM_LOOP if t == e.type_code => self.read_stream_loop(c, el, counters),
            _ => Err(format!(
                "unsupported streamer member {} of type {t} ({})",
                el.what, e.type_name
            )),
        }
    }

    fn read_basic(
        &mut self,
        c: &mut Cursor,
        code: i32,
        name: &str,
        title: &str,
    ) -> DecodeResult<Value> {
        use types::*;
        Ok(match code {
            CHAR => Value::Int(c.u8().map_err(|e| e.to_string())? as i8 as i64),
            SHORT => Value::Int(c.i16().map_err(|e| e.to_string())? as i64),
            INT | COUNTER => Value::Int(c.i32().map_err(|e| e.to_string())? as i64),
            LONG | LONG64 => Value::Int(c.i64().map_err(|e| e.to_string())?),
            UCHAR => Value::UInt(c.u8().map_err(|e| e.to_string())? as u64),
            USHORT => Value::UInt(c.u16().map_err(|e| e.to_string())? as u64),
            UINT => Value::UInt(c.u32().map_err(|e| e.to_string())? as u64),
            BITS => {
                let bits = c.u32().map_err(|e| e.to_string())?;
                const IS_REFERENCED: u32 = 1 << 4;
                if bits & IS_REFERENCED != 0 {
                    let _ = c.u16().map_err(|e| e.to_string())?;
                }
                Value::UInt(bits as u64)
            }
            ULONG | ULONG64 => Value::UInt(c.u64().map_err(|e| e.to_string())?),
            BOOL => Value::Bool(c.u8().map_err(|e| e.to_string())? != 0),
            FLOAT => Value::Float(c.f32().map_err(|e| e.to_string())? as f64),
            DOUBLE => Value::Float(c.f64().map_err(|e| e.to_string())?),
            DOUBLE32 | FLOAT16 => {
                if title.trim_start().starts_with('[') {
                    return Err(format!(
                        "{} {name} with packed range ({}) is unsupported",
                        basic_name(code),
                        title.trim()
                    ));
                }
                Value::Float(c.f32().map_err(|e| e.to_string())? as f64)
            }
            CHAR_STAR => {
                let n = c.i32().map_err(|e| e.to_string())?;
                let n = usize::try_from(n).unwrap_or(0);
                let bytes = c.bytes(n).map_err(|e| e.to_string())?;
                Value::Str(String::from_utf8_lossy(bytes).into_owned())
            }
            _ => return Err(format!("{name}: unsupported basic type code {code}")),
        })
    }

    fn read_basics(
        &mut self,
        c: &mut Cursor,
        code: i32,
        n: usize,
        name: &str,
        title: &str,
    ) -> DecodeResult<Value> {
        use types::*;
        let width: usize = match code {
            CHAR | UCHAR | BOOL => 1,
            SHORT | USHORT => 2,
            INT | COUNTER | UINT | FLOAT | BITS | DOUBLE32 | FLOAT16 => 4,
            LONG | LONG64 | ULONG | ULONG64 | DOUBLE => 8,
            _ => return Err(format!("{name}: unsupported basic array type code {code}")),
        };
        if matches!(code, DOUBLE32 | FLOAT16) && title.trim_start().starts_with('[') {
            return Err(format!(
                "{} {name} array with packed range ({}) is unsupported",
                basic_name(code),
                title.trim()
            ));
        }
        if n.checked_mul(width)
            .is_none_or(|bytes| bytes > c.remaining())
        {
            return Err(format!(
                "{name}: array of {n} x {width} bytes exceeds remaining {} bytes",
                c.remaining()
            ));
        }
        match code {
            DOUBLE => {
                self.charge_n(c, n, 8)?;
                let mut out = Vec::with_capacity(n);
                for _ in 0..n {
                    out.push(c.f64().map_err(|e| e.to_string())?);
                }
                Ok(Value::Doubles(out))
            }
            FLOAT | DOUBLE32 | FLOAT16 => {
                self.charge_n(c, n, 8)?;
                let mut out = Vec::with_capacity(n);
                for _ in 0..n {
                    out.push(c.f32().map_err(|e| e.to_string())? as f64);
                }
                Ok(Value::Doubles(out))
            }
            _ => {
                self.charge_n(c, n, VALUE_BYTES)?;
                let mut out = Vec::with_capacity(n);
                for _ in 0..n {
                    out.push(self.read_basic(c, code, name, title)?);
                }
                Ok(Value::Array(out))
            }
        }
    }

    fn read_stl_member(&mut self, c: &mut Cursor, el: &Element) -> DecodeResult<Value> {
        let (stl_type, _) = el.e.stl.unwrap_or((0, 0));
        let ty = match &el.ty {
            Some(t) => t,
            None => {
                return Err(format!(
                    "{}: unsupported STL container type {}",
                    el.what, el.e.type_name
                ));
            }
        };
        if stl_type == types::STL_STRING || *ty == CppType::StdString {
            let (_, end) = counted_version(c, &el.name)?;
            let s = c.string().map_err(|e| e.to_string())?;
            exact(c, end, &el.what, 0)?;
            return Ok(Value::Str(s));
        }
        let CppType::Stl { kind, args } = ty else {
            return Err(format!(
                "{}: expected STL container, got {}",
                el.what, el.e.type_name
            ));
        };
        self.read_container(c, *kind, args, &el.what)
    }

    fn read_container(
        &mut self,
        c: &mut Cursor,
        kind: i32,
        args: &[CppType],
        what: &str,
    ) -> DecodeResult<Value> {
        self.enter(c)?;
        let res = self.read_container_inner(c, kind, args, what);
        self.depth -= 1;
        res
    }

    fn read_container_inner(
        &mut self,
        c: &mut Cursor,
        kind: i32,
        args: &[CppType],
        what: &str,
    ) -> DecodeResult<Value> {
        let (version, end) = counted_version(c, what)?;
        let val = if version & STREAMED_MEMBER_WISE != 0 {
            let class_raw = value_class(kind, args)
                .ok_or_else(|| format!("{what}: cannot determine member-wise value class"))?;
            let class = normalise(&class_raw);
            let v = c.i16().map_err(|e| e.to_string())? as i32;
            let checksum = if v <= 0 {
                Some(c.u32().map_err(|e| e.to_string())?)
            } else {
                None
            };
            let n = read_count(c, what)?;
            if n == 0 {
                exact(c, end, what, version & !STREAMED_MEMBER_WISE)?;
                return Ok(Value::Array(Vec::new()));
            }
            let found = match checksum {
                Some(sum) => self.infos.at_checksum(&class, sum),
                None => self.infos.at_version(&class, v),
            };
            let synthesized;
            let info = match found {
                Some(info) => info,
                None => {
                    synthesized = synth_pair_info(kind, args).ok_or_else(|| match checksum {
                        Some(sum) => format!(
                            "{what}: missing TStreamerInfo for member-wise {class} checksum {sum:#x}"
                        ),
                        None => format!(
                            "{what}: missing TStreamerInfo for member-wise {class} version {v}"
                        ),
                    })?;
                    &synthesized
                }
            };
            if let Some(bad) = info
                .elements
                .iter()
                .find(|el| is_fixed_array(el.e.type_code) && el.e.array_length <= 0)
            {
                return Err(format!(
                    "{}: fixed array of length {}",
                    bad.what, bad.e.array_length
                ));
            }
            if info.elements.is_empty() {
                return Err(format!(
                    "{what}: member-wise container of {class} has no members"
                ));
            }
            if n > c.remaining() {
                return Err(format!(
                    "{what}: {n} member-wise elements exceed remaining {} bytes",
                    c.remaining()
                ));
            }
            self.charge_n(
                c,
                n,
                OBJECT_BYTES + VALUE_BYTES + info.elements.len().saturating_mul(MEMBER_BYTES),
            )?;
            let mut objs: Vec<Object> = (0..n)
                .map(|_| Object::new(info.class.clone(), info.version))
                .collect();
            let counters = Counters::new();
            for el in &info.elements {
                if el.e.kind == ElementKind::Base {
                    match el.e.type_code {
                        types::TOBJECT => {
                            for obj in &mut objs {
                                obj.bases.push(self.read_tobject(c)?);
                            }
                        }
                        types::TNAMED => {
                            for obj in &mut objs {
                                obj.bases.push(self.read_tnamed(c)?);
                            }
                        }
                        types::BASE => {
                            // Member-wise base class: ROOT writes each element's base class in
                            // sequence if non-empty, or a single versioned loop via its streamer info.
                            let base_ver = el.e.base_version.unwrap_or(1);
                            if let Some(base_info) = self.infos.at_version(&el.class, base_ver) {
                                if base_info.elements.is_empty() {
                                    // Empty base class (e.g. RooPrintable): ROOT writes no payload
                                    // bytes in member-wise mode (or a 6-byte version header if any).
                                    continue;
                                }
                            }
                            for obj in &mut objs {
                                obj.bases.push(self.class(c, &el.class)?);
                            }
                        }
                        other => {
                            return Err(format!(
                                "{what}: member-wise base {} of unsupported type {other}",
                                el.name
                            ));
                        }
                    }
                    continue;
                }
                if el.e.type_code == types::STL {
                    let (sv, member_end) = counted_version(c, &el.what)?;
                    if sv & STREAMED_MEMBER_WISE != 0 {
                        return Err(format!(
                            "{what}: nested member-wise STL {} unsupported",
                            el.what
                        ));
                    }
                    let is_str = el.e.stl.is_some_and(|(k, _)| k == types::STL_STRING);
                    for obj in &mut objs {
                        let v = match &el.ty {
                            _ if is_str => Value::Str(c.string().map_err(|e| e.to_string())?),
                            Some(CppType::StdString) => {
                                Value::Str(c.string().map_err(|e| e.to_string())?)
                            }
                            Some(CppType::Stl { kind, args }) => {
                                self.read_elements_of(c, *kind, args, &el.what)?
                            }
                            _ => {
                                return Err(format!(
                                    "{what}: unsupported member-wise STL member {} ({})",
                                    el.what, el.e.type_name
                                ));
                            }
                        };
                        obj.members.push((el.name.clone(), v));
                    }
                    exact(c, member_end, &el.what, sv)?;
                    continue;
                }
                for obj in &mut objs {
                    let v = self.read_member(c, el, el.e.type_code, &counters)?;
                    obj.members.push((el.name.clone(), v));
                }
            }
            Value::Array(
                objs.into_iter()
                    .map(|o| Value::Object(Box::new(o)))
                    .collect(),
            )
        } else {
            self.read_elements_of(c, kind, args, what)?
        };
        exact(c, end, what, version & !STREAMED_MEMBER_WISE)?;
        Ok(val)
    }

    fn read_elements_of(
        &mut self,
        c: &mut Cursor,
        kind: i32,
        args: &[CppType],
        what: &str,
    ) -> DecodeResult<Value> {
        let n = read_count(c, what)?;
        if is_map(kind) {
            if n > c.remaining() / 2 {
                return Err(format!(
                    "{what}: {n} map pairs exceed remaining {} bytes",
                    c.remaining()
                ));
            }
            self.charge_n(c, n, OBJECT_BYTES + VALUE_BYTES + 2 * MEMBER_BYTES)?;
            let pair_cls = Name::from(value_class(kind, args).unwrap_or_default());
            let mut out = Vec::with_capacity(n);
            let k_ty = args
                .first()
                .ok_or_else(|| format!("{what}: missing map key type"))?;
            let v_ty = args
                .get(1)
                .ok_or_else(|| format!("{what}: missing map value type"))?;
            for _ in 0..n {
                let first = self.read_element(c, k_ty, what)?;
                let second = self.read_element(c, v_ty, what)?;
                out.push(Value::Object(Box::new(
                    Object::new(pair_cls.clone(), 0)
                        .with("first", first)
                        .with("second", second),
                )));
            }
            return Ok(Value::Array(out));
        }
        let elem_ty = args
            .first()
            .ok_or_else(|| format!("{what}: missing sequence element type"))?;
        match elem_ty {
            CppType::Basic(code) => self.read_basics(c, *code, n, what, ""),
            other => {
                if n > c.remaining() {
                    return Err(format!(
                        "{what}: {n} elements exceed remaining {} bytes",
                        c.remaining()
                    ));
                }
                self.charge_n(c, n, VALUE_BYTES)?;
                let mut out = Vec::with_capacity(n);
                for _ in 0..n {
                    out.push(self.read_element(c, other, what)?);
                }
                Ok(Value::Array(out))
            }
        }
    }

    fn read_element(&mut self, c: &mut Cursor, t: &CppType, what: &str) -> DecodeResult<Value> {
        match t {
            CppType::Basic(code) => self.read_basic(c, *code, what, ""),
            CppType::StdString | CppType::TString => {
                Ok(Value::Str(c.string().map_err(|e| e.to_string())?))
            }
            CppType::Pointer(_) => self.pointer(c),
            CppType::Class(cls) => {
                if !self.infos.has_info(cls)
                    && !is_builtin_streamer_class(cls)
                    && cls.contains("::")
                {
                    Ok(Value::Int(c.i32().map_err(|e| e.to_string())? as i64))
                } else {
                    Ok(Value::Object(Box::new(self.class(c, cls)?)))
                }
            }
            CppType::Stl { kind, args } => {
                self.enter(c)?;
                let res = self.read_elements_of(c, *kind, args, what);
                self.depth -= 1;
                res
            }
        }
    }

    fn read_stream_loop(
        &mut self,
        c: &mut Cursor,
        el: &Element,
        counters: &Counters,
    ) -> DecodeResult<Value> {
        let what = &el.what;
        let (version, end) = counted_version(c, what)?;
        let cname =
            el.e.counter
                .as_ref()
                .map(|k| k.name.as_str())
                .unwrap_or_default();
        let count_val = counters
            .iter()
            .rev()
            .find(|(k, _)| k == cname)
            .map(|(_, n)| *n)
            .ok_or_else(|| format!("{what}: missing counter {cname}"))?;
        let n = usize::try_from(count_val)
            .map_err(|_| format!("{what}: negative counter {count_val}"))?;
        if n > c.remaining() {
            return Err(format!(
                "{what}: {n} streamed objects exceed remaining {} bytes",
                c.remaining()
            ));
        }
        self.charge_n(c, n, VALUE_BYTES)?;
        let is_ptr = el.e.type_name.contains("**");
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            if is_ptr {
                out.push(self.pointer(c)?);
            } else {
                out.push(Value::Object(Box::new(self.class(c, &el.class)?)));
            }
        }
        exact(c, end, what, version)?;
        Ok(Value::Array(out))
    }

    // -------------------------------------------------------------------------
    // Hand-written ROOT & RooFit custom streamers
    // -------------------------------------------------------------------------

    fn read_tobject(&mut self, c: &mut Cursor) -> DecodeResult<Object> {
        let _ver = c.u16().map_err(|e| e.to_string())?;
        let uid = c.u32().map_err(|e| e.to_string())?;
        let bits = c.u32().map_err(|e| e.to_string())?;
        const IS_REFERENCED: u32 = 1 << 4;
        if bits & IS_REFERENCED != 0 {
            let _pid = c.u16().map_err(|e| e.to_string())?;
        }
        Ok(Object::new("TObject", 1)
            .with("fUniqueID", Value::UInt(uid as u64))
            .with("fBits", Value::UInt(bits as u64)))
    }

    fn read_tnamed(&mut self, c: &mut Cursor) -> DecodeResult<Object> {
        let (version, end) = counted_version(c, "TNamed")?;
        if version != 1 {
            return Err(format!("unsupported TNamed version {version}"));
        }
        let mut obj = Object::new("TNamed", 1);
        obj.bases.push(self.read_tobject(c)?);
        let name = c.string().map_err(|e| e.to_string())?;
        let title = c.string().map_err(|e| e.to_string())?;
        exact(c, end, "TNamed", version)?;
        Ok(obj
            .with("fName", Value::Str(name))
            .with("fTitle", Value::Str(title)))
    }

    fn read_tlist(&mut self, c: &mut Cursor, class: &str) -> DecodeResult<Object> {
        let (version, end) = counted_version(c, class)?;
        if !(1..=5).contains(&version) {
            return Err(format!("unsupported {class} version {version}"));
        }
        let mut obj = Object::new(class, version as i32);
        if version > 2 {
            obj.bases.push(self.read_tobject(c)?);
        }
        let name = if version > 1 {
            c.string().map_err(|e| e.to_string())?
        } else {
            String::new()
        };
        let n = read_count(c, class)?;
        if n > c.remaining() {
            return Err(format!(
                "{class}: {n} items exceed remaining {} bytes",
                c.remaining()
            ));
        }
        self.charge_n(c, n, 2 * VALUE_BYTES)?;
        let mut objects = Vec::with_capacity(n);
        let mut options = Vec::new();
        for _ in 0..n {
            objects.push(self.pointer(c)?);
            if version > 3 {
                let mut len = c.u8().map_err(|e| e.to_string())? as usize;
                if len == 255 && version > 4 {
                    len = c.u32().map_err(|e| e.to_string())? as usize;
                }
                let raw = c.bytes(len).map_err(|e| e.to_string())?;
                options.push(Value::Str(String::from_utf8_lossy(raw).into_owned()));
            }
        }
        exact(c, end, class, version)?;
        Ok(obj
            .with("fName", Value::Str(name))
            .with("objects", Value::Array(objects))
            .with("options", Value::Array(options)))
    }

    fn read_tobjarray(&mut self, c: &mut Cursor) -> DecodeResult<Object> {
        let (version, end) = counted_version(c, "TObjArray")?;
        if !(1..=3).contains(&version) {
            return Err(format!("unsupported TObjArray version {version}"));
        }
        let mut obj = Object::new("TObjArray", version as i32);
        if version > 2 {
            obj.bases.push(self.read_tobject(c)?);
        }
        let name = if version > 1 {
            c.string().map_err(|e| e.to_string())?
        } else {
            String::new()
        };
        let n = read_count(c, "TObjArray")?;
        let lower_bound = c.i32().map_err(|e| e.to_string())?;
        if n > c.remaining() {
            return Err(format!(
                "TObjArray: {n} items exceed remaining {} bytes",
                c.remaining()
            ));
        }
        self.charge_n(c, n, VALUE_BYTES)?;
        let mut objects = Vec::with_capacity(n);
        for _ in 0..n {
            objects.push(self.pointer(c)?);
        }
        exact(c, end, "TObjArray", version)?;
        Ok(obj
            .with("fName", Value::Str(name))
            .with("fLowerBound", Value::Int(lower_bound as i64))
            .with("objects", Value::Array(objects)))
    }

    fn read_trefarray(&mut self, c: &mut Cursor) -> DecodeResult<Object> {
        let (version, end) = counted_version(c, "TRefArray")?;
        if version != 1 {
            return Err(format!("unsupported TRefArray version {version}"));
        }
        let mut obj = Object::new("TRefArray", 1);
        obj.bases.push(self.read_tobject(c)?);
        let name = c.string().map_err(|e| e.to_string())?;
        let n = read_count(c, "TRefArray")?;
        let lower_bound = c.i32().map_err(|e| e.to_string())?;
        let pid = c.u16().map_err(|e| e.to_string())?;
        if n > c.remaining() / 4 {
            return Err(format!(
                "TRefArray: {n} uids exceed remaining {} bytes",
                c.remaining()
            ));
        }
        self.charge_n(c, n, VALUE_BYTES)?;
        let mut uids = Vec::with_capacity(n);
        for _ in 0..n {
            uids.push(Value::UInt(c.u32().map_err(|e| e.to_string())? as u64));
        }
        exact(c, end, "TRefArray", version)?;
        Ok(obj
            .with("fName", Value::Str(name))
            .with("fLowerBound", Value::Int(lower_bound as i64))
            .with("pid", Value::UInt(pid as u64))
            .with("uids", Value::Array(uids)))
    }

    fn read_tref(&mut self, c: &mut Cursor) -> DecodeResult<Object> {
        let mut obj = Object::new("TRef", 1);
        let base = self.read_tobject(c)?;
        const HAS_UUID: u64 = 1 << 7;
        let has_uuid = matches!(base.get("fBits"), Some(Value::UInt(bits)) if bits & HAS_UUID != 0);
        obj.bases.push(base);
        if has_uuid {
            let uuid = c.string().map_err(|e| e.to_string())?;
            Ok(obj.with("uuid", Value::Str(uuid)))
        } else {
            let pid = c.u16().map_err(|e| e.to_string())?;
            Ok(obj.with("pid", Value::UInt(pid as u64)))
        }
    }

    fn read_tarray(&mut self, c: &mut Cursor, class: &str) -> DecodeResult<Object> {
        let n = read_count(c, class)?;
        let width: usize = match class {
            "TArrayC" => 1,
            "TArrayS" => 2,
            "TArrayI" | "TArrayF" => 4,
            _ => 8,
        };
        if n.checked_mul(width).is_none_or(|b| b > c.remaining()) {
            return Err(format!(
                "{class}: {n} x {width} bytes exceed remaining {} bytes",
                c.remaining()
            ));
        }
        let array = match class {
            "TArrayD" => {
                self.charge_n(c, n, 8)?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(c.f64().map_err(|e| e.to_string())?);
                }
                Value::Doubles(v)
            }
            "TArrayF" => {
                self.charge_n(c, n, 8)?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(c.f32().map_err(|e| e.to_string())? as f64);
                }
                Value::Doubles(v)
            }
            "TArrayC" => {
                self.charge_n(c, n, VALUE_BYTES)?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(Value::Int(c.u8().map_err(|e| e.to_string())? as i8 as i64));
                }
                Value::Array(v)
            }
            "TArrayS" => {
                self.charge_n(c, n, VALUE_BYTES)?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(Value::Int(c.i16().map_err(|e| e.to_string())? as i64));
                }
                Value::Array(v)
            }
            "TArrayI" => {
                self.charge_n(c, n, VALUE_BYTES)?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(Value::Int(c.i32().map_err(|e| e.to_string())? as i64));
                }
                Value::Array(v)
            }
            _ => {
                self.charge_n(c, n, VALUE_BYTES)?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(Value::Int(c.i64().map_err(|e| e.to_string())?));
                }
                Value::Array(v)
            }
        };
        Ok(Object::new(class, 1)
            .with("fN", Value::Int(n as i64))
            .with("fArray", array))
    }

    fn read_matrix_sym_f64(&mut self, c: &mut Cursor) -> DecodeResult<Object> {
        let base = self.read_class_buffer(c, "TMatrixTBase<double>")?;
        let get_dim = |name: &str| base.get_i64(name).and_then(|v| usize::try_from(v).ok());
        let (Some(rows), Some(cols)) = (get_dim("fNrows"), get_dim("fNcols")) else {
            return Err("TMatrixTSym<double> missing fNrows/fNcols".into());
        };
        if rows != cols || get_dim("fNelems") != rows.checked_mul(cols) {
            return Err(format!(
                "TMatrixTSym<double> invalid dimensions {rows}x{cols}"
            ));
        }
        let tri = rows
            .checked_mul(rows.saturating_add(1))
            .map(|x| x / 2)
            .ok_or_else(|| "TMatrixTSym<double> dimension overflow".to_string())?;
        if tri > c.remaining() / 8 {
            return Err(format!(
                "TMatrixTSym<double> triangle ({tri} doubles) exceeds remaining {} bytes",
                c.remaining()
            ));
        }
        let total = rows
            .checked_mul(cols)
            .ok_or_else(|| "TMatrixTSym<double> element overflow".to_string())?;
        self.charge_n(c, total, 8)?;
        let mut elements = vec![0.0; total];
        for i in 0..rows {
            for j in i..cols {
                let v = c.f64().map_err(|e| e.to_string())?;
                elements[i * cols + j] = v;
                elements[j * cols + i] = v;
            }
        }
        let mut obj = Object::new("TMatrixTSym<double>", base.version);
        obj.bases.push(base);
        Ok(obj.with("fElements", Value::Doubles(elements)))
    }

    fn read_roo_real_var(&mut self, c: &mut Cursor) -> DecodeResult<Object> {
        let (version, end) = counted_version(c, "RooRealVar")?;
        if !(1..=10).contains(&version) {
            return Err(format!("unsupported RooRealVar version {version}"));
        }
        let mut obj = Object::new("RooRealVar", version as i32);
        obj.bases.push(self.class(c, "RooAbsRealLValue")?);
        if version == 1 {
            obj.members.push((
                "fitMin".into(),
                Value::Float(c.f64().map_err(|e| e.to_string())?),
            ));
            obj.members.push((
                "fitMax".into(),
                Value::Float(c.f64().map_err(|e| e.to_string())?),
            ));
            obj.members.push((
                "fitBins".into(),
                Value::Int(c.i32().map_err(|e| e.to_string())? as i64),
            ));
        }
        for field in ["_error", "_asymErrLo", "_asymErrHi"] {
            obj.members.push((
                field.into(),
                Value::Float(c.f64().map_err(|e| e.to_string())?),
            ));
        }
        if version >= 2 {
            let binning = self.pointer(c)?;
            obj.members.push(("_binning".into(), binning));
        }
        if version == 3 {
            let shared = self.pointer(c)?;
            obj.members.push(("_sharedProp".into(), shared));
        } else if version >= 4 {
            let shared = self.class(c, "RooRealVarSharedProperties")?;
            obj.members
                .push(("_sharedProp".into(), Value::Object(Box::new(shared))));
        }
        exact(c, end, "RooRealVar", version)?;
        Ok(obj)
    }

    fn read_roo_linked_list(&mut self, c: &mut Cursor) -> DecodeResult<Object> {
        let header = c.version().map_err(|e| e.to_string())?;
        let version = header.version;
        if !(1..=3).contains(&version) {
            return Err(format!("unsupported RooLinkedList version {version}"));
        }
        let mut obj = Object::new("RooLinkedList", version as i32);
        obj.bases.push(self.read_tobject(c)?);
        let n = read_count(c, "RooLinkedList")?;
        if n > c.remaining() / 4 {
            return Err(format!(
                "RooLinkedList: {n} pointers exceed remaining {} bytes",
                c.remaining()
            ));
        }
        self.charge_n(c, n, VALUE_BYTES)?;
        let mut objects = Vec::with_capacity(n);
        for _ in 0..n {
            objects.push(self.pointer(c)?);
        }
        obj.members.push(("objects".into(), Value::Array(objects)));
        if version > 1 {
            let name = c.string().map_err(|e| e.to_string())?;
            obj.members.push(("_name".into(), Value::Str(name)));
        }
        if let Some(end) = header.end {
            exact(c, end, "RooLinkedList", version)?;
        }
        Ok(obj)
    }

    fn read_roo_ref_array(&mut self, c: &mut Cursor) -> DecodeResult<Object> {
        let (version, end) = counted_version(c, "RooRefArray")?;
        if version != 1 {
            return Err(format!("unsupported RooRefArray version {version}"));
        }
        let mut obj = Object::new("RooRefArray", 1);
        obj.bases.push(self.read_trefarray(c)?);
        exact(c, end, "RooRefArray", version)?;
        Ok(obj)
    }

    fn read_roo_category(&mut self, c: &mut Cursor) -> DecodeResult<Object> {
        let (version, checksum, end) = self.read_version(c, "RooCategory")?;
        match version {
            1 | 2 => {
                let mut obj = Object::new("RooCategory", version);
                obj.bases.push(self.class(c, "RooAbsCategoryLValue")?);
                let shared = if version == 1 {
                    self.pointer(c)?
                } else {
                    Value::Object(Box::new(self.class(c, "RooCategorySharedProperties")?))
                };
                obj.members.push(("_sharedProp".into(), shared));
                exact(c, end, "RooCategory", version as u16)?;
                Ok(obj)
            }
            3 => self.read_members(c, "RooCategory", version, checksum, end),
            _ => Err(format!("unsupported RooCategory version {version}")),
        }
    }

    fn read_code_repo(&mut self, c: &mut Cursor) -> DecodeResult<Object> {
        let class = "RooWorkspace::CodeRepo";
        let (version, end) = counted_version(c, class)?;
        if !(1..=2).contains(&version) {
            return Err(format!("unsupported {class} version {version}"));
        }
        let mut obj = Object::new(class, version as i32);
        let sections: &[(&str, usize)] = if version == 2 {
            &[("classes", 3), ("relations", 2), ("headers", 2)]
        } else {
            &[("classes", 3), ("relations", 2)]
        };
        for &(sec_name, extra_strings) in sections {
            let n = read_count(c, class)?;
            if n > c.remaining() {
                return Err(format!(
                    "{class}: {n} {sec_name} exceed remaining {} bytes",
                    c.remaining()
                ));
            }
            self.charge_n(c, n, VALUE_BYTES)?;
            let mut names = Vec::with_capacity(n);
            for _ in 0..n {
                names.push(Value::Str(c.string().map_err(|e| e.to_string())?));
                for _ in 0..extra_strings {
                    let _ = c.string().map_err(|e| e.to_string())?;
                }
            }
            obj.members.push((sec_name.into(), Value::Array(names)));
        }
        exact(c, end, class, version)?;
        Ok(obj)
    }

    fn read_roo_abs_binning(&mut self, c: &mut Cursor) -> DecodeResult<Object> {
        let (version, end) = counted_version(c, "RooAbsBinning")?;
        if !(1..=2).contains(&version) {
            return Err(format!("unsupported RooAbsBinning version {version}"));
        }
        let mut obj = Object::new("RooAbsBinning", version as i32);
        obj.bases.push(if version == 1 {
            self.read_tobject(c)?
        } else {
            self.read_tnamed(c)?
        });
        obj.bases.push(self.class(c, "RooPrintable")?);
        exact(c, end, "RooAbsBinning", version)?;
        Ok(obj)
    }

    fn read_roo_binning(&mut self, c: &mut Cursor) -> DecodeResult<Object> {
        let (version, checksum, end) = self.read_version(c, "RooBinning")?;
        if version != 1 {
            return self.read_members(c, "RooBinning", version, checksum, end);
        }
        let mut obj = Object::new("RooBinning", 1);
        obj.bases.push(self.class(c, "RooAbsBinning")?);
        obj.members.push((
            "_xlo".into(),
            Value::Float(c.f64().map_err(|e| e.to_string())?),
        ));
        obj.members.push((
            "_xhi".into(),
            Value::Float(c.f64().map_err(|e| e.to_string())?),
        ));
        obj.members.push((
            "_ownBoundLo".into(),
            Value::Bool(c.u8().map_err(|e| e.to_string())? != 0),
        ));
        obj.members.push((
            "_ownBoundHi".into(),
            Value::Bool(c.u8().map_err(|e| e.to_string())? != 0),
        ));
        obj.members.push((
            "_nbins".into(),
            Value::Int(c.i32().map_err(|e| e.to_string())? as i64),
        ));
        let bounds = self.class(c, "TList")?;
        obj.members
            .push(("_boundaries".into(), Value::Object(Box::new(bounds))));
        exact(c, end, "RooBinning", 1)?;
        Ok(obj)
    }

    fn read_mapped_cat_entry(&mut self, c: &mut Cursor) -> DecodeResult<Object> {
        let class = "RooMappedCategory::Entry";
        let (version, end) = counted_version(c, class)?;
        if version != 1 {
            return Err(format!("unsupported {class} version {version}"));
        }
        let mut obj = Object::new(class, 1);
        obj.members.push((
            "_expr".into(),
            Value::Str(c.string().map_err(|e| e.to_string())?),
        ));
        obj.members.push((
            "_cat".into(),
            Value::Object(Box::new(self.class(c, "RooCatType")?)),
        ));
        exact(c, end, class, version)?;
        Ok(obj)
    }

    fn read_tbasket(&mut self, c: &mut Cursor) -> DecodeResult<Object> {
        let _nbytes = c.i32().map_err(|e| e.to_string())?;
        let key_version = c.i16().map_err(|e| e.to_string())?;
        let _objlen = c.i32().map_err(|e| e.to_string())?;
        let _datime = c.u32().map_err(|e| e.to_string())?;
        let keylen = c.i16().map_err(|e| e.to_string())?;
        let _cycle = c.i16().map_err(|e| e.to_string())?;
        c.skip(if key_version > 1000 { 16 } else { 8 })
            .map_err(|e| e.to_string())?;
        for _ in 0..3 {
            let _ = c.string().map_err(|e| e.to_string())?;
        }
        let version = c.u16().map_err(|e| e.to_string())?;
        let _buffer_size = c.i32().map_err(|e| e.to_string())?;
        if c.i32().map_err(|e| e.to_string())? < 0 {
            let _ = c.u8().map_err(|e| e.to_string())?;
        }
        let nev_buf = c.i32().map_err(|e| e.to_string())?;
        let last = c.i32().map_err(|e| e.to_string())?;
        let mut flag = c.u8().map_err(|e| e.to_string())? as i8 as i32;
        let generate_offsets = flag >= 80;
        if generate_offsets {
            flag -= 80;
        }
        let skip_i32_arr = |c: &mut Cursor| -> DecodeResult<()> {
            let n = read_count(c, "TBasket offsets")?;
            let bytes = n
                .checked_mul(4)
                .ok_or_else(|| "TBasket offset array overflow".to_string())?;
            c.skip(bytes).map_err(|e| e.to_string())
        };
        if !generate_offsets && flag != 0 && flag % 10 != 2 {
            if nev_buf != 0 {
                skip_i32_arr(c)?;
            }
            if flag > 40 {
                skip_i32_arr(c)?;
            }
        }
        let mut payload = Vec::new();
        if flag == 1 || flag > 10 {
            let n = if version > 1 {
                usize::try_from(last).map_err(|_| format!("TBasket negative fLast {last}"))?
            } else {
                read_count(c, "TBasket buffer")?
            };
            let raw = c.bytes(n).map_err(|e| e.to_string())?;
            let start = usize::try_from(keylen).unwrap_or(0).min(raw.len());
            let slice = &raw[start..];
            self.charge(c, slice.len())?;
            payload = slice.to_vec();
        }
        Ok(Object::new("TBasket", version as i32)
            .with("fKeylen", Value::Int(keylen as i64))
            .with("fNevBuf", Value::Int(nev_buf as i64))
            .with("fLast", Value::Int(last as i64))
            .with("fBuffer", Value::Bytes(payload)))
    }
}

fn counted_version(c: &mut Cursor, what: &str) -> DecodeResult<(u16, usize)> {
    let header = c.version().map_err(|e| e.to_string())?;
    let end = header
        .end
        .ok_or_else(|| format!("{what}: missing byte count in version header"))?;
    Ok((header.version, end))
}

fn exact(c: &mut Cursor, end: usize, what: &str, version: u16) -> DecodeResult<()> {
    if c.pos() < end {
        return Err(format!(
            "{what} version {version}: {} unread bytes before byte-count end",
            end - c.pos()
        ));
    }
    if c.pos() > end {
        return Err(format!(
            "{what} version {version}: ran {} bytes past byte-count end",
            c.pos() - end
        ));
    }
    Ok(())
}

fn read_count(c: &mut Cursor, what: &str) -> DecodeResult<usize> {
    let n = c.i32().map_err(|e| e.to_string())?;
    usize::try_from(n).map_err(|_| format!("{what}: negative count {n}"))
}

fn is_fixed_array(t: i32) -> bool {
    types::OFFSET_L < t && t < types::OFFSET_P
}

fn is_scalar_basic_type(code: i32) -> bool {
    use types::*;
    matches!(
        code,
        CHAR | SHORT
            | INT
            | LONG
            | FLOAT
            | DOUBLE
            | DOUBLE32
            | UCHAR
            | USHORT
            | UINT
            | ULONG
            | LONG64
            | ULONG64
            | BOOL
            | FLOAT16
    )
}

fn is_builtin_streamer_class(class: &str) -> bool {
    matches!(
        class,
        "TObject"
            | "TNamed"
            | "TString"
            | "TList"
            | "THashList"
            | "TObjArray"
            | "TRefArray"
            | "TRef"
            | "TArrayC"
            | "TArrayS"
            | "TArrayI"
            | "TArrayL"
            | "TArrayL64"
            | "TArrayF"
            | "TArrayD"
            | "TMatrixTSym<double>"
            | "RooRealVar"
            | "RooLinkedList"
            | "RooRefArray"
            | "RooCategory"
            | "RooWorkspace::CodeRepo"
            | "RooAbsBinning"
            | "RooBinning"
            | "RooMappedCategory::Entry"
            | "TBasket"
    )
}

fn collect_counters(base: &Object, counters: &mut Counters) {
    for b in &base.bases {
        collect_counters(b, counters);
    }
    for (name, val) in &base.members {
        if let Value::Int(n) = val {
            counters.push((name.clone(), *n));
        }
    }
}

/// Hard per-record allocation ceiling enforced before `hep_root` allocates any ROOT header,
/// Default per-key / per-read allocation cap (256 MiB) for a `TFile` header block,
/// directory key list, `TStreamerInfo` block, `TKey` payload, or `TTree` basket buffer (`EXT-35`, `WS-15`).
/// Override at runtime with `HEP_COMBINE_MAX_ROOT_ALLOC_BYTES` (clamped to [`ROOT_MAX_OBJECT_BYTES`]).
pub const MAX_ROOT_HEADER_ALLOC_BYTES: u64 = 256 * 1024 * 1024;

/// ROOT's own hard 1 GiB (`TBufferFile` / `TKey`) single-object serialization limit (`WS-15`).
/// Byte counts above this threshold cannot originate from any valid ROOT file and are treated as
/// header corruption rather than an allocation-cap rejection.
pub const ROOT_MAX_OBJECT_BYTES: u64 = 1024 * 1024 * 1024;

/// Active configurable per-key/per-read allocation cap (`WS-15`).
/// Reads `HEP_COMBINE_MAX_ROOT_ALLOC_BYTES` if set to a valid positive integer, clamped to
/// `[1 MiB, ROOT_MAX_OBJECT_BYTES]`; otherwise returns [`MAX_ROOT_HEADER_ALLOC_BYTES`].
pub fn root_header_alloc_cap_bytes() -> u64 {
    std::env::var("HEP_COMBINE_MAX_ROOT_ALLOC_BYTES")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&v| v >= 1024 * 1024)
        .map_or(MAX_ROOT_HEADER_ALLOC_BYTES, |v| {
            v.min(ROOT_MAX_OBJECT_BYTES)
        })
}

/// Bounded `hep_root::source::ByteSource` wrapper around [`hep_root::source::LocalFile`] that
/// validates every file header, directory, key list, and coalesced read range against the real
/// file length and [`root_header_alloc_cap_bytes`] BEFORE any buffer is allocated
/// (`EXT-35`, `WS-15`; acts as configurable defense-in-depth alongside `hep-root 0.8`'s built-in
/// hostile-input bounds).
pub(crate) struct BoundedFile {
    inner: hep_root::source::LocalFile,
    alloc_cap: u64,
}

impl BoundedFile {
    /// Validate the ROOT binary header/directory/key-list byte counts and open `path`.
    pub fn open(path: &std::path::Path) -> Result<Self, String> {
        let alloc_cap = root_header_alloc_cap_bytes();
        validate_root_file_header_with_cap(path, alloc_cap)?;
        let inner = hep_root::source::LocalFile::open(path)
            .map_err(|e| format!("failed to open ROOT file {}: {e}", path.display()))?;
        Ok(Self { inner, alloc_cap })
    }
}

impl hep_root::source::ByteSource for BoundedFile {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> hep_root::error::Result<()> {
        let len = buf.len() as u64;
        let end = offset.checked_add(len).ok_or_else(|| {
            hep_root::error::Error::format(
                offset,
                "corrupted ROOT header: read offset + length overflow",
            )
        })?;
        if end > self.inner.len() {
            return Err(hep_root::error::Error::format(
                offset,
                format!(
                    "corrupted ROOT header: read [{offset}..{end}) exceeds file size ({} bytes)",
                    self.inner.len()
                ),
            ));
        }
        if len > self.alloc_cap {
            return Err(hep_root::error::Error::format(
                offset,
                format!(
                    "ROOT allocation cap exceeded: read request of {len} bytes exceeds configured {}-byte limit (set HEP_COMBINE_MAX_ROOT_ALLOC_BYTES to increase)",
                    self.alloc_cap
                ),
            ));
        }
        self.inner.read_at(offset, buf)
    }

    fn describe(&self) -> String {
        self.inner.describe()
    }

    fn read_ranges(&self, ranges: &[(u64, usize)]) -> hep_root::error::Result<Vec<Vec<u8>>> {
        let file_len = self.inner.len();
        let mut total_bytes = 0u64;
        for &(offset, len) in ranges {
            let len_u64 = len as u64;
            let end = offset.checked_add(len_u64).ok_or_else(|| {
                hep_root::error::Error::format(
                    offset,
                    "corrupted ROOT header: range offset + length overflow",
                )
            })?;
            if end > file_len {
                return Err(hep_root::error::Error::format(
                    offset,
                    format!(
                        "corrupted ROOT header: range [{offset}..{end}) exceeds file size ({file_len} bytes)"
                    ),
                ));
            }
            if len_u64 > self.alloc_cap {
                return Err(hep_root::error::Error::format(
                    offset,
                    format!(
                        "ROOT allocation cap exceeded: range read of {len_u64} bytes exceeds configured {}-byte limit (set HEP_COMBINE_MAX_ROOT_ALLOC_BYTES to increase)",
                        self.alloc_cap
                    ),
                ));
            }
            total_bytes = total_bytes.saturating_add(len_u64);
            if total_bytes > self.alloc_cap {
                return Err(hep_root::error::Error::format(
                    offset,
                    format!(
                        "ROOT allocation cap exceeded: cumulative range read ({total_bytes} bytes) exceeds configured {}-byte limit (set HEP_COMBINE_MAX_ROOT_ALLOC_BYTES to increase)",
                        self.alloc_cap
                    ),
                ));
            }
        }
        let mut out = Vec::with_capacity(ranges.len());
        for &(offset, len) in ranges {
            let mut buf = vec![0u8; len];
            self.inner.read_at(offset, &mut buf)?;
            out.push(buf);
        }
        Ok(out)
    }
}

/// Pure-Rust pre-open ROOT binary header validator (`EXT-35`, `WS-15`).
///
/// Parses the ROOT file header (`magic == b"root"`, `fVersion`, `fBEGIN`, `fEND`, `fSeekInfo`,
/// `fNbytesInfo`), the top `TDirectory` header at `fBEGIN + fNbytesName` (`fNbytesKeys`,
/// `fSeekKeys`), the `TStreamerInfo` key header at `fSeekInfo`, and every key in the top-level
/// (and uncompressed subdirectory) key lists before `hep_root::RootFile::open` is called.
/// Distinguishes genuine header corruption (negative counts, spans exceeding file size, or
/// objects exceeding ROOT's 1 GiB `TBuffer` limit) from exceeding the configurable allocation cap
/// (`HEP_COMBINE_MAX_ROOT_ALLOC_BYTES`, default 256 MiB).
pub fn validate_root_file_header(path: &std::path::Path) -> Result<(), String> {
    validate_root_file_header_with_cap(path, root_header_alloc_cap_bytes())
}

/// Validate a ROOT binary file header against an explicit per-key/per-read allocation cap `alloc_cap`.
pub fn validate_root_file_header_with_cap(
    path: &std::path::Path,
    alloc_cap: u64,
) -> Result<(), String> {
    use std::collections::HashSet;
    use std::io::{Read, Seek, SeekFrom};

    let mut file = std::fs::File::open(path)
        .map_err(|e| format!("failed to open ROOT file {}: {e}", path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("failed to stat ROOT file {}: {e}", path.display()))?
        .len();

    if file_len < 64 {
        return Err(format!(
            "corrupted ROOT header: file {} is only {file_len} bytes (< 64-byte ROOT header minimum)",
            path.display()
        ));
    }

    let read_exact_at = |f: &mut std::fs::File,
                         offset: u64,
                         len: usize|
     -> Result<Vec<u8>, String> {
        let len_u64 = len as u64;
        let end = offset.checked_add(len_u64).ok_or_else(|| {
            format!("corrupted ROOT header: offset {offset} + len {len_u64} overflows u64")
        })?;
        if end > file_len {
            return Err(format!(
                    "corrupted ROOT header: span [{offset}..{end}) exceeds file size ({file_len} bytes)"
                ));
        }
        if len_u64 > alloc_cap {
            return Err(format!(
                    "ROOT allocation cap exceeded: refusing to read {len_u64} bytes (> configured {alloc_cap}-byte limit; set HEP_COMBINE_MAX_ROOT_ALLOC_BYTES to increase)"
                ));
        }
        f.seek(SeekFrom::Start(offset))
            .map_err(|e| format!("corrupted ROOT header: seek to {offset} failed: {e}"))?;
        let mut buf = vec![0u8; len];
        f.read_exact(&mut buf).map_err(|e| {
            format!("corrupted ROOT header: failed to read {len} bytes at {offset}: {e}")
        })?;
        Ok(buf)
    };

    let read_u8 = |b: &[u8], pos: &mut usize, what: &str| -> Result<u8, String> {
        let v = *b
            .get(*pos)
            .ok_or_else(|| format!("corrupted ROOT header: truncated while reading {what}"))?;
        *pos += 1;
        Ok(v)
    };
    let read_u16 = |b: &[u8], pos: &mut usize, what: &str| -> Result<u16, String> {
        let s = b
            .get(*pos..*pos + 2)
            .ok_or_else(|| format!("corrupted ROOT header: truncated while reading {what}"))?;
        *pos += 2;
        Ok(u16::from_be_bytes([s[0], s[1]]))
    };
    let read_u32 = |b: &[u8], pos: &mut usize, what: &str| -> Result<u32, String> {
        let s = b
            .get(*pos..*pos + 4)
            .ok_or_else(|| format!("corrupted ROOT header: truncated while reading {what}"))?;
        *pos += 4;
        Ok(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
    };
    let read_i32 = |b: &[u8], pos: &mut usize, what: &str| -> Result<i32, String> {
        Ok(read_u32(b, pos, what)? as i32)
    };
    let read_i64 = |b: &[u8], pos: &mut usize, what: &str| -> Result<i64, String> {
        let s = b
            .get(*pos..*pos + 8)
            .ok_or_else(|| format!("corrupted ROOT header: truncated while reading {what}"))?;
        *pos += 8;
        Ok(i64::from_be_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    };
    let read_tstring = |b: &[u8], pos: &mut usize, what: &str| -> Result<String, String> {
        let tag = read_u8(b, pos, what)? as usize;
        let len = if tag == 255 {
            let n = read_i32(b, pos, what)?;
            if n < 0 || (n as usize) > LONGEST_TYPE_NAME {
                return Err(format!(
                    "corrupted ROOT header: invalid string length {n} for {what}"
                ));
            }
            n as usize
        } else {
            tag
        };
        let bytes = b
            .get(*pos..*pos + len)
            .ok_or_else(|| format!("corrupted ROOT header: truncated string {what}"))?;
        *pos += len;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    };

    let check_byte_count = |raw_u32: u32,
                            field: &str,
                            check_vs_file: bool|
     -> Result<u64, String> {
        let signed = raw_u32 as i32;
        if signed < 0 {
            return Err(format!(
                "corrupted ROOT header: {field} is negative ({signed}, raw u32 {raw_u32})"
            ));
        }
        let n = raw_u32 as u64;
        if check_vs_file && n > file_len {
            return Err(format!(
                "corrupted ROOT header: {field} ({n} bytes) exceeds file size ({file_len} bytes)"
            ));
        }
        if n > ROOT_MAX_OBJECT_BYTES {
            return Err(format!(
                "corrupted ROOT header: {field} ({n} bytes) exceeds ROOT 1 GiB single-object limit ({ROOT_MAX_OBJECT_BYTES})"
            ));
        }
        if n > alloc_cap {
            return Err(format!(
                "ROOT allocation cap exceeded: {field} ({n} bytes) exceeds configured {alloc_cap}-byte limit (set HEP_COMBINE_MAX_ROOT_ALLOC_BYTES to increase)"
            ));
        }
        Ok(n)
    };

    let check_nonneg_offset = |val: i64, field: &str| -> Result<u64, String> {
        if val < 0 {
            return Err(format!(
                "corrupted ROOT header: {field} is negative ({val})"
            ));
        }
        let u = val as u64;
        if u > file_len {
            return Err(format!(
                "corrupted ROOT header: {field} ({u}) exceeds file size ({file_len} bytes)"
            ));
        }
        Ok(u)
    };

    let check_span = |offset: u64,
                      len: u64,
                      off_name: &str,
                      len_name: &str|
     -> Result<(), String> {
        let end = offset.checked_add(len).ok_or_else(|| {
            format!(
                "corrupted ROOT header: {off_name} ({offset}) + {len_name} ({len}) overflows u64"
            )
        })?;
        if end > file_len {
            return Err(format!(
                "corrupted ROOT header: {off_name} ({offset}) + {len_name} ({len}) = {end} exceeds file size ({file_len} bytes)"
            ));
        }
        Ok(())
    };

    struct RawKey {
        nbytes: u64,
        obj_len: u64,
        key_len: u16,
        seek_key: u64,
        class_name: String,
    }

    let parse_raw_key = |b: &[u8], pos: &mut usize, ctx: &str| -> Result<RawKey, String> {
        let raw_nbytes = read_u32(b, pos, &format!("{ctx}.fNbytes"))?;
        let nbytes = check_byte_count(raw_nbytes, &format!("{ctx}.fNbytes"), true)?;
        let version = read_u16(b, pos, &format!("{ctx}.fVersion"))?;
        let raw_obj_len = read_u32(b, pos, &format!("{ctx}.fObjlen"))?;
        let obj_len = check_byte_count(raw_obj_len, &format!("{ctx}.fObjlen"), false)?;
        let _datime = read_u32(b, pos, &format!("{ctx}.fDatime"))?;
        let key_len = read_u16(b, pos, &format!("{ctx}.fKeylen"))?;
        let _cycle = read_u16(b, pos, &format!("{ctx}.fCycle"))?;
        let (seek_key_i64, seek_pdir_i64) = if version > 1000 {
            (
                read_i64(b, pos, &format!("{ctx}.fSeekKey"))?,
                read_i64(b, pos, &format!("{ctx}.fSeekPdir"))?,
            )
        } else {
            (
                read_i32(b, pos, &format!("{ctx}.fSeekKey"))? as i64,
                read_i32(b, pos, &format!("{ctx}.fSeekPdir"))? as i64,
            )
        };
        let seek_key = check_nonneg_offset(seek_key_i64, &format!("{ctx}.fSeekKey"))?;
        let _seek_pdir = check_nonneg_offset(seek_pdir_i64, &format!("{ctx}.fSeekPdir"))?;
        let class_name = read_tstring(b, pos, &format!("{ctx}.fClassName"))?;
        let _name = read_tstring(b, pos, &format!("{ctx}.fName"))?;
        let _title = read_tstring(b, pos, &format!("{ctx}.fTitle"))?;
        if nbytes > 0 && (key_len as u64) > nbytes {
            return Err(format!(
                "corrupted ROOT header: {ctx}.fKeylen ({key_len}) exceeds fNbytes ({nbytes})"
            ));
        }
        Ok(RawKey {
            nbytes,
            obj_len,
            key_len,
            seek_key,
            class_name,
        })
    };

    // 1. Parse and validate the TFile header.
    let first_len = file_len.min(2048) as usize;
    let head = read_exact_at(&mut file, 0, first_len)?;
    if &head[0..4] != b"root" {
        return Err(format!(
            "corrupted ROOT header: {} is not a ROOT file (missing 'root' magic)",
            path.display()
        ));
    }
    let mut pos = 4usize;
    let version_i32 = read_i32(&head, &mut pos, "fVersion")?;
    if version_i32 <= 0 {
        return Err(format!(
            "corrupted ROOT header: invalid fVersion ({version_i32})"
        ));
    }
    let large = (version_i32 as u32) >= 1_000_000;
    let begin_i32 = read_i32(&head, &mut pos, "fBEGIN")?;
    if begin_i32 < 32 {
        return Err(format!(
            "corrupted ROOT header: invalid fBEGIN ({begin_i32})"
        ));
    }
    let begin = check_nonneg_offset(begin_i32 as i64, "fBEGIN")?;
    let (end_raw, seek_free_raw) = if large {
        (
            read_i64(&head, &mut pos, "fEND")?,
            read_i64(&head, &mut pos, "fSeekFree")?,
        )
    } else {
        (
            read_i32(&head, &mut pos, "fEND")? as i64,
            read_i32(&head, &mut pos, "fSeekFree")? as i64,
        )
    };
    let end = check_nonneg_offset(end_raw, "fEND")?;
    if end < begin {
        return Err(format!(
            "corrupted ROOT header: fEND ({end}) < fBEGIN ({begin})"
        ));
    }
    let seek_free = check_nonneg_offset(seek_free_raw, "fSeekFree")?;
    let nbytes_free = check_byte_count(
        read_u32(&head, &mut pos, "fNbytesFree")?,
        "fNbytesFree",
        true,
    )?;
    if nbytes_free > 0 && seek_free > 0 {
        check_span(seek_free, nbytes_free, "fSeekFree", "fNbytesFree")?;
    }
    let nfree = read_i32(&head, &mut pos, "fNfree")?;
    if nfree < 0 {
        return Err(format!("corrupted ROOT header: negative fNfree ({nfree})"));
    }
    let nbytes_name = check_byte_count(
        read_u32(&head, &mut pos, "fNbytesName")?,
        "fNbytesName",
        true,
    )?;
    check_span(begin, nbytes_name, "fBEGIN", "fNbytesName")?;
    let _units = read_u8(&head, &mut pos, "fUnits")?;
    let compress = read_i32(&head, &mut pos, "fCompress")?;
    if compress < 0 {
        return Err(format!(
            "corrupted ROOT header: negative fCompress ({compress})"
        ));
    }
    let seek_info_raw = if large {
        read_i64(&head, &mut pos, "fSeekInfo")?
    } else {
        read_i32(&head, &mut pos, "fSeekInfo")? as i64
    };
    let seek_info = check_nonneg_offset(seek_info_raw, "fSeekInfo")?;
    let nbytes_info = check_byte_count(
        read_u32(&head, &mut pos, "fNbytesInfo")?,
        "fNbytesInfo",
        true,
    )?;
    if nbytes_info > 0 {
        if seek_info == 0 {
            return Err(format!(
                "corrupted ROOT header: fNbytesInfo ({nbytes_info}) > 0 with fSeekInfo == 0"
            ));
        }
        check_span(seek_info, nbytes_info, "fSeekInfo", "fNbytesInfo")?;
        // Peek the TStreamerInfo TKey header at fSeekInfo to guard decompression obj_len too.
        let peek_len = (nbytes_info as usize).min(256);
        let info_head = read_exact_at(&mut file, seek_info, peek_len)?;
        let mut ipos = 0usize;
        let info_key = parse_raw_key(&info_head, &mut ipos, "TStreamerInfo")?;
        if info_key.nbytes > 0 {
            check_span(
                seek_info,
                info_key.nbytes,
                "fSeekInfo",
                "TStreamerInfo.fNbytes",
            )?;
        }
    }

    // 2. Parse and validate the top TDirectory header at fBEGIN + fNbytesName, then recursively
    //    check its key list and any uncompressed subdirectory key lists (depth <= 8).
    let dir_start = begin
        .checked_add(nbytes_name)
        .ok_or_else(|| "corrupted ROOT header: fBEGIN + fNbytesName overflow".to_string())?;
    let mut visited_dirs: HashSet<u64> = HashSet::new();
    let mut pending_dirs: Vec<(u64, usize)> = vec![(dir_start, 0)];

    while let Some((d_off, depth)) = pending_dirs.pop() {
        if depth > 8 || !visited_dirs.insert(d_off) {
            continue;
        }
        if d_off >= file_len {
            return Err(format!(
                "corrupted ROOT header: TDirectory offset ({d_off}) exceeds file size ({file_len} bytes)"
            ));
        }
        let d_len = (file_len - d_off).min(64) as usize;
        if d_len < 22 {
            return Err(format!(
                "corrupted ROOT header: truncated TDirectory at {d_off} ({d_len} bytes left)"
            ));
        }
        let dir_bytes = read_exact_at(&mut file, d_off, d_len)?;
        let mut dpos = 0usize;
        let dir_ver = read_u16(&dir_bytes, &mut dpos, "TDirectory.fVersion")?;
        let _dc = read_u32(&dir_bytes, &mut dpos, "TDirectory.fDatimeC")?;
        let _dm = read_u32(&dir_bytes, &mut dpos, "TDirectory.fDatimeM")?;
        let nbytes_keys = check_byte_count(
            read_u32(&dir_bytes, &mut dpos, "TDirectory.fNbytesKeys")?,
            "fNbytesKeys",
            true,
        )?;
        let _dir_nbytes_name = check_byte_count(
            read_u32(&dir_bytes, &mut dpos, "TDirectory.fNbytesName")?,
            "TDirectory.fNbytesName",
            true,
        )?;
        let (seek_dir_raw, seek_parent_raw, seek_keys_raw) = if dir_ver > 1000 {
            (
                read_i64(&dir_bytes, &mut dpos, "TDirectory.fSeekDir")?,
                read_i64(&dir_bytes, &mut dpos, "TDirectory.fSeekParent")?,
                read_i64(&dir_bytes, &mut dpos, "TDirectory.fSeekKeys")?,
            )
        } else {
            (
                read_i32(&dir_bytes, &mut dpos, "TDirectory.fSeekDir")? as i64,
                read_i32(&dir_bytes, &mut dpos, "TDirectory.fSeekParent")? as i64,
                read_i32(&dir_bytes, &mut dpos, "TDirectory.fSeekKeys")? as i64,
            )
        };
        let _seek_dir = check_nonneg_offset(seek_dir_raw, "fSeekDir")?;
        let _seek_parent = check_nonneg_offset(seek_parent_raw, "fSeekParent")?;
        let seek_keys = check_nonneg_offset(seek_keys_raw, "fSeekKeys")?;

        if nbytes_keys == 0 {
            continue;
        }
        if seek_keys == 0 {
            return Err(format!(
                "corrupted ROOT header: fNbytesKeys ({nbytes_keys}) > 0 with fSeekKeys == 0"
            ));
        }
        check_span(seek_keys, nbytes_keys, "fSeekKeys", "fNbytesKeys")?;

        // 3. Validate the key list at fSeekKeys and every top-level TKey fNbytes / fObjlen / fSeekKey.
        let list_bytes = read_exact_at(&mut file, seek_keys, nbytes_keys as usize)?;
        let mut lpos = 0usize;
        let list_key = parse_raw_key(&list_bytes, &mut lpos, "KeyList")?;
        if list_key.nbytes > 0 {
            check_span(seek_keys, list_key.nbytes, "fSeekKeys", "KeyList.fNbytes")?;
        }
        let body_start = list_key.key_len as usize;
        if body_start + 4 > list_bytes.len() {
            return Err(format!(
                "corrupted ROOT header: key list body start ({body_start}) exceeds fNbytesKeys ({nbytes_keys})"
            ));
        }
        let mut kpos = body_start;
        let n_keys_i32 = read_i32(&list_bytes, &mut kpos, "KeyList.nKeys")?;
        if n_keys_i32 < 0 {
            return Err(format!(
                "corrupted ROOT header: negative key list count ({n_keys_i32})"
            ));
        }
        let n_keys = n_keys_i32 as usize;
        let remaining = list_bytes.len().saturating_sub(kpos);
        // Minimum serialized TKey header is 29 bytes (26 fixed + 3 single-byte string lengths).
        if n_keys.saturating_mul(20) > remaining {
            return Err(format!(
                "corrupted ROOT header: key count ({n_keys}) impossible for {remaining} remaining bytes in key list"
            ));
        }

        for ki in 0..n_keys {
            let ctx = format!("TKey[{ki}]");
            let key = parse_raw_key(&list_bytes, &mut kpos, &ctx)?;
            if key.nbytes == 0 {
                return Err(format!("corrupted ROOT header: {ctx}.fNbytes is zero"));
            }
            check_span(
                key.seek_key,
                key.nbytes,
                &format!("{ctx}.fSeekKey"),
                &format!("{ctx}.fNbytes"),
            )?;
            // Also verify the on-disk TKey header at key.seek_key is bounded.
            let peek_len = (key.nbytes as usize).min(256);
            let on_disk_bytes = read_exact_at(&mut file, key.seek_key, peek_len)?;
            let mut opos = 0usize;
            let on_disk = parse_raw_key(&on_disk_bytes, &mut opos, &format!("{ctx}@disk"))?;
            if on_disk.nbytes > 0 {
                check_span(
                    key.seek_key,
                    on_disk.nbytes,
                    &format!("{ctx}.fSeekKey"),
                    &format!("{ctx}@disk.fNbytes"),
                )?;
            }
            // If this key is an uncompressed subdirectory, validate its directory record & keys too.
            if key.class_name.starts_with("TDirectory")
                && key.nbytes >= (key.key_len as u64).saturating_add(key.obj_len)
                && key.obj_len >= 22
            {
                if let Some(sub_off) = key.seek_key.checked_add(key.key_len as u64) {
                    pending_dirs.push((sub_off, depth + 1));
                }
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalises_cpp_types() {
        assert_eq!(
            normalise("std::vector<std::pair<std::string, int> >"),
            "vector<pair<string,int>>"
        );
        assert_eq!(normalise("const TNamed *"), "TNamed*");
        assert_eq!(
            parse_type("std::map<std::string, RooAbsData*>").ok(),
            Some(CppType::Stl {
                kind: stl::MAP,
                args: vec![CppType::StdString, CppType::Pointer("RooAbsData".into())]
            })
        );
    }

    #[test]
    fn rejects_overlong_and_deep_type_names() {
        let deep = format!("{}{}", "vector<".repeat(100), ">".repeat(100));
        assert!(parse_type(&deep).is_err());
        let huge = "a".repeat(LONGEST_TYPE_NAME + 1);
        assert!(parse_type(&huge).is_err());
    }
}

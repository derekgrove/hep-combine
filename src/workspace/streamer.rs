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
use std::ops::{Deref, RangeInclusive};
use std::sync::Arc;

use hep_root::cursor::{
    Cursor, Version, BYTE_COUNT_MASK, CLASS_MASK, MAP_OFFSET, NEW_CLASS_TAG, STREAMED_MEMBER_WISE,
};
use hep_root::streamer_info::{stl, types, ElementKind, StreamerElement, StreamerInfo};

pub(crate) use super::root_header::BoundedFile;
pub use super::root_header::{
    root_header_alloc_cap_bytes, validate_root_file_header, validate_root_file_header_with_cap,
    MAX_ROOT_HEADER_ALLOC_BYTES, ROOT_MAX_OBJECT_BYTES,
};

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

/// A [`Cursor`] whose errors are the texts of this module.
pub(crate) struct Input<'a>(Cursor<'a>);

/// The reads of [`Cursor`] that can fail.
macro_rules! checked_reads {
    ($($read:ident -> $type:ty),+ $(,)?) => {
        $(
            fn $read(&mut self) -> DecodeResult<$type> {
                self.0.$read().map_err(|e| e.to_string())
            }
        )+
    };
}

impl<'a> Input<'a> {
    /// `origin` is the displacement of the first byte, which object references count from.
    pub(crate) fn new(bytes: &'a [u8], origin: u64) -> Self {
        Self(Cursor::new(bytes, origin))
    }

    checked_reads!(
        u8 -> u8, u16 -> u16, i16 -> i16, u32 -> u32, i32 -> i32, u64 -> u64, i64 -> i64,
        f32 -> f32, f64 -> f64, string -> String, cstring -> String, version -> Version,
    );

    fn bytes(&mut self, n: usize) -> DecodeResult<&'a [u8]> {
        self.0.bytes(n).map_err(|e| e.to_string())
    }

    fn bool(&mut self) -> DecodeResult<bool> {
        Ok(self.u8()? != 0)
    }

    /// `n` numbers of 8 bytes; the caller has checked that they fit.
    fn f64s(&mut self, n: usize) -> DecodeResult<Vec<f64>> {
        let (numbers, _) = self.bytes(n * 8)?.as_chunks();
        Ok(numbers.iter().map(|b| f64::from_be_bytes(*b)).collect())
    }

    /// `n` numbers of 4 bytes; the caller has checked that they fit.
    fn f32s(&mut self, n: usize) -> DecodeResult<Vec<f64>> {
        let (numbers, _) = self.bytes(n * 4)?.as_chunks();
        Ok(numbers
            .iter()
            .map(|b| f32::from_be_bytes(*b) as f64)
            .collect())
    }

    fn skip(&mut self, n: usize) -> DecodeResult<()> {
        self.0.skip(n).map_err(|e| e.to_string())
    }

    /// Fails unless `n` items of at least `size` bytes each fit in the rest of the buffer.
    fn check_room(&self, n: usize, size: usize, what: &str, items: &str) -> DecodeResult<()> {
        let remaining = self.0.remaining();
        if n > remaining / size {
            return Err(format!(
                "{what}: {n} {items} exceed remaining {remaining} bytes"
            ));
        }
        Ok(())
    }
}

impl<'a> Deref for Input<'a> {
    type Target = Cursor<'a>;
    fn deref(&self) -> &Cursor<'a> {
        &self.0
    }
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

    fn with_base(mut self, base: Object) -> Self {
        self.bases.push(base);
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

    pub(crate) fn get_array(&self, name: &str) -> Option<&[Value]> {
        match self.get(name) {
            Some(Value::Array(items)) => Some(items),
            _ => None,
        }
    }

    pub(crate) fn get_doubles(&self, name: &str) -> Option<&[f64]> {
        match self.get(name) {
            Some(Value::Doubles(values)) => Some(values),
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

impl Element {
    /// The length of a counted array: the value of the member that counts it.
    fn counted_length(&self, counters: &Counters) -> DecodeResult<usize> {
        let what = &self.what;
        let counter = self.e.counter.as_ref();
        let counter = counter.map(|k| k.name.as_str()).unwrap_or_default();
        let (_, n) = counters
            .iter()
            .rev()
            .find(|(name, _)| name == counter)
            .ok_or_else(|| format!("{what}: missing counter {counter}"))?;
        usize::try_from(*n).map_err(|_| format!("{what}: negative counter {n}"))
    }
}

struct Info {
    class: Name,
    version: i32,
    checksum: u32,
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
                                    && BASIC_TYPES.iter().any(|(code, _)| *code == ctype)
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
            checksum: info.checksum,
            elements,
        }
    }
}

/// The `TStreamerInfo`s of one class, as indices into [`Infos::list`].
#[derive(Default)]
struct ClassInfos {
    by_version: HashMap<i32, usize>,
    by_checksum: HashMap<u32, usize>,
    has_nonzero_version: bool,
}

/// Indexed `TStreamerInfo` table for one ROOT file.
pub struct Infos {
    list: Vec<Info>,
    classes: HashMap<Name, ClassInfos>,
}

impl Infos {
    /// Construct an empty streamer-info registry (for unit/integration tests without a ROOT file).
    #[doc(hidden)]
    pub fn empty() -> Self {
        Self::new(&[])
    }

    pub(crate) fn new(list: &[StreamerInfo]) -> Self {
        let mut classes: HashMap<Name, ClassInfos> = HashMap::new();
        let list: Vec<Info> = list.iter().map(Info::from_streamer).collect();
        for (i, info) in list.iter().enumerate() {
            let class = classes.entry(info.class.clone()).or_default();
            class.by_version.entry(info.version).or_insert(i);
            class.by_checksum.entry(info.checksum).or_insert(i);
            class.has_nonzero_version |= info.version != 0;
        }
        Self { list, classes }
    }

    fn at_version(&self, class: &str, version: i32) -> Option<&Info> {
        let index = self.classes.get(class)?.by_version.get(&version)?;
        Some(&self.list[*index])
    }

    fn at_checksum(&self, class: &str, checksum: u32) -> Option<&Info> {
        let index = self.classes.get(class)?.by_checksum.get(&checksum)?;
        Some(&self.list[*index])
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

/// Codes and names of the basic types; the first name is the one used in synthesized type names.
const BASIC_TYPES: &[(i32, &[&str])] = &[
    (types::BOOL, &["bool", "Bool_t"]),
    (types::CHAR, &["char", "Char_t"]),
    (types::UCHAR, &["unsigned char", "UChar_t"]),
    (types::SHORT, &["short", "Short_t"]),
    (types::USHORT, &["unsigned short", "UShort_t"]),
    (types::INT, &["int", "Int_t"]),
    (types::UINT, &["unsigned int", "unsigned", "UInt_t"]),
    (types::LONG, &["long", "Long_t"]),
    (types::ULONG, &["unsigned long", "ULong_t"]),
    (types::LONG64, &["Long64_t", "long long"]),
    (types::ULONG64, &["ULong64_t", "unsigned long long"]),
    (types::FLOAT, &["float", "Float_t"]),
    (types::DOUBLE, &["double", "Double_t"]),
    (types::DOUBLE32, &["Double32_t"]),
    (types::FLOAT16, &["Float16_t"]),
];

fn basic_code(name: &str) -> Option<i32> {
    let (code, _) = BASIC_TYPES
        .iter()
        .find(|(_, names)| names.contains(&name))?;
    Some(*code)
}

fn basic_name(code: i32) -> &'static str {
    BASIC_TYPES
        .iter()
        .find(|(basic, _)| *basic == code)
        .map_or("double", |(_, names)| names[0])
}

const STL_CONTAINERS: &[(i32, &str)] = &[
    (stl::VECTOR, "vector"),
    (stl::LIST, "list"),
    (stl::DEQUE, "deque"),
    (stl::MAP, "map"),
    (stl::MULTIMAP, "multimap"),
    (stl::SET, "set"),
    (stl::MULTISET, "multiset"),
    (stl::UNORDERED_SET, "unordered_set"),
    (stl::UNORDERED_MULTISET, "unordered_multiset"),
    (stl::UNORDERED_MAP, "unordered_map"),
    (stl::UNORDERED_MULTIMAP, "unordered_multimap"),
];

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
    let (outer, _) = name.split_once('<')?;
    let (kind, _) = STL_CONTAINERS.iter().find(|(_, stl)| *stl == outer)?;
    Some(*kind)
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

impl CppType {
    fn name(&self) -> String {
        match self {
            CppType::Basic(code) => basic_name(*code).to_string(),
            CppType::StdString => "string".into(),
            CppType::TString => "TString".into(),
            CppType::Pointer(class) => format!("{class}*"),
            CppType::Class(class) => class.clone(),
            CppType::Stl { kind, args } => {
                let outer = STL_CONTAINERS.iter().find(|(stl, _)| stl == kind);
                let outer = outer.map_or("", |(_, name)| name);
                let args: Vec<String> = args.iter().map(CppType::name).collect();
                format!("{outer}<{}>", args.join(","))
            }
        }
    }
}

/// Class of the elements of a container, if they are objects.
fn value_class(kind: i32, args: &[CppType]) -> Option<String> {
    match args {
        [key, value, ..] if is_map(kind) => Some(format!("pair<{},{}>", key.name(), value.name())),
        [CppType::Class(class), ..] if !is_map(kind) => Some(class.clone()),
        _ => None,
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

    fn charge(&mut self, c: &Input, bytes: usize) -> DecodeResult<()> {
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

    fn charge_n(&mut self, c: &Input, n: usize, size: usize) -> DecodeResult<()> {
        self.charge(c, n.saturating_mul(size))
    }

    fn enter(&mut self, c: &Input) -> DecodeResult<()> {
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
    /// (matching ROOT `TKey`'s `MapObject`) so internal self-references resolve. Returns its index.
    pub(crate) fn read_top(&mut self, c: &mut Input, class: &str) -> DecodeResult<usize> {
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

    /// The object that member `field` of `o` holds or points to; `None` if it is missing or null.
    pub(crate) fn member<'a>(
        &'a self,
        o: &'a Object,
        field: &str,
        what: &str,
    ) -> DecodeResult<Option<&'a Object>> {
        o.get(field)
            .map_or(Ok(None), |value| self.pointee(value, what))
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
    pub(crate) fn pointer(&mut self, c: &mut Input) -> DecodeResult<Value> {
        let beginning = c.displacement();
        let first = c.u32()?;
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
        let tag = c.u32()?;
        let class = if tag == NEW_CLASS_TAG {
            let raw_name = c.cstring()?;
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
    pub(crate) fn class(&mut self, c: &mut Input, class: &str) -> DecodeResult<Object> {
        self.charge(c, 2 * OBJECT_BYTES + 4 * MEMBER_BYTES)?;
        self.enter(c)?;
        let result = self.dispatch(c, class);
        self.depth -= 1;
        result
    }

    fn dispatch(&mut self, c: &mut Input, class: &str) -> DecodeResult<Object> {
        match class {
            "TObject" => self.read_tobject(c),
            "TNamed" => self.read_tnamed(c),
            "TString" => Ok(Object::new("TString", 0).with("fString", Value::Str(c.string()?))),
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
            "RooMappedCategory::Entry" if !self.infos.classes.contains_key(class) => {
                self.read_mapped_cat_entry(c)
            }
            "TBasket" => self.read_tbasket(c),
            _ => self.read_class_buffer(c, class),
        }
    }

    fn read_class_buffer(&mut self, c: &mut Input, class: &str) -> DecodeResult<Object> {
        let (version, checksum, end) = self.read_version(c, class)?;
        self.read_members(c, class, version, checksum, end)
    }

    fn read_version(
        &mut self,
        c: &mut Input,
        class: &str,
    ) -> DecodeResult<(i32, Option<u32>, usize)> {
        let (version_u16, end) = counted_version(c, class)?;
        let version = version_u16 as i16 as i32;
        let has_checksum = version <= 0
            && (self.infos.classes.get(class)).is_none_or(|class| class.has_nonzero_version);
        let checksum = has_checksum.then(|| c.u32()).transpose()?;
        Ok((version, checksum, end))
    }

    fn read_members(
        &mut self,
        c: &mut Input,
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
        c: &mut Input,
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
        c: &mut Input,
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
                let n = el.counted_length(counters)?;
                if c.u8()? == 0 {
                    return Ok(Value::Null);
                }
                self.read_basics(c, t - OFFSET_P, n, &el.name, &e.title)
            }
            OBJECT | ANY | OBJECT_P_NOT_NULL | ANY_P_NOT_NULL => {
                Ok(Value::Object(Box::new(self.class(c, &el.class)?)))
            }
            OBJECT_POINTER | ANY_POINTER => self.pointer(c),
            TSTRING => Ok(Value::Str(c.string()?)),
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
        c: &mut Input,
        code: i32,
        name: &str,
        title: &str,
    ) -> DecodeResult<Value> {
        use types::*;
        Ok(match code {
            CHAR => Value::Int(c.u8()? as i8 as i64),
            SHORT => Value::Int(c.i16()? as i64),
            INT | COUNTER => Value::Int(c.i32()? as i64),
            LONG | LONG64 => Value::Int(c.i64()?),
            UCHAR => Value::UInt(c.u8()? as u64),
            USHORT => Value::UInt(c.u16()? as u64),
            UINT => Value::UInt(c.u32()? as u64),
            BITS => {
                let bits = c.u32()?;
                const IS_REFERENCED: u32 = 1 << 4;
                if bits & IS_REFERENCED != 0 {
                    let _ = c.u16()?;
                }
                Value::UInt(bits as u64)
            }
            ULONG | ULONG64 => Value::UInt(c.u64()?),
            BOOL => Value::Bool(c.bool()?),
            FLOAT => Value::Float(c.f32()? as f64),
            DOUBLE => Value::Float(c.f64()?),
            DOUBLE32 | FLOAT16 => {
                if title.trim_start().starts_with('[') {
                    return Err(format!(
                        "{} {name} with packed range ({}) is unsupported",
                        basic_name(code),
                        title.trim()
                    ));
                }
                Value::Float(c.f32()? as f64)
            }
            CHAR_STAR => {
                let n = c.i32()?;
                let n = usize::try_from(n).unwrap_or(0);
                let bytes = c.bytes(n)?;
                Value::Str(String::from_utf8_lossy(bytes).into_owned())
            }
            _ => return Err(format!("{name}: unsupported basic type code {code}")),
        })
    }

    fn read_basics(
        &mut self,
        c: &mut Input,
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
        if n > c.remaining() / width {
            return Err(format!(
                "{name}: array of {n} x {width} bytes exceeds remaining {} bytes",
                c.remaining()
            ));
        }
        match code {
            DOUBLE => {
                self.charge_n(c, n, 8)?;
                Ok(Value::Doubles(c.f64s(n)?))
            }
            FLOAT | DOUBLE32 | FLOAT16 => {
                self.charge_n(c, n, 8)?;
                Ok(Value::Doubles(c.f32s(n)?))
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

    fn read_stl_member(&mut self, c: &mut Input, el: &Element) -> DecodeResult<Value> {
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
            let s = c.string()?;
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
        c: &mut Input,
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
        c: &mut Input,
        kind: i32,
        args: &[CppType],
        what: &str,
    ) -> DecodeResult<Value> {
        let (version, end) = counted_version(c, what)?;
        let value = if version & STREAMED_MEMBER_WISE != 0 {
            self.read_member_wise(c, kind, args, what)?
        } else {
            self.read_elements_of(c, kind, args, what)?
        };
        exact(c, end, what, version & !STREAMED_MEMBER_WISE)?;
        Ok(value)
    }

    /// A container of objects written member by member: all first members, then all second members, and so on.
    fn read_member_wise(
        &mut self,
        c: &mut Input,
        kind: i32,
        args: &[CppType],
        what: &str,
    ) -> DecodeResult<Value> {
        let class = value_class(kind, args)
            .ok_or_else(|| format!("{what}: cannot determine member-wise value class"))?;
        let class = normalise(&class);
        let version = c.i16()? as i32;
        let checksum = (version <= 0).then(|| c.u32()).transpose()?;
        let n = read_count(c, what)?;
        if n == 0 {
            return Ok(Value::Array(Vec::new()));
        }
        let found = match checksum {
            Some(sum) => self.infos.at_checksum(&class, sum),
            None => self.infos.at_version(&class, version),
        };
        let synthesized;
        let info = match found {
            Some(info) => info,
            None => {
                synthesized = synth_pair_info(kind, args).ok_or_else(|| {
                    let which = match checksum {
                        Some(sum) => format!("checksum {sum:#x}"),
                        None => format!("version {version}"),
                    };
                    format!("{what}: missing TStreamerInfo for member-wise {class} {which}")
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
        c.check_room(n, 1, what, "member-wise elements")?;
        let members = info.elements.len().saturating_mul(MEMBER_BYTES);
        self.charge_n(c, n, OBJECT_BYTES + VALUE_BYTES + members)?;
        let mut objs = vec![Object::new(info.class.clone(), info.version); n];
        for el in &info.elements {
            if el.e.kind == ElementKind::Base {
                self.read_member_wise_base(c, el, &mut objs, what)?;
            } else if el.e.type_code == types::STL {
                self.read_member_wise_stl(c, el, &mut objs, what)?;
            } else {
                for obj in &mut objs {
                    let value = self.read_member(c, el, el.e.type_code, &Counters::new())?;
                    obj.members.push((el.name.clone(), value));
                }
            }
        }
        let objs = objs.into_iter().map(|o| Value::Object(Box::new(o)));
        Ok(Value::Array(objs.collect()))
    }

    fn read_member_wise_base(
        &mut self,
        c: &mut Input,
        el: &Element,
        objs: &mut [Object],
        what: &str,
    ) -> DecodeResult<()> {
        if el.e.type_code == types::BASE {
            // ROOT writes each element's base class in sequence. For an empty base class (e.g. RooPrintable) it
            // writes no payload bytes in member-wise mode.
            let version = el.e.base_version.unwrap_or(1);
            let info = self.infos.at_version(&el.class, version);
            if info.is_some_and(|info| info.elements.is_empty()) {
                return Ok(());
            }
        }
        for obj in objs {
            let base = match el.e.type_code {
                types::TOBJECT => self.read_tobject(c)?,
                types::TNAMED => self.read_tnamed(c)?,
                types::BASE => self.class(c, &el.class)?,
                other => {
                    return Err(format!(
                        "{what}: member-wise base {} of unsupported type {other}",
                        el.name
                    ));
                }
            };
            obj.bases.push(base);
        }
        Ok(())
    }

    fn read_member_wise_stl(
        &mut self,
        c: &mut Input,
        el: &Element,
        objs: &mut [Object],
        what: &str,
    ) -> DecodeResult<()> {
        let (version, end) = counted_version(c, &el.what)?;
        if version & STREAMED_MEMBER_WISE != 0 {
            return Err(format!(
                "{what}: nested member-wise STL {} unsupported",
                el.what
            ));
        }
        let is_string = el.e.stl.is_some_and(|(kind, _)| kind == types::STL_STRING);
        for obj in objs {
            let value = match &el.ty {
                _ if is_string => Value::Str(c.string()?),
                Some(CppType::StdString) => Value::Str(c.string()?),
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
            obj.members.push((el.name.clone(), value));
        }
        exact(c, end, &el.what, version)
    }

    fn read_elements_of(
        &mut self,
        c: &mut Input,
        kind: i32,
        args: &[CppType],
        what: &str,
    ) -> DecodeResult<Value> {
        let n = read_count(c, what)?;
        match args {
            [key, value, ..] if is_map(kind) => {
                c.check_room(n, 2, what, "map pairs")?;
                self.charge_n(c, n, OBJECT_BYTES + VALUE_BYTES + 2 * MEMBER_BYTES)?;
                let class = Name::from(value_class(kind, args).unwrap_or_default());
                let mut out = Vec::with_capacity(n);
                for _ in 0..n {
                    let pair = Object::new(class.clone(), 0)
                        .with("first", self.read_element(c, key, what)?)
                        .with("second", self.read_element(c, value, what)?);
                    out.push(Value::Object(Box::new(pair)));
                }
                Ok(Value::Array(out))
            }
            [CppType::Basic(code), ..] => self.read_basics(c, *code, n, what, ""),
            [element, ..] => {
                c.check_room(n, 1, what, "elements")?;
                self.charge_n(c, n, VALUE_BYTES)?;
                let mut out = Vec::with_capacity(n);
                for _ in 0..n {
                    out.push(self.read_element(c, element, what)?);
                }
                Ok(Value::Array(out))
            }
            [] => Err(format!("{what}: missing sequence element type")),
        }
    }

    fn read_element(&mut self, c: &mut Input, t: &CppType, what: &str) -> DecodeResult<Value> {
        match t {
            CppType::Basic(code) => self.read_basic(c, *code, what, ""),
            CppType::StdString | CppType::TString => Ok(Value::Str(c.string()?)),
            CppType::Pointer(_) => self.pointer(c),
            CppType::Class(class) => {
                // A nested type without a streamer info is an enum, unless this reader knows it.
                let is_enum = class.contains("::")
                    && !self.infos.classes.contains_key(class.as_str())
                    && !matches!(
                        class.as_str(),
                        "RooWorkspace::CodeRepo" | "RooMappedCategory::Entry"
                    );
                if is_enum {
                    Ok(Value::Int(c.i32()? as i64))
                } else {
                    Ok(Value::Object(Box::new(self.class(c, class)?)))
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
        c: &mut Input,
        el: &Element,
        counters: &Counters,
    ) -> DecodeResult<Value> {
        let what = &el.what;
        let (version, end) = counted_version(c, what)?;
        let n = el.counted_length(counters)?;
        c.check_room(n, 1, what, "streamed objects")?;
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

    fn read_tobject(&mut self, c: &mut Input) -> DecodeResult<Object> {
        let _ver = c.u16()?;
        let uid = c.u32()?;
        let bits = c.u32()?;
        const IS_REFERENCED: u32 = 1 << 4;
        if bits & IS_REFERENCED != 0 {
            let _pid = c.u16()?;
        }
        Ok(Object::new("TObject", 1)
            .with("fUniqueID", Value::UInt(uid as u64))
            .with("fBits", Value::UInt(bits as u64)))
    }

    fn read_tnamed(&mut self, c: &mut Input) -> DecodeResult<Object> {
        let (version, end) = supported_version(c, "TNamed", 1..=1)?;
        let obj = Object::new("TNamed", 1)
            .with_base(self.read_tobject(c)?)
            .with("fName", Value::Str(c.string()?))
            .with("fTitle", Value::Str(c.string()?));
        exact(c, end, "TNamed", version)?;
        Ok(obj)
    }

    /// `n` object pointers of `size` or more bytes each.
    fn read_pointers(
        &mut self,
        c: &mut Input,
        n: usize,
        size: usize,
        class: &str,
        items: &str,
    ) -> DecodeResult<Value> {
        c.check_room(n, size, class, items)?;
        self.charge_n(c, n, VALUE_BYTES)?;
        let mut objects = Vec::with_capacity(n);
        for _ in 0..n {
            objects.push(self.pointer(c)?);
        }
        Ok(Value::Array(objects))
    }

    fn read_tlist(&mut self, c: &mut Input, class: &str) -> DecodeResult<Object> {
        let (version, end) = supported_version(c, class, 1..=5)?;
        let mut obj = Object::new(class, version as i32);
        if version > 2 {
            obj.bases.push(self.read_tobject(c)?);
        }
        let name = if version > 1 {
            c.string()?
        } else {
            String::new()
        };
        let n = read_count(c, class)?;
        c.check_room(n, 1, class, "items")?;
        self.charge_n(c, n, 2 * VALUE_BYTES)?;
        let mut objects = Vec::with_capacity(n);
        let mut options = Vec::new();
        for _ in 0..n {
            objects.push(self.pointer(c)?);
            if version > 3 {
                let mut len = c.u8()? as usize;
                if len == 255 && version > 4 {
                    len = c.u32()? as usize;
                }
                let raw = c.bytes(len)?;
                options.push(Value::Str(String::from_utf8_lossy(raw).into_owned()));
            }
        }
        exact(c, end, class, version)?;
        Ok(obj
            .with("fName", Value::Str(name))
            .with("objects", Value::Array(objects))
            .with("options", Value::Array(options)))
    }

    fn read_tobjarray(&mut self, c: &mut Input) -> DecodeResult<Object> {
        let (version, end) = supported_version(c, "TObjArray", 1..=3)?;
        let mut obj = Object::new("TObjArray", version as i32);
        if version > 2 {
            obj.bases.push(self.read_tobject(c)?);
        }
        let name = if version > 1 {
            c.string()?
        } else {
            String::new()
        };
        let n = read_count(c, "TObjArray")?;
        let obj = obj
            .with("fName", Value::Str(name))
            .with("fLowerBound", Value::Int(c.i32()? as i64))
            .with(
                "objects",
                self.read_pointers(c, n, 1, "TObjArray", "items")?,
            );
        exact(c, end, "TObjArray", version)?;
        Ok(obj)
    }

    fn read_trefarray(&mut self, c: &mut Input) -> DecodeResult<Object> {
        let (version, end) = supported_version(c, "TRefArray", 1..=1)?;
        let obj = Object::new("TRefArray", 1)
            .with_base(self.read_tobject(c)?)
            .with("fName", Value::Str(c.string()?));
        let n = read_count(c, "TRefArray")?;
        let obj = obj
            .with("fLowerBound", Value::Int(c.i32()? as i64))
            .with("pid", Value::UInt(c.u16()? as u64));
        c.check_room(n, 4, "TRefArray", "uids")?;
        let uids = self.read_basics(c, types::UINT, n, "TRefArray", "")?;
        exact(c, end, "TRefArray", version)?;
        Ok(obj.with("uids", uids))
    }

    fn read_tref(&mut self, c: &mut Input) -> DecodeResult<Object> {
        const HAS_UUID: u64 = 1 << 7;
        let base = self.read_tobject(c)?;
        let has_uuid = matches!(base.get("fBits"), Some(Value::UInt(bits)) if bits & HAS_UUID != 0);
        let obj = Object::new("TRef", 1).with_base(base);
        Ok(if has_uuid {
            obj.with("uuid", Value::Str(c.string()?))
        } else {
            obj.with("pid", Value::UInt(c.u16()? as u64))
        })
    }

    fn read_tarray(&mut self, c: &mut Input, class: &str) -> DecodeResult<Object> {
        let n = read_count(c, class)?;
        let (code, width) = match class {
            "TArrayC" => (types::CHAR, 1),
            "TArrayS" => (types::SHORT, 2),
            "TArrayI" => (types::INT, 4),
            "TArrayF" => (types::FLOAT, 4),
            "TArrayD" => (types::DOUBLE, 8),
            _ => (types::LONG64, 8),
        };
        if n > c.remaining() / width {
            return Err(format!(
                "{class}: {n} x {width} bytes exceed remaining {} bytes",
                c.remaining()
            ));
        }
        let array = self.read_basics(c, code, n, class, "")?;
        Ok(Object::new(class, 1)
            .with("fN", Value::Int(n as i64))
            .with("fArray", array))
    }

    fn read_matrix_sym_f64(&mut self, c: &mut Input) -> DecodeResult<Object> {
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
                let v = c.f64()?;
                elements[i * cols + j] = v;
                elements[j * cols + i] = v;
            }
        }
        Ok(Object::new("TMatrixTSym<double>", base.version)
            .with_base(base)
            .with("fElements", Value::Doubles(elements)))
    }

    fn read_roo_real_var(&mut self, c: &mut Input) -> DecodeResult<Object> {
        let (version, end) = supported_version(c, "RooRealVar", 1..=10)?;
        let mut obj =
            Object::new("RooRealVar", version as i32).with_base(self.class(c, "RooAbsRealLValue")?);
        if version == 1 {
            obj = obj
                .with("fitMin", Value::Float(c.f64()?))
                .with("fitMax", Value::Float(c.f64()?))
                .with("fitBins", Value::Int(c.i32()? as i64));
        }
        for field in ["_error", "_asymErrLo", "_asymErrHi"] {
            obj = obj.with(field, Value::Float(c.f64()?));
        }
        if version >= 2 {
            obj = obj.with("_binning", self.pointer(c)?);
        }
        if version == 3 {
            obj = obj.with("_sharedProp", self.pointer(c)?);
        } else if version >= 4 {
            let shared = self.class(c, "RooRealVarSharedProperties")?;
            obj = obj.with("_sharedProp", Value::Object(Box::new(shared)));
        }
        exact(c, end, "RooRealVar", version)?;
        Ok(obj)
    }

    fn read_roo_linked_list(&mut self, c: &mut Input) -> DecodeResult<Object> {
        let header = c.version()?;
        let version = header.version;
        if !(1..=3).contains(&version) {
            return Err(format!("unsupported RooLinkedList version {version}"));
        }
        let mut obj = Object::new("RooLinkedList", version as i32).with_base(self.read_tobject(c)?);
        let n = read_count(c, "RooLinkedList")?;
        let objects = self.read_pointers(c, n, 4, "RooLinkedList", "pointers")?;
        obj = obj.with("objects", objects);
        if version > 1 {
            obj = obj.with("_name", Value::Str(c.string()?));
        }
        if let Some(end) = header.end {
            exact(c, end, "RooLinkedList", version)?;
        }
        Ok(obj)
    }

    fn read_roo_ref_array(&mut self, c: &mut Input) -> DecodeResult<Object> {
        let (version, end) = supported_version(c, "RooRefArray", 1..=1)?;
        let obj = Object::new("RooRefArray", 1).with_base(self.read_trefarray(c)?);
        exact(c, end, "RooRefArray", version)?;
        Ok(obj)
    }

    fn read_roo_category(&mut self, c: &mut Input) -> DecodeResult<Object> {
        let (version, checksum, end) = self.read_version(c, "RooCategory")?;
        match version {
            1 | 2 => {
                let obj = Object::new("RooCategory", version)
                    .with_base(self.class(c, "RooAbsCategoryLValue")?);
                let shared = if version == 1 {
                    self.pointer(c)?
                } else {
                    Value::Object(Box::new(self.class(c, "RooCategorySharedProperties")?))
                };
                exact(c, end, "RooCategory", version as u16)?;
                Ok(obj.with("_sharedProp", shared))
            }
            3 => self.read_members(c, "RooCategory", version, checksum, end),
            _ => Err(format!("unsupported RooCategory version {version}")),
        }
    }

    fn read_code_repo(&mut self, c: &mut Input) -> DecodeResult<Object> {
        let class = "RooWorkspace::CodeRepo";
        let (version, end) = supported_version(c, class, 1..=2)?;
        let mut obj = Object::new(class, version as i32);
        let sections = [("classes", 3), ("relations", 2), ("headers", 2)];
        // Version 1 has no headers.
        for (section, extra_strings) in sections.into_iter().take(1 + version as usize) {
            let n = read_count(c, class)?;
            c.check_room(n, 1, class, section)?;
            self.charge_n(c, n, VALUE_BYTES)?;
            let mut names = Vec::with_capacity(n);
            for _ in 0..n {
                names.push(Value::Str(c.string()?));
                for _ in 0..extra_strings {
                    c.string()?;
                }
            }
            obj = obj.with(section, Value::Array(names));
        }
        exact(c, end, class, version)?;
        Ok(obj)
    }

    fn read_roo_abs_binning(&mut self, c: &mut Input) -> DecodeResult<Object> {
        let (version, end) = supported_version(c, "RooAbsBinning", 1..=2)?;
        let obj = Object::new("RooAbsBinning", version as i32)
            .with_base(if version == 1 {
                self.read_tobject(c)?
            } else {
                self.read_tnamed(c)?
            })
            .with_base(self.class(c, "RooPrintable")?);
        exact(c, end, "RooAbsBinning", version)?;
        Ok(obj)
    }

    fn read_roo_binning(&mut self, c: &mut Input) -> DecodeResult<Object> {
        let (version, checksum, end) = self.read_version(c, "RooBinning")?;
        if version != 1 {
            return self.read_members(c, "RooBinning", version, checksum, end);
        }
        let obj = Object::new("RooBinning", 1)
            .with_base(self.class(c, "RooAbsBinning")?)
            .with("_xlo", Value::Float(c.f64()?))
            .with("_xhi", Value::Float(c.f64()?))
            .with("_ownBoundLo", Value::Bool(c.bool()?))
            .with("_ownBoundHi", Value::Bool(c.bool()?))
            .with("_nbins", Value::Int(c.i32()? as i64))
            .with(
                "_boundaries",
                Value::Object(Box::new(self.class(c, "TList")?)),
            );
        exact(c, end, "RooBinning", 1)?;
        Ok(obj)
    }

    fn read_mapped_cat_entry(&mut self, c: &mut Input) -> DecodeResult<Object> {
        let class = "RooMappedCategory::Entry";
        let (version, end) = supported_version(c, class, 1..=1)?;
        let obj = Object::new(class, 1)
            .with("_expr", Value::Str(c.string()?))
            .with(
                "_cat",
                Value::Object(Box::new(self.class(c, "RooCatType")?)),
            );
        exact(c, end, class, version)?;
        Ok(obj)
    }

    fn read_tbasket(&mut self, c: &mut Input) -> DecodeResult<Object> {
        let _nbytes = c.i32()?;
        let key_version = c.i16()?;
        let _objlen = c.i32()?;
        let _datime = c.u32()?;
        let keylen = c.i16()?;
        let _cycle = c.i16()?;
        c.skip(if key_version > 1000 { 16 } else { 8 })?;
        for _ in 0..3 {
            c.string()?;
        }
        let version = c.u16()?;
        let _buffer_size = c.i32()?;
        if c.i32()? < 0 {
            let _ = c.u8()?;
        }
        let nev_buf = c.i32()?;
        let last = c.i32()?;
        let mut flag = c.u8()? as i8 as i32;
        let generate_offsets = flag >= 80;
        if generate_offsets {
            flag -= 80;
        }
        let skip_i32_arr = |c: &mut Input| -> DecodeResult<()> {
            let n = read_count(c, "TBasket offsets")?;
            let bytes = n
                .checked_mul(4)
                .ok_or_else(|| "TBasket offset array overflow".to_string())?;
            c.skip(bytes)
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
            let raw = c.bytes(n)?;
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

fn counted_version(c: &mut Input, what: &str) -> DecodeResult<(u16, usize)> {
    let header = c.version()?;
    let end = header
        .end
        .ok_or_else(|| format!("{what}: missing byte count in version header"))?;
    Ok((header.version, end))
}

/// Like [`counted_version`], for a class of which only some versions can be read.
fn supported_version(
    c: &mut Input,
    class: &str,
    supported: RangeInclusive<u16>,
) -> DecodeResult<(u16, usize)> {
    let (version, end) = counted_version(c, class)?;
    if !supported.contains(&version) {
        return Err(format!("unsupported {class} version {version}"));
    }
    Ok((version, end))
}

fn exact(c: &Input, end: usize, what: &str, version: u16) -> DecodeResult<()> {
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

fn read_count(c: &mut Input, what: &str) -> DecodeResult<usize> {
    let n = c.i32()?;
    usize::try_from(n).map_err(|_| format!("{what}: negative count {n}"))
}

fn is_fixed_array(t: i32) -> bool {
    types::OFFSET_L < t && t < types::OFFSET_P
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

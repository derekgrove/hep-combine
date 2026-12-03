//! External review probe for REV-ARCH-05(ii): nesting depth in the declarative TOML / JSON / HS3 parsers.
//! Usage: ext_sweepbugs_depth <toml|djson|hs3> <depth>   (exit 134 = stack overflow)
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (kind, d): (&str, usize) = (&a[1], a[2].parse().unwrap());
    let open = "[".repeat(d);
    let close = "]".repeat(d);
    let r = match kind {
        "toml" => combine_fit::workspace::parse_declarative_toml(&format!("x = {open}1{close}\n"), None).map(|_| ()),
        "djson" => combine_fit::workspace::parse_declarative_json(&format!("{{\"x\": {open}1{close}}}"), None).map(|_| ()),
        "hs3" => combine_fit::workspace::parse_hs3_json(&format!("{{\"x\": {open}1{close}}}"), None).map(|_| ()),
        _ => panic!("kind"),
    };
    match r {
        Ok(()) => println!("{kind} depth {d}: Ok"),
        Err(e) => println!("{kind} depth {d}: Err({})", &e[..e.len().min(160)]),
    }
}

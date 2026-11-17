//! Writes the file `references/rootw_check.py` compares with ROOT's own.
fn main() {
    use cardfit::rootw::*;
    let rows = [(1.5, 0.0, 0, 0.025f32), (2.5, 0.0, 0, 0.16), (3.5, 0.0, 0, -1.0)];
    let mut dir = vec![limit_tree(&rows, 120.0, 123456)];
    dir.push(Node::Dir("shapes_fit_b".into(), vec![Node::Dir("A".into(), vec![Node::Hist("total".into(), th1f("total", &[1.0, 2.5], &[0.5, 0.25]))])]));
    write(std::path::Path::new(&std::env::args().nth(1).unwrap()), &dir).unwrap();
}

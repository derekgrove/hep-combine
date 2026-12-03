//! External review probe for REV-PHYS-04(c): `Model::is_flat_param` on a parameter added after build
//! (as transfer.rs / physics models do) versus a datacard rateParam.
use combine_fit::selector::{self, ParamRef};
fn main() {
    let path = std::env::args().nth(1).expect("card path");
    let (_card, mut model) = combine_fit::load(&path, "125", &combine_fit::quiet).expect("load");
    let k = model.add_parameter("added_free", 1.0, (0.1, 10.0)).expect("add");
    model.flat_param_prior = true;
    for i in 0..model.names.len() {
        println!("{:<12} is_flat_param={} has_uniform_prior(flatParamPrior on)={} attrs={:?}", model.names[i],
            model.is_flat_param(i), model.has_uniform_prior(i), selector::param_attributes(&model, ParamRef::Param(i)));
    }
    let _ = k;
}

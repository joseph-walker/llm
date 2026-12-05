pub fn softmax(xs: &[f64]) -> Vec<f64> {
    let xsi = xs.iter().copied();

    let max = xsi.clone().fold(f64::NEG_INFINITY, f64::max);
    let exp = xsi.map(|x| f64::exp(x - max));

    let sum: f64 = exp.clone().sum();

    exp.map(|e| e / sum).collect()
}
